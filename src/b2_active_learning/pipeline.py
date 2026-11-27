"""The workflow steps: upload, embed, select, report, verify, cleanup, demo.

Bucket layout, relative to the key prefix (empty by default, `--prefix` to change):

    pool/<collection>/<image>                       unlabeled images
    embeddings/<collection>/<model>/checkpoint.pt   SimCLR weights trained on the pool
    embeddings/<collection>/<model>/shard-00000.parquet ...
    embeddings/<collection>/<model>/index.json      written last: lists shards + SHA-256
    selected/<collection>/<round>/subset.parquet    the chosen images, in pick order
    selected/<collection>/<round>/manifest.json     presigned GET links for labelers
    reports/<round>.json                            pool size, subset size, class coverage
"""

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import dataset, images, model, selection, shards
from .errors import ConfigError, PoolError, PrefixInUseError, VerificationError
from .progress import Progress, log
from .storage import B2Store, Ledger, sha256_hex

REPO = "lightly-b2-active-learning-selection"
RUN_ROOT = f"create-sample/{REPO}/"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
NONCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{3,63}$")
DEFAULT_EXPIRES = 24 * 3600
DEFAULT_SHARD_ROWS = 1000
# Training settings of the small B2 integration test pool (200 images): more epochs and a
# smaller batch than the 3,000-image demo, so the model still gets a few hundred updates.
TEST_EPOCHS = 100
TEST_BATCH = 64


def check_name(value: str, what: str) -> str:
    if not NAME_RE.match(value or ""):
        raise ConfigError(f"{what} must be 1-100 characters of letters, digits, '.', '_' or '-'")
    return value


def new_nonce() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:4]}"


def run_prefix(nonce: str) -> str:
    if not NONCE_RE.match(nonce or ""):
        raise ConfigError("--nonce must be 4-64 characters of letters, digits, '.', '_' or '-'")
    return f"{RUN_ROOT}{nonce}/"


def pool_prefix(collection: str) -> str:
    return f"pool/{collection}/"


def emb_prefix(collection: str, model_name: str) -> str:
    return f"embeddings/{collection}/{model_name}/"


def sel_prefix(collection: str, round_name: str) -> str:
    return f"selected/{collection}/{round_name}/"


def report_key(round_name: str) -> str:
    return f"reports/{round_name}.json"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- upload -------------------------------------------------------------------

def upload_pool(store: B2Store, source: Path, collection: str, workers: int = 32) -> int:
    """Upload every image file under `source` to pool/<collection>/, keeping relative paths."""
    if not source.is_dir():
        raise PoolError(f"--source {source.name} is not a directory")
    files = sorted(p for p in source.rglob("*")
                   if p.is_file() and not p.is_symlink() and images.is_image_key(p.name))
    if not files:
        raise PoolError("no image files found under --source")
    progress = Progress("upload pool", len(files), "images")
    base = pool_prefix(collection)

    def one(p: Path):
        ctype = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        store.put(base + p.relative_to(source).as_posix(), p.read_bytes(), ctype)
        progress.update()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in [ex.submit(one, p) for p in files]:
            f.result()
    progress.done()
    return len(files)


# ---- embed ----------------------------------------------------------------------

def load_pool(store: B2Store, collection: str, image_size: int, workers: int = 32):
    """Download and decode the pool. Returns (names, keys, sha256s, PIL images)."""
    base = pool_prefix(collection)
    listing = [(k, s) for k, s in store.list(base) if images.is_image_key(k)]
    if not listing:
        raise PoolError(f"no images under pool/{collection}/: upload images first (the 'upload' command)")
    too_big = [k for k, s in listing if s > images.MAX_IMAGE_BYTES]
    for k in too_big:
        log(f"skip {k[len(base):]}: larger than {images.MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
    listing = [(k, s) for k, s in listing if s <= images.MAX_IMAGE_BYTES]
    progress = Progress("download pool", len(listing), "images")

    def fetch(rel: str) -> bytes:
        data = store.get(rel)
        progress.update()
        return data

    with ThreadPoolExecutor(max_workers=workers) as ex:
        blobs = list(ex.map(fetch, [k for k, _ in listing]))
    progress.done()
    names, keys, shas, ims = [], [], [], []
    for (rel, _), data in zip(listing, blobs):
        name = rel[len(base):]
        try:
            ims.append(images.decode_image(data, image_size))
        except images.ImageRejected as e:
            log(f"skip {name}: {e}")
            continue
        names.append(name)
        keys.append(store.full(rel))
        shas.append(sha256_hex(data))
    if not ims:
        raise PoolError(f"no decodable images under pool/{collection}/")
    return names, keys, shas, ims


def embed_collection(store: B2Store, collection: str, model_name: str, cfg: model.TrainConfig,
                     device, reuse_checkpoint: bool = False,
                     shard_rows: int = DEFAULT_SHARD_ROWS) -> dict:
    """Train SimCLR on the pool (or reuse the stored checkpoint), embed it, write shards + index."""
    names, keys, shas, ims = load_pool(store, collection, cfg.image_size)
    base = emb_prefix(collection, model_name)
    if reuse_checkpoint:
        net, cfg = model.load_checkpoint(store.get(base + "checkpoint.pt"), model_name)
        net = net.to(device)
        log("embed: reusing the stored checkpoint (no training)")
        ckpt = {"key": store.full(base + "checkpoint.pt")}
    else:
        log(f"train: SimCLR from scratch on {len(ims)} images, device {device.type}")
        net = model.train_simclr(ims, cfg, device)
        ckpt = store.put(base + "checkpoint.pt", model.checkpoint_bytes(net, cfg, model_name))
    emb = model.embed_images(net, ims, device, cfg.image_size)
    shard_list = []
    progress = Progress("write shards", (len(names) + shard_rows - 1) // shard_rows, "shards")
    for n, i in enumerate(range(0, len(names), shard_rows)):
        data = shards.embeddings_to_parquet(names[i:i + shard_rows], keys[i:i + shard_rows],
                                            shas[i:i + shard_rows], emb[i:i + shard_rows])
        entry = store.put(f"{base}shard-{n:05d}.parquet", data, "application/vnd.apache.parquet")
        shard_list.append({"key": entry["key"], "rows": min(shard_rows, len(names) - i),
                           "size": entry["size"], "sha256": entry["sha256"]})
        progress.update()
    progress.done()
    index = {
        "collection": collection,
        "model": model_name,
        "embedding_dim": int(emb.shape[1]),
        "images": len(names),
        "device": device.type,
        "train_config": vars(cfg),
        "checkpoint": {"key": ckpt["key"], "sha256": ckpt.get("sha256")},
        "shards": shard_list,
        "created_at": _now(),
    }
    # Written last: readers only trust shards the index lists, so an interrupted run
    # never leaves a half-written embedding set that a later step would use.
    store.put_json(base + "index.json", index)
    log(f"embed: {len(names)} embeddings in {len(shard_list)} shard(s)")
    return index


def read_embeddings(store: B2Store, collection: str, model_name: str):
    """(names, keys, sha256s, embeddings) from the shards listed in index.json, SHA-256 checked."""
    base = emb_prefix(collection, model_name)
    try:
        index = json.loads(store.get(base + "index.json"))
    except PoolError:
        raise PoolError(
            f"no embeddings for collection {collection!r} and model {model_name!r}: run 'embed' first"
        ) from None
    names, keys, shas, embs = [], [], [], []
    for s in index["shards"]:
        data = store.get_full(s["key"])
        if sha256_hex(data) != s["sha256"]:
            raise VerificationError("an embedding shard does not match the SHA-256 in index.json; rerun 'embed'")
        n, k, h, e = shards.parquet_to_embeddings(data)
        names += n
        keys += k
        shas += h
        embs.append(e)
    if not names:
        raise PoolError("the embedding index lists no rows; rerun 'embed'")
    return names, keys, shas, np.concatenate(embs)


# ---- select -------------------------------------------------------------------------

def previous_selected(store: B2Store, collection: str, round_name: str) -> set[str]:
    """Image names chosen by every other round of this collection."""
    out: set[str] = set()
    base = f"selected/{collection}/"
    for rel, _ in store.list(base):
        parts = rel[len(base):].split("/")
        if len(parts) == 2 and parts[1] == "subset.parquet" and parts[0] != round_name:
            out |= {r["name"] for r in shards.parquet_to_rows(store.get(rel))}
    return out


def select_round(store: B2Store, collection: str, model_name: str, round_name: str, budget: int,
                 expires: int = DEFAULT_EXPIRES, pca_dims: int = selection.DEFAULT_PCA_DIMS) -> dict:
    """Pick `budget` images by farthest-point sampling; write subset.parquet and manifest.json."""
    if budget < 1:
        raise ConfigError("--budget must be at least 1")
    names, keys, shas, emb = read_embeddings(store, collection, model_name)
    earlier = previous_selected(store, collection, round_name)
    initial = [i for i, n in enumerate(names) if n in earlier]
    if len(initial) >= len(names):
        raise PoolError("every image in the pool was already selected in an earlier round")
    space = selection.selection_space(emb, pca_dims)
    picks, dists = selection.farthest_point_sampling(space, budget, initial)
    rows = [{"rank": r + 1, "name": names[i], "key": keys[i], "sha256": shas[i],
             "fps_distance": float(d)} for r, (i, d) in enumerate(zip(picks, dists))]
    base = sel_prefix(collection, round_name)
    store.put(base + "subset.parquet", shards.subset_to_parquet(rows), "application/vnd.apache.parquet")
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires)
    manifest = {
        "collection": collection,
        "round": round_name,
        "model": model_name,
        "created_at": _now(),
        "expires_at": expires_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "count": len(rows),
        "items": [{"rank": r["rank"], "name": r["name"], "key": r["key"], "sha256": r["sha256"],
                   "url": store.presign_get(r["key"], expires)} for r in rows],
    }
    store.put_json(base + "manifest.json", manifest)
    log(f"select: {len(rows)} of {len(names) - len(initial)} candidate images "
        f"({len(initial)} already selected in earlier rounds)")
    return {"rows": rows, "pool_size": len(names), "earlier": len(initial)}


# ---- report ---------------------------------------------------------------------------

def report_round(store: B2Store, collection: str, model_name: str, round_name: str,
                 labels: dict[str, str] | None, trials: int = 1000, seed: int = 0) -> dict:
    """Pool size, subset size and class coverage versus seeded random subsets of the same size."""
    names, _, _, _ = read_embeddings(store, collection, model_name)
    base = sel_prefix(collection, round_name)
    try:
        rows = shards.parquet_to_rows(store.get(base + "subset.parquet"))
    except PoolError:
        raise PoolError(f"no selection for round {round_name!r}: run 'select' first") from None
    earlier = previous_selected(store, collection, round_name)
    candidates = [n for n in names if n not in earlier]
    chosen = [r["name"] for r in rows]
    report = {
        "collection": collection,
        "round": round_name,
        "model": model_name,
        "pool_size": len(names),
        "candidates": len(candidates),
        "subset_size": len(chosen),
        "selection_method": "farthest-point sampling on lightly SimCLR embeddings",
        "created_at": _now(),
    }
    if labels:
        known = [n for n in candidates if n in labels]
        rnd = selection.random_baseline(known, len(chosen), labels, trials, seed)
        fps = selection.classes_covered(chosen, labels)
        report["class_coverage"] = {
            "check_set_size": len(known),
            "classes_in_check_set": len({labels[n] for n in known}),
            "selected_classes_covered": fps,
            "selected_class_counts": selection.class_counts(chosen, labels),
            "random_trials": trials,
            "random_seed": seed,
            "random_mean_classes_covered": round(float(np.mean(rnd)), 3),
            "random_std": round(float(np.std(rnd)), 3),
            "random_min": int(np.min(rnd)),
            "random_max": int(np.max(rnd)),
            "share_of_random_trials_below_selection": round(float(np.mean(np.array(rnd) < fps)), 3),
        }
    else:
        report["class_coverage"] = None
    store.put_json(report_key(round_name), report)
    return report


def format_report(r: dict) -> str:
    lines = [
        f"selection report: collection {r['collection']}, round {r['round']}, model {r['model']}",
        f"  pool size:               {r['pool_size']} images ({r['candidates']} not selected in earlier rounds)",
        f"  subset size:             {r['subset_size']} images",
    ]
    c = r.get("class_coverage")
    if c:
        lines += [
            f"  labeled check set:       {c['check_set_size']} images, {c['classes_in_check_set']} classes",
            f"  classes covered (FPS):   {c['selected_classes_covered']} of {c['classes_in_check_set']}",
            f"  classes covered (random): mean {c['random_mean_classes_covered']} "
            f"(std {c['random_std']}, min {c['random_min']}, max {c['random_max']}, "
            f"{c['random_trials']} seeded subsets of the same size)",
            f"  random subsets below FPS: {c['share_of_random_trials_below_selection'] * 100:.1f}%",
        ]
    else:
        lines.append("  class coverage:          not computed (no --labels check set given)")
    return "\n".join(lines)


# ---- verify and cleanup ------------------------------------------------------------------

def verify_ledger(store: B2Store, ledger: Ledger, workers: int = 16) -> list[dict]:
    """Read back every object the ledger says was written; compare size and SHA-256."""
    written = ledger.written()
    if not written:
        raise PoolError("the run ledger records no writes")
    progress = Progress("read back", len(written), "objects")

    def check(item):
        key, e = item
        data = store.get_full(key)
        got = sha256_hex(data)
        progress.update()
        return {"key": store.rel(key), "size": len(data), "sha256": got,
                "match": len(data) == e["size"] and got == e["sha256"]}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(check, sorted(written.items())))
    progress.done()
    bad = [r["key"] for r in out if not r["match"]]
    if bad:
        raise VerificationError(f"{len(bad)} object(s) differ from what the run wrote, first: {bad[0]}")
    return out


def verify_manifest_links(store: B2Store, collection: str, round_name: str) -> int:
    """GET every presigned link in the manifest; the bytes must equal the stored object."""
    manifest = json.loads(store.get(sel_prefix(collection, round_name) + "manifest.json"))
    progress = Progress("check links", len(manifest["items"]), "links")

    def check(item):
        try:
            with urllib.request.urlopen(item["url"], timeout=30) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            raise VerificationError(f"manifest link for rank {item['rank']} returned HTTP {e.code}") from None
        except OSError:
            raise VerificationError(f"manifest link for rank {item['rank']} could not be fetched") from None
        stored = store.get_full(item["key"])
        if body != stored or sha256_hex(body) != item["sha256"]:
            raise VerificationError(f"manifest link for rank {item['rank']} returned different bytes")
        progress.update()

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(check, manifest["items"]))
    progress.done()
    return len(manifest["items"])


def cleanup(store: B2Store, ledger: Ledger) -> dict:
    """Delete exactly the keys the ledger names, then confirm none of them remain."""
    keys = ledger.keys()
    if keys:
        store.delete_exact(keys)
    parents = sorted({k.rsplit("/", 1)[0] + "/" if "/" in k else "" for k in keys})
    still = set()
    for parent in parents:
        still |= {k for k, _ in store.list_full(parent)}
    out = {"deleted": len(keys), "remaining": len(still & set(keys))}
    if store.prefix:
        out["under_prefix"] = len(store.list(""))
    return out


# ---- demo --------------------------------------------------------------------------------

def run_demo(store: B2Store, workdir: Path, nonce: str, n_images: int, budget: int,
             cfg: model.TrainConfig, device, keep: bool, expires: int = DEFAULT_EXPIRES,
             trials: int = 1000) -> dict:
    """The whole flow on EuroSAT under the run prefix; cleans up unless keep."""
    run_dir = workdir / "runs" / nonce
    if run_dir.exists() or store.any_object():
        raise PrefixInUseError(
            f"nonce {nonce} was already used (a run prefix is never reused); omit NONCE for a fresh one"
        )
    run_dir.mkdir(parents=True)
    ledger = Ledger(run_dir / "ledger.jsonl")
    store.ledger = ledger
    log(f"run: nonce {nonce}, {n_images} EuroSAT images, budget {budget}, device {device.type}")
    archive = dataset.ensure_eurosat(workdir / "datasets")
    images_dir, labels_csv = dataset.build_balanced_pool(
        archive, n_images, 0, workdir / "pools" / f"eurosat-{n_images}-seed0")
    labels = dataset.read_labels(labels_csv)
    collection, model_name, round_name = "eurosat", "simclr-resnet18", "round-001"
    ok = False
    try:
        upload_pool(store, images_dir, collection)
        embed_collection(store, collection, model_name, cfg, device)
        select_round(store, collection, model_name, round_name, budget, expires)
        report = report_round(store, collection, model_name, round_name, labels, trials)
        links = verify_manifest_links(store, collection, round_name)
        checked = verify_ledger(store, ledger)
        log(f"verify: {len(checked)} objects read back, bytes and SHA-256 match; {links} manifest links resolve")
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        ok = True
        return report
    finally:
        if keep:
            log(f"keep: objects stay under the run prefix; remove them with: make cleanup NONCE={nonce}")
        else:
            try:
                res = cleanup(store, ledger)
                log(f"cleanup: deleted {res['deleted']} keys this run wrote; {res['remaining']} remain")
            except Exception as e:  # report and keep the original outcome
                log(f"cleanup failed ({e}); rerun: make cleanup NONCE={nonce}")
                if ok:
                    raise
