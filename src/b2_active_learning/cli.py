"""Command line: `lightly-b2-select <command>`. Run with --help for the full list."""

import argparse
import json
import sys
from pathlib import Path

from . import dataset, model, pipeline, selection
from .config import load_config
from .errors import INTERRUPTED_EXIT_CODE, ConfigError, SampleError, VerificationError
from .progress import Progress, log, startup_step
from .storage import MAX_PRESIGN_SECONDS, B2Store, Ledger, make_s3_client

WORKDIR = Path(".local")


def _store(args, ledger_required: bool = False) -> B2Store:
    cfg = load_config()
    if getattr(args, "nonce", None):
        if args.prefix:
            raise ConfigError("use either --nonce or --prefix, not both")
        ledger_path = WORKDIR / "runs" / args.nonce / "ledger.jsonl"
        ledger = Ledger(ledger_path)
        prefix = pipeline.run_prefix(args.nonce, ledger)
    else:
        prefix = args.prefix or ""
        ledger_path = Path(args.ledger) if getattr(args, "ledger", None) else None
        ledger = Ledger(ledger_path) if ledger_path else None
    if ledger_required and ledger_path is None:
        raise ConfigError("give --nonce or --ledger so the command knows which keys a run wrote")
    if ledger_required and not ledger_path.is_file():
        raise ConfigError("no ledger found for that run (check the nonce or --ledger path)")
    return B2Store(make_s3_client(cfg), cfg.bucket, prefix, ledger)


def _train_cfg(args) -> model.TrainConfig:
    if args.epochs < 1 or args.batch_size == 1 or args.batch_size < 0 or args.image_size < 16:
        raise ConfigError("--epochs must be >= 1, --batch-size 0 (auto) or >= 2, --image-size >= 16")
    return model.TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                             image_size=args.image_size, seed=args.seed,
                             orientation=args.orientation or model.DEFAULT_ORIENTATION)


def _expires(value: str) -> int:
    v = int(value)
    if not 1 <= v <= MAX_PRESIGN_SECONDS:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_PRESIGN_SECONDS} seconds (7 days)")
    return v


def cmd_prepare(args):
    if args.images < 1:
        raise ConfigError("--images must be at least 1")
    archive = dataset.ensure_eurosat(WORKDIR / "datasets")
    images_dir, labels = dataset.build_balanced_pool(archive, args.images, args.seed, Path(args.out))
    n = len(dataset.read_labels(labels))
    log(f"prepare: {n} images (seed {args.seed}) in {images_dir}, check-set labels in {labels}")


def cmd_upload(args):
    n = pipeline.upload_pool(_store(args), Path(args.source), pipeline.check_name(args.collection, "--collection"))
    log(f"upload: {n} images written to pool/{args.collection}/")


def cmd_embed(args):
    store = _store(args)
    device = model.pick_device(args.device)
    pipeline.embed_collection(store, pipeline.check_name(args.collection, "--collection"), args.model,
                              _train_cfg(args), device, reuse_checkpoint=args.reuse_checkpoint,
                              expected_orientation=args.orientation)


def cmd_select(args):
    store = _store(args)
    pipeline.select_round(store, pipeline.check_name(args.collection, "--collection"), args.model,
                          pipeline.check_name(args.round, "--round"), args.budget, args.expires,
                          args.pca_dims)
    log(f"select: wrote selected/{args.collection}/{args.round}/subset.parquet and manifest.json "
        "(links are in the manifest, never printed)")


def _at_least_one(**values) -> None:
    for name, value in values.items():
        if value < 1:
            raise ConfigError(f"--{name} must be at least 1")


def cmd_report(args):
    _at_least_one(trials=args.trials)
    store = _store(args)
    labels = dataset.read_labels(Path(args.labels)) if args.labels else None
    rep = pipeline.report_round(store, pipeline.check_name(args.collection, "--collection"), args.model,
                                pipeline.check_name(args.round, "--round"), labels, args.trials)
    print(pipeline.format_report(rep))


def cmd_verify(args):
    store = _store(args, ledger_required=True)
    rows = pipeline.verify_ledger(store, store.ledger, raise_on_mismatch=False)
    bad = [r for r in rows if not r["match"]]
    shown = rows if args.all else bad
    if args.json:
        print(json.dumps(shown, indent=2))
    else:
        for r in shown:
            print(f"{r['key']}  {r['size']}  {r['sha256']}  match={'yes' if r['match'] else 'no'}")
    log(f"verify: {len(rows)} objects read back; {len(rows) - len(bad)} match the run ledger in size "
        f"and SHA-256, {len(bad)} differ" + ("" if args.all or not rows else " (--all lists every object)"))
    if store.prefix:
        with Progress("verify: list run prefix", None, "objects listed") as p:
            listed = dict(store.list("", on_page=p.update))
            p.done()
        extra = sorted(set(listed) - {r["key"] for r in rows})
        log(f"verify: list_objects_v2 shows {len(listed)} objects under the run prefix, "
            f"{len(extra)} not in the ledger")
        with Progress("verify: list versions", None, "versions and delete markers listed") as p:
            versions, markers = store.list_versions_full(store.prefix, on_page=p.set)
            p.done()
        recorded = set(store.ledger.versions())
        log(f"verify: list_object_versions shows {len(versions)} versions and {len(markers)} delete "
            f"markers under the run prefix; {len(set(versions) - recorded)} versions not in the ledger, "
            f"{len(recorded - set(versions))} ledger versions missing")
    if bad:
        raise VerificationError(f"{len(bad)} object(s) differ from what the run wrote, first: {bad[0]['key']}")


def cmd_cleanup(args):
    store = _store(args, ledger_required=True)
    print(pipeline.format_cleanup(pipeline.cleanup(store, store.ledger)))


def cmd_demo(args):
    # validate every numeric option before any download or upload
    _at_least_one(images=args.images, budget=args.budget, trials=args.trials)
    train = _train_cfg(args)
    nonce = args.nonce = args.nonce or pipeline.new_nonce()
    cfg = load_config()
    startup_step("opening the B2 client")
    store = B2Store(make_s3_client(cfg), cfg.bucket, pipeline.run_prefix(nonce))
    startup_step("checking the compute device")
    device = model.pick_device(args.device)
    rep = pipeline.run_demo(store, WORKDIR, nonce, args.images, args.budget, train,
                            device, args.keep, args.expires, args.trials)
    print(pipeline.format_report(rep))


def _common(p, ledger=True):
    p.add_argument("--prefix", default="", help="key prefix for every object (default: none)")
    p.add_argument("--nonce", help=f"work inside the test/demo run {pipeline.RUN_ROOT}<nonce>/ and "
                   "append to its ledger (continues that run; only 'demo' refuses a used nonce)")
    if ledger:
        p.add_argument("--ledger", help="local JSONL file that records every key written (for cleanup)")


def _training(p, epochs: int, with_model: bool = True):
    if with_model:
        p.add_argument("--model", default="simclr-resnet18", choices=model.MODEL_NAMES)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    p.add_argument("--epochs", type=int, default=epochs, help="SimCLR training epochs")
    p.add_argument("--batch-size", type=int, default=0,
                   help="training batch size (default 0 = auto: min(256, max(32, pool size / 4)))")
    p.add_argument("--image-size", type=int, default=64, help="images are resized to this square size")
    p.add_argument("--orientation", choices=model.ORIENTATIONS, default=None,
                   help="free for images with no fixed up (training default), upright to preserve vertical orientation")
    p.add_argument("--seed", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lightly-b2-select",
        description="Choose which images to label first: lightly SimCLR embeddings and "
                    "farthest-point sampling over an unlabeled image pool in Backblaze B2.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-eurosat", help="download EuroSAT (SHA-256 checked) and build a balanced local pool")
    p.add_argument("--images", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(WORKDIR / "pools" / "eurosat"))
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("upload", help="upload a local folder of images to pool/<collection>/")
    _common(p)
    p.add_argument("--source", required=True)
    p.add_argument("--collection", required=True)
    p.set_defaults(func=cmd_upload)

    p = sub.add_parser("embed", help="train SimCLR on the pool from scratch, embed it, write Parquet shards")
    _common(p)
    p.add_argument("--collection", required=True)
    _training(p, epochs=30)
    p.add_argument("--reuse-checkpoint", action="store_true",
                   help="embed using the stored checkpoint; an explicit --orientation must match its saved mode")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("select", help="farthest-point sampling; writes subset.parquet and a presigned manifest")
    _common(p)
    p.add_argument("--collection", required=True)
    p.add_argument("--model", default="simclr-resnet18", choices=model.MODEL_NAMES)
    p.add_argument("--round", required=True)
    p.add_argument("--budget", type=int, required=True, help="how many images to select")
    p.add_argument("--expires", type=_expires, default=pipeline.DEFAULT_EXPIRES,
                   help="presigned link lifetime in seconds (default 86400, max 604800)")
    p.add_argument("--pca-dims", type=int, default=selection.DEFAULT_PCA_DIMS,
                   help="principal components used for distances (0 = all dimensions)")
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("report", help="write reports/<round>.json and print it")
    _common(p)
    p.add_argument("--collection", required=True)
    p.add_argument("--model", default="simclr-resnet18", choices=model.MODEL_NAMES)
    p.add_argument("--round", required=True)
    p.add_argument("--labels", help="labeled check set: CSV with a name,label header. Without it "
                   "the report has no class coverage, and an existing report of the round that has "
                   "class coverage is refused, never overwritten (nothing is changed)")
    p.add_argument("--trials", type=int, default=1000, help="seeded random subsets for the baseline")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("verify", help="read back every object a run wrote; compare size and SHA-256")
    _common(p)
    p.add_argument("--json", action="store_true")
    p.add_argument("--all", action="store_true",
                   help="list every object with its size and SHA-256 (default: only mismatches)")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("cleanup", help="delete exactly the keys a run wrote (from its ledger)")
    _common(p)
    p.set_defaults(func=cmd_cleanup)

    p = sub.add_parser("demo", help=f"the whole flow on EuroSAT under {pipeline.RUN_ROOT}<nonce>/")
    p.add_argument("--nonce", help="run nonce (default: a fresh <UTC time>-<4 hex>)")
    p.add_argument("--images", type=int, default=3000)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--keep", action="store_true", help="keep the objects for inspection")
    p.add_argument("--expires", type=_expires, default=pipeline.DEFAULT_EXPIRES)
    p.add_argument("--trials", type=int, default=1000)
    _training(p, epochs=30, with_model=False)
    p.set_defaults(func=cmd_demo)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
        return 0
    except SampleError as e:
        log(f"error: {e}")
        return e.exit_code
    except KeyboardInterrupt:
        if args.command == "demo":
            log(f"interrupted: a demo nonce is never reused. If the cleanup line above does not "
                f"show 0 left, run: make cleanup NONCE={args.nonce}; then start a new run "
                f"(make demo without NONCE)")
        else:
            log("interrupted: nothing half-written is used by later steps; rerun the same command "
                "(with --nonce it continues that run's ledger, so cleanup still covers everything)")
        return INTERRUPTED_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
