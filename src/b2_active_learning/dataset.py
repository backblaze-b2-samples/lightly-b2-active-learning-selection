"""EuroSAT RGB demo data: pinned download, SHA-256 check, balanced local pool.

EuroSAT (Helber et al., MIT license) is only demo data. The pool files get
neutral names (tile-00042.jpg) so nothing in a key reveals the class; the
classes go to a separate labels CSV used ONLY as the labeled check set for the
coverage report, never by selection.
"""

import csv
import hashlib
import json
import os
import random
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

from .errors import ConfigError, DatasetError
from .progress import Progress

EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EUROSAT_SIZE = 94_658_721
EUROSAT_SHA256 = "b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90"
EUROSAT_ZIP = "EuroSAT_RGB.zip"
_MEMBER = re.compile(r"^EuroSAT_RGB/([A-Za-z]+)/[A-Za-z]+_[0-9]+\.jpg$")
_MAX_MEMBER_BYTES = 1024 * 1024


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_eurosat(cache_dir: Path, url: str = EUROSAT_URL, expected_sha256: str = EUROSAT_SHA256,
                   expected_size: int = EUROSAT_SIZE) -> Path:
    """Return the verified archive, downloading it once into cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / EUROSAT_ZIP
    if path.is_file():
        if path.stat().st_size == expected_size and file_sha256(path) == expected_sha256:
            return path
        raise DatasetError(
            f"{path.name} in the dataset cache does not match the pinned SHA-256; "
            "delete it and rerun to download a fresh copy"
        )
    part = path.with_suffix(".zip.part")
    req = urllib.request.Request(url, headers={"User-Agent": "lightly-b2-active-learning-selection"})
    with Progress("download EuroSAT", expected_size // (1024 * 1024), "MiB") as progress:
        h = hashlib.sha256()
        size = 0
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                last_mib = 0
                for chunk in iter(lambda: resp.read(1 << 16), b""):
                    out.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
                    mib = size // (1024 * 1024)
                    if mib > last_mib:
                        progress.update(mib - last_mib)
                        last_mib = mib
        except OSError as e:
            part.unlink(missing_ok=True)
            raise DatasetError(f"could not download EuroSAT ({type(e).__name__}); check your network and rerun") from None
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        progress.done()
    if size != expected_size or h.hexdigest() != expected_sha256:
        part.unlink(missing_ok=True)
        raise DatasetError("downloaded EuroSAT archive failed its size or SHA-256 check; nothing was kept")
    os.replace(part, path)
    return path


def build_balanced_pool(zip_path: Path, count: int, seed: int, out_dir: Path) -> tuple[Path, Path]:
    """Extract `count` images, balanced across classes, to out_dir/images with neutral names.

    Returns (images_dir, labels_csv). Reuses an earlier extraction only when its pool.json
    records the same count, seed and archive; otherwise rebuilds it.
    """
    if count < 1:
        raise ConfigError("--images must be at least 1")
    images_dir, labels_csv, meta_path = out_dir / "images", out_dir / "labels.csv", out_dir / "pool.json"
    meta = {"count": count, "seed": seed, "archive_sha256": EUROSAT_SHA256}
    if out_dir.exists():
        try:
            if json.loads(meta_path.read_text()) == meta and labels_csv.is_file() and images_dir.is_dir():
                return images_dir, labels_csv
        except (OSError, ValueError):
            pass
        ours = meta_path.is_file() or labels_csv.is_file() or not any(out_dir.iterdir())
        if not ours:
            raise ConfigError(f"--out {out_dir.name} exists and is not a pool made by prepare-eurosat; "
                              "choose a new folder")
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise DatasetError("the EuroSAT archive is not a valid zip; delete it and rerun") from None
    by_class: dict[str, list[zipfile.ZipInfo]] = {}
    with zf:
        for info in zf.infolist():
            m = _MEMBER.match(info.filename)
            if m and info.file_size <= _MAX_MEMBER_BYTES:
                by_class.setdefault(m.group(1), []).append(info)
        classes = sorted(by_class)
        if not classes:
            raise DatasetError("the EuroSAT archive has no images in the expected layout")
        rng = random.Random(seed)
        per_class = {c: count // len(classes) for c in classes}
        for c in classes[: count % len(classes)]:
            per_class[c] += 1
        picked: list[tuple[zipfile.ZipInfo, str]] = []
        for c in classes:
            members = sorted(by_class[c], key=lambda i: i.filename)
            if per_class[c] > len(members):
                raise DatasetError(f"--images {count} needs more images per class than EuroSAT has")
            picked += [(m, c) for m in rng.sample(members, per_class[c])]
        rng.shuffle(picked)  # file order says nothing about the class
        tmp = out_dir.with_name(out_dir.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "images").mkdir(parents=True)
        with Progress("prepare pool", len(picked), "images") as progress:
            rows = []
            for i, (info, label) in enumerate(picked):
                name = f"tile-{i:05d}.jpg"  # our own name: archive paths never reach the filesystem
                (tmp / "images" / name).write_bytes(zf.read(info))
                rows.append((name, label))
                progress.update()
            progress.done()
    with open(tmp / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "label"])
        w.writerows(rows)
    (tmp / "pool.json").write_text(json.dumps(meta, sort_keys=True) + "\n")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    return images_dir, labels_csv


def read_labels(path: Path) -> dict[str, str]:
    """name -> label from a CSV with a `name,label` header."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {"name", "label"} <= set(reader.fieldnames):
                raise ConfigError(f"{path.name}: the labels CSV needs a 'name,label' header")
            return {row["name"]: row["label"] for row in reader if row.get("name") and row.get("label")}
    except FileNotFoundError:
        raise ConfigError(f"labels file not found: {path.name}") from None
