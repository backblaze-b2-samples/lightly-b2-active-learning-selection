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
import stat
import tempfile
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


POOL_TOOL = "lightly-b2-active-learning-selection prepare-eurosat"
_TILE = re.compile(r"^tile-[0-9]{5}\.jpg$")


def _pool_meta(out_dir: Path) -> dict | None:
    """The pool.json this tool wrote in out_dir, or None (missing, a symlink, unreadable or foreign)."""
    meta_path = out_dir / "pool.json"
    if meta_path.is_symlink():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) and meta.get("tool") == POOL_TOOL else None


def _refuse_symlinks(out_dir: Path) -> None:
    if out_dir.is_symlink():
        raise ConfigError(f"--out {out_dir.name} is a symbolic link; choose a real folder "
                          "(nothing was changed)")


def _check_only_own_files(out_dir: Path) -> list[str]:
    """Raise unless out_dir holds only what prepare-eurosat writes; return the tile names.

    Symbolic links are never followed: out_dir, its images folder, labels.csv, pool.json and
    every tile must be the real folder or regular file this tool writes, else nothing changes.
    """
    _refuse_symlinks(out_dir)
    refused = ConfigError(f"--out {out_dir.name} holds files prepare-eurosat did not write "
                          "(or symbolic links); choose a new folder (nothing was changed)")
    tiles: list[str] = []
    with os.scandir(out_dir) as it:
        for e in it:
            if e.is_symlink():
                raise refused
            if e.name == "images" and e.is_dir(follow_symlinks=False):
                continue
            if e.name in ("labels.csv", "pool.json") and e.is_file(follow_symlinks=False):
                continue
            raise refused
    images_dir = out_dir / "images"
    if images_dir.is_dir() and not images_dir.is_symlink():
        with os.scandir(images_dir) as it:
            for e in it:
                if e.is_symlink() or not e.is_file(follow_symlinks=False) or not _TILE.match(e.name):
                    raise refused
                tiles.append(e.name)
    return tiles


def _remove_own_pool(out_dir: Path) -> None:
    """Delete a pool this tool built, file by file (never a recursive delete, never via a link)."""
    images_dir = out_dir / "images"
    tiles = _check_only_own_files(out_dir)
    for t in tiles:
        tile = images_dir / t
        if not stat.S_ISREG(os.lstat(tile).st_mode):  # changed since the check: stop untouched
            raise ConfigError(f"--out {out_dir.name} changed while it was being replaced; "
                              "check it by hand")
        os.unlink(tile)
    if images_dir.is_dir() and not images_dir.is_symlink():
        images_dir.rmdir()
    for name in ("labels.csv", "pool.json"):
        f = out_dir / name
        if f.exists() and not f.is_symlink() and f.is_file():
            os.unlink(f)
    out_dir.rmdir()


def build_balanced_pool(zip_path: Path, count: int, seed: int, out_dir: Path) -> tuple[Path, Path]:
    """Extract `count` images, balanced across classes, to out_dir/images with neutral names.

    Returns (images_dir, labels_csv). `out_dir` must be new, empty, or a pool this tool
    built (its pool.json carries the tool marker); anything else is refused untouched. A
    matching earlier pool (same count, seed and archive) is reused. The new pool is built in
    a fresh temporary folder created by this call beside out_dir, then moved into place.
    """
    if count < 1:
        raise ConfigError("--images must be at least 1")
    out_dir = Path(out_dir)
    images_dir, labels_csv = out_dir / "images", out_dir / "labels.csv"
    meta = {"tool": POOL_TOOL, "count": count, "seed": seed, "archive_sha256": EUROSAT_SHA256}
    _refuse_symlinks(out_dir)
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ConfigError(f"--out {out_dir.name} is a file, not a folder")
        existing = _pool_meta(out_dir)
        if existing is None and any(out_dir.iterdir()):
            raise ConfigError(f"--out {out_dir.name} is not empty and is not a pool made by "
                              "prepare-eurosat; choose a new folder (nothing was changed)")
        if existing is not None:
            _check_only_own_files(out_dir)  # refuse before building or reusing anything
        if existing == meta and labels_csv.is_file() and images_dir.is_dir():
            return images_dir, labels_csv
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise DatasetError("the EuroSAT archive is not a valid zip; delete it and rerun") from None
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.building-", dir=out_dir.parent))
    try:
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
                    raise ConfigError(f"--images {count} needs more images per class than EuroSAT has")
                picked += [(m, c) for m in rng.sample(members, per_class[c])]
            rng.shuffle(picked)  # file order says nothing about the class
            (tmp / "images").mkdir()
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
        (tmp / "pool.json").write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
        if out_dir.exists():
            if _pool_meta(out_dir) is not None:
                _remove_own_pool(out_dir)
            else:
                out_dir.rmdir()  # empty (checked above); fails safely if something appeared since
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # only the folder this call created
        raise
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
