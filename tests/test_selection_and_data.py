"""Farthest-point sampling, Parquet shards, the dataset download and pool builder (offline)."""

import hashlib
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from b2_active_learning import dataset, selection, shards
from b2_active_learning.errors import DatasetError


def clusters(n_clusters=6, per=30, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim)) * 5
    x = np.concatenate([c + rng.normal(size=(per, dim)) * 0.3 for c in centers])
    labels = np.repeat(np.arange(n_clusters), per)
    return x, labels


def test_fps_picks_one_point_per_cluster_first():
    x, y = clusters()
    picks, dists = selection.farthest_point_sampling(x, 6)
    assert len(set(picks)) == 6
    assert len(set(y[picks])) == 6
    assert dists[0] == 0.0 and all(d > 0 for d in dists[1:])


def test_fps_is_deterministic_and_respects_earlier_rounds():
    x, _ = clusters()
    a, _ = selection.farthest_point_sampling(x, 10)
    b, _ = selection.farthest_point_sampling(x, 10)
    assert a == b
    c, _ = selection.farthest_point_sampling(x, 10, initial=a)
    assert not set(a) & set(c)


def test_fps_budget_larger_than_pool_returns_all_remaining():
    x, _ = clusters(2, 3)
    picks, _ = selection.farthest_point_sampling(x, 100, initial=[0])
    assert sorted(picks) == list(range(1, 6))


def test_selection_space_reduces_dimensions():
    x, _ = clusters(dim=64)
    assert selection.selection_space(x, 8).shape == (len(x), 8)
    assert selection.selection_space(x, 0).shape == (len(x), 64)


def test_random_baseline_is_seeded():
    names = [f"n{i}" for i in range(100)]
    labels = {n: str(i % 10) for i, n in enumerate(names)}
    a = selection.random_baseline(names, 10, labels, 50, seed=1)
    assert a == selection.random_baseline(names, 10, labels, 50, seed=1)
    assert all(1 <= v <= 10 for v in a)


def test_embedding_shard_round_trip():
    emb = np.random.default_rng(0).normal(size=(5, 8)).astype(np.float32)
    data = shards.embeddings_to_parquet(list("abcde"), [f"k/{c}" for c in "abcde"], ["0" * 64] * 5, emb)
    names, keys, shas, back = shards.parquet_to_embeddings(data)
    assert names == list("abcde") and keys[0] == "k/a"
    np.testing.assert_array_equal(back, emb)


def _fake_archive(path, per_class=6):
    with zipfile.ZipFile(path, "w") as z:
        for c in ("Forest", "River", "SeaLake"):
            for i in range(per_class):
                buf = io.BytesIO()
                Image.new("RGB", (64, 64), (i, 0, 0)).save(buf, "JPEG")
                z.writestr(f"EuroSAT_RGB/{c}/{c}_{i}.jpg", buf.getvalue())
        z.writestr("EuroSAT_RGB/../../evil.jpg", b"x")  # never extracted: not in the expected layout


def test_balanced_pool_uses_neutral_names_and_separate_labels(tmp_path):
    archive = tmp_path / "a.zip"
    _fake_archive(archive)
    images_dir, labels_csv = dataset.build_balanced_pool(archive, 9, 0, tmp_path / "pool")
    files = sorted(p.name for p in images_dir.iterdir())
    assert len(files) == 9 and all(f.startswith("tile-") for f in files)
    labels = dataset.read_labels(labels_csv)
    assert sorted(labels) == files
    assert sorted(set(labels.values())) == ["Forest", "River", "SeaLake"]
    assert list(labels.values()).count("River") == 3
    assert not (tmp_path / "evil.jpg").exists()


def test_download_checksum_mismatch_keeps_nothing(tmp_path):
    src = tmp_path / "src.zip"
    src.write_bytes(b"not the dataset")
    cache = tmp_path / "cache"
    with pytest.raises(DatasetError):
        dataset.ensure_eurosat(cache, url=src.as_uri(), expected_sha256="0" * 64,
                               expected_size=len(b"not the dataset"))
    assert list(cache.iterdir()) == []


def test_download_with_matching_checksum_is_kept(tmp_path):
    src = tmp_path / "src.zip"
    src.write_bytes(b"dataset bytes")
    digest = hashlib.sha256(b"dataset bytes").hexdigest()
    path = dataset.ensure_eurosat(tmp_path / "cache", url=src.as_uri(), expected_sha256=digest,
                                  expected_size=13)
    assert path.read_bytes() == b"dataset bytes"
    # a cached file that no longer matches is reported, not silently used
    path.write_bytes(b"tampered bytes")
    with pytest.raises(DatasetError):
        dataset.ensure_eurosat(tmp_path / "cache", url=src.as_uri(), expected_sha256=digest,
                               expected_size=13)
