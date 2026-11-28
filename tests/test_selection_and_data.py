"""Farthest-point sampling, Parquet shards, the dataset download and pool builder (offline)."""

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from b2_active_learning import dataset, selection, shards
from b2_active_learning.errors import ConfigError, DatasetError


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


def test_out_folder_with_a_labels_csv_and_user_files_is_refused_untouched(tmp_path):
    archive = tmp_path / "a.zip"
    _fake_archive(archive)
    out = tmp_path / "myframes"
    out.mkdir()
    (out / "labels.csv").write_text("name,label\nframe1.jpg,ok\n")
    (out / "my-notes.txt").write_text("keep me")
    with pytest.raises(ConfigError):
        dataset.build_balanced_pool(archive, 6, 0, out)
    assert sorted(p.name for p in out.iterdir()) == ["labels.csv", "my-notes.txt"]
    assert (out / "my-notes.txt").read_text() == "keep me"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.zip", "myframes"]  # no temp left behind


def test_pool_json_without_the_tool_marker_is_refused(tmp_path):
    archive = tmp_path / "a.zip"
    _fake_archive(archive)
    out = tmp_path / "pool"
    out.mkdir()
    (out / "pool.json").write_text('{"count": 6, "seed": 0}')
    with pytest.raises(ConfigError):
        dataset.build_balanced_pool(archive, 6, 0, out)
    assert (out / "pool.json").read_text() == '{"count": 6, "seed": 0}'


def test_a_sibling_tmp_folder_is_never_touched(tmp_path):
    archive = tmp_path / "a.zip"
    _fake_archive(archive)
    sibling = tmp_path / "pool.tmp"
    sibling.mkdir()
    (sibling / "user.txt").write_text("not ours")
    images_dir, _ = dataset.build_balanced_pool(archive, 6, 0, tmp_path / "pool")
    assert len(list(images_dir.iterdir())) == 6
    assert (sibling / "user.txt").read_text() == "not ours"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.zip", "pool", "pool.tmp"]


def test_own_pool_is_rebuilt_for_a_new_count_but_not_if_a_user_file_was_added(tmp_path):
    archive = tmp_path / "a.zip"
    _fake_archive(archive)
    out = tmp_path / "pool"
    dataset.build_balanced_pool(archive, 6, 0, out)
    images_dir, labels = dataset.build_balanced_pool(archive, 9, 0, out)
    assert len(list(images_dir.iterdir())) == 9 and len(dataset.read_labels(labels)) == 9
    assert json.loads((out / "pool.json").read_text())["tool"] == dataset.POOL_TOOL
    (out / "images" / "mine.png").write_bytes(b"user file")
    with pytest.raises(ConfigError):
        dataset.build_balanced_pool(archive, 12, 0, out)
    assert (out / "images" / "mine.png").read_bytes() == b"user file"
    assert len(list((out / "images").iterdir())) == 10  # 9 tiles plus the user file, all kept


def test_an_empty_out_folder_is_used_and_a_failed_build_leaves_no_temp_folder(tmp_path):
    out = tmp_path / "pool"
    out.mkdir()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("unrelated/file.txt", b"x")
    with pytest.raises(DatasetError):
        dataset.build_balanced_pool(bad, 6, 0, out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.zip", "pool"]
    archive = tmp_path / "a.zip"
    _fake_archive(archive)
    images_dir, _ = dataset.build_balanced_pool(archive, 3, 0, out)
    assert len(list(images_dir.iterdir())) == 3


def _own_pool_with_user_folder(tmp_path):
    archive = tmp_path / "a.zip"
    _fake_archive(archive)
    out = tmp_path / "pool"
    dataset.build_balanced_pool(archive, 6, 0, out)
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "tile-00000.jpg").write_bytes(b"user photo one")
    (mine / "tile-00001.jpg").write_bytes(b"user photo two")
    return archive, out, mine


def _user_files_survive(mine):
    assert (mine / "tile-00000.jpg").read_bytes() == b"user photo one"
    assert (mine / "tile-00001.jpg").read_bytes() == b"user photo two"


def test_symlinked_images_folder_is_refused_and_never_followed(tmp_path):
    archive, out, mine = _own_pool_with_user_folder(tmp_path)
    for t in (out / "images").iterdir():
        t.unlink()
    (out / "images").rmdir()
    (out / "images").symlink_to(mine, target_is_directory=True)
    for count in (6, 9):  # reuse and rebuild are both refused
        with pytest.raises(ConfigError, match="symbolic links"):
            dataset.build_balanced_pool(archive, count, 0, out)
    _user_files_survive(mine)
    assert (out / "images").is_symlink() and (out / "pool.json").is_file()


def test_symlinked_tile_is_refused_and_its_target_kept(tmp_path):
    archive, out, mine = _own_pool_with_user_folder(tmp_path)
    (out / "images" / "tile-00002.jpg").unlink()
    (out / "images" / "tile-00002.jpg").symlink_to(mine / "tile-00000.jpg")
    with pytest.raises(ConfigError, match="symbolic links"):
        dataset.build_balanced_pool(archive, 9, 0, out)
    _user_files_survive(mine)
    assert len(list((out / "images").iterdir())) == 6  # the pool itself is untouched too


def test_symlinked_out_folder_is_refused(tmp_path):
    archive, out, mine = _own_pool_with_user_folder(tmp_path)
    link = tmp_path / "pool-link"
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(ConfigError, match="symbolic link"):
        dataset.build_balanced_pool(archive, 9, 0, link)
    assert len(list((out / "images").iterdir())) == 6 and (out / "pool.json").is_file()
    user_link = tmp_path / "user-link"
    user_link.symlink_to(mine, target_is_directory=True)
    with pytest.raises(ConfigError, match="symbolic link"):
        dataset.build_balanced_pool(archive, 6, 0, user_link)
    _user_files_survive(mine)
