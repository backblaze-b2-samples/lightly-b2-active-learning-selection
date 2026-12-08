"""The whole workflow against an in-memory S3 stand-in, on CPU (offline, no credentials)."""

import _thread
import io
import json
import time
from dataclasses import replace

import pytest
import torch
from fakes import FakeS3
from lightly.transforms.rotation import RandomRotate
from lightly.transforms.torchvision_v2_compatibility import torchvision_transforms as T
from PIL import Image

from b2_active_learning import cli, model, pipeline, shards
from b2_active_learning.errors import PoolError, PrefixInUseError
from b2_active_learning.storage import B2Store, Ledger

COLL, MODEL = "demo", "simclr-resnet18"
TINY = model.TrainConfig(epochs=1, batch_size=8, image_size=32, seed=0)
CPU = torch.device("cpu")


def make_pool(path, n=12):
    path.mkdir()
    for i in range(n):
        Image.new("RGB", (40, 40), (20 * i % 255, 255 - 20 * i % 255, 7 * i % 255)).save(path / f"img-{i:02d}.png")
    (path / "notes.txt").write_text("ignored, not an image")
    return path


@pytest.fixture
def store(tmp_path):
    return B2Store(FakeS3(), "bucket", pipeline.run_prefix("test-nonce"), Ledger(tmp_path / "ledger.jsonl"))


def test_new_run_prefix():
    assert pipeline.run_prefix("test-nonce") == "lightly-b2-active-learning-selection/test-nonce/"


@pytest.mark.parametrize("orientation, probability", [("free", 0.5), ("upright", 0.0)])
def test_orientation_training_augmentations(orientation, probability):
    for view in model.ssl_transform(32, orientation=orientation).transforms:
        transforms = {type(transform): transform for transform in view.transform.transforms}
        assert transforms[T.RandomHorizontalFlip].p == 0.5
        assert transforms[T.RandomVerticalFlip].p == probability
        assert transforms[RandomRotate].prob == probability
        assert transforms[RandomRotate].angle == 90


def test_upright_orientation_is_saved_and_reused(tmp_path, store, monkeypatch, capsys):
    pipeline.upload_pool(store, make_pool(tmp_path / "pool", n=4), COLL)
    cfg = replace(TINY, orientation="upright")
    base = pipeline.emb_prefix(COLL, MODEL)

    pipeline.embed_collection(store, COLL, MODEL, cfg, CPU)
    data = store.get(base + "checkpoint.pt")
    checkpoint = torch.load(io.BytesIO(data), weights_only=True)
    assert checkpoint["train_config"]["orientation"] == "upright"
    assert json.loads(store.get(base + "index.json"))["train_config"]["orientation"] == "upright"
    assert "embed: starting (8 image views)" in capsys.readouterr().err

    monkeypatch.setattr(cli, "_store", lambda args: store)
    command = ["embed", "--collection", COLL, "--device", "cpu", "--reuse-checkpoint"]
    for flags in ([], ["--orientation", "upright"]):
        assert cli.main(command + flags) == 0
        assert json.loads(store.get(base + "index.json"))["train_config"]["orientation"] == "upright"
        assert "embed: starting (8 image views)" in capsys.readouterr().err

    index = store.get(base + "index.json")
    version_count = len(store.client.versions)
    assert cli.main(command + ["--orientation", "free"]) == 2
    errors = [line for line in capsys.readouterr().err.splitlines() if line.startswith("error:")]
    assert len(errors) == 1 and "--orientation free" in errors[0] and "upright" in errors[0]
    assert len(store.client.versions) == version_count
    assert store.get(base + "index.json") == index


def test_full_flow_two_rounds_then_exact_cleanup(tmp_path, store):
    s3 = store.client
    s3.seed("unrelated/keep-me.txt", b"someone else's object")
    assert pipeline.upload_pool(store, make_pool(tmp_path / "pool"), COLL) == 12
    index = pipeline.embed_collection(store, COLL, MODEL, TINY, CPU, shard_rows=5)
    assert index["images"] == 12 and len(index["shards"]) == 3
    r1 = pipeline.select_round(store, COLL, MODEL, "round-001", 4, expires=600)
    r2 = pipeline.select_round(store, COLL, MODEL, "round-002", 4, expires=600)
    n1 = {r["name"] for r in r1["rows"]}
    n2 = {r["name"] for r in r2["rows"]}
    assert len(n1) == 4 and len(n2) == 4 and not n1 & n2
    manifest = json.loads(store.get("selected/demo/round-001/manifest.json"))
    assert manifest["count"] == 4 and all("expires=600" in i["url"] for i in manifest["items"])
    labels = {f"img-{i:02d}.png": str(i % 3) for i in range(12)}
    rep = pipeline.report_round(store, COLL, MODEL, "round-002", labels, trials=20)
    assert rep["subset_size"] == 4 and rep["candidates"] == 8
    assert json.loads(store.get("reports/round-002.json"))["round"] == "round-002"
    # earlier rounds are the ones whose names sort before: round-001 keeps its baseline
    again = pipeline.report_round(store, COLL, MODEL, "round-001", labels, trials=20)
    assert again["candidates"] == 12
    # content type comes from the file extension
    assert {v["ContentType"] for v in s3.versions if v["Key"].endswith(".png")} == {"image/png"}
    # reuse the stored checkpoint (weights_only load) instead of training again
    pipeline.embed_collection(store, COLL, MODEL, TINY, CPU, reuse_checkpoint=True, shard_rows=5)
    checked = pipeline.verify_ledger(store, store.ledger)
    assert checked and all(c["match"] for c in checked)
    # only the S3 operations this sample uses (cleanup adds delete_objects and list_object_versions)
    assert set(s3.calls) <= {"put_object", "get_object", "list_objects_v2", "generate_presigned_url"}
    # shards, index and the round-001 report were overwritten: several versions per key
    assert len(store.ledger.versions()) > len(store.ledger.keys())
    res = pipeline.cleanup(store, store.ledger)
    assert res["deleted"] == len(store.ledger.versions()) and res["plain_deletes"] == 0
    assert res["versions_left"] == res["markers_left"] == res["objects_left"] == 0
    # every version is gone, no delete markers, and the unrelated object is untouched
    assert [(v["Key"], v["marker"]) for v in s3.versions] == [("unrelated/keep-me.txt", False)]
    # a repeat cleanup deletes nothing and says the versions were already gone
    again = pipeline.cleanup(store, store.ledger)
    assert again["deleted"] == 0 and again["already_gone"] == res["deleted"]
    assert "0 object versions" in pipeline.format_cleanup(again)


def test_interrupted_embed_leaves_no_index_and_rerun_works(tmp_path, store):
    pipeline.upload_pool(store, make_pool(tmp_path / "pool"), COLL)
    store.client.fail_put_on = "shard-00001"
    with pytest.raises(KeyboardInterrupt):
        pipeline.embed_collection(store, COLL, MODEL, TINY, CPU, shard_rows=5)
    with pytest.raises(PoolError, match="run 'embed' first"):
        pipeline.select_round(store, COLL, MODEL, "round-001", 3)
    # the interrupted key is in the ledger, so cleanup would cover it
    assert any(k.endswith("shard-00001.parquet") for k in store.ledger.keys())
    store.client.fail_put_on = None
    pipeline.embed_collection(store, COLL, MODEL, TINY, CPU, shard_rows=5)
    assert len(pipeline.select_round(store, COLL, MODEL, "round-001", 3)["rows"]) == 3


def test_interrupted_parallel_upload_stops_and_cleanup_leaves_nothing(tmp_path, store):
    s3 = store.client
    s3.put_delay = 0.01
    s3.on_put = lambda n: _thread.interrupt_main() if n == 10 else None  # Ctrl-C mid-upload
    with pytest.raises(KeyboardInterrupt):
        pipeline.upload_pool(store, make_pool(tmp_path / "pool", n=200), COLL, workers=8)
    written = len(s3.versions)
    assert 10 <= written < 200  # queued uploads were cancelled
    time.sleep(0.5)
    assert len(s3.versions) == written  # no worker kept uploading after the interrupt returned
    assert len(store.ledger.versions()) == written  # in-flight uploads finished and were recorded
    res = pipeline.cleanup(store, store.ledger)
    assert res["versions_left"] == res["markers_left"] == res["objects_left"] == 0
    assert s3.versions == []


def test_cleanup_covers_an_upload_cut_short(tmp_path, store):
    s3 = store.client
    store.ledger.record({"event": "intent", "key": store.full("pool/demo/cut.png")})
    s3.seed(store.full("pool/demo/cut.png"), b"written, but the response never arrived")
    res = pipeline.cleanup(store, store.ledger)
    assert res["deleted"] == 1 and res["versions_left"] == 0 and s3.versions == []


def test_cleanup_outside_a_run_prefix_never_sweeps(tmp_path):
    s3 = FakeS3()
    s3.seed("pool/demo/other.png", b"not ours")
    store = B2Store(s3, "bucket", "", Ledger(tmp_path / "l.jsonl"))
    store.put("pool/demo/ours.png", b"ours")
    store.ledger.record({"event": "intent", "key": "pool/demo/cut.png", "time": time.time()})
    s3.seed("pool/demo/cut.png", b"written, but the response never arrived")  # after the attempt
    res = pipeline.cleanup(store, store.ledger)
    assert res["remaining"] == 0 and res["plain_deletes"] == 0 and res["left_alone"] == []
    assert s3.objects == {"pool/demo/other.png": b"not ours"}
    assert not any(v["marker"] for v in s3.versions)  # versions deleted exactly, no delete markers


@pytest.mark.parametrize("prefix", ["", "lightly-b2-active-learning-selection/"])
def test_cut_short_upload_never_hides_another_writers_older_object(tmp_path, prefix):
    s3 = FakeS3()
    store = B2Store(s3, "bucket", prefix, Ledger(tmp_path / "l.jsonl"))
    key = store.full("pool/demo/shared.png")
    s3.seed(key, b"another writer's object", when=time.time() - 3600)
    # this run tried to upload the same key but was cut short before anything was written
    store.ledger.record({"event": "intent", "key": key, "time": time.time()})
    res = pipeline.cleanup(store, store.ledger)
    assert res["deleted"] == 0 and res["left_alone"] == ["pool/demo/shared.png"]
    assert s3.objects == {key: b"another writer's object"}
    assert "left alone" in pipeline.format_cleanup(res)
    # if the cut-short upload did land, only that newer version goes; the older one is current again
    s3.seed(key, b"this run's interrupted upload")
    res = pipeline.cleanup(store, store.ledger)
    assert res["deleted"] == 1 and res["left_alone"] == []
    assert s3.objects == {key: b"another writer's object"}


def test_empty_or_missing_pool_is_a_pool_error(tmp_path, store):
    with pytest.raises(PoolError, match="no images under pool/demo/"):
        pipeline.embed_collection(store, COLL, MODEL, TINY, CPU)
    (tmp_path / "empty").mkdir()
    with pytest.raises(PoolError):
        pipeline.upload_pool(store, tmp_path / "empty", COLL)


def test_bomb_in_pool_is_skipped_with_a_message(tmp_path, store, capsys):
    pool = make_pool(tmp_path / "pool", n=4)
    buf = io.BytesIO()
    Image.new("1", (10_000, Image.MAX_IMAGE_PIXELS // 10_000 + 1)).save(buf, "PNG")
    (pool / "bomb.png").write_bytes(buf.getvalue())
    pipeline.upload_pool(store, pool, COLL)
    names, *_ = pipeline.load_pool(store, COLL, 32)
    assert "bomb.png" not in names and len(names) == 4
    assert "skip bomb.png" in capsys.readouterr().err


def test_demo_refuses_a_used_prefix(tmp_path):
    s3 = FakeS3()
    s3.seed(pipeline.run_prefix("used") + "pool/a.png", b"x")
    store = B2Store(s3, "bucket", pipeline.run_prefix("used"))
    with pytest.raises(PrefixInUseError):
        pipeline.run_demo(store, tmp_path, "used", 10, 2, TINY, CPU, keep=False)
    (tmp_path / "runs" / "fresh-nonce").mkdir(parents=True)  # used before, even if B2 is empty now
    with pytest.raises(PrefixInUseError):
        pipeline.run_demo(B2Store(FakeS3(), "b", pipeline.run_prefix("fresh-nonce")), tmp_path,
                          "fresh-nonce", 10, 2, TINY, CPU, keep=False)


def test_subset_table_round_trip():
    rows = [{"rank": 1, "name": "a", "key": "p/a", "sha256": "0" * 64, "fps_distance": 0.0}]
    assert shards.parquet_to_rows(shards.subset_to_parquet(rows))[0]["name"] == "a"


def test_report_rejects_zero_trials(tmp_path, store):
    from b2_active_learning.errors import ConfigError
    with pytest.raises(ConfigError, match="--trials must be at least 1"):
        pipeline.report_round(store, COLL, MODEL, "round-001", {"a": "x"}, trials=0)


def test_a_download_cut_off_mid_body_is_requested_again(tmp_path, store):
    from botocore.exceptions import IncompleteReadError

    store.put("pool/demo/a.png", b"abc" * 1000)
    real_get = store.client.get_object
    calls = {"n": 0}

    class _CutBody:
        def read(self, size=-1):
            raise IncompleteReadError(actual_bytes=10, expected_bytes=3000)

    def flaky_get(**kw):
        calls["n"] += 1
        return {"Body": _CutBody(), "ContentLength": 3000} if calls["n"] == 1 else real_get(**kw)

    store.client.get_object = flaky_get
    assert store.get("pool/demo/a.png") == b"abc" * 1000 and calls["n"] == 2

    def always_cut(**kw):
        return {"Body": _CutBody(), "ContentLength": 3000}

    store.client.get_object = always_cut
    from b2_active_learning.errors import B2AccessError
    with pytest.raises(B2AccessError, match="IncompleteReadError"):
        store.get("pool/demo/a.png")


def test_report_without_labels_never_overwrites_class_coverage(tmp_path, store):
    from b2_active_learning.errors import ConfigError

    pipeline.upload_pool(store, make_pool(tmp_path / "pool"), COLL)
    pipeline.embed_collection(store, COLL, MODEL, TINY, CPU)
    pipeline.select_round(store, COLL, MODEL, "round-001", 4)
    labels = {f"img-{i:02d}.png": str(i % 3) for i in range(12)}
    pipeline.report_round(store, COLL, MODEL, "round-001", labels, trials=20)
    before = store.get("reports/round-001.json")
    with pytest.raises(ConfigError, match="already has class coverage"):
        pipeline.report_round(store, COLL, MODEL, "round-001", None)
    assert store.get("reports/round-001.json") == before
    assert json.loads(before)["class_coverage"]["selected_classes_covered"] >= 1
    # a round with no report yet, or none with coverage, still gets a report without labels
    pipeline.select_round(store, COLL, MODEL, "round-002", 4)
    assert pipeline.report_round(store, COLL, MODEL, "round-002", None)["class_coverage"] is None
    assert pipeline.report_round(store, COLL, MODEL, "round-002", None)["class_coverage"] is None
