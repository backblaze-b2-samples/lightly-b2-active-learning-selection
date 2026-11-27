"""The whole workflow against an in-memory S3 stand-in, on CPU (offline, no credentials)."""

import io
import json

import pytest
import torch
from fakes import FakeS3
from PIL import Image

from b2_active_learning import model, pipeline, shards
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
    return B2Store(FakeS3(), "bucket", "create-sample/x/test-nonce/", Ledger(tmp_path / "ledger.jsonl"))


def test_full_flow_two_rounds_then_exact_cleanup(tmp_path, store):
    s3 = store.client
    s3.objects["unrelated/keep-me.txt"] = b"someone else's object"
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
    # reuse the stored checkpoint (weights_only load) instead of training again
    pipeline.embed_collection(store, COLL, MODEL, TINY, CPU, reuse_checkpoint=True, shard_rows=5)
    checked = pipeline.verify_ledger(store, store.ledger)
    assert checked and all(c["match"] for c in checked)
    # only the S3 operations the card names (plus delete_objects for cleanup)
    assert set(s3.calls) <= {"put_object", "get_object", "list_objects_v2", "generate_presigned_url"}
    res = pipeline.cleanup(store, store.ledger)
    assert res["remaining"] == 0 and res["under_prefix"] == 0
    assert s3.objects == {"unrelated/keep-me.txt": b"someone else's object"}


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
    s3.objects["create-sample/x/used/pool/a.png"] = b"x"
    store = B2Store(s3, "bucket", "create-sample/x/used/")
    with pytest.raises(PrefixInUseError):
        pipeline.run_demo(store, tmp_path, "used", 10, 2, TINY, CPU, keep=False)
    (tmp_path / "runs" / "fresh-nonce").mkdir(parents=True)  # used before, even if B2 is empty now
    with pytest.raises(PrefixInUseError):
        pipeline.run_demo(B2Store(FakeS3(), "b", "create-sample/x/fresh-nonce/"), tmp_path,
                          "fresh-nonce", 10, 2, TINY, CPU, keep=False)


def test_subset_table_round_trip():
    rows = [{"rank": 1, "name": "a", "key": "p/a", "sha256": "0" * 64, "fps_distance": 0.0}]
    assert shards.parquet_to_rows(shards.subset_to_parquet(rows))[0]["name"] == "a"
