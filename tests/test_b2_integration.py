"""Integration test against real Backblaze B2 (`make test`; needs B2 credentials).

Uploads a small labeled EuroSAT pool under lightly-b2-active-learning-selection/<nonce>/, trains
and embeds with lightly, selects a subset, then checks that the shards, subset
table, manifest and report are in B2 and read back byte-identical, that every
manifest link returns the exact image bytes, and that the selection covers more
classes than random subsets of the same size. Cleans up the exact keys it wrote.
"""

import json
from pathlib import Path

import pytest

from b2_active_learning import dataset, model, pipeline, shards
from b2_active_learning.config import load_config
from b2_active_learning.errors import ConfigError
from b2_active_learning.progress import Progress
from b2_active_learning.storage import B2Store, make_s3_client

pytestmark = pytest.mark.b2

IMAGES, BUDGET = 200, 10
WORKDIR = Path(".local")


def test_flow_against_real_b2(request):
    try:
        cfg = load_config()
    except ConfigError as e:
        pytest.fail(f"the B2 integration test needs credentials: {e}", pytrace=False)
    nonce = request.config.getoption("--nonce") or pipeline.new_nonce()
    store = B2Store(make_s3_client(cfg), cfg.bucket, pipeline.run_prefix(nonce))
    device = model.pick_device(request.config.getoption("--device"))
    train = model.TrainConfig(epochs=pipeline.TEST_EPOCHS, batch_size=pipeline.TEST_BATCH, seed=0)
    try:
        report = pipeline.run_demo(
            store, WORKDIR, nonce, IMAGES, BUDGET, train, device, keep=True,
            keep_note="test: objects stay for the checks below; the test deletes them when it ends")
        print(f"\nnonce {nonce}\n" + pipeline.format_report(report))

        with Progress("test: list run prefix", None, "objects listed") as p:
            listed = dict(store.list("", on_page=p.update))
            p.done()
        base_e = "embeddings/eurosat/simclr-resnet18/"
        shard_keys = [k for k in listed if k.startswith(base_e + "shard-")]
        assert shard_keys and base_e + "index.json" in listed and base_e + "checkpoint.pt" in listed
        for k in ("selected/eurosat/round-001/subset.parquet",
                  "selected/eurosat/round-001/manifest.json", "reports/round-001.json"):
            assert k in listed, k
        assert sum(1 for k in listed if k.startswith("pool/eurosat/")) == IMAGES

        # every put returned a VersionId, and every written object reads back identical
        assert all(v for _, v in store.ledger.versions())
        checked = {c["key"]: c for c in pipeline.verify_ledger(store, store.ledger)}
        for k in shard_keys + ["selected/eurosat/round-001/subset.parquet",
                               "selected/eurosat/round-001/manifest.json", "reports/round-001.json"]:
            assert checked[k]["match"] and checked[k]["size"] == listed[k]

        # every manifest link resolves to the exact stored bytes
        assert pipeline.verify_manifest_links(store, "eurosat", "round-001") == BUDGET
        rows = shards.parquet_to_rows(store.get("selected/eurosat/round-001/subset.parquet"))
        assert [r["rank"] for r in rows] == list(range(1, BUDGET + 1))

        # selection covers more classes than random subsets of the same size, on average
        cov = json.loads(store.get("reports/round-001.json"))["class_coverage"]
        assert cov["classes_in_check_set"] == 10
        assert cov["random_mean_classes_covered"] < 10
        assert cov["selected_classes_covered"] > cov["random_mean_classes_covered"], cov

        # a second round never re-selects round-001 images
        r2 = pipeline.select_round(store, "eurosat", "simclr-resnet18", "round-002", BUDGET)
        assert not {r["name"] for r in r2["rows"]} & {r["name"] for r in rows}
        assert pipeline.verify_manifest_links(store, "eurosat", "round-002") == BUDGET
        # re-reporting round-001 after round-002 exists keeps round-001's baseline
        labels = dataset.read_labels(WORKDIR / "pools" / f"eurosat-{IMAGES}-seed0" / "labels.csv")
        again = pipeline.report_round(store, "eurosat", "simclr-resnet18", "round-001", labels)
        assert again["class_coverage"]["random_mean_classes_covered"] == cov["random_mean_classes_covered"]
        assert again["class_coverage"]["selected_classes_covered"] == cov["selected_classes_covered"]
    finally:
        res = None
        if store.ledger is not None:  # None: the run was refused before writing anything
            res = pipeline.cleanup(store, store.ledger)
            print(pipeline.format_cleanup(res))
    # nothing left under the run prefix: no current objects, no stored versions, no delete markers
    assert res and res["plain_deletes"] == 0
    assert res["versions_left"] == 0 and res["markers_left"] == 0 and res["objects_left"] == 0
