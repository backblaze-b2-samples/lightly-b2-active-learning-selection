"""Integration test against real Backblaze B2 (`make test`; needs B2 credentials).

Uploads a small labeled EuroSAT pool under create-sample/<repo>/<nonce>/, trains
and embeds with lightly, selects a subset, then checks that the shards, subset
table, manifest and report are in B2 and read back byte-identical, that every
manifest link returns the exact image bytes, and that the selection covers more
classes than random subsets of the same size. Cleans up the exact keys it wrote.
"""

import json
from pathlib import Path

import pytest

from b2_active_learning import model, pipeline, shards
from b2_active_learning.config import load_config
from b2_active_learning.errors import ConfigError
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
    device = model.pick_device("auto")
    train = model.TrainConfig(epochs=pipeline.TEST_EPOCHS, batch_size=pipeline.TEST_BATCH, seed=0)
    try:
        report = pipeline.run_demo(store, WORKDIR, nonce, IMAGES, BUDGET, train, device, keep=True)
        print(f"\nnonce {nonce}\n" + pipeline.format_report(report))

        listed = dict(store.list(""))
        base_e = "embeddings/eurosat/simclr-resnet18/"
        shard_keys = [k for k in listed if k.startswith(base_e + "shard-")]
        assert shard_keys and base_e + "index.json" in listed and base_e + "checkpoint.pt" in listed
        for k in ("selected/eurosat/round-001/subset.parquet",
                  "selected/eurosat/round-001/manifest.json", "reports/round-001.json"):
            assert k in listed, k
        assert sum(1 for k in listed if k.startswith("pool/eurosat/")) == IMAGES

        # every written object reads back with the same bytes and SHA-256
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
    finally:
        res = None
        if store.ledger is not None:  # None: the run was refused before writing anything
            res = pipeline.cleanup(store, store.ledger)
            print(f"cleanup: deleted {res['deleted']} keys; remaining {res['remaining']}; "
                  f"under prefix {res['under_prefix']}")
    assert res and res["remaining"] == 0 and res["under_prefix"] == 0
