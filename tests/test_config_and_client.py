"""Configuration errors and the S3 client factory (offline)."""

import ast
from pathlib import Path

import pytest

from b2_active_learning import cli
from b2_active_learning.cli import main
from b2_active_learning.config import load_config
from b2_active_learning.errors import ConfigError
from b2_active_learning.storage import USER_AGENT_EXTRA, make_s3_client

GOOD = {
    "B2_APPLICATION_KEY_ID": "test-key-id",
    "B2_APPLICATION_KEY": "test-application-key",
    "B2_BUCKET_NAME": "test-bucket",
    "B2_REGION": "zz-test-001",
}
SRC = Path(__file__).resolve().parents[1] / "src" / "b2_active_learning"


@pytest.mark.parametrize("command", [["embed", "--collection", "photos"], ["demo"]])
@pytest.mark.parametrize("flags, expected", [([], "free"), (["--orientation", "upright"], "upright")])
def test_cli_orientation_reaches_pipeline(command, flags, expected, monkeypatch):
    orientations = []

    def embed(store, collection, model_name, cfg, device, **kwargs):
        orientations.append(cfg.orientation)

    def demo(store, workdir, nonce, images, budget, cfg, *args):
        orientations.append(cfg.orientation)
        return {}

    monkeypatch.setattr(cli, "_store", lambda args: None)
    monkeypatch.setattr(cli, "load_config", lambda: load_config(GOOD))
    monkeypatch.setattr(cli, "make_s3_client", lambda cfg: None)
    monkeypatch.setattr(cli.pipeline, "embed_collection", embed)
    monkeypatch.setattr(cli.pipeline, "run_demo", demo)
    monkeypatch.setattr(cli.pipeline, "format_report", lambda report: "")

    assert main([*command, "--device", "cpu", *flags]) == 0
    assert orientations == [expected]


@pytest.mark.parametrize("command", [["embed", "--collection", "photos"], ["demo"]])
def test_cli_orientation_parser_leaves_omitted_mode_unset(command):
    assert cli.build_parser().parse_args(command).orientation is None


def test_cli_orientation_rejects_unknown_mode(capsys):
    with pytest.raises(SystemExit) as error:
        main(["embed", "--collection", "photos", "--orientation", "sideways"])
    assert error.value.code == 2
    assert "invalid choice: 'sideways'" in capsys.readouterr().err


def test_missing_vars_are_named_without_values():
    env = dict(GOOD, B2_APPLICATION_KEY="", B2_BUCKET_NAME="")
    with pytest.raises(ConfigError) as e:
        load_config(env)
    msg = str(e.value)
    assert "B2_APPLICATION_KEY" in msg and "B2_BUCKET_NAME" in msg
    assert "test-key-id" not in msg


def test_invalid_region_is_rejected_before_any_network_call():
    with pytest.raises(ConfigError) as e:
        load_config(dict(GOOD, B2_REGION="https://s3.example.com"))
    assert "B2_REGION" in str(e.value)


def test_endpoint_comes_from_region_and_repr_hides_secrets():
    cfg = load_config(GOOD)
    assert cfg.endpoint == "https://s3.zz-test-001.backblazeb2.com"
    assert "test-application-key" not in repr(cfg) and "test-bucket" not in repr(cfg)


def test_client_factory_sets_user_agent_checksums_and_endpoint():
    client = make_s3_client(load_config(GOOD))
    conf = client.meta.config
    assert conf.user_agent_extra == USER_AGENT_EXTRA == "b2ai-lightly-active-learning-selection"
    assert conf.request_checksum_calculation == "when_required"
    assert conf.response_checksum_validation == "when_required"
    assert client.meta.endpoint_url == "https://s3.zz-test-001.backblazeb2.com"


def test_every_boto3_client_in_source_sets_the_user_agent():
    """Fails if any boto3 client or resource is built without user_agent_extra."""
    found = 0
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("client", "resource")
                    and "boto3" in ast.dump(node.func.value)):
                found += 1
                kws = {k.arg: k.value for k in ast.walk(node) if isinstance(k, ast.keyword)}
                ua = kws.get("user_agent_extra")
                assert isinstance(ua, ast.Constant) and ua.value == USER_AGENT_EXTRA, \
                    f"{path.name}:{node.lineno} builds a boto3 client without the user agent"
    assert found >= 1


def test_cli_missing_env_exits_3(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # no dotenv file here
    for k in GOOD:
        monkeypatch.delenv(k, raising=False)
    assert main(["select", "--collection", "c", "--round", "r1", "--budget", "3"]) == 3
    err = capsys.readouterr().err
    assert "missing B2_APPLICATION_KEY_ID" in err and "Traceback" not in err


def test_cli_bad_region_exits_3(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for k, v in GOOD.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("B2_REGION", "not a region")
    assert main(["select", "--collection", "c", "--round", "r1", "--budget", "3"]) == 3
    assert "B2_REGION is not a valid" in capsys.readouterr().err


def test_cli_rejects_bad_nonce_and_names(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for k, v in GOOD.items():
        monkeypatch.setenv(k, v)
    assert main(["cleanup", "--nonce", "../x"]) == 3
    assert main(["upload", "--source", ".", "--collection", "../escape"]) == 3
    assert main(["cleanup", "--nonce", "never-used-nonce"]) == 3
    assert not (tmp_path / ".local").exists()  # a mistyped nonce does not mark anything as used


def test_expiry_over_seven_days_is_a_usage_error():
    with pytest.raises(SystemExit) as e:
        main(["select", "--collection", "c", "--round", "r", "--budget", "1", "--expires", "700000"])
    assert e.value.code == 2


@pytest.mark.parametrize("argv", [
    ["report", "--collection", "c", "--round", "r1", "--trials", "0"],
    ["report", "--collection", "c", "--round", "r1", "--trials", "-5"],
    ["demo", "--trials", "0"],
    ["demo", "--images", "0"],
    ["demo", "--budget", "0"],
])
def test_bad_counts_are_one_line_config_errors_before_any_work(argv, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # no credentials here: validation must come first
    for k in GOOD:
        monkeypatch.delenv(k, raising=False)
    assert main(argv) == 3
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "must be at least 1" in err[0] and "Traceback" not in err[0]
    assert not (tmp_path / ".local").exists()  # nothing downloaded, nothing marked as used


def test_verify_prints_only_mismatches_and_a_summary(tmp_path, monkeypatch, capsys):
    from fakes import FakeS3

    from b2_active_learning import cli
    from b2_active_learning.pipeline import run_prefix
    from b2_active_learning.storage import B2Store, Ledger

    store = B2Store(FakeS3(), "bucket", run_prefix("verify-test"), Ledger(tmp_path / "l.jsonl"))
    for i in range(5):
        store.put(f"pool/c/img-{i}.png", b"original %d" % i)
    for v in store.client.versions:  # corrupt the stored bytes of the version the run wrote
        if v["Key"] == store.full("pool/c/img-3.png"):
            v["Body"] = b"corrupted"
    monkeypatch.setattr(cli, "_store", lambda args, ledger_required=False: store)
    assert main(["verify", "--nonce", "verify-test"]) == 10
    out, err = capsys.readouterr()
    assert out.splitlines() == [l for l in out.splitlines() if "img-3.png" in l and "match=no" in l]
    assert len(out.splitlines()) == 1
    assert "5 objects read back; 4 match the run ledger in size and SHA-256, 1 differ" in err
    assert main(["verify", "--nonce", "verify-test", "--all"]) == 10
    assert len(capsys.readouterr().out.splitlines()) == 5


def test_verify_and_cleanup_a_kept_legacy_demo(tmp_path, monkeypatch, capsys):
    from fakes import FakeS3

    from b2_active_learning import cli
    from b2_active_learning.storage import B2Store, Ledger

    nonce = "kept-demo"
    legacy_prefix = f"create-sample/lightly-b2-active-learning-selection/{nonce}/"
    ledger = Ledger(tmp_path / "runs" / nonce / "ledger.jsonl")
    s3 = FakeS3()
    store = B2Store(s3, GOOD["B2_BUCKET_NAME"], legacy_prefix, ledger)
    recorded = store.put("pool/c/image.png", b"demo image")
    s3.seed(recorded["key"], b"another writer's version of the same key")
    new_key = f"lightly-b2-active-learning-selection/{nonce}/pool/c/image.png"
    s3.seed(new_key, b"object under the new root")
    monkeypatch.setattr(cli, "WORKDIR", tmp_path)
    monkeypatch.setattr(cli, "load_config", lambda: load_config(GOOD))
    monkeypatch.setattr(cli, "make_s3_client", lambda cfg: s3)

    assert main(["verify", "--nonce", nonce, "--all"]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("pool/c/image.png  ") and "match=yes" in out
    assert "2 versions and 0 delete markers under the run prefix" in err
    assert "1 versions not in the ledger, 0 ledger versions missing" in err

    assert main(["cleanup", "--nonce", nonce]) == 0
    out = capsys.readouterr().out
    assert "deleted 1 object versions" in out
    assert "left under the run prefix: 1 versions, 0 delete markers, 1 objects" in out
    assert len(s3.versions) == 2
    assert s3.objects == {recorded["key"]: b"another writer's version of the same key",
                          new_key: b"object under the new root"}


def test_access_denied_names_the_key_capabilities_without_secrets():
    from botocore.exceptions import ClientError

    from b2_active_learning.errors import B2AccessError
    from b2_active_learning.storage import b2_errors

    with pytest.raises(B2AccessError) as e:
        with b2_errors("list"):
            raise ClientError({"Error": {"Code": "AccessDenied"},
                               "ResponseMetadata": {"HTTPStatusCode": 403}}, "ListObjectsV2")
    msg = str(e.value)
    for cap in ("listFiles", "readFiles", "writeFiles", "deleteFiles"):
        assert cap in msg
