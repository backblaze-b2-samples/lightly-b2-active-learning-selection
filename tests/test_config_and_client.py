"""Configuration errors and the S3 client factory (offline)."""

import ast
from pathlib import Path

import pytest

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
