"""Backblaze B2 access over the S3-compatible API (boto3).

`make_s3_client` is the only place an S3 client is built. Every object this
sample writes goes through `B2Store.put`, which records the exact key in a
local ledger first and the returned VersionId after, so cleanup can delete
exactly those object versions and nothing else.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    IncompleteReadError,
    NoCredentialsError,
    ReadTimeoutError,
    ResponseStreamingError,
)

from .config import B2Config
from .errors import B2AccessError, ConfigError, PoolError
from .progress import Progress

USER_AGENT_EXTRA = "b2ai-lightly-active-learning-selection"
# Single objects at least this large (the model checkpoint, embedding shards) show byte
# progress while they move; on a slow link even a shard takes several seconds.
LARGE_OBJECT_BYTES = 512 * 1024
# A download whose body is cut off mid-transfer is requested again, up to this many times in all.
READ_ATTEMPTS = 3
_BODY_ERRORS = (IncompleteReadError, ReadTimeoutError, ResponseStreamingError, ConnectionClosedError)
# SigV4 presigned URLs are valid for at most 7 days.
MAX_PRESIGN_SECONDS = 7 * 24 * 3600

_AUTH_CODES = {
    "InvalidAccessKeyId",
    "SignatureDoesNotMatch",
    "AccessDenied",
    "Unauthorized",
    "InvalidToken",
    "ExpiredToken",
    "Forbidden",
    "401",
    "403",
}


def make_s3_client(cfg: B2Config):
    """The one S3 client factory: B2 endpoint from B2_REGION, custom user agent, SigV4."""
    return boto3.client(
        "s3",
        endpoint_url=cfg.endpoint,
        region_name=cfg.region,
        aws_access_key_id=cfg.key_id,
        aws_secret_access_key=cfg.key,
        config=Config(
            user_agent_extra="b2ai-lightly-active-learning-selection",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            signature_version="s3v4",
            retries={"max_attempts": 5, "mode": "standard"},
            max_pool_connections=32,
            connect_timeout=10,
            read_timeout=60,
        ),
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def b2_errors(action: str, rel_key: str | None = None):
    """Turn boto errors into short, secret-safe errors with distinct exit codes."""
    where = f" ({rel_key})" if rel_key else ""
    try:
        yield
    except ClientError as e:
        code = str(e.response.get("Error", {}).get("Code", ""))
        status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in ("NoSuchKey", "404") and rel_key is not None:
            raise PoolError(f"{action}: object not found{where}") from None
        if code == "NoSuchBucket":
            raise B2AccessError(
                f"{action}: the bucket in B2_BUCKET_NAME does not exist in region B2_REGION"
            ) from None
        if code in _AUTH_CODES or status in (401, 403):
            raise B2AccessError(
                f"{action}: B2 rejected the request ({code or status}); check "
                "B2_APPLICATION_KEY_ID and B2_APPLICATION_KEY, and that the key has the "
                "listFiles, readFiles, writeFiles and deleteFiles capabilities on this bucket"
            ) from None
        raise B2AccessError(f"{action}: B2 returned an error ({code or status}){where}") from None
    except EndpointConnectionError:
        raise B2AccessError(
            f"{action}: could not reach the B2 endpoint for B2_REGION; check the region "
            "name and your network"
        ) from None
    except NoCredentialsError:
        raise ConfigError(f"{action}: no B2 credentials configured") from None
    except BotoCoreError as e:
        raise B2AccessError(f"{action}: B2 request failed ({type(e).__name__}){where}") from None


class _CountingBody(io.BytesIO):
    """Request body that reports how far the HTTP client has read it (bytes sent)."""

    def __init__(self, data: bytes, progress: Progress):
        super().__init__(data)
        self._progress = progress

    def read(self, size=-1):
        chunk = super().read(size)
        self._progress.set(self.tell())
        return chunk


def _read_body(resp, rel: str) -> bytes:
    """Read a get_object body, with byte progress for large objects."""
    body, length = resp["Body"], int(resp.get("ContentLength") or 0)
    if length < LARGE_OBJECT_BYTES:
        return body.read()
    chunks, got = [], 0
    with Progress(f"download {rel}", length, "MB", scale=1e6) as progress:
        for chunk in iter(lambda: body.read(1 << 20), b""):
            chunks.append(chunk)
            got += len(chunk)
            progress.set(got)
        progress.done()
    return b"".join(chunks)


class Ledger:
    """Append-only local record of every object version a run writes (JSON lines).

    The intent line is written and flushed BEFORE the upload, so even an
    interrupted upload is covered by cleanup. The put line records the
    VersionId B2 returns, so cleanup can remove every version the run wrote,
    including earlier versions of keys the run overwrote.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, event: dict) -> None:
        line = json.dumps(event, sort_keys=True) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

    def entries(self) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a line cut by an interruption; its intent line was flushed earlier
        return out

    def keys(self) -> list[str]:
        """Every key this ledger names, in first-seen order."""
        seen: dict[str, None] = {}
        for e in self.entries():
            if isinstance(e.get("key"), str):
                seen.setdefault(e["key"], None)
        return list(seen)

    def written(self) -> dict[str, dict]:
        """key -> the last completed write (size, sha256, version_id)."""
        out: dict[str, dict] = {}
        for e in self.entries():
            if e.get("event") == "put" and isinstance(e.get("key"), str):
                out[e["key"]] = e
        return out

    def versions(self) -> list[tuple[str, str | None]]:
        """Every (key, version_id) the run wrote, in order; version_id None when B2 returned none."""
        seen: dict[tuple[str, str | None], None] = {}
        for e in self.entries():
            if e.get("event") == "put" and isinstance(e.get("key"), str):
                seen.setdefault((e["key"], e.get("version_id")), None)
        return list(seen)

    def intent_times(self) -> dict[str, float]:
        """key -> time (epoch seconds) of the first upload attempt this ledger records."""
        out: dict[str, float] = {}
        for e in self.entries():
            if e.get("event") == "intent" and isinstance(e.get("time"), (int, float)):
                out.setdefault(e["key"], float(e["time"]))
        return out

    def unconfirmed(self) -> list[str]:
        """Keys with an intent line but no recorded put (an upload cut short)."""
        done = {k for k, _ in self.versions()}
        return [k for k in self.keys() if k not in done]


class B2Store:
    """Keys are given relative to `prefix`; the prefix is prepended here and only here."""

    def __init__(self, client, bucket: str, prefix: str = "", ledger: Ledger | None = None):
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        if prefix.startswith("/"):
            raise ConfigError("--prefix must not start with '/'")
        self.client = client
        self.bucket = bucket
        self.prefix = prefix
        self.ledger = ledger

    def full(self, rel: str) -> str:
        return self.prefix + rel

    def rel(self, full_key: str) -> str:
        return full_key[len(self.prefix):] if full_key.startswith(self.prefix) else full_key

    def put(self, rel: str, data: bytes, content_type: str = "application/octet-stream") -> dict:
        target = self.full(rel)
        if self.ledger:
            self.ledger.record({"event": "intent", "key": target, "time": time.time()})
        with b2_errors("upload", rel):
            if len(data) >= LARGE_OBJECT_BYTES:
                with Progress(f"upload {rel}", len(data), "MB", scale=1e6) as progress:
                    resp = self.client.put_object(Bucket=self.bucket, Key=target,
                                                  Body=_CountingBody(data, progress),
                                                  ContentType=content_type)
                    progress.set(len(data))
                    progress.done()
            else:
                resp = self.client.put_object(Bucket=self.bucket, Key=target, Body=data,
                                              ContentType=content_type)
        entry = {"event": "put", "key": target, "size": len(data), "sha256": sha256_hex(data),
                 "version_id": resp.get("VersionId")}
        if self.ledger:
            self.ledger.record(entry)
        return entry

    def put_json(self, rel: str, obj) -> dict:
        data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return self.put(rel, data, "application/json")

    def get(self, rel: str) -> bytes:
        return self.get_full(self.full(rel))

    def get_full(self, full_key: str, version_id: str | None = None) -> bytes:
        """Download one object. A body cut off mid-transfer (which botocore's own retries do
        not cover) is requested again, up to READ_ATTEMPTS times in all."""
        extra = {"VersionId": version_id} if version_id else {}
        rel = self.rel(full_key)
        with b2_errors("download", rel):
            for attempt in range(1, READ_ATTEMPTS + 1):
                try:
                    resp = self.client.get_object(Bucket=self.bucket, Key=full_key, **extra)
                    return _read_body(resp, rel)
                except _BODY_ERRORS:
                    if attempt == READ_ATTEMPTS:
                        raise

    def list(self, rel_prefix: str = "", on_page=None) -> list[tuple[str, int]]:
        """(key relative to the store prefix, size) for every object under rel_prefix."""
        return [(self.rel(k), s) for k, s in self.list_full(self.full(rel_prefix), on_page)]

    def list_full(self, full_prefix: str, on_page=None) -> list[tuple[str, int]]:
        """(full key, size) for every object under an absolute key prefix.

        on_page(n) is called after each page of n objects (pages of 500 when it is given,
        so a long listing reports progress every page).
        """
        out = []
        extra = {"PaginationConfig": {"PageSize": 500}} if on_page else {}
        with b2_errors("list"):
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=full_prefix, **extra
            )
            for page in pages:
                contents = page.get("Contents", [])
                for obj in contents:
                    out.append((obj["Key"], int(obj["Size"])))
                if on_page:
                    on_page(len(contents))
        return out

    def list_versions_full(self, full_prefix: str, on_page=None) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """(versions, delete markers) under an absolute prefix, each as (full key, version id).

        Used only to verify and clean up test and demo runs. on_page(n) runs after each page,
        with n the number of versions and delete markers listed so far.
        """
        versions, markers = [], []
        with b2_errors("list versions"):
            pages = self.client.get_paginator("list_object_versions").paginate(
                Bucket=self.bucket, Prefix=full_prefix
            )
            for page in pages:
                versions += [(v["Key"], v.get("VersionId")) for v in page.get("Versions", [])]
                markers += [(m["Key"], m.get("VersionId")) for m in page.get("DeleteMarkers", [])]
                if on_page:
                    on_page(len(versions) + len(markers))
        return versions, markers

    def versions_of(self, full_key: str) -> list[tuple[str, float]]:
        """(version id, last-modified epoch seconds) of every version at exactly this key."""
        out = []
        with b2_errors("list versions"):
            pages = self.client.get_paginator("list_object_versions").paginate(
                Bucket=self.bucket, Prefix=full_key
            )
            for page in pages:
                out += [(v.get("VersionId"), v["LastModified"].timestamp())
                        for v in page.get("Versions", []) if v["Key"] == full_key]
        return out

    def any_object(self, rel_prefix: str = "") -> bool:
        with b2_errors("list"):
            resp = self.client.list_objects_v2(
                Bucket=self.bucket, Prefix=self.full(rel_prefix), MaxKeys=1
            )
        return bool(resp.get("Contents"))

    def presign_get(self, full_key: str, expires: int) -> str:
        if not 1 <= expires <= MAX_PRESIGN_SECONDS:
            raise ConfigError(f"link expiry must be between 1 and {MAX_PRESIGN_SECONDS} seconds")
        with b2_errors("presign"):
            return self.client.generate_presigned_url(
                "get_object", Params={"Bucket": self.bucket, "Key": full_key}, ExpiresIn=expires
            )

    def delete_versions(self, pairs: list[tuple[str, str | None]], on_chunk=None,
                        chunk_size: int = 200) -> int:
        """Delete exactly these (key, version id) pairs, never a prefix sweep.

        A pair without a version id is a plain delete of that exact key (on a versioned
        bucket that only hides the object behind a delete marker).
        """
        done = 0
        for i in range(0, len(pairs), chunk_size):  # small requests, so progress moves often
            chunk = pairs[i:i + chunk_size]
            objects = [{"Key": k, "VersionId": v} if v else {"Key": k} for k, v in chunk]
            with b2_errors("cleanup"):
                resp = self.client.delete_objects(
                    Bucket=self.bucket, Delete={"Objects": objects, "Quiet": True}
                )
            errors = [e for e in resp.get("Errors") or [] if e.get("Code") != "NoSuchVersion"]
            if errors:
                raise B2AccessError(
                    f"cleanup: B2 refused to delete {len(errors)} object version(s) "
                    f"({errors[0].get('Code')}); rerun the cleanup command"
                )
            done += len(chunk)
            if on_chunk:
                on_chunk(done)
        return done
