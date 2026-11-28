"""An in-memory stand-in for the boto3 S3 client on a versioned bucket (like B2), for offline
tests (no credentials, no network)."""

import io
import itertools
import threading
import time
from datetime import datetime, timezone


class _Body:
    def __init__(self, data: bytes, delay: float = 0.0):
        self._f = io.BytesIO(data)
        self._delay = delay

    def read(self, size=-1):
        if self._delay and size and size > 0:
            time.sleep(self._delay)
        return self._f.read(size)


class _Paginator:
    def __init__(self, client, name):
        self.client, self.name = client, name

    def paginate(self, Bucket, Prefix="", PaginationConfig=None):
        if self.name == "list_object_versions":
            vs = [v for v in self.client.versions if v["Key"].startswith(Prefix)]
            for i in range(0, max(len(vs), 1), 2):  # tiny pages exercise pagination
                page = vs[i:i + 2]
                yield {"Versions": [{"Key": v["Key"], "VersionId": v["VersionId"],
                                     "LastModified": v["LastModified"]} for v in page if not v["marker"]],
                       "DeleteMarkers": [{"Key": v["Key"], "VersionId": v["VersionId"]}
                                         for v in page if v["marker"]]}
            return
        keys = sorted(k for k in self.client.objects if k.startswith(Prefix))
        for i in range(0, max(len(keys), 1), 2):  # tiny pages exercise pagination
            yield {"Contents": [{"Key": k, "Size": len(self.client.objects[k])} for k in keys[i:i + 2]]}


class FakeS3:
    def __init__(self):
        self.versions: list[dict] = []  # oldest first: Key, VersionId, Body, marker
        self.calls: list[str] = []
        self.fail_put_on = None  # substring: put_object raises KeyboardInterrupt for matching keys
        self.put_delay = 0.0
        self.chunk_delay = 0.0  # seconds per MiB of a streamed upload body
        self.on_put = None  # callback(number of puts so far), runs in the worker thread
        self._ids = itertools.count(1)
        self.put_count = 0
        self._lock = threading.Lock()

    @property
    def objects(self) -> dict[str, bytes]:
        """Current (latest, not deleted) object per key."""
        out = {}
        for v in self.versions:
            if v["marker"]:
                out.pop(v["Key"], None)
            else:
                out[v["Key"]] = v["Body"]
        return out

    def seed(self, key: str, body: bytes, when: float | None = None):
        """Another writer's object (when: epoch seconds of its last-modified time, default now)."""
        stamp = datetime.fromtimestamp(time.time() if when is None else when, timezone.utc)
        self.versions.append({"Key": key, "VersionId": f"v{next(self._ids)}", "Body": body, "marker": False,
                              "LastModified": stamp})

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.calls.append("put_object")
        if self.fail_put_on and self.fail_put_on in Key:
            raise KeyboardInterrupt
        if hasattr(Body, "read"):  # a streamed body: read it the way an HTTP client sends it
            parts = []
            for part in iter(lambda: Body.read(1 << 20), b""):
                parts.append(part)
                if self.chunk_delay:
                    time.sleep(self.chunk_delay)
            Body = b"".join(parts)
        if self.put_delay:
            time.sleep(self.put_delay)
        with self._lock:
            vid = f"v{next(self._ids)}"
            self.versions.append({"Key": Key, "VersionId": vid, "Body": bytes(Body), "marker": False,
                                  "LastModified": datetime.now(timezone.utc),
                                  "ContentType": ContentType})
            self.put_count += 1
            n = self.put_count
        if self.on_put:
            self.on_put(n)
        return {"VersionId": vid}

    def get_object(self, Bucket, Key, VersionId=None):
        self.calls.append("get_object")
        if VersionId:
            body = next((v["Body"] for v in self.versions
                         if v["Key"] == Key and v["VersionId"] == VersionId and not v["marker"]), None)
        else:
            body = self.objects.get(Key)
        if body is None:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                              "GetObject")
        return {"Body": _Body(body, self.chunk_delay), "ContentLength": len(body)}

    def list_objects_v2(self, Bucket, Prefix="", MaxKeys=1000):
        self.calls.append("list_objects_v2")
        cur = self.objects
        keys = sorted(k for k in cur if k.startswith(Prefix))[:MaxKeys]
        return {"Contents": [{"Key": k, "Size": len(cur[k])} for k in keys]} if keys else {}

    def get_paginator(self, name):
        assert name in ("list_objects_v2", "list_object_versions")
        self.calls.append(name)
        return _Paginator(self, name)

    def generate_presigned_url(self, op, Params, ExpiresIn):
        self.calls.append("generate_presigned_url")
        return f"https://fake.invalid/{Params['Key']}?expires={ExpiresIn}"

    def delete_objects(self, Bucket, Delete):
        self.calls.append("delete_objects")
        with self._lock:
            for o in Delete["Objects"]:
                if o.get("VersionId"):
                    self.versions = [v for v in self.versions
                                     if not (v["Key"] == o["Key"] and v["VersionId"] == o["VersionId"])]
                else:  # versioned bucket: a plain delete only adds a delete marker
                    self.versions.append({"Key": o["Key"], "VersionId": f"m{next(self._ids)}",
                                          "Body": b"", "marker": True,
                                          "LastModified": datetime.now(timezone.utc)})
        return {}
