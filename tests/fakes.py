"""An in-memory stand-in for the boto3 S3 client, for offline tests (no credentials, no network)."""

import io


class _Body:
    def __init__(self, data: bytes):
        self._f = io.BytesIO(data)

    def read(self):
        return self._f.read()


class _Paginator:
    def __init__(self, client):
        self.client = client

    def paginate(self, Bucket, Prefix=""):
        keys = sorted(k for k in self.client.objects if k.startswith(Prefix))
        for i in range(0, max(len(keys), 1), 2):  # tiny pages exercise pagination
            yield {"Contents": [{"Key": k, "Size": len(self.client.objects[k])} for k in keys[i:i + 2]]}


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.calls: list[str] = []
        self.fail_put_on = None  # substring: put_object raises KeyboardInterrupt for matching keys

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.calls.append("put_object")
        if self.fail_put_on and self.fail_put_on in Key:
            raise KeyboardInterrupt
        self.objects[Key] = bytes(Body)
        return {}

    def get_object(self, Bucket, Key):
        self.calls.append("get_object")
        if Key not in self.objects:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                              "GetObject")
        return {"Body": _Body(self.objects[Key])}

    def list_objects_v2(self, Bucket, Prefix="", MaxKeys=1000):
        self.calls.append("list_objects_v2")
        keys = sorted(k for k in self.objects if k.startswith(Prefix))[:MaxKeys]
        return {"Contents": [{"Key": k, "Size": len(self.objects[k])} for k in keys]} if keys else {}

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        self.calls.append("list_objects_v2")
        return _Paginator(self)

    def generate_presigned_url(self, op, Params, ExpiresIn):
        self.calls.append("generate_presigned_url")
        return f"https://fake.invalid/{Params['Key']}?expires={ExpiresIn}"

    def delete_objects(self, Bucket, Delete):
        self.calls.append("delete_objects")
        for o in Delete["Objects"]:
            self.objects.pop(o["Key"], None)
        return {}
