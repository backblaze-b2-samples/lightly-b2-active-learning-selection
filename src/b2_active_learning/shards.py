"""Parquet encoding for embedding shards and the subset table."""

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .errors import PoolError


def _to_bytes(table: pa.Table) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def embeddings_to_parquet(names: list[str], keys: list[str], sha256s: list[str], emb: np.ndarray) -> bytes:
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    dim = emb.shape[1]
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(emb.ravel(), pa.float32()), dim)
    return _to_bytes(pa.table({
        "name": pa.array(names, pa.string()),
        "key": pa.array(keys, pa.string()),
        "sha256": pa.array(sha256s, pa.string()),
        "embedding": vectors,
    }))


def parquet_to_embeddings(data: bytes) -> tuple[list[str], list[str], list[str], np.ndarray]:
    try:
        t = pq.read_table(io.BytesIO(data))
        col = t.column("embedding").combine_chunks()
        dim = col.type.list_size
        emb = col.flatten().to_numpy(zero_copy_only=False).reshape(-1, dim).astype(np.float32)
        return (t.column("name").to_pylist(), t.column("key").to_pylist(),
                t.column("sha256").to_pylist(), emb)
    except (pa.ArrowException, KeyError, AttributeError, ValueError):
        raise PoolError("an embedding shard is not a valid Parquet file from this sample") from None


def subset_to_parquet(rows: list[dict]) -> bytes:
    return _to_bytes(pa.Table.from_pylist(rows, schema=pa.schema([
        ("rank", pa.int32()),
        ("name", pa.string()),
        ("key", pa.string()),
        ("sha256", pa.string()),
        ("fps_distance", pa.float32()),
    ])))


def parquet_to_rows(data: bytes) -> list[dict]:
    try:
        return pq.read_table(io.BytesIO(data)).to_pylist()
    except pa.ArrowException:
        raise PoolError("a subset table is not a valid Parquet file") from None
