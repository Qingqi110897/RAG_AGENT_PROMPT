from __future__ import annotations

from typing import Iterable

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from .config import MILVUS_COLLECTION, MILVUS_DIM, MILVUS_TOKEN, MILVUS_URI


def _connect() -> None:
    kwargs = {"uri": MILVUS_URI}
    if MILVUS_TOKEN:
        kwargs["token"] = MILVUS_TOKEN
    connections.connect(alias="default", **kwargs)


def ensure_collection() -> Collection:
    _connect()
    if utility.has_collection(MILVUS_COLLECTION):
        col = Collection(MILVUS_COLLECTION)
        col.load()
        return col

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=MILVUS_DIM),
    ]
    schema = CollectionSchema(fields=fields, description="rag chunk vectors")
    col = Collection(name=MILVUS_COLLECTION, schema=schema)
    index_params = {
        "index_type": "HNSW",
        "metric_type": "IP",
        "params": {"M": 16, "efConstruction": 200},
    }
    col.create_index(field_name="vector", index_params=index_params)
    col.load()
    return col


def rebuild_collection(vectors: Iterable[list[float]]) -> None:
    _connect()
    if utility.has_collection(MILVUS_COLLECTION):
        utility.drop_collection(MILVUS_COLLECTION)
    col = ensure_collection()

    vecs = list(vectors)
    ids = list(range(len(vecs)))
    if vecs:
        col.insert([ids, vecs])


def search_vector(query_vec: list[float], top_k: int) -> list[tuple[int, float]]:
    col = ensure_collection()
    params = {"metric_type": "IP", "params": {"ef": 64}}
    res = col.search(
        data=[query_vec],
        anns_field="vector",
        param=params,
        limit=top_k,
        output_fields=["id"],
    )
    hits: list[tuple[int, float]] = []
    for h in res[0]:
        hits.append((int(h.id), float(h.score)))
    return hits
