"""Milvus collections and hybrid search.

Layout (see docs/adr/0003-shared-milvus-collections-with-versioned-resumes.md):
- job_postings:  one Chunk per Job Posting, keyed by the MySQL jobs.id
- resume_chunks: Chunks of every Identity's Resume, partitioned by owner_id,
                 versioned by resume_id
"""
import logging
import os
from dataclasses import dataclass, field

from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker
from pymilvus.client.abstract import BaseRanker

from core.embedding import Embedding

logger = logging.getLogger(__name__)

JOB_COLLECTION = "job_postings"
RESUME_COLLECTION = "resume_chunks"
DENSE_DIM = 1024
# Strong: a Resume marked Active right after its Chunks are inserted must be
# searchable immediately (ADR 0003 swap). Cost is negligible at our scale.
CONSISTENCY = "Strong"
TEXT_MAX_LEN = 65535

_DENSE_SEARCH_PARAM = {"metric_type": "COSINE", "params": {"ef": 128}}
_SPARSE_SEARCH_PARAM = {"metric_type": "IP", "params": {}}


def get_client(uri: str | None = None) -> MilvusClient:
    return MilvusClient(uri=uri or os.getenv("MILVUS_URI", "http://localhost:19530"))


# ── schemas ──────────────────────────────────────────────────────────────────


def _add_vector_fields(schema) -> None:
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)


def _vector_index_params(client: MilvusClient):
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    index_params.add_index(
        field_name="sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    return index_params


def create_job_collection(client: MilvusClient, name: str = JOB_COLLECTION) -> None:
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("job_id", DataType.VARCHAR, is_primary=True, max_length=64)
    _add_vector_fields(schema)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_LEN)
    schema.add_field("title", DataType.VARCHAR, max_length=1024)
    schema.add_field("company", DataType.VARCHAR, max_length=512, nullable=True)
    schema.add_field("location", DataType.VARCHAR, max_length=512, nullable=True)
    schema.add_field("level", DataType.VARCHAR, max_length=64, nullable=True)
    schema.add_field("is_remote", DataType.BOOL, nullable=True)
    schema.add_field("source", DataType.VARCHAR, max_length=64, nullable=True)
    # unix seconds; used for the expiry delete (EXPIRY_DAYS in core/rag/job_indexer.py)
    schema.add_field("posted_at", DataType.INT64, nullable=True)
    client.create_collection(name, schema=schema, index_params=_vector_index_params(client),
                             consistency_level=CONSISTENCY)
    logger.info("Created Milvus collection %s", name)


def create_resume_collection(client: MilvusClient, name: str = RESUME_COLLECTION) -> None:
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.INT64, is_primary=True)
    # "u:<user_id>" or "a:<anon_id>"
    schema.add_field("owner_id", DataType.VARCHAR, max_length=64, is_partition_key=True)
    schema.add_field("resume_id", DataType.VARCHAR, max_length=36)
    schema.add_field("h1", DataType.VARCHAR, max_length=512, nullable=True)
    schema.add_field("h2", DataType.VARCHAR, max_length=512, nullable=True)
    schema.add_field("h3", DataType.VARCHAR, max_length=512, nullable=True)
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX_LEN)
    _add_vector_fields(schema)
    client.create_collection(name, schema=schema, index_params=_vector_index_params(client),
                             consistency_level=CONSISTENCY)
    logger.info("Created Milvus collection %s", name)


def ensure_collections(client: MilvusClient) -> None:
    """Idempotent: create the two collections if missing, then load them."""
    for name, create in (
        (JOB_COLLECTION, create_job_collection),
        (RESUME_COLLECTION, create_resume_collection),
    ):
        if not client.has_collection(name):
            create(client, name)
        client.load_collection(name)


# ── search ───────────────────────────────────────────────────────────────────


@dataclass
class SearchHit:
    id: str | int
    score: float
    fields: dict = field(default_factory=dict)


def hybrid_search(
    client: MilvusClient,
    collection: str,
    query: Embedding,
    weights: tuple[float, float],
    limit: int,
    output_fields: list[str],
    filter: str | None = None,
    filter_params: dict | None = None,
    candidate_limit: int | None = None,
    ranker: BaseRanker | None = None,
) -> list[SearchHit]:
    """Dense + sparse ANN fused by WeightedRanker (arctan-normalised scores).

    `weights` is (dense, sparse). Pass user-derived filter values through
    `filter_params` ({name} placeholders), never by string formatting.
    If the query has no sparse terms, falls back to dense-only search.
    `ranker` overrides the default WeightedRanker (e.g. RRFRanker for evaluation);
    `weights` is ignored when it is given.
    """
    candidate_limit = candidate_limit or max(limit * 4, 20)
    dense_req = AnnSearchRequest(
        data=[query.dense],
        anns_field="dense",
        param=_DENSE_SEARCH_PARAM,
        limit=candidate_limit,
        expr=filter,
        expr_params=filter_params,
    )

    if not query.sparse:
        logger.warning("Query produced no sparse terms; using dense-only search")
        res = client.search(
            collection_name=collection,
            data=[query.dense],
            anns_field="dense",
            search_params=_DENSE_SEARCH_PARAM,
            limit=limit,
            filter=filter or "",
            filter_params=filter_params or {},
            output_fields=output_fields,
        )
    else:
        sparse_req = AnnSearchRequest(
            data=[query.sparse],
            anns_field="sparse",
            param=_SPARSE_SEARCH_PARAM,
            limit=candidate_limit,
            expr=filter,
            expr_params=filter_params,
        )
        res = client.hybrid_search(
            collection_name=collection,
            reqs=[dense_req, sparse_req],
            ranker=ranker or WeightedRanker(weights[0], weights[1], norm_score=True),
            limit=limit,
            output_fields=output_fields,
        )

    return [
        # hits are keyed by the primary-key field name; .id is field-agnostic
        SearchHit(id=hit.id, score=hit["distance"], fields=dict(hit.get("entity", {})))
        for hit in res[0]
    ]
