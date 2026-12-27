"""Job Filter -> Milvus expression (core/graph/filters.py), and the Expired Job Posting cutoff
(30 days, #29) that Job Search / Resume Match retrieval and the Milvus expiry removal share. No Milvus."""
import asyncio

import pytest

import core.graph.retrieval as retrieval
import core.rag.job_indexer as job_indexer
from core.graph.filters import JobFilters, to_milvus_filter
from core.retrieval_config import RetrievalSettings

CUTOFF = 1_700_000_000


def test_no_filters_only_excludes_expired():
    expr, params = to_milvus_filter(JobFilters(), CUTOFF)
    assert expr == "posted_at >= {cutoff}"
    assert params == {"cutoff": CUTOFF}


def test_location_is_a_substring_match_passed_as_a_param():
    expr, params = to_milvus_filter(JobFilters(location="Toronto"), CUTOFF)
    assert "location like {location}" in expr
    assert params["location"] == "%Toronto%"


def test_lowercase_location_is_title_cased_because_milvus_like_is_case_sensitive():
    _, params = to_milvus_filter(JobFilters(location="new york"), CUTOFF)
    assert params["location"] == "%New York%"


def test_location_wildcards_and_quotes_never_reach_the_pattern():
    expr, params = to_milvus_filter(JobFilters(location='To%ron_to" or 1==1 \\'), CUTOFF)
    assert params["location"] == "%Toronto or 1==1%"
    # the value only travels in params; the expression is fixed text
    assert "1==1" not in expr


def test_blank_location_after_cleaning_is_ignored():
    expr, params = to_milvus_filter(JobFilters(location=" %_ "), CUTOFF)
    assert "location" not in expr and "location" not in params


def test_remote_and_level_are_exact_matches():
    expr, params = to_milvus_filter(JobFilters(is_remote=False, level="senior"), CUTOFF)
    assert "is_remote == {is_remote}" in expr and params["is_remote"] is False
    assert "level == {level}" in expr and params["level"] == "senior"


def test_all_clauses_are_anded():
    expr, _ = to_milvus_filter(JobFilters(location="Toronto", is_remote=True, level="entry"), CUTOFF)
    assert expr.count(" and ") == 3


def test_accepts_a_plain_dict_from_graph_state():
    expr, params = to_milvus_filter({"location": "Vancouver", "is_remote": None}, CUTOFF)
    assert params["location"] == "%Vancouver%" and "is_remote" not in expr


def test_unknown_filter_field_is_rejected():
    with pytest.raises(ValueError):
        to_milvus_filter({"company": "Acme"}, CUTOFF)


def test_invalid_level_is_rejected():
    with pytest.raises(ValueError):
        to_milvus_filter({"level": "senior or 1==1"}, CUTOFF)


def test_uppercase_location_is_title_cased_too():
    _, params = to_milvus_filter(JobFilters(location="TORONTO"), CUTOFF)
    assert params["location"] == "%Toronto%"


def test_job_id_set_is_anded_and_travels_only_as_a_param():
    ids = ["12", '3" or 1==1']
    expr, params = to_milvus_filter(JobFilters(is_remote=True), CUTOFF, job_ids=ids)
    assert expr == "posted_at >= {cutoff} and is_remote == {is_remote} and job_id in {job_ids}"
    assert params["job_ids"] == ["12", '3" or 1==1']
    assert "1==1" not in expr


@pytest.mark.parametrize("ids", [None, []])
def test_absent_or_empty_job_id_set_adds_no_clause(ids):
    expr, params = to_milvus_filter(JobFilters(), CUTOFF, job_ids=ids)
    assert expr == "posted_at >= {cutoff}" and "job_ids" not in params


NOW = 1_800_000_000
DAY = 86400


def test_the_expiry_window_is_30_days():
    assert job_indexer.EXPIRY_DAYS == 30


def _search_jobs_cutoff(monkeypatch) -> int:
    """The cutoff MilvusRetriever.search_jobs (Job Search and Resume Match) filters Milvus with."""
    seen = {}

    def fake_hybrid_search(milvus, collection, q, weights, k, fields, expr, params):
        seen.update(expr=expr, params=params)
        return []

    class Embedder:
        def embed(self, texts):
            return [object() for _ in texts]

    async def no_urls(ids):
        return {}

    monkeypatch.setattr(retrieval, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(retrieval, "_job_urls", no_urls)
    monkeypatch.setattr(retrieval.time, "time", lambda: NOW)
    retriever = retrieval.MilvusRetriever(Embedder(), milvus=None, owner="o", resume_id=None)
    asyncio.run(retriever.search_jobs("q", JobFilters(), RetrievalSettings(dense=1.0, sparse=1.0, k=5)))
    assert seen["expr"].startswith("posted_at >= {cutoff}")
    return seen["params"]["cutoff"]


def test_retrieval_drops_a_posting_31_days_old_and_keeps_one_29_days_old(monkeypatch):
    cutoff = _search_jobs_cutoff(monkeypatch)
    assert not NOW - 31 * DAY >= cutoff  # Expired
    assert NOW - 29 * DAY >= cutoff


def test_expiry_removal_deletes_a_posting_31_days_old_and_not_one_29_days_old(monkeypatch):
    class Milvus:
        def delete(self, collection, filter, filter_params):
            assert filter == "posted_at < {cutoff}"
            self.cutoff = filter_params["cutoff"]
            return {"delete_count": 0}

    monkeypatch.setattr(job_indexer.time, "time", lambda: NOW)
    milvus = Milvus()
    job_indexer.delete_expired_jobs(milvus)
    assert NOW - 31 * DAY < milvus.cutoff
    assert not NOW - 29 * DAY < milvus.cutoff
    assert milvus.cutoff == _search_jobs_cutoff(monkeypatch)
