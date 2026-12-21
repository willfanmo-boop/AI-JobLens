"""Pins Job fetch logging (#26): one POST /jobs/fetch can be followed in the log to completion or failure
under its request id: the search parameters, how many Job Postings were scraped and how many of them are
new or changed, per indexing batch how many went through Rule-based and LLM Fallback Extraction and were
embedded and upserted, the Expired Job Postings removed, and the durations.

Drives the real app through TestClient without its lifespan: JobSpy, the MySQL calls, the LLM, the
embedder and Milvus are replaced by fakes; Rule-based Extraction runs for real.
"""
import re
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import core.ingest.job_sections as job_sections
import core.job_fetcher as job_fetcher
import core.rag.job_indexer as job_indexer
from core.embedding import Embedding
from core.ingest.job_sections import Extraction
from db.crud import UpsertCounts
from main import app

RULE_DESCRIPTION = """## Responsibilities
- Build and operate the backend services that power our payments platform end to end.
## Requirements
- Five or more years of experience writing production Python and Go in distributed systems.
"""
PLAIN_DESCRIPTION = "We are hiring a backend engineer to build payment services in Python."


def _job(job_id, description):
    return SimpleNamespace(id=job_id, title="Backend Engineer", company="Acme", location="Toronto",
                           job_level=None, is_remote=False, source="linkedin", description=description,
                           date_posted=date(2026, 12, 1), created_at=datetime(2026, 12, 1))


class FakeDb:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def commit(self):
        pass


class FakeEmbedder:
    dim = 2

    def __init__(self, error=None):
        self.error = error

    def embed(self, texts):
        if self.error:
            raise self.error
        return [Embedding(dense=[0.1, 0.2], sparse={1: 0.5}) for _ in texts]


class FakeMilvus:
    def upsert(self, collection, rows):
        return {"upsert_count": len(rows)}

    def delete(self, collection, **kwargs):
        return {"delete_count": 2}


@pytest.fixture
def fetch(monkeypatch):
    """POST /jobs/fetch with fakes for every service; `batches` are what each get_pending_jobs call returns."""

    def post(batches=None, embedder=None, scrape_error=None):
        pending = iter(batches if batches is not None else [
            [_job(1, RULE_DESCRIPTION), _job(2, RULE_DESCRIPTION), _job(3, PLAIN_DESCRIPTION)],
            [_job(4, RULE_DESCRIPTION)],
        ])

        def scrape_jobs(**kwargs):
            if scrape_error:
                raise scrape_error
            return pd.DataFrame([{"job_url": f"https://jobs.test/{i}", "title": "Backend Engineer",
                                  "description": RULE_DESCRIPTION} for i in range(4)])

        async def upsert_jobs(db, job_dicts):
            return UpsertCounts(new=3, changed=1)

        async def get_pending_jobs(db, limit):
            return next(pending, [])

        async def mark_job(*args):
            pass

        async def llm_fallback_extraction(description):
            return Extraction(method="llm", sections={"responsibilities": [description]})

        monkeypatch.setattr(job_fetcher, "scrape_jobs", scrape_jobs)
        monkeypatch.setattr(job_fetcher, "AsyncSessionLocal", FakeDb)
        monkeypatch.setattr(job_fetcher, "upsert_jobs", upsert_jobs)
        monkeypatch.setattr(job_indexer, "AsyncSessionLocal", FakeDb)
        monkeypatch.setattr(job_indexer, "get_pending_jobs", get_pending_jobs)
        monkeypatch.setattr(job_indexer, "mark_job_indexed", mark_job)
        monkeypatch.setattr(job_indexer, "mark_job_failed", mark_job)
        monkeypatch.setattr(job_sections, "llm_fallback_extraction", llm_fallback_extraction)
        monkeypatch.setattr(app.state, "embedder", embedder or FakeEmbedder(), raising=False)
        monkeypatch.setattr(app.state, "milvus", FakeMilvus(), raising=False)
        response = TestClient(app).post("/jobs/fetch", json={
            "search_term": "backend engineer", "location": "Toronto", "site_names": ["linkedin"],
            "results_wanted": 10})
        return response, response.headers["X-Request-ID"]

    return post


def _lines(log_output, request_id):
    return [l for l in log_output.getvalue().splitlines() if f"[{request_id}]" in l]


def test_a_fetch_logs_each_stage_in_order_under_its_request_id(log_output, fetch):
    response, request_id = fetch()

    assert response.status_code == 200, response.text
    lines = _lines(log_output, request_id)

    def at(pattern):
        return next(i for i, l in enumerate(lines) if re.search(pattern, l))

    stages = [
        at(r"Job fetch: term='backend engineer' location='Toronto' sites=\['linkedin'\] results_wanted=10$"),
        at(r"Scraped 4 Job Postings in \d+ms$"),
        at(r"Saved 4 scraped Job Postings: 3 new, 1 changed in \d+ms$"),
        at(r"Batch 1: 3 pending Job Postings; extraction rule=2 llm=1; 3 embedded and upserted, "
           r"0 failed in \d+ms$"),
        at(r"Batch 2: 1 pending Job Posting; extraction rule=1; 1 embedded and upserted, 0 failed in \d+ms$"),
        at(r"Removed 2 Expired Job Postings \(> 60 days\) from Milvus in \d+ms$"),
        at(r"Job fetch finished in \d+ms: 4 scraped, 3 new, 1 changed, 4 indexed, 0 failed, "
           r"2 Expired removed$"),
        at(r"POST /jobs/fetch 200"),
    ]
    assert stages == sorted(stages)
    assert "[-]" not in log_output.getvalue()


def test_a_batch_whose_upsert_fails_logs_its_failed_count(log_output, fetch):
    response, request_id = fetch(batches=[[_job(1, RULE_DESCRIPTION)]],
                                 embedder=FakeEmbedder(RuntimeError("Milvus went away")))

    lines = _lines(log_output, request_id)
    assert any(re.search(r"Batch 1: 1 pending Job Posting; extraction rule=1; 0 embedded and upserted, "
                         r"1 failed in \d+ms$", l) for l in lines)
    assert any(re.search(r"Job fetch finished in \d+ms: 4 scraped, 3 new, 1 changed, 0 indexed, 1 failed", l)
               for l in lines)


def test_a_failed_fetch_logs_its_traceback_under_the_request_id(log_output, fetch):
    response, request_id = fetch(scrape_error=RuntimeError("LinkedIn blocked the scraper"))

    assert response.status_code == 500
    output = log_output.getvalue()
    assert f"ERROR [{request_id}] api.routes.jobs: Job fetch failed" in output
    assert "Traceback (most recent call last)" in output
    assert "RuntimeError: LinkedIn blocked the scraper" in output
