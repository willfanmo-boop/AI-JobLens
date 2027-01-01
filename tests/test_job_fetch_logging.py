"""Pins the manual Job fetch (#34) and its logging (#26): `POST /jobs/fetch` takes no body, starts a manual Fetch
Run over the Watched Searches in the background and returns 202, or 409 "Fetch Run in progress" while one is
running, without queuing a second. Only an admin may start one (#33): an anonymous Identity or a signed-in user
whose role is not "admin" gets 403 and no Fetch Run starts. The Fetch Run can be followed in the log under the
request id of the POST that started it: its start with trigger "manual", each pair, the save counts, per
indexing batch how many went through Rule-based and LLM Fallback Extraction and were embedded and upserted, the
Expired Job Postings removed, and the summary line. A Job Posting whose Job Section extraction raises is logged
with its traceback while the Fetch Run carries on (#27), and a Fetch Run that fails is logged with its.

Drives the real app through TestClient without its lifespan, signed in by a real bearer token as an admin
unless a test says otherwise, with the MySQL user lookup faked. The app's Fetch Runner gets a fake JobSpy
scrape, the in-memory Fetch Run record store and fake upsert of the Fetch Run tests, and the shared DB,
embedder and Milvus fakes; the MySQL calls of indexing and the LLM are faked; Rule-based Extraction runs
for real.
"""
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.deps as deps
import core.auth as auth
import core.ingest.job_sections as job_sections
import core.rag.job_indexer as job_indexer
from core.auth import create_access_token
from core.fetch_run import FetchRunner
from core.ingest.job_sections import Extraction
from core.watched_search_config import WatchedSearch, WatchedSearchConfig
from db.session import get_db
from main import app
from tests.graph.fakes import (
    FakeDb,
    FakeEmbedder,
    FakeMilvus,
    FakeScrape,
    FakeUpsert,
    FetchRunStoreDown,
    InMemoryFetchRunStore,
    log_lines,
    no_known_job_urls,
    no_missing_descriptions,
)

RULE_DESCRIPTION = """## Responsibilities
- Build and operate the backend services that power our payments platform end to end.
## Requirements
- Five or more years of experience writing production Python and Go in distributed systems.
"""
PLAIN_DESCRIPTION = "We are hiring a backend engineer to build payment services in Python."

ADMIN_ID, USER_ID = 1, 2
USERS = {ADMIN_ID: SimpleNamespace(id=ADMIN_ID, role="admin"), USER_ID: SimpleNamespace(id=USER_ID, role="user")}

CONFIG = WatchedSearchConfig(
    watched_searches=(WatchedSearch("backend engineer", "Toronto", ("linkedin",)),),
    daily_quota=25, board_caps={"linkedin": 100}, pause_seconds=(15.0, 30.0))


def _job(job_id, description):
    return SimpleNamespace(id=job_id, title="Backend Engineer", company="Acme", location="Toronto",
                           job_level=None, is_remote=False, source="linkedin", description=description,
                           date_posted=date(2026, 12, 1), created_at=datetime(2026, 12, 1))


@asynccontextmanager
async def _no_lifespan(app):
    yield


def _wait_until_idle(runner, timeout=5.0):
    deadline = time.monotonic() + timeout
    while runner.in_progress:
        assert time.monotonic() < deadline, "the Fetch Run did not finish"
        time.sleep(0.01)


@pytest.fixture
def jobs_app(monkeypatch):
    """The app with a Fetch Runner on fakes; `setup(...)` returns (client, runner, store).
    `batches` are what each get_pending_jobs call returns."""

    def setup(batches=None, embedder=None, scrape=None, store=None):
        pending = iter(batches if batches is not None else [
            [_job(1, RULE_DESCRIPTION), _job(2, RULE_DESCRIPTION), _job(3, PLAIN_DESCRIPTION)],
            [_job(4, RULE_DESCRIPTION)],
        ])

        async def get_pending_jobs(db, limit):
            return next(pending, [])

        async def mark_job(*args):
            pass

        async def llm_fallback_extraction(description):
            return Extraction(method="llm", sections={"responsibilities": [description]})

        monkeypatch.setattr(job_indexer, "AsyncSessionLocal", FakeDb)
        monkeypatch.setattr(job_indexer, "get_pending_jobs", get_pending_jobs)
        monkeypatch.setattr(job_indexer, "mark_job_indexed", mark_job)
        monkeypatch.setattr(job_indexer, "mark_job_failed", mark_job)
        monkeypatch.setattr(job_sections, "llm_fallback_extraction", llm_fallback_extraction)

        store = store or InMemoryFetchRunStore()

        async def pause(seconds):
            pass

        runner = FetchRunner(CONFIG, store, embedder or FakeEmbedder(), FakeMilvus(delete_count=2),
                             scrape=scrape or FakeScrape(), upsert=FakeUpsert(), session_factory=FakeDb,
                             find_known_job_urls=no_known_job_urls, pause=pause,
                             find_missing_descriptions=no_missing_descriptions)
        monkeypatch.setattr(app.state, "fetch_runner", runner, raising=False)
        monkeypatch.setattr(app.router, "lifespan_context", _no_lifespan)
        monkeypatch.setattr(auth, "SECRET_KEY", "test-secret-of-at-least-32-bytes!")

        async def get_user_by_id(db, user_id):
            return USERS.get(user_id)

        async def fake_get_db():
            yield FakeDb()

        monkeypatch.setattr(deps, "get_user_by_id", get_user_by_id)
        monkeypatch.setitem(app.dependency_overrides, get_db, fake_get_db)
        client = TestClient(app, headers=_bearer(ADMIN_ID))
        client.__enter__()  # one event loop for the whole test, so the background Fetch Run outlives the POST
        return client, runner, store

    clients = []

    def tracked(**kwargs):
        client, runner, store = setup(**kwargs)
        clients.append((client, runner))
        return client, runner, store

    yield tracked
    for client, runner in clients:
        _wait_until_idle(runner)
        client.__exit__(None, None, None)


def _bearer(user_id):
    return {"Authorization": f"Bearer {create_access_token(user_id)}"}


def _fetch(client, runner):
    """POST /jobs/fetch with no body and wait for the Fetch Run it started; returns (response, request id)."""
    response = client.post("/jobs/fetch")
    _wait_until_idle(runner)
    return response, response.headers["X-Request-ID"]


def test_a_manual_job_fetch_returns_202_and_records_a_manual_fetch_run(jobs_app):
    client, runner, store = jobs_app()

    response, _ = _fetch(client, runner)

    assert response.status_code == 202, response.text
    assert [run["trigger"] for run in store.runs.values()] == ["manual"]
    assert all(run["finished_at"] is not None for run in store.runs.values())
    assert [(o.search_term, o.board, o.succeeded) for _, o in store.pairs] == [
        ("backend engineer", "linkedin", True)]


def test_a_manual_job_fetch_while_a_fetch_run_is_in_progress_returns_409_and_is_not_queued(jobs_app):
    started, release = threading.Event(), threading.Event()

    def hold(kwargs):
        started.set()
        release.wait(5)

    client, runner, store = jobs_app(scrape=FakeScrape(before=hold))

    first = client.post("/jobs/fetch")
    assert started.wait(5)
    second = client.post("/jobs/fetch")
    release.set()
    _wait_until_idle(runner)

    assert first.status_code == 202
    assert second.status_code == 409
    assert second.json() == {"detail": "Fetch Run in progress"}
    assert len(store.runs) == 1


@pytest.mark.parametrize("headers", [
    {"Authorization": "", "X-Anon-Id": "0b7c3a52-5a8e-4c56-9d1e-3f2a6b1c9e40"},
    "user",
], ids=["anonymous", "non-admin user"])
def test_a_manual_job_fetch_by_anyone_but_an_admin_returns_403_and_starts_no_fetch_run(jobs_app, headers):
    client, runner, store = jobs_app()
    headers = _bearer(USER_ID) if headers == "user" else headers

    response = client.post("/jobs/fetch", headers=headers)
    _wait_until_idle(runner)

    assert response.status_code == 403
    assert response.json() == {"detail": "Admin only"}
    assert store.runs == {}


def test_the_job_fetch_takes_no_search_term(jobs_app):
    client, runner, store = jobs_app()

    response = client.post("/jobs/fetch", json={"search_term": "plumber", "location": "Mars"})
    _wait_until_idle(runner)

    assert response.status_code == 202
    assert {o.search_term for _, o in store.pairs} == {"backend engineer"}


def test_a_manual_fetch_run_logs_each_stage_in_order_under_its_request_id(log_output, jobs_app):
    client, runner, _ = jobs_app()

    response, request_id = _fetch(client, runner)

    lines = log_lines(log_output, request_id)

    def at(pattern):
        return next(i for i, l in enumerate(lines) if re.search(pattern, l))

    stages = [
        at(r"Fetch Run started: trigger=manual, 1 pairs \(linkedin 1\)$"),
        at(r"Watched Search 'backend engineer' in 'Toronto' on linkedin: look-back 720h, requested 100, "
           r"returned 1, 1 new, 0 changed$"),
        at(r"Batch 1: 3 pending Job Postings; extraction rule=2 llm=1; 3 embedded and upserted, "
           r"0 failed in \d+ms$"),
        at(r"Batch 2: 1 pending Job Posting; extraction rule=1; 1 embedded and upserted, 0 failed in \d+ms$"),
        at(r"Removed 2 Expired Job Postings \(> 30 days\) from Milvus in \d+ms$"),
        at(r"Fetch Run finished in \d+ms: 1 pairs, 1 succeeded, 0 failed; 1 returned, 1 new, 0 changed; "
           r"4 indexed \(rule=3 llm=1\), 0 failed, 2 Expired removed; 0 JobSpy warnings$"),
    ]
    assert stages == sorted(stages)
    assert any(re.search(r"POST /jobs/fetch 202", l) for l in lines)
    assert "[-]" not in log_output.getvalue()


def test_a_batch_whose_upsert_fails_logs_its_failed_count(log_output, jobs_app):
    client, runner, _ = jobs_app(batches=[[_job(1, RULE_DESCRIPTION)]],
                                 embedder=FakeEmbedder(RuntimeError("Milvus went away")))

    _, request_id = _fetch(client, runner)

    lines = log_lines(log_output, request_id)
    assert any(re.search(r"Batch 1: 1 pending Job Posting; extraction rule=1; 0 embedded and upserted, "
                         r"1 failed in \d+ms$", l) for l in lines)
    assert any(re.search(r"Fetch Run finished in \d+ms: .*; 0 indexed \(none\), 1 failed", l) for l in lines)


def test_a_failed_fetch_run_logs_its_traceback_under_the_request_id(log_output, jobs_app):
    client, runner, store = jobs_app(store=FetchRunStoreDown())

    response, request_id = _fetch(client, runner)

    assert response.status_code == 202
    output = log_output.getvalue()
    assert f"ERROR [{request_id}] core.fetch_run: Fetch Run failed" in output
    assert "Traceback (most recent call last)" in output
    assert "RuntimeError: MySQL went away" in output
    assert not runner.in_progress


def test_a_job_posting_whose_extraction_raises_logs_its_traceback(log_output, jobs_app, monkeypatch):
    async def extract_job_sections(description):
        raise ValueError("unparseable Job Section")

    monkeypatch.setattr(job_indexer, "extract_job_sections", extract_job_sections)
    client, runner, _ = jobs_app(batches=[[_job(7, RULE_DESCRIPTION)]])

    _, request_id = _fetch(client, runner)

    output = log_output.getvalue()
    assert f"ERROR [{request_id}] core.rag.job_indexer: Job Section extraction failed for Job Posting 7" in output
    assert "Traceback (most recent call last)" in output
    assert "ValueError: unparseable Job Section" in output
