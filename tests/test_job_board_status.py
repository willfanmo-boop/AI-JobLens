"""Pins the job board status (#36, #41): `GET /jobs/boards`, open to any Identity, returns for each job board the
Watched Searches name the start of its last successful Fetch Run, taken from the Fetch Run records, and whether
that is more than 24 hours ago (a board that never succeeded is stale too), plus whether a Fetch Run is in
progress. The jobs page reads it to show a "last updated" line per board.

Drives the real app through TestClient without its lifespan, as an anonymous Identity, with the app's Fetch
Runner on the in-memory Fetch Run record store of the Fetch Run tests.
"""
import asyncio
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from core.fetch_run import FetchRunner, PairOutcome
from core.watched_search_config import WatchedSearch, WatchedSearchConfig
from main import app
from tests.graph.fakes import (
    FakeDb,
    FakeEmbedder,
    FakeMilvus,
    FakeScrape,
    FakeUpsert,
    InMemoryFetchRunStore,
    no_known_job_urls,
    no_missing_descriptions,
)

ANON = {"X-Anon-Id": "0b7c3a52-5a8e-4c56-9d1e-3f2a6b1c9e40"}

CONFIG = WatchedSearchConfig(
    watched_searches=(WatchedSearch("software engineer", "Canada", ("linkedin", "indeed")),
                      WatchedSearch("data engineer", "Canada", ("linkedin", "indeed"))),
    daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(15.0, 30.0))


@asynccontextmanager
async def _no_lifespan(app):
    yield


def _pair(term, board, succeeded):
    return PairOutcome(term, "Canada", board, 48, 50, 1 if succeeded else 0, 0, 0,
                       None if succeeded else "429 Too Many Requests", succeeded)


async def _record(store, started_at, pairs):
    run_id = await store.start(started_at, "scheduled")
    for pair in pairs:
        await store.record_pair(run_id, pair)
    await store.finish(run_id, started_at + timedelta(minutes=10))


@pytest.fixture
def boards_app(monkeypatch):
    """The app with a Fetch Runner on the in-memory record store; returns (client, runner, store)."""
    async def pause(seconds):
        pass

    def setup(scrape=None):
        store = InMemoryFetchRunStore()
        runner = FetchRunner(CONFIG, store, FakeEmbedder(), FakeMilvus(), scrape=scrape or FakeScrape(),
                             upsert=FakeUpsert(), session_factory=FakeDb, find_known_job_urls=no_known_job_urls,
                             find_missing_descriptions=no_missing_descriptions, pause=pause)
        monkeypatch.setattr(app.state, "fetch_runner", runner, raising=False)
        monkeypatch.setattr(app.router, "lifespan_context", _no_lifespan)
        client = TestClient(app, headers=ANON)
        client.__enter__()
        clients.append((client, runner))
        return client, runner, store

    clients = []
    yield setup
    for client, runner in clients:
        deadline = time.monotonic() + 5
        while runner.in_progress:
            assert time.monotonic() < deadline, "the Fetch Run did not finish"
            time.sleep(0.01)
        client.__exit__(None, None, None)


def _boards(response):
    return {b["board"]: b for b in response.json()["boards"]}


def test_each_board_shows_the_start_of_its_latest_fetch_run_in_which_any_watched_search_succeeded(boards_app):
    client, _, store = boards_app()
    now = datetime.now()
    older, newer, failed = now - timedelta(hours=30), now - timedelta(hours=6), now - timedelta(hours=1)
    asyncio.run(_record(store, older, [_pair("software engineer", "linkedin", True),
                                       _pair("software engineer", "indeed", True)]))
    asyncio.run(_record(store, newer, [_pair("software engineer", "linkedin", False),
                                       _pair("data engineer", "linkedin", True),
                                       _pair("software engineer", "indeed", False)]))
    asyncio.run(_record(store, failed, [_pair("software engineer", "linkedin", False),
                                        _pair("software engineer", "indeed", False)]))

    response = client.get("/jobs/boards")

    assert response.status_code == 200, response.text
    boards = _boards(response)
    assert list(boards) == ["linkedin", "indeed"]
    assert datetime.fromisoformat(boards["linkedin"]["last_success"]) == newer
    assert datetime.fromisoformat(boards["indeed"]["last_success"]) == older
    assert response.json()["in_progress"] is False


def test_a_board_whose_last_success_is_more_than_24_hours_ago_is_stale(boards_app):
    client, _, store = boards_app()
    now = datetime.now()
    asyncio.run(_record(store, now - timedelta(hours=25), [_pair("software engineer", "linkedin", True)]))
    asyncio.run(_record(store, now - timedelta(hours=23), [_pair("software engineer", "indeed", True)]))

    boards = _boards(client.get("/jobs/boards"))

    assert boards["linkedin"]["stale"] is True
    assert boards["indeed"]["stale"] is False


def test_a_board_that_never_succeeded_has_no_last_success_and_is_stale(boards_app):
    client, _, store = boards_app()
    asyncio.run(_record(store, datetime.now() - timedelta(hours=2),
                        [_pair("software engineer", "linkedin", False), _pair("software engineer", "indeed", True)]))

    boards = _boards(client.get("/jobs/boards"))

    assert boards["linkedin"] == {"board": "linkedin", "last_success": None, "stale": True}
    assert boards["indeed"]["stale"] is False


def test_the_status_says_whether_a_fetch_run_is_in_progress(boards_app):
    started, release = threading.Event(), threading.Event()

    def hold(kwargs):
        started.set()
        release.wait(5)

    client, runner, _ = boards_app(scrape=FakeScrape(before=hold))
    assert client.get("/jobs/boards").json()["in_progress"] is False

    runner_started = client.portal.call(runner.start, datetime.now(), "manual")
    assert runner_started and started.wait(5)
    during = client.get("/jobs/boards").json()["in_progress"]
    release.set()

    assert during is True
