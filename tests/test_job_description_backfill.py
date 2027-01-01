"""Pins the Job Description backfill (#42, parent #39): each Fetch Run not inside a LinkedIn Board Pause also
fetches the detail page of at most 3 LinkedIn Job Postings that have no Job Description, with the configured
detail-page pause, after LinkedIn's Watched Searches and before indexing, so a filled Job Description is indexed
by that Fetch Run. A 429 on one of those detail pages counts towards the LinkedIn Board Pause like a blocked
Watched Search (#45); one inside the Board Pause, or after a Watched Search blocked in the same Fetch Run, fetches
none. A backfill step that raises is logged and never stops the Fetch Run.

Drives `FetchRunner.run_if_due` with the fakes of `tests/test_fetch_run.py` plus a fake lookup of the Job Postings
without a Job Description, a fake fill, and `FakeScrape`'s detail-page fetch.
"""
import asyncio
import logging
from dataclasses import replace
from datetime import datetime, timedelta

from core.fetch_run import FetchRunner
from core.linkedin_scrape import DetailPages
from core.rag.job_indexer import EXPIRY_DAYS, IndexReport
from core.watched_search_config import WatchedSearch, WatchedSearchConfig
from tests.graph.fakes import (
    BLOCKED_429,
    FakeDb,
    FakeEmbedder,
    FakeMilvus,
    FakeScrape,
    FakeUpsert,
    InMemoryFetchRunStore,
    no_known_job_urls,
    scrape_frame,
)

NOW = datetime(2026, 12, 27, 9, 0)
CONFIG = WatchedSearchConfig(
    watched_searches=(WatchedSearch("software engineer", "Canada", ("linkedin", "indeed")),),
    daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(0, 0),
    detail_pause_seconds={"linkedin": (3.0, 7.0)})
MISSING = [f"https://www.linkedin.com/jobs/view/{i}" for i in range(1, 8)]  # 7 without a Job Description


class FakeMissing:
    """Stands in for `db.crud.linkedin_job_urls_without_description`: the first `limit` of `urls`."""

    def __init__(self, urls=MISSING, error=None):
        self.urls, self.error, self.limits = list(urls), error, []

    async def __call__(self, db, limit, posted_since):
        assert isinstance(db, FakeDb)
        self.limits.append(limit)
        self.posted_since = posted_since
        if self.error:
            raise self.error
        return self.urls[:limit]


class FakeFill:
    """Stands in for `db.crud.fill_job_descriptions`: every row with a description is filled."""

    def __init__(self, events):
        self.events, self.filled = events, []

    async def __call__(self, db, job_dicts):
        rows = [j for j in job_dicts if j.get("description")]
        self.filled.extend(rows)
        self.events.append(("fill", len(rows)))
        return len(rows)


class FakeIndex:
    def __init__(self, events):
        self.events = events

    async def __call__(self, embedder, milvus):
        self.events.append(("index",))
        return IndexReport()


def _runner(scrape, store=None, missing=None, events=None, config=CONFIG):
    events = events if events is not None else scrape.events
    store, missing = store or InMemoryFetchRunStore(), missing or FakeMissing()
    fill = FakeFill(events)

    async def pause(seconds):
        events.append(("pause", seconds))

    runner = FetchRunner(config, store, FakeEmbedder(), FakeMilvus(), scrape=scrape, upsert=FakeUpsert(),
                         session_factory=FakeDb, index=FakeIndex(events), pause=pause,
                         find_known_job_urls=no_known_job_urls, find_missing_descriptions=missing,
                         fill_descriptions=fill)
    return runner, store, missing, fill


def test_a_fetch_run_fills_at_most_3_linkedin_job_postings_without_a_job_description_before_indexing():
    scrape = FakeScrape()
    runner, store, missing, fill = _runner(scrape)

    asyncio.run(runner.run_if_due(NOW))

    assert missing.limits == [3]
    (call,) = scrape.description_calls
    assert call == {"job_urls": MISSING[:3], "detail_pause_seconds": (3.0, 7.0)}
    assert [j["job_url"] for j in fill.filled] == MISSING[:3]
    kinds = [e[:1] if e[0] != "scrape" else e for e in scrape.events]
    assert kinds.index(("descriptions",)) > kinds.index(("scrape", "software engineer", "linkedin"))
    assert kinds.index(("fill",)) < kinds.index(("index",))
    (recorded,) = store.descriptions
    assert recorded[1].tried == 3 and recorded[1].filled == 3 and not recorded[1].blocked


def test_a_429_on_a_detail_page_starts_the_linkedin_board_pause_and_a_fetch_run_inside_it_fetches_none():
    blocked = FakeScrape(descriptions_result=lambda urls: DetailPages(
        [{"job_url": urls[0], "description": "Build services."}], tried=2, error=BLOCKED_429))
    store = InMemoryFetchRunStore()
    runner, _, _, fill = _runner(blocked, store=store)

    asyncio.run(runner.run_if_due(NOW))

    (recorded,) = store.descriptions
    assert (recorded[1].tried, recorded[1].filled, recorded[1].blocked) == (2, 1, True)
    assert [j["job_url"] for j in fill.filled] == MISSING[:1]

    # an hour later a LinkedIn pair would be due again, but LinkedIn is paused: no pair, no detail page
    config = replace(CONFIG, refresh_interval={"linkedin": timedelta(minutes=30), "indeed": timedelta(minutes=30)})
    later = FakeScrape()
    runner, _, missing, _ = _runner(later, store=store, config=config)
    asyncio.run(runner.run_if_due(NOW + timedelta(hours=1)))

    assert later.description_calls == [] and missing.limits == []
    assert {c["site_name"][0] for c in later.calls} == {"indeed"}

    # once the 2 h have passed, LinkedIn is back, detail pages included
    back = FakeScrape()
    runner, _, _, _ = _runner(back, store=store, config=config)
    asyncio.run(runner.run_if_due(NOW + timedelta(hours=2)))

    assert len(back.description_calls) == 1


def test_no_detail_page_is_fetched_after_a_watched_search_blocked_in_the_same_fetch_run():
    scrape = FakeScrape({("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error=BLOCKED_429)})
    runner, store, missing, _ = _runner(scrape)

    asyncio.run(runner.run_if_due(NOW))

    assert scrape.description_calls == [] and missing.limits == [] and store.descriptions == []


def test_the_backfill_runs_in_a_fetch_run_where_only_indeed_is_due():
    config = replace(CONFIG, refresh_interval={"linkedin": timedelta(hours=12), "indeed": timedelta(minutes=30)})
    store = InMemoryFetchRunStore()
    runner, _, _, _ = _runner(FakeScrape(), store=store, config=config)
    asyncio.run(runner.run_if_due(NOW))

    scrape = FakeScrape()
    runner, _, _, fill = _runner(scrape, store=store, config=config)
    asyncio.run(runner.run_if_due(NOW + timedelta(hours=1)))

    assert {c["site_name"][0] for c in scrape.calls} == {"indeed"}
    assert len(scrape.description_calls) == 1 and len(fill.filled) == 3


def test_with_no_job_posting_missing_a_job_description_no_detail_page_is_fetched_or_recorded():
    scrape = FakeScrape()
    runner, store, _, _ = _runner(scrape, missing=FakeMissing(urls=[]))

    asyncio.run(runner.run_if_due(NOW))

    assert scrape.description_calls == [] and store.descriptions == []


def test_the_backfill_only_looks_at_job_postings_that_are_not_expired():
    runner, _, missing, _ = _runner(FakeScrape())

    asyncio.run(runner.run_if_due(NOW))

    assert missing.posted_since == (NOW - timedelta(days=EXPIRY_DAYS)).date()


def test_a_backfill_that_raises_is_logged_and_the_fetch_run_still_indexes(caplog):
    events = []
    scrape = FakeScrape(events=events, descriptions_result=lambda urls: ConnectionError("LinkedIn went away"))
    runner, store, _, _ = _runner(scrape, events=events)

    with caplog.at_level(logging.INFO):
        result = asyncio.run(runner.run_if_due(NOW))

    assert result.ran and ("index",) in events and store.descriptions == []
    assert any("Job Description backfill failed" in r.getMessage() and r.exc_info for r in caplog.records)


def test_a_backfill_429_after_a_blocked_watched_search_is_the_2nd_fetch_run_blocked_in_a_row():
    """#45: a blocked backfill counts towards the lengthening Board Pause like a blocked Watched Search."""
    scrape = FakeScrape({("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error=BLOCKED_429)},
                        descriptions_result=lambda urls: DetailPages([], tried=1, error=BLOCKED_429))
    # Indeed is due every tick, so each tick is a Fetch Run; the LinkedIn pair only 12 h after it was tried
    config = replace(CONFIG, refresh_interval={"linkedin": timedelta(hours=12), "indeed": timedelta(minutes=30)})
    runner, _, missing, _ = _runner(scrape, config=config)
    asyncio.run(runner.run_if_due(NOW))  # the Watched Search is blocked: paused 2 h

    asyncio.run(runner.run_if_due(NOW + timedelta(hours=2)))  # no pair due, the backfill is blocked: paused 6 h
    assert len(scrape.description_calls) == 1

    asyncio.run(runner.run_if_due(NOW + timedelta(hours=7, minutes=30)))
    assert len(scrape.description_calls) == 1 and missing.limits == [3]
    asyncio.run(runner.run_if_due(NOW + timedelta(hours=8)))
    assert len(scrape.description_calls) == 2


def test_a_backfill_that_reads_detail_pages_without_a_429_starts_the_linkedin_board_pause_over():
    """#45: a Fetch Run whose only LinkedIn request is the backfill still resets the ladder when not blocked."""
    blocked = scrape_frame("linkedin", rows=0, error=BLOCKED_429)
    scrape = FakeScrape({("software engineer", "linkedin"): blocked})
    config = replace(CONFIG, refresh_interval={"linkedin": timedelta(hours=12), "indeed": timedelta(minutes=30)})
    runner, _, _, _ = _runner(scrape, config=config)
    asyncio.run(runner.run_if_due(NOW))  # the Watched Search is blocked: 1st in a row, paused 2 h
    asyncio.run(runner.run_if_due(NOW + timedelta(hours=2)))  # no pair due; the backfill reads its pages

    asyncio.run(runner.run_if_due(NOW + timedelta(hours=12)))  # the pair is due and blocked again

    # the 1st Fetch Run blocked in a row again, so paused 2 h, not 6 h: LinkedIn is back at 14 h, backfill included
    asyncio.run(runner.run_if_due(NOW + timedelta(hours=14)))
    assert len(scrape.description_calls) == 2  # at 2 h and at 14 h
