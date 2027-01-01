"""Pins the Fetch Run (#31, #32, #35, #37): a call runs a Fetch Run over every Watched Search on each of its job boards
and records each pair's outcome as soon as that pair finishes. Each Watched Search × job board looks back to the
start of its own last successful Fetch Run plus a 24 h buffer, at least 48 h and at most 30 days (30 days when it
never succeeded), sent as `hours_old`, with `results_wanted = min(board cap, daily quota × look-back days)`. A pair
succeeds only when its board reported no error and returned at least one Job Posting; partial rows are saved
anyway. A scrape, save or record that raises fails only its own pair, and the Fetch Run carries on to indexing;
indexing or Expired removal that raises is logged without stopping the other or the summary line (#37).
Watched Searches run one after another with a pause from the configured range between them, the
boards of one in parallel; a call while a Fetch Run is in progress is refused, and a Fetch Run stays in progress
until it is over, the failure of one that raises logged and its claim released even when cancelled (#38). A
failed pair is logged at WARNING and the Fetch Run ends with one summary line, all under one id (#26 style).

A LinkedIn pair is sent the Job Postings already saved with a Job Description and the configured detail-page
pause, for the paced LinkedIn scrape (#40); other boards get neither.

A call runs a Fetch Run only when one is due (#32): none has run yet, or 24 h have passed since the last one
started, even a failed one; otherwise it returns `not_due`. A call from the schedule is recorded with trigger
"scheduled" and is refused while a manual Fetch Run holds the lock.

Drives `FetchRunner.run_if_due` with a fake JobSpy scrape, an in-memory Fetch Run record store, a pause that
only records its durations, a fake upsert and indexer, and the shared DB / embedder / Milvus fakes.
"""
import asyncio
import logging
import re
import threading
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from core.fetch_run import FetchRunner, PairOutcome
from core.rag.job_indexer import EXPIRY_DAYS, IndexReport
from core.watched_search_config import WatchedSearch, WatchedSearchConfig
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
    scrape_frame,
)

NOW = datetime(2026, 12, 27, 9, 0)
LOOK_BACK_HOURS = 720  # the Expired Job Posting window, 30 days (#29)

CONFIG = WatchedSearchConfig(
    watched_searches=(WatchedSearch("software engineer", "Canada", ("linkedin", "indeed")),
                      WatchedSearch("data engineer", "Canada", ("linkedin", "indeed"))),
    daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(15.0, 30.0))


class FakeIndex:
    def __init__(self):
        self.calls = 0

    async def __call__(self, embedder, milvus):
        self.calls += 1
        return IndexReport(indexed=3, methods={"rule": 3})


def _runner(scrape=None, config=CONFIG, events=None, upsert=None, store=None, index=None, milvus=None,
            find_known_job_urls=no_known_job_urls):
    events = events if events is not None else []
    store, upsert, index = store or InMemoryFetchRunStore(), upsert or FakeUpsert(), index or FakeIndex()

    async def pause(seconds):
        events.append(("pause", seconds))

    runner = FetchRunner(config, store, FakeEmbedder(), milvus or FakeMilvus(delete_count=2),
                         scrape=scrape or FakeScrape(events=events), upsert=upsert, session_factory=FakeDb,
                         index=index, pause=pause, find_known_job_urls=find_known_job_urls)
    return runner, store, upsert, index


async def _until_idle(runner):
    """Wait until the Fetch Run in flight (e.g. a manual one started in the background) has ended."""
    while runner.in_progress:
        await asyncio.sleep(0.01)


def _outcome(store, term, board) -> PairOutcome:
    return next(o for _, o in store.pairs if (o.search_term, o.board) == (term, board))


def test_on_a_first_fetch_run_every_watched_search_is_sent_on_each_board_looking_back_30_days():
    scrape = FakeScrape()
    runner, store, _, _ = _runner(scrape)

    result = asyncio.run(runner.run_if_due(NOW))

    assert result.ran
    sent = {(c["search_term"], c["location"], c["site_name"][0], c["hours_old"], c["results_wanted"])
            for c in scrape.calls}
    assert sent == {(term, "Canada", board, LOOK_BACK_HOURS, cap)
                    for term in ("software engineer", "data engineer")
                    for board, cap in (("linkedin", 100), ("indeed", 300))}
    assert len(scrape.calls) == 4


def test_results_wanted_is_the_daily_quota_times_the_look_back_days_when_under_the_cap():
    scrape = FakeScrape()
    config = WatchedSearchConfig((WatchedSearch("devops", "Canada", ("indeed",)),), daily_quota=2,
                                 board_caps={"indeed": 300}, pause_seconds=(0, 0))
    runner, _, _, _ = _runner(scrape, config=config)

    asyncio.run(runner.run_if_due(NOW))

    assert scrape.calls[0]["results_wanted"] == 2 * EXPIRY_DAYS


def test_each_pair_records_requested_returned_new_changed_error_and_succeeded():
    runner, store, _, _ = _runner(FakeScrape({("software engineer", "linkedin"): scrape_frame("linkedin", rows=4)}))

    result = asyncio.run(runner.run_if_due(NOW, trigger="manual"))

    run_id = next(iter(store.runs))
    assert store.runs[run_id]["started_at"] == NOW
    assert store.runs[run_id]["trigger"] == "manual"
    assert store.runs[run_id]["finished_at"] >= NOW
    assert _outcome(store, "software engineer", "linkedin") == PairOutcome(
        search_term="software engineer", location="Canada", board="linkedin", look_back_hours=LOOK_BACK_HOURS,
        requested=100, returned=4, new=4, changed=0, error=None, succeeded=True)
    assert len(store.pairs) == 4 and {r for r, _ in store.pairs} == {run_id}
    assert sorted(result.outcomes, key=str) == sorted((o for _, o in store.pairs), key=str)


def test_a_board_error_zero_rows_and_partial_rows_are_not_succeeded_and_partial_rows_are_saved():
    runner, store, upsert, _ = _runner(FakeScrape({
        ("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="429 Too Many Requests"),
        ("software engineer", "indeed"): scrape_frame("indeed", rows=0),
        ("data engineer", "linkedin"): scrape_frame("linkedin", rows=2, error="429 Too Many Requests"),
    }))

    asyncio.run(runner.run_if_due(NOW))

    blocked = _outcome(store, "software engineer", "linkedin")
    assert (blocked.returned, blocked.error, blocked.succeeded) == (0, "429 Too Many Requests", False)
    empty = _outcome(store, "software engineer", "indeed")
    assert (empty.returned, empty.error, empty.succeeded) == (0, None, False)
    partial = _outcome(store, "data engineer", "linkedin")
    assert (partial.returned, partial.new, partial.error, partial.succeeded) == (
        2, 2, "429 Too Many Requests", False)
    assert {"https://linkedin.test/0", "https://linkedin.test/1"} <= {j["job_url"] for j in upsert.saved}
    assert _outcome(store, "data engineer", "indeed").succeeded


def test_a_linkedin_pair_is_sent_its_known_job_postings_and_the_detail_pause_and_indeed_neither():
    """#40: the LinkedIn scrape skips the detail page of a Job Posting already saved with a Job Description."""
    scrape = FakeScrape()
    known = {"https://www.linkedin.com/jobs/view/1"}

    async def known_job_urls(db):
        assert isinstance(db, FakeDb)
        return known

    config = replace(CONFIG, detail_pause_seconds={"linkedin": (3.0, 7.0)})
    runner, _, _, _ = _runner(scrape, config=config, find_known_job_urls=known_job_urls)

    asyncio.run(runner.run_if_due(NOW))

    by_board = {board: [c for c in scrape.calls if c["site_name"] == [board]] for board in ("linkedin", "indeed")}
    assert all(c["known_job_urls"] == known and c["detail_pause_seconds"] == (3.0, 7.0)
               for c in by_board["linkedin"]) and len(by_board["linkedin"]) == 2
    assert not any({"known_job_urls", "detail_pause_seconds"} & c.keys() for c in by_board["indeed"])


def test_a_known_job_postings_lookup_that_raises_fails_only_the_linkedin_pair():
    async def known_job_urls(db):
        raise ConnectionError("MySQL is down")

    runner, store, _, _ = _runner(find_known_job_urls=known_job_urls)

    asyncio.run(runner.run_if_due(NOW))

    failed = _outcome(store, "software engineer", "linkedin")
    assert not failed.succeeded and "MySQL is down" in failed.error
    assert _outcome(store, "software engineer", "indeed").succeeded


def test_a_scrape_that_raises_fails_only_its_pair_while_the_other_board_succeeds():
    runner, store, _, _ = _runner(FakeScrape({("software engineer", "indeed"): RuntimeError("Indeed is down")}))

    result = asyncio.run(runner.run_if_due(NOW))

    failed = _outcome(store, "software engineer", "indeed")
    assert not failed.succeeded and "Indeed is down" in failed.error
    assert _outcome(store, "software engineer", "linkedin").succeeded
    assert result.ran and len(store.pairs) == 4


class UpsertDownOn(FakeUpsert):
    """Raises, as the MySQL upsert does in an outage, when given Job Postings from `board`."""

    def __init__(self, board):
        super().__init__()
        self.board = board

    async def __call__(self, db, job_dicts):
        if any(j["job_url"].startswith(f"https://{self.board}.") for j in job_dicts):
            raise ConnectionError("MySQL server has gone away")
        return await super().__call__(db, job_dicts)


def test_a_save_that_raises_fails_only_its_pair_and_the_fetch_run_carries_on_to_indexing(log_output):
    runner, store, upsert, index = _runner(upsert=UpsertDownOn("indeed"))

    result = asyncio.run(runner.run_if_due(NOW))

    assert result.ran and len(store.pairs) == 4
    for term in ("software engineer", "data engineer"):
        failed = _outcome(store, term, "indeed")
        assert (failed.returned, failed.new, failed.changed, failed.succeeded) == (1, 0, 0, False)
        assert failed.error == "save failed: ConnectionError: MySQL server has gone away"
        assert _outcome(store, term, "linkedin").succeeded
    assert index.calls == 1
    assert all(run["finished_at"] is not None for run in store.runs.values())
    output = log_output.getvalue()
    assert re.search(r"WARNING \[\w+\] core\.fetch_run: Watched Search 'data engineer' in 'Canada' on indeed "
                     r"failed after 1 Job Postings: save failed: ConnectionError: MySQL server has gone away$",
                     output, re.MULTILINE), output
    assert "4 pairs, 2 succeeded, 2 failed" in output


class StoreDownOn(InMemoryFetchRunStore):
    """Raises, as the MySQL record store does in an outage, when recording a pair on `board`."""

    def __init__(self, board):
        super().__init__()
        self.board = board

    async def record_pair(self, run_id, outcome):
        if outcome.board == self.board:
            raise ConnectionError("MySQL server has gone away")
        await super().record_pair(run_id, outcome)


def test_recording_that_raises_fails_only_its_pair_and_the_fetch_run_carries_on_to_indexing(log_output):
    runner, store, _, index = _runner(store=StoreDownOn("indeed"))

    result = asyncio.run(runner.run_if_due(NOW))

    assert result.ran
    assert sorted((o.search_term, o.board) for _, o in store.pairs) == [
        ("data engineer", "linkedin"), ("software engineer", "linkedin")]
    unrecorded = [o for o in result.outcomes if o.board == "indeed"]
    assert len(unrecorded) == 2
    assert all(not o.succeeded and o.error == "record failed: ConnectionError: MySQL server has gone away"
               for o in unrecorded)
    assert index.calls == 1
    output = log_output.getvalue()
    assert re.search(r"WARNING \[\w+\] core\.fetch_run: Watched Search 'software engineer' in 'Canada' on "
                     r"indeed failed after 1 Job Postings: record failed: ConnectionError: MySQL server has gone "
                     r"away$", output, re.MULTILINE), output
    assert "4 pairs, 2 succeeded, 2 failed" in output


class IndexDown(FakeIndex):
    async def __call__(self, embedder, milvus):
        self.calls += 1
        raise ConnectionError("Milvus is down")


class ExpiryCountingMilvus(FakeMilvus):
    """Counts Expired Job Posting removals; raises on them when given `error`."""

    def __init__(self, error=None):
        super().__init__(delete_count=2)
        self.deletes, self.error = 0, error

    def delete(self, collection, **kwargs):
        self.deletes += 1
        if self.error:
            raise self.error
        return super().delete(collection, **kwargs)


def test_indexing_that_raises_is_logged_and_expired_removal_and_the_summary_still_happen(log_output):
    milvus = ExpiryCountingMilvus()
    runner, store, _, _ = _runner(index=IndexDown(), milvus=milvus)

    result = asyncio.run(runner.run_if_due(NOW))

    assert result.ran and len(result.outcomes) == 4
    assert milvus.deletes == 1
    output = log_output.getvalue()
    assert re.search(r"ERROR \[\w+\] core\.job_posting_store: Indexing pending Job Postings failed$", output,
                     re.MULTILINE), output
    assert "ConnectionError: Milvus is down" in output
    assert re.search(r"Fetch Run finished in \d+ms: 4 pairs, 4 succeeded, 0 failed; .* 0 indexed \(none\), "
                     r"0 failed, 2 Expired removed", output), output


def test_expired_removal_that_raises_is_logged_and_the_summary_still_happens(log_output):
    runner, _, _, index = _runner(milvus=ExpiryCountingMilvus(error=ConnectionError("Milvus is down")))

    result = asyncio.run(runner.run_if_due(NOW))

    assert result.ran and len(result.outcomes) == 4 and index.calls == 1
    output = log_output.getvalue()
    assert re.search(r"ERROR \[\w+\] core\.job_posting_store: Removing Expired Job Postings failed$", output,
                     re.MULTILINE), output
    assert re.search(r"Fetch Run finished in \d+ms: 4 pairs, .* 3 indexed \(rule=3\), 0 failed, 0 Expired removed",
                     output), output


def test_failed_pairs_are_not_retried_within_the_fetch_run():
    scrape = FakeScrape({("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="blocked")})
    runner, _, _, _ = _runner(scrape)

    asyncio.run(runner.run_if_due(NOW))

    assert [(c["search_term"], c["site_name"][0]) for c in scrape.calls].count(
        ("software engineer", "linkedin")) == 1


def test_saved_job_postings_are_indexed_and_expired_job_postings_removed_once_per_fetch_run():
    runner, _, upsert, index = _runner()

    asyncio.run(runner.run_if_due(NOW))

    assert len(upsert.saved) == 4
    assert index.calls == 1


def test_watched_searches_run_one_after_another_with_a_pause_from_the_configured_range_between_them():
    events = []
    config = WatchedSearchConfig(CONFIG.watched_searches + (WatchedSearch("devops", "Canada", ("linkedin",)),),
                                 CONFIG.daily_quota, CONFIG.board_caps, CONFIG.pause_seconds)
    runner, _, _, _ = _runner(FakeScrape(events=events), config=config, events=events)

    asyncio.run(runner.run_if_due(NOW))

    kinds = [e[0] for e in events]
    assert kinds == ["scrape", "scrape", "pause", "scrape", "scrape", "pause", "scrape"]
    assert {e[1] for e in events[:2]} == {"software engineer"}
    assert {e[1] for e in events[3:5]} == {"data engineer"}
    assert all(15 <= seconds <= 30 for kind, seconds, *_ in events if kind == "pause")


def test_the_boards_of_one_watched_search_are_fetched_in_parallel():
    both_in_flight = threading.Barrier(2, timeout=5)  # breaks (and fails the pair) if boards run one by one
    config = WatchedSearchConfig(CONFIG.watched_searches[:1], CONFIG.daily_quota, CONFIG.board_caps, (0, 0))
    runner, store, _, _ = _runner(FakeScrape(before=lambda kwargs: both_in_flight.wait()), config=config)

    asyncio.run(runner.run_if_due(NOW))

    assert all(o.succeeded for _, o in store.pairs)


def test_a_call_while_a_fetch_run_is_in_progress_is_refused_at_once():
    started, release = threading.Event(), threading.Event()

    def hold(kwargs):
        started.set()
        release.wait(5)

    runner, store, _, _ = _runner(FakeScrape(before=hold))

    async def scenario():
        first = asyncio.create_task(runner.run_if_due(NOW))
        while not started.is_set():
            await asyncio.sleep(0.01)
        second = await asyncio.wait_for(runner.run_if_due(NOW), timeout=1)
        release.set()
        return await first, second

    first, second = asyncio.run(scenario())

    assert first.ran
    assert not second.ran and second.status == "in_progress"
    assert len(store.runs) == 1
    # the lock is released once the Fetch Run ends
    assert asyncio.run(runner.run_if_due(NOW + timedelta(days=1))).ran


def test_a_manual_fetch_run_that_raises_is_still_in_progress_while_its_failure_is_logged(log_output):
    runner, _, _, _ = _runner(store=FetchRunStoreDown(), config=ONE_SEARCH)
    in_progress_when_logged = []

    class Watch(logging.Handler):
        def emit(self, record):
            if record.getMessage() == "Fetch Run failed":
                in_progress_when_logged.append(runner.in_progress)

    async def scenario():
        assert runner.start(NOW)
        await _until_idle(runner)

    watch = Watch()
    logging.getLogger("core.fetch_run").addHandler(watch)
    try:
        asyncio.run(scenario())
    finally:
        logging.getLogger("core.fetch_run").removeHandler(watch)

    # so a caller that waits for `in_progress` to turn False finds the failure in the log (#38)
    assert in_progress_when_logged == [True]
    assert not runner.in_progress


def test_a_scheduled_fetch_run_that_raises_releases_its_claim():
    runner, _, _, _ = _runner(store=FetchRunStoreDown(), config=ONE_SEARCH)

    with pytest.raises(RuntimeError, match="MySQL went away"):
        asyncio.run(runner.run_if_due(NOW))

    assert not runner.in_progress


def test_a_failed_pair_logs_a_warning_and_the_fetch_run_one_summary_line_under_one_id(log_output):
    runner, _, _, _ = _runner(FakeScrape({
        ("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="429 Too Many Requests"),
        ("data engineer", "linkedin"): scrape_frame("linkedin", rows=1, warnings=["unreadable job page"] * 2),
    }))

    asyncio.run(runner.run_if_due(NOW))

    output = log_output.getvalue()
    summary = re.search(r"INFO  \[(\w+)\] core\.fetch_run: Fetch Run finished in \d+ms: 4 pairs, 3 succeeded, "
                        r"1 failed; 3 returned, 3 new, 0 changed; 3 indexed \(rule=3\), 0 failed, "
                        r"2 Expired removed; 2 JobSpy warnings$", output, re.MULTILINE)
    assert summary, output
    lines = log_lines(log_output, summary.group(1))
    assert any(re.search(r"WARNING \[\w+\] core\.fetch_run: Watched Search 'software engineer' in 'Canada' "
                         r"on linkedin failed: 429 Too Many Requests$", line) for line in lines)
    assert sum("WARNING" in line for line in lines) == 1
    assert any("Fetch Run started: trigger=scheduled, 2 Watched Searches" in line for line in lines)


# ── Look-back per Watched Search × job board (#35) ─────────────────────────────────────────────────────────
ONE_SEARCH = WatchedSearchConfig((WatchedSearch("software engineer", "Canada", ("linkedin", "indeed")),),
                                 daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(0, 0))


def _sent(scrape, since=0):
    """(board, hours_old, results_wanted) of each JobSpy call after the first `since` calls."""
    return {(c["site_name"][0], c["hours_old"], c["results_wanted"]) for c in scrape.calls[since:]}


def _run_at(*nows, results_per_run=None, config=ONE_SEARCH):
    """Fetch Runs at each `now` in turn on one runner; `results_per_run[i]` are the fake JobSpy results of
    Fetch Run i (one row and no error otherwise). Returns the scrape, so a test reads what each run sent."""
    scrape = FakeScrape()
    runner, _, _, _ = _runner(scrape, config=config)
    for i, now in enumerate(nows):
        scrape.results = (results_per_run or {}).get(i, {})
        asyncio.run(runner.run_if_due(now))
    return scrape


def test_a_pair_looks_back_to_the_start_of_its_last_success_plus_a_24h_buffer():
    scrape = _run_at(NOW - timedelta(days=3), NOW)

    # 72 h since the last success + 24 h buffer = 96 h = 4 days: 25 × 4 = 100 on both boards
    assert _sent(scrape, since=2) == {("linkedin", 96, 100), ("indeed", 96, 100)}


def test_the_look_back_is_at_least_48h():
    scrape = FakeScrape()
    runner, _, _, _ = _runner(scrape, config=ONE_SEARCH)
    asyncio.run(runner.run_if_due(NOW - timedelta(hours=12)))

    async def manual_fetch_run():  # not due yet, so only a manual Fetch Run comes this soon
        assert runner.start(NOW)
        await _until_idle(runner)

    asyncio.run(manual_fetch_run())

    assert _sent(scrape, since=2) == {("linkedin", 48, 50), ("indeed", 48, 50)}


def test_the_look_back_is_at_most_30_days():
    scrape = _run_at(NOW - timedelta(days=40), NOW)

    assert _sent(scrape, since=2) == {("linkedin", LOOK_BACK_HOURS, 100), ("indeed", LOOK_BACK_HOURS, 300)}


def test_a_pair_that_never_succeeded_looks_back_30_days():
    blocked = {("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="429 Too Many Requests")}
    scrape = _run_at(NOW - timedelta(days=2), NOW, results_per_run={0: blocked})

    assert _sent(scrape, since=2) == {("linkedin", LOOK_BACK_HOURS, 100), ("indeed", 72, 75)}


def test_results_wanted_grows_with_the_look_back_until_the_board_cap():
    sent = {}
    for days in (1, 2, 4, 5, 11, 12, 20):
        scrape = _run_at(NOW - timedelta(days=days), NOW)
        sent[days] = {board: wanted for board, _, wanted in _sent(scrape, since=2)}

    # look-back days = days since the last success + 1 (the buffer), at least 2; LinkedIn caps at 100,
    # Indeed at 300
    assert sent == {1: {"linkedin": 50, "indeed": 50}, 2: {"linkedin": 75, "indeed": 75},
                    4: {"linkedin": 100, "indeed": 125}, 5: {"linkedin": 100, "indeed": 150},
                    11: {"linkedin": 100, "indeed": 300}, 12: {"linkedin": 100, "indeed": 300},
                    20: {"linkedin": 100, "indeed": 300}}


def test_a_pair_that_failed_last_fetch_run_looks_back_to_its_earlier_success_while_its_sibling_does_not():
    blocked = {("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="429 Too Many Requests")}
    scrape = _run_at(NOW - timedelta(days=5), NOW - timedelta(days=1), NOW, results_per_run={1: blocked})

    # LinkedIn last succeeded 5 days ago (+24 h = 144 h); Indeed in the last Fetch Run (48 h: the floor)
    assert _sent(scrape, since=4) == {("linkedin", 144, 100), ("indeed", 48, 50)}


def test_each_watched_search_looks_back_to_its_own_last_success():
    config = WatchedSearchConfig((WatchedSearch("software engineer", "Canada", ("indeed",)),
                                  WatchedSearch("data engineer", "Canada", ("indeed",))),
                                 daily_quota=25, board_caps={"indeed": 300}, pause_seconds=(0, 0))
    blocked = {("data engineer", "indeed"): scrape_frame("indeed", rows=0, error="blocked")}
    scrape = _run_at(NOW - timedelta(days=3), NOW, results_per_run={0: blocked}, config=config)

    assert {(c["search_term"], c["hours_old"]) for c in scrape.calls[2:]} == {
        ("software engineer", 96), ("data engineer", LOOK_BACK_HOURS)}


def test_a_pair_is_recorded_as_soon_as_it_finishes_so_an_interrupted_fetch_run_keeps_its_success():
    release = threading.Event()

    def hold_indeed(kwargs):
        if kwargs["site_name"] == ["indeed"]:
            release.wait(5)

    scrape = FakeScrape(before=hold_indeed)
    runner, store, _, _ = _runner(scrape, config=ONE_SEARCH)

    async def interrupted():
        run = asyncio.create_task(runner.run_if_due(NOW - timedelta(days=3)))
        for _ in range(500):
            if store.pairs:
                break
            await asyncio.sleep(0.01)
        recorded_while_indeed_ran = [(o.board, o.succeeded) for _, o in store.pairs]
        run.cancel()  # the app closes while Indeed is still being fetched
        release.set()
        try:
            await run
        except asyncio.CancelledError:
            pass
        return recorded_while_indeed_ran

    assert asyncio.run(interrupted()) == [("linkedin", True)]
    assert not runner.in_progress  # a cancelled Fetch Run releases its claim (#38)
    assert [(o.board, o.succeeded) for _, o in store.pairs] == [("linkedin", True)]

    # the next Fetch Run looks back to that success for LinkedIn only
    since = len(scrape.calls)
    asyncio.run(runner.run_if_due(NOW))
    assert _sent(scrape, since=since) == {("linkedin", 96, 100), ("indeed", LOOK_BACK_HOURS, 300)}


# ── Whether a Fetch Run is due (#32) ──────────────────────────────────────────────────────────────────────
def test_a_fetch_run_is_not_due_under_24h_since_the_last_one_started():
    scrape = FakeScrape()
    runner, store, _, _ = _runner(scrape, config=ONE_SEARCH)
    asyncio.run(runner.run_if_due(NOW - timedelta(hours=23, minutes=59)))
    calls = len(scrape.calls)

    result = asyncio.run(runner.run_if_due(NOW))

    assert not result.ran and result.status == "not_due"
    assert len(scrape.calls) == calls and len(store.runs) == 1


def test_a_fetch_run_is_due_when_none_has_run_and_is_recorded_as_scheduled():
    runner, store, _, _ = _runner(config=ONE_SEARCH)

    result = asyncio.run(runner.run_if_due(NOW))

    assert result.ran
    assert [run["trigger"] for run in store.runs.values()] == ["scheduled"]


def test_a_fetch_run_is_due_24h_after_the_last_one_started():
    runner, store, _, _ = _runner(config=ONE_SEARCH)
    asyncio.run(runner.run_if_due(NOW - timedelta(hours=24)))

    assert asyncio.run(runner.run_if_due(NOW)).ran
    assert len(store.runs) == 2


def test_due_ness_is_measured_from_the_start_of_a_failed_fetch_run_too():
    blocked = {("software engineer", board): scrape_frame(board, rows=0, error="429 Too Many Requests")
               for board in ("linkedin", "indeed")}
    scrape = FakeScrape(blocked)
    runner, store, _, _ = _runner(scrape, config=ONE_SEARCH)
    asyncio.run(runner.run_if_due(NOW - timedelta(hours=2)))  # every pair failed

    assert asyncio.run(runner.run_if_due(NOW)).status == "not_due"
    assert len(scrape.calls) == 2 and len(store.runs) == 1


def test_a_scheduled_call_is_refused_while_a_manual_fetch_run_holds_the_lock():
    started, release = threading.Event(), threading.Event()

    def hold(kwargs):
        started.set()
        release.wait(5)

    runner, store, _, _ = _runner(FakeScrape(before=hold), config=ONE_SEARCH)

    async def scenario():
        assert runner.start(NOW, trigger="manual")
        while not started.is_set():
            await asyncio.sleep(0.01)
        scheduled = await asyncio.wait_for(runner.run_if_due(NOW + timedelta(days=2)), timeout=1)
        release.set()
        await _until_idle(runner)
        return scheduled

    assert asyncio.run(scenario()).status == "in_progress"
    assert [run["trigger"] for run in store.runs.values()] == ["manual"]
