"""Pins the Fetch Run (#31, #32, #35, #37, #38, #40, #41; ADR 0006): every 30 min a Fetch Run fetches the Watched
Search × job board pairs that are due, 12 h after each was last tried whether or not it succeeded, longest-waiting
first and at most 1 LinkedIn and 4 Indeed pairs; with none due it returns `not_due` and records nothing. A manual
Fetch Run is the next one brought forward: the same due pairs, caps and Board Pause. A 429 ends that board's turn
in its Fetch Run and starts a Board Pause on it, derived from the records so a restart keeps it, while the other
board goes on. The n-th Fetch Run blocked in a row on a board pauses it for the n-th step of its ladder (2 h, 6 h,
12 h, 24 h), later ones for the last step; a Fetch Run that tried it without a 429 starts the ladder over. The
blocked WARNING names the Board Pause, n and the start of the streak, and at the last step another suggests
another IP (#45).

Each pair looks back to its Covered-Up-To plus a 12 h buffer, at most 30 days (30 days when never covered), sent as
`hours_old`, and requests `daily_quota × look-back days`, at least 10 and at most the board cap. A truncated fetch
(it returned all it requested) leaves Covered-Up-To where it was and the next asks for 100 more; one truncated while
requesting the board cap moves Covered-Up-To anyway and is recorded as truncated at the board cap.

A pair succeeds only when its board reported no error and returned at least one Job Posting; partial rows are saved
anyway. A scrape, save or record that raises fails only its own pair, and the Fetch Run carries on to indexing;
indexing or Expired removal that raises is logged without stopping the other or the summary line (#37). The boards
run in parallel, the pairs of one board one after another with a pause from the configured range between them; a
call while a Fetch Run is in progress is refused, and a Fetch Run stays in progress until it is over, the failure of
one that raises logged and its claim released even when cancelled (#38). A failed pair is logged at WARNING and the
Fetch Run ends with one summary line, all under one id (#26 style). A LinkedIn pair is sent the Job Postings already
saved with a Job Description and the configured detail-page pause (#40); other boards get neither.

Drives `FetchRunner.run_if_due` and `start` with a fake JobSpy scrape, an in-memory Fetch Run record store, a pause
that only records its durations, a fake upsert and indexer, and the shared DB / embedder / Milvus fakes.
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
    BLOCKED_429,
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
    scrape_frame,
)

NOW = datetime(2026, 12, 27, 9, 0)
LOOK_BACK_HOURS = 720  # the Expired Job Posting window, 30 days (#29)

CONFIG = WatchedSearchConfig(
    watched_searches=(WatchedSearch("software engineer", "Canada", ("linkedin", "indeed")),
                      WatchedSearch("data engineer", "Canada", ("linkedin", "indeed"))),
    daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(15.0, 30.0),
    pairs_per_fetch_run={"linkedin": 2, "indeed": 4})  # both Watched Searches on each board in one Fetch Run
# 14 Watched Searches on both boards, as shipped
FOURTEEN = WatchedSearchConfig(
    tuple(WatchedSearch(f"role {i:02d}", "Canada", ("linkedin", "indeed")) for i in range(14)),
    daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(0, 0))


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
                         index=index, pause=pause, find_known_job_urls=find_known_job_urls,
                         find_missing_descriptions=no_missing_descriptions)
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
        requested=100, returned=4, new=4, changed=0, error=None, succeeded=True, moved_covered_up_to=True)
    assert len(store.pairs) == 4 and {r for r, _ in store.pairs} == {run_id}
    assert sorted(result.outcomes, key=str) == sorted((o for _, o in store.pairs), key=str)


def test_a_board_error_zero_rows_and_partial_rows_are_not_succeeded_and_partial_rows_are_saved():
    runner, store, upsert, _ = _runner(FakeScrape({
        ("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="503 Service Unavailable"),
        ("software engineer", "indeed"): scrape_frame("indeed", rows=0),
        ("data engineer", "linkedin"): scrape_frame("linkedin", rows=2, error="503 Service Unavailable"),
    }))

    asyncio.run(runner.run_if_due(NOW))

    blocked = _outcome(store, "software engineer", "linkedin")
    assert (blocked.returned, blocked.error, blocked.succeeded) == (0, "503 Service Unavailable", False)
    empty = _outcome(store, "software engineer", "indeed")
    assert (empty.returned, empty.error, empty.succeeded) == (0, None, False)
    partial = _outcome(store, "data engineer", "linkedin")
    assert (partial.returned, partial.new, partial.error, partial.succeeded) == (
        2, 2, "503 Service Unavailable", False)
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


def test_the_pairs_of_one_board_run_one_after_another_with_a_pause_from_the_configured_range_between_them():
    events = []
    config = replace(FOURTEEN, pause_seconds=(15.0, 30.0), pairs_per_fetch_run={"indeed": 3},
                     watched_searches=tuple(replace(w, boards=("indeed",)) for w in FOURTEEN.watched_searches[:3]))
    runner, _, _, _ = _runner(FakeScrape(events=events), config=config, events=events)

    asyncio.run(runner.run_if_due(NOW))

    assert [e[:2] for e in events if e[0] == "scrape"] == [("scrape", f"role {i:02d}") for i in range(3)]
    assert [e[0] for e in events] == ["scrape", "pause", "scrape", "pause", "scrape"]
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
        ("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="503 Service Unavailable"),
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
                         r"on linkedin failed: 503 Service Unavailable$", line) for line in lines)
    assert sum("WARNING" in line for line in lines) == 1
    assert any("Fetch Run started: trigger=scheduled, 4 pairs (linkedin 2, indeed 2)" in line for line in lines)


# ── Look-back from Covered-Up-To (#35, #41) ─────────────────────────────────────────────────────────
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


def _manual_at(runner, now):
    """A manual Fetch Run at `now`, waited for: it fetches the longest-waiting pairs, due or not."""
    async def run():
        assert runner.start(now)
        await _until_idle(runner)

    asyncio.run(run())


def test_a_pair_looks_back_to_its_covered_up_to_plus_a_12h_buffer():
    scrape = _run_at(NOW - timedelta(days=3), NOW)

    # 72 h since Covered-Up-To + 12 h buffer = 84 h = 3.5 days: 25 × 84 // 24 = 87 on both boards
    assert _sent(scrape, since=2) == {("linkedin", 84, 87), ("indeed", 84, 87)}


def test_there_is_no_minimum_look_back_and_at_least_one_search_page_is_requested():
    every_2h = replace(ONE_SEARCH, refresh_interval={"linkedin": timedelta(hours=2), "indeed": timedelta(hours=2)})
    scrape = _run_at(NOW - timedelta(hours=2), NOW, config=every_2h)

    # 2 h + 12 h = 14 h: 25 × 14 // 24 = 14 Job Postings
    assert _sent(scrape, since=2) == {("linkedin", 14, 14), ("indeed", 14, 14)}
    # 12 h + 12 h at 5 a day would be 5: one search page, 10, is the least asked for
    config = replace(ONE_SEARCH, daily_quota=5)
    few = _run_at(NOW - timedelta(hours=12), NOW, config=config)
    assert _sent(few, since=2) == {("linkedin", 24, 10), ("indeed", 24, 10)}


def test_the_look_back_is_at_most_30_days():
    scrape = _run_at(NOW - timedelta(days=40), NOW)

    assert _sent(scrape, since=2) == {("linkedin", LOOK_BACK_HOURS, 100), ("indeed", LOOK_BACK_HOURS, 300)}


def test_a_pair_never_covered_looks_back_30_days():
    blocked = {("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="blocked")}
    scrape = _run_at(NOW - timedelta(days=2), NOW, results_per_run={0: blocked})

    assert _sent(scrape, since=2) == {("linkedin", LOOK_BACK_HOURS, 100), ("indeed", 60, 62)}


def test_a_pair_that_failed_last_time_looks_back_to_its_earlier_covered_up_to_while_its_sibling_does_not():
    blocked = {("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="blocked")}
    scrape = _run_at(NOW - timedelta(days=5), NOW - timedelta(days=1), NOW, results_per_run={1: blocked})

    # LinkedIn last covered 5 days ago (+12 h = 132 h); Indeed in the last Fetch Run (36 h)
    assert _sent(scrape, since=4) == {("linkedin", 132, 100), ("indeed", 36, 37)}


def test_each_watched_search_looks_back_to_its_own_covered_up_to():
    config = WatchedSearchConfig((WatchedSearch("software engineer", "Canada", ("indeed",)),
                                  WatchedSearch("data engineer", "Canada", ("indeed",))),
                                 daily_quota=25, board_caps={"indeed": 300}, pause_seconds=(0, 0))
    blocked = {("data engineer", "indeed"): scrape_frame("indeed", rows=0, error="blocked")}
    scrape = _run_at(NOW - timedelta(days=3), NOW, results_per_run={0: blocked}, config=config)

    assert {(c["search_term"], c["hours_old"]) for c in scrape.calls[2:]} == {
        ("software engineer", 84), ("data engineer", LOOK_BACK_HOURS)}


# ── Truncation (#41) ──────────────────────────────────────────────────────────────────────────────────────
INDEED_ONLY = WatchedSearchConfig((WatchedSearch("software engineer", "Canada", ("indeed",)),),
                                  daily_quota=25, board_caps={"indeed": 300}, pause_seconds=(0, 0))


def _returning(*counts):
    """Fake results per Fetch Run: Fetch Run i returns `counts[i]` Indeed Job Postings."""
    return {i: {("software engineer", "indeed"): scrape_frame("indeed", rows=n)} for i, n in enumerate(counts)}


def test_a_truncated_fetch_does_not_move_covered_up_to_and_the_next_asks_for_100_more():
    scrape = _run_at(NOW - timedelta(days=2), NOW - timedelta(hours=24), NOW - timedelta(hours=12),
                     results_per_run=_returning(5, 37, 50), config=INDEED_ONLY)

    requested = [c["results_wanted"] for c in scrape.calls]
    hours = [c["hours_old"] for c in scrape.calls]
    # run 0 covers; run 1 (36 h, 37 requested) returns all 37: truncated, Covered-Up-To stays at run 0;
    # run 2 looks back 48 h from run 0 and asks 37 + 100
    assert (hours[1:], requested[1:]) == ([36, 48], [37, 137])


def test_a_fetch_returning_fewer_than_requested_moves_covered_up_to():
    scrape = _run_at(NOW - timedelta(days=2), NOW - timedelta(hours=24), NOW - timedelta(hours=12),
                     results_per_run=_returning(5, 36, 5), config=INDEED_ONLY)

    assert [(c["hours_old"], c["results_wanted"]) for c in scrape.calls[1:]] == [(36, 37), (24, 25)]


def test_asking_for_more_never_exceeds_the_board_cap():
    config = replace(INDEED_ONLY, board_caps={"indeed": 120})
    scrape = _run_at(NOW - timedelta(days=2), NOW - timedelta(hours=24), NOW - timedelta(hours=12),
                     results_per_run=_returning(5, 37, 0), config=config)

    assert scrape.calls[2]["results_wanted"] == 120


def test_a_fetch_truncated_at_the_board_cap_moves_covered_up_to_and_is_recorded_as_such():
    config = replace(INDEED_ONLY, board_caps={"indeed": 30})
    scrape = FakeScrape()
    runner, store, _, _ = _runner(scrape, config=config)
    for now, rows in (((NOW - timedelta(days=2), 5), (NOW - timedelta(hours=24), 30),
                                     (NOW - timedelta(hours=12), 5))):
        scrape.results = {("software engineer", "indeed"): scrape_frame("indeed", rows=rows)}
        asyncio.run(runner.run_if_due(now))

    at_cap = store.pairs[1][1]
    assert (at_cap.requested, at_cap.returned, at_cap.truncated, at_cap.truncated_at_board_cap,
            at_cap.moved_covered_up_to) == (30, 30, True, True, True)
    # the next looks back from that fetch, not from the one before, and asks no more than usual
    assert (scrape.calls[2]["hours_old"], scrape.calls[2]["results_wanted"]) == (24, 25)


def test_a_fetch_truncated_below_the_cap_is_recorded_truncated_but_not_at_the_cap():
    scrape = FakeScrape()
    runner, store, _, _ = _runner(scrape, config=INDEED_ONLY)
    for now, rows in ((NOW - timedelta(days=2), 5), (NOW - timedelta(hours=24), 37)):
        scrape.results = {("software engineer", "indeed"): scrape_frame("indeed", rows=rows)}
        asyncio.run(runner.run_if_due(now))

    truncated = store.pairs[1][1]
    assert (truncated.requested, truncated.truncated, truncated.truncated_at_board_cap,
            truncated.moved_covered_up_to) == (37, True, False, False)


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

    # the next Fetch Run looks back to that fetch for LinkedIn only; Indeed was never tried, so is due at once
    since = len(scrape.calls)
    asyncio.run(runner.run_if_due(NOW))
    assert _sent(scrape, since=since) == {("linkedin", 84, 87), ("indeed", LOOK_BACK_HOURS, 300)}


# ── Which pairs a Fetch Run fetches (#41) ─────────────────────────────────────────────────────────────────


def _fetched(scrape, since=0):
    """(search term, board) of each JobSpy call after the first `since` calls, in call order per board."""
    return sorted((c["search_term"], c["site_name"][0]) for c in scrape.calls[since:])


def _recorded(term, board, returned, error=None, requested=100):
    """A pair outcome as a Fetch Run before this one recorded it."""
    succeeded = error is None and returned >= 1
    return PairOutcome(term, "Canada", board, LOOK_BACK_HOURS, requested, returned, returned, 0, error, succeeded,
                       moved_covered_up_to=succeeded)


def test_a_fetch_run_takes_at_most_1_linkedin_and_4_indeed_pairs_longest_waiting_first():
    scrape = FakeScrape()
    runner, _, _, _ = _runner(scrape, config=FOURTEEN)

    assert asyncio.run(runner.run_if_due(NOW)).ran

    # none tried yet: all have waited equally long, so config order decides
    assert _fetched(scrape) == sorted([("role 00", "linkedin")] + [(f"role {i:02d}", "indeed") for i in range(4)])


def test_the_14_never_succeeded_linkedin_pairs_drain_at_1_per_fetch_run():
    """After deploy every LinkedIn pair was tried once and blocked; they come back 1 per Fetch Run."""
    scrape = FakeScrape()
    runner, store, _, _ = _runner(scrape, config=FOURTEEN)

    async def seed():  # the Fetch Run of 2026-12-29: every LinkedIn pair blocked, every Indeed pair succeeded
        run_id = await store.start(NOW - timedelta(days=2), "scheduled")
        for i in range(14):
            await store.record_pair(run_id, _recorded(f"role {i:02d}", "linkedin", returned=0, error="429"))
            await store.record_pair(run_id, _recorded(f"role {i:02d}", "indeed", returned=1))

    asyncio.run(seed())
    linkedin_per_run = []
    for n in range(15):
        since = len(scrape.calls)
        asyncio.run(runner.run_if_due(NOW + n * timedelta(minutes=30)))
        linkedin_per_run.append([term for term, board in _fetched(scrape, since) if board == "linkedin"])

    assert linkedin_per_run[:14] == [[f"role {n:02d}"] for n in range(14)]
    assert linkedin_per_run[14] == []


def test_a_pair_is_due_12h_after_it_was_last_tried_whether_or_not_it_succeeded():
    blocked = {("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error="blocked")}
    scrape = FakeScrape(blocked)
    runner, store, _, _ = _runner(scrape, config=ONE_SEARCH)
    asyncio.run(runner.run_if_due(NOW - timedelta(hours=12)))

    not_yet = asyncio.run(runner.run_if_due(NOW - timedelta(minutes=30)))
    assert not_yet.status == "not_due" and len(scrape.calls) == 2 and len(store.runs) == 1

    assert asyncio.run(runner.run_if_due(NOW)).ran
    assert _fetched(scrape, since=2) == [("software engineer", "indeed"), ("software engineer", "linkedin")]


def test_the_refresh_interval_is_per_job_board():
    scrape = FakeScrape()
    config = replace(ONE_SEARCH, refresh_interval={"linkedin": timedelta(hours=12), "indeed": timedelta(hours=6)})
    runner, _, _, _ = _runner(scrape, config=config)
    asyncio.run(runner.run_if_due(NOW - timedelta(hours=6)))

    asyncio.run(runner.run_if_due(NOW))

    assert _fetched(scrape, since=2) == [("software engineer", "indeed")]


def test_the_pair_that_waited_longest_is_fetched_first():
    config = replace(FOURTEEN, watched_searches=FOURTEEN.watched_searches[:3],
                     pairs_per_fetch_run={"linkedin": 1, "indeed": 1})
    scrape = FakeScrape()
    runner, _, _, _ = _runner(scrape, config=config)
    for hours_ago in (20, 19, 18):  # tries role 00, then 01, then 02 on each board
        asyncio.run(runner.run_if_due(NOW - timedelta(hours=hours_ago)))

    asyncio.run(runner.run_if_due(NOW))

    assert _fetched(scrape, since=6) == [("role 00", "indeed"), ("role 00", "linkedin")]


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


# ── Board Pause after a block (#41) ───────────────────────────────────────────────────────────────────────


def test_a_linkedin_429_ends_linkedins_turn_and_indeed_carries_on():
    scrape = FakeScrape({("role 00", "linkedin"): scrape_frame("linkedin", rows=3, error=BLOCKED_429)})
    runner, store, upsert, _ = _runner(scrape, config=FOURTEEN)

    asyncio.run(runner.run_if_due(NOW))

    assert [term for term, board in _fetched(scrape) if board == "linkedin"] == ["role 00"]
    assert len([1 for _, board in _fetched(scrape) if board == "indeed"]) == 4
    blocked = _outcome(store, "role 00", "linkedin")
    assert (blocked.returned, blocked.succeeded, blocked.blocked) == (3, False, True)
    assert {"https://linkedin.test/0", "https://linkedin.test/2"} <= {j["job_url"] for j in upsert.saved}


def test_a_first_linkedin_429_starts_a_2h_board_pause_on_every_linkedin_pair_across_a_restart_while_indeed_goes_on():
    scrape = FakeScrape({("role 00", "linkedin"): scrape_frame("linkedin", rows=0, error=BLOCKED_429)})
    _, store, _, _ = _runner(scrape, config=FOURTEEN)
    linkedin_per_run, indeed_per_run = [], []
    for minutes in (0, 30, 60, 90, 120):
        runner, _, _, _ = _runner(scrape, config=FOURTEEN, store=store)  # a new process each time: a restart
        since = len(scrape.calls)
        asyncio.run(runner.run_if_due(NOW + timedelta(minutes=minutes)))
        fetched = _fetched(scrape, since)
        linkedin_per_run.append([t for t, b in fetched if b == "linkedin"])
        indeed_per_run.append(len([t for t, b in fetched if b == "indeed"]))

    assert linkedin_per_run == [["role 00"], [], [], [], ["role 01"]]
    assert indeed_per_run == [4, 4, 4, 2, 0]  # 14 Indeed pairs drain 4 at a time, unpaused


def test_an_indeed_429_ends_indeeds_turn_and_pauses_indeed_while_linkedin_goes_on():
    """#45: Indeed has a Board Pause too, as a precaution."""
    scrape = FakeScrape({("role 01", "indeed"): scrape_frame("indeed", rows=0, error=BLOCKED_429)})
    runner, store, _, _ = _runner(scrape, config=FOURTEEN)

    asyncio.run(runner.run_if_due(NOW))
    asyncio.run(runner.run_if_due(NOW + timedelta(minutes=30)))

    assert [t for t, board in _fetched(scrape) if board == "indeed"] == ["role 00", "role 01"]
    assert len([1 for _, board in _fetched(scrape) if board == "linkedin"]) == 2
    assert _outcome(store, "role 01", "indeed").blocked


def test_a_manual_fetch_run_takes_the_due_pairs_under_the_same_caps_and_pause():
    scrape = FakeScrape({("role 00", "linkedin"): scrape_frame("linkedin", rows=0, error=BLOCKED_429)})
    runner, store, _, _ = _runner(scrape, config=replace(FOURTEEN, watched_searches=FOURTEEN.watched_searches[:1]))
    asyncio.run(runner.run_if_due(NOW))  # both pairs tried; LinkedIn blocked: paused until NOW + 2 h

    _manual_at(runner, NOW + timedelta(hours=1))  # nothing due: nothing fetched, no Fetch Run recorded
    assert len(scrape.calls) == 2 and len(store.runs) == 1

    _manual_at(runner, NOW + timedelta(hours=12))  # both due again, LinkedIn no longer paused
    assert _fetched(scrape, since=2) == [("role 00", "indeed"), ("role 00", "linkedin")]
    assert [run["trigger"] for run in store.runs.values()] == ["scheduled", "manual"]


def test_a_manual_fetch_run_takes_at_most_the_per_fetch_run_cap_and_skips_a_paused_board():
    scrape = FakeScrape({("role 00", "linkedin"): scrape_frame("linkedin", rows=0, error=BLOCKED_429)})
    runner, _, _, _ = _runner(scrape, config=FOURTEEN)
    asyncio.run(runner.run_if_due(NOW))

    _manual_at(runner, NOW + timedelta(minutes=1))

    assert _fetched(scrape, since=5) == [(f"role {i:02d}", "indeed") for i in range(4, 8)]


# ── A Board Pause lengthens while a job board keeps blocking (#45) ─────────────────────────────────────────

LADDER = tuple(timedelta(hours=h) for h in (2, 6, 12, 24))
# one Watched Search on LinkedIn, due every 30 min, so only the Board Pause decides when LinkedIn is tried
LINKEDIN_ONLY = WatchedSearchConfig((WatchedSearch("software engineer", "Canada", ("linkedin",)),),
                                    daily_quota=25, board_caps={"linkedin": 30}, pause_seconds=(0, 0),
                                    refresh_interval={"linkedin": timedelta(minutes=30)},
                                    pairs_per_fetch_run={"linkedin": 1}, block_pause={"linkedin": LADDER})


def _ticks(runner, scrape, start, hours):
    """A scheduled Fetch Run every 30 min for `hours` from `start`; the hours after `start` at which a
    LinkedIn Watched Search was fetched."""
    tried = []
    for tick in range(hours * 2 + 1):
        since = len(scrape.calls)
        asyncio.run(runner.run_if_due(start + tick * timedelta(minutes=30)))
        if any(c["site_name"] == ["linkedin"] for c in scrape.calls[since:]):
            tried.append(tick / 2)
    return tried


def test_the_nth_fetch_run_blocked_in_a_row_uses_the_nth_ladder_step_and_later_ones_the_last():
    scrape = FakeScrape({("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error=BLOCKED_429)})
    runner, _, _, _ = _runner(scrape, config=LINKEDIN_ONLY)

    # paused 2 h, then 6 h, 12 h, 24 h, and 24 h for every block after that
    assert _ticks(runner, scrape, NOW, hours=70) == [0, 2, 8, 20, 44, 68]


def test_a_fetch_run_that_tried_the_board_without_a_429_resets_the_ladder_even_with_nothing_returned():
    blocked = scrape_frame("linkedin", rows=0, error=BLOCKED_429)
    scrape = FakeScrape({("software engineer", "linkedin"): blocked})
    runner, _, _, _ = _runner(scrape, config=LINKEDIN_ONLY)
    assert _ticks(runner, scrape, NOW, hours=2) == [0, 2]  # 2nd block in a row: paused 6 h

    scrape.results = {("software engineer", "linkedin"): scrape_frame("linkedin", rows=0)}  # a quiet try
    assert _ticks(runner, scrape, NOW + timedelta(hours=8), hours=0) == [0]

    scrape.results = {("software engineer", "linkedin"): blocked}
    # the next blocks are the 1st and 2nd in a row again: paused 2 h, then 6 h
    assert _ticks(runner, scrape, NOW + timedelta(hours=8, minutes=30), hours=10) == [0, 2, 8]


def _blocked_warnings(log_output):
    return [line.split("core.fetch_run: ", 1)[1] for line in log_output.getvalue().splitlines()
            if "WARNING" in line and "blocked" in line and "Watched Search" not in line]


def test_the_blocked_warning_names_the_board_pause_n_and_the_streak_start_and_the_last_step_suggests_another_ip(
        log_output):
    scrape = FakeScrape({("software engineer", "linkedin"): scrape_frame("linkedin", rows=0, error=BLOCKED_429)})
    runner, _, _, _ = _runner(scrape, config=LINKEDIN_ONLY)

    _ticks(runner, scrape, NOW, hours=44)  # blocked at 09:00, 11:00, 17:00, 05:00 and 05:00

    assert _blocked_warnings(log_output) == [
        "linkedin blocked: Board Pause 2:00:00 (1st Fetch Run blocked in a row, since 2026-12-27T09:00), "
        "0 pairs left for later",
        "linkedin blocked: Board Pause 6:00:00 (2nd Fetch Run blocked in a row, since 2026-12-27T09:00), "
        "0 pairs left for later",
        "linkedin blocked: Board Pause 12:00:00 (3rd Fetch Run blocked in a row, since 2026-12-27T09:00), "
        "0 pairs left for later",
        "linkedin blocked: Board Pause 24:00:00 (4th Fetch Run blocked in a row, since 2026-12-27T09:00), "
        "0 pairs left for later",
        "linkedin has been blocked since 2026-12-27T09:00 and now waits 24h between tries: try another IP "
        "(phone hotspot, router restart)",
        "linkedin blocked: Board Pause 24:00:00 (5th Fetch Run blocked in a row, since 2026-12-27T09:00), "
        "0 pairs left for later",
        "linkedin has been blocked since 2026-12-27T09:00 and now waits 24h between tries: try another IP "
        "(phone hotspot, router restart)"]
