"""Pins the Fetch Run (#31): one call runs a Fetch Run over every Watched Search on each of its job boards and
records each pair's outcome. Every pair uses the never-succeeded defaults: a look-back of the Expired Job
Posting window as `hours_old` and `results_wanted = min(board cap, daily quota × look-back days)`. A pair
succeeds only when its board reported no error and returned at least one Job Posting; partial rows are saved
anyway. Watched Searches run one after another with a pause from the configured range between them, the
boards of one in parallel; a call while a Fetch Run is in progress is refused. A failed pair is logged at
WARNING and the Fetch Run ends with one summary line, all under one id (#26 style).

Drives `FetchRunner.run_if_due` with a fake JobSpy scrape, an in-memory Fetch Run record store, a pause that
only records its durations, a fake upsert and indexer, and the shared DB / embedder / Milvus fakes.
"""
import asyncio
import re
import threading
from datetime import datetime

import pandas as pd

from core.fetch_run import FetchRunner, PairOutcome
from core.rag.job_indexer import EXPIRY_DAYS, IndexReport
from core.watched_search_config import WatchedSearch, WatchedSearchConfig
from db.crud import UpsertCounts
from tests.graph.fakes import FakeDb, FakeEmbedder, FakeMilvus, log_lines

NOW = datetime(2026, 12, 27, 9, 0)
LOOK_BACK_HOURS = EXPIRY_DAYS * 24  # 720 once an Expired Job Posting is 30 days old (#29)

CONFIG = WatchedSearchConfig(
    watched_searches=(WatchedSearch("software engineer", "Canada", ("linkedin", "indeed")),
                      WatchedSearch("data engineer", "Canada", ("linkedin", "indeed"))),
    daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(15.0, 30.0))


def _frame(board, rows=1, error=None, warnings=()):
    df = pd.DataFrame([{"site": board, "job_url": f"https://{board}.test/{i}", "title": "Backend Engineer",
                        "description": "Build services."} for i in range(rows)])
    df.attrs = {"errors": {board: error} if error else {}, "warnings": {board: list(warnings)} if warnings else {}}
    return df


class FakeScrape:
    """JobSpy-shaped: `results[(search_term, board)]` is the DataFrame (or exception) for that pair; one row
    and no error otherwise. Records each call's keyword arguments and appends to the shared `events`."""

    def __init__(self, results=None, events=None, before=None):
        self.results, self.calls = results or {}, []
        self.events = events if events is not None else []
        self.before = before
        self._lock = threading.Lock()

    def __call__(self, **kwargs):
        (board,) = kwargs["site_name"]
        with self._lock:
            self.calls.append(kwargs)
            self.events.append(("scrape", kwargs["search_term"], board))
        if self.before:
            self.before(kwargs)
        result = self.results.get((kwargs["search_term"], board), _frame(board))
        if isinstance(result, Exception):
            raise result
        return result


class InMemoryFetchRunStore:
    def __init__(self):
        self.runs, self.pairs = {}, []

    async def start(self, started_at, trigger):
        run_id = len(self.runs) + 1
        self.runs[run_id] = {"started_at": started_at, "trigger": trigger, "finished_at": None}
        return run_id

    async def record_pair(self, run_id, outcome):
        self.pairs.append((run_id, outcome))

    async def finish(self, run_id, finished_at):
        self.runs[run_id]["finished_at"] = finished_at


class FakeUpsert:
    """Every Job Posting it is given is new."""

    def __init__(self):
        self.saved = []

    async def __call__(self, db, job_dicts):
        self.saved.extend(job_dicts)
        return UpsertCounts(saved=len(job_dicts), new=len(job_dicts), changed=0)


class FakeIndex:
    def __init__(self):
        self.calls = 0

    async def __call__(self, embedder, milvus):
        self.calls += 1
        return IndexReport(indexed=3, methods={"rule": 3})


def _runner(scrape=None, config=CONFIG, events=None):
    events = events if events is not None else []
    store, upsert, index = InMemoryFetchRunStore(), FakeUpsert(), FakeIndex()

    async def pause(seconds):
        events.append(("pause", seconds))

    runner = FetchRunner(config, store, FakeEmbedder(), FakeMilvus(delete_count=2),
                         scrape=scrape or FakeScrape(events=events), upsert=upsert, session_factory=FakeDb,
                         index=index, pause=pause)
    return runner, store, upsert, index


def _outcome(store, term, board) -> PairOutcome:
    return next(o for _, o in store.pairs if (o.search_term, o.board) == (term, board))


def test_every_watched_search_is_sent_on_each_board_with_the_full_look_back_and_capped_results_wanted():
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
    runner, store, _, _ = _runner(FakeScrape({("software engineer", "linkedin"): _frame("linkedin", rows=4)}))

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
        ("software engineer", "linkedin"): _frame("linkedin", rows=0, error="429 Too Many Requests"),
        ("software engineer", "indeed"): _frame("indeed", rows=0),
        ("data engineer", "linkedin"): _frame("linkedin", rows=2, error="429 Too Many Requests"),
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


def test_a_scrape_that_raises_fails_only_its_pair_while_the_other_board_succeeds():
    runner, store, _, _ = _runner(FakeScrape({("software engineer", "indeed"): RuntimeError("Indeed is down")}))

    result = asyncio.run(runner.run_if_due(NOW))

    failed = _outcome(store, "software engineer", "indeed")
    assert not failed.succeeded and "Indeed is down" in failed.error
    assert _outcome(store, "software engineer", "linkedin").succeeded
    assert result.ran and len(store.pairs) == 4


def test_failed_pairs_are_not_retried_within_the_fetch_run():
    scrape = FakeScrape({("software engineer", "linkedin"): _frame("linkedin", rows=0, error="blocked")})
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
    assert asyncio.run(runner.run_if_due(NOW)).ran  # the lock is released once the Fetch Run ends


def test_a_failed_pair_logs_a_warning_and_the_fetch_run_one_summary_line_under_one_id(log_output):
    runner, _, _, _ = _runner(FakeScrape({
        ("software engineer", "linkedin"): _frame("linkedin", rows=0, error="429 Too Many Requests"),
        ("data engineer", "linkedin"): _frame("linkedin", rows=1, warnings=["unreadable job page"] * 2),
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
