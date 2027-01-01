"""Fetch Run: one small, frequent step of fetching, over the few Watched Search × job board pairs that are due
(#28, #31, #35, #37, #40, #41, #42, #45; ADR 0006).

`FetchRunner` has two ways in. `run_if_due(now, trigger)` runs a Fetch Run over the pairs due at `now` and
returns each pair's outcome, or status `not_due` when none is (no Fetch Run is recorded, nothing is indexed).
Both ways in fetch the same pairs.
`start(now, trigger)` is the manual Fetch Run (below). `in_progress` says whether a Fetch Run is in flight.

Which pairs a Fetch Run fetches (#41), all derived from the Fetch Run records (`FetchRunStore.pair_histories`,
`board_tries`), so a restart changes nothing:
- a pair is **due** its board's refresh interval (`refresh_interval`, 12 h) after it was last *tried*, the
  start of the latest Fetch Run that fetched it, whether or not that fetch succeeded. A pair never tried is
  due at once;
- per job board, the due pairs that waited longest (last tried earliest, never tried first, then config
  order) are taken, at most that board's `pairs_per_fetch_run` (1 LinkedIn, 4 Indeed);
- a **Board Pause** (#41, #45): a pair whose board error carries HTTP 429 is recorded `blocked`, on any board.
  On a board with a `block_pause` ladder (LinkedIn and Indeed, 2 h, 6 h, 12 h, 24 h) it also ends that
  board's turn in its Fetch Run (the pair fails; its rows are saved). No pair on that board is then fetched
  until the n-th step of its ladder has passed since the start of that Fetch Run, the last step for every n
  past the ladder, where n is the board's **block streak** (`block_streaks`): the Fetch Runs in a row in
  which it answered 429 (a pair or, on LinkedIn, the Job Description backfill), since the latest Fetch Run
  that sent it a request and got no 429, even one that returned no Job Postings. There is no give-up: past
  the ladder the board is tried once per last step, as long as it keeps blocking, until its first 429. Boards
  without a ladder carry on. Nothing is retried within a Fetch Run: this pause across Fetch Runs is not the
  in-Fetch-Run back-off ADR 0006 rejected.
Due-ness and pauses are compared with `TICK_SLACK` to spare, so a tick a few seconds early (MySQL keeps whole
seconds) does not put a pair off by a whole `SCHEDULE_INTERVAL`.

What each pair asks for:
- its **look-back** (JobSpy's `hours_old`) runs back to its **Covered-Up-To** point plus `LOOK_BACK_BUFFER`
  (12 h) for Job Postings published while that fetch ran, at most the Expired Job Posting window
  (`EXPIRY_DAYS`, 30 days), which is also the look-back of a pair never covered. There is no minimum;
- it requests `daily_quota × look-back days`, at least `MIN_REQUESTED` (one search page) and at most the
  board cap; after a fetch **truncated** below the board cap it asks for `ASK_MORE` (100) more than that
  fetch did, still at most the cap.
Both boards order by relevance, not date (#39), so a fetch that returns fewer Job Postings than requested has
returned all of its look-back, and one returning as many (truncated) may have missed some anywhere in it. A
pair's Covered-Up-To moves to the start of its Fetch Run when it succeeds and was not truncated, or was
truncated while already requesting the board cap: that fetch is recorded `truncated_at_board_cap` and its
least relevant Job Postings are lost (#44). Each pair outcome records `truncated`, `truncated_at_board_cap`,
`moved_covered_up_to` and `blocked`; the store derives Covered-Up-To from `moved_covered_up_to` alone.

The **Job Description backfill** (#42): a LinkedIn Job Posting whose detail page could not be read was saved
without a Job Description. In LinkedIn's turn of each Fetch Run, after its pairs and unless LinkedIn is paused
or one of them was blocked in this Fetch Run, the Fetch Run also fetches the detail page of at most
`DESCRIPTIONS_PER_FETCH_RUN` (3) of them, picked at random among those not Expired
(`db.crud.linkedin_job_urls_without_description`), with the configured detail-page pause before each
(`LinkedInScrape.descriptions`). It runs even in a Fetch Run with no LinkedIn pair due. Each Job Description read
is filled in (`db.crud.fill_job_descriptions`), which makes its Job Posting pending, so this Fetch Run's indexing
takes it. What it did is recorded on the Fetch Run (`FetchRunStore.record_descriptions`); a 429 there is
recorded `blocked` and counts towards the LinkedIn Board Pause like a blocked pair; a backfill that requested a
detail page without a 429 resets it (`board_tries`). A backfill step that raises is logged and stops only the
backfill; a 429 is still recorded when the fill fails.

`board_statuses(now)` is what the jobs page shows (#36, `GET /jobs/boards`): for each job board the Watched
Searches name, in config order, the start of the latest Fetch Run in which any Watched Search succeeded on it,
and whether that is more than `STALE_AFTER` (24 h) before `now`. A board that never succeeded is stale too.
With it (#46), from the same `block_streaks` and ladder the Board Pause is decided by: `blocked_since` and
`blocked_fetch_runs`, the start and length of its current block streak (None and 0 when it has none), and, while
it is in a Board Pause, `paused_until` and `board_pause_hours` (None otherwise). A board without a ladder can
have a block streak but is never in a Board Pause.

`run_on_schedule(runner)` is the caller behind scheduled Fetch Runs: the FastAPI lifespan runs it as a
background task that calls `run_if_due` right away and then every `SCHEDULE_INTERVAL` (30 min), until it is
cancelled on shutdown. It only keeps time and logs a call that raises, so the next tick still comes. A sleeping
machine fetches nothing; the look-back from Covered-Up-To closes the gap when it wakes.

A Fetch Run:
- fetches its boards in parallel and the pairs of one board one after another, with a random pause drawn
  from `pause_seconds` between two of them;
- scrapes LinkedIn with the paced LinkedIn scrape (`core/linkedin_scrape.py`, #40), other boards with
  JobSpy's `scrape_jobs` (`JobBoardScrape`). A LinkedIn pair is sent the job_urls of the LinkedIn Job
  Postings already saved with a Job Description, read from MySQL just before it is scraped, whose detail
  pages it skips, and the configured pause before each other detail page. A lookup that raises fails only
  that pair, like a scrape that raises;
- judges a pair succeeded only when its board is absent from JobSpy's `attrs["errors"]` and returned at
  least one Job Posting. JobSpy does not raise when a board blocks it (a LinkedIn 429 comes back as an
  error and zero or partial rows), so a blocked board is never mistaken for a quiet day. Rows from a failed
  pair are saved anyway;
- contains a save or record error (the upsert or `FetchRunStore.record_pair` raising, e.g. a MySQL
  outage) to its own pair (#37): a save error records the pair as failed with "save failed: …" and no new
  or changed Job Postings; a pair whose recording raises is reported failed with "record failed: …" in the
  result and the logs (it was not recorded, so it counts as never tried and is due again next tick). The
  rest of the Fetch Run, indexing and Expired removal included, carries on, and an indexing or Expired
  removal error is logged without stopping the other step or the summary line;
- saves each pair's Job Postings through the shared upsert (`core/job_posting_store.py`) as soon as that
  pair's scrape is done and records its outcome straight away, so a Fetch Run cut short keeps the pairs
  already done; then indexes the pending Job Postings and removes Expired Job Postings from Milvus, at the
  end of every Fetch Run (one runs at a time, so no lock is needed);
- logs, under one id (the caller's request id, or a fresh one for a scheduled Fetch Run), a start line naming
  how many pairs per board it takes, a line per paused board, one INFO line per pair, a WARNING per failed
  pair with the board's error, and one summary line that also counts JobSpy's `attrs["warnings"]`. A board
  with a Board Pause blocked in the Fetch Run gets a WARNING naming its Board Pause, its block streak and
  when that began; once the Board Pause is at its ladder's last step, another suggests trying another IP.

`FetchRunner.start(now, trigger)` starts a manual Fetch Run (#34) in the background and returns at once; one
that raises is logged with its traceback under the caller's id. It is the next Fetch Run, brought forward: the
same due pairs, per-board caps and Board Pauses, so it never fetches every pair at once nor a pair before its
refresh interval (with none due it logs so at INFO and records nothing). `in_progress`
turns False only once a Fetch Run is over (#38): each way in releases its claim last, in a `finally`, so a
caller waiting on it finds a manual Fetch Run's failure already logged, and a cancelled Fetch Run releases it
too. Who may call it is decided at the route: `POST /jobs/fetch` is admin only (#33, `api.deps.require_admin`).

Only one Fetch Run is in flight per process: a call while one runs is refused at once (`run_if_due`
returns status `in_progress`, `start` returns False), never queued. A call claims the Fetch Run before it
yields, so a second call straight after is refused too. One uvicorn worker is assumed, as everywhere else.

Every collaborator is injected (scrape, record store, upsert and its session factory, the known LinkedIn
Job Postings lookup, the backfill's lookup and fill, indexer, embedder, Milvus, pause, config), so tests drive
the whole Fetch Run offline.
"""
import asyncio
import logging
import math
import random
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Literal, Protocol

from jobspy import scrape_jobs
from pymilvus import MilvusClient

from core.embedding import Embedder
from core.job_posting_store import index_and_expire, save_job_postings, to_job_dicts
from core.linkedin_scrape import LINKEDIN, DetailPages, LinkedInScrape
from core.logging_config import elapsed_ms, request_id_var, truncate
from core.rag.job_indexer import EXPIRY_DAYS, index_pending_jobs
from core.watched_search_config import DETAIL_PAGE_BOARDS, WatchedSearch, WatchedSearchConfig
from db.crud import (
    UpsertCounts,
    fill_job_descriptions,
    linkedin_job_urls_with_description,
    linkedin_job_urls_without_description,
    upsert_jobs,
)
from db.session import AsyncSessionLocal

logger = logging.getLogger(__name__)

Trigger = Literal["scheduled", "manual"]
PairKey = tuple[str, str, str]  # (search term, location, job board)

# The longest look-back, and that of a pair never covered: the Expired Job Posting window.
MAX_LOOK_BACK = timedelta(days=EXPIRY_DAYS)
LOOK_BACK_BUFFER = timedelta(hours=12)
MIN_REQUESTED = 10  # one search page
ASK_MORE = 100  # added to what a fetch truncated below the board cap requested, for that pair's next fetch
BLOCKED = "429"  # in a board's error: the board blocked us (JobSpy: "response status code 429 (blocked: …)")
DESCRIPTIONS_PER_FETCH_RUN = 3  # LinkedIn Job Postings without a Job Description whose detail page one fetches
SCHEDULE_INTERVAL = timedelta(minutes=30)
TICK_SLACK = timedelta(minutes=1)
# A job board whose last success is older than this is shown with a warning on the jobs page.
STALE_AFTER = timedelta(hours=24)


def look_back_hours(now: datetime, covered_up_to: datetime | None) -> int:
    """`min(now − covered_up_to + LOOK_BACK_BUFFER, MAX_LOOK_BACK)` in whole hours (rounded up), or
    `MAX_LOOK_BACK` when the pair was never covered."""
    if covered_up_to is None:
        return int(MAX_LOOK_BACK / timedelta(hours=1))
    look_back = min(now - covered_up_to + LOOK_BACK_BUFFER, MAX_LOOK_BACK)
    return math.ceil(look_back / timedelta(hours=1))


class JobBoardScrape:
    """JobSpy's `scrape_jobs` for one job board, or `linkedin` (the paced LinkedIn scrape, #40) for LinkedIn.
    Built where the Fetch Runner is, so a LinkedIn proxy source is chosen there, not in the Fetch Run."""

    def __init__(self, linkedin: LinkedInScrape | None = None, others=scrape_jobs):
        self._linkedin, self._others = linkedin or LinkedInScrape(), others

    def __call__(self, *, site_name: list[str], **kwargs):
        if site_name == [LINKEDIN]:
            return self._linkedin(**kwargs)
        return self._others(site_name=site_name, **kwargs)

    def descriptions(self, **kwargs) -> DetailPages:
        """The LinkedIn detail pages of the given Job Postings (#42)."""
        return self._linkedin.descriptions(**kwargs)


def _with_error(error: str | None, stage: str, e: Exception) -> str:
    """`error`, if any, followed by the exception `e` raised at `stage` ("save failed: " and the like)."""
    return "; ".join(filter(None, (error, f"{stage}{type(e).__name__}: {e}")))


@dataclass(frozen=True)
class PairOutcome:
    """What one Watched Search × job board did in a Fetch Run, as recorded."""
    search_term: str
    location: str
    board: str
    look_back_hours: int
    requested: int
    returned: int
    new: int
    changed: int
    error: str | None
    succeeded: bool
    truncated: bool = False  # succeeded and returned as many Job Postings as it requested
    truncated_at_board_cap: bool = False  # truncated while requesting the board cap: moved Covered-Up-To anyway
    moved_covered_up_to: bool = False  # Covered-Up-To moved to the start of this Fetch Run
    blocked: bool = False  # the board answered 429


@dataclass(frozen=True)
class DescriptionOutcome:
    """What a Fetch Run's Job Description backfill did (#42), as recorded."""
    tried: int  # LinkedIn detail pages requested
    filled: int  # Job Postings given a Job Description
    blocked: bool = False  # LinkedIn answered 429: counts towards its Board Pause like a blocked pair


@dataclass(frozen=True)
class PairHistory:
    """What the Fetch Run records say about one pair."""
    last_tried: datetime  # the start of the latest Fetch Run that fetched it, whatever the outcome
    covered_up_to: datetime | None  # the start of the latest Fetch Run in which it moved Covered-Up-To
    latest: PairOutcome  # the outcome of that latest fetch


@dataclass(frozen=True)
class BoardTry:
    """A Fetch Run that sent a job board a request (a pair or, on LinkedIn, the Job Description backfill)."""
    started_at: datetime  # the start of that Fetch Run
    board: str
    blocked: bool  # the board answered 429 to any of them


@dataclass(frozen=True)
class BlockStreak:
    """The Fetch Runs in a row in which a job board answered 429, since the latest one in which it did not."""
    count: int  # n: how many
    since: datetime  # the start of the first of them
    latest: datetime  # the start of the latest of them

    @staticmethod
    def extended(streak: "BlockStreak | None", at: datetime) -> "BlockStreak":
        """`streak` (None: none yet) after one more blocked Fetch Run, started at `at`."""
        return BlockStreak(streak.count + 1, streak.since, at) if streak else BlockStreak(1, at, at)


def block_streaks(tries: list[BoardTry]) -> dict[str, BlockStreak]:
    """Each job board's current streak of blocked Fetch Runs; a board whose latest try was not blocked (or
    never tried) has none. `tries` in the order their Fetch Runs started."""
    streaks: dict[str, BlockStreak] = {}
    for t in tries:
        if not t.blocked:
            streaks.pop(t.board, None)
        else:
            streaks[t.board] = BlockStreak.extended(streaks.get(t.board), t.started_at)
    return streaks


def _as_hours(pause: timedelta) -> str:
    """`pause` as hours:minutes:seconds, hours not rolled into days: 24:00:00, not "1 day, 0:00:00"."""
    minutes, seconds = divmod(int(pause.total_seconds()), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{seconds:02d}"


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


@dataclass(frozen=True)
class FetchRunResult:
    status: Literal["ran", "in_progress", "not_due"]
    outcomes: tuple[PairOutcome, ...] = ()

    @property
    def ran(self) -> bool:
        return self.status == "ran"


@dataclass(frozen=True)
class BoardStatus:
    """When a job board last succeeded (the start of the latest Fetch Run in which any pair on it did), and its
    block streak and Board Pause (#46)."""
    board: str
    last_success: datetime | None
    stale: bool
    blocked_since: datetime | None  # the start of the first Fetch Run of its block streak; None: none
    blocked_fetch_runs: int  # n: the Fetch Runs in its block streak
    paused_until: datetime | None  # when its current Board Pause ends; None: not in one
    board_pause_hours: float | None  # how long its current Board Pause is, in hours; None: not in one


class FetchRunStore(Protocol):
    """Where Fetch Runs and their pair outcomes are recorded (MySQL: `db.crud.MySqlFetchRunStore`)."""

    async def start(self, started_at: datetime, trigger: Trigger) -> int: ...

    async def record_pair(self, run_id: int, outcome: PairOutcome) -> None: ...

    async def record_descriptions(self, run_id: int, outcome: DescriptionOutcome) -> None: ...

    async def finish(self, run_id: int, finished_at: datetime) -> None: ...

    async def last_successes(self) -> dict[PairKey, datetime]:
        """For each pair that ever succeeded, the start of the latest Fetch Run in which it did."""
        ...

    async def pair_histories(self) -> dict[PairKey, PairHistory]:
        """For each pair ever recorded, when it was last tried, its Covered-Up-To and its latest outcome."""
        ...

    async def board_tries(self) -> list[BoardTry]:
        """Each Fetch Run that sent a job board a request (a pair on it or, on LinkedIn, a Job Description
        backfill that requested a detail page), once per board, in the order the Fetch Runs started."""
        ...


@dataclass(frozen=True)
class _Scraped:
    rows: list[dict]
    error: str | None
    warnings: int
    raised: bool = False


@dataclass(frozen=True)
class _Pick:
    """One pair a Fetch Run fetches, with its history (None: never tried)."""
    search: WatchedSearch
    history: PairHistory | None


class FetchRunner:
    def __init__(self, config: WatchedSearchConfig, store: FetchRunStore, embedder: Embedder,
                 milvus: MilvusClient, *, scrape: JobBoardScrape | None = None, upsert=upsert_jobs,
                 session_factory=AsyncSessionLocal, index=index_pending_jobs, pause=asyncio.sleep,
                 find_known_job_urls=linkedin_job_urls_with_description,
                 find_missing_descriptions=linkedin_job_urls_without_description,
                 fill_descriptions=fill_job_descriptions):
        self._config, self._store, self._embedder, self._milvus = config, store, embedder, milvus
        self._scrape, self._upsert, self._session_factory = scrape or JobBoardScrape(), upsert, session_factory
        self._find_known_job_urls = find_known_job_urls
        self._find_missing_descriptions, self._fill_descriptions = find_missing_descriptions, fill_descriptions
        self._index, self._pause = index, pause
        self._in_progress = False
        self._background: asyncio.Task | None = None  # held so the running task is not garbage-collected

    @property
    def in_progress(self) -> bool:
        return self._in_progress

    async def run_if_due(self, now: datetime, trigger: Trigger = "scheduled") -> FetchRunResult:
        """Run a Fetch Run over the pairs due at `now`, unless none is or one is in progress."""
        if not self._claim():
            return FetchRunResult("in_progress")
        try:
            outcomes = await self._run_under_one_id(now, trigger)
            return FetchRunResult("not_due") if outcomes is None else FetchRunResult("ran", outcomes)
        finally:
            self._in_progress = False

    async def board_statuses(self, now: datetime) -> list[BoardStatus]:
        """For each job board the Watched Searches name, its last success and whether it is stale at `now`."""
        last_success_by_board: dict[str, datetime] = {}
        for (_, _, board), started_at in (await self._store.last_successes()).items():
            last_success_by_board[board] = max(last_success_by_board.get(board, started_at), started_at)
        streaks = block_streaks(await self._store.board_tries())
        statuses = []
        for board in self._boards():
            last, streak = last_success_by_board.get(board), streaks.get(board)
            pause = self._current_pause(board, streak, now)
            statuses.append(BoardStatus(
                board, last, stale=last is None or now - last > STALE_AFTER,
                blocked_since=streak.since if streak else None, blocked_fetch_runs=streak.count if streak else 0,
                paused_until=pause[0] if pause else None,
                board_pause_hours=pause[1] / timedelta(hours=1) if pause else None))
        return statuses

    def start(self, now: datetime, trigger: Trigger = "manual") -> bool:
        """Start a Fetch Run over the pairs due at `now` in the background; False when one is in progress."""
        if not self._claim():
            return False
        self._background = asyncio.create_task(self._run_in_background(now, trigger))
        return True

    def _boards(self) -> list[str]:
        return list(dict.fromkeys(b for search in self._config.watched_searches for b in search.boards))

    def _claim(self) -> bool:
        if self._in_progress:
            logger.info("Fetch Run refused: one is in progress")
            return False
        self._in_progress = True
        return True

    async def _run_in_background(self, now: datetime, trigger: Trigger) -> None:
        try:
            await self._run_under_one_id(now, trigger)
        except Exception:
            logger.exception("Fetch Run failed")
        finally:
            self._in_progress = False  # last: once it reads False, the failure is in the log (#38)

    async def _run_under_one_id(self, now: datetime, trigger: Trigger) -> tuple[PairOutcome, ...] | None:
        # a scheduled Fetch Run has no request: give its log lines an id of their own
        current = request_id_var.get()
        token = request_id_var.set(current if current != "-" else uuid.uuid4().hex[:6])
        try:
            return await self._run(now, trigger)
        finally:
            request_id_var.reset(token)

    def _board_pause(self, board: str, n: int) -> timedelta:
        """The Board Pause after the n-th Fetch Run in a row blocked on `board`: the n-th step of its ladder,
        the last step past it."""
        ladder = self._config.block_pause[board]
        return ladder[min(n, len(ladder)) - 1]

    def _current_pause(self, board: str, streak: BlockStreak | None, now: datetime
                       ) -> tuple[datetime, timedelta] | None:
        """When `board`'s Board Pause ends and how long it is, if it is in one at `now` (`TICK_SLACK` to spare);
        else None."""
        if board not in self._config.block_pause or streak is None:
            return None
        pause = self._board_pause(board, streak.count)
        until = streak.latest + pause
        return (until, pause) if now + TICK_SLACK < until else None

    def _pick(self, now: datetime, histories: dict[PairKey, PairHistory], streaks: dict[str, BlockStreak]
              ) -> tuple[dict[str, list[_Pick]], set[str]]:
        """Per job board, the pairs this Fetch Run fetches: none while the board is paused, else the due ones
        that waited longest, at most the board's `pairs_per_fetch_run`. Also the boards that are paused."""
        picks: dict[str, list[_Pick]] = {}
        paused: set[str] = set()
        for board in self._boards():
            streak = streaks.get(board)
            if (pause := self._current_pause(board, streak, now)) is not None:
                until = pause[0]
                logger.info("%s in a Board Pause until %s: blocked in %d Fetch Runs in a row, since %s", board,
                            until.isoformat(timespec="minutes"), streak.count,
                            streak.since.isoformat(timespec="minutes"))
                paused.add(board)
                continue
            interval = self._config.refresh_interval[board]
            candidates = [_Pick(s, histories.get((s.search_term, s.location, board)))
                          for s in self._config.watched_searches if board in s.boards]
            candidates = [c for c in candidates
                          if c.history is None or now + TICK_SLACK >= c.history.last_tried + interval]
            # stable: equal waits keep config order
            candidates.sort(key=lambda c: c.history.last_tried if c.history else datetime.min)
            if taken := candidates[:self._config.pairs_per_fetch_run[board]]:
                picks[board] = taken
        return picks, paused

    async def _run(self, now: datetime, trigger: Trigger) -> tuple[PairOutcome, ...] | None:
        started = time.perf_counter()
        streaks = block_streaks(await self._store.board_tries())
        picks, paused = self._pick(now, await self._store.pair_histories(), streaks)
        if not picks:  # a scheduled one every tick in between, so only a manual one at INFO
            logger.log(logging.INFO if trigger == "manual" else logging.DEBUG,
                       "Fetch Run not due: no Watched Search is due on any unpaused job board")
            return None
        logger.info("Fetch Run started: trigger=%s, %d pairs (%s)", trigger, sum(map(len, picks.values())),
                    ", ".join(f"{board} {len(p)}" for board, p in picks.items()))
        # the Job Description backfill runs in LinkedIn's turn, after its pairs, even when none is due (#42)
        backfill = LINKEDIN in self._boards() and LINKEDIN not in paused
        boards = list(picks) + ([LINKEDIN] if backfill and LINKEDIN not in picks else [])
        run_id = await self._store.start(now, trigger)
        outcomes: list[PairOutcome] = []
        warnings = 0
        try:
            for board_outcomes in await asyncio.gather(*(
                    self._fetch_board(run_id, board, picks.get(board, []), now, streaks.get(board),
                                      backfill=board == LINKEDIN and backfill)
                    for board in boards)):
                for outcome, pair_warnings in board_outcomes:
                    outcomes.append(outcome)
                    warnings += pair_warnings
            report, expired = await index_and_expire(self._embedder, self._milvus, self._index)
        finally:
            await self._store.finish(run_id, now + timedelta(seconds=time.perf_counter() - started))

        succeeded = sum(o.succeeded for o in outcomes)
        logger.info("Fetch Run finished in %dms: %d pairs, %d succeeded, %d failed; %d returned, %d new, "
                    "%d changed; %d indexed (%s), %d failed, %d Expired removed; %d JobSpy warnings",
                    elapsed_ms(started), len(outcomes), succeeded, len(outcomes) - succeeded,
                    sum(o.returned for o in outcomes), sum(o.new for o in outcomes),
                    sum(o.changed for o in outcomes), report.indexed, report.extraction_summary(),
                    report.failed, expired, warnings)
        return tuple(outcomes)

    async def _fetch_board(self, run_id: int, board: str, picks: list[_Pick], now: datetime,
                           streak: BlockStreak | None, *, backfill: bool = False) -> list[tuple[PairOutcome, int]]:
        """Fetch one board's pairs one after another, until one is blocked on a board with a Board Pause; then,
        with `backfill` and unless blocked, the Job Description backfill. `streak`: the board's blocked Fetch
        Runs in a row before this one."""
        done = []
        for i, pick in enumerate(picks):
            if i:
                await self._pause(random.uniform(*self._config.pause_seconds))
            outcome, warnings = await self._fetch_pair(run_id, pick, board, now)
            done.append((outcome, warnings))
            if outcome.blocked and board in self._config.block_pause:
                self._log_block(board, now, streak, f", {len(picks) - i - 1} pairs left for later")
                return done
        if backfill and await self._backfill_descriptions(run_id, now) and board in self._config.block_pause:
            self._log_block(board, now, streak, "")
        return done

    def _log_block(self, board: str, now: datetime, streak: BlockStreak | None, suffix: str) -> None:
        """The WARNING for a board with a Board Pause blocked in the Fetch Run started at `now`, and, once the
        Board Pause is at its ladder's last step, the one suggesting another IP."""
        streak = BlockStreak.extended(streak, now)
        since = streak.since.isoformat(timespec="minutes")
        logger.warning("%s blocked: Board Pause %s (%s Fetch Run blocked in a row, since %s)%s", board,
                       _as_hours(self._board_pause(board, streak.count)), _ordinal(streak.count), since, suffix)
        ladder = self._config.block_pause[board]
        if streak.count >= len(ladder):
            logger.warning("%s has been blocked since %s and now waits %gh between tries: try another IP "
                           "(phone hotspot, router restart)", board, since, ladder[-1] / timedelta(hours=1))

    async def _backfill_descriptions(self, run_id: int, now: datetime) -> bool:
        """Fetch the detail page of at most `DESCRIPTIONS_PER_FETCH_RUN` LinkedIn Job Postings without a Job
        Description, fill the ones read and record what it did. A step that raises is logged, never raised.
        True when LinkedIn answered 429."""
        try:
            async with self._session_factory() as db:
                urls = await self._find_missing_descriptions(db, DESCRIPTIONS_PER_FETCH_RUN,
                                                             (now - timedelta(days=EXPIRY_DAYS)).date())
            if not urls:
                return False
            pages = await asyncio.to_thread(self._scrape.descriptions, job_urls=urls,
                                            detail_pause_seconds=self._config.detail_pause_seconds[LINKEDIN],
                                            country_indeed=self._config.indeed_country)
        except Exception:
            logger.exception("Job Description backfill failed")
            return False
        filled = 0
        try:
            if pages.rows:
                async with self._session_factory() as db:
                    filled = await self._fill_descriptions(db, pages.rows)
        except Exception:  # still record a 429, so it counts towards the LinkedIn Board Pause
            logger.exception("Saving the Job Description backfill failed")
        outcome = DescriptionOutcome(pages.tried, filled, blocked=BLOCKED in (pages.error or ""))
        try:
            await self._store.record_descriptions(run_id, outcome)
        except Exception:
            logger.exception("Recording the Job Description backfill failed")
        logger.info("Job Description backfill: %d LinkedIn detail pages, %d Job Descriptions filled, %d unread",
                    outcome.tried, outcome.filled, pages.warnings)
        if pages.error:
            logger.warning("Job Description backfill stopped: %s", pages.error)
        return outcome.blocked

    def _requested(self, board: str, look_back: int, latest: PairOutcome | None) -> int:
        cap = self._config.board_caps[board]
        wanted = self._config.daily_quota * look_back // 24
        if latest is not None and latest.truncated and not latest.truncated_at_board_cap:
            wanted = max(wanted, latest.requested + ASK_MORE)
        return min(cap, max(MIN_REQUESTED, wanted))

    async def _fetch_pair(self, run_id: int, pick: _Pick, board: str, now: datetime) -> tuple[PairOutcome, int]:
        """Scrape, save, judge and record one Watched Search × job board as soon as it is done."""
        search, history = pick.search, pick.history
        look_back = look_back_hours(now, history.covered_up_to if history else None)
        wanted = self._requested(board, look_back, history.latest if history else None)
        pair = await self._scrape_pair(search, board, look_back, wanted)
        error = pair.error
        try:
            saved = await save_job_postings(pair.rows, self._upsert, self._session_factory) if pair.rows \
                else UpsertCounts()
        except Exception as e:
            saved = UpsertCounts()
            error = _with_error(error, "save failed: ", e)
        succeeded = error is None and len(pair.rows) >= 1
        truncated = succeeded and len(pair.rows) >= wanted
        at_cap = truncated and wanted >= self._config.board_caps[board]
        outcome = PairOutcome(search.search_term, search.location, board, look_back, wanted,
                              len(pair.rows), saved.new, saved.changed, error, succeeded,
                              truncated=truncated, truncated_at_board_cap=at_cap,
                              moved_covered_up_to=succeeded and (not truncated or at_cap),
                              blocked=BLOCKED in (pair.error or ""))
        try:
            await self._store.record_pair(run_id, outcome)
        except Exception as e:
            # not recorded, so no later Fetch Run can count it: report it as failed
            outcome = replace(outcome, succeeded=False, moved_covered_up_to=False,
                              error=_with_error(outcome.error, "record failed: ", e))
        self._log_pair(outcome, pair.raised)
        return outcome, pair.warnings

    async def _scrape_pair(self, search: WatchedSearch, board: str, look_back: int, wanted: int) -> _Scraped:
        try:
            detail_pages = await self._detail_page_arguments(board)
            df = await asyncio.to_thread(
                self._scrape, site_name=[board], search_term=search.search_term, location=search.location,
                results_wanted=wanted, hours_old=look_back, country_indeed=self._config.indeed_country,
                fetch_description=True, **detail_pages)
        except Exception as e:
            return _Scraped([], _with_error(None, "", e), 0, raised=True)
        attrs = df.attrs or {}
        error = (attrs.get("errors") or {}).get(board)
        warnings = sum(len(w) for w in (attrs.get("warnings") or {}).values())
        return _Scraped(to_job_dicts(df) if not df.empty else [], str(error) if error else None, warnings)

    async def _detail_page_arguments(self, board: str) -> dict:
        """For LinkedIn, the Job Postings whose detail page is skipped and the pause before each other one."""
        if board not in DETAIL_PAGE_BOARDS:
            return {}
        async with self._session_factory() as db:
            known = await self._find_known_job_urls(db)
        return {"known_job_urls": known, "detail_pause_seconds": self._config.detail_pause_seconds[board]}

    @staticmethod
    def _log_pair(o: PairOutcome, raised: bool) -> None:
        pair = f"Watched Search {truncate(o.search_term)!r} in {truncate(o.location)!r} on {o.board}"
        truncation = ", truncated at the board cap" if o.truncated_at_board_cap \
            else ", truncated" if o.truncated else ""
        logger.info("%s: look-back %dh, requested %d, returned %d, %d new, %d changed%s", pair,
                    o.look_back_hours, o.requested, o.returned, o.new, o.changed, truncation)
        if o.succeeded:
            return
        if o.error is None:
            logger.warning("%s failed: no Job Postings returned", pair)
        elif o.returned:
            logger.warning("%s failed after %d Job Postings: %s", pair, o.returned, o.error)
        else:
            logger.warning("%s failed: %s", pair, o.error)


async def run_on_schedule(runner: FetchRunner, interval: timedelta = SCHEDULE_INTERVAL) -> None:
    """Ask `runner` for a scheduled Fetch Run now and then every `interval`, until cancelled (#32, #41). The
    time a Fetch Run takes counts towards the interval, so the ticks do not drift later."""
    while True:
        started = time.monotonic()
        try:
            await runner.run_if_due(datetime.now(), trigger="scheduled")
        except Exception:
            logger.exception("Scheduled Fetch Run failed")
        await asyncio.sleep(max(0.0, interval.total_seconds() - (time.monotonic() - started)))
