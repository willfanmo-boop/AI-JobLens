"""Fetch Run: one pass over every Watched Search on every job board it names (#28, #31, #32, #35, #37, #40).

`FetchRunner` has two ways in. `run_if_due(now, trigger)` is "run a Fetch Run if one is due at `now`"
and returns whether it ran and, if so, each Watched Search × job board outcome. A Fetch Run is due 24 h
after the last one *started* (`FetchRunStore.last_start`), even a failed or cut-short one, so restarting
the app (e.g. `--reload`) does not hit the job boards again and a failing board is requested at most once
a day (#32). `start(now, trigger)` is the manual Fetch Run (below). `in_progress` says whether a Fetch Run
is in flight.

`board_statuses(now)` is what the jobs page shows (#36, `GET /jobs/boards`): for each job board the Watched
Searches name, in config order, the start of the latest Fetch Run in which any Watched Search succeeded on it
(from the Fetch Run records), and whether that is more than `STALE_AFTER` (48 h) before `now`. A board that
never succeeded is stale too. Silent staleness, such as a board that blocks every request, becomes visible.

`run_on_schedule(runner)` is the caller behind scheduled Fetch Runs: the FastAPI lifespan runs it as a
background task that calls `run_if_due` right away and then on the hour after that, until it is cancelled
on shutdown. Whether a Fetch Run is due is left to `run_if_due`; the loop only keeps time and logs a call
that raises, so the next tick still comes.

A Fetch Run:
- runs the Watched Searches one after another, with a random pause drawn from the configured range
  between two of them, and the boards of one Watched Search in parallel (one JobSpy call per board);
- scrapes LinkedIn with the paced LinkedIn scrape (`core/linkedin_scrape.py`, #40), other boards with
  JobSpy's `scrape_jobs` (`JobBoardScrape`). A LinkedIn pair is sent the job_urls of the LinkedIn Job
  Postings already saved with a Job Description, read from MySQL just before it is scraped, whose detail
  pages it skips, and the configured pause before each other detail page. A lookup that raises fails only
  that pair, like a scrape that raises;
- gives each Watched Search × job board its own look-back, sent as JobSpy's `hours_old`: back to the
  start of the last Fetch Run in which that pair succeeded, plus a 24 h buffer for Job Postings published
  while that Fetch Run was in progress, clamped to at least 48 h (a daily Fetch Run tolerates a missed
  day) and at most the Expired Job Posting window (`EXPIRY_DAYS`), since asking further back would only
  fetch Expired Job Postings. A pair that never succeeded looks back the whole window. Last successes
  come from the Fetch Run records (`FetchRunStore.last_successes`), so a board failing never leaves a
  permanent gap while its sibling boards succeed;
- asks each pair for `results_wanted = min(board cap, daily quota × look-back days)`, so a catch-up after
  a long gap asks for more than a normal day without enough requests to get a board throttled;
- judges a pair succeeded only when its board is absent from JobSpy's `attrs["errors"]` and returned at
  least one Job Posting. JobSpy does not raise when a board blocks it (a LinkedIn 429 comes back as an
  error and zero or partial rows), so a blocked board is never mistaken for a quiet day. A scrape that
  raises fails only its own pair. Rows from a failed pair are saved anyway. Nothing is retried within
  the Fetch Run: the next one's look-back covers the gap;
- contains a save or record error (the upsert or `FetchRunStore.record_pair` raising, e.g. a MySQL
  outage) to its own pair too (#37): a save error records the pair as failed with "save failed: …" and
  no new or changed Job Postings; a pair whose recording raises is reported failed with "record
  failed: …" in the result and the logs, since the next Fetch Run cannot count an unrecorded success.
  The rest of the Fetch Run, indexing and Expired removal included, carries on, and an indexing or
  Expired removal error is logged without stopping the other step or the summary line. `fetch_runs` gets no
  error marker: the failed pairs carry the error, and `board_statuses` turns stale when saves keep
  failing;
- saves each pair's Job Postings through the shared upsert (`core/job_posting_store.py`) as soon as that
  pair's scrape is done, without waiting for its sibling boards, and records its outcome straight away,
  so a Fetch Run cut short keeps the successes of the pairs already done; then, once per Fetch Run,
  indexes the pending Job Postings and removes Expired Job Postings from Milvus;
- logs, under one id (the caller's request id, or a fresh one for a scheduled Fetch Run), a start line,
  one INFO line per pair, a WARNING per failed pair with the board's error, and one summary line that
  also counts JobSpy's `attrs["warnings"]` (unreadable LinkedIn job pages).

`FetchRunner.start(now, trigger)` starts a manual Fetch Run (#34) in the background, due or not, and
returns at once; one that raises is logged with its traceback under the caller's id. `in_progress` turns
False only once a Fetch Run is over (#38): each way in releases its claim last, in a `finally`, so a caller
waiting on it finds a manual Fetch Run's failure already logged, and a cancelled Fetch Run releases it too.
Who may call it is decided at the route: `POST /jobs/fetch` is admin only (#33, `api.deps.require_admin`).

Only one Fetch Run is in flight per process: a call while one runs is refused at once (`run_if_due`
returns status `in_progress`, `start` returns False), never queued. A Fetch Run is claimed before either
call yields, so a second call straight after is refused too. One uvicorn worker is assumed, as
everywhere else.

Every collaborator is injected (scrape, record store, upsert and its session factory, the known LinkedIn
Job Postings lookup, indexer, embedder, Milvus, pause, config), so tests drive the whole Fetch Run offline.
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
from core.linkedin_scrape import LINKEDIN, LinkedInScrape
from core.logging_config import elapsed_ms, request_id_var, truncate
from core.rag.job_indexer import EXPIRY_DAYS, index_pending_jobs
from core.watched_search_config import DETAIL_PAGE_BOARDS, WatchedSearch, WatchedSearchConfig
from db.crud import UpsertCounts, linkedin_job_urls_with_description, upsert_jobs
from db.session import AsyncSessionLocal

logger = logging.getLogger(__name__)

Trigger = Literal["scheduled", "manual"]
PairKey = tuple[str, str, str]  # (search term, location, job board)

# The longest look-back, and that of a pair that never succeeded: the Expired Job Posting window.
MAX_LOOK_BACK = timedelta(days=EXPIRY_DAYS)
MIN_LOOK_BACK = timedelta(hours=48)
LOOK_BACK_BUFFER = timedelta(hours=24)
# A Fetch Run is due this long after the last one started, even a failed one; `run_on_schedule` asks
# whether one is due this often.
DUE_AFTER = timedelta(hours=24)
SCHEDULE_INTERVAL = timedelta(hours=1)
# A job board whose last success is older than this is shown with a warning on the jobs page.
STALE_AFTER = timedelta(hours=48)


def look_back_hours(now: datetime, last_success: datetime | None) -> int:
    """`clamp(now − last_success + LOOK_BACK_BUFFER, MIN_LOOK_BACK, MAX_LOOK_BACK)` in whole hours
    (rounded up), or `MAX_LOOK_BACK` when the pair never succeeded."""
    if last_success is None:
        return int(MAX_LOOK_BACK / timedelta(hours=1))
    look_back = min(max(now - last_success + LOOK_BACK_BUFFER, MIN_LOOK_BACK), MAX_LOOK_BACK)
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


@dataclass(frozen=True)
class FetchRunResult:
    status: Literal["ran", "in_progress", "not_due"]
    outcomes: tuple[PairOutcome, ...] = ()

    @property
    def ran(self) -> bool:
        return self.status == "ran"


@dataclass(frozen=True)
class BoardStatus:
    """When a job board last succeeded: the start of the latest Fetch Run in which any pair on it did."""
    board: str
    last_success: datetime | None
    stale: bool


class FetchRunStore(Protocol):
    """Where Fetch Runs and their pair outcomes are recorded (MySQL: `db.crud.MySqlFetchRunStore`)."""

    async def start(self, started_at: datetime, trigger: Trigger) -> int: ...

    async def record_pair(self, run_id: int, outcome: PairOutcome) -> None: ...

    async def finish(self, run_id: int, finished_at: datetime) -> None: ...

    async def last_successes(self) -> dict[PairKey, datetime]:
        """For each pair that ever succeeded, the start of the latest Fetch Run in which it did."""
        ...

    async def last_start(self) -> datetime | None:
        """The start of the latest Fetch Run, whatever its outcome; None before the first."""
        ...


@dataclass(frozen=True)
class _Scraped:
    rows: list[dict]
    error: str | None
    warnings: int
    raised: bool = False


class FetchRunner:
    def __init__(self, config: WatchedSearchConfig, store: FetchRunStore, embedder: Embedder,
                 milvus: MilvusClient, *, scrape: JobBoardScrape | None = None, upsert=upsert_jobs,
                 session_factory=AsyncSessionLocal, index=index_pending_jobs, pause=asyncio.sleep,
                 find_known_job_urls=linkedin_job_urls_with_description):
        self._config, self._store, self._embedder, self._milvus = config, store, embedder, milvus
        self._scrape, self._upsert, self._session_factory = scrape or JobBoardScrape(), upsert, session_factory
        self._find_known_job_urls = find_known_job_urls
        self._index, self._pause = index, pause
        self._in_progress = False
        self._background: asyncio.Task | None = None  # held so the running task is not garbage-collected

    @property
    def in_progress(self) -> bool:
        return self._in_progress

    async def run_if_due(self, now: datetime, trigger: Trigger = "scheduled") -> FetchRunResult:
        """Run a Fetch Run if one is due at `now`, unless one is in progress."""
        if self._in_progress:
            return self._refused()
        last_start = await self._store.last_start()
        if last_start is not None and now - last_start < DUE_AFTER:
            logger.debug("Fetch Run not due: the last one started at %s", last_start.isoformat(timespec="minutes"))
            return FetchRunResult("not_due")
        # claimed with no await since the due check, so it holds for the Fetch Run about to start
        if not self._claim():
            return FetchRunResult("in_progress")
        try:
            return FetchRunResult("ran", await self._run_under_one_id(now, trigger))
        finally:
            self._in_progress = False

    async def board_statuses(self, now: datetime) -> list[BoardStatus]:
        """For each job board the Watched Searches name, its last success and whether it is stale at `now`."""
        boards = dict.fromkeys(b for search in self._config.watched_searches for b in search.boards)
        last_success_by_board: dict[str, datetime] = {}
        for (_, _, board), started_at in (await self._store.last_successes()).items():
            last_success_by_board[board] = max(last_success_by_board.get(board, started_at), started_at)
        return [BoardStatus(board, last := last_success_by_board.get(board),
                            stale=last is None or now - last > STALE_AFTER) for board in boards]

    def start(self, now: datetime, trigger: Trigger = "manual") -> bool:
        """Start a Fetch Run in the background, due or not; False when one is in progress."""
        if not self._claim():
            return False
        self._background = asyncio.create_task(self._run_in_background(now, trigger))
        return True

    def _claim(self) -> bool:
        if self._in_progress:
            self._refused()
            return False
        self._in_progress = True
        return True

    @staticmethod
    def _refused() -> FetchRunResult:
        logger.info("Fetch Run refused: one is in progress")
        return FetchRunResult("in_progress")

    async def _run_in_background(self, now: datetime, trigger: Trigger) -> None:
        try:
            await self._run_under_one_id(now, trigger)
        except Exception:
            logger.exception("Fetch Run failed")
        finally:
            self._in_progress = False  # last: once it reads False, the failure is in the log (#38)

    async def _run_under_one_id(self, now: datetime, trigger: Trigger) -> tuple[PairOutcome, ...]:
        # a scheduled Fetch Run has no request: give its log lines an id of their own
        current = request_id_var.get()
        token = request_id_var.set(current if current != "-" else uuid.uuid4().hex[:6])
        try:
            return await self._run(now, trigger)
        finally:
            request_id_var.reset(token)

    async def _run(self, now: datetime, trigger: Trigger) -> tuple[PairOutcome, ...]:
        started = time.perf_counter()
        searches = self._config.watched_searches
        logger.info("Fetch Run started: trigger=%s, %d Watched Searches", trigger, len(searches))
        last_successes = await self._store.last_successes()  # read before this Fetch Run records any
        run_id = await self._store.start(now, trigger)
        outcomes: list[PairOutcome] = []
        warnings = 0
        try:
            for i, search in enumerate(searches):
                if i:
                    await self._pause(random.uniform(*self._config.pause_seconds))
                for outcome, pair_warnings in await self._fetch_watched_search(run_id, search, now,
                                                                               last_successes):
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

    async def _fetch_watched_search(self, run_id: int, search: WatchedSearch, now: datetime,
                                    last_successes: dict[PairKey, datetime]) -> list[tuple[PairOutcome, int]]:
        """Fetch the boards of one Watched Search in parallel; each pair is saved and recorded on its own."""
        return list(await asyncio.gather(*(
            self._fetch_pair(run_id, search, board,
                             look_back_hours(now, last_successes.get((search.search_term, search.location, board))))
            for board in search.boards)))

    async def _fetch_pair(self, run_id: int, search: WatchedSearch, board: str, look_back: int
                          ) -> tuple[PairOutcome, int]:
        """Scrape, save, judge and record one Watched Search × job board as soon as it is done."""
        wanted = min(self._config.board_caps[board], self._config.daily_quota * look_back // 24)
        pair = await self._scrape_pair(search, board, look_back, wanted)
        error = pair.error
        try:
            saved = await save_job_postings(pair.rows, self._upsert, self._session_factory) if pair.rows \
                else UpsertCounts()
        except Exception as e:
            saved = UpsertCounts()
            error = _with_error(error, "save failed: ", e)
        outcome = PairOutcome(search.search_term, search.location, board, look_back, wanted,
                              len(pair.rows), saved.new, saved.changed, error,
                              succeeded=error is None and len(pair.rows) >= 1)
        try:
            await self._store.record_pair(run_id, outcome)
        except Exception as e:
            # not recorded, so the next Fetch Run cannot count it as a success: report it as failed
            outcome = replace(outcome, succeeded=False, error=_with_error(outcome.error, "record failed: ", e))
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
        logger.info("%s: look-back %dh, requested %d, returned %d, %d new, %d changed", pair,
                    o.look_back_hours, o.requested, o.returned, o.new, o.changed)
        if o.succeeded:
            return
        if o.error is None:
            logger.warning("%s failed: no Job Postings returned", pair)
        elif o.returned:
            logger.warning("%s failed after %d Job Postings: %s", pair, o.returned, o.error)
        else:
            logger.warning("%s failed: %s", pair, o.error)


async def run_on_schedule(runner: FetchRunner, interval: timedelta = SCHEDULE_INTERVAL) -> None:
    """Ask `runner` for a scheduled Fetch Run now and then every `interval`, until cancelled (#32). The time
    a Fetch Run takes counts towards the interval, so the daily start does not drift later each day."""
    while True:
        started = time.monotonic()
        try:
            await runner.run_if_due(datetime.now(), trigger="scheduled")
        except Exception:
            logger.exception("Scheduled Fetch Run failed")
        await asyncio.sleep(max(0.0, interval.total_seconds() - (time.monotonic() - started)))
