"""Fetch Run: one pass over every Watched Search on every job board it names (#28, #31).

The one public operation is `FetchRunner.run_if_due(now, trigger)`: "run a Fetch Run if one is due at
`now`". It returns whether it ran and, if so, each Watched Search × job board outcome. For now every
call is due; judging due-ness and per-pair look-backs from the Fetch Run records comes later (#28).

A Fetch Run:
- runs the Watched Searches one after another, with a random pause drawn from the configured range
  between two of them, and the boards of one Watched Search in parallel (one JobSpy call per board);
- asks each pair for the never-succeeded defaults: a look-back of the Expired Job Posting window
  (`EXPIRY_DAYS`, as JobSpy's `hours_old`), since asking further back would only fetch Expired Job
  Postings, and `results_wanted = min(board cap, daily quota × look-back days)`;
- judges a pair succeeded only when its board is absent from JobSpy's `attrs["errors"]` and returned at
  least one Job Posting. JobSpy does not raise when a board blocks it (a LinkedIn 429 comes back as an
  error and zero or partial rows), so a blocked board is never mistaken for a quiet day. A scrape that
  raises fails only its own pair. Rows from a failed pair are saved anyway. Nothing is retried within
  the Fetch Run: the next one's look-back covers the gap;
- saves each pair's Job Postings through the Job fetch's upsert (`core/job_fetcher.py`) as soon as the
  pair is done and records its outcome straight away, so a Fetch Run cut short keeps the pairs already
  done; then, once per Fetch Run, indexes the pending Job Postings and removes Expired Job Postings
  from Milvus, exactly as the Job fetch does;
- logs, under one id (the caller's request id, or a fresh one for a scheduled Fetch Run), a start line,
  one INFO line per pair, a WARNING per failed pair with the board's error, and one summary line that
  also counts JobSpy's `attrs["warnings"]` (unreadable LinkedIn job pages).

Only one Fetch Run is in flight per process: a call while one runs is refused at once with status
`in_progress`, never queued. One uvicorn worker is assumed, as everywhere else.

Every collaborator is injected (scrape, record store, upsert and its session factory, indexer,
embedder, Milvus, pause, config), so tests drive the whole Fetch Run offline.
"""
import asyncio
import logging
import random
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Protocol

from jobspy import scrape_jobs
from pymilvus import MilvusClient

from core.embedding import Embedder
from core.job_fetcher import index_and_expire, save_job_postings, to_job_dicts
from core.logging_config import elapsed_ms, request_id_var, truncate
from core.rag.job_indexer import EXPIRY_DAYS, index_pending_jobs
from core.watched_search_config import WatchedSearch, WatchedSearchConfig
from db.crud import UpsertCounts, upsert_jobs
from db.session import AsyncSessionLocal

logger = logging.getLogger(__name__)

Trigger = Literal["scheduled", "manual"]
# A pair that has never succeeded looks back over the whole Expired Job Posting window.
NEVER_SUCCEEDED_LOOK_BACK_HOURS = EXPIRY_DAYS * 24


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
    status: Literal["ran", "in_progress"]
    outcomes: tuple[PairOutcome, ...] = ()

    @property
    def ran(self) -> bool:
        return self.status == "ran"


class FetchRunStore(Protocol):
    """Where Fetch Runs and their pair outcomes are recorded (MySQL: `db.crud.MySqlFetchRunStore`)."""

    async def start(self, started_at: datetime, trigger: Trigger) -> int: ...

    async def record_pair(self, run_id: int, outcome: PairOutcome) -> None: ...

    async def finish(self, run_id: int, finished_at: datetime) -> None: ...


@dataclass(frozen=True)
class _Scraped:
    rows: list[dict]
    error: str | None
    warnings: int
    raised: bool = False


class FetchRunner:
    def __init__(self, config: WatchedSearchConfig, store: FetchRunStore, embedder: Embedder,
                 milvus: MilvusClient, *, scrape=scrape_jobs, upsert=upsert_jobs,
                 session_factory=AsyncSessionLocal, index=index_pending_jobs, pause=asyncio.sleep):
        self._config, self._store, self._embedder, self._milvus = config, store, embedder, milvus
        self._scrape, self._upsert, self._session_factory = scrape, upsert, session_factory
        self._index, self._pause = index, pause
        self._lock = asyncio.Lock()

    async def run_if_due(self, now: datetime, trigger: Trigger = "scheduled") -> FetchRunResult:
        """Run a Fetch Run if one is due at `now` (for now: always), unless one is in progress."""
        if self._lock.locked():
            logger.info("Fetch Run refused: one is in progress")
            return FetchRunResult("in_progress")
        async with self._lock:
            # a scheduled Fetch Run has no request: give its log lines an id of their own
            current = request_id_var.get()
            token = request_id_var.set(current if current != "-" else uuid.uuid4().hex[:6])
            try:
                return FetchRunResult("ran", await self._run(now, trigger))
            finally:
                request_id_var.reset(token)

    async def _run(self, now: datetime, trigger: Trigger) -> tuple[PairOutcome, ...]:
        started = time.perf_counter()
        searches = self._config.watched_searches
        logger.info("Fetch Run started: trigger=%s, %d Watched Searches", trigger, len(searches))
        run_id = await self._store.start(now, trigger)
        outcomes: list[PairOutcome] = []
        warnings = 0
        try:
            for i, search in enumerate(searches):
                if i:
                    await self._pause(random.uniform(*self._config.pause_seconds))
                for outcome, pair_warnings in await self._fetch_watched_search(search):
                    await self._store.record_pair(run_id, outcome)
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

    async def _fetch_watched_search(self, search: WatchedSearch) -> list[tuple[PairOutcome, int]]:
        """Scrape the boards of one Watched Search in parallel, then save and judge each pair in turn."""
        look_back = NEVER_SUCCEEDED_LOOK_BACK_HOURS
        wanted = {board: min(self._config.board_caps[board], self._config.daily_quota * look_back // 24)
                  for board in search.boards}
        scraped = await asyncio.gather(*(self._scrape_pair(search, board, look_back, wanted[board])
                                         for board in search.boards))
        results = []
        for board, pair in zip(search.boards, scraped, strict=True):
            saved = await save_job_postings(pair.rows, self._upsert, self._session_factory) if pair.rows \
                else UpsertCounts()
            outcome = PairOutcome(search.search_term, search.location, board, look_back, wanted[board],
                                  len(pair.rows), saved.new, saved.changed, pair.error,
                                  succeeded=pair.error is None and len(pair.rows) >= 1)
            self._log_pair(outcome, pair.raised)
            results.append((outcome, pair.warnings))
        return results

    async def _scrape_pair(self, search: WatchedSearch, board: str, look_back: int, wanted: int) -> _Scraped:
        try:
            df = await asyncio.to_thread(
                self._scrape, site_name=[board], search_term=search.search_term, location=search.location,
                results_wanted=wanted, hours_old=look_back, country_indeed=self._config.indeed_country,
                fetch_description=True)
        except Exception as e:
            return _Scraped([], f"{type(e).__name__}: {e}", 0, raised=True)
        attrs = df.attrs or {}
        error = (attrs.get("errors") or {}).get(board)
        warnings = sum(len(w) for w in (attrs.get("warnings") or {}).values())
        return _Scraped(to_job_dicts(df) if not df.empty else [], str(error) if error else None, warnings)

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
