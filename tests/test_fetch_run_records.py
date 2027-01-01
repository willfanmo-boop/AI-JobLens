"""Pins the Fetch Run records (#31, #35, #41): create_all makes one table of Fetch Runs (start, finish, trigger)
and one of Watched Search × job board outcomes, truncation, Covered-Up-To move and block included, and the MySQL
record store writes each pair as it is recorded, so a Fetch Run cut short before it finishes keeps the pairs
already done. Derived from these rows, never stored apart: each pair's last success, its history (last tried,
Covered-Up-To, latest outcome) and each Fetch Run's try of each job board, blocked or not, so a restart keeps a
Board Pause and its place on the ladder (#41, #45). A Fetch Run also records its Job Description backfill (#42),
which is a LinkedIn try when it requested a detail page, and a blocked one a LinkedIn block.

Runs `MySqlFetchRunStore` against an in-memory SQLite database in place of MySQL, so it needs no services.
"""
import asyncio
from dataclasses import replace
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from core.fetch_run import BoardTry, DescriptionOutcome, PairHistory, PairOutcome
from db.crud import MySqlFetchRunStore
from db.models import Base, FetchRun, FetchRunPair

OUTCOME = PairOutcome(search_term="software engineer", location="Canada", board="linkedin",
                      look_back_hours=720, requested=100, returned=0, new=0, changed=0,
                      error="429 Too Many Requests", succeeded=False, blocked=True)


def _records(scenario):
    async def run():
        engine = create_async_engine("sqlite+aiosqlite://")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        sessionmaker = async_sessionmaker(engine)
        await scenario(MySqlFetchRunStore(sessionmaker))
        async with sessionmaker() as db:
            runs = (await db.execute(select(FetchRun))).scalars().all()
            pairs = (await db.execute(select(FetchRunPair))).scalars().all()
            result = ([(r.id, r.started_at, r.finished_at, r.trigger) for r in runs],
                      [(p.fetch_run_id, p.search_term, p.location, p.board, p.look_back_hours, p.requested,
                        p.returned, p.new, p.changed, p.error, p.succeeded, p.truncated, p.truncated_at_board_cap,
                        p.moved_covered_up_to, p.blocked) for p in pairs])
        await engine.dispose()
        return result

    return asyncio.run(run())


def test_a_fetch_run_and_its_pair_outcomes_are_recorded():
    async def scenario(store):
        run_id = await store.start(datetime(2026, 12, 27, 9, 0), "manual")
        await store.record_pair(run_id, OUTCOME)
        await store.finish(run_id, datetime(2026, 12, 27, 9, 12))

    runs, pairs = _records(scenario)

    assert runs == [(1, datetime(2026, 12, 27, 9, 0), datetime(2026, 12, 27, 9, 12), "manual")]
    assert pairs == [(1, "software engineer", "Canada", "linkedin", 720, 100, 0, 0, 0,
                      "429 Too Many Requests", False, False, False, False, True)]


def test_a_fetch_run_cut_short_keeps_the_pairs_already_recorded():
    async def scenario(store):
        run_id = await store.start(datetime(2026, 12, 27, 9, 0), "scheduled")
        await store.record_pair(run_id, OUTCOME)

    runs, pairs = _records(scenario)

    assert runs == [(1, datetime(2026, 12, 27, 9, 0), None, "scheduled")]
    assert len(pairs) == 1


def test_each_pairs_last_success_is_the_start_of_the_latest_fetch_run_it_succeeded_in():
    linkedin, indeed = replace(OUTCOME, error=None, succeeded=True), replace(OUTCOME, board="indeed",
                                                                             error=None, succeeded=True)
    found = {}

    async def scenario(store):
        found["before"] = await store.last_successes()
        first = await store.start(datetime(2026, 12, 20, 9, 0), "scheduled")
        await store.record_pair(first, linkedin)
        await store.record_pair(first, indeed)
        second = await store.start(datetime(2026, 12, 21, 9, 0), "scheduled")
        await store.record_pair(second, OUTCOME)  # LinkedIn failed
        await store.record_pair(second, indeed)
        third = await store.start(datetime(2026, 12, 22, 9, 0), "manual")  # cut short: Indeed still succeeded
        await store.record_pair(third, indeed)
        found["after"] = await store.last_successes()

    _records(scenario)

    assert found["before"] == {}
    assert found["after"] == {("software engineer", "Canada", "linkedin"): datetime(2026, 12, 20, 9, 0),
                              ("software engineer", "Canada", "indeed"): datetime(2026, 12, 22, 9, 0)}


def test_each_pair_history_holds_its_last_try_its_covered_up_to_and_its_latest_outcome():
    covered = replace(OUTCOME, returned=5, error=None, succeeded=True, blocked=False, moved_covered_up_to=True)
    truncated = replace(covered, returned=100, truncated=True, moved_covered_up_to=False)
    indeed = replace(covered, board="indeed")
    found = {}

    async def scenario(store):
        found["before"] = await store.pair_histories()
        first = await store.start(datetime(2026, 12, 20, 9, 0), "scheduled")
        await store.record_pair(first, covered)
        await store.record_pair(first, indeed)
        second = await store.start(datetime(2026, 12, 20, 21, 0), "scheduled")
        await store.record_pair(second, truncated)
        third = await store.start(datetime(2026, 12, 21, 9, 0), "manual")
        await store.record_pair(third, OUTCOME)  # blocked
        found["after"] = await store.pair_histories()

    _records(scenario)

    assert found["before"] == {}
    assert found["after"] == {
        ("software engineer", "Canada", "linkedin"): PairHistory(datetime(2026, 12, 21, 9, 0),
                                                                 datetime(2026, 12, 20, 9, 0), OUTCOME),
        ("software engineer", "Canada", "indeed"): PairHistory(datetime(2026, 12, 20, 9, 0),
                                                               datetime(2026, 12, 20, 9, 0), indeed)}


def test_each_fetch_run_is_one_try_per_job_board_blocked_when_any_pair_on_it_was_in_start_order():
    found = {}
    quiet = replace(OUTCOME, error="503", blocked=False)

    async def scenario(store):
        found["before"] = await store.board_tries()
        later = await store.start(datetime(2026, 12, 22, 9, 0), "scheduled")  # started later, recorded first
        await store.record_pair(later, quiet)
        await store.record_pair(later, replace(quiet, board="indeed", error=None, succeeded=True))
        first = await store.start(datetime(2026, 12, 20, 9, 0), "scheduled")
        await store.record_pair(first, quiet)
        await store.record_pair(first, OUTCOME)  # blocked after a pair that was not
        found["after"] = await store.board_tries()

    _records(scenario)

    assert found == {"before": [], "after": [
        BoardTry(datetime(2026, 12, 20, 9, 0), "linkedin", blocked=True),
        BoardTry(datetime(2026, 12, 22, 9, 0), "indeed", blocked=False),
        BoardTry(datetime(2026, 12, 22, 9, 0), "linkedin", blocked=False)]}


def test_a_fetch_runs_job_description_backfill_is_recorded_and_a_blocked_one_is_a_linkedin_block():
    found = {}

    async def scenario(store):
        await store.start(datetime(2026, 12, 19, 9, 0), "scheduled")  # no backfill: not a LinkedIn try
        quiet = await store.start(datetime(2026, 12, 20, 9, 0), "scheduled")
        await store.record_descriptions(quiet, DescriptionOutcome(tried=3, filled=3))
        blocked = await store.start(datetime(2026, 12, 21, 9, 0), "scheduled")
        await store.record_pair(blocked, replace(OUTCOME, error=None, succeeded=True, returned=1, blocked=False))
        await store.record_descriptions(blocked, DescriptionOutcome(tried=2, filled=1, blocked=True))
        found["tries"] = await store.board_tries()

    async def run():
        engine = create_async_engine("sqlite+aiosqlite://")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        sessionmaker = async_sessionmaker(engine)
        await scenario(MySqlFetchRunStore(sessionmaker))
        async with sessionmaker() as db:
            runs = (await db.execute(select(FetchRun).order_by(FetchRun.id))).scalars().all()
            found["runs"] = [(r.descriptions_tried, r.descriptions_filled, r.descriptions_blocked) for r in runs]
        await engine.dispose()

    asyncio.run(run())

    assert found["runs"] == [(0, 0, False), (3, 3, False), (2, 1, True)]
    # the blocked backfill makes its Fetch Run a blocked LinkedIn try, though its Watched Search was not
    assert found["tries"] == [BoardTry(datetime(2026, 12, 20, 9, 0), "linkedin", blocked=False),
                              BoardTry(datetime(2026, 12, 21, 9, 0), "linkedin", blocked=True)]
