"""Pins the Fetch Run records (#31, #35, #41): create_all makes one table of Fetch Runs (start, finish, trigger)
and one of Watched Search × job board outcomes, truncation, Covered-Up-To move and block included, and the MySQL
record store writes each pair as it is recorded, so a Fetch Run cut short before it finishes keeps the pairs
already done. Derived from these rows, never stored apart: each pair's last success, its history (last tried,
Covered-Up-To, latest outcome) and each job board's last block, so a restart keeps a board pause (#41). A Fetch
Run also records its Job Description backfill (#42), and a blocked one counts as a LinkedIn block.

Runs `MySqlFetchRunStore` against an in-memory SQLite database in place of MySQL, so it needs no services.
"""
import asyncio
from dataclasses import replace
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from core.fetch_run import DescriptionOutcome, PairHistory, PairOutcome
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


def test_each_boards_last_block_is_the_start_of_the_latest_fetch_run_in_which_a_pair_on_it_was_blocked():
    found = {}

    async def scenario(store):
        found["before"] = await store.last_blocks()
        for day in (20, 21):
            run_id = await store.start(datetime(2026, 12, day, 9, 0), "scheduled")
            await store.record_pair(run_id, OUTCOME)
        later = await store.start(datetime(2026, 12, 22, 9, 0), "scheduled")
        await store.record_pair(later, replace(OUTCOME, error="503", blocked=False))
        await store.record_pair(later, replace(OUTCOME, board="indeed", error=None, succeeded=True, blocked=False))
        found["after"] = await store.last_blocks()

    _records(scenario)

    assert found == {"before": {}, "after": {"linkedin": datetime(2026, 12, 21, 9, 0)}}


def test_a_fetch_runs_job_description_backfill_is_recorded_and_a_blocked_one_is_a_linkedin_block():
    found = {}

    async def scenario(store):
        quiet = await store.start(datetime(2026, 12, 20, 9, 0), "scheduled")
        await store.record_descriptions(quiet, DescriptionOutcome(tried=3, filled=3))
        found["unblocked"] = await store.last_blocks()
        blocked = await store.start(datetime(2026, 12, 21, 9, 0), "scheduled")
        await store.record_descriptions(blocked, DescriptionOutcome(tried=2, filled=1, blocked=True))
        found["blocked"] = await store.last_blocks()
        found["pairs"] = await store.pair_histories()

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

    assert found["runs"] == [(3, 3, False), (2, 1, True)]
    assert found["unblocked"] == {}
    assert found["blocked"] == {"linkedin": datetime(2026, 12, 21, 9, 0)}
    assert found["pairs"] == {}
