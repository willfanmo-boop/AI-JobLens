"""Pins the Fetch Run records (#31): create_all makes one table of Fetch Runs (start, finish, trigger) and one
of Watched Search × job board outcomes, and the MySQL record store writes each pair as it is recorded, so a
Fetch Run cut short before it finishes keeps the pairs already done.

Runs `MySqlFetchRunStore` against an in-memory SQLite database in place of MySQL, so it needs no services.
"""
import asyncio
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from core.fetch_run import PairOutcome
from db.crud import MySqlFetchRunStore
from db.models import Base, FetchRun, FetchRunPair

OUTCOME = PairOutcome(search_term="software engineer", location="Canada", board="linkedin",
                      look_back_hours=720, requested=100, returned=0, new=0, changed=0,
                      error="429 Too Many Requests", succeeded=False)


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
                        p.returned, p.new, p.changed, p.error, p.succeeded) for p in pairs])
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
                      "429 Too Many Requests", False)]


def test_a_fetch_run_cut_short_keeps_the_pairs_already_recorded():
    async def scenario(store):
        run_id = await store.start(datetime(2026, 12, 27, 9, 0), "scheduled")
        await store.record_pair(run_id, OUTCOME)

    runs, pairs = _records(scenario)

    assert runs == [(1, datetime(2026, 12, 27, 9, 0), None, "scheduled")]
    assert len(pairs) == 1
