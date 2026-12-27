"""Fetch Run records one-off migration (#31).

- creates `fetch_runs` (one row per Fetch Run: start, finish, trigger)
- creates `fetch_run_pairs` (one row per Watched Search × job board in a Fetch Run)
Idempotent: a table that already exists is left as it is. The app's startup create_all makes the same
tables; this script is for a database migrated by hand before starting the app.

    uv run python -m scripts.migrate_fetch_runs
"""
import asyncio

from sqlalchemy import text

from db.models import FetchRun, FetchRunPair
from db.session import engine

TABLES = (FetchRun.__table__, FetchRunPair.__table__)


async def main() -> None:
    async with engine.begin() as conn:
        existing = {row[0] for row in await conn.execute(text(
            "SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE()"))}
        for table in TABLES:  # fetch_runs first: fetch_run_pairs references it
            if table.name in existing:
                print(f"{table.name} already exists")
                continue
            await conn.run_sync(lambda sync_conn, t=table: t.create(sync_conn, checkfirst=True))
            print(f"created {table.name}")
        for table in TABLES:
            n = (await conn.execute(text(f"SELECT COUNT(*) FROM {table.name}"))).scalar_one()
            print(f"{table.name}: {n} rows")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
