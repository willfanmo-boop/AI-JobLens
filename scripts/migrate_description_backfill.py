"""Job Description backfill one-off migration (#42).

Adds `descriptions_tried`, `descriptions_filled` and `descriptions_blocked` to `fetch_runs`, all 0 on the Fetch
Runs recorded before: none of them ran the backfill. Idempotent: only missing columns are added. Run it before
starting the app on a database made before #42: the app's create_all does not add columns to an existing table.

    uv run python -m scripts.migrate_description_backfill
"""
import asyncio

from sqlalchemy import text

from db.session import engine

COLUMNS = {"descriptions_tried": "INT", "descriptions_filled": "INT", "descriptions_blocked": "TINYINT(1)"}


async def main() -> None:
    async with engine.begin() as conn:
        existing = {row[0] for row in await conn.execute(text(
            "SELECT COLUMN_NAME FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'fetch_runs'"))}
        for name, sql_type in COLUMNS.items():
            if name in existing:
                continue
            await conn.execute(text(f"ALTER TABLE fetch_runs ADD COLUMN {name} {sql_type} NOT NULL DEFAULT 0"))
            print(f"added fetch_runs.{name}")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
