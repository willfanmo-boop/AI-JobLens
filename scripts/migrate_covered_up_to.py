"""Covered-Up-To one-off migration (#41, ADR 0006).

- adds `truncated`, `truncated_at_board_cap`, `moved_covered_up_to` and `blocked` to `fetch_run_pairs`
- backfills them on the rows recorded before: truncated = succeeded and returned >= requested; at the board
  cap = truncated and requested >= that board's cap in `config/watched_searches.yaml`; Covered-Up-To moved =
  succeeded and (not truncated or at the board cap); blocked = the error carries HTTP 429
Idempotent: only missing columns are added, and the backfill runs every time, since MySQL commits each ALTER
on its own and a run that failed half-way must still be finished by the next. It only ever sets a flag that the
rules the app records with imply (board caps as configured today), so rows the app wrote keep theirs. Run it
before starting the app on a database made before #41: the app's create_all does not add columns to an existing
table.

    uv run python -m scripts.migrate_covered_up_to
"""
import asyncio

from sqlalchemy import text

from core.fetch_run import BLOCKED
from core.watched_search_config import load_watched_search_config
from db.session import engine

COLUMNS = ("truncated", "truncated_at_board_cap", "moved_covered_up_to", "blocked")


async def main() -> None:
    caps = load_watched_search_config().board_caps
    async with engine.begin() as conn:
        existing = {row[0] for row in await conn.execute(text(
            "SELECT COLUMN_NAME FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'fetch_run_pairs'"))}
        added = [name for name in COLUMNS if name not in existing]
        for name in added:
            await conn.execute(text(f"ALTER TABLE fetch_run_pairs ADD COLUMN {name} TINYINT(1) NOT NULL DEFAULT 0"))
            print(f"added fetch_run_pairs.{name}")
        # the rules of core.fetch_run.FetchRunner._fetch_pair, in SQL
        await conn.execute(text("UPDATE fetch_run_pairs SET truncated = 1 WHERE succeeded AND returned >= requested"
                                " AND NOT truncated"))
        for board, cap in caps.items():
            await conn.execute(text("UPDATE fetch_run_pairs SET truncated_at_board_cap = 1 "
                                    "WHERE truncated AND board = :board AND requested >= :cap "
                                    "AND NOT truncated_at_board_cap"), {"board": board, "cap": cap})
        await conn.execute(text("UPDATE fetch_run_pairs SET moved_covered_up_to = 1 "
                                "WHERE succeeded AND (NOT truncated OR truncated_at_board_cap) "
                                "AND NOT moved_covered_up_to"))
        await conn.execute(text("UPDATE fetch_run_pairs SET blocked = 1 WHERE error LIKE :blocked AND NOT blocked"),
                           {"blocked": f"%{BLOCKED}%"})
        rows = (await conn.execute(text(
            "SELECT board, SUM(succeeded), SUM(truncated), SUM(truncated_at_board_cap), SUM(moved_covered_up_to), "
            "SUM(blocked), COUNT(*) FROM fetch_run_pairs GROUP BY board"))).all()
        for board, *counts in rows:
            print(f"{board}: succeeded, truncated, at board cap, moved Covered-Up-To, blocked, all = "
                  f"{tuple(int(c or 0) for c in counts)}")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
