"""Phase 1 one-off migration: add Milvus indexing columns to `jobs`.

create_all() does not alter existing tables, and the current jobs are needed for
the Evaluation Set, so columns are added in place. Idempotent.
    uv run python -m scripts.migrate_phase1
"""
import asyncio

from sqlalchemy import text

from db.session import engine

COLUMNS = {
    "index_status": "VARCHAR(16) NOT NULL DEFAULT 'pending'",
    "indexed_at": "DATETIME NULL",
    "index_error": "TEXT NULL",
    "chunk_text": "TEXT NULL",
    "extraction_method": "VARCHAR(8) NULL",
}


async def main() -> None:
    async with engine.begin() as conn:
        existing = {
            row[0]
            for row in await conn.execute(text(
                "SELECT COLUMN_NAME FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'jobs'"
            ))
        }
        for name, ddl in COLUMNS.items():
            if name not in existing:
                await conn.execute(text(f"ALTER TABLE jobs ADD COLUMN {name} {ddl}"))
                print(f"added jobs.{name}")
        indexes = {row[2] for row in await conn.execute(text("SHOW INDEX FROM jobs"))}
        if "ix_jobs_index_status" not in indexes:
            await conn.execute(text("CREATE INDEX ix_jobs_index_status ON jobs (index_status)"))
            print("added index ix_jobs_index_status")
        counts = (await conn.execute(text(
            "SELECT index_status, COUNT(*) FROM jobs GROUP BY index_status"))).all()
        print("jobs by index_status:", dict(counts))
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
