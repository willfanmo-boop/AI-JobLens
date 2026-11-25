"""Phase 2 one-off migration: versioned Resumes (ADR 0003).

- adds status / is_active / file_key / content_type / parser / error / created_at to `resumes`
- widens resumes.name from VARCHAR(36) to VARCHAR(255)
- marks existing rows as the Active Resume of their Identity (status=ready, parser=legacy)
Idempotent. Re-indexing those resumes into Milvus is scripts/backfill_resumes.py.

    uv run python -m scripts.migrate_phase2
"""
import asyncio

from sqlalchemy import text

from db.session import engine

COLUMNS = {
    "status": "VARCHAR(16) NOT NULL DEFAULT 'processing'",
    "is_active": "TINYINT(1) NOT NULL DEFAULT 0",
    "file_key": "VARCHAR(512) NULL",
    "content_type": "VARCHAR(128) NULL",
    "parser": "VARCHAR(16) NULL",
    "error": "TEXT NULL",
    "created_at": "DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP",
}


async def main() -> None:
    async with engine.begin() as conn:
        cols = {
            row[0]: row[1]
            for row in await conn.execute(text(
                "SELECT COLUMN_NAME, CHARACTER_MAXIMUM_LENGTH FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'resumes'"
            ))
        }
        added = []
        for name, ddl in COLUMNS.items():
            if name not in cols:
                await conn.execute(text(f"ALTER TABLE resumes ADD COLUMN {name} {ddl}"))
                added.append(name)
                print(f"added resumes.{name}")
        if (cols.get("name") or 0) < 255:
            await conn.execute(text("ALTER TABLE resumes MODIFY COLUMN name VARCHAR(255) NOT NULL"))
            print("widened resumes.name to VARCHAR(255)")
        indexes = {row[2] for row in await conn.execute(text("SHOW INDEX FROM resumes"))}
        if "ix_resumes_is_active" not in indexes:
            await conn.execute(text("CREATE INDEX ix_resumes_is_active ON resumes (is_active)"))
            print("added index ix_resumes_is_active")
        if "status" in added:
            # rows that existed before Phase 2 were complete uploads: one per Identity
            n = (await conn.execute(text(
                "UPDATE resumes SET status='ready', is_active=1, parser='legacy', created_at=updated_at"))).rowcount
            print(f"marked {n} existing resumes as ready + active (parser=legacy)")
        rows = (await conn.execute(text(
            "SELECT status, is_active, COUNT(*) FROM resumes GROUP BY status, is_active"))).all()
        print("resumes by status/is_active:", [tuple(r) for r in rows])
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
