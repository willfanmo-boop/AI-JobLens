"""Pins the swap into the Active Resume (ADR 0003): once an upload is fully indexed, `activate_resume` makes it
the Identity's one ready, active Resume in one transaction and hands back that Identity's other finished
Resumes for cleanup, leaving uploads still processing and other Identities' Resumes alone. Guards against the
swap failing at runtime, as it did when `Identity` was imported only for type checking (#33).

Runs the real crud call against an in-memory SQLite database in place of MySQL, so it needs no services.
"""
import asyncio

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.crud import ResumeRef, activate_resume
from db.models import Base, Resume


def _run(scenario):
    async def run():
        engine = create_async_engine("sqlite+aiosqlite://")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            result = await scenario(db)
        await engine.dispose()
        return result

    return asyncio.run(run())


def test_a_fully_indexed_upload_becomes_the_active_resume_and_the_identitys_other_finished_ones_are_handed_back():
    async def scenario(db):
        db.add_all([
            Resume(id="old", anon_id="anon-1", name="old.pdf", status="ready", is_active=True, file_key="k/old"),
            Resume(id="failed", anon_id="anon-1", name="bad.pdf", status="failed", is_active=False),
            Resume(id="pending", anon_id="anon-1", name="later.pdf", status="processing"),
            Resume(id="other", anon_id="anon-2", name="theirs.pdf", status="ready", is_active=True),
            Resume(id="new", anon_id="anon-1", name="new.pdf", status="processing"),
        ])
        await db.commit()
        refs = await activate_resume(db, "new", "# Ada", chunks=3, parser="mineru-precise")
        rows = {r.id: (r.status, r.is_active) for r in await db.run_sync(lambda s: s.query(Resume).all())}
        return refs, rows

    refs, rows = _run(scenario)

    assert sorted(refs, key=lambda r: r.id) == [ResumeRef("failed", None), ResumeRef("old", "k/old")]
    assert rows["new"] == ("ready", True)
    assert rows["old"] == ("ready", False)
    assert rows["pending"] == ("processing", False)
    assert rows["other"] == ("ready", True)
