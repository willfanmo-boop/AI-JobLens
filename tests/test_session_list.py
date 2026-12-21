"""Pins the Recent list contract of GET /chat/sessions: Sessions come back most
recently updated first, with `updated_at` as a millisecond epoch the chat page
can compare against `Date.now()`.

Runs the real route and query against an in-memory SQLite database in place of
MySQL, so it needs no services.
"""
import asyncio
import time
from datetime import datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from api.routes.chat import router as chat_router
from db.models import Base, Session
from db.session import get_db

ANON_ID = "anon-1"


@pytest.fixture
def utc(monkeypatch):
    """Session timestamps are naive server-local times; fix the zone to UTC."""
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def seed_sessions():
    engine = create_async_engine("sqlite+aiosqlite://")
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)

    async def seed(rows):
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with sessionmaker() as db:
            db.add_all(rows)
            await db.commit()

    async def override_get_db():
        async with sessionmaker() as db:
            yield db

    app = FastAPI()
    app.include_router(chat_router)
    app.dependency_overrides[get_db] = override_get_db

    def _seed(rows):
        asyncio.run(seed(rows))
        return TestClient(app)

    yield _seed
    asyncio.run(engine.dispose())


def _session(session_id, title, updated_at):
    return Session(id=session_id, anon_id=ANON_ID, title=title,
                   created_at=updated_at, updated_at=updated_at)


def test_recent_sessions_come_back_most_recently_updated_first(utc, seed_sessions):
    client = seed_sessions([
        _session("a-middle", "Middle", datetime(2026, 12, 20, 9, 0)),
        _session("z-newest", "Newest", datetime(2026, 12, 21, 10, 0)),
        _session("m-oldest", "Oldest", datetime(2026, 12, 19, 8, 0)),
    ])

    res = client.get("/chat/sessions", headers={"X-Anon-Id": ANON_ID})

    assert res.status_code == 200
    assert [(s["session_id"], s["updated_at"]) for s in res.json()["sessions"]] == [
        ("z-newest", 1797847200000),
        ("a-middle", 1797757200000),
        ("m-oldest", 1797667200000),
    ]
