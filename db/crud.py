import pandas as pd
from langchain_core.messages import message_to_dict
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy import select, func
import json
from db.models import Job, Session, Resume, User
from db.session import AsyncSessionLocal
from langchain_core.messages import messages_to_dict
from uuid import uuid4
from api.deps import Identity

# ── Jobs ──────────────────────────────────────────────────────────────────────
async def upsert_jobs(db: AsyncSession, job_dicts: list[dict]) -> int:
    if not job_dicts:
        return 0
    rows = [_to_row(j) for j in job_dicts if j.get("job_url")]
    if not rows:
        return 0
    stmt = mysql_insert(Job).values(rows).prefix_with("IGNORE")
    result = await db.execute(stmt)
    await db.commit()
    return result.rowcount


async def list_jobs(
    db: AsyncSession,
    limit: int = 100,
    offset: int = 0,
    search: str | None = None,
    is_remote: bool | None = None,
    job_type: str | None = None,
    job_level: str | None = None,
) -> list[Job]:
    stmt = select(Job)
    stmt = _apply_filters(stmt, search, is_remote, job_type, job_level)
    stmt = stmt.order_by(Job.date_posted.desc()).offset(offset).limit(limit)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def count_jobs(
    db: AsyncSession,
    search: str | None = None,
    is_remote: bool | None = None,
    job_type: str | None = None,
    job_level: str | None = None,
) -> int:
    stmt = select(func.count()).select_from(Job)
    stmt = _apply_filters(stmt, search, is_remote, job_type, job_level)
    result = await db.execute(stmt)
    return result.scalar()


def _apply_filters(stmt, search, is_remote, job_type, job_level):
    if search:
        pattern = f"%{search}%"
        stmt = stmt.where(Job.title.ilike(pattern) | Job.company.ilike(pattern))
    if is_remote is not None:
        stmt = stmt.where(Job.is_remote == is_remote)
    if job_type:
        stmt = stmt.where(Job.job_type == job_type)
    if job_level:
        stmt = stmt.where(Job.job_level == job_level)
    return stmt


async def jobs_to_dataframe() -> pd.DataFrame:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Job))
        jobs = result.scalars().all()
    return pd.DataFrame(
        [{col.name: getattr(j, col.name) for col in Job.__table__.columns} for j in jobs]
    )


_LEVEL_MAP = {
    "internship":       "entry",
    "entry level":      "entry",
    "entry-level":      "entry",
    "associate":        "mid",
    "mid level":        "mid",
    "mid-level":        "mid",
    "mid-senior level": "senior",
    "senior level":     "senior",
    "senior-level":     "senior",
    "senior":           "senior",
    "director":         "senior",
    "executive":        "senior",
    "staff":            "senior",
    "principal":        "senior",
}

def _normalize_level(raw: str | None) -> str | None:
    if not raw:
        return None
    normalized = _LEVEL_MAP.get(raw.strip().lower())
    return normalized  # None if unrecognized (e.g. "not applicable")


def _to_row(j: dict) -> dict:
    def _float(val):
        try:
            return float(val) if val is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "source":      str(j.get("site", "")),
        "job_url":     str(j.get("job_url", "")),
        "title":       str(j.get("title", "")) or "Unknown",
        "company":     str(j.get("company", "")) if j.get("company") else None,
        "location":    str(j.get("location", "")) if j.get("location") else None,
        "is_remote":   bool(j.get("is_remote", False)),
        "job_type":    str(j.get("job_type", "")) if j.get("job_type") else None,
        "job_level":   _normalize_level(j.get("job_level")),
        "date_posted": j.get("date_posted"),
        "min_amount":  _float(j.get("min_amount")),
        "max_amount":  _float(j.get("max_amount")),
        "currency":    str(j.get("currency", "")) if j.get("currency") else None,
        "description": str(j.get("description", "")) if j.get("description") else None,
    }

# ── Session ──────────────────────────────────────────────────────────────────────
async def get_session(db: AsyncSession, session_id: str, identity: Identity | None = None):
    stmt = select(Session).where(Session.id == session_id)
    if identity is not None:
        if identity.anon_id:
            stmt = stmt.where(Session.anon_id == identity.anon_id)
        else:
            stmt = stmt.where(Session.user_id == identity.user_id)
    result = await db.execute(stmt)
    return result.scalars().one_or_none()

async def get_all_sessions(db: AsyncSession, identity: Identity):
    if identity.anon_id:
        stmt = select(Session).where(Session.anon_id == identity.anon_id)
    else:
        stmt = select(Session).where(Session.user_id == identity.user_id)
    result = await db.execute(stmt)
    return result.scalars().all()

async def save_history(db: AsyncSession, session_id: str, identity: Identity, title: str, message: list):
    json_str = json.dumps(messages_to_dict(message))
    existing = await get_session(db, session_id, identity)
    if existing:
        existing.message_json = json_str
        existing.title = title
    else:
        db.add(Session(
            id = session_id,
            user_id = identity.user_id,
            anon_id = identity.anon_id,
            title = title,
            message_json=json_str,
        ))
    await db.commit()

async def delete_session(session_id: str, db: AsyncSession, identity: Identity | None = None) -> bool:
    session = await get_session(db, session_id, identity)
    if not session:
        return False
    await db.delete(session)
    await db.commit()
    return True

# ── resume  ──────────────────────────────────────────────────────────────────────
async def save_resume(identity: Identity,fileName: str, mdText: str,chunks: int,db: AsyncSession):
    existing = await get_resume(identity, db)
    if existing:
        existing.name = fileName
        existing.content = mdText
        existing.chunks = chunks
    else:
        db.add(Resume(
            id=str(uuid4()),
            user_id=identity.user_id,
            anon_id=identity.anon_id,
            name=fileName,
            content=mdText,
            chunks=chunks,
        ))
    await db.commit()
    
    
async def get_resume(identity: Identity, db: AsyncSession) -> Resume | None:
    if identity.anon_id:
        stmt = select(Resume).where(Resume.anon_id == identity.anon_id)
    else:
        stmt = select(Resume).where(Resume.user_id == identity.user_id)
    result = await db.execute(stmt)
    return result.scalars().one_or_none()

# ── user ──────────────────────────────────────────────────────────────────────
async def create_user(db: AsyncSession, user: User) -> User:
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user

# ── Auth ──────────────────────────────────────────────────────────────────────
async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    stmt = select(User).where(User.email == email.strip().lower())
    result = await db.execute(stmt)
    return result.scalars().one_or_none()

async def get_user_by_id(db: AsyncSession, user_id: int) -> User | None:
    stmt = select(User).where(User.id == user_id)
    result = await db.execute(stmt)
    return result.scalars().one_or_none()

