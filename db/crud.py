import json
import random
from dataclasses import asdict, dataclass
from dataclasses import fields as dataclass_fields
from datetime import date, datetime
from typing import TYPE_CHECKING

import pandas as pd
from langchain_core.messages import messages_to_dict
from sqlalchemy import and_, case, delete, func, select, update
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from core.identity import Identity
from db.models import FetchRun, FetchRunPair, Job, Resume, Session, User
from db.session import AsyncSessionLocal

if TYPE_CHECKING:
    from core.fetch_run import BoardTry, DescriptionOutcome, PairHistory, PairKey, PairOutcome

# ── Jobs ──────────────────────────────────────────────────────────────────────
_UPSERT_FIELDS = (
    "source", "title", "company", "location", "is_remote", "job_type", "job_level",
    "date_posted", "min_amount", "max_amount", "currency", "description",
)
# What JobSpy reads from a LinkedIn detail page besides the description
_DETAIL_PAGE_FIELDS = ("job_type", "job_level", "min_amount", "max_amount", "currency")


@dataclass(frozen=True)
class UpsertCounts:
    """What upsert_jobs did: Job Postings saved (one per job_url), of which first seen and known
    ones whose description changed. `changed` compares exactly; MySQL's `<=>` under a `_ci`
    collation may still treat a case-only edit as unchanged and not re-queue it."""
    saved: int = 0
    new: int = 0
    changed: int = 0


async def upsert_jobs(db: AsyncSession, job_dicts: list[dict]) -> UpsertCounts:
    """Insert new Job Postings and refresh existing ones (matched by job_url).

    A Job Posting is pending for indexing (index_status='pending') when first saved with a Job
    Description, and again whenever a save changes its description to a non-empty one. One saved
    without a description (missing, empty or whitespace only, stored as NULL) is kept as 'empty'
    and never indexed, so an empty posting never enters retrieval; a later save that brings its
    description makes it pending. A later save without a description keeps the stored one and the
    posting's index_status; on LinkedIn it also keeps the other detail-page fields (`_refreshed`, #40).
    """
    if not job_dicts:
        return UpsertCounts()
    rows = list({r["job_url"]: r for r in (_to_row(j) for j in job_dicts if j.get("job_url"))}.values())
    if not rows:
        return UpsertCounts()
    urls = [r["job_url"] for r in rows]
    existing = dict((await db.execute(
        select(Job.job_url, Job.description).where(Job.job_url.in_(urls)))).tuples().all())

    # index_status of a first-seen posting; on a known one only the CASE below decides
    values = [{**r, "index_status": "pending" if r["description"] is not None else "empty"} for r in rows]
    sqlite = db.bind.dialect.name == "sqlite"  # SQLite stands in for MySQL in tests (no services in CI)
    stmt = (sqlite_insert if sqlite else mysql_insert)(Job).values(values)
    new = stmt.excluded if sqlite else stmt.inserted
    # Ordered: MySQL evaluates assignments left to right, so index_status must
    # compare against the OLD description before description is overwritten.
    assignments = [
        ("index_status", case(
            (new.description.is_(None), Job.index_status),
            (Job.description.is_not_distinct_from(new.description), Job.index_status),
            else_="pending",
        )),
        *[(f, _refreshed(f, new)) for f in _UPSERT_FIELDS],
    ]
    stmt = (stmt.on_conflict_do_update(index_elements=["job_url"], set_=dict(assignments)) if sqlite
            else stmt.on_duplicate_key_update(assignments))
    await db.execute(stmt)
    await db.commit()
    changed = sum(1 for r in rows if r["job_url"] in existing and r["description"] is not None
                  and existing[r["job_url"]] != r["description"])
    return UpsertCounts(saved=len(rows), new=len(rows) - len(existing), changed=changed)


async def linkedin_job_urls_with_description(db: AsyncSession) -> set[str]:
    """The job_urls of the LinkedIn Job Postings saved with a Job Description: the ones whose detail page the
    LinkedIn scrape skips (#40, `core/linkedin_scrape.py`)."""
    return set((await db.execute(select(Job.job_url).where(
        Job.source == "linkedin", Job.description.is_not(None)))).scalars().all())


async def linkedin_job_urls_without_description(db: AsyncSession, limit: int, posted_since: date) -> list[str]:
    """At most `limit` job_urls, picked at random, of the LinkedIn Job Postings saved without a Job Description
    and posted on or after `posted_since` (with no posting date, scraped on or after it, as the indexer dates
    it): the ones a Fetch Run fetches the detail page of (#42). Random, so a detail page that never reads (a
    listing LinkedIn took down) cannot hold the others back."""
    urls = (await db.execute(select(Job.job_url).where(
        Job.source == "linkedin", Job.description.is_(None),
        func.coalesce(Job.date_posted, func.date(Job.created_at)) >= posted_since))).scalars().all()
    return random.sample(list(urls), min(limit, len(urls)))


async def fill_job_descriptions(db: AsyncSession, job_dicts: list[dict]) -> int:
    """Give the Job Postings in `job_dicts` (matched by job_url) that have no Job Description the description
    and other detail-page fields read from their detail page (#42), and make them pending for indexing. A row
    without a description, or a Job Posting that has one by now, is left as it is. Returns how many were filled."""
    filled = 0
    for row in (_to_row(j) for j in job_dicts if j.get("job_url")):
        if row["description"] is None:
            continue
        result = await db.execute(update(Job).where(Job.job_url == row["job_url"], Job.description.is_(None))
                                  .values(index_status="pending", description=row["description"],
                                          **{f: row[f] for f in _DETAIL_PAGE_FIELDS}))
        filled += result.rowcount
    await db.commit()
    return filled


async def get_pending_jobs(db: AsyncSession, limit: int) -> list[Job]:
    stmt = select(Job).where(Job.index_status == "pending").order_by(Job.id).limit(limit)
    return list((await db.execute(stmt)).scalars().all())


async def mark_job_indexed(db: AsyncSession, job_id: int, chunk_text: str, method: str) -> None:
    await db.execute(update(Job).where(Job.id == job_id).values(
        index_status="indexed", indexed_at=datetime.now(), index_error=None,
        chunk_text=chunk_text, extraction_method=method,
    ))


async def mark_job_failed(db: AsyncSession, job_id: int, error: str) -> None:
    await db.execute(update(Job).where(Job.id == job_id).values(
        index_status="failed", index_error=error[:2000],
    ))


async def reset_jobs_to_pending(db: AsyncSession, statuses: tuple[str, ...] = ("failed",)) -> int:
    result = await db.execute(update(Job).where(Job.index_status.in_(statuses)).values(index_status="pending"))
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
    # Pandas 市场分析 Agent 使用 DataFrame 作为统一输入；
    # 这里负责把数据库中的 Job ORM 对象转换成分析表，不在此处做统计。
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

def _refreshed(field: str, new):
    """What a save of a known Job Posting sets `field` to. A save without a description (its detail page not
    read) keeps the stored description, and on LinkedIn the other detail-page fields too: a known LinkedIn
    Job Posting is saved from its search card only (#40). Other boards give those fields in the search."""
    if field == "description":
        return func.coalesce(new.description, Job.description)
    if field in _DETAIL_PAGE_FIELDS:
        return case((and_(new.source == "linkedin", new.description.is_(None)), getattr(Job, field)),
                    else_=new[field])
    return new[field]


def _normalize_level(raw: str | None) -> str | None:
    if not raw:
        return None
    normalized = _LEVEL_MAP.get(raw.strip().lower())
    return normalized  # None if unrecognized (e.g. "not applicable")


def _description(raw) -> str | None:
    """A Job Description, or None when it is missing, empty or whitespace only."""
    text = str(raw) if raw else ""
    return text if text.strip() else None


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
        "description": _description(j.get("description")),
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
    result = await db.execute(stmt.order_by(Session.updated_at.desc()))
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

async def delete_all_sessions(db: AsyncSession, identity: Identity) -> int:
    """One DELETE statement for every Session the identity owns. Deleting them
    one by one with commits in between expires the loaded rows, and touching an
    expired attribute in async code raises MissingGreenlet."""
    owner = Session.anon_id == identity.anon_id if identity.anon_id else Session.user_id == identity.user_id
    result = await db.execute(delete(Session).where(owner))
    await db.commit()
    return result.rowcount

# ── resume  ──────────────────────────────────────────────────────────────────────
def _resume_owner(identity: Identity):
    return Resume.anon_id == identity.anon_id if identity.anon_id else Resume.user_id == identity.user_id


async def create_resume(db: AsyncSession, identity: Identity, resume_id: str, name: str,
                        content_type: str | None, file_key: str | None) -> Resume:
    """A new upload starts as processing and NOT active: the Active Resume only
    changes once this one is fully indexed (activate_resume)."""
    resume = Resume(id=resume_id, user_id=identity.user_id, anon_id=identity.anon_id, name=name[:255],
                    content_type=content_type, file_key=file_key, status="processing", is_active=False,
                    chunks=0)
    db.add(resume)
    await db.commit()
    return resume


async def get_resume(identity: Identity, db: AsyncSession) -> Resume | None:
    """The Active Resume of an Identity."""
    stmt = select(Resume).where(_resume_owner(identity), Resume.is_active.is_(True))
    return (await db.execute(stmt)).scalars().first()


async def get_latest_resume(identity: Identity, db: AsyncSession) -> Resume | None:
    """The most recent upload, whatever its status (for /resume/status)."""
    stmt = select(Resume).where(_resume_owner(identity)).order_by(Resume.created_at.desc()).limit(1)
    return (await db.execute(stmt)).scalars().first()


async def get_resumes(identity: Identity, db: AsyncSession) -> list[Resume]:
    return list((await db.execute(select(Resume).where(_resume_owner(identity)))).scalars())


async def get_resume_by_id(db: AsyncSession, resume_id: str) -> Resume | None:
    return await db.get(Resume, resume_id)


async def mark_resume_failed(db: AsyncSession, resume_id: str, error: str) -> str | None:
    """Returns the failed upload's file_key; the caller deletes the file (the row stays so
    the user sees why it failed) and it is not kept around as personal data."""
    file_key = (await db.execute(select(Resume.file_key).where(Resume.id == resume_id))).scalar_one_or_none()
    await db.execute(update(Resume).where(Resume.id == resume_id)
                     .values(status="failed", is_active=False, error=error[:5000], file_key=None))
    await db.commit()
    return file_key


@dataclass(frozen=True)
class ResumeRef:
    """Plain copy of what cleanup needs (ORM objects expire on commit)."""
    id: str
    file_key: str | None


async def activate_resume(db: AsyncSession, resume_id: str, content: str, chunks: int,
                          parser: str) -> list[ResumeRef]:
    """Swap the Active Resume in one transaction. Returns the Identity's other finished
    (ready / failed) Resumes, which the caller deletes from Milvus, MinIO and MySQL.
    Uploads still processing are left alone; they will swap in when they finish."""
    resume = await db.get(Resume, resume_id)
    if resume is None:
        raise LookupError(f"resume {resume_id} vanished while processing")
    identity = Identity(user_id=resume.user_id, anon_id=resume.anon_id)
    others = list((await db.execute(select(Resume).where(
        _resume_owner(identity), Resume.id != resume_id, Resume.status != "processing"))).scalars())
    refs = [ResumeRef(o.id, o.file_key) for o in others]
    for o in others:
        o.is_active = False
    resume.status, resume.is_active, resume.error = "ready", True, None
    resume.content, resume.chunks, resume.parser = content, chunks, parser
    await db.commit()
    return refs


async def delete_resume_rows(db: AsyncSession, resume_ids: list[str]) -> None:
    if resume_ids:
        await db.execute(delete(Resume).where(Resume.id.in_(resume_ids)))
        await db.commit()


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


# ── Fetch Runs ───────────────────────────────────────────────────────────────────
class MySqlFetchRunStore:
    """The Fetch Run record store (`core.fetch_run.FetchRunStore`) in MySQL. Each call commits on its
    own session, so the pairs already recorded survive a Fetch Run that is cut short."""

    def __init__(self, session_factory=AsyncSessionLocal):
        self._session_factory = session_factory

    async def start(self, started_at: datetime, trigger: str) -> int:
        async with self._session_factory() as db:
            run = FetchRun(started_at=started_at, trigger=trigger)
            db.add(run)
            await db.flush()  # assigns the id; read it before commit expires the row
            run_id = run.id
            await db.commit()
            return run_id

    async def record_pair(self, run_id: int, outcome: "PairOutcome") -> None:
        async with self._session_factory() as db:
            db.add(FetchRunPair(fetch_run_id=run_id, **asdict(outcome)))
            await db.commit()

    async def record_descriptions(self, run_id: int, outcome: "DescriptionOutcome") -> None:
        async with self._session_factory() as db:
            await db.execute(update(FetchRun).where(FetchRun.id == run_id).values(
                descriptions_tried=outcome.tried, descriptions_filled=outcome.filled,
                descriptions_blocked=outcome.blocked))
            await db.commit()

    async def finish(self, run_id: int, finished_at: datetime) -> None:
        async with self._session_factory() as db:
            await db.execute(update(FetchRun).where(FetchRun.id == run_id).values(finished_at=finished_at))
            await db.commit()

    async def last_successes(self) -> "dict[PairKey, datetime]":
        """For each Watched Search × job board that ever succeeded, the start of the latest Fetch Run it
        succeeded in, including a Fetch Run cut short."""
        stmt = (select(FetchRunPair.search_term, FetchRunPair.location, FetchRunPair.board,
                       func.max(FetchRun.started_at))
                .join(FetchRun, FetchRun.id == FetchRunPair.fetch_run_id)
                .where(FetchRunPair.succeeded.is_(True))
                .group_by(FetchRunPair.search_term, FetchRunPair.location, FetchRunPair.board))
        async with self._session_factory() as db:
            rows = (await db.execute(stmt)).all()
        return {(term, location, board): started for term, location, board, started in rows}

    async def pair_histories(self) -> "dict[PairKey, PairHistory]":
        """For each Watched Search × job board ever recorded: the start of the latest Fetch Run that fetched
        it, the start of the latest in which it moved Covered-Up-To (None if never) and its latest outcome."""
        from core.fetch_run import PairHistory, PairOutcome  # here: core.fetch_run imports this module

        pair = (FetchRunPair.search_term, FetchRunPair.location, FetchRunPair.board)
        latest_ids = select(func.max(FetchRunPair.id)).group_by(*pair)
        latest = (select(FetchRunPair, FetchRun.started_at)
                  .join(FetchRun, FetchRun.id == FetchRunPair.fetch_run_id)
                  .where(FetchRunPair.id.in_(latest_ids)))
        covered = (select(*pair, func.max(FetchRun.started_at))
                   .join(FetchRun, FetchRun.id == FetchRunPair.fetch_run_id)
                   .where(FetchRunPair.moved_covered_up_to.is_(True))
                   .group_by(*pair))
        fields = [f.name for f in dataclass_fields(PairOutcome)]
        async with self._session_factory() as db:
            covered_up_to = {(t, loc, b): at for t, loc, b, at in (await db.execute(covered)).all()}
            rows = (await db.execute(latest)).all()
        histories = {}
        for row, started_at in rows:
            key = (row.search_term, row.location, row.board)
            histories[key] = PairHistory(started_at, covered_up_to.get(key),
                                         PairOutcome(**{f: getattr(row, f) for f in fields}))
        return histories

    async def board_tries(self) -> "list[BoardTry]":
        """Each Fetch Run that sent a job board a request, once per board, in the order the Fetch Runs
        started: a pair recorded on it or, for LinkedIn, a Job Description backfill that requested a detail
        page (#42), blocked when any of them answered 429 (#45)."""
        from core.fetch_run import BoardTry  # here: core.fetch_run imports this module

        pairs = (select(FetchRun.id, FetchRun.started_at, FetchRunPair.board, func.max(FetchRunPair.blocked))
                 .join(FetchRun, FetchRun.id == FetchRunPair.fetch_run_id)
                 .group_by(FetchRun.id, FetchRun.started_at, FetchRunPair.board))
        backfills = (select(FetchRun.id, FetchRun.started_at, FetchRun.descriptions_blocked)
                     .where((FetchRun.descriptions_tried > 0) | FetchRun.descriptions_blocked.is_(True)))
        async with self._session_factory() as db:
            blocked = {(run_id, started, board): bool(b)
                       for run_id, started, board, b in (await db.execute(pairs)).all()}
            for run_id, started, b in (await db.execute(backfills)).all():
                key = (run_id, started, "linkedin")
                blocked[key] = blocked.get(key, False) or bool(b)
        return [BoardTry(started, board, b)
                for (_, started, board), b in sorted(blocked.items(), key=lambda t: (t[0][1], t[0][0]))]
