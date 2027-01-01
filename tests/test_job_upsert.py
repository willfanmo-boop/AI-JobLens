"""Pins which saved Job Postings are pending for indexing (#30): a Job Posting saved without a Job
Description (missing, empty or whitespace only) is kept but not pending, so an empty posting never
enters retrieval; a later save that brings its description makes it pending. A posting with a
description is pending on first save and again whenever its description changes.

A known LinkedIn Job Posting saved from its search card only keeps its stored detail-page fields (job type,
level, pay); other boards give those fields in the search itself, so theirs are always refreshed. The
known LinkedIn Job Postings are those saved with a description (#40).

The Job Description backfill (#42) picks, at random, at most a given number of LinkedIn Job Postings without a
Job Description that are not Expired, and filling one from its detail page sets its description and
detail-page fields and makes it pending; a Job Posting that has a description by then is left as it is.

Runs the real upsert against an in-memory SQLite database in place of MySQL, so it needs no services.
"""
import asyncio
from datetime import date, datetime

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.crud import (
    fill_job_descriptions,
    get_pending_jobs,
    linkedin_job_urls_with_description,
    linkedin_job_urls_without_description,
    mark_job_indexed,
    upsert_jobs,
)
from db.models import Base, Job

URL = "https://jobs.test/1"
DESCRIPTION = "Build payment services in Python."


@pytest.fixture
def jobs_db():
    """Runs `scenario(db)` against a fresh in-memory jobs table."""
    engine = create_async_engine("sqlite+aiosqlite://")
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)

    async def run(scenario):
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with sessionmaker() as db:
            return await scenario(db)

    yield lambda scenario: asyncio.run(run(scenario))
    asyncio.run(engine.dispose())


def _posting(description=None, url=URL):
    job = {"site": "linkedin", "job_url": url, "title": "Backend Engineer"}
    if description is not None:
        job["description"] = description
    return job


async def _pending_urls(db):
    return [job.job_url for job in await get_pending_jobs(db, limit=100)]


async def _mark_all_indexed(db):
    for job in await get_pending_jobs(db, limit=100):
        await mark_job_indexed(db, job.id, chunk_text=job.description, method="raw")
    await db.commit()


@pytest.mark.parametrize("description", [None, "", "   \n\t "])
def test_a_job_posting_saved_without_a_description_is_saved_but_not_pending(jobs_db, description):
    async def scenario(db):
        counts = await upsert_jobs(db, [_posting(description)])
        saved = (await db.execute(select(Job.job_url))).scalars().all()
        return counts, saved, await _pending_urls(db)

    counts, saved, pending = jobs_db(scenario)

    assert (counts.saved, counts.new) == (1, 1)
    assert saved == [URL]
    assert pending == []


def test_a_later_save_that_brings_the_description_makes_it_pending(jobs_db):
    async def scenario(db):
        await upsert_jobs(db, [_posting("")])
        await upsert_jobs(db, [_posting(DESCRIPTION)])
        return await _pending_urls(db)

    assert jobs_db(scenario) == [URL]


def test_a_job_posting_with_a_description_is_pending_on_first_save(jobs_db):
    async def scenario(db):
        await upsert_jobs(db, [_posting(DESCRIPTION)])
        return await _pending_urls(db)

    assert jobs_db(scenario) == [URL]


def test_an_indexed_job_posting_is_pending_again_only_when_its_description_changes(jobs_db):
    async def scenario(db):
        await upsert_jobs(db, [_posting(DESCRIPTION)])
        await _mark_all_indexed(db)
        await upsert_jobs(db, [_posting(DESCRIPTION)])
        unchanged = await _pending_urls(db)
        counts = await upsert_jobs(db, [_posting(DESCRIPTION + " Remote friendly.")])
        return unchanged, counts.changed, await _pending_urls(db)

    unchanged, changed, pending = jobs_db(scenario)

    assert unchanged == []
    assert changed == 1
    assert pending == [URL]


@pytest.mark.parametrize("indexed", [False, True])
def test_a_later_save_without_a_description_keeps_the_stored_one(jobs_db, indexed):
    async def scenario(db):
        await upsert_jobs(db, [_posting(DESCRIPTION)])
        if indexed:
            await _mark_all_indexed(db)
        counts = await upsert_jobs(db, [_posting("")])
        stored = (await db.execute(select(Job.description))).scalar_one()
        return counts.changed, stored, await _pending_urls(db)

    changed, stored, pending = jobs_db(scenario)

    assert changed == 0
    assert stored == DESCRIPTION
    assert pending == ([] if indexed else [URL])


DETAIL_FIELDS = {"job_type": "fulltime", "job_level": "mid-senior level", "min_amount": 90000.0,
                 "max_amount": 120000.0, "currency": "CAD"}


def test_a_later_save_from_the_search_card_only_keeps_the_stored_detail_page_fields(jobs_db):
    """A known LinkedIn Job Posting is saved from its search card only (#40): no description, no job type,
    level or pay. What its detail page gave earlier stays; the card's own fields are refreshed."""
    async def scenario(db):
        await upsert_jobs(db, [{**_posting(DESCRIPTION), **DETAIL_FIELDS}])
        await upsert_jobs(db, [{**_posting(), "title": "Senior Backend Engineer"}])
        return (await db.execute(select(Job))).scalar_one()

    job = jobs_db(scenario)

    assert job.title == "Senior Backend Engineer"
    assert job.description == DESCRIPTION
    assert {f: getattr(job, f) for f in DETAIL_FIELDS} == {**DETAIL_FIELDS, "job_level": "senior"}


def test_a_later_save_with_a_description_replaces_the_detail_page_fields(jobs_db):
    async def scenario(db):
        await upsert_jobs(db, [{**_posting(DESCRIPTION), **DETAIL_FIELDS}])
        await upsert_jobs(db, [_posting("Build payment services in Go.")])
        return (await db.execute(select(Job))).scalar_one()

    job = jobs_db(scenario)

    assert {f: getattr(job, f) for f in DETAIL_FIELDS} == dict.fromkeys(DETAIL_FIELDS)


def test_an_indeed_save_without_a_description_still_refreshes_job_type_and_pay(jobs_db):
    """Indeed gives job type and pay in its search results, not on a detail page."""
    async def scenario(db):
        await upsert_jobs(db, [{**_posting(DESCRIPTION), **DETAIL_FIELDS, "site": "indeed"}])
        await upsert_jobs(db, [{**_posting(), "site": "indeed", "job_type": "parttime"}])
        return (await db.execute(select(Job))).scalar_one()

    job = jobs_db(scenario)

    assert (job.job_type, job.min_amount, job.description) == ("parttime", None, DESCRIPTION)


def test_the_known_linkedin_job_postings_are_those_saved_with_a_description(jobs_db):
    """What the LinkedIn scrape skips the detail page of (#40)."""
    async def scenario(db):
        await upsert_jobs(db, [_posting(DESCRIPTION, url="https://li.test/1"), _posting(url="https://li.test/2"),
                               {**_posting(DESCRIPTION, url="https://in.test/3"), "site": "indeed"}])
        return await linkedin_job_urls_with_description(db)

    assert jobs_db(scenario) == {"https://li.test/1"}


# ── Job Description backfill (#42) ────────────────────────────────────────────────────────────────────────────
SINCE = date(2026, 11, 27)


def _dated(url, posted, description=None, site="linkedin"):
    return {**_posting(description, url=url), "site": site, "date_posted": posted}


def test_the_backfill_picks_at_most_the_limit_of_linkedin_job_postings_without_a_description_not_expired(jobs_db):
    missing = [f"https://www.linkedin.com/jobs/view/{i}" for i in range(5)]

    async def scenario(db):
        await upsert_jobs(db, [_dated(u, date(2026, 12, 20)) for u in missing] + [
            _dated("https://www.linkedin.com/jobs/view/undated", None),
            _dated("https://www.linkedin.com/jobs/view/expired", date(2026, 11, 26)),
            _dated("https://www.linkedin.com/jobs/view/has", date(2026, 12, 20), DESCRIPTION),
            _dated("https://indeed.test/none", date(2026, 12, 20), site="indeed"),
        ])
        await upsert_jobs(db, [_dated("https://www.linkedin.com/jobs/view/undated-old", None)])
        await db.execute(update(Job).where(Job.job_url.endswith("undated-old"))
                         .values(created_at=datetime(2026, 11, 1, 12, 0)))
        await db.commit()
        return (await linkedin_job_urls_without_description(db, 3, SINCE),
                await linkedin_job_urls_without_description(db, 100, SINCE))

    three, every = jobs_db(scenario)

    assert sorted(every) == sorted([*missing, "https://www.linkedin.com/jobs/view/undated"])
    assert len(three) == 3 and set(three) <= set(every)


def test_a_filled_job_description_makes_the_job_posting_pending_with_its_detail_page_fields(jobs_db):
    async def scenario(db):
        await upsert_jobs(db, [_posting(url=URL), _posting(url="https://jobs.test/2"),
                               _posting(DESCRIPTION, url="https://jobs.test/3")])
        await _mark_all_indexed(db)
        filled = await fill_job_descriptions(db, [
            {"job_url": URL, "description": "Own the ledger.", "job_level": "Entry level", "job_type": "fulltime",
             "min_amount": 90000.0, "max_amount": 120000.0, "currency": "CAD"},
            {"job_url": "https://jobs.test/2"},  # its detail page gave no description
            {"job_url": "https://jobs.test/3", "description": "Something else."},  # has one already
        ])
        job = (await db.execute(select(Job).where(Job.job_url == URL))).scalar_one()
        third = (await db.execute(select(Job.description).where(Job.job_url == "https://jobs.test/3"))).scalar_one()
        return filled, await _pending_urls(db), job, third

    filled, pending, job, third = jobs_db(scenario)

    assert filled == 1 and pending == [URL]
    assert (job.description, job.job_level, job.job_type, job.min_amount, job.max_amount, job.currency, job.title) \
        == ("Own the ledger.", "entry", "fulltime", 90000.0, 120000.0, "CAD", "Backend Engineer")
    assert third == DESCRIPTION
