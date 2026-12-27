"""Job fetch: scrape Job Postings with JobSpy, save them to MySQL, index the pending ones into
Milvus and drop Expired Job Postings from Milvus. Each stage logs its counts and duration under
the request id of the /jobs/fetch that started it.

The save and index steps are shared with the Fetch Run (`core/fetch_run.py`): `to_job_dicts` turns
JobSpy's DataFrame into upsert rows, `save_job_postings` upserts them and logs the counts, and
`index_and_expire` indexes the pending Job Postings and drops the Expired ones from Milvus.
"""
import asyncio
import logging
import time

from jobspy import scrape_jobs
from pymilvus import MilvusClient

from core.embedding import Embedder
from core.logging_config import elapsed_ms, truncate
from core.rag.job_indexer import EXPIRY_DAYS, IndexReport, delete_expired_jobs, index_pending_jobs
from db.crud import UpsertCounts, upsert_jobs
from db.session import AsyncSessionLocal

logger = logging.getLogger(__name__)


def to_job_dicts(jobs_df) -> list[dict]:
    """JobSpy's DataFrame as upsert rows."""
    # astype(object) first: on float columns (salary) where(..., None) would put NaN back,
    # and MySQL rejects NaN
    return jobs_df.astype(object).where(jobs_df.notna(), other=None).to_dict(orient="records")


async def save_job_postings(job_dicts: list[dict], upsert=upsert_jobs, session_factory=AsyncSessionLocal
                            ) -> UpsertCounts:
    """Upsert scraped Job Postings into MySQL and log how many are new or changed."""
    stage_started = time.perf_counter()
    async with session_factory() as db:
        saved = await upsert(db, job_dicts)
    logger.info("Saved %d scraped Job Postings: %d new, %d changed in %dms",
                saved.saved, saved.new, saved.changed, elapsed_ms(stage_started))
    return saved


async def index_and_expire(embedder: Embedder, milvus: MilvusClient, index=index_pending_jobs
                           ) -> tuple[IndexReport, int]:
    """Index the pending Job Postings (also re-scraped ones whose description changed) and remove Expired
    Job Postings from Milvus. Returns the index report and how many Expired Job Postings were removed."""
    report = await index(embedder, milvus)
    expired = await asyncio.to_thread(delete_expired_jobs, milvus)
    return report, expired


async def fetch_and_store_jobs(
    embedder: Embedder,
    milvus: MilvusClient,
    search_term: str = "software engineer",
    location: str = "Toronto,Canada",
    site_names: list[str] | None = None,
    results_wanted: int = 50,
    reindex: bool = True,
) -> tuple[int, IndexReport | None]:
    """Scrape -> upsert into MySQL -> index pending jobs -> drop Expired Job Postings from Milvus.

    Returns (newly inserted postings, index report or None if indexing was skipped).
    """
    if site_names is None:
        site_names = ["linkedin"]

    started = time.perf_counter()
    logger.info("Job fetch: term=%r location=%r sites=%s results_wanted=%d",
                truncate(search_term), truncate(location), site_names, results_wanted)

    stage_started = time.perf_counter()
    jobs_df = await asyncio.to_thread(
        scrape_jobs,
        site_name=site_names,
        search_term=search_term,
        location=location,
        results_wanted=results_wanted,
        hours_old=EXPIRY_DAYS * 24,  # never ask for already Expired Job Postings
        country_indeed="Canada",
        fetch_description=True,
    )
    logger.info("Scraped %d Job Postings in %dms", len(jobs_df), elapsed_ms(stage_started))

    if jobs_df.empty:
        logger.warning("Job fetch finished in %dms: no Job Postings found", elapsed_ms(started))
        return 0, None

    job_dicts = to_job_dicts(jobs_df)
    saved = await save_job_postings(job_dicts, upsert_jobs, AsyncSessionLocal)

    report, expired = None, 0
    if reindex:
        report, expired = await index_and_expire(embedder, milvus)

    totals = report or IndexReport()
    logger.info("Job fetch finished in %dms: %d scraped, %d new, %d changed, %d indexed (%s), %d failed, "
                "%d Expired removed", elapsed_ms(started), len(job_dicts), saved.new, saved.changed,
                totals.indexed, totals.extraction_summary(), totals.failed, expired)
    return saved.new, report
