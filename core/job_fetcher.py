"""Job fetch: scrape Job Postings with JobSpy, save them to MySQL, index the pending ones into
Milvus and drop Expired Job Postings from Milvus. Each stage logs its counts and duration under
the request id of the /jobs/fetch that started it.
"""
import asyncio
import logging
import time
from typing import Optional
from jobspy import scrape_jobs
from db.session import AsyncSessionLocal
from core.logging_config import elapsed_ms
from db.crud import upsert_jobs
from pymilvus import MilvusClient
from core.embedding import Embedder
from core.rag.job_indexer import IndexReport, delete_expired_jobs, index_pending_jobs

logger = logging.getLogger(__name__)


async def fetch_and_store_jobs(
    embedder: Embedder,
    milvus: MilvusClient,
    search_term: str = "software engineer",
    location: str = "Toronto,Canada",
    site_names: Optional[list[str]] = None,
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
                search_term, location, site_names, results_wanted)

    t = time.perf_counter()
    jobs_df = await asyncio.to_thread(
        scrape_jobs,
        site_name=site_names,
        search_term=search_term,
        location=location,
        results_wanted=results_wanted,
        hours_old=720,
        country_indeed="Canada",
        linkedin_fetch_description=True,
    )
    logger.info("Scraped %d Job Postings in %dms", len(jobs_df), elapsed_ms(t))

    if jobs_df.empty:
        logger.warning("Job fetch finished in %dms: no Job Postings found", elapsed_ms(started))
        return 0, None

    # astype(object) first: on float columns (salary) where(..., None) would put NaN back,
    # and MySQL rejects NaN
    job_dicts = jobs_df.astype(object).where(jobs_df.notna(), other=None).to_dict(orient="records")

    t = time.perf_counter()
    async with AsyncSessionLocal() as db:
        saved = await upsert_jobs(db, job_dicts)
    logger.info("Saved %d scraped Job Postings: %d new, %d changed in %dms",
                len(job_dicts), saved.new, saved.changed, elapsed_ms(t))

    report, expired = None, 0
    if reindex:
        # Also picks up re-scraped postings whose description changed.
        report = await index_pending_jobs(embedder, milvus)
        expired = await asyncio.to_thread(delete_expired_jobs, milvus)

    logger.info("Job fetch finished in %dms: %d scraped, %d new, %d changed, %d indexed, %d failed, "
                "%d Expired removed", elapsed_ms(started), len(job_dicts), saved.new, saved.changed,
                report.indexed if report else 0, report.failed if report else 0, expired)
    return saved.new, report
