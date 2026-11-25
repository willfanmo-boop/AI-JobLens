import asyncio
import logging
from typing import Optional
from jobspy import scrape_jobs
from db.session import AsyncSessionLocal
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

    logger.info(f"Fetching jobs: term='{search_term}', location='{location}', sites={site_names}")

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

    if jobs_df.empty:
        logger.warning("No Job Found")
        return 0, None

    # astype(object) first: on float columns (salary) where(..., None) would put NaN back,
    # and MySQL rejects NaN
    job_dicts = jobs_df.astype(object).where(jobs_df.notna(), other=None).to_dict(orient="records")
    logger.info(f"Found {len(job_dicts)} jobs")

    async with AsyncSessionLocal() as db:
        inserted = await upsert_jobs(db, job_dicts)

    logger.info(f"Inserted {inserted} new jobs into MySQL")

    report = None
    if reindex:
        # Also picks up re-scraped postings whose description changed.
        report = await index_pending_jobs(embedder, milvus)
        await asyncio.to_thread(delete_expired_jobs, milvus)

    return inserted, report
