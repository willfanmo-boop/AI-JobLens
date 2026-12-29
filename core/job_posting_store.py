"""Where a Fetch Run (`core/fetch_run.py`), scheduled or manual (`POST /jobs/fetch`), stores its Job Postings:
`to_job_dicts` turns JobSpy's DataFrame into upsert rows, `save_job_postings` upserts them into MySQL and
logs how many are new or changed, and `index_and_expire` indexes the pending Job Postings into Milvus and
drops the Expired ones from it. Each step logs its counts and duration under the Fetch Run's id.
"""
import asyncio
import logging
import time

from pymilvus import MilvusClient

from core.embedding import Embedder
from core.logging_config import elapsed_ms
from core.rag.job_indexer import IndexReport, delete_expired_jobs, index_pending_jobs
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
    Job Postings from Milvus. Returns the index report and how many Expired Job Postings were removed.
    Either step that raises is logged with its traceback and counts as nothing done, and never stops
    the other (#37)."""
    try:
        report = await index(embedder, milvus)
    except Exception:
        logger.exception("Indexing pending Job Postings failed")
        report = IndexReport()
    try:
        expired = await asyncio.to_thread(delete_expired_jobs, milvus)
    except Exception:
        logger.exception("Removing Expired Job Postings failed")
        expired = 0
    return report, expired
