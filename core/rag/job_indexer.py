"""Incremental Job Posting indexing into Milvus.

Only jobs with index_status == 'pending' are processed: Job Section extraction,
then BGE-M3 dense + sparse embedding, then upsert into `job_postings`. A failure
marks just that job 'failed'; the rest of the batch continues.
Expired Job Postings (posted > EXPIRY_DAYS = 30 days ago) are removed from Milvus only;
MySQL keeps them as market history. EXPIRY_DAYS is the one expiry window: Job Search and
Resume Match retrieval, this removal and Market Analysis all read it.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import get_args

from pymilvus import MilvusClient

from core.embedding import Embedder
from core.ingest.job_sections import Method, compose_chunk_text, extract_job_sections
from core.logging_config import elapsed_ms
from core.vectorstore.milvus import JOB_COLLECTION
from db.crud import get_pending_jobs, mark_job_failed, mark_job_indexed
from db.models import Job
from db.session import AsyncSessionLocal

logger = logging.getLogger(__name__)

EXPIRY_DAYS = 30
_MAX_TEXT_BYTES = 65000  # Milvus VARCHAR limit is 65535


@dataclass
class IndexReport:
    indexed: int = 0
    failed: int = 0
    methods: dict[str, int] = field(default_factory=dict)

    def extraction_summary(self) -> str:
        return extraction_summary(self.methods)


def extraction_summary(methods: dict[str, int]) -> str:
    """`rule=2 llm=1`: Job Postings per extraction method, in the order extraction tries them."""
    return " ".join(f"{m}={methods[m]}" for m in get_args(Method) if methods.get(m)) or "none"


def _posted_at(job: Job) -> int:
    """Unix seconds; falls back to scrape time when the board gave no date."""
    d = job.date_posted or (job.created_at.date() if job.created_at else date.today())
    return int(datetime(d.year, d.month, d.day).timestamp())


def _fit(text: str) -> str:
    return text.encode()[:_MAX_TEXT_BYTES].decode(errors="ignore")


def _to_milvus_row(job: Job, text: str, embedding) -> dict:
    return {
        "job_id": str(job.id),
        "dense": embedding.dense,
        "sparse": embedding.sparse,
        "text": _fit(text),
        "title": (job.title or "")[:1000],
        "company": job.company[:500] if job.company else None,
        "location": job.location[:500] if job.location else None,
        "level": job.job_level,
        "is_remote": job.is_remote,
        "source": job.source,
        "posted_at": _posted_at(job),
    }


async def index_pending_jobs(
    embedder: Embedder,
    milvus: MilvusClient,
    batch_size: int = 32,
    llm_concurrency: int = 4,
    collection: str = JOB_COLLECTION,
) -> IndexReport:
    report = IndexReport()
    sem = asyncio.Semaphore(llm_concurrency)

    async def extract(job: Job):
        async with sem:
            return await extract_job_sections(job.description)

    batch_no = 0
    while True:
        async with AsyncSessionLocal() as db:
            jobs = await get_pending_jobs(db, batch_size)
            if not jobs:
                break
            batch_no += 1
            started = time.perf_counter()
            failed = upserted = 0

            extractions = await asyncio.gather(*(extract(j) for j in jobs), return_exceptions=True)
            ready: list[tuple[Job, str, str]] = []
            for job, ext in zip(jobs, extractions):
                if isinstance(ext, BaseException):
                    logger.error("Job Section extraction failed for Job Posting %s", job.id, exc_info=ext)
                    await mark_job_failed(db, job.id, f"extraction: {ext!r}")
                    failed += 1
                    continue
                ready.append((job, compose_chunk_text(job.title, job.company, ext), ext.method))

            if ready:
                try:
                    embeddings = await asyncio.to_thread(embedder.embed, [t for _, t, _ in ready])
                    rows = [_to_milvus_row(j, t, e) for (j, t, _), e in zip(ready, embeddings)]
                    await asyncio.to_thread(milvus.upsert, collection, rows)
                except Exception as e:
                    logger.exception("Embedding/upsert failed for a batch of %d jobs", len(ready))
                    for job, _, _ in ready:
                        await mark_job_failed(db, job.id, f"embed/upsert: {e!r}")
                    failed += len(ready)
                else:
                    for job, text, method in ready:
                        await mark_job_indexed(db, job.id, text, method)
                        report.methods[method] = report.methods.get(method, 0) + 1
                    upserted = len(ready)
            await db.commit()
            report.indexed += upserted
            report.failed += failed
            extracted: dict[str, int] = {}
            for _, _, method in ready:
                extracted[method] = extracted.get(method, 0) + 1
            logger.info("Batch %d: %d pending Job Posting%s; extraction %s; %d embedded and upserted, "
                        "%d failed in %dms", batch_no, len(jobs), "" if len(jobs) == 1 else "s",
                        extraction_summary(extracted), upserted, failed, elapsed_ms(started))

    return report


def delete_expired_jobs(milvus: MilvusClient, days: int = EXPIRY_DAYS, collection: str = JOB_COLLECTION) -> int:
    started = time.perf_counter()
    cutoff = int(time.time()) - days * 86400
    res = milvus.delete(collection, filter="posted_at < {cutoff}", filter_params={"cutoff": cutoff})
    count = res.get("delete_count", 0) if isinstance(res, dict) else 0
    logger.info("Removed %d Expired Job Postings (> %d days) from Milvus in %dms", count, days,
                elapsed_ms(started))
    return count
