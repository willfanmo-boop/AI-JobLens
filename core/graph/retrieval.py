"""The production Retriever: BGE-M3 + Milvus hybrid search, job URLs from MySQL."""
from __future__ import annotations

import asyncio
import time

from pymilvus import MilvusClient
from sqlalchemy import select

from core.embedding import Embedder
from core.graph.filters import JobFilters, to_milvus_filter
from core.graph.state import JobHit, ResumeSnippet
from core.rag.job_indexer import EXPIRY_DAYS
from core.rag.resume_indexer import search_resume
from core.retrieval_config import RetrievalSettings
from core.vectorstore.milvus import JOB_COLLECTION, hybrid_search
from db.models import Job
from db.session import AsyncSessionLocal

_JOB_FIELDS = ["title", "company", "location", "is_remote", "level", "text"]


async def _job_urls(job_ids: list[int]) -> dict[int, str]:
    if not job_ids:
        return {}
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(select(Job.id, Job.job_url).where(Job.id.in_(job_ids)))).all()
    return {i: u for i, u in rows}


class MilvusRetriever:
    """owner: the Identity's Milvus owner_id; resume_id: its Active Resume (None if it has none)."""

    def __init__(self, embedder: Embedder, milvus: MilvusClient, owner: str, resume_id: str | None):
        self.embedder, self.milvus, self.owner, self.resume_id = embedder, milvus, owner, resume_id

    async def search_jobs(self, query: str, filters: JobFilters, settings: RetrievalSettings,
                          job_ids: list[str] | None = None) -> list[JobHit]:
        [q] = await asyncio.to_thread(self.embedder.embed, [query])
        expr, params = to_milvus_filter(filters, int(time.time()) - EXPIRY_DAYS * 86400, job_ids)
        hits = await asyncio.to_thread(hybrid_search, self.milvus, JOB_COLLECTION, q, settings.weights,
                                       settings.k, _JOB_FIELDS, expr, params)
        urls = await _job_urls([int(h.id) for h in hits])
        return [JobHit(job_id=str(h.id), title=h.fields.get("title"), company=h.fields.get("company"),
                       location=h.fields.get("location"), is_remote=h.fields.get("is_remote"),
                       level=h.fields.get("level"), url=urls.get(int(h.id)), text=h.fields.get("text") or "")
                for h in hits]

    async def search_resume(self, query: str, settings: RetrievalSettings) -> list[ResumeSnippet]:
        if not self.resume_id:
            return []
        hits = await asyncio.to_thread(search_resume, self.embedder, self.milvus, self.owner, self.resume_id,
                                       query, settings.weights, settings.k)
        # Back in resume order (chunk_id is auto-increment = document order): resumes are
        # usually reverse-chronological, and in score order the LLM tends to treat the first
        # snippet as the most recent one.
        hits.sort(key=lambda h: int(h.id))
        return [ResumeSnippet(section=h.fields.get("h2"), entry=h.fields.get("h3"), text=h.fields.get("text") or "")
                for h in hits]
