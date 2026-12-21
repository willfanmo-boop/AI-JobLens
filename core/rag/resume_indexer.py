"""Resume ingestion: Resume File -> MinerU Markdown -> Chunks -> BGE-M3 -> Milvus.

Runs as a FastAPI background task after /resume/upload returned (status=processing).
Order matters (ADR 0003): the new Chunks are written first, then the Active Resume
is swapped in MySQL, and only then are the old Resume's Chunks, row and file deleted.
Until the swap, chat keeps reading the old Active Resume; if anything fails the new
upload is marked failed and the old one stays active.
Each stage (MinerU parse, Chunks inserted, Active Resume switch, cleanup) logs its duration
under the request id of the upload; Starlette runs the background task inside that request's
context. Ids and counts only: never Resume text or the file name.
"""
from __future__ import annotations

import asyncio
import logging
import time

from pymilvus import MilvusClient

from api.deps import Identity
from core.embedding import Embedder
from core.ingest.mineru_client import MinerUClient, MinerUError
from core.ingest.resume_markdown import ResumeChunk, chunk_resume
from core.logging_config import elapsed_ms
from core.storage import FileStore
from core.vectorstore.milvus import RESUME_COLLECTION, SearchHit, hybrid_search
from db.crud import ResumeRef, activate_resume, delete_resume_rows, mark_resume_failed
from db.session import AsyncSessionLocal

logger = logging.getLogger(__name__)

_MAX_TEXT_BYTES = 65000
_MAX_HEADING = 500


def owner_id(identity: Identity) -> str:
    """Milvus partition key value of an Identity."""
    return f"u:{identity.user_id}" if identity.user_id is not None else f"a:{identity.anon_id}"


def chunk_text(c: ResumeChunk) -> str:
    """Stored and embedded text. The splitter only keeps the heading lines that open a
    chunk, so the second job under "## Work Experience" would not say which section it
    is in; prepend the section heading when it is missing."""
    body = c.text
    if c.h2 and not body.startswith("## "):
        body = f"## {c.h2}\n{body}"
    return body.encode()[:_MAX_TEXT_BYTES].decode(errors="ignore")


def index_resume_chunks(embedder: Embedder, milvus: MilvusClient, owner: str, resume_id: str,
                        chunks: list[ResumeChunk], collection: str = RESUME_COLLECTION) -> int:
    texts = [chunk_text(c) for c in chunks]
    rows = [{
        "owner_id": owner, "resume_id": resume_id,
        "h1": (c.h1 or None) and c.h1[:_MAX_HEADING], "h2": (c.h2 or None) and c.h2[:_MAX_HEADING],
        "h3": (c.h3 or None) and c.h3[:_MAX_HEADING],
        "text": t, "dense": e.dense, "sparse": e.sparse,
    } for c, t, e in zip(chunks, texts, embedder.embed(texts))]
    if rows:
        milvus.insert(collection, rows)
    return len(rows)


def delete_resume_chunks(milvus: MilvusClient, owner: str, resume_ids: list[str],
                         collection: str = RESUME_COLLECTION) -> None:
    if resume_ids:
        milvus.delete(collection, filter="owner_id == {owner} and resume_id in {ids}",
                      filter_params={"owner": owner, "ids": resume_ids})


def search_resume(embedder: Embedder, milvus: MilvusClient, owner: str, resume_id: str, query: str,
                  weights: tuple[float, float], k: int, collection: str = RESUME_COLLECTION) -> list[SearchHit]:
    [q] = embedder.embed([query])
    return hybrid_search(milvus, collection, q, weights, limit=k, output_fields=["h2", "h3", "text"],
                         filter="owner_id == {owner} and resume_id == {rid}",
                         filter_params={"owner": owner, "rid": resume_id})


async def process_resume(resume_id: str, owner: str, filename: str, content: bytes, *,
                         embedder: Embedder, milvus: MilvusClient, storage: FileStore,
                         parser: MinerUClient | None = None) -> None:
    """Background task. Never raises: failures end up in resumes.status / resumes.error."""
    parser = parser or MinerUClient()
    started = time.perf_counter()
    inserted = False
    try:
        result = await parser.parse(filename, content)
        logger.info("Resume %s parsed by MinerU %s in %.1fs", resume_id, result.endpoint, result.seconds)
        chunks = chunk_resume(result.markdown)
        if not chunks:
            raise MinerUError("no text could be extracted from the resume")
        stage_started = time.perf_counter()
        n = await asyncio.to_thread(index_resume_chunks, embedder, milvus, owner, resume_id, chunks)
        inserted = True
        logger.info("Resume %s: %d Chunks embedded and inserted in %dms", resume_id, n, elapsed_ms(stage_started))
        async with AsyncSessionLocal() as db:
            old = await activate_resume(db, resume_id, result.markdown, n, f"mineru-{result.endpoint}")
        logger.info("Resume %s is now the Active Resume, replacing %d Resume%s, after %dms", resume_id,
                    len(old), "" if len(old) == 1 else "s", elapsed_ms(started))
    except Exception as e:
        msg = str(e) if isinstance(e, MinerUError) else "processing failed, please try again"
        logger.exception("Resume %s failed after %dms", resume_id, elapsed_ms(started))
        if inserted:
            await asyncio.to_thread(delete_resume_chunks, milvus, owner, [resume_id])
        async with AsyncSessionLocal() as db:
            file_key = await mark_resume_failed(db, resume_id, msg)
        if file_key:
            try:
                await asyncio.to_thread(storage.delete, file_key)
            except Exception:
                logger.exception("Could not delete the Resume File of failed Resume %s", resume_id)
        return
    await cleanup_resumes(old_resumes=old, owner=owner, milvus=milvus, storage=storage)


async def cleanup_resumes(old_resumes: list[ResumeRef], owner: str, milvus: MilvusClient,
                          storage: FileStore) -> None:
    """Delete replaced Resumes everywhere. A failure here leaves orphans but never
    touches the new Active Resume, so it is logged rather than surfaced."""
    if not old_resumes:
        return
    ids = [r.id for r in old_resumes]
    try:
        await asyncio.to_thread(delete_resume_chunks, milvus, owner, ids)
        for r in old_resumes:
            if r.file_key:
                await asyncio.to_thread(storage.delete, r.file_key)
        async with AsyncSessionLocal() as db:
            await delete_resume_rows(db, ids)
        logger.info("Removed %d replaced Resume%s: %s", len(ids), "" if len(ids) == 1 else "s", ids)
    except Exception:
        logger.exception("Cleanup of replaced Resumes %s failed", ids)
