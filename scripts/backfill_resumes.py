"""Phase 2 one-off: index pre-Phase-2 Active Resumes into Milvus resume_chunks.

Their Markdown (from the old LLM preprocessing) is in resumes.content, so they are
chunked and embedded again, not re-parsed with MinerU. Skips resumes that already
have Chunks in Milvus. Run after scripts/migrate_phase2.py.

    uv run python -m scripts.backfill_resumes
"""
import asyncio

from sqlalchemy import select

from api.deps import Identity
from core.embedding import load_embedder_from_env
from core.ingest.resume_markdown import chunk_resume
from core.rag.resume_indexer import index_resume_chunks, owner_id
from core.vectorstore.milvus import RESUME_COLLECTION, ensure_collections, get_client
from db.models import Resume
from db.session import AsyncSessionLocal, engine


async def main() -> None:
    milvus = get_client()
    ensure_collections(milvus)
    embedder = None
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(select(Resume).where(Resume.is_active.is_(True)))).scalars().all()
        for r in rows:
            owner = owner_id(Identity(user_id=r.user_id, anon_id=r.anon_id))
            have = milvus.query(RESUME_COLLECTION, filter="owner_id == {o} and resume_id == {r}",
                                filter_params={"o": owner, "r": r.id}, output_fields=["chunk_id"], limit=1)
            if have or not r.content:
                print(f"skip {r.id} ({'already indexed' if have else 'no content'})")
                continue
            embedder = embedder or load_embedder_from_env()
            n = index_resume_chunks(embedder, milvus, owner, r.id, chunk_resume(r.content))
            r.chunks = n
            print(f"indexed {r.id} ({owner}, {r.name}): {n} chunks")
        await db.commit()
    await engine.dispose()
    milvus.close()


if __name__ == "__main__":
    asyncio.run(main())
