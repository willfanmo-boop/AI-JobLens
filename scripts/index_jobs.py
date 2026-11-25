"""Index pending Job Postings into Milvus from the command line.

    uv run python -m scripts.index_jobs                 # index pending jobs
    uv run python -m scripts.index_jobs --retry-failed  # also retry failed ones
    uv run python -m scripts.index_jobs --expire        # then drop Expired Job Postings
"""
import argparse
import asyncio
import logging

from dotenv import load_dotenv

from core.embedding import load_embedder_from_env
from core.rag.job_indexer import delete_expired_jobs, index_pending_jobs
from core.vectorstore.milvus import ensure_collections, get_client
from db.crud import reset_jobs_to_pending
from db.session import AsyncSessionLocal, engine

load_dotenv(".env")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
for noisy in ("httpx", "openai", "httpcore"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


async def main(retry_failed: bool, expire: bool) -> None:
    milvus = get_client()
    ensure_collections(milvus)
    if retry_failed:
        async with AsyncSessionLocal() as db:
            print("reset to pending:", await reset_jobs_to_pending(db))
    embedder = load_embedder_from_env()
    report = await index_pending_jobs(embedder, milvus)
    print("report:", report)
    if expire:
        print("expired removed:", delete_expired_jobs(milvus))
    print("job_postings rows:", milvus.query("job_postings", filter="", output_fields=["count(*)"]))
    await engine.dispose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--expire", action="store_true")
    a = ap.parse_args()
    asyncio.run(main(a.retry_failed, a.expire))
