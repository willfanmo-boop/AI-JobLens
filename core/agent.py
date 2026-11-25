"""Chat agent (transitional, until the Phase 3 LangGraph StateGraph).

Tool choice is still a ReAct agent. The tools themselves already use the new stack:
  job_retriever        hybrid search over Milvus job_postings (BGE-M3 dense + sparse, WeightedRanker)
  resume_retriever     hybrid search over the user's Active Resume in Milvus resume_chunks
  pandas_job_retriever fixed Market Analysis statistics (core/market)
Weights and k come from config/retrieval.yaml.
"""
import asyncio
import logging
import time
from datetime import date

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pymilvus import MilvusClient
from sqlalchemy import select

from core.embedding import Embedder
from core.market.planner import answer_market_question
from core.rag.job_indexer import EXPIRY_DAYS
from core.rag.resume_indexer import search_resume
from core.retrieval_config import load_retrieval_config
from core.vectorstore.milvus import JOB_COLLECTION, hybrid_search
from db.models import Job
from db.session import AsyncSessionLocal

load_dotenv()

logger = logging.getLogger(__name__)

chat_model = ChatOpenAI(model="gpt-4o-mini")
MAX_K = 10


@tool
async def pandas_job_retriever(query: str) -> str:
    """
    Use for statistical, analytical, or quantitative queries about the overall job market.
    E.g., counting jobs, most common skills, share of jobs needing a skill, jobs per city,
    posting trends, or salary ranges.
    query: The analytical question, in the user's words.
    """
    try:
        return await answer_market_question(query)
    except Exception as e:
        logger.exception("market analysis failed")
        return f"Error computing job market statistics: {e}"


SYSTEM_PROMPT = SystemMessage(content=(
    "You are a professional AI Career Assistant. Your goal is to help users analyze the job market, "
    "match candidates to roles, and answer career-related questions accurately.\n\n"
    "You have access to three distinct tools. Route questions to the correct tool:\n"
    "1. `resume_retriever`: Use ONLY to look up the user's personal background, skills, and work experience.\n"
    "2. `job_retriever`: Use ONLY when searching for specific job postings, or finding jobs that "
    "match a resume. Use `k_results` to control how many results to fetch.\n"
    "3. `pandas_job_retriever`: Use ONLY for statistical or quantitative queries about the overall job market "
    "(e.g., 'How many remote jobs are there?', 'What are the most common skills?', 'What is the salary range?').\n\n"
    "Routing rules:\n"
    "- Skills / trends / market questions → use `pandas_job_retriever` AND `job_retriever` together.\n"
    "- 'Find me jobs' → `job_retriever` with the user's request as the query.\n"
    "- 'What matches my resume' → first `resume_retriever` to read the resume, then `job_retriever` with a "
    "query built from the user's skills and experience.\n"
    "- Anything about the user's own experience → `resume_retriever`.\n\n"
    "- **IMPORTANT (Resume Missing)**: If the user asks for personalized job recommendations or questions about their resume, "
    "and `resume_retriever` returns empty/no information, do NOT make up any background. Politely inform the user that you cannot find their resume, "
    "and kindly suggest that they upload their resume on the Resume tab first so you can provide tailored suggestions.\n"
    "- Never fabricate job listings. When recommending a posting, include its URL."
))


async def _job_urls(job_ids: list[int]) -> dict[int, str]:
    if not job_ids:
        return {}
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(select(Job.id, Job.job_url).where(Job.id.in_(job_ids)))).all()
    return {i: u for i, u in rows}


def build_agent(embedder: Embedder, milvus: MilvusClient, owner: str, active_resume_id: str | None):
    """owner: the Identity's Milvus owner_id; active_resume_id: None if the Identity has no
    ready resume (a processing upload is not readable until it becomes active)."""
    cfg = load_retrieval_config()

    @tool
    async def job_retriever(query: str, k_results: int = cfg["job_search"].k) -> str:
        """
        Search job postings that match a request or a candidate profile.
        query: what the user is looking for (role, skills, domain, seniority), in plain words.
        k_results: Number of jobs to retrieve. Increase if user asks for more options.
        """
        k = max(1, min(int(k_results), MAX_K))
        [q] = await asyncio.to_thread(embedder.embed, [query])
        cutoff = int(time.time()) - EXPIRY_DAYS * 86400
        s = cfg["job_search"]
        hits = await asyncio.to_thread(
            hybrid_search, milvus, JOB_COLLECTION, q, s.weights, k,
            ["title", "company", "location", "is_remote", "level", "text"],
            "posted_at >= {cutoff}", {"cutoff": cutoff})
        if not hits:
            return "No matching job postings found."
        urls = await _job_urls([int(h.id) for h in hits])
        out = []
        for h in hits:
            f = h.fields
            meta = {"job_id": h.id, "title": f.get("title"), "company": f.get("company"),
                    "location": f.get("location"), "remote": f.get("is_remote"), "level": f.get("level"),
                    "url": urls.get(int(h.id))}
            out.append(f"Source: {meta}\nContent: {f.get('text')}")
        return "\n\n".join(out)

    @tool
    async def resume_retriever(query: str, k_results: int = cfg["resume_lookup"].k) -> str:
        """
        Look up the user's personal background, skills, and work experience from their resume.
        k_results: Number of resume snippets to retrieve.
        """
        # only the current Identity's Active Resume; never use it for market-wide statistics
        if not active_resume_id:
            return ""  # the system prompt tells the model to ask for an upload
        k = max(1, min(int(k_results), MAX_K))
        s = cfg["resume_lookup"]
        hits = await asyncio.to_thread(search_resume, embedder, milvus, owner, active_resume_id, query,
                                       s.weights, k)
        # Back in resume order (chunk_id is auto-increment in insertion = document order):
        # resumes are usually reverse-chronological, and in score order the LLM tends to
        # treat the first snippet as the most recent one.
        hits.sort(key=lambda h: int(h.id))
        header = (f"Snippets from the user's resume, in the order they appear in it. "
                  f"Today is {date.today():%Y-%m-%d}; 'Present' means ongoing.\n\n")
        return header + "\n\n".join(
            f"Source: {{'section': {h.fields.get('h2')!r}, 'entry': {h.fields.get('h3')!r}}}\n"
            f"Content: {h.fields.get('text')}" for h in hits)

    return create_agent(
        model=chat_model,
        tools=[resume_retriever, job_retriever, pandas_job_retriever],
        system_prompt=SYSTEM_PROMPT,
    )
