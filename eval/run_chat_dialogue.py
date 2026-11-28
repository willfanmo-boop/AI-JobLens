"""Phase 3 acceptance check: a scripted conversation through the real chat graph.

Real classifier + answer LLM (OpenAI), BGE-M3, Milvus and MySQL. A Synthetic Resume is
indexed under a throwaway anonymous owner for the resume turns and removed afterwards.
Each turn prints the resolved intent / search_query / filters and checks them; the
Toronto -> Vancouver -> remote follow-ups check that query and filters carry over.

    uv run python -m eval.run_chat_dialogue
"""
from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage

from core.embedding import load_embedder_from_env
from core.graph import build_default_chat_graph
from core.graph.retrieval import MilvusRetriever
from core.graph.state import ActiveResume, ChatContext
from core.ingest.resume_markdown import chunk_resume
from core.rag.resume_indexer import delete_resume_chunks, index_resume_chunks
from core.vectorstore.milvus import ensure_collections, get_client

RESUME = Path(__file__).parent / "data" / "resumes" / "backend.mineru.md"


def _has(*words):
    return lambda q: all(w.lower() in q.lower() for w in words)


# (message, intent, search_query check, expected filters)
TURNS = [
    ("Find me data engineer jobs in Toronto", "job_search", _has("data engineer", "toronto"),
     {"location": "Toronto"}),
    ("What about Vancouver?", "job_search", _has("data engineer", "vancouver"), {"location": "Vancouver"}),
    ("Any remote ones?", "job_search", _has("data engineer", "vancouver", "remote"),
     {"location": "Vancouver", "is_remote": True}),
    ("Find jobs that match my resume", "resume_match", None, {}),
    ("Which of those are senior roles in Toronto?", "resume_match", None, {"location": "Toronto", "level": "senior"}),
    ("What was my most recent job?", "resume_lookup", None, {}),
    ("What are the most common skills in data engineer postings?", "market_analysis",
     _has("skills", "data engineer"), {}),
]


class RecordingRetriever(MilvusRetriever):
    """Records the job-search queries, to check Resume Match used the resume itself."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.job_queries: list[str] = []

    async def search_jobs(self, query, filters, settings):
        self.job_queries.append(query)
        return await super().search_jobs(query, filters, settings)


async def main() -> int:
    milvus = get_client()
    ensure_collections(milvus)
    embedder = await asyncio.to_thread(load_embedder_from_env)
    graph = build_default_chat_graph()

    md = RESUME.read_text()
    owner, resume_id = f"a:dialogue-{uuid.uuid4().hex[:8]}", str(uuid.uuid4())
    await asyncio.to_thread(index_resume_chunks, embedder, milvus, owner, resume_id, chunk_resume(md))
    retriever = RecordingRetriever(embedder, milvus, owner, resume_id)
    ctx = ChatContext(retriever=retriever, resume=ActiveResume(id=resume_id, content=md))

    failures, history = 0, []
    try:
        for message, intent, query_ok, filters in TURNS:
            history.append(HumanMessage(content=message))
            n_queries = len(retriever.job_queries)
            out = await graph.ainvoke({"messages": history[-10:]}, context=ctx)
            answer = out["messages"][-1]
            history.append(answer)
            r = answer.additional_kwargs["retrieval"]

            problems = []
            if r["intent"] != intent:
                problems.append(f"intent {r['intent']} != {intent}")
            if query_ok and not query_ok(r["search_query"]):
                problems.append("search_query not completed as expected")
            if r["filters"] != filters:
                problems.append(f"filters {r['filters']} != {filters}")
            if intent == "resume_match":
                q = retriever.job_queries[n_queries:]
                # the whole resume (minus contact/name), never the question
                if not q or message in q[0] or "Backend Engineer" not in q[0] or "Jordan Smith" in q[0]:
                    problems.append("resume_match did not query with the resume")
            failures += bool(problems)

            print(f"\nUSER: {message}")
            print(f"  intent={r['intent']}  search_query={r['search_query']!r}  filters={r['filters']}"
                  f"  jobs={len(r['job_ids'])}")
            print(f"  {'FAIL: ' + '; '.join(problems) if problems else 'ok'}")
            print("  ASSISTANT: " + answer.content[:400].replace("\n", "\n             "))
    finally:
        await asyncio.to_thread(delete_resume_chunks, milvus, owner, [resume_id])
        milvus.close()

    print(f"\n{len(TURNS) - failures}/{len(TURNS)} turns as expected")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
