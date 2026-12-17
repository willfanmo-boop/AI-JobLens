"""Phase 3 acceptance check: a scripted conversation through the real chat graph.

Real classifier + answer LLM (OpenAI), BGE-M3, Milvus and MySQL. A Synthetic Resume is
indexed under a throwaway anonymous owner for the resume turns and removed afterwards.
Each turn prints the resolved intent / search_query / filters / target_role and checks them;
the Toronto -> Vancouver -> remote follow-ups check that query, filters and Target Role carry over,
the "which of these match my resume?" follow-up checks they carry into Resume Match, "any role is
fine" drops the Target Role, a new search starts with neither, and the Target Role turns check that
Resume Match pools on the role and still ranks by the resume. A compound turn checks the message
splits into one Task per part (ADR 0005), and "the second one" checks a positional reference
resolves to the second Shown Job Posting of that compound reply, keeping its Task's filters.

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


class SecondShownTitle:
    """search_query check: contains the title of the second Shown Job Posting of the previous reply."""


# a Task: (intent, search_query check, expected filters, Target Role check)
# a turn: (message, Task) for a single-Task message, or (message, [Task, ...]) for a compound one
TURNS = [
    # first, so no earlier search's Job Filters can carry into it
    ("Show me data engineering jobs that match my resume, remote only", "resume_match", None,
     {"is_remote": True}, _has("data")),
    # Job Search extracts the Target Role too, only so that it carries over
    ("Find me data engineer jobs in Toronto", "job_search", _has("data engineer", "toronto"),
     {"location": "Toronto"}, _has("data engineer")),
    ("What about Vancouver?", "job_search", _has("data engineer", "vancouver"), {"location": "Vancouver"},
     _has("data engineer")),
    ("Any remote ones?", "job_search", _has("data engineer", "vancouver", "remote"),
     {"location": "Vancouver", "is_remote": True}, _has("data engineer")),
    # a Job Search's Target Role and Job Filters carry over into a Resume Match follow-up
    ("Which of these match my resume?", "resume_match", None,
     {"location": "Vancouver", "is_remote": True}, _has("data engineer")),
    ("Any role is fine", "resume_match", None, {"location": "Vancouver", "is_remote": True}, None),
    # a new, unrelated search starts with no Job Filters and no Target Role
    ("New search: find jobs anywhere that match my resume", "resume_match", None, {}, None),
    ("Which of those are senior roles in Toronto?", "resume_match", None,
     {"location": "Toronto", "level": "senior"}, None),
    ("What was my most recent job?", "resume_lookup", None, {}, None),
    ("What are the most common skills in data engineer postings?", "market_analysis",
     _has("skills", "data engineer"), {}, None),
    # a compound message: one Task per part, each with only its own Job Filters
    ("What was my most recent job, and are there backend jobs in Toronto?",
     [("resume_lookup", None, {}, None), ("job_search", _has("backend", "toronto"), {"location": "Toronto"},
                                          _has("backend"))]),
    # the second Shown Job Posting of that reply (the Resume Lookup showed none)
    ("Tell me more about the second one", "job_search", SecondShownTitle, {"location": "Toronto"}, _has("backend")),
]


def _tasks(turn) -> tuple[str, list[tuple]]:
    message, *rest = turn
    return message, rest[0] if isinstance(rest[0], list) else [tuple(rest)]


def _check_task(r: dict, expected: tuple, prev_shown: list[dict]) -> list[str]:
    intent, query_ok, filters, role_ok = expected
    problems = []
    if r["intent"] != intent:
        problems.append(f"intent {r['intent']} != {intent}")
    if query_ok is SecondShownTitle:
        title = prev_shown[1]["title"] if len(prev_shown) > 1 else None
        if not title or title.lower() not in r["search_query"].lower():
            problems.append(f"search_query does not name the second shown posting {title!r}")
    elif query_ok and not query_ok(r["search_query"]):
        problems.append("search_query not completed as expected")
    if r["filters"] != filters:
        problems.append(f"filters {r['filters']} != {filters}")
    role = r.get("target_role")
    if (role_ok is None and role is not None) or (role_ok is not None and not (role and role_ok(role))):
        problems.append(f"target_role {role!r} not as expected")
    return problems


class RecordingRetriever(MilvusRetriever):
    """Records the job-search queries, to check Resume Match used the resume itself."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.job_queries: list[str] = []

    async def search_jobs(self, query, filters, settings, job_ids=None):
        self.job_queries.append(query)
        return await super().search_jobs(query, filters, settings, job_ids)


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

    failures, history, prev_shown = 0, [], []
    try:
        for turn in TURNS:
            message, expected = _tasks(turn)
            history.append(HumanMessage(content=message))
            n_queries = len(retriever.job_queries)
            out = await graph.ainvoke({"messages": history[-10:]}, context=ctx)
            answer = out["messages"][-1]
            history.append(answer)
            record = answer.additional_kwargs["retrieval"]
            tasks = record["tasks"]

            problems = [] if len(tasks) == len(expected) else [f"{len(tasks)} tasks, expected {len(expected)}"]
            for r, e in zip(tasks, expected):
                problems += _check_task(r, e, prev_shown)
            if len(expected) == 1 and expected[0][0] == "resume_match" and tasks:
                role = tasks[0].get("target_role")
                q = retriever.job_queries[n_queries:]
                # with a Target Role, the pool step queries the role text first
                if role and (len(q) != 2 or q[0] != role):
                    problems.append("resume_match with a Target Role did not pool on the role first")
                # the ranking query is the whole resume (minus contact/name), never the question
                ranking_query = q[-1] if q else ""
                if (not q or message in ranking_query or "Backend Engineer" not in ranking_query
                        or "Jordan Smith" in ranking_query):
                    problems.append("resume_match did not query with the resume")
            failures += bool(problems)
            # positional references mean the most recent reply that showed postings
            prev_shown = record.get("shown_jobs") or prev_shown

            print(f"\nUSER: {message}")
            for r in tasks:
                print(f"  intent={r['intent']}  search_query={r['search_query']!r}  filters={r['filters']}"
                      f"  target_role={r.get('target_role')!r}")
            print(f"  jobs={len(record['job_ids'])}  {'FAIL: ' + '; '.join(problems) if problems else 'ok'}")
            print("  ASSISTANT: " + answer.content[:400].replace("\n", "\n             "))
    finally:
        await asyncio.to_thread(delete_resume_chunks, milvus, owner, [resume_id])
        milvus.close()

    print(f"\n{len(TURNS) - failures}/{len(TURNS)} turns as expected")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
