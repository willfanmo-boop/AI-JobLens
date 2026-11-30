"""The chat assistant as an explicit intent-routed StateGraph (ADR 0001).

START -> classify_intent -+-> resume_lookup   -+
                          +-> job_search      -+
                          +-> resume_match    -+-> generate -> END
                          +-> market_analysis -+

The LLM only classifies and writes the final answer; which retrieval runs, and with
what query, is fixed per Intent. Resume Match always uses the Active Resume itself as
the query. Dependencies (classifier, answer LLM, market statistics) are injected so the
graph can be compiled once at startup; per-request ones come in ChatContext.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import date
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from core.graph.filters import JobFilters
from core.graph.state import ChatContext, ChatState, IntentDecision, JobHit
from core.ingest.resume_markdown import resume_match_query
from core.retrieval_config import RetrievalSettings, load_retrieval_config

# messages of the conversation the answer model sees
ANSWER_HISTORY = 10

NO_RESUME = ("I can't find a resume for you yet. Please upload your resume on the Resume tab first, "
             "and I'll be able to answer questions about your background and match you to jobs.")
RESUME_PROCESSING = ("Your resume is still processing. Please try again in a minute, once the Resume "
                     "tab shows it as ready.")

SYSTEM_PROMPT = (
    "You are a professional AI Career Assistant helping users with job postings, their resume and "
    "the job market.\n"
    "Answer the latest user message using ONLY the retrieved context given for it below. "
    "Never invent job postings, companies, numbers or resume details that are not in the context. "
    "If the context does not answer the question, say so.\n"
    "When recommending a job posting, give its title, company, location and URL."
)

_INTENT_GUIDE = {
    "job_search": "Job postings retrieved for the user's request, best match first.",
    "resume_match": ("Job postings retrieved using the user's resume as the query, best match first. "
                     "Explain briefly why each fits their background."),
    "resume_lookup": (f"Snippets from the user's resume, in the order they appear in it. "
                      "Today is {today}; 'Present' means ongoing."),
    "market_analysis": ("Job market statistics computed from the job postings database. Quote the numbers "
                        "exactly and state the scope (how many postings, whether expired ones are included)."),
}


class Classifier(Protocol):
    async def __call__(self, messages: Sequence[BaseMessage]) -> IntentDecision: ...


class AnswerModel(Protocol):
    async def ainvoke(self, messages: list[BaseMessage]) -> BaseMessage: ...


MarketFn = Callable[[str], Awaitable[str]]


def render_jobs(hits: list[JobHit]) -> str:
    if not hits:
        return "No matching job postings found."
    return "\n\n".join(
        f"[{i}] {h.title} | {h.company or 'unknown company'} | {h.location or 'location n/a'}"
        f" | remote: {h.is_remote} | level: {h.level or 'n/a'} | job_id: {h.job_id}\n"
        f"URL: {h.url or 'n/a'}\n{h.text}"
        for i, h in enumerate(hits, 1))


def _no_resume_reply(ctx: ChatContext) -> dict | None:
    if ctx.resume is not None:
        return None
    return {"reply": RESUME_PROCESSING if ctx.resume_processing else NO_RESUME,
            "results": "", "last_job_ids": []}


def build_chat_graph(*, classify: Classifier, llm: AnswerModel, market: MarketFn,
                     config: dict[str, RetrievalSettings] | None = None):
    cfg = config or load_retrieval_config()

    async def classify_intent(state: ChatState) -> dict:
        d = await classify(state["messages"])
        # a Target Role restricts Job Postings, so it means nothing for the other Intents (ADR 0004);
        # only Resume Match retrieval uses it, Job Search keeps it just to record it
        target_role = d.target_role if d.intent in ("job_search", "resume_match") else None
        return {"intent": d.intent, "search_query": d.search_query, "filters": d.filters,
                "target_role": target_role, "reply": None, "results": "", "last_job_ids": []}

    async def _jobs(query: str, filters: JobFilters, settings: RetrievalSettings, ctx: ChatContext,
                    job_ids: list[str] | None = None) -> dict:
        hits = await ctx.retriever.search_jobs(query, filters, settings, job_ids=job_ids)
        return {"results": render_jobs(hits), "last_job_ids": [h.job_id for h in hits]}

    async def job_search(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
        return await _jobs(state["search_query"], state["filters"], cfg["job_search"], runtime.context)

    async def resume_match(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
        ctx = runtime.context
        if (early := _no_resume_reply(ctx)) is not None:
            return early
        settings = cfg["resume_match"]
        query = resume_match_query(ctx.resume.content)
        if not (target_role := state.get("target_role")):
            return await _jobs(query, state["filters"], settings, ctx)
        # Target Role: a Job Search style search on the role text picks a candidate pool of N
        # postings, then the Resume ranks only inside it; the role never enters the Resume query
        pool_settings = replace(cfg["job_search"], k=settings.pool_size, pool_size=None)
        pool = await ctx.retriever.search_jobs(target_role, state["filters"], pool_settings)
        if not pool:
            return {"results": render_jobs([]), "last_job_ids": []}
        out = await _jobs(query, state["filters"], settings, ctx, job_ids=[h.job_id for h in pool])
        if 0 < (n := len(out["last_job_ids"])) < settings.k:
            # never relax the Target Role to fill the list; say why it is short instead
            out["results"] = (f"Only these {n} job postings satisfy the Target Role and Job Filters; "
                              f"say so, and do not suggest other roles.\n\n{out['results']}")
        return out

    async def resume_lookup(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
        ctx = runtime.context
        if (early := _no_resume_reply(ctx)) is not None:
            return early
        snippets = await ctx.retriever.search_resume(state["search_query"], cfg["resume_lookup"])
        text = "\n\n".join(f"[section: {s.section or 'n/a'} | entry: {s.entry or 'n/a'}]\n{s.text}"
                           for s in snippets)
        return {"results": text or "No matching snippets in the resume."}

    async def market_analysis(state: ChatState) -> dict:
        return {"results": await market(state["search_query"])}

    async def generate(state: ChatState) -> dict:
        resolved = {"intent": state["intent"], "search_query": state["search_query"],
                    "filters": state["filters"].model_dump(exclude_none=True),
                    "target_role": state.get("target_role"),
                    "job_ids": state.get("last_job_ids", [])}
        if state.get("reply"):
            content = state["reply"]
        else:
            guide = _INTENT_GUIDE[state["intent"]].format(today=f"{date.today():%Y-%m-%d}")
            filters = resolved["filters"]
            # only Resume Match retrieval applies the Target Role; Job Search just records it
            applied_role = resolved["target_role"] if state["intent"] == "resume_match" else None
            context = (f"Retrieved context for the latest user message.\n{guide}\n"
                       + (f"Target Role applied: {applied_role}\n" if applied_role else "")
                       + (f"Job filters applied: {filters}\n" if filters else "")
                       + f"\n{state['results']}")
            messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"][-ANSWER_HISTORY:],
                        SystemMessage(content=context)]
            content = (await llm.ainvoke(messages)).content
        return {"messages": [AIMessage(content=content, additional_kwargs={"retrieval": resolved})]}

    g = StateGraph(ChatState, context_schema=ChatContext)
    g.add_node("classify_intent", classify_intent)
    for name, node in (("job_search", job_search), ("resume_match", resume_match),
                       ("resume_lookup", resume_lookup), ("market_analysis", market_analysis)):
        g.add_node(name, node)
        g.add_edge(name, "generate")
    g.add_node("generate", generate)
    g.add_edge(START, "classify_intent")
    g.add_conditional_edges("classify_intent", lambda s: s["intent"],
                            ["job_search", "resume_match", "resume_lookup", "market_analysis"])
    g.add_edge("generate", END)
    return g.compile()
