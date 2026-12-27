"""The chat assistant as an explicit intent-routed StateGraph (ADR 0001, ADR 0005).

START -> classify_intent -+-> resume_lookup   -+
                          +-> job_search      -+
                          +-> resume_match    -+-> generate -> END
                          +-> market_analysis -+

classify_intent splits the latest message into Tasks; one Send per Task fans out to that
Task's Intent node, so all Tasks retrieve in parallel, and generate answers every Task in
one reply: in batches of at most N Tasks, one answer call each, run in parallel and joined in
Task order. Tasks beyond the hard limit are not retrieved and become Unanswered Parts; a
dependent part whose text is the whole latest message is a classifier error (a message cannot
depend on itself) and is dropped with a warning. The
LLM only classifies and writes the final answer; which retrieval runs, and
with what query, is fixed per Intent. Resume Match always uses the Active Resume itself as
the query. Dependencies (classifier, answer LLM, market statistics) are injected so the
graph can be compiled once at startup; per-request ones come in ChatContext.

Each step logs at INFO (#25): the classification (Tasks, Intents, Target Roles, Unanswered
Parts), each Task's retrieval (filters, how many Job Postings or Resume Chunks, a Target Role
pool's size, or why it was answered without retrieval, and its duration) and the answer
(batches and duration, or fixed replies without an answer call). Task text is truncated at INFO
and full only at DEBUG, as are the Job Postings and market statistics found; Resume content is
never logged, so Resume Chunks and the Resume Match query appear only as counts.
"""
from __future__ import annotations

import asyncio
import logging
import time
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import date
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from core.graph.state import (
    ChatContext,
    ChatState,
    JobHit,
    MessageDecision,
    Task,
    TaskInput,
    TaskResult,
    UnansweredPart,
)
from core.ingest.resume_markdown import resume_match_query
from core.logging_config import elapsed_ms, truncate
from core.retrieval_config import AnswerSettings, RetrievalSettings, load_answer_config, load_retrieval_config

logger = logging.getLogger(__name__)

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
    "When the context is split into parts, answer every part, in order, each in its own short section, "
    "and keep the job posting numbers [n] as given. "
    "Never invent job postings, companies, numbers or resume details that are not in the context. "
    "If the context does not answer the question, say so.\n"
    "When recommending a job posting, give its title, company, location and URL."
)

_INTENT_GUIDE = {
    "job_search": "Job postings retrieved for the user's request, best match first.",
    "resume_match": ("Job postings retrieved using the user's resume as the query, best match first. "
                     "Explain briefly why each fits their background."),
    "resume_lookup": ("Snippets from the user's resume, in the order they appear in it. "
                      "Today is {today}; 'Present' means ongoing."),
    "market_analysis": ("Job market statistics computed from the job postings database. Quote the numbers "
                        "exactly and state the scope (how many postings, whether expired ones are included)."),
}


class Classifier(Protocol):
    async def __call__(self, messages: Sequence[BaseMessage]) -> MessageDecision: ...


class AnswerModel(Protocol):
    async def ainvoke(self, messages: list[BaseMessage]) -> BaseMessage: ...


MarketFn = Callable[[str], Awaitable[str]]

# 这边的输入是: 一个包含工作信息的列表,比如
#   [JobHit(job_id="123", title="Software Engineer", company="ABC Corp", location="New York",
#           is_remote=False, level="Mid", url="http://example.com/job/123", text="Job description here.")]
# 输出是 一个字符串,表示这些工作的市场分析结果,比如
#   "There are 10 job postings for Software Engineer in New York, with an average salary of $100,000."
def render_jobs(hits: list[JobHit], start: int = 1) -> str:
    """Job Postings numbered from `start`, so numbering can continue across Tasks."""
    if not hits:
        return "No matching job postings found."
    return "\n\n".join(
        f"[{i}] {h.title} | {h.company or 'unknown company'} | {h.location or 'location n/a'}"
        f" | remote: {h.is_remote} | level: {h.level or 'n/a'} | job_id: {h.job_id}\n"
        f"URL: {h.url or 'n/a'}\n{h.text}"
        for i, h in enumerate(hits, start))

# 这边的输入是一个 TaskResult 对象,包含了任务的结果信息,比如 job postings 或 resume snippets. 
# 输出是一个字符串,表示该任务的检索上下文,用于回答模型生成答案. 比如
#   "Retrieved context for the latest user message: [1] Software Engineer | ABC Corp | New York | remote: False |
#    level: Mid | job_id: 123\nURL: http://example.com/job/123\nJob description here."
def render_result(result: TaskResult, start: int = 1) -> str:
    """One Task's retrieved context for the answer model; its Job Postings are numbered from `start`."""
    if result.jobs is not None:
        text = render_jobs(result.jobs, start)
        if result.target_role_shortfall:
            text = (f"Only these {len(result.jobs)} job postings satisfy the Target Role and Job Filters; "
                    f"say so, and do not suggest other roles.\n\n{text}")
        return text
    if result.snippets is not None:
        return "\n\n".join(f"[section: {s.section or 'n/a'} | entry: {s.entry or 'n/a'}]\n{s.text}"
                             for s in result.snippets) or "No matching snippets in the resume."
    return result.market or ""


def _no_resume_reply(task: Task, ctx: ChatContext) -> TaskResult | None:
    if ctx.resume is not None:
        return None
    return TaskResult(task=task, reply=RESUME_PROCESSING if ctx.resume_processing else NO_RESUME)


RetrievalFn = Callable[[Task, ChatContext], Awaitable[TaskResult]]


def _resolved_task(task: Task) -> dict:
    """How one Task was resolved, as the turn record and the classifier transcript show it."""
    return {"intent": task.intent, "search_query": task.search_query,
            "filters": task.filters.model_dump(exclude_none=True), "target_role": task.target_role}


def _section(result: TaskResult, start: int) -> str:
    """One Task's part of the answer context; its Job Postings are numbered from `start`."""
    task = result.task
    if result.reply:
        return f"No context was retrieved for this part. Tell the user exactly this:\n{result.reply}"
    guide = _INTENT_GUIDE[task.intent].format(today=f"{date.today():%Y-%m-%d}")
    filters = task.filters.model_dump(exclude_none=True)
    # only Resume Match retrieval applies the Target Role; Job Search just records it
    applied_role = task.target_role if task.intent == "resume_match" else None
    return (f"{guide}\n"
            + (f"Target Role applied: {applied_role}\n" if applied_role else "")
            + (f"Job filters applied: {filters}\n" if filters else "")
            + f"\n{render_result(result, start)}")


def _normalised(text: str) -> str:
    """Text compared without case, whitespace or punctuation (ASCII or full-width)."""
    return "".join(c for c in text.casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def _dependent_parts(decision: MessageDecision, latest: str) -> list[UnansweredPart]:
    """The classifier's dependent Unanswered Parts, minus any that is the whole latest message: an
    Unanswered Part depends on another Task of the same message, so the whole message cannot be one."""
    parts = []
    for u in decision.unanswered:
        if _normalised(u.text) == _normalised(latest):
            logger.warning("dropped a dependent Unanswered Part that is the whole message: %r", u.text)
        else:
            parts.append(UnansweredPart(text=u.text, reason="dependent"))
    return parts


def _unanswered_section(unanswered: Sequence[UnansweredPart]) -> str:
    parts = "\n".join(f"- {u.text}" for u in unanswered)
    return ("=== Unanswered Parts ===\n"
            "These parts of the message were not answered. After the answer, name each of them and ask the "
            f"user to send it on its own, separately, so it can be answered.\n{parts}")


def _batch_note(batch: int, batches: int, first_part: int, last_part: int) -> str:
    """Tells one answer batch where its piece sits in a reply written by several parallel calls (ADR 0005)."""
    note = (f"This reply is written in {batches} pieces, by separate writers, joined in order; "
            f"you write piece {batch}, Parts {first_part} to {last_part}. ")
    if batch == 1:
        note += "This is the start of the reply: write its opening."
    else:
        note += ("It continues a reply that is already under way: do not greet the user or write an "
                 f"opening, and begin directly with Part {first_part}.")
    if batch < batches:
        note += " Later parts follow in the next piece, so do not write a closing or a summary."
    return note


def answer_context(results: list[TaskResult], unanswered: Sequence[UnansweredPart] = (), *,
                   first_part: int = 1, total_parts: int | None = None, start: int = 1,
                   batch: int = 1, batches: int = 1) -> str:
    """One answer call's context: one section per Task, Job Postings numbered across sections from
    `start`, then the Unanswered Parts, if any, as the final section. With several batches, `results`
    are Parts `first_part`.. of `total_parts`, and a note says which piece of the reply this call writes."""
    total = total_parts if total_parts is not None else len(results)
    sections = []
    for i, result in enumerate(results, first_part):
        body = _section(result, start)
        start += len(result.jobs or [])
        sections.append(body if total == 1
                        else f"=== Part {i} of {total}: {result.task.search_query} ===\n{body}")
    if unanswered:
        sections.append(_unanswered_section(unanswered))
    head = "Retrieved context for the latest user message.\n"
    if batches > 1:
        head += _batch_note(batch, batches, first_part, first_part + len(results) - 1) + "\n\n"
    return head + "\n\n".join(sections)


def _counted(n: int, noun: str, plural: str | None = None) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {plural or noun + 's'}"


def _log_classification(tasks: list[Task], unanswered: list[UnansweredPart], started: float) -> None:
    """INFO: the Tasks, Intents, Target Roles and Unanswered Parts, text truncated; DEBUG: the full text."""
    logger.info("classified %s, %s in %dms", _counted(len(tasks), "Task"),
                _counted(len(unanswered), "Unanswered Part"), elapsed_ms(started))
    for i, t in enumerate(tasks, 1):
        role = f" target_role={t.target_role!r}" if t.target_role else ""
        logger.info("Task %d/%d %s: %r%s", i, len(tasks), t.intent, truncate(t.search_query), role)
        logger.debug("Task %d/%d search query in full: %r", i, len(tasks), t.search_query)
    for u in unanswered:
        logger.info("Unanswered Part (%s): %r", u.reason, truncate(u.text))
        logger.debug("Unanswered Part in full: %r", u.text)


_NOT_RETRIEVED = {NO_RESUME: "no Active Resume", RESUME_PROCESSING: "Resume still processing"}


def _log_retrieval(index: int, result: TaskResult, started: float) -> None:
    """INFO: what one Task's retrieval found (counts only, never Resume text), its filters and duration."""
    task = result.task
    task_label = f"Task {index + 1} {task.intent}"
    if result.reply:
        logger.info("%s not retrieved: %s", task_label, _NOT_RETRIEVED.get(result.reply, "fixed reply"))
        return
    if result.jobs is not None:
        retrieved = _counted(len(result.jobs), "Job Posting")
        logger.debug("%s Job Postings: %s", task_label, [(h.job_id, h.title) for h in result.jobs])
    elif result.snippets is not None:
        # Resume Chunks are Resume content: counted, never shown
        retrieved = _counted(len(result.snippets), "Resume Chunk")
    else:
        retrieved = f"market statistics ({len(result.market or '')} chars)"
        logger.debug("%s market statistics in full: %r", task_label, result.market)
    filters = task.filters.model_dump(exclude_none=True)
    logger.info("%s retrieved %s in %dms%s%s", task_label, retrieved, elapsed_ms(started),
                f", filters={filters}" if filters else "",
                ", Target Role shortfall" if result.target_role_shortfall else "")


def build_chat_graph(*, classify: Classifier, llm: AnswerModel, market: MarketFn,
                     config: dict[str, RetrievalSettings] | None = None, answer: AnswerSettings | None = None):
    cfg = config or load_retrieval_config()
    answer_cfg = answer or load_answer_config()

    async def classify_intent(state: ChatState) -> dict:
        started = time.perf_counter()
        decision = await classify(state["messages"])
        # a Target Role restricts Job Postings, so it means nothing for the other Intents (ADR 0004);
        # only Resume Match retrieval uses it, Job Search keeps it just to record it
        tasks = [Task(intent=d.intent, search_query=d.search_query, filters=d.filters,
                      target_role=d.target_role if d.intent in ("job_search", "resume_match") else None)
                 for d in decision.tasks]
        # Tasks beyond the hard limit are not retrieved; their Search Query is what the reply names
        kept, over = tasks[:answer_cfg.task_limit], tasks[answer_cfg.task_limit:]
        unanswered = (_dependent_parts(decision, str(state["messages"][-1].content))
                      + [UnansweredPart(text=t.search_query, reason="over_limit") for t in over])
        _log_classification(kept, unanswered, started)
        return {"tasks": kept, "unanswered": unanswered}

    async def job_search(task: Task, ctx: ChatContext) -> TaskResult:
        jobs = await ctx.retriever.search_jobs(task.search_query, task.filters, cfg["job_search"])
        return TaskResult(task=task, jobs=jobs)

    async def resume_match(task: Task, ctx: ChatContext) -> TaskResult:
        if (early := _no_resume_reply(task, ctx)) is not None:
            return early
        settings = cfg["resume_match"]
        query = resume_match_query(ctx.resume.content)
        if not task.target_role:
            return TaskResult(task=task, jobs=await ctx.retriever.search_jobs(query, task.filters, settings))
        # Target Role: a Job Search style search on the role text picks a candidate pool of N
        # postings, then the Resume ranks only inside it; the role never enters the Resume query
        pool_settings = replace(cfg["job_search"], k=settings.pool_size, pool_size=None)
        pool = await ctx.retriever.search_jobs(task.target_role, task.filters, pool_settings)
        logger.info("Target Role %r pool: %s", truncate(task.target_role), _counted(len(pool), "Job Posting"))
        if not pool:
            return TaskResult(task=task, jobs=[])
        jobs = await ctx.retriever.search_jobs(query, task.filters, settings, job_ids=[h.job_id for h in pool])
        # never relax the Target Role to fill the list; generate says why it is short instead
        return TaskResult(task=task, jobs=jobs, target_role_shortfall=0 < len(jobs) < settings.k)

    async def resume_lookup(task: Task, ctx: ChatContext) -> TaskResult:
        if (early := _no_resume_reply(task, ctx)) is not None:
            return early
        return TaskResult(task=task, snippets=await ctx.retriever.search_resume(task.search_query,
                                                                                cfg["resume_lookup"]))

    async def market_analysis(task: Task, ctx: ChatContext) -> TaskResult:
        return TaskResult(task=task, market=await market(task.search_query))

    def retrieval_node(fn: RetrievalFn):
        # a retrieval node sees only the one Task it was sent, never the turn state
        async def node(state: TaskInput, runtime: Runtime[ChatContext]) -> dict:
            started = time.perf_counter()
            result = await fn(state["task"], runtime.context)
            _log_retrieval(state["index"], result, started)
            return {"results": [(state["index"], result)]}
        return node

    async def answer_batch(history: list[BaseMessage], results: list[TaskResult],
                           unanswered: Sequence[UnansweredPart], **position) -> str:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *history,
                    SystemMessage(content=answer_context(results, unanswered, **position))]
        return (await llm.ainvoke(messages)).content

    async def generate(state: ChatState) -> dict:
        results = [r for _, r in state.get("results", [])]
        # Shown Job Postings, numbered once across all Tasks
        hits = [h for r in results for h in r.jobs or []]
        shown = [h.job_id for h in hits]
        unanswered = state.get("unanswered", [])
        resolved = {"tasks": [_resolved_task(r.task) for r in results],
                    "unanswered": [{"text": u.text, "reason": u.reason} for u in unanswered],
                    "job_ids": shown,
                    # titles let a later turn's classifier resolve "the second one" (GLOSSARY: Shown Job Postings)
                    "shown_jobs": [{"job_id": h.job_id, "title": h.title} for h in hits]}
        replies = [r.reply for r in results if r.reply]
        if results and len(replies) == len(results) and not unanswered:
            # every Task has a fixed reply (no Resume yet) and nothing is left to name: no LLM call,
            # and each reply said once
            content = "\n\n".join(dict.fromkeys(replies))
            logger.info("answered with fixed replies, no answer call")
            return {"messages": [AIMessage(content=content, additional_kwargs={"retrieval": resolved})],
                    "last_job_ids": shown}
        # batches of at most N Tasks, in Task order, one answer call each, all in parallel (ADR 0005);
        # each batch's first Job Posting number is known from the earlier batches before generation
        n = answer_cfg.batch_size
        batches = [results[i:i + n] for i in range(0, len(results), n)] or [[]]
        history = state["messages"][-ANSWER_HISTORY:]
        calls, start = [], 1
        for b, batch in enumerate(batches, 1):
            # only the last batch names the Unanswered Parts
            calls.append(answer_batch(history, batch, unanswered if b == len(batches) else (),
                                      first_part=(b - 1) * n + 1, total_parts=len(results), start=start,
                                      batch=b, batches=len(batches)))
            start += sum(len(r.jobs or []) for r in batch)
        started = time.perf_counter()
        content = "\n\n".join(await asyncio.gather(*calls))
        logger.info("answered in %s in %dms", _counted(len(batches), "batch", "batches"), elapsed_ms(started))
        return {"messages": [AIMessage(content=content, additional_kwargs={"retrieval": resolved})],
                "last_job_ids": shown}

    g = StateGraph(ChatState, context_schema=ChatContext)
    g.add_node("classify_intent", classify_intent)
    for name, fn in (("job_search", job_search), ("resume_match", resume_match),
                     ("resume_lookup", resume_lookup), ("market_analysis", market_analysis)):
        g.add_node(name, retrieval_node(fn))
        g.add_edge(name, "generate")
    g.add_node("generate", generate)
    g.add_edge(START, "classify_intent")

    # A fan_out output can be like: 
    # [Send(node='job_search',
    #       arg={'index': 0,
    #            'task': Task(intent='job_search',
    #                         search_query='Python backend developer',
    #                         filters=JobFilters(location='Toronto', is_remote=None, level=None),
    #                         target_role=None)})]
    def fan_out(state: ChatState):
        # a message with no Task still gets an answer, from generate without retrieved context
        return ([Send(t.intent, {"index": i, "task": t}) for i, t in enumerate(state["tasks"])]
                or "generate")

    # 
    g.add_conditional_edges("classify_intent", fan_out,
                            ["job_search", "resume_match", "resume_lookup", "market_analysis", "generate"])
    g.add_edge("generate", END)
    return g.compile()
