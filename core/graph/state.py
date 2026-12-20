"""State, per-request context and retrieval result types of the chat graph."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal, Protocol, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator

from core.graph.filters import JobFilters
from core.retrieval_config import RetrievalSettings

Intent = Literal["resume_lookup", "job_search", "resume_match", "market_analysis"]

# 这部分
class TaskDecision(BaseModel):
    """One Task of classify_intent's structured output (GLOSSARY: Task, Intent, Search Query, Job Filter,
    Target Role)."""
    intent: Intent = Field(description=(
        "resume_lookup: about the user's own background, answered only from their resume. "
        "job_search: job postings matching criteria stated in the conversation. "
        "resume_match: job postings that fit the user's resume (the resume itself is the query). "
        "market_analysis: statistics across job postings (counts, distributions, common skills, "
        "salaries, trends)."))
    search_query: str = Field(description=(
        "This Task's part of the latest user message, verbatim if it stands on its own; otherwise that "
        "part completed ONLY with words from earlier turns. Never add synonyms or new terms."))
    filters: JobFilters = Field(default_factory=JobFilters, description=(
        "Hard constraints on job postings for job_search and resume_match; empty otherwise."))
    target_role: str | None = Field(None, description=(
        "The kind of role the user restricts job_search or resume_match results to, as short text "
        "such as 'data engineering'; carried over from earlier turns of the same search like filters. "
        "Not a skill list and not a seniority level (that is filters.level). "
        "null when unstated or dropped, and null for every other intent."))

    @field_validator("filters", mode="before")
    @classmethod
    def _null_means_no_filters(cls, value):
        # the classifier prompt asks for null filters on non-retrieval intents
        return {} if value is None else value

    @field_validator("target_role")
    @classmethod
    def _blank_means_no_target_role(cls, value):
        return value.strip() or None if value is not None else None


class UnansweredPartDecision(BaseModel):
    """A part of the latest message that depends on another Task's results (GLOSSARY: Unanswered Part)."""
    text: str = Field(description=(
        "That part of the latest user message, copied verbatim; never the whole message."))

# 
class MessageDecision(BaseModel):
    """classify_intent's structured output: the latest message split into Tasks, plus the parts that
    depend on another Task's results and so become Unanswered Parts (ADR 0005)."""
    tasks: list[TaskDecision] = Field(description=(
        "Every independent part of the latest user message, in message order, one Task each; "
        "the same intent may appear more than once."))
    unanswered: list[UnansweredPartDecision] = Field(default_factory=list, description=(
        "Parts of the latest user message that need the results of another Task IN THE SAME MESSAGE "
        "(in \"find backend jobs, and which skills do those jobs require most?\", the second part needs "
        "the jobs the first part finds); they are not Tasks. A follow-up about results shown in an "
        "earlier reply is never here: after a reply listed jobs, \"any others?\", \"are they all "
        "backend roles?\" and \"which company is the fourth one?\" are each a normal Task and this "
        "stays empty. Empty when there are none."))

    @field_validator("unanswered", mode="before")
    @classmethod
    def _null_means_no_unanswered_parts(cls, value):
        # function-calling models may send null for an empty list
        return [] if value is None else value


@dataclass(frozen=True)
class Task:
    """One part of a message a single Intent answers (GLOSSARY: Task): a retrieval node's inputs."""
    intent: Intent
    search_query: str
    filters: JobFilters
    # only Resume Match retrieval applies it; Job Search keeps it just to record it (ADR 0004)
    target_role: str | None = None


@dataclass
class TaskResult:
    """What a retrieval node found for one Task, unrendered; generate renders and numbers it."""
    task: Task
    # Job Search / Resume Match: the Job Postings found, best first
    jobs: list[JobHit] | None = None
    # Resume Lookup: Resume snippets in document order
    snippets: list[ResumeSnippet] | None = None
    # Market Analysis: the statistics text
    market: str | None = None
    # answer this Task without the LLM (no Active Resume, Resume still processing)
    reply: str | None = None
    # Resume Match with a Target Role found fewer than k postings and must say so, not relax the role
    target_role_shortfall: bool = False


UnansweredReason = Literal["dependent", "over_limit"]


@dataclass(frozen=True)
class UnansweredPart:
    """A part of the message the reply does not answer, and why (GLOSSARY: Unanswered Part, ADR 0005):
    `dependent` (decided by the classifier) or `over_limit` (decided by code)."""
    text: str
    reason: UnansweredReason


class TaskInput(TypedDict):
    """What a retrieval node receives: one Task and its position in the message, not the turn state."""
    index: int
    task: Task


def _in_task_order(left: list[tuple[int, TaskResult]],
                   right: list[tuple[int, TaskResult]]) -> list[tuple[int, TaskResult]]:
    # retrieval nodes finish in any order; results stay in message order
    return sorted(left + right, key=lambda pair: pair[0])


class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    tasks: list[Task]
    unanswered: list[UnansweredPart]
    # (Task index, result), kept in Task order
    results: Annotated[list[tuple[int, TaskResult]], _in_task_order]
    # Shown Job Postings of this turn, in display order
    last_job_ids: list[str]


@dataclass
class JobHit:
    job_id: str
    title: str | None
    company: str | None
    location: str | None
    is_remote: bool | None
    level: str | None
    url: str | None
    text: str


@dataclass
class ResumeSnippet:
    section: str | None
    entry: str | None
    text: str


class Retriever(Protocol):
    async def search_jobs(self, query: str, filters: JobFilters, settings: RetrievalSettings,
                          job_ids: list[str] | None = None) -> list[JobHit]:
        """Non-expired Job Postings, best first; only among `job_ids` when given."""
        ...

    async def search_resume(self, query: str, settings: RetrievalSettings) -> list[ResumeSnippet]:
        """Chunks of the Identity's Active Resume, in document order."""
        ...


@dataclass
class ActiveResume:
    id: str
    content: str  # Markdown


@dataclass
class ChatContext:
    """Per-request dependencies (LangGraph runtime context), not part of the state."""
    retriever: Retriever
    resume: ActiveResume | None
    # an upload is being processed; only shown when there is no Active Resume yet
    resume_processing: bool = False
