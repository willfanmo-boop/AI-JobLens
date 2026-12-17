"""The single-Intent classifier from before Tasks (ADR 0001, frozen from commit dc98a18^), kept
only as the reference for the compound-message evaluation's single-Task Intent regression gate
(#14, ADR 0005: splitting must not make single-Intent messages worse).

Prompt and output schema are copied unchanged. The transcript is the old format, reading the
first Task of a turn record saved after Tasks. It returns a one-Task MessageDecision so both
classifiers are scored by the same functions.
"""
from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

from core.graph.filters import JobFilters
from core.graph.state import Intent, MessageDecision, TaskDecision

CLASSIFIER_MODEL = "gpt-4o-mini"
HISTORY_MESSAGES = 6
_MAX_ANSWER_CHARS = 300

CLASSIFY_PROMPT = """You route a job-seeker's latest message in a career-assistant chat.

Intents:
- resume_lookup: questions about the user's OWN background, skills or experience ("what was my last job?").
- job_search: find job postings matching criteria the user states ("backend jobs in Toronto").
- resume_match: find job postings that fit the user's resume ("jobs that match my resume",
  "what roles am I qualified for?"), even when they add constraints ("...in Toronto", "remote ones").
- market_analysis: statistics over many postings: counts, shares, most common skills, salaries,
  trends, which cities/companies hire most.

search_query:
- If the latest message stands on its own, copy it verbatim.
- If it depends on earlier turns ("what about Vancouver?", "any remote ones?", "and for seniors?"),
  rewrite it into a self-contained request using ONLY words that appear in the conversation.
  Keep every content word of the latest message ("remote", "senior", a city) and do not add synonyms,
  skills or any other new words.
  Example: after "data engineer jobs in Toronto", "what about Vancouver?" -> "data engineer jobs in Vancouver",
  and then "any remote ones?" -> "remote data engineer jobs in Vancouver".
- For market_analysis, this is the self-contained statistics question.

filters (job_search and resume_match only; leave them all null for other intents):
- location: a city/region the user restricts to. is_remote: true for remote-only, false for onsite-only.
  level: entry (junior, new grad, intern), mid, or senior (incl. staff, lead, principal).
- Set a filter only when the user states that constraint, in the latest message or an earlier turn of
  the SAME search. When the latest message refines the previous search, keep the previous turn's
  filters (shown as `resolved` below) and apply the change: a new location replaces the old one,
  "any remote ones?" adds is_remote=true and keeps the location, "anywhere" / "forget the location"
  drops it.
- A new, unrelated search starts with no filters.

target_role (job_search and resume_match only; null for every other intent):
- The KIND of role the user restricts results to, as short text: "data engineering jobs in Toronto"
  -> "data engineering", "data engineering jobs that match my resume" -> "data engineering",
  "which product manager roles fit me?" -> "product management".
- It is a kind of role, not a skill list ("Python and SQL jobs" has none) and not a seniority level
  ("senior jobs" sets filters.level, not target_role).
- It carries over like the filters: when the latest message refines or follows up on the previous
  search, keep the previous turn's target_role (shown as `resolved` below), even when the intent
  switches between job_search and resume_match: after "data engineering jobs in Toronto",
  "which of these match my resume?" keeps target_role "data engineering" and location Toronto, and
  "what about Vancouver?" keeps the target_role and changes only the location.
  A newly named kind of role replaces it; "any role is fine" / "forget the role" drops it (null).
- A new, unrelated search starts with no target_role.
- Otherwise null when the user names no kind of role ("jobs that match my resume", "remote ones that fit me").

Conversation (oldest first; `resolved` is how each assistant turn was handled):
{transcript}"""


class IntentDecision(BaseModel):
    """The pre-Task structured output: one Intent per message."""
    intent: Intent = Field(description=(
        "resume_lookup: about the user's own background, answered only from their resume. "
        "job_search: job postings matching criteria stated in the conversation. "
        "resume_match: job postings that fit the user's resume (the resume itself is the query). "
        "market_analysis: statistics across job postings (counts, distributions, common skills, "
        "salaries, trends)."))
    search_query: str = Field(description=(
        "The latest user message verbatim if it stands on its own; otherwise that message completed "
        "ONLY with words from earlier turns. Never add synonyms or new terms."))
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
        return {} if value is None else value

    @field_validator("target_role")
    @classmethod
    def _blank_means_no_target_role(cls, value):
        return value.strip() or None if value is not None else None


def format_transcript(messages: Sequence[BaseMessage]) -> str:
    lines = []
    for m in list(messages)[-(HISTORY_MESSAGES + 1):]:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {m.content}")
        elif isinstance(m, AIMessage):
            text = str(m.content)
            if len(text) > _MAX_ANSWER_CHARS:
                text = text[:_MAX_ANSWER_CHARS] + " ..."
            lines.append(f"Assistant: {text}")
            if r := m.additional_kwargs.get("retrieval"):
                # the old classifier saw one resolved Task per turn
                r = (r.get("tasks") or [{}])[0] if "tasks" in r else r
                lines.append(f"  resolved: intent={r.get('intent')}, search_query={r.get('search_query')!r}, "
                             f"filters={r.get('filters') or {}}, target_role={r.get('target_role')!r}")
    return "\n".join(lines)


class SingleIntentClassifier:
    def __init__(self, model: str = CLASSIFIER_MODEL):
        self._llm = ChatOpenAI(model=model, temperature=0).with_structured_output(IntentDecision,
                                                                                    method="function_calling")

    async def __call__(self, messages: Sequence[BaseMessage]) -> MessageDecision:
        d = await self._llm.ainvoke(CLASSIFY_PROMPT.format(transcript=format_transcript(messages)))
        return MessageDecision(tasks=[TaskDecision(intent=d.intent, search_query=d.search_query,
                                                   filters=d.filters, target_role=d.target_role)])
