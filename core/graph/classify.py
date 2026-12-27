"""classify_intent: one structured-output call -> the latest message's Tasks, each
{intent, search_query, filters, target_role}, plus its dependent Unanswered Parts (ADR 0005)."""
from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI

from core.graph.state import MessageDecision

CLASSIFIER_MODEL = "gpt-4o-mini"
# earlier messages shown to the classifier, besides the latest one
HISTORY_MESSAGES = 6
_MAX_ANSWER_CHARS = 300

CLASSIFY_PROMPT = """You route a job-seeker's latest message in a career-assistant chat.

Tasks:
- Split the latest message into Tasks: one per independent part, in message order. Most messages have
  exactly one. "what was my last job, and are there backend jobs in Toronto?" has two (resume_lookup,
  then job_search). The same intent may appear more than once: "backend jobs in Toronto and data jobs
  in Vancouver" is two job_search Tasks, each with its own location.
- Each Task gets its own intent, search_query, filters and target_role, per the rules below.
- A constraint belongs only to the part it is stated in: in "remote backend jobs and data jobs in
  Toronto", only the first Task is remote. Apply it to several Tasks only when the user clearly means
  it for all of them ("remote backend or data jobs", "...both remote").
- A part that needs the RESULTS of another part of the same message is NOT a Task. Put it in
  `unanswered` as short text instead: in "find jobs that match my resume, and which skills do those
  jobs require most?", "which skills do those jobs require most?" depends on the resume_match results,
  so it goes to `unanswered`. Only a dependency on another part of the SAME message counts: a
  follow-up about results shown in an EARLIER turn ("any others?", "which company is the fourth
  one?") is a normal Task, never `unanswered`. Leave `unanswered` empty when no part depends on another.

Intents:
- resume_lookup: questions about the user's OWN background, skills or experience ("what was my last job?").
- job_search: find job postings matching criteria the user states ("backend jobs in Toronto").
- resume_match: find job postings that fit the user's resume ("jobs that match my resume",
  "what roles am I qualified for?"), even when they add constraints ("...in Toronto", "remote ones").
- market_analysis: statistics over many postings: counts, shares, most common skills, salaries,
  trends, which cities/companies hire most.

search_query (each Task's part of the latest message):
- If the part stands on its own, copy it verbatim.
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
  the SAME search. When the latest message refines a previous search, keep that search's Task's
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
- It carries over like the filters: when the latest message refines or follows up on a previous
  search, keep that search's Task's target_role (shown as `resolved` below), even when the intent
  switches between job_search and resume_match: after "data engineering jobs in Toronto",
  "which of these match my resume?" keeps target_role "data engineering" and location Toronto, and
  "what about Vancouver?" keeps the target_role and changes only the location.
  A newly named kind of role replaces it; "any role is fine" / "forget the role" drops it (null).
- A new, unrelated search starts with no target_role.
- Otherwise null when the user names no kind of role ("jobs that match my resume", "remote ones that fit me").

References to shown job postings:
- An assistant turn's `shown job postings` are the postings it presented, numbered as the user saw them.
- A positional reference ("the second one", "the first job", "the last posting") means that position
  in the list marked `the most recent list`, the latest turn that showed any postings; turns that
  showed none (for example a resume_lookup answer) are skipped.
- A descriptive reference ("the frontend one you showed first", "the Shopify posting") means the
  posting in those lists whose title matches the description.
- Resolve the reference in the Task it belongs to: put that posting's title into the search_query in
  place of the reference ("tell me about the second one" -> "tell me about Frontend Developer"), and
  keep the filters and target_role of the Task that showed it. The title counts as a word of the
  conversation.

Conversation (oldest first; `resolved` lists how each Task of an assistant turn was handled, and
`shown job postings` the numbered postings it presented):
{transcript}"""


def _shown_jobs(m: BaseMessage) -> list[dict]:
    """A reply's Shown Job Postings, in display order, as {job_id, title}."""
    r = (m.additional_kwargs.get("retrieval") or {}) if isinstance(m, AIMessage) else {}
    # turns saved before titles were recorded have only the ids
    return r.get("shown_jobs") or [{"job_id": i, "title": None} for i in r.get("job_ids", [])]

# format_transcript formats the conversation transcript for the classifier prompt
# including shown job postings and resolved Tasks.
def format_transcript(messages: Sequence[BaseMessage]) -> str:
    window = list(messages)[-(HISTORY_MESSAGES + 1):]
    # positional references ("the second one") mean this reply's list, skipping replies that showed none
    shown_by_message = [_shown_jobs(m) for m in window]
    latest = next((i for i in reversed(range(len(window))) if shown_by_message[i]), None)
    lines = []
    for i, (m, shown) in enumerate(zip(window, shown_by_message)):
        if isinstance(m, HumanMessage):
            lines.append(f"User: {m.content}")
        elif isinstance(m, AIMessage):
            text = str(m.content)
            if len(text) > _MAX_ANSWER_CHARS:
                text = text[:_MAX_ANSWER_CHARS] + " ..."
            lines.append(f"Assistant: {text}")
            if r := m.additional_kwargs.get("retrieval"):
                # turns saved before Tasks (ADR 0005) recorded a single Task inline
                for t in r.get("tasks", [r]):
                    lines.append(f"  resolved: intent={t.get('intent')}, search_query={t.get('search_query')!r}, "
                                 f"filters={t.get('filters') or {}}, target_role={t.get('target_role')!r}")
            if shown:
                mark = " (the most recent list)" if i == latest else ""
                lines.append(f"  shown job postings{mark}:")
                lines += [f"    [{n}] job_id={j['job_id']} | {j.get('title') or 'title n/a'}"
                          for n, j in enumerate(shown, 1)]
    return "\n".join(lines)


class LLMClassifier:
    def __init__(self, model: str = CLASSIFIER_MODEL):
        self._llm = ChatOpenAI(model=model, temperature=0).with_structured_output(
            MessageDecision, method="function_calling"
        )

    async def __call__(self, messages: Sequence[BaseMessage]) -> MessageDecision:
        return await self._llm.ainvoke(CLASSIFY_PROMPT.format(transcript=format_transcript(messages)))
      


