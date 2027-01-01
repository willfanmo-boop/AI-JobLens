"""Fakes and scenario builders shared by the chat graph tests (core/graph), plus the service fakes
(MySQL session, embedder, Milvus) and log helper the request logging tests share, and the Fetch Run
fakes (JobSpy scrape, Fetch Run record store, upsert) shared by the Fetch Run and Job fetch logging tests.

No Milvus, no OpenAI: the graph gets a fake classifier, LLM and market at compile time and a fake
retriever through `ChatContext`, and `_run` drives one turn through `build_chat_graph`.
A fake used by only one test module lives in that module.
"""
import asyncio
import threading

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage

from core.embedding import Embedding
from core.fetch_run import BoardTry, PairHistory
from core.graph.graph import build_chat_graph
from core.graph.state import ActiveResume, ChatContext, JobHit, MessageDecision, ResumeSnippet, TaskDecision
from core.linkedin_scrape import DetailPages
from core.retrieval_config import load_retrieval_config
from db.crud import UpsertCounts

CFG = load_retrieval_config()

RESUME_MD = """# JANE DOE

Toronto, ON | 555-0100 | jane@example.com

## SKILLS

Python, Go, Kubernetes

## WORK EXPERIENCE

### Software Engineer, Acme

Built the billing service.
"""

class FakeDb:
    """Stands in for `AsyncSessionLocal()`: the crud calls that receive it are faked too."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def commit(self):
        pass


class FakeEmbedder:
    dim = 2

    def __init__(self, error: Exception | None = None):
        self.error = error

    def embed(self, texts):
        if self.error:
            raise self.error
        return [Embedding(dense=[0.1, 0.2], sparse={1: 0.5}) for _ in texts]


class FakeMilvus:
    """Answers writes the way MilvusClient does: a dict of counts."""

    def __init__(self, delete_count: int = 1):
        self.delete_count = delete_count

    def insert(self, collection, rows):
        return {"insert_count": len(rows)}

    def upsert(self, collection, rows):
        return {"upsert_count": len(rows)}

    def delete(self, collection, **kwargs):
        return {"delete_count": self.delete_count}


def log_lines(log_output, request_id):
    """The lines of the `log_output` fixture's stream written under `request_id`."""
    return [l for l in log_output.getvalue().splitlines() if f"[{request_id}]" in l]


# This class simulates a classifier that returns a fixed intent decision based on the input decision,
# and records the messages it sees.
class FakeClassifier:
    def __init__(self, decision: TaskDecision | MessageDecision):
        # a lone TaskDecision is a one-Task message
        if isinstance(decision, TaskDecision):
            decision = MessageDecision(tasks=[decision])
        self.decision, self.seen = decision, None

    async def __call__(self, messages):
        self.seen = list(messages)
        return self.decision


def _job(job_id, title="Backend Engineer"):
    return JobHit(job_id=job_id, title=title, company="Acme", location="Toronto, ON, CA", is_remote=False,
                  level="mid", url=f"https://jobs.example/{job_id}", text="Go and Kubernetes.")

# FakeRetriever simulates a job and resume retriever for testing purposes. 
# It can return predefined job postings or resume snippets, and records the parameters of each call
# for verification in tests.
class FakeRetriever:
    """`jobs` answers every job search; `job_responses` instead answers them one per call, in order."""

    def __init__(self, jobs=None, snippets=None, job_responses=None):
        self.jobs = jobs if jobs is not None else [_job("7")]
        self.job_responses = list(job_responses) if job_responses is not None else None
        self.snippets = snippets if snippets is not None else [
            ResumeSnippet(section="Work Experience", entry="Software Engineer, Acme", text="Built billing.")]
        self.job_calls, self.resume_calls = [], []

    async def search_jobs(self, query, filters, settings, job_ids=None):
        self.job_calls.append((query, filters, settings, job_ids))
        return self.job_responses.pop(0) if self.job_responses is not None else self.jobs

    async def search_resume(self, query, settings):
        self.resume_calls.append((query, settings))
        return self.snippets


class FakeLLM:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content="answer")


class FakeMarket:
    def __init__(self):
        self.questions = []

    async def __call__(self, question):
        self.questions.append(question)
        return "postings: 42"

# simulate a full graph run, taking a decision object and using fake classifier, fake LLM and fake market
# to build the chat graph. Then it creates a chat context and passes messages to the graph for processing,
# returning the processing result along with various components useful for testing.
# Return the output of the graph invocation along with the classifier, retriever, llm, and market
# for further inspection in tests.
# Out is the output of the graph invocation, classifier is the fake classifier used, retriever is the fake
# retriever used, llm is the fake LLM used, and market is the fake market used.
def _run(decision, *, resume=None, processing=False, retriever=None, history=None, answer=None, llm=None,
         question="the question"):
    classifier, market = FakeClassifier(decision), FakeMarket()
    llm = llm or FakeLLM()
    retriever = retriever or FakeRetriever()
    graph = build_chat_graph(classify=classifier, llm=llm, market=market, answer=answer)
    ctx = ChatContext(retriever=retriever, resume=resume, resume_processing=processing)
    messages = (history or []) + [HumanMessage(content=question)]
    out = asyncio.run(graph.ainvoke({"messages": messages}, context=ctx))
    return out, classifier, retriever, llm, market


def _context_text(llm):
    return "\n".join(str(m.content) for m in llm.calls[0])


def _turn_record(out):
    """How the turn was resolved, as recorded on its answer for follow-ups."""
    return out["messages"][-1].additional_kwargs["retrieval"]


RESUME = ActiveResume(id="r1", content=RESUME_MD)


def _job_searches(*queries):
    return MessageDecision(tasks=[TaskDecision(intent="job_search", search_query=q) for q in queries])


BLOCKED_429 = "response status code 429 (blocked: use a proxy)"  # JobSpy's check_status message


def scrape_frame(board, rows=1, error=None, warnings=()):
    df = pd.DataFrame([{"site": board, "job_url": f"https://{board}.test/{i}", "title": "Backend Engineer",
                        "description": "Build services."} for i in range(rows)])
    df.attrs = {"errors": {board: error} if error else {}, "warnings": {board: list(warnings)} if warnings else {}}
    return df


class FakeScrape:
    """JobSpy-shaped: `results[(search_term, board)]` is the DataFrame (or exception) for that pair; one row
    and no error otherwise. Records each call's keyword arguments and appends to the shared `events`.

    `descriptions` stands in for the LinkedIn detail-page fetch (#42): `descriptions_result(job_urls)` is its
    `DetailPages` (or exception); by default every page is read and carries a Job Description."""

    def __init__(self, results=None, events=None, before=None, descriptions_result=None):
        self.results, self.calls, self.description_calls = results or {}, [], []
        self.events = events if events is not None else []
        self.before = before
        self.descriptions_result = descriptions_result or (lambda urls: DetailPages(
            [{"job_url": u, "description": f"Build services for {u}."} for u in urls], tried=len(urls)))
        self._lock = threading.Lock()

    def descriptions(self, *, job_urls, detail_pause_seconds, country_indeed):
        with self._lock:
            self.description_calls.append({"job_urls": list(job_urls), "detail_pause_seconds": detail_pause_seconds})
            self.events.append(("descriptions",))
        result = self.descriptions_result(list(job_urls))
        if isinstance(result, Exception):
            raise result
        return result

    def __call__(self, **kwargs):
        (board,) = kwargs["site_name"]
        with self._lock:
            self.calls.append(kwargs)
            self.events.append(("scrape", kwargs["search_term"], board))
        if self.before:
            self.before(kwargs)
        result = self.results.get((kwargs["search_term"], board), scrape_frame(board))
        if isinstance(result, Exception):
            raise result
        return result


async def no_known_job_urls(db):
    """Stands in for `db.crud.linkedin_job_urls_with_description`: no LinkedIn Job Posting is known yet."""
    return set()


async def no_missing_descriptions(db, limit, posted_since):
    """Stands in for `db.crud.linkedin_job_urls_without_description`: every LinkedIn Job Posting has a Job
    Description, so the Job Description backfill (#42) fetches nothing."""
    return []


class InMemoryFetchRunStore:
    def __init__(self):
        self.runs, self.pairs, self.descriptions = {}, [], []

    async def start(self, started_at, trigger):
        run_id = len(self.runs) + 1
        self.runs[run_id] = {"started_at": started_at, "trigger": trigger, "finished_at": None}
        return run_id

    async def record_pair(self, run_id, outcome):
        self.pairs.append((run_id, outcome))

    async def record_descriptions(self, run_id, outcome):
        self.descriptions.append((run_id, outcome))

    async def finish(self, run_id, finished_at):
        self.runs[run_id]["finished_at"] = finished_at

    async def last_successes(self):
        last = {}
        for run_id, o in self.pairs:
            if o.succeeded:
                key, started = (o.search_term, o.location, o.board), self.runs[run_id]["started_at"]
                last[key] = max(last.get(key, started), started)
        return last

    async def pair_histories(self):
        histories = {}
        for run_id, o in self.pairs:  # in the order recorded, so the last one seen is the latest
            key, started = (o.search_term, o.location, o.board), self.runs[run_id]["started_at"]
            covered = histories[key].covered_up_to if key in histories else None
            if o.moved_covered_up_to:
                covered = max(covered or started, started)
            histories[key] = PairHistory(last_tried=started, covered_up_to=covered, latest=o)
        return histories

    async def board_tries(self):
        blocked = {}  # (run_id, board) -> answered 429 to any request of that Fetch Run
        tries = [(run_id, o.board, o.blocked) for run_id, o in self.pairs]
        tries += [(run_id, "linkedin", o.blocked) for run_id, o in self.descriptions if o.tried or o.blocked]
        for run_id, board, was_blocked in tries:
            blocked[run_id, board] = blocked.get((run_id, board), False) or was_blocked
        return [BoardTry(self.runs[run_id]["started_at"], board, b)
                for (run_id, board), b in sorted(blocked.items(), key=lambda t: (self.runs[t[0][0]]["started_at"],
                                                                                 t[0][0]))]


class FetchRunStoreDown(InMemoryFetchRunStore):
    """The Fetch Run record store in a MySQL outage: a Fetch Run raises before any pair runs."""

    async def pair_histories(self):
        raise RuntimeError("MySQL went away")


class FakeUpsert:
    """Every Job Posting it is given is new."""

    def __init__(self):
        self.saved = []

    async def __call__(self, db, job_dicts):
        self.saved.extend(job_dicts)
        return UpsertCounts(saved=len(job_dicts), new=len(job_dicts), changed=0)
