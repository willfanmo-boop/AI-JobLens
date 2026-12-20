"""Fakes and scenario builders shared by the chat graph tests (core/graph).

No Milvus, no OpenAI: the graph gets a fake classifier, LLM and market at compile time and a fake
retriever through `ChatContext`, and `_run` drives one turn through `build_chat_graph`.
A fake used by only one test module lives in that module.
"""
import asyncio

from langchain_core.messages import AIMessage, HumanMessage

from core.graph.graph import build_chat_graph
from core.graph.state import ActiveResume, ChatContext, JobHit, MessageDecision, ResumeSnippet, TaskDecision
from core.retrieval_config import load_retrieval_config


CFG = load_retrieval_config()

RESUME_MD = """# JANE DOE

Toronto, ON | 555-0100 | jane@example.com

## SKILLS

Python, Go, Kubernetes

## WORK EXPERIENCE

### Software Engineer, Acme

Built the billing service.
"""

# 这个类的作用是模拟一个分类器，它会根据传入的决策返回一个固定的意图决策对象，并记录它所看到的消息。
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


def _run(decision, *, resume=None, processing=False, retriever=None, history=None, answer=None, llm=None):
    classifier, market = FakeClassifier(decision), FakeMarket()
    llm = llm or FakeLLM()
    retriever = retriever or FakeRetriever()
    graph = build_chat_graph(classify=classifier, llm=llm, market=market, answer=answer)
    ctx = ChatContext(retriever=retriever, resume=resume, resume_processing=processing)
    messages = (history or []) + [HumanMessage(content="the question")]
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
