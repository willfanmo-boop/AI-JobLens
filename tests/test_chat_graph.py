"""The Phase 3 chat StateGraph (core/graph) with fake classifier, retriever, LLM and market.

No Milvus, no OpenAI: these pin the routing and the fixed order of steps (ADR 0001).
"""
import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from core.graph.classify import format_transcript
from core.graph.filters import JobFilters
from core.graph.graph import build_chat_graph
from core.graph.state import ActiveResume, ChatContext, IntentDecision, JobHit, ResumeSnippet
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
    def __init__(self, decision: IntentDecision):
        self.decision, self.seen = decision, None

    async def __call__(self, messages):
        self.seen = list(messages)
        return self.decision


class FakeRetriever:
    def __init__(self, jobs=None, snippets=None):
        self.jobs = jobs if jobs is not None else [
            JobHit(job_id="7", title="Backend Engineer", company="Acme", location="Toronto, ON, CA",
                   is_remote=False, level="mid", url="https://jobs.example/7", text="Go and Kubernetes.")]
        self.snippets = snippets if snippets is not None else [
            ResumeSnippet(section="Work Experience", entry="Software Engineer, Acme", text="Built billing.")]
        self.job_calls, self.resume_calls = [], []

    async def search_jobs(self, query, filters, settings):
        self.job_calls.append((query, filters, settings))
        return self.jobs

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


def _run(decision, *, resume=None, processing=False, retriever=None, history=None):
    classifier, llm, market = FakeClassifier(decision), FakeLLM(), FakeMarket()
    retriever = retriever or FakeRetriever()
    graph = build_chat_graph(classify=classifier, llm=llm, market=market)
    ctx = ChatContext(retriever=retriever, resume=resume, resume_processing=processing)
    messages = (history or []) + [HumanMessage(content="the question")]
    out = asyncio.run(graph.ainvoke({"messages": messages}, context=ctx))
    return out, classifier, retriever, llm, market


def _context_text(llm):
    return "\n".join(str(m.content) for m in llm.calls[0])


def test_job_search_uses_search_query_filters_and_job_search_weights():
    d = IntentDecision(intent="job_search", search_query="go jobs in Toronto",
                       filters=JobFilters(location="Toronto"))
    out, _, retriever, llm, _ = _run(d)
    [(query, filters, settings)] = retriever.job_calls
    assert query == "go jobs in Toronto"
    assert filters == JobFilters(location="Toronto")
    assert settings == CFG["job_search"]
    assert out["last_job_ids"] == ["7"]
    assert "https://jobs.example/7" in _context_text(llm)
    assert out["messages"][-1].content == "answer"


def test_resume_match_always_queries_with_the_active_resume_not_the_question():
    d = IntentDecision(intent="resume_match", search_query="find jobs that match my resume",
                       filters=JobFilters(is_remote=True))
    _, _, retriever, _, _ = _run(d, resume=ActiveResume(id="r1", content=RESUME_MD))
    [(query, filters, settings)] = retriever.job_calls
    assert "Built the billing service" in query and "Kubernetes" in query
    assert "find jobs" not in query
    # contact details and the name are stripped
    assert "jane@example.com" not in query and "555-0100" not in query and "JANE DOE" not in query
    assert filters == JobFilters(is_remote=True)
    assert settings == CFG["resume_match"]


@pytest.mark.parametrize("intent", ["resume_match", "resume_lookup"])
def test_without_a_resume_asks_for_an_upload_and_skips_retrieval_and_llm(intent):
    out, _, retriever, llm, _ = _run(IntentDecision(intent=intent, search_query="q"))
    assert not retriever.job_calls and not retriever.resume_calls and not llm.calls
    assert "upload" in out["messages"][-1].content.lower()


@pytest.mark.parametrize("intent", ["resume_match", "resume_lookup"])
def test_while_the_first_resume_is_processing_says_so(intent):
    out, _, retriever, llm, _ = _run(IntentDecision(intent=intent, search_query="q"), processing=True)
    assert not retriever.job_calls and not retriever.resume_calls and not llm.calls
    assert "processing" in out["messages"][-1].content.lower()


def test_processing_upload_does_not_hide_an_existing_active_resume():
    d = IntentDecision(intent="resume_match", search_query="q")
    _, _, retriever, llm, _ = _run(d, resume=ActiveResume(id="r1", content=RESUME_MD), processing=True)
    assert retriever.job_calls and llm.calls


def test_resume_lookup_searches_the_resume_with_resume_lookup_weights():
    d = IntentDecision(intent="resume_lookup", search_query="where did I work most recently?")
    _, _, retriever, llm, _ = _run(d, resume=ActiveResume(id="r1", content=RESUME_MD))
    assert retriever.resume_calls == [("where did I work most recently?", CFG["resume_lookup"])]
    assert not retriever.job_calls
    assert "Built billing." in _context_text(llm)


def test_market_analysis_passes_the_completed_question_to_market_statistics():
    d = IntentDecision(intent="market_analysis", search_query="how many remote data engineer jobs are there?")
    _, _, retriever, llm, market = _run(d)
    assert market.questions == ["how many remote data engineer jobs are there?"]
    assert not retriever.job_calls
    assert "postings: 42" in _context_text(llm)


def test_no_matching_jobs_still_goes_through_generate_with_an_empty_result():
    d = IntentDecision(intent="job_search", search_query="underwater basket weaving")
    out, _, _, llm, _ = _run(d, retriever=FakeRetriever(jobs=[]))
    assert llm.calls and "No matching job postings" in _context_text(llm)
    assert out["last_job_ids"] == []


def test_answer_records_how_the_turn_was_resolved_for_follow_ups():
    d = IntentDecision(intent="job_search", search_query="go jobs in Toronto",
                       filters=JobFilters(location="Toronto"))
    out, *_ = _run(d)
    resolved = out["messages"][-1].additional_kwargs["retrieval"]
    assert resolved == {"intent": "job_search", "search_query": "go jobs in Toronto",
                        "filters": {"location": "Toronto"}, "job_ids": ["7"]}


def test_classifier_sees_previous_turns_with_their_resolved_query_and_filters():
    prev = AIMessage(content="Here are 5 jobs.", additional_kwargs={"retrieval": {
        "intent": "job_search", "search_query": "data engineer jobs in Toronto",
        "filters": {"location": "Toronto"}, "job_ids": ["1"]}})
    history = [HumanMessage(content="data engineer jobs in Toronto"), prev]
    _, classifier, *_ = _run(IntentDecision(intent="job_search", search_query="q"), history=history)
    transcript = format_transcript(classifier.seen)
    assert "data engineer jobs in Toronto" in transcript
    assert "'location': 'Toronto'" in transcript
    assert transcript.strip().endswith("the question")
