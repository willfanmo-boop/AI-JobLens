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
    [(query, filters, settings, job_ids)] = retriever.job_calls
    assert query == "go jobs in Toronto" and job_ids is None
    assert filters == JobFilters(location="Toronto")
    assert settings == CFG["job_search"]
    assert out["last_job_ids"] == ["7"]
    assert "https://jobs.example/7" in _context_text(llm)
    assert out["messages"][-1].content == "answer"


def test_resume_match_always_queries_with_the_active_resume_not_the_question():
    d = IntentDecision(intent="resume_match", search_query="find jobs that match my resume",
                       filters=JobFilters(is_remote=True))
    _, _, retriever, _, _ = _run(d, resume=ActiveResume(id="r1", content=RESUME_MD))
    # without a Target Role: one Resume search, unrestricted
    [(query, filters, settings, job_ids)] = retriever.job_calls
    assert job_ids is None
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
                        "filters": {"location": "Toronto"}, "target_role": None, "job_ids": ["7"]}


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


def test_classifier_sees_each_earlier_turn_s_resolved_target_role():
    prev = AIMessage(content="Here are 5 jobs.", additional_kwargs={"retrieval": {
        "intent": "job_search", "search_query": "data engineering jobs in Toronto",
        "filters": {"location": "Toronto"}, "target_role": "data engineering", "job_ids": ["1"]}})
    history = [HumanMessage(content="data engineering jobs in Toronto"), prev]
    _, classifier, *_ = _run(IntentDecision(intent="resume_match", search_query="q"), history=history)
    assert "target_role='data engineering'" in format_transcript(classifier.seen)


RESUME = ActiveResume(id="r1", content=RESUME_MD)


def _target_role_decision(**filters):
    return IntentDecision(intent="resume_match", search_query="data engineering jobs that match my resume",
                          filters=JobFilters(**filters), target_role="data engineering")


def test_resume_match_with_a_target_role_ranks_by_resume_inside_a_target_role_pool():
    pool = [_job("1", "Data Engineer"), _job("2", "ETL Developer"), _job("3", "Analytics Engineer")]
    retriever = FakeRetriever(job_responses=[pool, [_job("2", "ETL Developer"), _job("1", "Data Engineer")]])
    out, *_ = _run(_target_role_decision(is_remote=True), resume=RESUME, retriever=retriever)

    [(pool_q, pool_f, pool_s, pool_ids), (rank_q, rank_f, rank_s, rank_ids)] = retriever.job_calls
    # pool step: the Target Role text, the turn's Job Filters, Job Search weights, k = N
    assert pool_q == "data engineering" and pool_ids is None
    assert pool_f == JobFilters(is_remote=True)
    assert pool_s.weights == CFG["job_search"].weights
    assert pool_s.k == CFG["resume_match"].pool_size
    # rank step: the whole Resume, restricted to exactly the pool, Resume Match weights and k
    assert "Built the billing service" in rank_q and "data engineering" not in rank_q
    assert rank_ids == ["1", "2", "3"]
    assert rank_f == JobFilters(is_remote=True)
    assert rank_s.weights == CFG["resume_match"].weights and rank_s.k == CFG["resume_match"].k
    assert out["last_job_ids"] == ["2", "1"]


def test_an_empty_target_role_pool_still_reaches_generate_with_no_matching_job_postings():
    retriever = FakeRetriever(job_responses=[[]])
    out, _, retriever, llm, _ = _run(_target_role_decision(), resume=RESUME, retriever=retriever)
    # only the pool step ran: an empty id set must never reach Milvus as "no restriction"
    assert len(retriever.job_calls) == 1
    assert llm.calls and "No matching job postings" in _context_text(llm)
    assert out["last_job_ids"] == []


@pytest.mark.parametrize("processing", [False, True])
def test_target_role_resume_match_without_an_active_resume_skips_both_searches(processing):
    out, _, retriever, llm, _ = _run(_target_role_decision(), processing=processing)
    assert not retriever.job_calls and not llm.calls
    assert ("processing" if processing else "upload") in out["messages"][-1].content.lower()


def test_fewer_than_k_results_say_only_these_satisfy_the_target_role_and_job_filters():
    pool = [_job("1", "Data Engineer"), _job("2", "ETL Developer")]
    retriever = FakeRetriever(job_responses=[pool, pool])
    _, _, _, llm, _ = _run(_target_role_decision(location="Toronto"), resume=RESUME, retriever=retriever)
    context = _context_text(llm).lower()
    assert "only these 2 job postings" in context
    assert "target role" in context and "job filters" in context


def test_a_full_page_of_target_role_results_has_no_shortfall_note():
    full = [_job(str(i)) for i in range(CFG["resume_match"].k)]
    retriever = FakeRetriever(job_responses=[full, full])
    _, _, _, llm, _ = _run(_target_role_decision(), resume=RESUME, retriever=retriever)
    assert "only these" not in _context_text(llm).lower()


def test_target_role_is_recorded_for_the_turn_and_shown_in_the_answer_context():
    retriever = FakeRetriever(job_responses=[[_job("1")], [_job("1")]])
    out, _, _, llm, _ = _run(_target_role_decision(is_remote=True), resume=RESUME, retriever=retriever)
    resolved = out["messages"][-1].additional_kwargs["retrieval"]
    assert resolved == {"intent": "resume_match", "search_query": "data engineering jobs that match my resume",
                        "filters": {"is_remote": True}, "target_role": "data engineering", "job_ids": ["1"]}
    assert "Target Role applied: data engineering" in _context_text(llm)


def test_job_search_with_a_target_role_queries_with_the_search_query_and_no_pool_step():
    d = IntentDecision(intent="job_search", search_query="data engineering jobs in Toronto",
                       filters=JobFilters(location="Toronto"), target_role="data engineering")
    out, _, retriever, llm, _ = _run(d)
    # the Target Role is only recorded so it can carry over; retrieval is the usual Job Search
    assert retriever.job_calls == [("data engineering jobs in Toronto", JobFilters(location="Toronto"),
                                    CFG["job_search"], None)]
    assert out["messages"][-1].additional_kwargs["retrieval"]["target_role"] == "data engineering"
    # the answer model must not be told a Target Role restricted these results
    assert "Target Role applied" not in _context_text(llm)


def test_target_role_is_dropped_for_intents_it_does_not_apply_to():
    d = IntentDecision(intent="market_analysis", search_query="how many data jobs?", target_role="data engineering")
    out, *_ = _run(d)
    assert out["messages"][-1].additional_kwargs["retrieval"]["target_role"] is None


def test_job_postings_are_numbered_from_one_in_the_answer_context_and_recorded_in_display_order():
    d = IntentDecision(intent="job_search", search_query="backend jobs")
    out, _, _, llm, _ = _run(d, retriever=FakeRetriever(jobs=[_job("7", "Backend Engineer"), _job("9", "Go Developer")]))
    context = _context_text(llm)
    assert "[1] Backend Engineer" in context and "[2] Go Developer" in context
    assert context.index("[1] Backend Engineer") < context.index("[2] Go Developer")
    assert out["messages"][-1].additional_kwargs["retrieval"]["job_ids"] == ["7", "9"]
