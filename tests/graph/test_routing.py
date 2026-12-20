"""Each Intent's Task takes its own retrieval path with its own retrieval settings (ADR 0001)."""
from core.graph.filters import JobFilters
from core.graph.state import ActiveResume, MessageDecision, TaskDecision
from tests.graph.fakes import CFG, RESUME_MD, FakeRetriever, _context_text, _job, _run, _turn_record


def test_job_search_uses_search_query_filters_and_job_search_weights():
    d = TaskDecision(intent="job_search", search_query="go jobs in Toronto",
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
    d = TaskDecision(intent="resume_match", search_query="find jobs that match my resume",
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


def test_resume_lookup_searches_the_resume_with_resume_lookup_weights():
    d = TaskDecision(intent="resume_lookup", search_query="where did I work most recently?")
    _, _, retriever, llm, _ = _run(d, resume=ActiveResume(id="r1", content=RESUME_MD))
    assert retriever.resume_calls == [("where did I work most recently?", CFG["resume_lookup"])]
    assert not retriever.job_calls
    assert "Built billing." in _context_text(llm)


def test_market_analysis_passes_the_completed_question_to_market_statistics():
    d = TaskDecision(intent="market_analysis", search_query="how many remote data engineer jobs are there?")
    _, _, retriever, llm, market = _run(d)
    assert market.questions == ["how many remote data engineer jobs are there?"]
    assert not retriever.job_calls
    assert "postings: 42" in _context_text(llm)


def test_no_matching_jobs_still_goes_through_generate_with_an_empty_result():
    d = TaskDecision(intent="job_search", search_query="underwater basket weaving")
    out, _, _, llm, _ = _run(d, retriever=FakeRetriever(jobs=[]))
    assert llm.calls and "No matching job postings" in _context_text(llm)
    assert out["last_job_ids"] == []


def test_job_postings_are_numbered_from_one_in_the_answer_context_and_recorded_in_display_order():
    d = TaskDecision(intent="job_search", search_query="backend jobs")
    out, _, _, llm, _ = _run(d, retriever=FakeRetriever(jobs=[_job("7", "Backend Engineer"), _job("9", "Go Developer")]))
    context = _context_text(llm)
    assert "[1] Backend Engineer" in context and "[2] Go Developer" in context
    assert context.index("[1] Backend Engineer") < context.index("[2] Go Developer")
    assert _turn_record(out)["job_ids"] == ["7", "9"]


def test_a_message_classified_into_no_tasks_still_gets_an_answer_without_retrieval():
    out, _, retriever, llm, market = _run(MessageDecision(tasks=[]))
    assert not retriever.job_calls and not retriever.resume_calls and not market.questions
    assert len(llm.calls) == 1
    assert out["messages"][-1].content == "answer"
    assert _turn_record(out) == {"tasks": [], "unanswered": [], "job_ids": [], "shown_jobs": []}
