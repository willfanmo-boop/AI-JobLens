"""A Job Search Task searches Job Postings with its Search Query, Job Filters and Job Search weights (ADR 0001)."""
from core.graph.filters import JobFilters
from core.graph.state import TaskDecision
from tests.graph.fakes import CFG, FakeRetriever, _context_text, _job, _run, _turn_record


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


def test_a_job_search_with_no_matching_job_postings_is_still_answered_by_the_llm():
    d = TaskDecision(intent="job_search", search_query="underwater basket weaving")
    out, _, _, llm, _ = _run(d, retriever=FakeRetriever(jobs=[]))
    assert llm.calls and "No matching job postings" in _context_text(llm)
    assert _turn_record(out)["job_ids"] == []


def test_job_postings_are_numbered_from_one_in_the_answer_context_and_recorded_in_display_order():
    d = TaskDecision(intent="job_search", search_query="backend jobs")
    retriever = FakeRetriever(jobs=[_job("7", "Backend Engineer"), _job("9", "Go Developer")])
    out, _, _, llm, _ = _run(d, retriever=retriever)
    context = _context_text(llm)
    assert "[1] Backend Engineer" in context and "[2] Go Developer" in context
    assert context.index("[1] Backend Engineer") < context.index("[2] Go Developer")
    assert _turn_record(out)["job_ids"] == ["7", "9"]
