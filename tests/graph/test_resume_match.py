"""A Resume Match Task searches Job Postings with the Active Resume itself, never the question (ADR 0001).

Without an Active Resume: test_active_resume.py; with a Target Role: test_target_role.py.
"""
from core.graph.filters import JobFilters
from core.graph.state import ActiveResume, TaskDecision
from tests.graph.fakes import CFG, RESUME_MD, _run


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
