"""A Resume Lookup Task searches the Active Resume with Resume Lookup weights (ADR 0001).

Without an Active Resume: test_active_resume.py.
"""
from core.graph.state import ActiveResume, TaskDecision
from tests.graph.fakes import CFG, RESUME_MD, _context_text, _run


def test_resume_lookup_searches_the_resume_with_resume_lookup_weights():
    d = TaskDecision(intent="resume_lookup", search_query="where did I work most recently?")
    _, _, retriever, llm, _ = _run(d, resume=ActiveResume(id="r1", content=RESUME_MD))
    assert retriever.resume_calls == [("where did I work most recently?", CFG["resume_lookup"])]
    assert not retriever.job_calls
    assert "Built billing." in _context_text(llm)
