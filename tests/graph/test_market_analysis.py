"""A Market Analysis Task hands its completed question to market statistics instead of searching (ADR 0001)."""
from core.graph.state import TaskDecision
from tests.graph.fakes import _context_text, _run


def test_market_analysis_passes_the_completed_question_to_market_statistics():
    d = TaskDecision(intent="market_analysis", search_query="how many remote data engineer jobs are there?")
    _, _, retriever, llm, market = _run(d)
    assert market.questions == ["how many remote data engineer jobs are there?"]
    assert not retriever.job_calls
    assert "postings: 42" in _context_text(llm)
