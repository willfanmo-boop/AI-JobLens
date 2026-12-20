"""A Target Role narrows Resume Match to a pool ranked by the Active Resume, and is recorded for follow-ups."""
import pytest

from core.graph.filters import JobFilters
from core.graph.state import TaskDecision
from tests.graph.fakes import CFG, RESUME, FakeRetriever, _context_text, _job, _run, _turn_record


def _target_role_decision(**filters):
    return TaskDecision(intent="resume_match", search_query="data engineering jobs that match my resume",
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
    resolved = _turn_record(out)
    assert resolved == {"tasks": [{"intent": "resume_match",
                                   "search_query": "data engineering jobs that match my resume",
                                   "filters": {"is_remote": True}, "target_role": "data engineering"}],
                        "unanswered": [], "job_ids": ["1"],
                        "shown_jobs": [{"job_id": "1", "title": "Backend Engineer"}]}
    assert "Target Role applied: data engineering" in _context_text(llm)


def test_job_search_with_a_target_role_queries_with_the_search_query_and_no_pool_step():
    d = TaskDecision(intent="job_search", search_query="data engineering jobs in Toronto",
                       filters=JobFilters(location="Toronto"), target_role="data engineering")
    out, _, retriever, llm, _ = _run(d)
    # the Target Role is only recorded so it can carry over; retrieval is the usual Job Search
    assert retriever.job_calls == [("data engineering jobs in Toronto", JobFilters(location="Toronto"),
                                    CFG["job_search"], None)]
    assert _turn_record(out)["tasks"][0]["target_role"] == "data engineering"
    # the answer model must not be told a Target Role restricted these results
    assert "Target Role applied" not in _context_text(llm)


def test_target_role_is_dropped_for_intents_it_does_not_apply_to():
    d = TaskDecision(intent="market_analysis", search_query="how many data jobs?", target_role="data engineering")
    out, *_ = _run(d)
    assert _turn_record(out)["tasks"][0]["target_role"] is None
