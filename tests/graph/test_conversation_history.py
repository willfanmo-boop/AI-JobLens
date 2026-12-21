"""The Turn Record each answer stores, which the classifier later reads to resolve follow-ups
(see test_classifier.py)."""
from core.graph.filters import JobFilters
from core.graph.state import MessageDecision, TaskDecision
from tests.graph.fakes import FakeRetriever, _job, _run, _turn_record


def test_answer_records_how_the_turn_was_resolved_for_follow_ups():
    d = TaskDecision(intent="job_search", search_query="go jobs in Toronto",
                       filters=JobFilters(location="Toronto"))
    out, *_ = _run(d)
    resolved = _turn_record(out)
    assert resolved == {"tasks": [{"intent": "job_search", "search_query": "go jobs in Toronto",
                                   "filters": {"location": "Toronto"}, "target_role": None}],
                        "unanswered": [], "job_ids": ["7"],
                        "shown_jobs": [{"job_id": "7", "title": "Backend Engineer"}]}


def test_answer_records_its_shown_job_postings_with_titles_numbered_across_tasks():
    d = MessageDecision(tasks=[TaskDecision(intent="job_search", search_query="backend jobs"),
                               TaskDecision(intent="job_search", search_query="frontend jobs")])
    retriever = FakeRetriever(job_responses=[[_job("7", "Backend Engineer")],
                                             [_job("9", "Frontend Developer"), _job("4", None)]])
    out, *_ = _run(d, retriever=retriever)
    assert _turn_record(out)["shown_jobs"] == [{"job_id": "7", "title": "Backend Engineer"},
                                               {"job_id": "9", "title": "Frontend Developer"},
                                               {"job_id": "4", "title": None}]
