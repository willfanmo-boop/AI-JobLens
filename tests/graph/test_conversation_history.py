"""The Turn Record each answer stores, and the transcript the classifier reads to resolve follow-ups."""
from langchain_core.messages import AIMessage, HumanMessage

from core.graph.classify import format_transcript
from core.graph.filters import JobFilters
from core.graph.state import MessageDecision, TaskDecision
from tests.graph.fakes import RESUME, FakeRetriever, _job, _run, _turn_record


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


def test_classifier_sees_the_most_recent_shown_job_postings_past_a_reply_that_showed_none():
    # search, then a Resume Lookup, then "the second one": still the second posting of the search
    search, *_ = _run(TaskDecision(intent="job_search", search_query="frontend jobs"),
                      retriever=FakeRetriever(jobs=[_job("7", "Backend Engineer"), _job("9", "Frontend Developer")]))
    lookup, *_ = _run(TaskDecision(intent="resume_lookup", search_query="what was my last job?"),
                      resume=RESUME, history=search["messages"])
    transcript = format_transcript(lookup["messages"] + [HumanMessage(content="tell me about the second one")])
    search_reply, lookup_reply = transcript.split("Assistant:")[1:]
    assert "intent=job_search" in search_reply
    assert "[1] job_id=7 | Backend Engineer" in search_reply
    assert "[2] job_id=9 | Frontend Developer" in search_reply
    assert "most recent" in search_reply
    assert "intent=resume_lookup" in lookup_reply
    assert "job_id=" not in lookup_reply and "most recent" not in lookup_reply


def test_only_the_latest_reply_with_postings_is_marked_most_recent():
    first, *_ = _run(TaskDecision(intent="job_search", search_query="backend jobs"),
                     retriever=FakeRetriever(jobs=[_job("7", "Backend Engineer")]))
    second, *_ = _run(TaskDecision(intent="job_search", search_query="frontend jobs"), history=first["messages"],
                      retriever=FakeRetriever(jobs=[_job("9", "Frontend Developer")]))
    first_reply, second_reply = format_transcript(second["messages"]).split("Assistant:")[1:]
    assert "[1] job_id=7 | Backend Engineer" in first_reply and "most recent" not in first_reply
    assert "[1] job_id=9 | Frontend Developer" in second_reply and "most recent" in second_reply


def test_classifier_sees_previous_turns_with_their_resolved_query_and_filters():
    prev = AIMessage(content="Here are 5 jobs.", additional_kwargs={"retrieval": {"tasks": [{
        "intent": "job_search", "search_query": "data engineer jobs in Toronto",
        "filters": {"location": "Toronto"}, "target_role": None}], "job_ids": ["1"]}})
    history = [HumanMessage(content="data engineer jobs in Toronto"), prev]
    _, classifier, *_ = _run(TaskDecision(intent="job_search", search_query="q"), history=history)
    transcript = format_transcript(classifier.seen)
    assert "data engineer jobs in Toronto" in transcript
    assert "'location': 'Toronto'" in transcript
    assert transcript.strip().endswith("the question")


def test_classifier_sees_each_earlier_turn_s_resolved_target_role():
    prev = AIMessage(content="Here are 5 jobs.", additional_kwargs={"retrieval": {"tasks": [{
        "intent": "job_search", "search_query": "data engineering jobs in Toronto",
        "filters": {"location": "Toronto"}, "target_role": "data engineering"}], "job_ids": ["1"]}})
    history = [HumanMessage(content="data engineering jobs in Toronto"), prev]
    _, classifier, *_ = _run(TaskDecision(intent="resume_match", search_query="q"), history=history)
    assert "target_role='data engineering'" in format_transcript(classifier.seen)


def test_classifier_sees_every_task_of_an_earlier_compound_turn_so_follow_ups_can_carry_over():
    # e.g. "what about Vancouver?" after this turn refines its Job Search Task
    first, _, _, _, _ = _run(MessageDecision(tasks=[
        TaskDecision(intent="resume_lookup", search_query="what was my last job?"),
        TaskDecision(intent="job_search", search_query="data engineering jobs in Toronto",
                     filters=JobFilters(location="Toronto"), target_role="data engineering"),
    ]), resume=RESUME)
    history = first["messages"] + [HumanMessage(content="what about Vancouver?")]
    transcript = format_transcript(history)
    assert "intent=resume_lookup" in transcript and "'what was my last job?'" in transcript
    assert ("intent=job_search, search_query='data engineering jobs in Toronto', "
            "filters={'location': 'Toronto'}, target_role='data engineering'") in transcript


def test_classifier_still_reads_single_intent_records_saved_before_tasks():
    prev = AIMessage(content="Here are 5 jobs.", additional_kwargs={"retrieval": {
        "intent": "job_search", "search_query": "data engineer jobs in Toronto",
        "filters": {"location": "Toronto"}, "target_role": "data engineering", "job_ids": ["1"]}})
    transcript = format_transcript([HumanMessage(content="data engineer jobs in Toronto"), prev])
    assert ("intent=job_search, search_query='data engineer jobs in Toronto', "
            "filters={'location': 'Toronto'}, target_role='data engineering'") in transcript
