"""A message of several Tasks, or of none: each Task retrieves on its own, Job Postings are numbered in Task order, and
Dependent and over-limit parts become Unanswered Parts (#11); a dependent part that is the whole
message is dropped, since a message cannot depend on itself (#21)."""
import asyncio
import logging

from core.graph.filters import JobFilters
from core.graph.state import MessageDecision, TaskDecision, UnansweredPartDecision
from core.retrieval_config import AnswerSettings
from tests.graph.fakes import (CFG, RESUME, FakeRetriever, _context_text, _job, _job_searches, _run,
                               _turn_record)


def test_two_tasks_of_different_intents_each_retrieve_and_the_answer_llm_is_called_once():
    d = MessageDecision(tasks=[
        TaskDecision(intent="resume_lookup", search_query="what was my last job?"),
        TaskDecision(intent="job_search", search_query="backend jobs in Toronto",
                     filters=JobFilters(location="Toronto"), target_role="backend"),
    ])
    out, _, retriever, llm, _ = _run(d, resume=RESUME)
    assert retriever.resume_calls == [("what was my last job?", CFG["resume_lookup"])]
    assert retriever.job_calls == [("backend jobs in Toronto", JobFilters(location="Toronto"),
                                    CFG["job_search"], None)]
    assert len(llm.calls) == 1
    context = _context_text(llm)
    assert "Built billing." in context and "https://jobs.example/7" in context
    assert out["messages"][-1].content == "answer"


class SlowFirstRetriever(FakeRetriever):
    """Answers each job search by its query; the first-sent Task's search finishes last."""

    def __init__(self, by_query, slow_query):
        super().__init__()
        self.by_query, self.slow_query, self.finished = by_query, slow_query, []

    async def search_jobs(self, query, filters, settings, job_ids=None):
        self.job_calls.append((query, filters, settings, job_ids))
        await asyncio.sleep(0.05 if query == self.slow_query else 0)
        self.finished.append(query)
        return self.by_query[query]


def _two_searches():
    return MessageDecision(tasks=[
        TaskDecision(intent="job_search", search_query="backend jobs in Toronto",
                     filters=JobFilters(location="Toronto")),
        TaskDecision(intent="job_search", search_query="data jobs in Vancouver",
                     filters=JobFilters(location="Vancouver"), target_role="data"),
    ])


def test_two_job_searches_with_different_locations_each_search_with_their_own_location():
    _, _, retriever, llm, _ = _run(_two_searches())
    assert sorted((q, f.location) for q, f, _, _ in retriever.job_calls) == [
        ("backend jobs in Toronto", "Toronto"), ("data jobs in Vancouver", "Vancouver")]
    assert len(llm.calls) == 1


def test_job_postings_are_numbered_across_tasks_in_task_order_even_when_tasks_finish_out_of_order():
    retriever = SlowFirstRetriever({
        "backend jobs in Toronto": [_job("1", "Backend Engineer"), _job("2", "Go Developer")],
        "data jobs in Vancouver": [_job("3", "Data Engineer"), _job("4", "ETL Developer")],
    }, slow_query="backend jobs in Toronto")
    out, _, _, llm, _ = _run(_two_searches(), retriever=retriever)
    # the Vancouver search finished first, yet the Toronto Task keeps its place
    assert retriever.finished == ["data jobs in Vancouver", "backend jobs in Toronto"]
    context = _context_text(llm)
    numbered = ["[1] Backend Engineer", "[2] Go Developer", "[3] Data Engineer", "[4] ETL Developer"]
    positions = [context.index(n) for n in numbered]
    assert positions == sorted(positions)
    assert "[1] Data Engineer" not in context
    assert out["last_job_ids"] == ["1", "2", "3", "4"]
    assert _turn_record(out)["job_ids"] == ["1", "2", "3", "4"]


def test_the_turn_record_lists_every_task():
    out, *_ = _run(_two_searches())
    assert _turn_record(out)["tasks"] == [
        {"intent": "job_search", "search_query": "backend jobs in Toronto",
         "filters": {"location": "Toronto"}, "target_role": None},
        {"intent": "job_search", "search_query": "data jobs in Vancouver",
         "filters": {"location": "Vancouver"}, "target_role": "data"},
    ]


def test_resume_match_without_a_resume_does_not_block_a_job_search_in_the_same_message():
    d = MessageDecision(tasks=[
        TaskDecision(intent="resume_match", search_query="jobs that match my resume"),
        TaskDecision(intent="job_search", search_query="backend jobs in Toronto",
                     filters=JobFilters(location="Toronto")),
    ])
    out, _, retriever, llm, _ = _run(d)
    # only the Job Search retrieved; the Resume Match Task's upload message goes to the answer LLM
    assert [q for q, *_ in retriever.job_calls] == ["backend jobs in Toronto"]
    assert len(llm.calls) == 1
    context = _context_text(llm)
    assert "upload your resume" in context.lower() and "https://jobs.example/7" in context
    assert out["messages"][-1].content == "answer"


def test_when_every_task_has_a_fixed_reply_the_turn_answers_without_the_llm():
    d = MessageDecision(tasks=[TaskDecision(intent="resume_match", search_query="jobs for me"),
                               TaskDecision(intent="resume_lookup", search_query="my last job?")])
    out, _, retriever, llm, _ = _run(d)
    assert not llm.calls and not retriever.job_calls and not retriever.resume_calls
    assert out["messages"][-1].content.lower().count("upload") == 1


def _resume_match_with_a_dependent_part():
    # "jobs that match my resume, and which skills do those jobs require most?"
    return MessageDecision(
        tasks=[TaskDecision(intent="resume_match", search_query="jobs that match my resume")],
        unanswered=[UnansweredPartDecision(text="which skills do those jobs require most?")])


def test_the_turn_record_stores_each_dependent_part_with_reason_dependent():
    out, *_ = _run(_resume_match_with_a_dependent_part(), resume=RESUME)
    assert _turn_record(out)["unanswered"] == [
        {"text": "which skills do those jobs require most?", "reason": "dependent"}]


def test_dependent_parts_are_listed_last_in_the_answer_context_to_be_named_and_sent_separately():
    _, _, _, llm, _ = _run(_resume_match_with_a_dependent_part(), resume=RESUME)
    context = str(llm.calls[0][-1].content)
    section = context[context.index("Unanswered Parts"):]
    assert "which skills do those jobs require most?" in section
    assert "send" in section.lower() and "separately" in section.lower()
    # after the retrieved Job Postings, as the final section
    assert context.index("https://jobs.example/7") < context.index("Unanswered Parts")


def test_a_message_with_no_dependent_parts_has_no_unanswered_parts_section():
    _, _, _, llm, _ = _run(TaskDecision(intent="job_search", search_query="backend jobs"))
    assert "Unanswered Parts" not in _context_text(llm)


def test_dependent_parts_still_reach_the_answer_llm_when_every_task_has_a_fixed_reply():
    # no Active Resume: the Resume Match Task has a fixed reply, but the dependent part must be named
    out, _, retriever, llm, _ = _run(_resume_match_with_a_dependent_part())
    assert not retriever.job_calls
    assert len(llm.calls) == 1
    context = str(llm.calls[0][-1].content)
    assert "upload your resume" in context.lower()
    assert "which skills do those jobs require most?" in context


def test_tasks_beyond_the_hard_limit_are_not_retrieved_and_become_over_limit_unanswered_parts():
    decision = _job_searches("backend jobs", "data jobs", "ml jobs", "devops jobs")
    out, _, retriever, llm, _ = _run(decision, answer=AnswerSettings(batch_size=5, task_limit=3))
    assert [q for q, *_ in retriever.job_calls] == ["backend jobs", "data jobs", "ml jobs"]
    record = _turn_record(out)
    assert [t["search_query"] for t in record["tasks"]] == ["backend jobs", "data jobs", "ml jobs"]
    assert record["unanswered"] == [{"text": "devops jobs", "reason": "over_limit"}]
    context = str(llm.calls[0][-1].content)
    assert "devops jobs" in context[context.index("Unanswered Parts"):]


def test_a_message_classified_into_no_tasks_still_gets_an_answer_without_retrieval():
    out, _, retriever, llm, market = _run(MessageDecision(tasks=[]))
    assert not retriever.job_calls and not retriever.resume_calls and not market.questions
    assert len(llm.calls) == 1
    assert out["messages"][-1].content == "answer"
    assert _turn_record(out) == {"tasks": [], "unanswered": [], "job_ids": [], "shown_jobs": []}


def _follow_up(unanswered_text):
    """A lone follow-up the classifier turned into a Task and also, wrongly, into a dependent part."""
    return MessageDecision(
        tasks=[TaskDecision(intent="job_search", search_query="backend jobs in Toronto",
                            filters=JobFilters(location="Toronto"), target_role="backend")],
        unanswered=[UnansweredPartDecision(text=unanswered_text)])


def test_a_dependent_part_that_is_the_whole_message_is_dropped_and_the_task_is_still_answered():
    out, _, retriever, llm, _ = _run(_follow_up("Any others?"), question="any others")
    assert [q for q, *_ in retriever.job_calls] == ["backend jobs in Toronto"]
    assert "Unanswered Parts" not in _context_text(llm)
    assert _turn_record(out)["unanswered"] == []


def test_dropping_a_dependent_part_that_is_the_whole_message_logs_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="core.graph.graph"):
        _run(_follow_up("还有别的推荐吗"), question="还有别的推荐吗？")
    assert "还有别的推荐吗" in caplog.text


def test_a_dependent_part_that_is_only_part_of_the_message_is_kept():
    question = "find backend jobs in Toronto, and which skills do they need most?"
    out, _, _, llm, _ = _run(_follow_up("which skills do they need most?"), question=question)
    assert _turn_record(out)["unanswered"] == [
        {"text": "which skills do they need most?", "reason": "dependent"}]
    assert "which skills do they need most?" in _context_text(llm)
