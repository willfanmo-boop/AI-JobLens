"""The Phase 3 chat StateGraph (core/graph) with fake classifier, retriever, LLM and market.

No Milvus, no OpenAI: these pin the routing and the fixed order of steps (ADR 0001).
"""
import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from core.graph.classify import format_transcript
from core.graph.filters import JobFilters
from core.graph.graph import build_chat_graph
from core.graph.state import (ActiveResume, ChatContext, JobHit, MessageDecision, ResumeSnippet, TaskDecision,
                              UnansweredPartDecision)
from core.retrieval_config import AnswerSettings, load_retrieval_config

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
    def __init__(self, decision: TaskDecision | MessageDecision):
        # a lone TaskDecision is a one-Task message
        if isinstance(decision, TaskDecision):
            decision = MessageDecision(tasks=[decision])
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


def _run(decision, *, resume=None, processing=False, retriever=None, history=None, answer=None, llm=None):
    classifier, market = FakeClassifier(decision), FakeMarket()
    llm = llm or FakeLLM()
    retriever = retriever or FakeRetriever()
    graph = build_chat_graph(classify=classifier, llm=llm, market=market, answer=answer)
    ctx = ChatContext(retriever=retriever, resume=resume, resume_processing=processing)
    messages = (history or []) + [HumanMessage(content="the question")]
    out = asyncio.run(graph.ainvoke({"messages": messages}, context=ctx))
    return out, classifier, retriever, llm, market


def _context_text(llm):
    return "\n".join(str(m.content) for m in llm.calls[0])


def _turn_record(out):
    """How the turn was resolved, as recorded on its answer for follow-ups."""
    return out["messages"][-1].additional_kwargs["retrieval"]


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


@pytest.mark.parametrize("intent", ["resume_match", "resume_lookup"])
def test_without_a_resume_asks_for_an_upload_and_skips_retrieval_and_llm(intent):
    out, _, retriever, llm, _ = _run(TaskDecision(intent=intent, search_query="q"))
    assert not retriever.job_calls and not retriever.resume_calls and not llm.calls
    assert "upload" in out["messages"][-1].content.lower()


@pytest.mark.parametrize("intent", ["resume_match", "resume_lookup"])
def test_while_the_first_resume_is_processing_says_so(intent):
    out, _, retriever, llm, _ = _run(TaskDecision(intent=intent, search_query="q"), processing=True)
    assert not retriever.job_calls and not retriever.resume_calls and not llm.calls
    assert "processing" in out["messages"][-1].content.lower()


def test_processing_upload_does_not_hide_an_existing_active_resume():
    d = TaskDecision(intent="resume_match", search_query="q")
    _, _, retriever, llm, _ = _run(d, resume=ActiveResume(id="r1", content=RESUME_MD), processing=True)
    assert retriever.job_calls and llm.calls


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


RESUME = ActiveResume(id="r1", content=RESUME_MD)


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


def test_job_postings_are_numbered_from_one_in_the_answer_context_and_recorded_in_display_order():
    d = TaskDecision(intent="job_search", search_query="backend jobs")
    out, _, _, llm, _ = _run(d, retriever=FakeRetriever(jobs=[_job("7", "Backend Engineer"), _job("9", "Go Developer")]))
    context = _context_text(llm)
    assert "[1] Backend Engineer" in context and "[2] Go Developer" in context
    assert context.index("[1] Backend Engineer") < context.index("[2] Go Developer")
    assert _turn_record(out)["job_ids"] == ["7", "9"]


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


def test_a_message_classified_into_no_tasks_still_gets_an_answer_without_retrieval():
    out, _, retriever, llm, market = _run(MessageDecision(tasks=[]))
    assert not retriever.job_calls and not retriever.resume_calls and not market.questions
    assert len(llm.calls) == 1
    assert out["messages"][-1].content == "answer"
    assert _turn_record(out) == {"tasks": [], "unanswered": [], "job_ids": [], "shown_jobs": []}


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


def _job_searches(*queries):
    return MessageDecision(tasks=[TaskDecision(intent="job_search", search_query=q) for q in queries])


def test_tasks_beyond_the_hard_limit_are_not_retrieved_and_become_over_limit_unanswered_parts():
    decision = _job_searches("backend jobs", "data jobs", "ml jobs", "devops jobs")
    out, _, retriever, llm, _ = _run(decision, answer=AnswerSettings(batch_size=5, task_limit=3))
    assert [q for q, *_ in retriever.job_calls] == ["backend jobs", "data jobs", "ml jobs"]
    record = _turn_record(out)
    assert [t["search_query"] for t in record["tasks"]] == ["backend jobs", "data jobs", "ml jobs"]
    assert record["unanswered"] == [{"text": "devops jobs", "reason": "over_limit"}]
    context = str(llm.calls[0][-1].content)
    assert "devops jobs" in context[context.index("Unanswered Parts"):]


class JobsPerQueryRetriever(FakeRetriever):
    """Each job search returns the postings listed for its query, so parallel calls can't swap them."""

    def __init__(self, by_query):
        super().__init__()
        self.by_query = by_query

    async def search_jobs(self, query, filters, settings, job_ids=None):
        self.job_calls.append((query, filters, settings, job_ids))
        return self.by_query[query]


class BatchLLM(FakeLLM):
    """Answers each batch with the first Search Query it sees; the first batch answers last, so the
    reply's order can't come from completion order."""

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        context = str(messages[-1].content)
        if "backend jobs" in context:
            await asyncio.sleep(0.05)
            return AIMessage(content="answer for backend")
        return AIMessage(content="answer for ml")


def _batch_contexts(llm):
    return [str(call[-1].content) for call in llm.calls]


THREE_SEARCHES = {"backend jobs": [_job("a"), _job("b")], "data jobs": [_job("c")], "ml jobs": [_job("d")]}


def test_with_batch_size_2_three_tasks_are_answered_in_two_batches_joined_in_task_order():
    retriever = JobsPerQueryRetriever(THREE_SEARCHES)
    out, _, retriever, llm, _ = _run(_job_searches("backend jobs", "data jobs", "ml jobs"), retriever=retriever,
                                     answer=AnswerSettings(batch_size=2, task_limit=15), llm=BatchLLM())
    assert len(retriever.job_calls) == 3
    assert len(llm.calls) == 2
    first, second = sorted(_batch_contexts(llm), key=lambda c: "ml jobs" in c)
    assert "backend jobs" in first and "data jobs" in first and "ml jobs" not in first
    assert "ml jobs" in second and "backend jobs" not in second
    # numbering continues: the first batch shows [1]..[3], the second starts at [4]
    assert "[3] " in first and "job_id: c" in first
    assert "[4] " in second and "job_id: d" in second and "[1] " not in second
    # Part numbers count across the whole message
    assert "Part 3 of 3" in second
    # only the first batch writes the reply's opening
    assert "write its opening" in first and "write its opening" not in second
    assert "do not" in second[:second.index("Part 3 of 3")].lower()
    assert out["messages"][-1].content == "answer for backend\n\nanswer for ml"
    assert out["last_job_ids"] == ["a", "b", "c", "d"]
    assert _turn_record(out)["job_ids"] == ["a", "b", "c", "d"]


def test_unanswered_parts_are_listed_only_in_the_last_batch():
    decision = _job_searches("backend jobs", "data jobs", "ml jobs", "devops jobs")
    decision.unanswered = [UnansweredPartDecision(text="which of those pay most?")]
    out, _, _, llm, _ = _run(decision, retriever=JobsPerQueryRetriever(THREE_SEARCHES),
                             answer=AnswerSettings(batch_size=2, task_limit=3), llm=BatchLLM())
    first, second = sorted(_batch_contexts(llm), key=lambda c: "ml jobs" in c)
    assert "Unanswered Parts" not in first
    section = second[second.index("Unanswered Parts"):]
    assert "which of those pay most?" in section and "devops jobs" in section
    assert _turn_record(out)["unanswered"] == [{"text": "which of those pay most?", "reason": "dependent"},
                                               {"text": "devops jobs", "reason": "over_limit"}]


def test_with_at_most_batch_size_tasks_there_is_one_answer_call_with_no_batch_notes():
    out, _, _, llm, _ = _run(_job_searches("backend jobs", "data jobs"),
                             answer=AnswerSettings(batch_size=2, task_limit=15))
    assert len(llm.calls) == 1
    context = _context_text(llm)
    assert "Part 1 of 2" in context and "Part 2 of 2" in context
    assert "opening" not in context
    assert out["messages"][-1].content == "answer"


def test_a_batch_of_only_fixed_replies_still_goes_to_the_llm_so_the_first_batch_writes_the_opening():
    # no Active Resume: the first batch is two fixed replies, but it must still write the opening
    decision = MessageDecision(tasks=[TaskDecision(intent="resume_match", search_query="jobs for me"),
                                      TaskDecision(intent="resume_lookup", search_query="my last job"),
                                      TaskDecision(intent="job_search", search_query="ml jobs")])
    _, _, _, llm, _ = _run(decision, answer=AnswerSettings(batch_size=2, task_limit=15))
    assert len(llm.calls) == 2
    first = next(c for c in _batch_contexts(llm) if "jobs for me" in c)
    assert "write its opening" in first and "upload your resume" in first.lower()
