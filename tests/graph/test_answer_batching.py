"""Tasks are answered in batches of `batch_size` LLM calls whose replies are joined in Task order."""
import asyncio

from langchain_core.messages import AIMessage

from core.graph.state import MessageDecision, TaskDecision, UnansweredPartDecision
from core.retrieval_config import AnswerSettings
from tests.graph.fakes import FakeLLM, FakeRetriever, _context_text, _job, _job_searches, _run, _turn_record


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
