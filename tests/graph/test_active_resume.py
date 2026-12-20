"""Resume Match and Resume Lookup without an Active Resume reply with a fixed message instead of retrieving."""
import pytest

from core.graph.state import ActiveResume, TaskDecision
from tests.graph.fakes import RESUME_MD, _run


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
