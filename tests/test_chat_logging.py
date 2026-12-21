"""Pins chat request logging (#25): one POST /chat can be followed in the log from start to end under
its request id: the request, its classification into Tasks, each Task's retrieval (Tasks run in
parallel), answer generation and the total graph time. Full message and Task text only at DEBUG;
Resume content never.

Drives the real app through TestClient without its lifespan: the session store, Resume lookups and
MilvusRetriever are replaced, and the chat graph is built from the fakes in tests/graph/fakes.py.
"""
import logging
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.routes.chat as chat_route
from api.deps import Identity, get_identity
from core.graph.filters import JobFilters
from core.graph.graph import build_chat_graph
from core.graph.state import MessageDecision, TaskDecision, UnansweredPartDecision
from core.logging_config import configure_logging
from core.retrieval_config import AnswerSettings
from db.session import get_db
from main import app
from tests.graph.fakes import RESUME_MD, FakeClassifier, FakeLLM, FakeMarket, FakeRetriever

RESUME_ID = "res-42"
COMPOUND = MessageDecision(
    tasks=[TaskDecision(intent="job_search", search_query="backend jobs in Toronto",
                        filters=JobFilters(location="Toronto"), target_role="backend"),
           TaskDecision(intent="resume_lookup", search_query="what was my last job")],
    unanswered=[UnansweredPartDecision(text="which skills do those jobs need most")])
MESSAGE = ("what was my last job, and are there backend jobs in Toronto, "
           "and which skills do those jobs need most")


@pytest.fixture
def chat(monkeypatch):
    """POST /chat with fakes in place of every service; `resume` is the Active Resume row or None."""

    def post(decision=COMPOUND, message=MESSAGE, resume=SimpleNamespace(id=RESUME_ID, content=RESUME_MD),
             history=None, answer=None):
        async def get_session(db, session_id, identity):
            return history

        async def get_resume(identity, db):
            return resume

        async def get_latest_resume(identity, db):
            return None

        async def save_history(*args):
            return None

        monkeypatch.setattr(chat_route, "get_session", get_session)
        monkeypatch.setattr(chat_route, "get_resume", get_resume)
        monkeypatch.setattr(chat_route, "get_latest_resume", get_latest_resume)
        monkeypatch.setattr(chat_route, "save_history", save_history)
        monkeypatch.setattr(chat_route, "MilvusRetriever", lambda *args: FakeRetriever())
        graph = build_chat_graph(classify=FakeClassifier(decision), llm=FakeLLM(), market=FakeMarket(),
                                 answer=answer)
        monkeypatch.setattr(app.state, "chat_graph", graph, raising=False)
        monkeypatch.setattr(app.state, "embedder", None, raising=False)
        monkeypatch.setattr(app.state, "milvus", None, raising=False)
        app.dependency_overrides[get_db] = lambda: None
        app.dependency_overrides[get_identity] = lambda: Identity(user_id=None, anon_id="anon-1")
        try:
            response = TestClient(app).post("/chat", json={"message": message, "session_id": "s-1"})
        finally:
            app.dependency_overrides.clear()
        assert response.status_code == 200, response.text
        return response.headers["X-Request-ID"]

    return post


def _lines(log_output, request_id):
    return [l for l in log_output.getvalue().splitlines() if f"[{request_id}]" in l]


def test_the_request_start_names_session_history_active_resume_and_message(log_output, chat):
    request_id = chat()

    start = next(l for l in _lines(log_output, request_id) if "chat request" in l)
    assert "session=s-1" in start
    assert "history=0" in start
    assert f"active_resume={RESUME_ID}" in start
    assert "what was my last job" in start


def test_classification_names_each_task_its_intent_target_role_and_the_unanswered_parts(log_output, chat):
    request_id = chat()

    lines = _lines(log_output, request_id)
    summary = next(l for l in lines if "classified" in l)
    assert re.search(r"classified 2 Tasks, 1 Unanswered Part in \d+ms$", summary)
    task_1 = next(l for l in lines if "Task 1/2" in l and "job_search" in l and "retrieved" not in l)
    assert "'backend jobs in Toronto'" in task_1
    assert "target_role='backend'" in task_1
    assert any("Task 2/2" in l and "resume_lookup" in l and "'what was my last job'" in l for l in lines)
    assert any("Unanswered Part (dependent): 'which skills do those jobs need most'" in l for l in lines)


def test_each_task_logs_its_filters_result_count_and_duration_under_the_request_id(log_output, chat):
    request_id = chat()

    lines = _lines(log_output, request_id)
    assert any(re.search(r"Task 1 job_search retrieved 1 Job Posting in \d+ms, "
                         r"filters=\{'location': 'Toronto'\}$", l) for l in lines)
    assert any(re.search(r"Task 2 resume_lookup retrieved 1 Resume Chunk in \d+ms$", l) for l in lines)


def test_a_market_analysis_task_logs_the_size_of_its_statistics(log_output, chat):
    request_id = chat(decision=MessageDecision(tasks=[TaskDecision(intent="market_analysis",
                                                                   search_query="top skills for data jobs")]),
                      message="top skills for data jobs")

    assert any(re.search(r"Task 1 market_analysis retrieved market statistics \(12 chars\) in \d+ms$", l)
               for l in _lines(log_output, request_id))


def test_a_task_without_an_active_resume_logs_why_it_was_not_retrieved(log_output, chat):
    request_id = chat(decision=MessageDecision(tasks=[TaskDecision(intent="resume_match",
                                                                   search_query="jobs that fit me")]),
                      message="jobs that fit me", resume=None)

    lines = _lines(log_output, request_id)
    assert any("active_resume=none" in l for l in lines)
    assert any("Task 1 resume_match not retrieved: no Active Resume" in l for l in lines)


def test_answer_generation_and_the_whole_graph_log_their_duration_last(log_output, chat):
    request_id = chat()

    lines = _lines(log_output, request_id)
    answer = next(i for i, l in enumerate(lines) if re.search(r"answered in 1 batch in \d+ms$", l))
    end = next(i for i, l in enumerate(lines) if re.search(r"chat graph finished in \d+ms$", l))
    retrievals = [i for i, l in enumerate(lines) if " retrieved " in l]
    assert max(retrievals) < answer < end


def test_debug_shows_the_full_message_and_never_resume_content(monkeypatch, log_output, chat):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    configure_logging(stream=log_output)
    long_message = "backend jobs " + "in Toronto " * 30 + "that match my resume"
    decision = MessageDecision(tasks=[
        TaskDecision(intent="resume_match", search_query=long_message, target_role="backend"),
        TaskDecision(intent="resume_lookup", search_query="what was my last job"),
        TaskDecision(intent="job_search", search_query="data jobs"),
        TaskDecision(intent="job_search", search_query="ml jobs")])

    request_id = chat(decision=decision, message=long_message, answer=AnswerSettings(batch_size=2, task_limit=15))

    output = log_output.getvalue()
    assert long_message in output
    start = next(l for l in _lines(log_output, request_id) if "chat request" in l)
    assert long_message not in start
    for resume_text in ("JANE DOE", "jane@example.com", "Built the billing service", "Built billing."):
        assert resume_text not in output
    assert re.search(r"answered in 2 batches in \d+ms$", output, re.M)
