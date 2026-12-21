"""Pins request-scoped logging (#24): every request gets a request id, returned as
`X-Request-ID` and carried by every log line written while serving it, and each
request logs one line with its method, path, status and duration.

Drives the real app through TestClient without entering its lifespan, so it needs
no services; log output is read from the stream `configure_logging` writes to.
"""
import io
import logging
import re

import pytest
from fastapi.testclient import TestClient

from core.logging_config import NOISY_LOGGERS, UVICORN_LOGGERS, configure_logging
from main import app


@pytest.fixture
def log_output():
    """Configure logging onto an in-memory stream; restore every logger it touches."""
    names = ["", *UVICORN_LOGGERS, *NOISY_LOGGERS]
    saved = {
        n: (logging.getLogger(n).handlers[:], logging.getLogger(n).level, logging.getLogger(n).propagate)
        for n in names
    }
    stream = io.StringIO()
    configure_logging(stream=stream)
    yield stream
    for n, (handlers, level, propagate) in saved.items():
        logger = logging.getLogger(n)
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def test_response_and_request_line_carry_the_same_request_id(log_output):
    response = TestClient(app).get("/health")

    request_id = response.headers["X-Request-ID"]
    assert request_id
    lines = [l for l in log_output.getvalue().splitlines() if "GET /health" in l]
    assert len(lines) == 1
    assert re.match(
        rf"\d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{{3}} INFO +\[{re.escape(request_id)}\] ",
        lines[0],
    )
    assert re.search(r"GET /health 200 \d+ms$", lines[0])


def test_an_incoming_request_id_is_reused(log_output):
    response = TestClient(app).get("/health", headers={"X-Request-ID": "client-7f3a"})

    assert response.headers["X-Request-ID"] == "client-7f3a"
    assert "[client-7f3a] api.middleware: GET /health 200" in log_output.getvalue()


@pytest.fixture
def logging_app():
    """An app whose routes log through a module logger, as existing modules do."""
    from fastapi import BackgroundTasks, FastAPI

    from api.middleware import RequestLoggingMiddleware

    module_logger = logging.getLogger("core.example")
    probe = FastAPI()
    probe.add_middleware(RequestLoggingMiddleware)

    @probe.get("/logs")
    async def logs():
        module_logger.info("matched 3 Job Postings")
        return {}

    @probe.get("/fails")
    async def fails():
        raise RuntimeError("Milvus went away")

    @probe.post("/ingest", status_code=202)
    async def ingest(background_tasks: BackgroundTasks):
        def ingest_resume():
            module_logger.info("Resume ingest started")
            raise RuntimeError("MinerU timed out")

        background_tasks.add_task(ingest_resume)
        return {}

    return TestClient(probe)


def test_a_module_log_line_carries_the_request_id(log_output, logging_app):
    response = logging_app.get("/logs")

    request_id = response.headers["X-Request-ID"]
    assert f"[{request_id}] core.example: matched 3 Job Postings" in log_output.getvalue()


def test_lines_outside_a_request_carry_a_dash(log_output):
    logging.getLogger("core.example").info("Milvus ready.")

    assert "[-] core.example: Milvus ready." in log_output.getvalue()


def test_an_unhandled_exception_is_logged_with_its_traceback_under_the_request_id(
    log_output, logging_app
):
    response = logging_app.get("/fails")

    assert response.status_code == 500
    request_id = response.headers["X-Request-ID"]
    output = log_output.getvalue()
    assert f"ERROR [{request_id}] api.middleware: Unhandled exception in GET /fails" in output
    assert "Traceback (most recent call last)" in output
    assert "RuntimeError: Milvus went away" in output
    assert f"[{request_id}] api.middleware: GET /fails 500" in output


def test_background_work_logs_after_the_request_line_and_its_failure_keeps_the_id(
    log_output, logging_app
):
    response = logging_app.post("/ingest")

    assert response.status_code == 202
    request_id = response.headers["X-Request-ID"]
    lines = log_output.getvalue().splitlines()
    request_line = next(i for i, l in enumerate(lines) if "POST /ingest 202" in l)
    ingest_line = next(i for i, l in enumerate(lines) if "Resume ingest started" in l)
    assert request_line < ingest_line
    assert f"ERROR [{request_id}] api.middleware: Unhandled exception in POST /ingest" in (
        log_output.getvalue()
    )
    assert "[-]" not in log_output.getvalue()


def test_an_unknown_log_level_falls_back_to_info(monkeypatch, log_output):
    monkeypatch.setenv("LOG_LEVEL", "VERBOSE")

    configure_logging(stream=log_output)

    assert logging.getLogger().level == logging.INFO
    assert "Unknown LOG_LEVEL 'VERBOSE'" in log_output.getvalue()
