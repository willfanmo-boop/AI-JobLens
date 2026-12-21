"""Pins Resume ingest logging (#26): one POST /resume/upload can be followed in the log to completion or
failure under the request id of the upload, though the ingest runs as a background task after the
response: upload received, MinerU parse, Chunks inserted, Active Resume switch, cleanup of replaced
Resumes. Resume content and the file name are never logged (ids, sizes and counts only).

Drives the real app through TestClient without its lifespan: MinerU, the embedder, Milvus, storage and
the MySQL calls are replaced by fakes.
"""
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.routes.resume as resume_route
import core.rag.resume_indexer as resume_indexer
from api.deps import Identity, get_identity
from core.embedding import Embedding
from core.ingest.mineru_client import MinerUError, ParseResult
from db.crud import ResumeRef
from db.session import get_db
from main import app
from tests.graph.fakes import RESUME_MD

PDF = b"%PDF-1.4 fake resume bytes"


class FakeParser:
    def __init__(self, error: Exception | None = None):
        self.error = error

    async def parse(self, filename, content):
        if self.error:
            raise self.error
        return ParseResult(RESUME_MD, "agent", 1.25)


class FakeEmbedder:
    dim = 2

    def embed(self, texts):
        return [Embedding(dense=[0.1, 0.2], sparse={1: 0.5}) for _ in texts]


class FakeMilvus:
    def insert(self, collection, rows):
        return {"insert_count": len(rows)}

    def delete(self, collection, **kwargs):
        return {"delete_count": 1}


class FakeStorage:
    def put(self, key, content, content_type):
        pass

    def delete(self, key):
        pass


class FakeDb:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
def upload(monkeypatch):
    """POST /resume/upload with fakes for every service; returns (response, request id)."""

    def post(parser=None, replaced=(ResumeRef("res-old", "files/res-old.pdf"),), filename="Jane Doe CV.pdf"):
        async def create_resume(*args):
            return None

        async def activate_resume(db, resume_id, content, chunks, parser_name):
            return list(replaced)

        async def mark_resume_failed(db, resume_id, error):
            return "files/new.pdf"

        async def delete_resume_rows(db, ids):
            return None

        monkeypatch.setattr(resume_route, "create_resume", create_resume)
        monkeypatch.setattr(resume_indexer, "MinerUClient", lambda: parser or FakeParser())
        monkeypatch.setattr(resume_indexer, "AsyncSessionLocal", FakeDb)
        monkeypatch.setattr(resume_indexer, "activate_resume", activate_resume)
        monkeypatch.setattr(resume_indexer, "mark_resume_failed", mark_resume_failed)
        monkeypatch.setattr(resume_indexer, "delete_resume_rows", delete_resume_rows)
        monkeypatch.setattr(app.state, "storage", FakeStorage(), raising=False)
        monkeypatch.setattr(app.state, "embedder", FakeEmbedder(), raising=False)
        monkeypatch.setattr(app.state, "milvus", FakeMilvus(), raising=False)
        app.dependency_overrides[get_db] = lambda: None
        app.dependency_overrides[get_identity] = lambda: Identity(user_id=None, anon_id="anon-1")
        try:
            response = TestClient(app).post(
                "/resume/upload", files={"file": (filename, PDF, "application/pdf")})
        finally:
            app.dependency_overrides.clear()
        assert response.status_code == 202, response.text
        return response.json()["resume_id"], response.headers["X-Request-ID"]

    return post


def _lines(log_output, request_id):
    return [l for l in log_output.getvalue().splitlines() if f"[{request_id}]" in l]


def test_the_upload_logs_its_resume_id_file_type_and_size(log_output, upload):
    resume_id, request_id = upload()

    assert any(f"Resume upload received: resume={resume_id} type=pdf size={len(PDF)} bytes" in l
               for l in _lines(log_output, request_id))


def test_a_successful_ingest_logs_each_stage_in_order_under_the_upload_request_id(log_output, upload):
    resume_id, request_id = upload()

    lines = _lines(log_output, request_id)

    def at(pattern):
        return next(i for i, l in enumerate(lines) if re.search(pattern, l))

    request_line = at(r"POST /resume/upload 202")
    parsed = at(rf"Resume {resume_id} parsed by MinerU agent in 1\.2s")
    chunked = at(rf"Resume {resume_id}: 3 Chunks embedded and inserted in \d+ms$")
    active = at(rf"Resume {resume_id} is now the Active Resume, replacing 1 Resume, after \d+ms$")
    cleaned = at(r"Removed 1 replaced Resume: \['res-old'\]$")
    assert request_line < parsed < chunked < active < cleaned
    assert "[-]" not in log_output.getvalue()


def test_a_failed_ingest_logs_the_failure_under_the_upload_request_id(log_output, upload):
    resume_id, request_id = upload(parser=FakeParser(MinerUError("MinerU timed out after 300s")))

    lines = _lines(log_output, request_id)
    assert any(f"ERROR [{request_id}] core.rag.resume_indexer: Resume {resume_id} failed" in l for l in lines)
    assert "MinerUError: MinerU timed out after 300s" in log_output.getvalue()
    assert not any("Active Resume" in l for l in lines)


def test_resume_content_and_file_name_are_never_logged(log_output, upload):
    upload()

    output = log_output.getvalue()
    for private in ("Jane Doe CV", "JANE DOE", "jane@example.com", "Built the billing service"):
        assert private not in output
