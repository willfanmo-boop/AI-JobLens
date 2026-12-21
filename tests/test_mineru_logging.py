"""Pins MinerU parse logging (#26): which endpoint a Resume File went to, its MinerU task id, and how
polling ended (done, failed or timed out) with the number of polls.

MinerUClient runs against an httpx MockTransport answering in the shape of MinerU's agent (token-free)
endpoint, as documented at https://mineru.net/apiManage/docs (see core/ingest/mineru_client.py).
"""
import asyncio
import re

import httpx
import pytest

from core.ingest.mineru_client import MinerUClient, MinerUError

BASE = "https://mineru.test"


@pytest.fixture
def mineru(monkeypatch):
    """A MinerUClient whose HTTP calls are answered from `states`, one task state per poll."""
    real_client = httpx.AsyncClient

    def client(states, timeout=300.0):
        polls = iter(states)

        def handle(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url == f"{BASE}/api/v1/agent/parse/file":
                return httpx.Response(200, json={"code": 0, "data": {
                    "task_id": "task-7", "file_url": "https://oss.test/upload"}})
            if url == "https://oss.test/upload":
                return httpx.Response(200)
            if url == f"{BASE}/api/v1/agent/parse/task-7":
                state = next(polls)
                data = {"state": state}
                if state == "done":
                    data["markdown_url"] = "https://cdn.test/full.md"
                if state == "failed":
                    data["err_msg"] = "file is encrypted"
                return httpx.Response(200, json={"code": 0, "data": data})
            if url == "https://cdn.test/full.md":
                return httpx.Response(200, text="# Resume\n\nSome text")
            return httpx.Response(404)

        transport = httpx.MockTransport(handle)
        monkeypatch.setattr(httpx, "AsyncClient",
                            lambda *args, **kwargs: real_client(*args, transport=transport, **kwargs))
        return MinerUClient(token="", base_url=BASE, timeout=timeout, poll_interval=0)

    return client


def test_a_finished_parse_logs_the_endpoint_task_and_number_of_polls(log_output, mineru):
    asyncio.run(mineru(["pending", "running", "done"]).parse("resume.pdf", b"%PDF"))

    output = log_output.getvalue()
    assert "MinerU agent task task-7 submitted (4 bytes)" in output
    assert re.search(r"INFO .*MinerU agent task task-7 done after 3 polls in \d+\.\ds$", output, re.M)


def test_a_failed_parse_logs_minerus_reason_as_a_warning(log_output, mineru):
    with pytest.raises(MinerUError):
        asyncio.run(mineru(["failed"]).parse("resume.pdf", b"%PDF"))

    assert re.search(r"WARNING .*MinerU agent task task-7 failed after 1 poll in \d+\.\ds: file is encrypted$",
                     log_output.getvalue(), re.M)


def test_a_timed_out_parse_logs_the_last_state_as_a_warning(log_output, mineru):
    with pytest.raises(MinerUError):
        asyncio.run(mineru(["running", "running"], timeout=0).parse("resume.pdf", b"%PDF"))

    assert re.search(r"WARNING .*MinerU agent task task-7 timed out after 1 poll in \d+\.\ds "
                     r"\(last state: running\)$", log_output.getvalue(), re.M)
