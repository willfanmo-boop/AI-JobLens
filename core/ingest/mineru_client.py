"""MinerU cloud API: Resume File -> Markdown (ADR 0002).

Two endpoints, same flow (ask for a signed upload URL -> PUT the file -> poll):
  precise  /api/v4/file-urls/batch + /api/v4/extract-results/batch/{id}
           needs MINERU_API_TOKEN; result is a zip whose full.md we read.
  agent    /api/v1/agent/parse/file + /api/v1/agent/parse/{id}
           no token, rate-limited per IP, files <= 10 MB / 20 pages; result is a
           markdown_url. Used when no token is configured (dev, validation).

Logs the MinerU task id when the file is submitted and how polling ended (done, failed or
timed out, with the number of polls), under the request id of the upload.

Docs: https://mineru.net/apiManage/docs (checked 2026-11-16).
"""
from __future__ import annotations

import asyncio
import io
import logging
import os
import time
import zipfile
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

BASE_URL = "https://mineru.net"
POLL_INTERVAL = 3.0
TIMEOUT = 300.0  # seconds, whole parse
SUPPORTED_SUFFIXES = (".pdf", ".docx", ".doc")


class MinerUError(Exception):
    """Parsing failed; the message is safe to show to the user."""


@dataclass
class ParseResult:
    markdown: str
    endpoint: str  # precise | agent
    seconds: float


class MinerUClient:
    def __init__(self, token: str | None = None, base_url: str = BASE_URL, timeout: float = TIMEOUT,
                 poll_interval: float = POLL_INTERVAL):
        self.token = token if token is not None else os.getenv("MINERU_API_TOKEN") or None
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.poll_interval = poll_interval

    @property
    def endpoint(self) -> str:
        return "precise" if self.token else "agent"

    async def parse(self, filename: str, content: bytes) -> ParseResult:
        if not filename.lower().endswith(SUPPORTED_SUFFIXES):
            raise MinerUError(f"unsupported file type: {filename}")
        if not content:
            raise MinerUError("empty file")
        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=60, headers=self._headers()) as http:
            if self.token:
                md = await self._parse_precise(http, filename, content)
            else:
                md = await self._parse_agent(http, filename, content)
        if not md.strip():
            raise MinerUError("MinerU returned an empty document")
        return ParseResult(md, self.endpoint, time.monotonic() - t0)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    # ------------------------------------------------------------- precise (token)

    async def _parse_precise(self, http: httpx.AsyncClient, filename: str, content: bytes) -> str:
        body = {"files": [{"name": filename, "is_ocr": False}], "language": "en",
                "enable_formula": False, "enable_table": True, "model_version": "pipeline"}
        data = self._data(await http.post(f"{self.base_url}/api/v4/file-urls/batch", json=body))
        batch_id, upload_url = data["batch_id"], data["file_urls"][0]
        await self._upload(upload_url, content)
        logger.info("MinerU precise task %s submitted (%d bytes)", batch_id, len(content))

        async def poll():
            data = self._data(await http.get(f"{self.base_url}/api/v4/extract-results/batch/{batch_id}"))
            return (data.get("extract_result") or [{}])[0]

        result = await self._wait(poll, f"precise task {batch_id}")
        zip_bytes = (await self._download(result["full_zip_url"]))
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
            name = next((n for n in z.namelist() if n.endswith("full.md")), None)
            if not name:
                raise MinerUError("MinerU result has no full.md")
            return z.read(name).decode("utf-8")

    # ------------------------------------------------------------- agent (no token)

    async def _parse_agent(self, http: httpx.AsyncClient, filename: str, content: bytes) -> str:
        body = {"file_name": filename, "language": "en", "is_ocr": False, "enable_formula": False,
                "enable_table": True}
        data = self._data(await http.post(f"{self.base_url}/api/v1/agent/parse/file", json=body))
        task_id = data["task_id"]
        await self._upload(data["file_url"], content)
        logger.info("MinerU agent task %s submitted (%d bytes)", task_id, len(content))

        async def poll():
            return self._data(await http.get(f"{self.base_url}/api/v1/agent/parse/{task_id}"))

        result = await self._wait(poll, f"agent task {task_id}")
        return (await self._download(result["markdown_url"])).decode("utf-8")

    # ------------------------------------------------------------- shared

    @staticmethod
    def _data(resp: httpx.Response) -> dict:
        if resp.status_code == 429:
            raise MinerUError("MinerU rate limit reached, try again later")
        if resp.status_code >= 400:
            raise MinerUError(f"MinerU HTTP {resp.status_code}")
        payload = resp.json()
        if payload.get("code") != 0:
            raise MinerUError(f"MinerU error {payload.get('code')}: {payload.get('msg')}")
        return payload["data"]

    @staticmethod
    async def _upload(url: str, content: bytes) -> None:
        # signed OSS URL: no auth header, no Content-Type
        async with httpx.AsyncClient(timeout=120) as http:
            r = await http.put(url, content=content)
        if r.status_code not in (200, 201):
            raise MinerUError(f"upload to MinerU failed: HTTP {r.status_code}")

    @staticmethod
    async def _download(url: str) -> bytes:
        async with httpx.AsyncClient(timeout=120, follow_redirects=True) as http:
            r = await http.get(url)
        if r.status_code != 200:
            raise MinerUError(f"downloading MinerU result failed: HTTP {r.status_code}")
        return r.content

    async def _wait(self, poll, label: str) -> dict:
        """Poll until MinerU is done; logs how polling ended. `label` names the MinerU endpoint and
        its task id, e.g. `agent task 42`."""
        started = time.monotonic()
        deadline = started + self.timeout
        polls = 0
        while True:
            result = await poll()
            polls += 1
            state = result.get("state")
            took = f"{polls} poll{'' if polls == 1 else 's'} in {time.monotonic() - started:.1f}s"
            if state == "done":
                logger.info("MinerU %s done after %s", label, took)
                return result
            if state == "failed":
                reason = result.get("err_msg") or "unknown error"
                logger.warning("MinerU %s failed after %s: %s", label, took, reason)
                raise MinerUError(f"MinerU could not parse the file: {reason}")
            if time.monotonic() > deadline:
                logger.warning("MinerU %s timed out after %s (last state: %s)", label, took, state)
                raise MinerUError(f"MinerU timed out after {self.timeout:.0f}s (last state: {state})")
            await asyncio.sleep(self.poll_interval)
