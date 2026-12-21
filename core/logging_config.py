"""Process-wide logging setup and the request id every log line carries.

`configure_logging()` is called once from `main.py`. It puts one plain-text handler
on the root logger, so every module keeps using `logging.getLogger(__name__)` and
gets the shared format without changing:

    2026-12-21 14:03:22.481 INFO  [a3f9c1] core.graph.graph: classified 2 Tasks

The request id lives in `request_id_var`, a contextvar set per request by
`api.middleware.RequestLoggingMiddleware`. Contextvars follow `asyncio` tasks and
`asyncio.to_thread`, so fanned-out work inherits the id of the request that
started it. `RequestIdFilter`, attached to the handler, copies it onto every record
(`-` outside a request).

Our code logs at `LOG_LEVEL` (default INFO); chatty third-party libraries are held
at WARNING. uvicorn's loggers lose their own handlers and propagate to root, so its
startup and error lines share the format. Its access log is held at WARNING: the
middleware's per-request line already says the same, with the request id, so
`--access-log` / `--no-access-log` have no visible effect. Under `--reload` the
reloader process never imports the app, so its few lines keep uvicorn's format.
An unknown `LOG_LEVEL` falls back to INFO with a warning rather than stopping startup.

User text (messages, Task text) is logged at INFO through `truncate`, in full only at
DEBUG; Resume content and Resume File names are never logged at any level (ids and
counts only).
"""
import logging
import os
import sys
import time
from contextvars import ContextVar
from typing import TextIO

from dotenv import load_dotenv

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-5s [%(request_id)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "openai",
    "pymilvus",
    "urllib3",
    "minio",
    "asyncmy",
    "sqlalchemy",
    "langchain",
    "langsmith",
    "FlagEmbedding",
    "sentence_transformers",
    "transformers",
    "huggingface_hub",
    "python_multipart",
    "uvicorn.access",
)
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")

# how much user text an INFO line shows
INFO_TEXT_CHARS = 200


def truncate(text: str) -> str:
    """`text` as an INFO line shows it: on one line, cut to INFO_TEXT_CHARS characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= INFO_TEXT_CHARS else text[:INFO_TEXT_CHARS] + "..."


def elapsed_ms(started: float) -> int:
    """Milliseconds since `started`, a `time.perf_counter()` reading."""
    return round((time.perf_counter() - started) * 1000)


class _SharedHandler(logging.StreamHandler):
    """The handler `configure_logging` installs; a later call replaces it."""


class RequestIdFilter(logging.Filter):
    """Puts the current request id on each record as `record.request_id`."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(stream: TextIO | None = None) -> None:
    """Install the shared handler on the root logger; safe to call more than once."""
    load_dotenv()  # LOG_LEVEL may come from .env; don't rely on another module loading it
    root = logging.getLogger()
    for handler in [h for h in root.handlers if isinstance(h, _SharedHandler)]:
        root.removeHandler(handler)

    handler = _SharedHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    handler.addFilter(RequestIdFilter())
    root.addHandler(handler)
    level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    if isinstance(logging.getLevelName(level_name), int):
        root.setLevel(level_name)
    else:
        root.setLevel(logging.INFO)
        logging.getLogger(__name__).warning("Unknown LOG_LEVEL %r; using INFO", level_name)

    for name in UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
