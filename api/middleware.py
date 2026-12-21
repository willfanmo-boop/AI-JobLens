"""Request logging: gives each request its request id and logs how it ended.

`RequestLoggingMiddleware` is plain ASGI (not `BaseHTTPMiddleware`) so the
contextvar it sets is the one the endpoint, its background tasks and threads see,
and so the duration covers a streamed body too. Per HTTP request it:

- takes the incoming `X-Request-ID` if it is a short token, else makes a 6-hex id;
- sets `core.logging_config.request_id_var` for the life of the request;
- returns the id as the `X-Request-ID` response header;
- logs `METHOD /path STATUS DURATIONms` once the response is sent;
- logs an unhandled exception with its traceback and answers 500 itself (if the
  response has not started), so the traceback is logged once, under the request id.
"""
import logging
import re
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.logging_config import request_id_var

logger = logging.getLogger(__name__)

HEADER = "X-Request-ID"
_INCOMING_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _request_id(scope: Scope) -> str:
    for name, value in scope["headers"]:
        if name == b"x-request-id":
            incoming = value.decode("latin-1")
            if _INCOMING_ID.fullmatch(incoming):
                return incoming
    return uuid.uuid4().hex[:6]


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id(scope)
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status = 500
        started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, started
            if message["type"] == "http.response.start":
                started = True
                status = message["status"]
                MutableHeaders(scope=message)[HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            logger.exception("Unhandled exception in %s %s", scope["method"], scope["path"])
            if started:
                raise
            await PlainTextResponse("Internal Server Error", status_code=500)(
                scope, receive, send_with_id
            )
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info("%s %s %d %.0fms", scope["method"], scope["path"], status, elapsed_ms)
            request_id_var.reset(token)
