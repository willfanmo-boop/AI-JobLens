"""Request logging: gives each request its request id and logs how it ended.

`RequestLoggingMiddleware` is plain ASGI (not `BaseHTTPMiddleware`) so the
contextvar it sets is the one the endpoint, its background tasks and threads see.
Per HTTP request it:

- takes the incoming `X-Request-ID` if it is a short token, else makes a 6-hex id;
- sets `core.logging_config.request_id_var` for the life of the request, background
  tasks included (Starlette runs them after the body is sent, inside this call);
- returns the id as the `X-Request-ID` response header;
- logs `METHOD /path STATUS DURATIONms` when the last body chunk is sent, so the
  duration is what the client waited, not the background work after it;
- logs an unhandled exception with its traceback under the request id, and does
  not re-raise it unless a response is half sent, so uvicorn does not log the same
  traceback a second time without the id. Before the response starts it answers
  500 itself.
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

REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_HEADER_KEY = REQUEST_ID_HEADER.lower().encode("latin-1")
_VALID_INCOMING_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _incoming_or_new_request_id(scope: Scope) -> str:
    for name, value in scope["headers"]:
        if name == _REQUEST_ID_HEADER_KEY:
            incoming = value.decode("latin-1")
            if _VALID_INCOMING_ID.fullmatch(incoming):
                return incoming
    return uuid.uuid4().hex[:6]


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _incoming_or_new_request_id(scope)
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status = 500
        started = finished = logged = False

        def log_request_line() -> None:
            nonlocal logged
            if not logged:
                logged = True
                elapsed_ms = (time.perf_counter() - start) * 1000
                logger.info("%s %s %d %.0fms", scope["method"], scope["path"], status, elapsed_ms)

        async def send_with_id(message: Message) -> None:
            nonlocal status, started, finished
            if message["type"] == "http.response.start":
                started = True
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True
                log_request_line()

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            logger.exception("Unhandled exception in %s %s", scope["method"], scope["path"])
            if not started:
                status = 500
                await PlainTextResponse("Internal Server Error", status_code=500)(
                    scope, receive, send_with_id
                )
            elif not finished:
                raise
        finally:
            log_request_line()
            request_id_var.reset(token)
