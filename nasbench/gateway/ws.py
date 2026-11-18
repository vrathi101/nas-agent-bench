"""WebSocket relay for the OpenAI Responses API (Codex's native transport).

Codex opens `wss://<base>/responses` and sends one `response.create` message per model call (same
fields as POST /v1/responses); the server replies with the same events as the SSE stream, one per
message. Without this relay Codex retries the socket five times (about 6 s) at every process start
and then falls back to HTTP, losing the connection-scoped cache that lets it send only new input
with `previous_response_id`.

Every client message is checked with the Responses policy before it is forwarded; a refused one
gets an `error` event (the shape the API itself uses) and the connection stays open. The episode
key is re-checked before each message, so a socket stops working once its key is revoked or
expired (the connection is then closed with 1008). Each model call gets its own log record, closed
by its terminal event. A call still pending when the socket ends is logged as cut: by the client
(499, a harness fault) or by the upstream (502, a provider fault; OpenAI recycles a socket after
60 minutes, faults-r1 F2). When the socket ends, one more record (kind "other", `ws`) logs its
lifecycle: open time, duration, which side closed it, the close code and reason, and the calls it
carried. Large messages are parsed and checked off the event loop (`offload`, SEC-R1-3), and an
unexpected error on a message is logged as a 500 `internal` (SEC-R1-5).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Any, Protocol

from starlette.websockets import WebSocket
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from nasbench.gateway.bodies import parse_json_object
from nasbench.gateway.errors import GatewayError
from nasbench.gateway.keys import KeyRecord
from nasbench.gateway.logs import CallRecord
from nasbench.gateway.policy import JSON, PolicyViolation, openai_responses
from nasbench.gateway.usage import (
    UsageTap,
    content_event,
    estimate_tokens,
    prompt_chars,
    streamed_text_chars,
)

# Messages FROM the upstream (OpenAI's events); the client side is capped by the server settings
# (`gateway_server.uvicorn_config`: the HTTP body cap, no per-message deflate).
MAX_WS_MESSAGE = 64 * 1024 * 1024
TERMINAL_EVENTS = frozenset(
    {"response.completed", "response.incomplete", "response.failed", "error"}
)
HANDSHAKE_HEADERS = ("x-request-id", "openai-processing-ms", "openai-version", "x-codex-")


class UpstreamSocket(Protocol):
    handshake_headers: list[tuple[str, str]]

    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes:
        """The next message; raises `ConnectionClosed` when the upstream closes."""
        ...

    async def close(self) -> None: ...


WsConnect = Callable[[str, Mapping[str, str]], Awaitable[UpstreamSocket]]


class WebsocketsUpstream:
    """`UpstreamSocket` over the `websockets` client."""

    def __init__(self, conn: ClientConnection) -> None:
        self.conn = conn
        headers = conn.response.headers if conn.response is not None else None
        self.handshake_headers = [
            (k, v)
            for k, v in (headers.raw_items() if headers is not None else [])
            if k.lower().startswith(HANDSHAKE_HEADERS)
        ]

    async def send(self, message: str) -> None:
        await self.conn.send(message)

    async def recv(self) -> str | bytes:
        return await self.conn.recv()

    async def close(self) -> None:
        await self.conn.close()


async def websockets_connect(url: str, headers: Mapping[str, str]) -> UpstreamSocket:
    conn = await connect(
        url,
        additional_headers=dict(headers),
        user_agent_header=None,
        proxy=None,
        max_size=MAX_WS_MESSAGE,
        open_timeout=20,
        ping_interval=20,
        ping_timeout=60,
    )
    return WebsocketsUpstream(conn)


def error_event(status: int, code: str, message: str) -> str:
    return json.dumps(
        {
            "type": "error",
            "status": status,
            "error": {
                "type": "invalid_request_error" if status < 500 else "server_error",
                "code": code,
                "message": f"nasbench gateway: {message}",
                "param": None,
            },
        }
    )


Offload = Callable[[KeyRecord, int, Callable[[], Any]], Awaitable[Any]]


async def _inline(key: KeyRecord, size: int, work: Callable[[], Any]) -> Any:
    return work()


class ResponsesSocketRelay:
    """Relays one client connection to one upstream connection until either side closes."""

    def __init__(
        self,
        client: WebSocket,
        upstream: UpstreamSocket,
        key: KeyRecord,
        new_call: Callable[[], CallRecord],
        acquire: Callable[[KeyRecord], bool],
        release: Callable[[KeyRecord], None],
        finish: Callable[[CallRecord], Awaitable[None]],
        key_live: Callable[[], Awaitable[bool]],
        offload: Offload = _inline,
        session: CallRecord | None = None,
    ) -> None:
        self.client = client
        self.upstream = upstream
        self.key = key
        self.new_call = new_call
        self.acquire = acquire
        self.release = release
        self.finish = finish
        self.key_live = key_live
        self.offload = offload
        self.session = session  # the socket's own lifecycle record (logged at the end)
        self.pending: deque[CallRecord] = deque()
        self.close_code = 1000
        self.closed_by: str | None = None  # "client" | "upstream" | "gateway"
        self.close_detail: dict[str, Any] = {}
        self.calls = 0

    def _ended(self, side: str, code: int | None = None, reason: str | None = None) -> None:
        if self.closed_by is None:
            self.closed_by = side
            self.close_detail = {"close_code": code, "close_reason": (reason or "")[:200]}

    async def run(self) -> None:
        tasks = {
            asyncio.create_task(self._client_to_upstream()),
            asyncio.create_task(self._upstream_to_client()),
        }
        try:
            _, rest = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in rest:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            upstream_closed = self.closed_by == "upstream"
            while self.pending:
                call = self.pending.popleft()
                if upstream_closed:  # the provider ended the socket (e.g. its 60-min limit)
                    code = self.close_detail.get("close_code")
                    message = f"upstream websocket closed mid-response (code {code})"
                    call.status, call.error = 502, call.error or message
                else:
                    message = "connection closed mid-response"
                    call.status, call.error = 499, call.error or message
                call.cut = True  # sent upstream, so possibly billed: `finish` recovers the usage
                await self._close_call(call)
            # Best effort: either side may already be gone (its close then raises).
            with contextlib.suppress(Exception):
                await self.upstream.close()
            with contextlib.suppress(Exception):
                await self.client.close(code=self.close_code)
            await self._log_session()

    async def _log_session(self) -> None:
        if self.session is None:
            return
        self.session.status = 101
        self.session.ws = {
            "closed_by": self.closed_by or "gateway",
            **self.close_detail,
            "calls": self.calls,
        }
        with contextlib.suppress(Exception):
            await self.finish(self.session)

    async def _close_call(self, call: CallRecord) -> None:
        self.release(self.key)
        await self.finish(call)

    async def _reject(self, call: CallRecord, status: int, code: str, message: str) -> None:
        call.status = status
        call.violation = f"{code}: {message}"[:300]
        await self.client.send_text(error_event(status, code, message))
        await self.finish(call)

    async def _refuse(self, call: CallRecord, status: int, code: str, message: str) -> None:
        """A refusal that is not a policy violation (unparseable message, internal error)."""
        call.status, call.refusal, call.error = status, code, message[:300]
        await self.client.send_text(error_event(status, code, message))
        await self.finish(call)

    async def _client_to_upstream(self) -> None:
        while True:
            message = await self.client.receive()
            if message["type"] == "websocket.disconnect":
                self._ended("client", message.get("code"), message.get("reason"))
                return
            text = message.get("text")
            call = self.new_call()
            self.calls += 1
            if not await self.key_live():  # revoked (episode closed) or expired since the handshake
                await self._reject(call, 401, "auth", "key revoked or expired")
                self.close_code = 1008
                self._ended("gateway", 1008, "key revoked or expired")
                return
            if not isinstance(text, str):
                await self._reject(call, 400, "ws_binary", "binary messages are not supported")
                continue
            raw = text.encode()
            call.bytes_in = len(raw)
            try:
                body = await self.offload(self.key, len(raw), partial(self._check, raw, call))
            except GatewayError as e:
                if e.violation:
                    await self._reject(call, e.status, e.code, e.message)
                else:
                    await self._refuse(call, e.status, e.code, e.message)
                continue
            except PolicyViolation as v:
                await self._reject(call, 400, v.code, v.message)
                continue
            except Exception as exc:  # a bug must still be logged, with a status (SEC-R1-5)
                await self._refuse(call, 500, "internal", f"internal gateway error ({exc!r})")
                continue
            if not self.acquire(self.key):
                await self._reject(call, 429, "inflight_cap", "too many concurrent model calls")
                continue
            self.pending.append(call)
            call.mark_upstream_sent()
            await self.upstream.send(json.dumps(body) if call.rewrites else text)

    def _check(self, raw: bytes, call: CallRecord) -> JSON:
        """Parse and check one client message (CPU-bound; run through `offload`)."""
        body = parse_json_object(raw)  # strict: no duplicate keys
        if body.get("type") != "response.create":
            raise PolicyViolation("ws_event", "only response.create messages are allowed")
        call.model = body.get("model") if isinstance(body.get("model"), str) else None
        call.prompt_estimate = estimate_tokens(prompt_chars(body))
        call.rewrites = openai_responses(body, self.key, transport="ws")
        call.continues_previous = bool(body.get("previous_response_id"))
        return body

    async def _upstream_to_client(self) -> None:
        try:
            while True:
                message = await self.upstream.recv()
                if isinstance(message, bytes):
                    await self.client.send_bytes(message)
                    continue
                await self.client.send_text(message)
                await self._observe(message)
        except ConnectionClosed as exc:
            frame = exc.rcvd
            self._ended("upstream", frame.code if frame else None, frame.reason if frame else None)
            return

    async def _observe(self, message: str) -> None:
        call = self.pending[0] if self.pending else None
        if call is None:
            return
        call.mark_first_byte()
        call.bytes_out += len(message.encode())
        try:
            event: Any = json.loads(message)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        if content_event("responses", event):
            call.mark_first_content()
        if event.get("type") not in TERMINAL_EVENTS:
            call.streamed_chars += streamed_text_chars("responses", event)
            return
        self.pending.popleft()
        tap = UsageTap("responses", stream=True)
        tap.feed_event(event)
        result = tap.result
        call.usage, call.stop_reason = result.usage, result.stop_reason
        call.upstream_request_id = result.response_id
        call.error = result.error
        status = event.get("status")
        call.status = status if isinstance(status, int) else 200 if result.error is None else 500
        await self._close_call(call)
