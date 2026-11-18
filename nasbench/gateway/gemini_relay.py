"""The Gemini route's response: OpenRouter's chat stream relayed as Gemini events, with early
headers and keepalives.

Gemini CLI 0.68.0 abandons any request whose response headers take more than 60 s (undici's
`headersTimeout`, set by the CLI; `notes/pilot_gpu.md` 9.3.2), and Modal's web endpoints redirect
a request whose response has not started after 150 s. OpenRouter itself may hold its headers
until the model's first token. So `GeminiRelayResponse` waits at most `headers_grace_s` for
OpenRouter's status (enough to pass an immediate refusal through as a real HTTP error), then sends
`200` headers and a keepalive byte every `keepalive_s` while the model works. The keepalive is
whitespace, the only thing the Google GenAI SDK's stream parser (and JSON.parse, for unary
`generateContent`) skips: an SSE comment line would stall its parser (`/^\\s*data: /`). An upstream
failure after the headers went out is sent the way Google's API does: a bare JSON `{"error":
{code, message, status}}` chunk, which the SDK raises as an ApiError with that code (Gemini CLI
retries 429 and 5xx).

A 400 to a request whose translation restored thought signatures (the reasoning state of earlier
turns), before any content went to the client, is sent once more without them (`stateless`;
logged as the rewrite STATE_RESENT): Gemini CLI does not retry a 400, it exits (144) and the
resume path restarts it 30 s later, so one refused state cost a turn and a restart, ten in five
minutes in faults-r4 FR4-1, while Terminus-2 retries the same call without its state at once.
The resend makes the route work like the common track's client; the model sees nothing of it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import anyio
import httpx
from starlette.responses import Response
from starlette.types import Message, Receive, Scope, Send

from nasbench.gateway.gemini import GeminiStream, gemini_error
from nasbench.gateway.logs import CallRecord
from nasbench.gateway.policy import JSON
from nasbench.gateway.relay import REQUEST_ID_HEADERS
from nasbench.gateway.usage import MAX_ERROR_TEXT, SSEDecoder, UsageTap, error_text

HEADERS_GRACE_S = 5.0  # wait this long for OpenRouter's status before sending our headers
KEEPALIVE_S = 10.0  # then one whitespace byte per this many seconds of silence
MAX_ERROR_BODY = 64 * 1024
STATE_RESENT = "state: refused, resent without"  # the rewrite logged for a stateless resend
_END = object()
# How the client wants the answer: `alt=sse` events, one JSON object (generateContent), or a JSON
# array of responses (streamGenerateContent without alt=sse, as Google's API answers it).
Mode = Literal["sse", "json", "array"]


class GeminiRelayResponse(Response):
    """ASGI response for one Gemini call; `finalize` runs exactly once, whatever happens."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        request: httpx.Request,
        call: CallRecord,
        stream: GeminiStream,
        mode: Mode,
        finalize: Callable[[], Awaitable[None]],
        headers_grace_s: float = HEADERS_GRACE_S,
        keepalive_s: float = KEEPALIVE_S,
        stateless: httpx.Request | None = None,
    ) -> None:
        """`stateless`: the same request without the restored reasoning state, sent once if the
        provider answers the stateful one with a 400 before any content went out."""
        super().__init__()
        self.client = client
        self.request = request
        self.stateless = stateless
        self.content_sent = False
        self.call = call
        self.stream = stream
        self.mode: Mode = mode
        self.sse = mode == "sse"
        self.finalize = finalize
        self.headers_grace_s = headers_grace_s
        self.keepalive_s = keepalive_s
        self.committed = False
        self.tap = UsageTap("chat", stream=True)
        self._upstream: asyncio.Task[httpx.Response] | None = None
        self._resp: httpx.Response | None = None
        self._sent_at = 0.0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            with anyio.CancelScope() as cancel:
                watcher = asyncio.create_task(self._watch_disconnect(receive, cancel))
                try:
                    await self._relay(send)
                except OSError as exc:  # the client went away mid-send
                    self.call.error = (
                        self.call.error or f"client disconnected ({type(exc).__name__})"
                    )
                finally:
                    watcher.cancel()
        finally:
            await self._close_upstream()
            await self.finalize()

    async def _close_upstream(self) -> None:
        if self._upstream is not None and not self._upstream.done():
            self._upstream.cancel()
            await asyncio.gather(self._upstream, return_exceptions=True)
        if self._resp is not None:
            await self._resp.aclose()
        result = self.tap.result
        call = self.call
        call.usage = result.usage
        call.stop_reason = result.stop_reason
        call.served_by = result.served_by
        call.served_model = result.model
        call.service_tier = result.service_tier
        call.response_id = result.response_id
        call.streamed_chars = self.tap.streamed_chars
        call.reasoning_chars = self.tap.reasoning_chars
        status = None if self._resp is None else self._resp.status_code
        call.cut = status is not None and status < 400 and not self.tap.complete
        call.error = call.error or result.error

    async def _watch_disconnect(self, receive: Receive, scope: anyio.CancelScope) -> None:
        while True:
            message: Message = await receive()
            if message["type"] == "http.disconnect":
                self.call.error = self.call.error or "client disconnected"
                scope.cancel()
                return

    # --- sending ---------------------------------------------------------------------------------

    async def _start(self, send: Send, status: int = 200) -> None:
        content_type = "text/event-stream" if self.sse and status < 400 else "application/json"
        headers = [
            (b"content-type", f"{content_type}; charset=UTF-8".encode()),
            (b"cache-control", b"no-cache"),
            (b"x-accel-buffering", b"no"),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        self.committed = True

    async def _body(self, send: Send, data: bytes, more: bool = True, content: bool = True) -> None:
        if content:  # ttfb_s: the first byte of the answer, not of a keepalive
            self.call.mark_first_byte()
            self.content_sent = True
        self.call.bytes_out += len(data)
        await send({"type": "http.response.body", "body": data, "more_body": more})

    async def _keepalive(self, send: Send) -> None:
        if not self.committed:
            await self._start(send)
        await self._body(send, b"\n", content=False)

    async def _event(self, send: Send, event: JSON) -> None:
        if self.sse:
            # ASCII only: the SDK's line pattern (`.`) stops at U+2028 / U+2029.
            line = "data: " + json.dumps(event, separators=(",", ":"))
            await self._body(send, (line + "\r\n\r\n").encode())

    async def _fail(self, send: Send, status: int, message: str) -> None:
        """An error to the client: a real HTTP error before the headers, else in-band."""
        self.call.error = self.call.error or message[:MAX_ERROR_TEXT]
        if self.call.status is None:  # no upstream answer (else its status is what is logged)
            self.call.status = status
        body = json.dumps(gemini_error(status, message)).encode()
        if not self.committed:
            await self._start(send, status)
        await self._body(send, body, more=False)

    # --- the relay -------------------------------------------------------------------------------

    async def _send_upstream(self, send: Send, request: httpx.Request) -> httpx.Response:
        """Send `request`, with our headers and keepalives while the provider is silent."""
        started = asyncio.get_running_loop().time()
        self._upstream = asyncio.create_task(self.client.send(request, stream=True))
        grace = max(0.0, self.headers_grace_s - (started - self._sent_at))
        done, _ = await asyncio.wait({self._upstream}, timeout=grace)
        while not done:
            await self._keepalive(send)
            done, _ = await asyncio.wait({self._upstream}, timeout=self.keepalive_s)
        return self._upstream.result()

    async def _error_message(self, resp: httpx.Response) -> str:
        raw = b""
        async for chunk in resp.aiter_raw():
            raw += chunk
            if len(raw) > MAX_ERROR_BODY:
                break
        text = raw.decode("utf-8", "replace")
        try:
            return error_text(json.loads(text)) or text[:MAX_ERROR_TEXT]
        except ValueError:
            return text[:MAX_ERROR_TEXT]

    async def _relay(self, send: Send) -> None:
        call = self.call
        call.mark_upstream_sent()
        self._sent_at = asyncio.get_running_loop().time()
        try:
            resp = await self._send_upstream(send, self.request)
            if resp.status_code == 400 and self.stateless is not None and not self.content_sent:
                message = await self._error_message(resp)
                await resp.aclose()
                call.rewrites.append(f"{STATE_RESENT} ({message[:120]})")
                resp = await self._send_upstream(send, self.stateless)
        except httpx.TimeoutException:
            await self._fail(send, 504, "nasbench gateway: upstream timed out")
            return
        except httpx.HTTPError as exc:
            await self._fail(
                send, 502, f"nasbench gateway: upstream unreachable ({type(exc).__name__})"
            )
            return
        self._resp = resp
        call.status = resp.status_code
        call.upstream_request_id = next(
            (resp.headers[h] for h in REQUEST_ID_HEADERS if h in resp.headers), None
        )
        if resp.status_code >= 400:
            message = await self._error_message(resp)
            self.tap.result.error = message
            await self._fail(send, resp.status_code, f"nasbench gateway: upstream {message}")
            return
        if not self.committed:
            await self._start(send)
        await self._stream(resp, send)

    async def _stream(self, resp: httpx.Response, send: Send) -> None:
        queue: asyncio.Queue[Any] = asyncio.Queue()

        async def read() -> None:
            try:
                async for chunk in resp.aiter_raw():
                    await queue.put(chunk)
                await queue.put(_END)
            except Exception as exc:  # delivered to the writer below
                await queue.put(exc)

        reader = asyncio.create_task(read())
        decoder = SSEDecoder()
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), self.keepalive_s)
                except TimeoutError:
                    await self._keepalive(send)
                    continue
                if item is _END:
                    break
                if isinstance(item, httpx.HTTPError):
                    message = f"nasbench gateway: upstream stream broke ({type(item).__name__})"
                    await self._fail(send, 502, message)
                    return
                if isinstance(item, BaseException):
                    raise item
                for data in decoder.feed(item):
                    if data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    self.tap.feed_event(chunk)  # pyright: ignore[reportUnknownArgumentType]
                    if self.tap.content_seen:
                        self.call.mark_first_content()
                    for event in self.stream.feed(
                        chunk
                    ):  # pyright: ignore[reportUnknownArgumentType]
                        await self._event(send, event)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        self.tap.finish()
        stream = self.stream
        if stream.error is not None or stream.finish_reason == "error":
            body = stream.error_body()["error"]
            await self._fail(send, int(body["code"]), str(body["message"]))
            self.tap.result.stop_reason = self.tap.result.stop_reason or "error"
            return
        final = stream.finish()
        if self.sse:
            await self._event(send, final)
            await self._body(send, b"", more=False)
        else:
            answer = [final] if self.mode == "array" else final
            await self._body(send, json.dumps(answer).encode(), more=False)
