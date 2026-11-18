"""Streaming HTTP passthrough to an upstream provider.

`RelayResponse` is an ASGI response that sends the upstream request when Starlette starts the
response, relays the upstream status, headers and body (SSE chunk by chunk, so events reach the
client as they arrive; other bodies once complete), feeds every chunk to a `UsageTap`, and stops
reading upstream as soon as the client disconnects. Its `finalize` callback runs exactly once
whatever happens (success, upstream error, timeout, client disconnect, cancellation).

An upstream body that breaks midway must reach the client as an error: Modal's ingress turns an
aborted response into a clean end of stream, so a client would otherwise see a 200 with a
truncated body (measured, faults-r1 2026-11-14: Claude Code then failed its session with "JSON
Parse error: Unterminated string" instead of retrying). A broken SSE stream therefore ends with
the route's in-band error event, and with `whole_body` a non-SSE body is read in full before its
status goes out, so a break becomes a 502 in the route's error format (retryable by every client
SDK). Anthropic and OpenAI send a non-streaming response's headers with its body (measured: 10.8 s
and 42.5 s calls, headers and body together), so reading it whole costs nothing there. OpenRouter
sends its headers at once and whitespace every few seconds until the body (which keeps a long
call under Modal's 150 s first-byte limit), so its bodies are relayed as they come
(`whole_body=False`); a break there still ends a non-SSE body truncated (no SSE error line: the
client parses JSON), which a Claude Code cross pair on `/openrouter/api/v1/messages` sees as an
API error in its non-streaming fallback; the resume loop restarts that CLI segment.

A response that was already complete when the connection broke (the stream's terminal event, or
a buffered body that parses as one JSON object, was relayed) is not reported as broken: it ends
normally, and the record keeps the reason with `logs.BROKE_AFTER_COMPLETE`, which
`logs.call_fault` does not count as a failure.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import suppress
from typing import Any

import anyio
import httpx
from starlette.responses import Response
from starlette.types import Message, Receive, Scope, Send

from nasbench.gateway.logs import BROKE_AFTER_COMPLETE, CallRecord, free_call
from nasbench.gateway.pricing import Usage
from nasbench.gateway.usage import Format, UsageTap

HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
# Never forwarded upstream: client credentials, routing and transport headers, and headers that
# select another OpenAI organization/project.
DROP_REQUEST_HEADERS = HOP_BY_HOP | {
    "host",
    "content-length",
    "content-encoding",
    "accept-encoding",
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "cookie",
    "openai-organization",
    "openai-project",
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "x-nasbench-origin",  # the egress proxy's own header (security-r6 SEC-R6-3)
}
DROP_REQUEST_PREFIXES = ("sec-websocket-", "modal-", "x-modal-")
# Removed with a logged rewrite: OpenRouter's own request headers (security-r6 SEC-R6-2:
# `x-openrouter-cache: true` turned on OpenRouter's response cache, a 24-hour store shared by
# every episode of the account whose hits are answered as $0 calls; none of our harnesses sends
# any of them) and `x-anthropic-beta` (an alternative spelling of the beta header, which is
# allowlisted separately: `anthropic_betas`).
LOGGED_DROP_PREFIXES = ("x-openrouter-",)
LOGGED_DROP_HEADERS = frozenset({"x-anthropic-beta"})
BETA_HEADER = "anthropic-beta"
# The `anthropic-beta` values forwarded upstream (every other is removed, logged): Claude Code
# 2.1.322's set as captured on every one of its requests in runs/ (notes/gateway_cli_config.md)
# and LiteLLM's context-management beta (Terminus-2's anthropic route). security-r6 SEC-R6-1:
# `inline-tools-2026-09-15` let a mid-conversation `tool_addition` add server tools; the body
# check refuses those now, and the allowlist keeps any other beta-gated server feature out
# (stripping rather than refusing, like the media allowlist: the request goes on without it).
ANTHROPIC_BETAS = frozenset(
    {
        "advanced-tool-use-2025-11-20",
        "claude-code-20250219",
        "context-management-2025-06-27",
        "effort-2025-11-24",
        "extended-cache-ttl-2025-04-11",
        "interleaved-thinking-2025-05-14",
        "mid-conversation-tool-changes-2026-07-01",
        "per-turn-control-2026-07-01",
        "thinking-display-updates-2026-08-18",
        "thinking-token-count-2026-05-13",
    }
)


def anthropic_betas(values: Iterable[str]) -> tuple[str | None, list[str]]:
    """The `anthropic-beta` value to forward (allowlisted betas of every occurrence of the
    header, comma-split and trimmed, in order, without repeats; None if none) and the betas
    removed. Every occurrence counts: with a duplicate header the log showed the first value
    while the upstream got the last."""
    seen: dict[str, None] = {}
    for value in values:
        for beta in value.split(","):
            if beta := beta.strip():
                seen.setdefault(beta, None)
    kept = [b for b in seen if b in ANTHROPIC_BETAS]
    dropped = [b for b in seen if b not in ANTHROPIC_BETAS]
    return (",".join(kept) or None), dropped


# Never returned to the agent: framing the gateway redoes, cookies, provider account identifiers.
DROP_RESPONSE_HEADERS = HOP_BY_HOP | {
    "content-length",
    "content-encoding",
    "set-cookie",
    "openai-organization",
    "openai-project",
    "anthropic-organization-id",
    "anthropic-workspace-id",
}
REQUEST_ID_HEADERS = ("request-id", "x-request-id", "x-generation-id")

ErrorBody = Callable[[int, str], tuple[bytes, Mapping[str, str]]]


def upstream_headers(
    client_headers: Iterable[tuple[str, str]],
    auth: Mapping[str, str],
    rewrites: list[str] | None = None,
    betas: str | None = None,
) -> dict[str, str]:
    """Client headers minus credentials/transport ones, plus the real upstream credential.

    The client's `anthropic-beta` headers are never copied: `betas` (the allowlisted value from
    `anthropic_betas`) is sent as the one header instead. OpenRouter's own headers
    (`LOGGED_DROP_PREFIXES`) are removed and noted in `rewrites`.

    Headers with a non-ASCII name or value are dropped (and noted in `rewrites` if given): the
    server decodes them as latin-1 and httpx cannot re-encode them, and no provider header uses
    non-ASCII text.
    """
    out: dict[str, str] = {}
    for k, v in client_headers:
        name = k.lower()
        if name in DROP_REQUEST_HEADERS or name.startswith(DROP_REQUEST_PREFIXES):
            continue
        if name == BETA_HEADER:
            continue  # forwarded once, allowlisted (`anthropic_betas`, `betas`)
        if name in LOGGED_DROP_HEADERS or name.startswith(LOGGED_DROP_PREFIXES):
            if rewrites is not None:
                rewrites.append(f"dropped header {name.encode('unicode_escape').decode()[:80]}")
            continue
        if not (k.isascii() and v.isascii()):
            if rewrites is not None:
                rewrites.append(f"dropped non-ASCII header {k.encode('unicode_escape').decode()}")
            continue
        out[k] = v
    out["accept-encoding"] = "identity"  # relay bytes as they come; usage parsing needs plain text
    if betas is not None:
        out[BETA_HEADER] = betas
    out.update(auth)
    return out


# Account-wide rate-limit headers (the gateway account's per-minute limits and what is left of
# them, shared by every episode): removed from responses so an episode does not see the other
# episodes' use (security-r4 SEC-R4-3). `retry-after` stays. Neither client reads them: Claude
# Code 2.1.322 reads only `anthropic-ratelimit-unified-*` (subscription plans), Codex 0.167.1
# none of `x-ratelimit-*`, and Terminus-2's LiteLLM uses them only in its router (not used).
DROP_RESPONSE_PREFIXES = (
    "x-openrouter-cache",  # the response cache's status (security-r6 SEC-R6-2)
    "anthropic-ratelimit-requests-",
    "anthropic-ratelimit-tokens-",
    "anthropic-ratelimit-input-tokens-",
    "anthropic-ratelimit-output-tokens-",
    "x-ratelimit-",
)


def _response_headers(headers: httpx.Headers) -> list[tuple[bytes, bytes]]:
    return [
        (k.encode("latin-1"), v.encode("latin-1"))
        for k, v in headers.multi_items()
        if k.lower() not in DROP_RESPONSE_HEADERS
        and not k.lower().startswith(DROP_RESPONSE_PREFIXES)
    ]


# Streaming requests whose upstream has not answered within EARLY_HEADERS_S get `200` SSE headers
# and a keepalive comment every KEEPALIVE_S until it does: Modal's web endpoints redirect (303) a
# request whose response has not started after 150 s, and OpenRouter holds its headers until the
# model's first token (notes/pilot_gpu.md 9.3.5). An upstream error that arrives after that is
# sent as the format's own in-band error event (`in_band_error`). Every client on these routes
# skips SSE comments (Anthropic and OpenAI SDKs, Codex, LiteLLM; OpenRouter sends them itself).
EARLY_HEADERS_S = 30.0
KEEPALIVE_S = 15.0
SSE_KEEPALIVE = b": nasbench keepalive\n\n"


# Claude Code's own requests on the anthropic route (by User-Agent) get an upstream 529
# ("overloaded") relayed as a 503 `api_error` (faults-r4 FR4-3): Claude Code 2.1.322 retries 529
# up to 300 s apart (a constant in its retry watchdog, `fDn = 300000`; no setting changes it on
# that path), so after an Anthropic outage it came back up to ~5 min after the others, which
# retry every 30 s or less; as a 5xx its own schedule caps at 32 s plus jitter, like the other
# harnesses. The call record keeps the upstream's 529 (`call_fault`: provider; the void rule is
# unchanged) and `x-should-retry: true`; 429 is left alone (the vendor CLIs honour its
# retry-after; Terminus-2 retries on its own fixed schedule whatever the header says,
# `adaptations.RETRY_POLICIES`; fairness-r8 FR8-2). Recorded per cell
# (`adaptations.GATEWAY_ADAPTATIONS`).
CLAUDE_CODE_UA = "claude-cli/"
OVERLOADED_STATUS, OVERLOADED_AS = 529, 503


def map_overloaded(raw: bytes) -> bytes:
    """An Anthropic 529 error body as a 503's: `overloaded_error` -> `api_error` (any other body
    unchanged)."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and error.get("type") == "overloaded_error":  # pyright: ignore
        error["type"] = "api_error"
        return json.dumps(data).encode()
    return raw


def in_band_error(fmt: Format, status: int, message: str) -> bytes:
    """An upstream failure as an SSE error event of the route's API (after `200` went out)."""
    if fmt == "anthropic":
        kind = (
            "overloaded_error"
            if status == 529
            else "rate_limit_error" if status == 429 else "api_error"
        )
        event = {"type": "error", "error": {"type": kind, "message": message}}
        return f"event: error\ndata: {json.dumps(event)}\n\n".encode()
    if fmt == "responses":
        code = "rate_limit_exceeded" if status == 429 else "server_error"
        if 400 <= status < 500 and status not in (408, 429):
            code = "invalid_request_error"  # a refusal, not an outage (fairness-r6 FR6-9)
        event: dict[str, Any] = {"type": "error", "code": code, "message": message, "param": None}
        # LiteLLM reads the error event's nested `error` (its message and code); OpenAI's own
        # event has them at the top level, which Codex reads.
        event["error"] = {"type": code, "code": code, "message": message}
        return f"event: error\ndata: {json.dumps(event)}\n\n".encode()
    return f"data: {json.dumps({'error': {'code': status, 'message': message}})}\n\n".encode()


class RelayResponse(Response):
    """ASGI response relaying `request` through `client`; see the module docstring.

    With `early_headers_s` (streaming requests), `200` SSE headers and keepalive comments go out
    if the upstream has not answered by then (see EARLY_HEADERS_S)."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        request: httpx.Request,
        call: CallRecord,
        fmt: Format,
        finalize: Callable[[], Awaitable[None]],
        error_body: ErrorBody,
        on_usage: Callable[[Usage], None] | None = None,
        early_headers_s: float | None = None,
        keepalive_s: float = KEEPALIVE_S,
        whole_body: bool = True,
        overloaded_as_503: bool = False,
    ) -> None:
        """`overloaded_as_503`: an upstream 529 reaches the client as a 503 `api_error` (JSON
        body or in-band event), the record keeping the 529 (CLAUDE_CODE_UA, faults-r4 FR4-3)."""
        super().__init__()
        self.overloaded_as_503 = overloaded_as_503
        self.client = client
        self.request = request
        self.call = call
        self.fmt: Format = fmt
        self.finalize = finalize
        self.error_body = error_body
        self.on_usage = on_usage
        self.early_headers_s = early_headers_s
        self.keepalive_s = keepalive_s
        self.whole_body = whole_body  # read non-SSE bodies in full first (module docstring)
        self.committed = False  # our own headers went out before the upstream answered
        self.started = False  # response headers (ours or the upstream's) went out

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self._relay(receive, send)
        finally:
            await self.finalize()

    async def _send_error(self, send: Send, status: int, message: str) -> None:
        self.call.status, self.call.error = status, message
        if self.committed:
            body = in_band_error(self.fmt, status, f"nasbench gateway: {message}")
            await send({"type": "http.response.body", "body": body, "more_body": False})
            return
        body, headers = self.error_body(status, message)
        raw_headers = [(k.encode(), v.encode()) for k, v in headers.items()]
        await send({"type": "http.response.start", "status": status, "headers": raw_headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def _upstream(self, receive: Receive, send: Send) -> httpx.Response | None:
        """Send the request; on a slow upstream, commit our headers and keep the line alive. None
        if the client left meanwhile (the request is cancelled)."""
        pending = asyncio.ensure_future(self.client.send(self.request, stream=True))
        if self.early_headers_s is None:
            return await pending
        disconnect = asyncio.ensure_future(_disconnected(receive))
        try:
            timeout = self.early_headers_s
            while True:
                done, _ = await asyncio.wait(
                    {pending, disconnect}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                )
                if pending in done:
                    return pending.result()
                if disconnect in done:
                    self.call.error = "client disconnected"
                    pending.cancel()
                    with suppress(BaseException):
                        resp = await pending
                        await resp.aclose()
                    return None
                if not self.committed:
                    headers = [(b"content-type", b"text/event-stream; charset=utf-8")]
                    await send({"type": "http.response.start", "status": 200, "headers": headers})
                    self.committed = self.started = True
                await send({"type": "http.response.body", "body": SSE_KEEPALIVE, "more_body": True})
                timeout = self.keepalive_s
        finally:
            disconnect.cancel()

    async def _relay(self, receive: Receive, send: Send) -> None:
        call = self.call
        call.mark_upstream_sent()
        try:
            resp = await self._upstream(receive, send)
        except httpx.TimeoutException:
            await self._send_error(send, 504, "upstream timed out")
            return
        except httpx.HTTPError as exc:
            await self._send_error(send, 502, f"upstream unreachable ({type(exc).__name__})")
            return
        except OSError as exc:  # the client went away while we sent keepalives
            call.error = call.error or f"client disconnected ({type(exc).__name__})"
            return
        if resp is None:
            return
        call.status = resp.status_code
        call.upstream_request_id = next(
            (resp.headers[h] for h in REQUEST_ID_HEADERS if h in resp.headers), None
        )
        is_sse = resp.headers.get("content-type", "").startswith("text/event-stream")
        tap = UsageTap(self.fmt, stream=is_sse, status=resp.status_code, on_usage=self.on_usage)
        try:
            if self.committed and resp.status_code >= 400:
                await self._late_error(resp, tap, send)
                return
            # An error body is read whole on every route (small, and it may need scrubbing).
            whole = self.whole_body or resp.status_code >= 400
            if self.committed or is_sse or not whole:
                if not self.committed:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": resp.status_code,
                            "headers": _response_headers(resp.headers),
                        }
                    )
                    self.started = True
                await self._stream_body(resp, tap, receive, send, sse=self.committed or is_sse)
            else:
                await self._whole_body(resp, tap, receive, send)
        except OSError as exc:  # the client went away mid-send
            call.error = call.error or f"client disconnected ({type(exc).__name__})"
        except httpx.HTTPError as exc:
            message = f"upstream stream broke ({type(exc).__name__})"
            await self._broken(send, message, tap, sse=self.committed or is_sse)
        finally:
            await resp.aclose()
            result = tap.result
            call.usage = result.usage
            call.stop_reason = result.stop_reason
            call.stop_details = result.stop_details
            call.served_by = result.served_by
            call.served_model = result.model
            call.service_tier = result.service_tier
            call.response_id = result.response_id
            call.streamed_chars = tap.streamed_chars
            call.reasoning_chars = tap.reasoning_chars
            call.server_tool_requests = result.server_tool_requests
            call.web_search_requests = result.web_search_requests
            call.server_tool_blocks = result.server_tool_blocks
            # Billed but cut before its usage (client disconnect, broken stream): the gateway
            # looks the usage up or estimates it before logging (Gateway.recover_usage).
            call.cut = resp.status_code < 400 and not tap.complete
            # A 200 that failed in-band (an error event or OpenRouter's error finish) without a
            # usage: the provider may have billed what it streamed, so its usage is recovered or
            # estimated like a cut call's, marked as such (soak-r3 SOAK-R3-4).
            unbilled = result.usage is None or result.usage.input_tokens == 0
            if resp.status_code < 400 and result.error is not None and unbilled:
                call.cut = True
            # An Anthropic or Responses SSE 200 that failed (an upstream in-band error event, or
            # the gateway's own "ended without its terminal event") before its terminal event:
            # what stands in its usage is message_start's placeholder (output 1-8 tokens), so
            # its output is estimated from the streamed text like a cut call's (soak-r9
            # SOAK-R9-1: Opus 5.5 runaways near the 32,768 cap ending in Anthropic's
            # 'Internal server error' were logged with output 4-8 and about 30K tokens missing).
            sse_route = is_sse and self.fmt in ("anthropic", "responses")
            if resp.status_code < 400 and sse_route and result.error is not None:
                if not tap.terminal:
                    call.cut = True
            # An answered model call whose body carried no usage the tap could read (a body
            # shape it does not know, e.g. `/responses/compact` before security-r5 SEC-R5-1):
            # never booked at $0, recovered or estimated the same way. count_tokens is free.
            unread = result.usage is None and tap.complete and result.error is None
            if resp.status_code < 400 and unread and not free_call(call.path):
                call.cut = call.usage_missing = True
            call.error = call.error or result.error

    async def _broken(self, send: Send, message: str, tap: UsageTap, *, sse: bool) -> None:
        """The upstream body broke midway: tell the client (module docstring). Before our headers
        went out: the route's error response (502). After them, on SSE: a blank line ends any
        event cut midway, then the route's in-band error event; on a JSON body relayed as it
        came (OpenRouter): just its end. A response already complete ends normally."""
        status = self.call.status
        complete = tap.complete or tap.body_is_whole()
        if complete and not tap.complete:
            tap.finish()  # a whole JSON body: its usage is the real one, not an estimate
        try:
            if not self.started:
                await self._send_error(send, 502, message)
            elif complete or not sse:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            else:
                body = b"\n\n" + in_band_error(self.fmt, 502, f"nasbench gateway: {message}")
                await send({"type": "http.response.body", "body": body, "more_body": False})
        except OSError:  # the client is gone as well
            pass
        if complete:
            message = f"{message} {BROKE_AFTER_COMPLETE}"
        # The record keeps the upstream's status (the provider billed the call) and the reason.
        self.call.status, self.call.error = status, self.call.error or message

    async def _late_error(self, resp: httpx.Response, tap: UsageTap, send: Send) -> None:
        """An upstream error status after our `200` went out: relayed as an in-band error."""
        async for chunk in resp.aiter_raw():
            tap.feed(chunk)
        tap.finish()
        message = tap.result.error or f"upstream answered {resp.status_code}"
        self.call.error = message
        status = resp.status_code
        if self.overloaded_as_503 and status == OVERLOADED_STATUS:
            status = OVERLOADED_AS
            self.call.rewrites.append(f"status: {OVERLOADED_STATUS} -> {OVERLOADED_AS} (in-band)")
        # The upstream status stays in the text on every format (fairness-r6 FR6-9): an
        # Anthropic or Responses in-band error has no status of its own, so a late 400 (a
        # refused reasoning state after our early headers) read as a generic API error there.
        body = in_band_error(self.fmt, status, f"nasbench gateway: upstream {status}: {message}")
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def _stream_body(
        self,
        resp: httpx.Response,
        tap: UsageTap,
        receive: Receive,
        send: Send,
        sse: bool = False,
    ) -> None:
        """Relay the body; a concurrent watcher cancels the relay if the client disconnects. An
        Anthropic or Responses SSE stream that ends cleanly without its terminal event
        (message_stop, response.completed / incomplete / failed) was cut by the provider: it
        ends with the route's in-band error and is a provider fault with an estimated usage,
        not a clean 200 with none (fairness-r4 FR4-8)."""
        call = self.call
        with anyio.CancelScope() as scope:
            watcher = asyncio.create_task(self._watch_disconnect(receive, scope))
            try:
                async for chunk in resp.aiter_raw():
                    call.mark_first_byte()
                    call.bytes_out += len(chunk)
                    tap.feed(chunk)
                    if tap.content_seen:
                        call.mark_first_content()
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                tap.finish()  # before the final chunk: usage is recorded before the client sees EOF
                if tap.content_seen:  # a JSON body relayed as it came (OpenRouter): its end
                    call.mark_first_content()
                tail = b""
                unfinished = (
                    sse
                    and resp.status_code < 400
                    and self.fmt in ("anthropic", "responses")
                    and not tap.terminal
                    and tap.result.error is None
                )
                if unfinished:
                    message = "upstream stream ended without its terminal event"
                    tap.result.error = message
                    tail = b"\n\n" + in_band_error(self.fmt, 502, f"nasbench gateway: {message}")
                await send({"type": "http.response.body", "body": tail, "more_body": False})
            finally:
                watcher.cancel()

    async def _whole_body(
        self, resp: httpx.Response, tap: UsageTap, receive: Receive, send: Send
    ) -> None:
        """A non-SSE body, read in full before its status and headers go out (a break midway
        then becomes a 502, not a truncated 200). Cancelled if the client disconnects."""
        call = self.call
        chunks: list[bytes] = []
        with anyio.CancelScope() as scope:
            watcher = asyncio.create_task(self._watch_disconnect(receive, scope))
            try:
                try:
                    async for chunk in resp.aiter_raw():
                        call.mark_first_byte()
                        call.bytes_out += len(chunk)
                        tap.feed(chunk)
                        chunks.append(chunk)
                except httpx.HTTPError as exc:
                    if not _json_object(b"".join(chunks)):
                        raise  # really cut: a 502 (`_broken`)
                    # Only the connection's end broke: the body is whole, relay it as it is.
                    message = f"upstream stream broke ({type(exc).__name__})"
                    call.error = f"{message} {BROKE_AFTER_COMPLETE}"
                tap.finish()
                if tap.content_seen:  # a whole body: its content arrived with its end
                    call.mark_first_content()
                status, headers = resp.status_code, _response_headers(resp.headers)
                body = b"".join(chunks)
                if resp.status_code >= 400:
                    body = scrub_error_body(body)
                if self.overloaded_as_503 and status == OVERLOADED_STATUS:
                    status, body = OVERLOADED_AS, map_overloaded(body)
                    headers = [(k, v) for k, v in headers if k.lower() != b"x-should-retry"]
                    headers.append((b"x-should-retry", b"true"))
                    call.rewrites.append(f"status: {OVERLOADED_STATUS} -> {OVERLOADED_AS}")
                start = {"type": "http.response.start", "status": status, "headers": headers}
                await send(start)
                self.started = True
                await send({"type": "http.response.body", "body": body})
            finally:
                watcher.cancel()

    async def _watch_disconnect(self, receive: Receive, scope: anyio.CancelScope) -> None:
        if await _disconnected(receive):
            self.call.error = self.call.error or "client disconnected"
            scope.cancel()


# Keys removed from JSON error bodies before they reach the agent: OpenRouter puts the gateway
# account's `user_id` in every error body (security-r3 SEC-R3-4), like the account headers in
# DROP_RESPONSE_HEADERS.
ERROR_BODY_DROP = frozenset({"user_id"})


def scrub_error_body(raw: bytes) -> bytes:
    """An upstream JSON error body without our account identifiers (`ERROR_BODY_DROP`, at any
    depth); any other body unchanged."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw
    found = False
    stack: list[object] = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for name in ERROR_BODY_DROP & item.keys():  # pyright: ignore[reportUnknownMemberType]
                del item[name]  # pyright: ignore[reportUnknownMemberType]
                found = True
            stack.extend(item.values())  # pyright: ignore[reportUnknownMemberType]
        elif isinstance(item, list):
            stack.extend(item)  # pyright: ignore[reportUnknownArgumentType]
    return json.dumps(data).encode() if found else raw


def _json_object(raw: bytes) -> bool:
    try:
        return isinstance(json.loads(raw.decode("utf-8", "replace")), dict)
    except ValueError:
        return False


async def _disconnected(receive: Receive) -> bool:
    """Returns once the client has disconnected (ignores any other message)."""
    while True:
        message: Message = await receive()
        if message["type"] == "http.disconnect":
            return True
