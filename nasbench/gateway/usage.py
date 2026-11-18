"""Read usage and call metadata out of provider responses while they are relayed.

`UsageTap` is fed the raw response bytes chunk by chunk (it never delays or alters them). It
decodes server-sent events incrementally for streams, or parses the whole body at the end for
JSON responses, and extracts usage per API format:

- `anthropic`: Messages API (`message_start` / `message_delta` usage; also OpenRouter /messages,
  which adds `cost` to the usage object).
- `responses`: OpenAI Responses API (`response.completed|incomplete|failed`; OpenRouter adds
  `cost`). Also used for WebSocket messages, which carry the same event objects.
- `chat`: Chat Completions (final chunk `usage`, OpenRouter `cost` and `provider`).
- `gemini`: Gemini generateContent (`usageMetadata`); the Gemini route takes billed usage from the
  OpenRouter hop instead, so this is only a fallback.

A response cut before its final usage event (client disconnect at a deadline, broken stream) is
still billed. The tap counts the characters generated so far (`streamed_chars`) and says whether
the final usage arrived (`complete`); `estimate_cut_usage` turns that into an estimate the gateway
logs with `usage_source: "estimated"` when it cannot look up the billed usage
(`openrouter_generation_usage`, OpenRouter only).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from nasbench.gateway.pricing import Usage

Format = Literal["anthropic", "responses", "chat", "gemini"]

MAX_JSON_BODY = 64 * 1024 * 1024  # stop buffering non-streamed bodies beyond this
MAX_SSE_EVENT = 16 * 1024 * 1024  # stop parsing a stream whose single event exceeds this
MAX_ERROR_TEXT = 300
# Non-streamed Responses bodies that carry a usage: a response, and `/responses/compact`'s
# answer (`"object": "response.compaction"`; security-r5 SEC-R5-1: its usage was dropped, so a
# compaction call was logged with no tokens and $0).
RESPONSE_OBJECTS = frozenset({"response", "response.compaction"})
CHARS_PER_TOKEN = 4  # estimates for cut responses only
# Request fields that hold no prompt text (or opaque data billed by its own rules).
_NON_PROMPT_KEYS = frozenset(
    {
        "model",
        "type",
        "role",
        "id",
        "call_id",
        "previous_response_id",
        "prompt_cache_key",
        "status",
        "encrypted_content",
        "signature",
        "thoughtSignature",
        "thought_signature",
        "data",
    }
)
_EVENT_END = re.compile(rb"\r?\n\r?\n")  # a blank line ends an event (LF or CRLF)


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _opt_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _opt_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _opt_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []  # pyright: ignore[reportUnknownVariableType]


def anthropic_usage(u: dict[str, Any]) -> Usage:
    """Messages API usage: `input_tokens` excludes cache reads and writes.

    A call that ran several passes (`usage.iterations`, e.g. server-side compaction, then the
    message) bills each pass, while the top-level counts cover only the last one: 271 input
    tokens for a call whose compaction read 96,918 (security-r2 SEC-R2-2). Then the usage is the
    SUM over the iterations (the `message` iteration repeats the top-level counts, so they are
    not added again), each iteration kept for pricing and the log; the provider's reported cost,
    if any, stays the top-level one."""
    parts = [_dict(it) for it in _list(u.get("iterations"))]
    if parts:
        iterations = tuple(
            (str(part.get("type") or "?"), _anthropic_single(part)) for part in parts
        )
        total = Usage()
        for _, usage in iterations:
            total = total + usage
        top = _anthropic_single(u)
        return Usage(
            input_tokens=total.input_tokens,
            cached_tokens=total.cached_tokens,
            cache_write_tokens=total.cache_write_tokens,
            cache_write_1h_tokens=total.cache_write_1h_tokens,
            output_tokens=total.output_tokens,
            reasoning_tokens=top.reasoning_tokens,
            provider_cost_usd=top.provider_cost_usd,
            iterations=iterations,
        )
    return _anthropic_single(u)


def _anthropic_single(u: dict[str, Any]) -> Usage:
    cached, written = _int(u.get("cache_read_input_tokens")), _int(
        u.get("cache_creation_input_tokens")
    )
    return Usage(
        input_tokens=_int(u.get("input_tokens")) + cached + written,
        cached_tokens=cached,
        cache_write_tokens=written,
        cache_write_1h_tokens=_int(_dict(u.get("cache_creation")).get("ephemeral_1h_input_tokens")),
        output_tokens=_int(u.get("output_tokens")),
        reasoning_tokens=_opt_int(_dict(u.get("output_tokens_details")).get("thinking_tokens")),
        provider_cost_usd=_opt_float(u.get("cost")),
    )


def responses_usage(u: dict[str, Any]) -> Usage:
    """Responses API usage: `input_tokens` includes cached and cache-write tokens."""
    details = _dict(u.get("input_tokens_details"))
    return Usage(
        input_tokens=_int(u.get("input_tokens")),
        cached_tokens=_int(details.get("cached_tokens")),
        cache_write_tokens=_int(details.get("cache_write_tokens")),
        output_tokens=_int(u.get("output_tokens")),
        reasoning_tokens=_opt_int(_dict(u.get("output_tokens_details")).get("reasoning_tokens")),
        provider_cost_usd=_opt_float(u.get("cost")),
    )


def chat_usage(u: dict[str, Any]) -> Usage:
    """Chat Completions usage (OpenRouter flavour): `prompt_tokens` includes cached tokens."""
    details = _dict(u.get("prompt_tokens_details"))
    return Usage(
        input_tokens=_int(u.get("prompt_tokens")),
        cached_tokens=_int(details.get("cached_tokens")),
        cache_write_tokens=_int(details.get("cache_write_tokens")),
        output_tokens=_int(u.get("completion_tokens")),
        reasoning_tokens=_opt_int(
            _dict(u.get("completion_tokens_details")).get("reasoning_tokens")
        ),
        provider_cost_usd=_opt_float(u.get("cost")),
    )


def openrouter_generation_usage(g: dict[str, Any]) -> Usage:
    """Billed usage of one OpenRouter generation (`GET /api/v1/generation?id=`, `data`)."""
    prompt = _opt_int(g.get("native_tokens_prompt"))
    completion = _opt_int(g.get("native_tokens_completion"))
    return Usage(
        input_tokens=prompt if prompt is not None else _int(g.get("tokens_prompt")),
        cached_tokens=_int(g.get("native_tokens_cached")),
        output_tokens=completion if completion is not None else _int(g.get("tokens_completion")),
        reasoning_tokens=_opt_int(g.get("native_tokens_reasoning")),
        provider_cost_usd=_opt_float(g.get("total_cost")),
    )


def estimate_tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def prompt_chars(node: Any) -> int:
    """Characters of prompt text in a request body (every string value, minus ids, roles and
    opaque blobs); a rough size for estimates only. Iterative: it runs on every request before
    the policy check, so a deeply nested body must not raise RecursionError (an unlogged 500)."""
    chars, stack = 0, [node]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            chars += len(item)
        elif isinstance(item, dict):
            stack.extend(v for k, v in item.items() if k not in _NON_PROMPT_KEYS)
        elif isinstance(item, list):
            stack.extend(item)
    return chars


def streamed_text_chars(fmt: Format, event: dict[str, Any]) -> int:
    """Characters of generated text (answer, visible reasoning, tool arguments) in one event."""
    if fmt == "anthropic":
        if event.get("type") != "content_block_delta":
            return 0
        delta = _dict(event.get("delta"))
        return sum(len(delta.get(k) or "") for k in ("text", "thinking", "partial_json"))
    if fmt == "responses":
        kind, delta = event.get("type"), event.get("delta")
        is_delta = isinstance(kind, str) and kind.endswith(".delta")
        return len(delta) if is_delta and isinstance(delta, str) else 0
    if fmt == "chat":
        choices = event.get("choices")
        first = _dict(choices[0]) if isinstance(choices, list) and choices else {}
        delta = _dict(first.get("delta"))
        chars = sum(len(v) for k in ("content", "reasoning") if isinstance(v := delta.get(k), str))
        for call in delta.get("tool_calls") or []:
            arguments = _dict(_dict(call).get("function")).get("arguments")
            chars += len(arguments) if isinstance(arguments, str) else 0
        return chars
    return 0


def streamed_reasoning_chars(fmt: Format, event: dict[str, Any]) -> int:
    """Characters of visible reasoning (thinking text, reasoning deltas or summaries) in one
    event or non-streamed response; compared with the reported reasoning tokens to tell "no
    reasoning" from "reasoning the endpoint did not count" (`CallRecord.reasoning_reported`)."""
    if fmt == "anthropic":
        if event.get("type") == "content_block_delta":
            return len(_dict(event.get("delta")).get("thinking") or "")
        if event.get("type") == "message":
            return sum(len(_dict(b).get("thinking") or "") for b in _list(event.get("content")))
        return 0
    if fmt == "responses":
        kind, delta = event.get("type"), event.get("delta")
        if not isinstance(kind, str) or not isinstance(delta, str):
            return 0
        return (
            len(delta) if kind.startswith("response.reasoning") and kind.endswith(".delta") else 0
        )
    if fmt == "chat":
        choices = event.get("choices")
        first = _dict(choices[0]) if isinstance(choices, list) and choices else {}
        part = _dict(first.get("delta")) or _dict(first.get("message"))
        for key in ("reasoning", "reasoning_content"):
            if isinstance(value := part.get(key), str):
                return len(value)
        return 0
    return 0


def estimate_cut_usage(
    start: Usage | None,
    streamed_chars: int,
    prompt_estimate: int | None,
    previous_input: int = 0,
    continues_previous: bool = False,
) -> Usage | None:
    """Usage of a response cut before its final usage event.

    Output: what the stream reported, or the text streamed so far at CHARS_PER_TOKEN, whichever
    is larger (hidden reasoning never streams, so this is a lower bound). Input: what the stream
    start reported (Anthropic's `message_start` has the exact prompt, cache reads and writes);
    otherwise `prompt_estimate` (the request's text), plus `previous_input` when the request
    continues an earlier response (WebSocket `previous_response_id`), with the previous call's
    prompt counted as cache reads (agent loops resend the same prefix). None if nothing is known.
    """
    output = estimate_tokens(streamed_chars)
    if start is not None and start.input_tokens > 0:
        return Usage(
            input_tokens=start.input_tokens,
            cached_tokens=start.cached_tokens,
            cache_write_tokens=start.cache_write_tokens,
            cache_write_1h_tokens=start.cache_write_1h_tokens,
            output_tokens=max(start.output_tokens, output),
        )
    if prompt_estimate is None:
        return None
    total = prompt_estimate + (previous_input if continues_previous else 0)
    return Usage(input_tokens=total, cached_tokens=min(previous_input, total), output_tokens=output)


def server_tool_block(block: Any) -> bool:
    """A response content block of a server-side tool: `server_tool_use`, or a result block
    (`web_fetch_tool_result`, `web_search_tool_result`, `bash_code_execution_tool_result`, ...;
    a client's `tool_result` only ever appears in requests)."""
    kind = block.get("type") if isinstance(block, dict) else None
    return isinstance(kind, str) and (kind == "server_tool_use" or kind.endswith("_tool_result"))


def server_tool_counts(usage: Any) -> tuple[int, int]:
    """(all server tool requests, web search requests) in a usage's `server_tool_use`."""
    counts = _dict(_dict(usage).get("server_tool_use"))
    total = sum(v for v in counts.values() if isinstance(v, int) and not isinstance(v, bool))
    return max(0, total), max(0, _int(counts.get("web_search_requests")))


# Events that are not content: stream framing, keepalives and progress (OpenRouter's
# ": OPENROUTER PROCESSING" comments never reach here: an SSE comment has no data).
_NON_CONTENT_EVENTS = frozenset(
    {
        "message_start",
        "ping",
        "response.created",
        "response.in_progress",
        "response.queued",
    }
)


def content_event(fmt: Format, event: dict[str, Any]) -> bool:
    """Whether a parsed event (or non-streamed body) carries content the model generated: a
    text, reasoning or tool-call delta, a content block or output item, or the final usage.
    The time of the first one is the call's `ttfc_s` (time to first content; faults-r6 FR6-1:
    a provider holding a call before any content while the connection is kept alive)."""
    kind = event.get("type")
    if fmt == "anthropic":
        if kind in _NON_CONTENT_EVENTS or kind == "error":
            return False
        if kind == "message_delta":
            return isinstance(event.get("usage"), dict)
        return kind in ("content_block_start", "content_block_delta", "message")
    if fmt == "responses":
        if not isinstance(kind, str):
            return event.get("object") in RESPONSE_OBJECTS
        if kind in _NON_CONTENT_EVENTS or kind == "error":
            return False
        if kind in ("response.completed", "response.incomplete"):
            return True
        started = ("response.output_", "response.content_part", "response.reasoning")
        return kind.startswith(started) or kind.endswith(".delta")
    if fmt == "chat":
        if isinstance(event.get("usage"), dict):
            return True
        for choice in _list(event.get("choices")):
            part = _dict(_dict(choice).get("delta")) or _dict(_dict(choice).get("message"))
            for key in ("content", "reasoning", "reasoning_content", "refusal"):
                if isinstance(value := part.get(key), str) and value:
                    return True
            if _list(part.get("tool_calls")) or _list(part.get("reasoning_details")):
                return True
        return False
    if fmt == "gemini":
        if isinstance(event.get("usageMetadata"), dict):
            return True
        return any(
            _list(_dict(_dict(c).get("content")).get("parts"))
            for c in _list(event.get("candidates"))
        )
    return False


def gemini_usage(u: dict[str, Any]) -> Usage:
    thoughts = _opt_int(u.get("thoughtsTokenCount"))
    return Usage(
        input_tokens=_int(u.get("promptTokenCount")),
        cached_tokens=_int(u.get("cachedContentTokenCount")),
        output_tokens=_int(u.get("candidatesTokenCount")) + (thoughts or 0),
        reasoning_tokens=thoughts,
    )


@dataclass
class TapResult:
    """What the gateway logs about a relayed response.

    `server_tool_requests` / `web_search_requests`: the provider's own count of server-side
    tool uses (Anthropic `usage.server_tool_use`, any nonzero value; the largest seen, as the
    counts are cumulative), and `server_tool_blocks` the response's server tool blocks
    (`server_tool_use`, `*_tool_result`). The policy refuses every server tool, so any of these
    is a bypass to alert on (security-r6 SEC-R6-1: web_fetch, web_search and code_execution
    added mid-conversation were answered, and nothing read these fields)."""

    usage: Usage | None = None
    model: str | None = None  # the model the provider says served it (fairness-r9 FR9-3)
    response_id: str | None = None
    stop_reason: str | None = None
    served_by: str | None = None
    # The service tier the provider reports (OpenAI `service_tier`, Anthropic usage
    # `service_tier`; fairness-r9 FR9-3), None when it says nothing.
    service_tier: str | None = None
    error: str | None = None
    server_tool_requests: int = 0
    web_search_requests: int = 0
    server_tool_blocks: int = 0
    # Anthropic's `stop_details` of a refusal (`stop_reason: "refusal"`): the classifier's
    # `category` (e.g. "cyber", "bio", "reasoning_extraction"; None for the model's own refusal)
    # and `explanation`, so a refusal can be attributed (review e2ereview: 44 Opus 5.5 refusals
    # in e2e-3h were logged without a category).
    stop_details: dict[str, Any] | None = None


@dataclass
class SSEDecoder:
    """Incremental `text/event-stream` decoder yielding the `data` payload of complete events."""

    buffer: bytearray = field(default_factory=bytearray)
    overflow: bool = False

    def feed(self, chunk: bytes) -> list[str]:
        if self.overflow:
            return []
        self.buffer += chunk
        events: list[str] = []
        while (boundary := _EVENT_END.search(self.buffer)) is not None:
            raw = bytes(self.buffer[: boundary.start()])
            del self.buffer[: boundary.end()]
            lines = (line.rstrip(b"\r") for line in raw.split(b"\n"))
            data = [line[5:].removeprefix(b" ") for line in lines if line.startswith(b"data:")]
            if data:
                events.append(b"\n".join(data).decode("utf-8", "replace"))
        if len(self.buffer) > MAX_SSE_EVENT:
            self.overflow = True
            self.buffer.clear()
        return events


class UsageTap:
    """Extracts a `TapResult` from one response; see the module docstring for formats.

    `on_usage` is called as soon as usage is known: for streams that is when the final usage
    event is parsed, before it is relayed onwards, so a downstream consumer (the LiteLLM hop) can
    never observe the end of the stream before the gateway has recorded the usage.
    """

    def __init__(
        self,
        fmt: Format,
        stream: bool,
        status: int = 200,
        on_usage: Callable[[Usage], None] | None = None,
    ) -> None:
        self.fmt: Format = fmt
        self.stream = stream and status < 400
        self.status = status
        self.on_usage = on_usage
        self.result = TapResult()
        self._sse = SSEDecoder()
        self._body = bytearray()
        self._raw_usage: dict[str, Any] = {}
        self._body_overflow = False
        self._reported = False
        self.complete = False  # the final usage arrived (or the whole body was parsed)
        self.terminal = False  # a stream's terminal event arrived (message_stop, response.*)
        self.streamed_chars = 0  # generated text seen so far (estimates for cut responses)
        self.reasoning_chars = 0  # visible reasoning text seen (`streamed_reasoning_chars`)
        self.content_seen = False  # an event with generated content arrived (`content_event`)

    def feed(self, chunk: bytes) -> None:
        if not self.stream:
            if len(self._body) + len(chunk) <= MAX_JSON_BODY:
                self._body += chunk
            else:
                self._body_overflow = True
            return
        for data in self._sse.feed(chunk):
            if data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if isinstance(event, dict):
                self.feed_event(event)

    def body_is_whole(self) -> bool:
        """Whether a non-streamed body buffered so far is one complete JSON object: a connection
        that broke after it arrived in full lost nothing (faults-r1 F1)."""
        if self.stream or self._body_overflow or not self._body:
            return False
        try:
            return isinstance(json.loads(self._body.decode("utf-8", "replace")), dict)
        except ValueError:
            return False

    def finish(self) -> TapResult:
        """Parse a buffered (non-streamed) body; call once after the last chunk."""
        if not self.stream and self._body:
            text = self._body.decode("utf-8", "replace")
            try:
                obj = json.loads(text)
            except ValueError:
                obj = None
            if self.status >= 400:
                self.result.error = error_text(obj) or text[:MAX_ERROR_TEXT]
            elif isinstance(obj, dict):
                self.feed_event(obj)
        self.complete = True
        self._report()
        return self.result

    def feed_event(self, event: dict[str, Any]) -> None:
        """One parsed event (or a whole non-streamed response object)."""
        self.streamed_chars += streamed_text_chars(self.fmt, event)
        self.reasoning_chars += streamed_reasoning_chars(self.fmt, event)
        if not self.content_seen and self.status < 400:
            self.content_seen = content_event(self.fmt, event)
        self._server_tools(event)
        {
            "anthropic": self._anthropic,
            "responses": self._responses,
            "chat": self._chat,
            "gemini": self._gemini,
        }[self.fmt](event)

    def _server_tools(self, event: dict[str, Any]) -> None:
        """Server tool uses in this event (`TapResult.server_tool_requests`, ...)."""
        r = self.result
        usages = [event.get("usage"), _dict(event.get("message")).get("usage")]
        usages.append(_dict(event.get("response")).get("usage"))
        for usage in usages:
            total, searches = server_tool_counts(usage)
            r.server_tool_requests = max(r.server_tool_requests, total)
            r.web_search_requests = max(r.web_search_requests, searches)
        if event.get("type") == "content_block_start":
            r.server_tool_blocks += server_tool_block(event.get("content_block"))
        elif event.get("type") == "message":
            r.server_tool_blocks += sum(server_tool_block(b) for b in _list(event.get("content")))

    def _set_usage(self, usage: Usage, final: bool) -> None:
        self.result.usage = usage
        if final:
            self.complete = True
            self._report()

    def _report(self) -> None:
        if not self._reported and self.result.usage is not None and self.on_usage is not None:
            self._reported = True
            self.on_usage(self.result.usage)

    def _anthropic(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type")
        r = self.result
        if kind == "message_start":
            msg = _dict(ev.get("message"))
            r.model, r.response_id = msg.get("model"), msg.get("id")
            self._raw_usage = _dict(msg.get("usage"))
            r.service_tier = _opt_str(self._raw_usage.get("service_tier")) or r.service_tier
            self._set_usage(anthropic_usage(self._raw_usage), final=False)
        elif kind == "message_delta":
            # Cumulative counts; older streams send only output_tokens here, and the 1h cache
            # breakdown appears only in message_start, so merge onto the start usage.
            self._raw_usage = {**self._raw_usage, **_dict(ev.get("usage"))}
            r.service_tier = _opt_str(self._raw_usage.get("service_tier")) or r.service_tier
            delta = _dict(ev.get("delta"))
            r.stop_reason = delta.get("stop_reason") or r.stop_reason
            details = stop_details(delta.get("stop_details") or ev.get("stop_details"))
            r.stop_details = details or r.stop_details
            self._set_usage(anthropic_usage(self._raw_usage), final=False)
        elif kind == "message_stop":
            self.complete = self.terminal = True
            self._report()
        elif kind == "error":
            r.error = error_text(ev)
        elif kind == "message":  # non-streamed response
            r.model, r.response_id = ev.get("model"), ev.get("id")
            r.service_tier = _opt_str(_dict(ev.get("usage")).get("service_tier"))
            r.stop_reason = ev.get("stop_reason")
            r.stop_details = stop_details(ev.get("stop_details"))
            self._set_usage(anthropic_usage(_dict(ev.get("usage"))), final=True)

    def _responses(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type")
        if kind in ("response.completed", "response.incomplete", "response.failed"):
            self.terminal = True
            self._response_object(_dict(ev.get("response")))
        elif kind == "error":
            self.result.error = error_text(ev)
        elif ev.get("object") in RESPONSE_OBJECTS:  # non-streamed response (or compaction)
            self._response_object(ev)

    def _response_object(self, resp: dict[str, Any]) -> None:
        r = self.result
        r.model, r.response_id = resp.get("model"), resp.get("id")
        r.service_tier = _opt_str(resp.get("service_tier")) or r.service_tier
        r.stop_reason = resp.get("status")
        if (incomplete := _dict(resp.get("incomplete_details")).get("reason")) is not None:
            r.stop_reason = f"incomplete:{incomplete}"
        if resp.get("error"):
            r.error = error_text(resp)
        if isinstance(resp.get("usage"), dict):
            self._set_usage(responses_usage(resp["usage"]), final=True)

    def _chat(self, ev: dict[str, Any]) -> None:
        r = self.result
        r.model = ev.get("model") or r.model
        r.response_id = ev.get("id") or r.response_id
        r.served_by = ev.get("provider") or r.served_by
        r.service_tier = _opt_str(ev.get("service_tier")) or r.service_tier
        if ev.get("error"):
            r.error = error_text(ev)
        choices = ev.get("choices")
        if isinstance(choices, list) and choices:
            first = _dict(choices[0])
            r.stop_reason = (
                first.get("native_finish_reason") or first.get("finish_reason") or r.stop_reason
            )
        if isinstance(ev.get("usage"), dict):
            self._set_usage(chat_usage(ev["usage"]), final=True)

    def _gemini(self, ev: dict[str, Any]) -> None:
        r = self.result
        r.model = ev.get("modelVersion") or r.model
        candidates = ev.get("candidates")
        if isinstance(candidates, list) and candidates:
            r.stop_reason = _dict(candidates[0]).get("finishReason") or r.stop_reason
        if ev.get("error"):
            r.error = error_text(ev)
        if isinstance(ev.get("usageMetadata"), dict):
            self._set_usage(gemini_usage(ev["usageMetadata"]), final=False)


def stop_details(value: Any) -> dict[str, Any] | None:
    """An Anthropic `stop_details` object, cut to its documented fields (`type`, `category`,
    `explanation`, strings, each at most MAX_ERROR_TEXT characters); None if there is none."""
    if not isinstance(value, dict) or not value:
        return None
    out: dict[str, Any] = {}
    for name in ("type", "category", "explanation"):
        item: Any = value.get(name)  # pyright: ignore[reportUnknownMemberType]
        out[name] = str(item)[:MAX_ERROR_TEXT] if item is not None else None
    return out


def error_text(obj: Any) -> str | None:
    """A short error message from any provider's error envelope."""
    err = obj.get("error") if isinstance(obj, dict) else None
    if isinstance(err, dict):
        msg = err.get("message") or err.get("type") or json.dumps(err)
        return str(msg)[:MAX_ERROR_TEXT]
    if isinstance(err, str):
        return err[:MAX_ERROR_TEXT]
    return None
