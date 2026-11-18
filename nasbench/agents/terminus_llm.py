"""Terminus-2's LLM client for the gateway routes (Harbor's LiteLLM with three changes).

1. **Full history on every call.** Harbor's `Chat` passes `previous_response_id` after the first
   Responses-API call, so later calls send only the newest prompt and rely on server-side state.
   The gateway refuses `previous_response_id` over HTTP (`store` is forced to false), which broke
   every OpenAI cell (notes/pilot_mock.md, issue 1). `call` drops it: Harbor then sends the whole
   conversation, which it always keeps client-side.
2. **Anthropic prompt-cache TTL.** Harbor marks the newest four content blocks with
   `cache_control: {"type": "ephemeral"}` (5 minutes). Agents can sit in `nas wait` for 540 s, so
   every wake-up after a long wait would rewrite the whole prefix. The chat path here places the
   same breakpoints with the episode's TTL (`nas_cache_ttl`, 1 hour by default, like Claude Code's
   `CLAUDE_CODE_PROMPT_CACHE_TTL`; notes/pilot_mock.md, section 8).
3. **Reply tools, per roster adapter** (notes/format_adapters.md: the evidence, the rule and what
   each adapter costs). The harness sends the same prompt and JSON protocol to every model;
   some providers add their own hidden prompt (roster `prompt_overhead`; fairness-r8 FR8-1).
   Only how the reply travels differs, and the declared tool is visible to the model. History
   stores each reply as plain assistant text, as upstream's Chat does.
   - `reply_tool`, tool_choice "required": one declared function `reply(text)`; the harness takes
     `text` as the reply. Gemini 4 (Carbon, Argon, Hydrogen), Gemini 3.6 and 3.7 Flash and 3.5
     Flash Lite. Gemini 4 emits a native function call instead of text even though the request
     declares no tools, and Google ends those responses `MALFORMED_FUNCTION_CALL` (no text, or
     text and then the broken call; unbilled); neither the provider, JSON mode,
     `tool_choice: "none"`, a lower effort nor a system instruction stopped it
     (notes/pilot_mock.md 8). With the reasoning state sent back (item 5), Gemini 3.5 and 3.8
     Flash reason on every later call in text and parse better there than with the tool, so they
     reply in text; 3.5 Flash Lite still reasons on few later calls in text (7/36 vs 22/36 with
     the tool) and 3.7 Flash writes imagined episodes on its first turns, so they keep the tool
     (paired live chains, notes/format_adapters.md 12). Gemini 3.1 Pro and 3 Flash Preview parse
     in text and lost reasoning with the tool (later turns x0.77, first turns x0.45), and 2.5 Pro
     writes prose into `text`: those three stay on text.
   - `reply_tool_auto`, tool_choice "auto": the same tool, the only adapter a Claude model may
     carry (Anthropic refuses a forced tool call while thinking is on, or turns thinking off;
     notes/gateway_cli_config.md); a reply without a tool call is taken from the message text.
     No roster model carries it: it fixed Claude Sonnet 5.5's XML tool-call text (paired
     replays 23/96 -> 92/96 usable) but cut its thinking on the same contexts (later turns
     x0.59, none at all on some), so Sonnet 5.5 replies in text (notes/format_adapters.md 9).
   - `respond_tool_auto`, tool_choice "auto": the `respond` tool below with a strict schema (in
     Anthropic's tool format on the Anthropic route), the other adapter a Claude model may carry.
     No roster model carries it: on Claude Sonnet 5.5 it parsed 96 of 96 but also cut thinking
     (first turns x0.29, later x0.76; notes/format_adapters.md 11).
   - `respond_tool`, tool_choice "required": `respond(analysis, plan, commands, task_complete)`,
     the fields of Terminus-2's JSON format, serialized back to that JSON. Mistral Large 4
     invents a `bash` tool in text mode (6 of 6 first turns, then every next request is a 400:
     Mistral refuses the empty assistant turn) and misuses `reply(text)` for bare shell commands
     (14 of 24 turns unparseable); with `respond` 20 of 20 turns parsed (notes/pilot_diverse.md).
     Nemotron 3 Nano writes spec JSON, invented tool calls or nothing in text mode (12/24 replays
     usable) and 0/24 with `reply(text)`; 22/24 with `respond`.
   Each call (and each failed attempt) is reported to `on_call` for Terminus-2's turn accounting.

4. **Streaming, with an explicit output cap.** Every call streams (`stream=True`; the reply is
   assembled from the chunks, so Terminus-2 sees the same message): a non-streaming call sends no
   byte until it is done, and Modal redirects (303) a response not started within 150 s, which
   LiteLLM then followed outside the egress proxy (notes/pilot_gpu.md 9.3.5). Each call asks for
   `get_model_output_limit()` tokens (the common track's cap from `terminus_model_info`, also on
   the chat routes, where LiteLLM would otherwise send each provider's default or nothing), and a
   truncated reply is reported to `on_truncation` before Terminus-2 handles it.

5. **The provider's reasoning state goes back with the history** (the common track's protocol
   rule, every route that returns it; `adaptations.REASONING_STATE_RULE`). Upstream's `Chat`
   keeps only each reply's text, so every later request carried the earlier replies without
   their reasoning state, and text-mode Gemini 3.x Flash stopped reasoning after its first calls
   although effort `high` was pinned (notes/roster_mock/google.md 2.1: later calls reasoned on
   0/62, 0/16, 2/29, 6/19; with the details sent back, 70 of 71). The native track keeps this
   state (Claude Code its thinking blocks, Codex its encrypted reasoning, the gateway Gemini
   CLI's signatures). Each reply's state is returned on `StatefulLLMResponse.history_state`;
   `NasChat` stores it on the assistant message, and every later call sends it back unchanged:
   - OpenRouter chat: the reply's `reasoning_details`, collected from the raw stream deltas
     (LiteLLM's assembled message drops them) and merged as streamed (a delta continues the
     previous item of the same type and index);
   - Anthropic Messages: the reply's signed `thinking` / `redacted_thinking` blocks
     (LiteLLM's `thinking_blocks`, which it renders back as content blocks before the text); a
     reply whose thinking and text interleave also keeps its blocks in stream order
     (ANTHROPIC_BLOCKS_KEY) and goes back in that order (`nas_anthropic_messages_pt`: LiteLLM
     put every thinking block first and the API refused the reorder, fairness-r4 FR4-2); every
     request on the anthropic route carries `context_management` clear_thinking_20251015 keep:
     all, as Claude Code sends it (the API default strips earlier thinking for Haiku 4.5 and
     Sonnet 4.5; fairness-r4 FR4-3);
   - OpenAI Responses: the reply's output items (reasoning items with `encrypted_content`, asked
     for with `include`, and the message item), in their order, in place of the plain
     assistant message. `reasoning.context` is "all_turns" for the roster's
     `reasoning_context` models (GPT-6.x, 5.6, 5.5, 5.4, 5.4-mini; the default drops earlier
     turns' items on 5.5 / 5.4 / 5.4-mini and already counts them on GPT-6.x / 5.6), the API
     default elsewhere (all_turns is a 400 on 5.3-codex and older; fairness-r4 FR4-4).
   It adds nothing to the prompt; it returns what the provider sent so the pinned effort holds.
   A request with state that the provider refuses (HTTP 400) is sent once more with it (a
   transient refusal), an Anthropic refusal naming one message drops that message's state only,
   else it goes once without any state; after STATE_FAILURE_LIMIT blamed refusals in a row (an
   answered call with state resets the count; faults-r4 FR4-2) no state is sent; one call is
   sent with the state again STATE_PROBE_FIRST_S (2 min) after that, then after 4, 8, ... min
   (capped at STATE_PROBE_MAX_S), and the state is back on when one is answered (faults-r5
   FR5-3). Each reply's state is kept in the history while the state is off, so a probe and
   every call after the state is back send the whole chain with no gap (all logged on the call
   records, `state`).

6. **One HTTP client per episode, and a no-event watchdog** (soak-r7 SOAK-R7-1). LiteLLM caches
   one async HTTP client per provider for every caller in the process
   (`get_async_httpx_client`, TTL `_DEFAULT_TTL_FOR_HTTPX_CLIENTS` = 3600 s); the first call
   after the TTL builds a new client and evicts the old one, whose `AsyncHTTPHandler.__del__`
   closes its aiohttp session without LiteLLM's in-flight-aware closer, and aiohttp's
   `ResponseHandler.close()` drops the payload and its read timeout: a stream still being read
   on the old client (another trial's) was cut and never returned or raised (Grok 4.7 in
   soak-r7-2h lost the last 60 minutes of its episode). Each `GatewayLiteLLM` therefore owns
   its `AsyncHTTPHandler` (`http_client`, passed as `client=` on every route, Anthropic
   included, so every model gets the same transport; closed with the episode, `aclose`), which
   no other caller can evict. Every stream read (the request, then each event) is also bounded
   by NO_EVENT_TIMEOUT_S: a stream silent for that long raises `HarnessStreamStall`, a harness
   error the retry policy retries (and the void rule counts as harness lost time).

Only the paths Terminus-2 uses through the gateway are implemented (no rollout details, no
`max_thinking_tokens`, no session-id routing headers).
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

import litellm
from harbor.llms.base import ContextLengthExceededError, LLMResponse, OutputLengthExceededError
from harbor.llms.chat import Chat
from harbor.llms.lite_llm import LiteLLM
from litellm.exceptions import AuthenticationError as LiteLLMAuthenticationError
from litellm.exceptions import BadRequestError as LiteLLMBadRequestError
from litellm.litellm_core_utils.prompt_templates import factory as _factory
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from nasbench.agents.adaptations import ReplyMode, ToolChoice, reply_mode, reply_tool_choice
from nasbench.agents.cli_config import CacheTTL

__all__ = [
    "GatewayLiteLLM",
    "HarnessStreamStall",
    "NasChat",
    "ReplyMode",
    "StatefulLLMResponse",
    "ToolChoice",
    "reply_mode",
    "reply_tool_choice",
    "uses_reply_tool",
]

# Assistant-message keys that carry a reply's reasoning state (module docstring, item 5). The
# chat routes use the field names LiteLLM forwards to the provider; the Responses route's key is
# ours and is turned into input items by `_call_responses_streamed`.
OPENROUTER_STATE_KEY = "reasoning_details"
ANTHROPIC_STATE_KEY = "thinking_blocks"
RESPONSES_STATE_KEY = "nas_response_items"
# An Anthropic reply whose thinking and text blocks interleave (thinking, text, thinking, text,
# ...): its blocks in the order the API returned them, sent back in that order (fairness-r4
# FR4-2: LiteLLM resends thinking blocks first and the text joined after them, and the API
# refuses a reordered reply: "thinking ... blocks in the latest assistant message cannot be
# modified"). Ours; `nas_anthropic_messages_pt` turns it into content blocks.
ANTHROPIC_BLOCKS_KEY = "nas_anthropic_blocks"
STATE_KEYS = (OPENROUTER_STATE_KEY, ANTHROPIC_STATE_KEY, RESPONSES_STATE_KEY, ANTHROPIC_BLOCKS_KEY)
HARNESS_USER_AGENT = "nasbench-terminus/1"  # every gateway call of the Terminus-2 host loop
# Consecutive blamed state refusals (HTTP 400 with the state, answered without it, after one
# stateful retry also failed) before the state is turned off (faults-r4 FR4-2).
STATE_FAILURE_LIMIT = 3
# While the state is off, one call is sent with it again STATE_PROBE_FIRST_S after it went off,
# then after 2x, 4x, ... that wait (capped at STATE_PROBE_MAX_S) while those probes are refused;
# an answered probe turns the state back on (faults-r5 FR5-3: a 300-s provider refusal window
# turned DeepSeek V4.1 Flash's state off for the rest of the episode on Terminus-2, while the
# Gemini route restored it once the window ended). A permanent refusal costs about
# log2(T / 120 s) extra 400s per episode (7 in 4 h); recovery comes within about twice the
# outage. Time-based, so slow and fast models get the same recovery lag.
STATE_PROBE_FIRST_S = 120.0
STATE_PROBE_MAX_S = 3600.0
# Claude Code 2.1.322 sends this edit on every request, so the API keeps every earlier thinking
# block it is sent; the Messages API default strips them for Claude Haiku 4.5 and Sonnet 4.5
# (fairness-r4 FR4-3). Terminus-2 sends the same on the anthropic route (LiteLLM adds the
# context-management beta).
KEEP_ALL_THINKING: dict[str, Any] = {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}
# The longest a model stream may go without an event LiteLLM yields (the request's response, then
# each chunk) before the harness gives up on it (module docstring, item 6; soak-r7 SOAK-R7-1).
# One limit for every model, far above any legitimate silence: the gateway's SSE keepalive
# comments never reach LiteLLM's iterator, so a provider's hidden reasoning is silence here.
# The kept production logs' longest call took 289 s and the longest first content 53 s; the
# gateway itself gives up on an upstream silent for 1,800 s (`app.HTTP_TIMEOUT` read), and a
# 32,768-token reply with all of it hidden would need under 18 tokens/s to stay silent that
# long (the slowest measured endpoint's median is 31). A stall that long voids the episode
# anyway (over the 15-min limit); the watchdog keeps the rest of the episode from being lost.
NO_EVENT_TIMEOUT_S = 1800.0
# The client's read timeout on every route (fairness-r8 FR8-2: LiteLLM's defaults were 600 s on
# OpenRouter and Anthropic and 6,000 s on OpenAI Responses): just above the watchdog, so a
# silent stream is always the watchdog's `HarnessStreamStall` (the harness's fault), never an
# httpx read timeout that reads as the provider's; it ends a connection that sends nothing at
# all, keepalives included.
READ_TIMEOUT_MARGIN_S = 30.0
READ_TIMEOUT_S = NO_EVENT_TIMEOUT_S + READ_TIMEOUT_MARGIN_S
# The host log keeps a reply cut at the output cap up to this many characters (the common cap of
# 32,768 tokens is about 130K characters of text).
TRUNCATED_TEXT_MAX_CHARS = 262_144


class HarnessStreamStall(RuntimeError):
    """A model stream yielded no event for `GatewayLiteLLM.no_event_timeout_s` (the harness's
    watchdog; NO_EVENT_TIMEOUT_S): the harness's own failure, retried like any failed call and
    counted as harness lost time by the void rule (`void.terminus_error_fault`)."""


async def _bounded(awaitable: Any, limit_s: float, what: str) -> Any:
    """`await awaitable` within `limit_s`, else HarnessStreamStall (a TimeoutError raised by the
    awaitable itself is passed on unchanged)."""
    scope = asyncio.timeout(limit_s)
    try:
        async with scope:
            return await awaitable
    except TimeoutError as exc:
        if not scope.expired():
            raise
        raise HarnessStreamStall(
            f"no stream event for {limit_s:.0f} s ({what}; nasbench watchdog)"
        ) from exc


async def _close_stream(stream: Any) -> None:
    """Close a LiteLLM stream (its connection) after the watchdog gave up on it, best effort."""
    try:
        closer = getattr(stream, "aclose", None)
        if closer is None:
            closer = getattr(getattr(stream, "response", None), "aclose", None)
        if closer is not None:
            await asyncio.wait_for(closer(), 10.0)
    except Exception:  # the connection may already be gone
        pass


async def read_stream(stream: Any, limit_s: float, events: list[Any] | None = None) -> list[Any]:
    """Every event of a LiteLLM stream, each awaited within `limit_s` (`_bounded`): a stream
    that goes silent raises HarnessStreamStall (and is closed) instead of hanging the turn.
    `events`: the list the events are appended to (the caller's, so a stream that fails midway
    leaves what arrived before the failure there; soak-r9 SOAK-R9-1)."""
    events = [] if events is None else events
    iterator = stream.__aiter__()
    while True:
        try:
            events.append(await _bounded(iterator.__anext__(), limit_s, f"after {len(events)}"))
        except StopAsyncIteration:
            return events
        except HarnessStreamStall:
            await _close_stream(stream)
            raise


def chunk_text(chunks: Iterable[Any]) -> tuple[str, int]:
    """(the reply text, reasoning characters) LiteLLM chat chunks streamed: each delta's
    `content` and its tool calls' argument text (a reply-tool model's reply), and the length of
    its `reasoning_content`. For a stream that failed midway (`on_failed_output`)."""
    text: list[str] = []
    reasoning = 0
    for chunk in chunks:
        for choice in _get(chunk, "choices") or []:
            delta = _get(choice, "delta")
            if delta is None:
                continue
            content = _get(delta, "content")
            if isinstance(content, str):
                text.append(content)
            thought = _get(delta, "reasoning_content")
            if isinstance(thought, str):
                reasoning += len(thought)
            for call in _get(delta, "tool_calls") or []:
                arguments = _get(_get(call, "function"), "arguments")
                if isinstance(arguments, str):
                    text.append(arguments)
    return "".join(text), reasoning


@dataclass
class StatefulLLMResponse(LLMResponse):
    """An LLMResponse with the reply's reasoning state: the fields to store on the assistant
    message in the history (None: nothing to send back)."""

    history_state: dict[str, Any] | None = None


class NasChat(Chat):
    """Harbor's Chat that also stores each reply's reasoning state on its assistant message
    (`StatefulLLMResponse.history_state`), so the next calls send it back."""

    @classmethod
    def from_chat(cls, chat: Chat) -> NasChat:
        """A NasChat continuing `chat` (same model, settings and messages so far)."""
        new = cls(
            chat._model, interleaved_thinking=chat._interleaved_thinking
        )  # pyright: ignore[reportPrivateUsage]
        new.__dict__.update(chat.__dict__)
        return new

    @override
    async def chat(
        self, prompt: str, logging_path: Path | None = None, **kwargs: Any
    ) -> LLMResponse:
        response = await super().chat(prompt, logging_path, **kwargs)
        state = getattr(response, "history_state", None)
        if self._messages and self._messages[-1].get("role") == "assistant":
            if state:
                self._messages[-1].update(state)
            mark_empty_reply(self._messages[-1])
        return response


EMPTY_REPLY = "(empty reply)"


def mark_empty_reply(message: dict[str, Any]) -> None:
    """An assistant turn with no text (a reply that was all reasoning, or cut before any text)
    goes into the history as EMPTY_REPLY: some providers refuse an empty assistant message, and
    then every later call fails (Cohere: "must have non-empty content or tool calls", 48 400s in
    a 15-minute episode; Mistral likewise, notes/pilot_diverse.md). The model is told about the
    empty reply by Terminus-2's parse-error message as before; the history text is the same for
    every model."""
    content = message.get("content")
    if isinstance(content, str) and not content.strip() and not message.get("tool_calls"):
        message["content"] = EMPTY_REPLY


def has_state(messages: Iterable[Any]) -> bool:
    """Whether any message carries reasoning state."""
    return any(isinstance(m, dict) and any(k in m for k in STATE_KEYS) for m in messages)


def without_state(messages: Iterable[Any]) -> list[Any]:
    """The messages with every reasoning-state field removed (copies; the history is kept)."""
    return [
        {k: v for k, v in m.items() if k not in STATE_KEYS} if isinstance(m, dict) else m
        for m in messages
    ]


def merge_reasoning_detail(details: list[dict[str, Any]], item: dict[str, Any]) -> None:
    """Accumulate one streamed OpenRouter `reasoning_details` item: a delta continues the
    previous item of the same type and index (its text, summary or data appended, any other
    non-null field taken), as the gateway's Gemini route merges them."""
    last = details[-1] if details else None
    if last is not None and (last.get("type"), last.get("index")) == (
        item.get("type"),
        item.get("index"),
    ):
        for name, value in item.items():
            if name in ("text", "summary", "data") and isinstance(value, str):
                last[name] = str(last.get(name) or "") + value
            elif value is not None:
                last[name] = value
        return
    details.append(dict(item))


def chat_reasoning_state(chunks: Iterable[Any]) -> dict[str, Any] | None:
    """A streamed chat reply's reasoning state, from LiteLLM's raw chunks:
    - OpenRouter: `reasoning_details` deltas (kept by LiteLLM as extra delta fields), merged;
    - Anthropic: `thinking_blocks` (LiteLLM's per-delta pieces; a piece with a signature ends a
      block, so a block is its pieces' text plus that signature; redacted blocks come whole).
      LiteLLM's own block at the signature joins the thinking of every block so far, so it is
      not used. A block with no signature (cut mid-thinking) cannot be sent back and is dropped.
      A reply whose thinking and text interleave (a thinking block after text) also gets its
      blocks in stream order (ANTHROPIC_BLOCKS_KEY: thinking blocks as above, text blocks from
      the text deltas between them; fairness-r4 FR4-2); a reply of thinking blocks and then text
      (the usual layout) does not, so its request is unchanged."""
    details: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    pieces: list[str] = []
    sequence: list[dict[str, Any]] = []  # Anthropic blocks in stream order
    texts: list[str] = []

    def flush_text() -> None:
        if texts:
            sequence.append({"type": "text", "text": "".join(texts)})
            texts.clear()

    for chunk in chunks:
        for choice in _get(chunk, "choices") or []:
            delta = _get(choice, "delta")
            if delta is None:
                continue
            for item in _get(delta, "reasoning_details") or []:
                if isinstance(item, dict):
                    merge_reasoning_detail(
                        details, item
                    )  # pyright: ignore[reportUnknownArgumentType]
            specific = _get(delta, "provider_specific_fields") or {}
            for block in specific.get("thinking_blocks") or []:
                block = dict(block)
                flush_text()
                if block.get("type") == "redacted_thinking":
                    blocks.append(block)
                    sequence.append(block)
                elif block.get("signature"):
                    done = {
                        "type": "thinking",
                        "thinking": "".join(pieces),
                        "signature": block["signature"],
                    }
                    blocks.append(done)
                    sequence.append(done)
                    pieces = []
                elif isinstance(block.get("thinking"), str):
                    pieces.append(block["thinking"])
            content = _get(delta, "content")
            if isinstance(content, str) and content:
                texts.append(content)
    flush_text()
    state: dict[str, Any] = {}
    if details:
        state[OPENROUTER_STATE_KEY] = details
    if blocks:
        state[ANTHROPIC_STATE_KEY] = blocks
        first_text = next((i for i, b in enumerate(sequence) if b["type"] == "text"), None)
        if first_text is not None and any(b["type"] != "text" for b in sequence[first_text + 1 :]):
            state[ANTHROPIC_BLOCKS_KEY] = sequence
    return state or None


_BLOCK_SENTINEL = "nasbench-anthropic-block-{}-of-a-reply-kept-in-order"


def ordered_anthropic_messages(messages: Sequence[Any]) -> tuple[list[Any], dict[str, Any]]:
    """The messages with each interleaved Anthropic reply (ANTHROPIC_BLOCKS_KEY) as list
    content in its blocks' order, every thinking / redacted_thinking block stood in for by a
    sentinel text block, and the sentinels' blocks. LiteLLM's message conversion then keeps the
    text blocks where they are (with the reply's cache breakpoint on its last text block) and
    `nas_anthropic_messages_pt` puts each block back verbatim, so LiteLLM's own handling of
    thinking blocks (all first; signed blocks with empty text and redacted blocks in list
    content dropped) never touches them. Other messages are unchanged (byte-identical
    requests for the usual thinking-then-text replies)."""
    stash: dict[str, Any] = {}
    out: list[Any] = []
    for message in messages:
        blocks = message.get(ANTHROPIC_BLOCKS_KEY) if isinstance(message, dict) else None
        if not isinstance(blocks, list) or not blocks:
            out.append(message)
            continue
        old = message.get("content")
        marks = (
            [b.get("cache_control") for b in old if isinstance(b, dict)]
            if isinstance(old, list)
            else []
        )
        cache = next((c for c in reversed(marks) if c), None)
        content: list[dict[str, Any]] = []
        for block in blocks:  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":  # pyright: ignore[reportUnknownMemberType]
                content.append({"type": "text", "text": block.get("text")})  # pyright: ignore
            else:
                key = _BLOCK_SENTINEL.format(len(stash))
                stash[key] = copy.deepcopy(block)
                content.append({"type": "text", "text": key})
        texts = [i for i, b in enumerate(content) if b["text"] not in stash]
        if cache is not None and texts:
            content[texts[-1]]["cache_control"] = cache
        kept = {
            k: v for k, v in message.items() if k not in (ANTHROPIC_BLOCKS_KEY, ANTHROPIC_STATE_KEY)
        }
        out.append({**kept, "content": content})
    return out, stash


_ORIGINAL_ANTHROPIC_MESSAGES_PT: Callable[..., Any] = _factory.anthropic_messages_pt


def nas_anthropic_messages_pt(messages: Any, model: str, llm_provider: str) -> Any:
    """LiteLLM's `anthropic_messages_pt` (Anthropic Messages conversion) with interleaved
    replies sent back in their own block order (`ordered_anthropic_messages`; fairness-r4
    FR4-2). Installed in place of LiteLLM's (its Anthropic transform imports it at call time);
    pinned to LiteLLM 1.97.0 by uv.lock, and tests/test_agents_reasoning_state.py fails if the
    patch stops applying."""
    prepared, stash = ordered_anthropic_messages(list(messages))
    converted = _ORIGINAL_ANTHROPIC_MESSAGES_PT(
        messages=prepared, model=model, llm_provider=llm_provider
    )
    if stash:
        for message in converted:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for i, block in enumerate(content):  # pyright: ignore[reportUnknownVariableType]
                text = block.get("text") if isinstance(block, dict) else None  # pyright: ignore
                if block.get("type") == "text" and text in stash:  # pyright: ignore
                    content[i] = stash[text]
    return converted


_factory.anthropic_messages_pt = nas_anthropic_messages_pt

# A refusal that names one assistant message whose thinking blocks the API saw as modified.
_MODIFIED = re.compile(r"messages\.(\d+)\.content\.\d+:[^\n]*?cannot be modified")
_USER_ROLES = frozenset({"user", "tool", "function"})


# A provider refusal relayed in-band after the gateway's early headers (relay `_late_error`):
# "nasbench gateway: upstream 400: ..." (408 and 429 are retried, not refusals).
LATE_REFUSAL = re.compile(r"nasbench gateway: upstream (4(?!08|29)\d\d)\b")


def refused_message(error: BaseException, messages: Sequence[Any]) -> list[int] | None:
    """The indices into `messages` (the request's chat messages, the new prompt last) of the
    assistant message an Anthropic "cannot be modified" refusal names (`messages.N`), mapped the
    way LiteLLM builds the Messages request: system messages leave, consecutive user / tool and
    consecutive assistant messages merge. None if the error names none."""
    found = _MODIFIED.search(str(error))
    if found is None:
        return None
    wanted = int(found.group(1))
    groups: list[tuple[str, list[int]]] = []
    for i, message in enumerate(messages):
        role = _get(message, "role")
        if role == "system":
            continue
        kind = "user" if role in _USER_ROLES else str(role)
        if groups and groups[-1][0] == kind:
            groups[-1][1].append(i)
        else:
            groups.append((kind, [i]))
    if wanted >= len(groups) or groups[wanted][0] != "assistant":
        return None
    return groups[wanted][1]


async def tap_raw_chunks(stream: Any) -> list[Any]:
    """Record the provider chunks LiteLLM's stream wrapper reads, before it filters them: it
    drops a chunk whose delta holds only fields it does not know, and OpenRouter sends Gemini's
    thought signature (`reasoning.encrypted`) in such a chunk. Returns the list the chunks are
    appended to as the stream is read (empty if the stream has no provider iterator)."""
    raw: list[Any] = []
    if getattr(stream, "completion_stream", None) is None and hasattr(stream, "fetch_stream"):
        await stream.fetch_stream()
    inner = getattr(stream, "completion_stream", None)
    if inner is None or not hasattr(inner, "__aiter__"):
        return raw

    async def tee() -> Any:
        async for item in inner:
            raw.append(item)
            yield item

    stream.completion_stream = tee()
    return raw


def response_items(output: Iterable[Any]) -> list[dict[str, Any]]:
    """A Responses-API reply's output items as JSON objects, to send back as input items."""
    items: list[dict[str, Any]] = []
    for item in output:
        if isinstance(item, BaseModel):
            items.append(item.model_dump(mode="json", exclude_none=True))
        elif isinstance(item, dict):
            items.append(dict(item))  # pyright: ignore[reportUnknownArgumentType]
    return items


MAX_CACHE_BREAKPOINTS = 4  # Anthropic's limit per request (Harbor's add_anthropic_caching)
REPLY_TOOL_NAME = "reply"
REPLY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": REPLY_TOOL_NAME,
        "description": (
            "Send your reply. `text` is your complete reply, exactly as you would otherwise "
            "write it."
        ),
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Your complete reply."}},
            "required": ["text"],
        },
    },
}
RESPOND_TOOL_NAME = "respond"
RESPOND_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": RESPOND_TOOL_NAME,
        "description": "Send your reply in the response format the instructions describe.",
        "parameters": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string"},
                "plan": {"type": "string"},
                "commands": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "keystrokes": {"type": "string"},
                            "duration": {"type": "number"},
                        },
                        "required": ["keystrokes"],
                    },
                },
                "task_complete": {"type": "boolean"},
            },
            "required": ["analysis", "plan", "commands"],
        },
    },
}
# Which models reply through which tool: `nasbench.agents.adaptations` (recorded per cell in the
# batch manifest).
REPLY_MODE_TOOLS: dict[ReplyMode, dict[str, Any]] = {"reply": REPLY_TOOL, "respond": RESPOND_TOOL}
# `respond` with tool_choice "auto" (`respond_tool_auto`) is strict: the provider constrains the
# arguments to the schema (every object closed; Anthropic's strict tool use, sent in Anthropic's
# own tool format, which LiteLLM passes through unchanged).
_RESPOND_ITEM = {
    "type": "object",
    "properties": {"keystrokes": {"type": "string"}, "duration": {"type": "number"}},
    "required": ["keystrokes"],
    "additionalProperties": False,
}
STRICT_RESPOND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "plan": {"type": "string"},
        "commands": {"type": "array", "items": _RESPOND_ITEM},
        "task_complete": {"type": "boolean"},
    },
    "required": ["analysis", "plan", "commands"],
    "additionalProperties": False,
}


def reply_tools(mode: ReplyMode, tool_choice: ToolChoice, anthropic: bool) -> list[dict[str, Any]]:
    """The declared reply tool for a reply mode (strict `respond` with tool_choice auto)."""
    tool = REPLY_MODE_TOOLS[mode]
    if mode != "respond" or tool_choice != "auto":
        return [tool]
    function = tool["function"]
    if anthropic:
        return [
            {
                "name": function["name"],
                "description": function["description"],
                "input_schema": STRICT_RESPOND_SCHEMA,
                "strict": True,
            }
        ]
    strict = {**function, "parameters": STRICT_RESPOND_SCHEMA, "strict": True}
    return [{"type": "function", "function": strict}]


def uses_reply_tool(model: str) -> bool:
    """Whether the model's replies travel through a declared tool (not the message text)."""
    return reply_mode(model) != "text"


def is_anthropic_model(model_name: str) -> bool:
    """Whether Harbor would add Anthropic cache breakpoints (same test as add_anthropic_caching)."""
    name = model_name.lower()
    return "anthropic" in name or "claude" in name


def cache_control(ttl: CacheTTL) -> dict[str, str]:
    """A breakpoint; 5 minutes is the API default, so it is sent as Harbor sends it (no ttl)."""
    return {"type": "ephemeral"} if ttl == "5m" else {"type": "ephemeral", "ttl": ttl}


def add_cache_breakpoints(messages: Sequence[Any], ttl: CacheTTL) -> list[Any]:
    """Harbor's add_anthropic_caching with an explicit TTL: the newest content blocks get a
    breakpoint, at most MAX_CACHE_BREAKPOINTS in all (every breakpoint has the same TTL, so
    Anthropic's longer-TTL-first ordering rule always holds)."""
    marked = copy.deepcopy(list(messages))
    remaining = MAX_CACHE_BREAKPOINTS
    for message in reversed(marked):
        if remaining <= 0:
            break
        if not isinstance(message, dict):
            continue
        content: Any = message.get("content")
        if isinstance(content, str):
            message["content"] = [
                {"type": "text", "text": content, "cache_control": cache_control(ttl)}
            ]
            remaining -= 1
        elif isinstance(content, list):
            for block in reversed(content):
                if remaining <= 0:
                    break
                if isinstance(block, dict) and "type" in block:
                    block["cache_control"] = cache_control(ttl)
                    remaining -= 1
    return marked


def respond_from_message(message: Any) -> str:
    """The reply in a chat-completion message with `respond` calls, as Terminus-2 JSON: the
    first call's arguments, with the commands of any further calls appended (a model that calls
    the tool once per command meant all of them), `task_complete` if any call set it. Arguments
    that are not a JSON object are returned as they came (the Terminus parser then reports the
    problem to the model, as for any malformed reply); no call at all gives the message text."""
    merged: dict[str, Any] | None = None
    for call in _get(message, "tool_calls") or []:
        function = _get(call, "function")
        raw = _get(function, "arguments")
        if _get(function, "name") != RESPOND_TOOL_NAME or not isinstance(raw, str):
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            if merged is None:
                return raw
            continue
        if merged is None:
            merged = dict(parsed)  # pyright: ignore[reportUnknownArgumentType]
            continue
        extra = parsed.get("commands")  # pyright: ignore[reportUnknownMemberType]
        if isinstance(merged.get("commands"), list) and isinstance(extra, list):
            merged["commands"] = [*merged["commands"], *extra]
        if parsed.get("task_complete") is True:  # pyright: ignore[reportUnknownMemberType]
            merged["task_complete"] = True
    if merged is not None:
        return json.dumps(merged, indent=2)
    content = _get(message, "content")
    return content if isinstance(content, str) else ""


def called_tool(message: Any, name: str) -> bool:
    """Whether a chat-completion message calls the tool `name`."""
    return any(
        _get(_get(call, "function"), "name") == name for call in _get(message, "tool_calls") or []
    )


def reply_from_message(message: Any) -> str:
    """The reply in a chat-completion message: the first `reply` call's `text`, else the message
    text (tool_choice "auto" lets a model answer without the tool). Arguments that are not a JSON
    object with a string `text` are returned as they came, so the Terminus parser reports the
    problem to the model as for any malformed reply."""
    for call in _get(message, "tool_calls") or []:
        function = _get(call, "function")
        if _get(function, "name") != REPLY_TOOL_NAME:
            continue
        raw = _get(function, "arguments")
        if not isinstance(raw, str):
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw
        text = parsed.get("text") if isinstance(parsed, dict) else None
        return text if isinstance(text, str) else raw
    content = _get(message, "content")
    return content if isinstance(content, str) else ""


def _get(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


class GatewayLiteLLM(LiteLLM):
    """Harbor's LiteLLM with the changes in the module docstring."""

    def __init__(
        self,
        *,
        cache_ttl: CacheTTL = "1h",
        reply_mode: ReplyMode = "text",
        reply_tool_choice: ToolChoice = "required",
        on_truncation: Callable[[dict[str, Any]], None] | None = None,
        on_call: Callable[[dict[str, Any]], None] | None = None,
        reasoning_context: str | None = None,
        on_failed_output: Callable[[dict[str, Any]], None] | None = None,
        **kwargs: Any,
    ):
        """`reply_tool_choice` applies only with a reply tool (`reply_mode` not "text").
        `on_call` gets one record per attempt: `outcome` ("ok", "truncated" or "error"), `error`,
        `finish_reason`, `via` ("tool" when the reply came from the reply tool, else "text"),
        `output_tokens`, `reasoning_tokens` (None for Anthropic, where LiteLLM reports 0 whether
        or not the model thought: the gateway log has the count), `partial_chars` (a failed
        attempt's reply text streamed before it failed) and `latency_s`. `on_failed_output`
        gets the text of an attempt that failed after content arrived (an in-band provider
        error midway, LiteLLM's MidStreamFallbackError), as `on_truncation` gets a cut one
        (soak-r9 SOAK-R9-1: LiteLLM discards it)."""
        super().__init__(**kwargs)
        self.cache_ttl: CacheTTL = cache_ttl
        self.reply_mode: ReplyMode = reply_mode
        self.reply_tool_choice: ToolChoice = reply_tool_choice
        # True while Terminus-2 summarizes (`NasTerminus2._summarize`): a `respond`-tool model
        # then answers in text (the summary prompts ask for prose; fairness-r3 FR3-7).
        self.summarizing = False
        # The output tokens the next summarization call may ask for when its prompt leaves less
        # than the output cap in the window (`NasTerminus2._run_subagent`; adaptations.
        # SUMMARY_MESSAGE_TOKENS): None, the cap.
        self.output_room: int | None = None
        self.on_truncation = on_truncation
        self.on_call = on_call
        self.on_failed_output = on_failed_output
        self._last_call: dict[str, Any] = {}
        self._partial: tuple[str, int] | None = None  # this attempt's text if it failed midway
        self.send_state = True  # module docstring, item 5
        self.consecutive_state_failures = 0  # blamed state refusals in a row (faults-r4 FR4-2)
        self.state_failures_total = 0
        # While the state is off (faults-r5 FR5-3): since when, when the next call goes with the
        # state again, and how many such probes were refused in a row.
        self.clock: Callable[[], float] = time.time
        self.state_off_since: float | None = None
        self.next_state_probe: float | None = None
        self.state_probes_failed = 0
        self.state_reenables = 0
        # The roster's `reasoning_context` for an OpenAI Responses model ("all_turns": earlier
        # turns' reasoning items are kept; fairness-r4 FR4-4), sent while the state is.
        self.reasoning_context = reasoning_context
        # The state of the last reply cut at the output cap: Terminus-2 stores that reply itself
        # (`NasTerminus2._query_llm` attaches it), so a later block chain has no gap.
        self.truncated_state: tuple[str, dict[str, Any]] | None = None
        # This episode's own HTTP client (module docstring, item 6), made in the event loop that
        # uses it, and the watchdog's limit.
        self._http: AsyncHTTPHandler | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None
        self.no_event_timeout_s = NO_EVENT_TIMEOUT_S

    def http_client(self) -> AsyncHTTPHandler:
        """This episode's own LiteLLM HTTP client (module docstring, item 6): never in LiteLLM's
        shared per-provider cache, so no other caller's call can evict and close it while one of
        this episode's streams is read. Made for the running event loop (a new loop, as in
        tests that call `asyncio.run` per call, gets a new client)."""
        loop = asyncio.get_running_loop()
        if self._http is None or self._http_loop is not loop:
            self._http = AsyncHTTPHandler()
            self._http_loop = loop
        return self._http

    async def aclose(self) -> None:
        """Close this episode's HTTP client (the episode is over)."""
        http, self._http, self._http_loop = self._http, None, None
        if http is not None:
            try:
                await http.close()
            except Exception:  # closing must never fail the episode's close
                pass

    @override
    def get_model_output_limit(self) -> int | None:
        """The common output cap (`terminus_model_info`), or less while `output_room` is set: a
        summarization call whose prompt leaves less room in the window (the pre-compaction
        window rule, adaptations.PRECOMPACT_RULE)."""
        cap = super().get_model_output_limit()
        room = self.output_room
        if room is None:
            return cap
        return room if cap is None else min(cap, room)

    def _keep_cut_reply(self) -> bool:
        """Whether a reply cut at its output limit is returned as it is (marked `cut_kept` in
        its call record) instead of raising: only a summarization call whose output room the
        window cut below the common cap (`output_room`; RC-3): the harness, not the model, set
        that limit, so the prose written so far is the summary (or the answers), not a failed
        summarization. Every other cut reply raises, as upstream's client does."""
        if self.output_room is None:
            return False
        self._last_call["cut_kept"] = True
        return True

    @property
    def reply_tool(self) -> bool:
        return self.reply_mode != "text"

    @property
    def anthropic_route(self) -> bool:
        """The direct Anthropic Messages route (LiteLLM's Anthropic provider)."""
        return is_anthropic_model(self._model_name) and not self._model_name.startswith(
            "openrouter/"
        )

    @property
    def call_mode(self) -> ReplyMode:
        """How this call's reply travels: the model's reply mode, except text for a `respond`
        model's summarization calls (`summarizing`)."""
        return "text" if self.summarizing and self.reply_mode == "respond" else self.reply_mode

    @override
    def _build_base_kwargs(self, logging_path: Path | None = None) -> dict[str, Any]:
        """Harbor's base kwargs, with the harness's own User-Agent (HARNESS_USER_AGENT): the
        void rule counts an abandoned LLM call as harness time only from the cell's harness
        client (security-r2 SEC-R2-4); LiteLLM's default (`litellm/<version>`) names nobody.
        In an event loop, also this episode's own HTTP client (`http_client`; soak-r7
        SOAK-R7-1), which every route (chat completions and Responses) passes to LiteLLM. One
        client read timeout for every route, the watchdog's `no_event_timeout_s` plus
        READ_TIMEOUT_MARGIN_S (fairness-r8 FR8-2: LiteLLM's own defaults gave 600 s on
        OpenRouter and Anthropic and 6,000 s on the OpenAI Responses route; recorded in the
        manifest as `terminus_read_timeout_s`)."""
        kwargs = super()._build_base_kwargs(logging_path)
        headers = dict(kwargs.get("extra_headers") or {})
        headers["User-Agent"] = HARNESS_USER_AGENT
        kwargs["extra_headers"] = headers
        kwargs["timeout"] = self.no_event_timeout_s + READ_TIMEOUT_MARGIN_S
        try:
            kwargs["client"] = self.http_client()
        except RuntimeError:  # no running event loop (never on a call path)
            pass
        return kwargs

    @override
    async def call(  # pyright: ignore[reportIncompatibleVariableOverride]
        self,
        prompt: str,
        message_history: Sequence[Any] = (),
        response_format: dict[str, Any] | type[BaseModel] | None = None,
        logging_path: Path | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        # Harbor's `call` is a tenacity-wrapped method; ours wraps `_call` with the same policy.
        return await self._call(prompt, message_history, response_format, logging_path, **kwargs)

    @retry(  # Harbor's LiteLLM.call policy
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=15),
        retry=(
            retry_if_exception_type(Exception)
            & retry_if_not_exception_type(
                (ContextLengthExceededError, OutputLengthExceededError, LiteLLMAuthenticationError)
            )
        ),
        reraise=True,
    )
    async def _call(
        self,
        prompt: str,
        message_history: Sequence[Any],
        response_format: dict[str, Any] | type[BaseModel] | None,
        logging_path: Path | None,
        **kwargs: Any,
    ) -> LLMResponse:
        # Never server-side state: the next request always carries the whole conversation.
        kwargs.pop("previous_response_id", None)
        if response_format is not None:
            raise ValueError("Terminus-2 through the gateway sends no response_format")
        self._last_call = {}
        self._partial = None
        start = time.monotonic()
        started = time.time()
        history = list(message_history)
        probe = self._probe_due() and has_state(history)
        if not self.send_state and not probe:
            history = without_state(history)
        try:
            if probe:
                response = await self._state_probe(prompt, history, logging_path, **kwargs)
            else:
                try:
                    response = await self._dispatch(prompt, history, logging_path, **kwargs)
                except LiteLLMBadRequestError as exc:
                    if not has_state(history):
                        raise
                    response = await self._after_state_refusal(
                        exc, prompt, history, logging_path, **kwargs
                    )
                else:
                    if has_state(history):  # an answered call with state ends a refusal streak
                        self.consecutive_state_failures = 0
        except OutputLengthExceededError as exc:
            self._report_call("truncated", start, started)
            if self.on_truncation is not None:
                truncated = getattr(exc, "truncated_response", None)
                text = truncated if isinstance(truncated, str) else None
                self.on_truncation(
                    {
                        "model": self._model_name,
                        "max_output_tokens": self.get_model_output_limit(),
                        "truncated_chars": len(text) if text is not None else None,
                        # The cut reply itself (Terminus-2 keeps it in the history, but neither
                        # its trajectory nor any other record has it; review e2ereview: Opus
                        # 5.5's 48,705-character invented session in e2e-3h was lost).
                        "text": None if text is None else text[:TRUNCATED_TEXT_MAX_CHARS],
                    }
                )
            raise
        except asyncio.CancelledError:
            # The deadline (or a stop) cancelled the call while it was in flight: recorded, so the
            # cancelled turn shows it (soak-r7 SOAK-R7-2; `turn_accounting` counts it as an
            # attempt, not as a failed call).
            self._report_call("cancelled", start, started)
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            self._failed_output(error)
            self._report_call("error", start, started, error=error)
            raise
        self._report_call("ok", start, started)
        return response

    def _failed_output(self, error: str) -> None:
        """An attempt that failed after its reply began: its text's size goes into the call
        record (`partial_chars`, `partial_reasoning_chars`) and the text to `on_failed_output`."""
        if self._partial is None:
            return
        text, reasoning = self._partial
        self._partial = None
        if not text and not reasoning:
            return
        self._last_call["partial_chars"] = len(text)
        self._last_call["partial_reasoning_chars"] = reasoning
        if self.on_failed_output is not None:
            self.on_failed_output(
                {
                    "model": self._model_name,
                    "max_output_tokens": self.get_model_output_limit(),
                    "error": error,
                    "chars": len(text),
                    "reasoning_chars": reasoning,
                    "text": text[:TRUNCATED_TEXT_MAX_CHARS],
                }
            )

    async def _after_state_refusal(
        self,
        exc: LiteLLMBadRequestError,
        prompt: str,
        history: list[Any],
        logging_path: Path | None,
        **kwargs: Any,
    ) -> LLMResponse:
        """The provider refused (HTTP 400) a request that carried reasoning state (module
        docstring, item 5). In order:
        1. a refusal that names one assistant message whose thinking blocks it saw as modified
           (Anthropic, `refused_message`): that message's state is dropped from the history for
           good and the call retried, not counted (fairness-r4 FR4-2: one bad reply must not
           switch the state off for the episode);
        2. the same request with its state once more: if answered, the refusal was transient
           (`transient`), not blamed and not counted (faults-r4 FR4-2: three single refusals
           minutes apart turned Gemini 3.8 Flash's state off for the episode);
        3. without any state: if answered, the state is blamed (`blamed`), and after
           STATE_FAILURE_LIMIT consecutive blamed refusals (an answered call with state resets
           the count) no state is sent for the rest of the episode; if refused too, the request
           itself was bad and the state is not blamed (fairness-r2: Cohere's empty message).
        Each step is recorded in the call's `state` note."""
        note: dict[str, Any] = {
            "refused": f"{type(exc).__name__}: {exc}"[:300],
            "failures": self.consecutive_state_failures,
            "total": self.state_failures_total,
            "disabled": not self.send_state,
            "blamed": False,
            "transient": False,
        }
        self._last_call = {"state": note}
        target = refused_message(exc, [*history, {"role": "user", "content": prompt}])
        if target is not None:
            for i in target:
                if isinstance(history[i], dict):
                    for key in STATE_KEYS:
                        history[i].pop(key, None)  # pyright: ignore[reportUnknownMemberType]
            note["dropped_message"] = target
            try:
                response = await self._dispatch(prompt, history, logging_path, **kwargs)
            except LiteLLMBadRequestError as again:
                if not has_state(history):
                    raise
                note["refused_after_drop"] = f"{type(again).__name__}: {again}"[:300]
            else:
                if has_state(history):
                    self.consecutive_state_failures = 0
                self._last_call["state"] = note
                return response
        try:
            response = await self._dispatch(prompt, history, logging_path, **kwargs)
        except LiteLLMBadRequestError:
            pass
        else:
            note["transient"] = True
            self.consecutive_state_failures = 0
            self._last_call["state"] = note
            return response
        response = await self._dispatch(
            prompt, without_state(history), logging_path, stateful=False, **kwargs
        )
        self.consecutive_state_failures += 1
        self.state_failures_total += 1
        if self.consecutive_state_failures >= STATE_FAILURE_LIMIT:
            self._turn_state_off()
        note |= {
            "failures": self.consecutive_state_failures,
            "total": self.state_failures_total,
            "disabled": not self.send_state,
            "blamed": True,
        }
        self._last_call["state"] = note
        return response

    def _turn_state_off(self) -> None:
        """STATE_FAILURE_LIMIT blamed refusals in a row: no state is sent until a probe with the
        state is answered (`_state_probe`, STATE_PROBE_FIRST_S from now)."""
        now = self.clock()
        self.send_state = False
        self.state_off_since = now
        self.state_probes_failed = 0
        self.next_state_probe = now + STATE_PROBE_FIRST_S

    def _probe_due(self) -> bool:
        return (
            not self.send_state
            and self.next_state_probe is not None
            and self.clock() >= self.next_state_probe
        )

    async def _state_probe(
        self, prompt: str, history: list[Any], logging_path: Path | None, **kwargs: Any
    ) -> LLMResponse:
        """The state is off and its next probe is due: this call goes with the whole history's
        state (every reply's, also those made while it was off). Answered: the state is back on
        (`reenabled`, `off_s`). Refused (400): the call goes once without state (no second
        stateful try), the state stays off and the next probe is due after
        min(2^k x STATE_PROBE_FIRST_S, STATE_PROBE_MAX_S), k = probes refused so far (faults-r5
        FR5-3). Recorded in the call's `state` note."""
        now = self.clock()
        off_s = round(now - self.state_off_since, 1) if self.state_off_since is not None else None
        note: dict[str, Any] = {
            "probe": True,
            "failures": self.consecutive_state_failures,
            "total": self.state_failures_total,
            "blamed": False,
            "transient": False,
            "off_s": off_s,
        }
        try:
            response = await self._dispatch(prompt, history, logging_path, **kwargs)
        except LiteLLMBadRequestError as exc:
            note["refused"] = f"{type(exc).__name__}: {exc}"[:300]
            response = await self._dispatch(
                prompt, without_state(history), logging_path, stateful=False, **kwargs
            )
            self.state_probes_failed += 1
            self.state_failures_total += 1
            wait = min(2**self.state_probes_failed * STATE_PROBE_FIRST_S, STATE_PROBE_MAX_S)
            self.next_state_probe = now + wait
            note |= {
                "total": self.state_failures_total,
                "reenabled": False,
                "disabled": True,
                "next_probe_s": wait,
            }
        else:
            self.send_state = True
            self.consecutive_state_failures = 0
            self.state_off_since = self.next_state_probe = None
            self.state_probes_failed = 0
            self.state_reenables += 1
            note |= {"reenabled": True, "disabled": False}
        self._last_call["state"] = note
        return response

    async def _dispatch(
        self,
        prompt: str,
        history: list[Any],
        logging_path: Path | None,
        stateful: bool = True,
        **kwargs: Any,
    ) -> LLMResponse:
        """One request; `stateful` False for the retry without state (no reasoning.context).

        A provider 4xx (other than 408 / 429) that arrived in-band, after the gateway's early
        headers ("nasbench gateway: upstream 400: ..."), is raised as a BadRequestError, as the
        same refusal before the headers is, so the state refusal handling runs on every route
        (fairness-r6 FR6-9: it ran only on OpenRouter, whose in-band errors carry a code)."""
        try:
            if self._use_responses_api:
                return await self._call_responses_streamed(
                    prompt, history, logging_path, stateful=stateful, **kwargs
                )
            return await self._call_chat(prompt, history, logging_path, **kwargs)
        except (LiteLLMBadRequestError, ContextLengthExceededError):
            raise
        except Exception as exc:
            if LATE_REFUSAL.search(str(exc)) is None:
                raise
            error = LiteLLMBadRequestError(
                message=str(exc)[:4000],
                model=self._model_name,
                llm_provider=self._model_name.split("/", 1)[0],
            )
            # A context-length refusal that arrived in-band is Harbor's ContextLengthExceededError,
            # as the same refusal before the headers is, so Terminus-2 summarizes (fairness-r7
            # FR7-9: it was retried as a state refusal and never led to a summarization).
            if self._is_context_length_error(error):
                raise ContextLengthExceededError from exc
            raise error from exc

    def _keep_truncated_state(self, content: str, state: dict[str, Any] | None) -> None:
        # Kept while the state is off too: a later probe sends the whole chain (faults-r5 FR5-3).
        self.truncated_state = (content, state) if state else None

    def _report_call(
        self, outcome: str, start: float, started: float, error: str | None = None
    ) -> None:
        """One attempt for `on_call`; `start` is its monotonic start, `started` its unix start
        (the void rule's span of a failed turn starts at its first failed call; fairness-r2)."""
        if self.on_call is None:
            return
        record: dict[str, Any] = {
            "outcome": outcome,
            "error": error,
            "finish_reason": None,
            "via": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            **self._last_call,
            "started": round(started, 3),
            "latency_s": round(time.monotonic() - start, 2),
        }
        self.on_call(record)

    async def _call_chat(
        self,
        prompt: str,
        message_history: Sequence[Any],
        logging_path: Path | None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Chat Completions (LiteLLM's Anthropic and OpenRouter providers), as Harbor's chat path
        but with our cache TTL and, for reply-tool models, their reply tool."""
        messages: list[Any] = [*message_history, {"role": "user", "content": prompt}]
        if is_anthropic_model(self._model_name):
            messages = add_cache_breakpoints(messages, self.cache_ttl)
        request: dict[str, Any] = {
            **self._build_base_kwargs(logging_path),
            "messages": messages,
            "reasoning_effort": self._reasoning_effort,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if (max_tokens := self.get_model_output_limit()) is not None:
            request["max_tokens"] = max_tokens
        if self._temperature is not None:
            request["temperature"] = self._temperature
        if self.anthropic_route:
            # Keep every earlier thinking block, as Claude Code does (KEEP_ALL_THINKING).
            request["context_management"] = copy.deepcopy(KEEP_ALL_THINKING)
        mode = self.call_mode
        if mode != "text":
            request["tools"] = reply_tools(
                mode,
                self.reply_tool_choice,
                is_anthropic_model(self._model_name)
                and not self._model_name.startswith("openrouter/"),
            )
            request["tool_choice"] = self.reply_tool_choice
        request.update(kwargs)
        limit = self.no_event_timeout_s
        chunks: list[Any] = []
        try:
            stream: Any = await _bounded(litellm.acompletion(**request), limit, "the response")
            raw = await _bounded(tap_raw_chunks(stream), limit, "the stream's start")
            await read_stream(stream, limit, chunks)
            response: Any = litellm.stream_chunk_builder(chunks, messages=messages)
        except Exception as exc:
            self._partial = chunk_text(chunks)
            self._handle_litellm_error(exc)
        if response is None:
            raise RuntimeError(f"{self._model_name}: the stream ended without a reply")
        choice = response["choices"][0]
        message = choice["message"]
        state = chat_reasoning_state(raw if raw else chunks)
        if state is not None:  # the route's own form only
            wanted = (
                (OPENROUTER_STATE_KEY,)
                if self._model_name.startswith("openrouter/")
                else (ANTHROPIC_STATE_KEY, ANTHROPIC_BLOCKS_KEY)
            )
            if message.get("tool_calls"):  # never reorder around tool calls: LiteLLM's layout
                wanted = tuple(k for k in wanted if k != ANTHROPIC_BLOCKS_KEY)
            state = {k: v for k, v in state.items() if k in wanted} or None
        via = "text"
        if mode == "reply":
            content = reply_from_message(message)
            via = "tool" if called_tool(message, REPLY_TOOL_NAME) else "text"
        elif mode == "respond":
            content = respond_from_message(message)
            via = "tool" if called_tool(message, RESPOND_TOOL_NAME) else "text"
        else:
            content = message.get("content") or ""
        usage: Any = response.get("usage")
        details: Any = _get(usage, "completion_tokens_details")
        self._last_call = {
            "finish_reason": choice.get("finish_reason"),
            "via": via,
            "output_tokens": _get(usage, "completion_tokens"),
            # LiteLLM reports 0 reasoning tokens for every Anthropic call, thinking or not (the
            # mock pilot's Claude turns: all 0); None says "not seen here: use the gateway log".
            "reasoning_tokens": (
                None if is_anthropic_model(self._model_name) else _get(details, "reasoning_tokens")
            ),
            "state_keys": sorted(state) if state else [],
        }
        if choice.get("finish_reason") == "length" and not self._keep_cut_reply():
            self._keep_truncated_state(content, state)
            raise OutputLengthExceededError(
                f"Model {self._model_name} hit max_tokens limit. Response was truncated.",
                truncated_response=content,
            )
        return StatefulLLMResponse(
            content=content,
            reasoning_content=message.get("reasoning_content"),
            model_name=response.get("model"),
            usage=self._extract_usage_info(response),
            history_state=state,  # kept while the state is off too (faults-r5 FR5-3)
        )

    async def _call_responses_streamed(
        self,
        prompt: str,
        message_history: list[Any],
        logging_path: Path | None,
        stateful: bool = True,
        **kwargs: Any,
    ) -> LLMResponse:
        """Harbor's `_call_responses` (full history, effort, output cap from model_info), but
        streamed: the reply is the final `response.completed` / `response.incomplete` event's
        response object, read exactly as Harbor reads a non-streamed one. `reasoning.context`
        is the roster's `reasoning_context` while the state is sent (not on the one retry
        without state, nor while the state is off, except on its retry with the state: a
        refusal it caused cannot repeat)."""
        request: dict[str, Any] = self._build_base_kwargs(logging_path)
        if self._reasoning_effort is not None:
            request["reasoning"] = {"effort": self._reasoning_effort}
            # With store=false (the gateway's pin) only encrypted items come back; asked for
            # also while the state is off, so the history keeps every reply's items for a probe
            # (faults-r5 FR5-3). `reasoning.context` goes only with the state.
            request["include"] = ["reasoning.encrypted_content"]
            sending = has_state(message_history) or self.send_state
            if stateful and sending and self.reasoning_context is not None:
                request["reasoning"]["context"] = self.reasoning_context
        if (max_output_tokens := self.get_model_output_limit()) is not None:
            request["max_output_tokens"] = max_output_tokens
        if self._temperature is not None:
            request["temperature"] = self._temperature
        request.update(kwargs)
        request["stream"] = True
        items: list[dict[str, Any]] = []
        for message in message_history:
            role = _get(message, "role") or "user"
            replayed = _get(message, RESPONSES_STATE_KEY)
            if role == "assistant" and isinstance(replayed, list) and replayed:
                items.extend(replayed)  # pyright: ignore[reportUnknownArgumentType]
            else:
                items.append({"role": role, "content": _get(message, "content") or ""})
        request["input"] = [*items, {"role": "user", "content": prompt}]
        response: Any = None
        limit = self.no_event_timeout_s
        streamed: list[str] = []
        reasoning = 0
        try:
            stream: Any = await _bounded(litellm.aresponses(**request), limit, "the response")
            iterator = stream.__aiter__()
            while True:
                try:
                    event = await _bounded(iterator.__anext__(), limit, "the next event")
                except StopAsyncIteration:
                    break
                except HarnessStreamStall:
                    await _close_stream(stream)
                    raise
                kind = _get(event, "type")
                if kind in ("response.completed", "response.incomplete", "response.failed"):
                    response = _get(event, "response")
                elif kind == "response.output_text.delta":
                    streamed.append(str(_get(event, "delta") or ""))
                elif kind == "response.reasoning_summary_text.delta":
                    reasoning += len(str(_get(event, "delta") or ""))
                elif kind == "error":
                    raise RuntimeError(f"{self._model_name}: stream error {_get(event, 'message')}")
        except Exception as exc:
            self._partial = ("".join(streamed), reasoning)
            self._handle_litellm_error(exc)
        if response is None:
            raise RuntimeError(f"{self._model_name}: the stream ended without a response")
        if _get(response, "status") == "failed":
            raise RuntimeError(f"{self._model_name}: response failed: {_get(response, 'error')}")
        content = ""
        for item in _get(response, "output") or []:
            if _get(item, "type") == "message":
                for part in _get(item, "content") or []:
                    if _get(part, "type") == "output_text":
                        content += _get(part, "text") or ""
        usage = _get(response, "usage")
        replay = response_items(_get(response, "output") or [])
        state: dict[str, Any] | None = None
        if any(
            item.get("type") == "reasoning" and item.get("encrypted_content") for item in replay
        ):
            state = {RESPONSES_STATE_KEY: replay}
        self._last_call = {
            "finish_reason": _get(response, "status"),
            "via": "text",
            "output_tokens": _get(usage, "output_tokens"),
            "reasoning_tokens": _get(_get(usage, "output_tokens_details"), "reasoning_tokens"),
            "state_keys": sorted(state) if state else [],
        }
        if _get(response, "status") == "incomplete":
            reason = _get(_get(response, "incomplete_details"), "reason")
            if reason == "max_output_tokens" and not self._keep_cut_reply():
                self._keep_truncated_state(content, state)
                raise OutputLengthExceededError(
                    f"Model {self._model_name} hit max_tokens limit. Response was truncated.",
                    truncated_response=content,
                )
        return StatefulLLMResponse(
            content=content,
            reasoning_content=None,
            model_name=_get(response, "model"),
            usage=self._extract_responses_usage_info(response),
            response_id=_get(response, "id"),
            history_state=state,  # kept while the state is off too (faults-r5 FR5-3)
        )
