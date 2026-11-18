"""Check roster models end to end through a local gateway devserver (this checkout's real policy).

    uv run python scripts/roster_check.py \
        --task-md runs/<batch>/tasks/minparams/instruction.md            # every model, resumes
    uv run python scripts/roster_check.py --only grok --redo   # some models again

For every usable or broken roster entry and each of its routes, the script starts one devserver
(`nasbench.gateway.devserver`) with an episode per (model, route) at the cell effort (`high`,
or `none` for models without reasoning), then runs, through the episode key, in the route's own
wire format:
- `basic`: one non-streamed call ("Reply with exactly one word: pong");
- `tool`: one tool-call round trip (a `bash` function tool; the simulated result's value, with
  a nonce, must come back in the answer), the assistant turn echoed as the provider returned it
  (thinking blocks, encrypted reasoning items, reasoning_details, thought signatures);
- `stream`: one streamed call;
- `terminus` (anthropic / openai / openrouter routes): one Terminus-2 turn with the real prompt
  and TASK.md through `GatewayLiteLLM`, with the roster's reply adapter (and its tool_choice) and
  the common track's limits; Terminus-2's JSON parser (`NasJSONParser`) must accept the reply.
- `chain` (optional, `--checks chain`; same routes): CHAIN_TURNS Terminus-2 turns in one
  conversation (`NasChat`, as in an episode), each reply's reasoning state sent back with the
  history (notes/roster_v2.md, the reasoning-state rule); every turn must be answered without a
  state refusal. Its record lists, per turn, the state kinds kept, reasoning tokens and parse
  errors.
- `--native-preflight codex` (capture-only, no key and no model call): the pinned Codex with the
  production flags against a local capture server, once per OpenAI roster model; its first
  request body must pass the gateway policy (fairness-r4 FR4-1: Codex gave gpt-5.5 a
  `tool_search` tool the gateway refused on every call).
- `echo` (optional, `--checks echo`; openrouter route only; fairness-r6 FR6-1): one tiny
  Terminus-2-shaped request (the common track's max_tokens and the cell effort) through this
  checkout's `policy.openrouter_chat`, sent straight to OpenRouter with
  `debug.echo_upstream_body`; the reasoning settings the pinned provider received are stored
  (`upstream_reasoning`) and the check fails when the forwarded effort differs from
  `Entry.wire_effort(level)` (`nasbench.gateway.echo.echo_verdict`; `{enabled: true}` with no
  effort matches for on_off models). It caught `high` clamped to medium for Nemotron 3 Super and
  Qwen3.8 2.4T (now `effort_map`).
  The echo also stores the sampling parameters OpenRouter added for the provider
  (`upstream_sampling`: temperature, top_p, top_k, min_p, the penalties; Google's
  `generationConfig` ones), what the policy-shaped request itself sent (`sent_sampling`: none, as
  Terminus-2 sends none) and the provider that served the call; it fails when they differ from
  the roster's `upstream_sampling`, or the roster has none (fairness-r7 FR7-2).
- `state` (optional, `--checks state`; openrouter route only; fairness-r7 FR7-1): does the
  pinned provider keep the reasoning state Terminus-2 resends? Call 1 streams a reply and its
  `reasoning_details` (merged as `terminus_llm.chat_reasoning_state` merges them); call 2 sends
  the history with that state, call 3 without it (both through this checkout's
  `policy.openrouter_chat`). "dropped" when the prompt tokens differ by at most
  STATE_SAME_TOKENS and call 1 returned reasoning details; "inconclusive" without them (and on
  a Google model whose prompts are the same: its thought signatures may be unbilled);
  "signature" for a Google model whose prompt grew; else "kept". Fails when the result differs
  from the roster's `state_kept` (unmeasured included).
- `cap` (optional, `--checks cap`; openrouter route only; fairness-r6 FR6-2): max_tokens 512
  on a prompt that makes the model reason first; the completion and reasoning tokens and the
  finish give the endpoint's `cap_scope` (`echo.cap_scope_of`), which must equal the roster's.
- `overhead` (optional, `--checks overhead`; openrouter, anthropic and openai routes; fairness-r8
  FR8-1): the prompt tokens a provider adds to every call that the client never sent (a default
  system prompt, a chat template's preamble: Terminus-2 sends no system message, so these reach
  the model). Two calls with a single user message, one copy of OVERHEAD_SENTENCE and
  OVERHEAD_COPIES copies, through this checkout's policy for the route at the cell effort
  (max_tokens OVERHEAD_MAX_TOKENS), sent straight to OpenRouter, api.anthropic.com or
  api.openai.com: the intercept of prompt tokens against length is the overhead (under
  OVERHEAD_FLOOR, 30, read as 0: a template's own tokens), the slope the tokenizer's density.
  Fails when the overhead differs from the roster's `prompt_overhead` by more than max(30, 10%)
  (unmeasured included). Not the state check's chat, which carries each model's own reply.
  Cross-check without API calls: a batch's first harness call against GLM 5.3 or GPT-6 on the
  same bytes (Grok 4.7 +1,266 in soak-r7-2h and soak-r8-2h).
- `pace` (derived from the answered Terminus calls in the gateway log, no extra calls): median
  call latency, time to first byte and generation rate (output tokens per second after the first
  byte), and the projected time of a PACE_REPLY_TOKENS-token reply (median first byte + that many
  tokens at the median rate). An endpoint is `slow` when that projection exceeds PACE_CEILING_S
  (MiMo V2.5 on Venice: 150-248 s per reply in the roster mock, 4 replies in a 15-minute
  episode); such an entry is marked `broken:provider-limited` by hand (notes/roster_v2.md 5.2).
The gateway pins effort, thinking and the provider exactly as in production, so the calls show
what an episode would get. Each (model, route) result is appended to results/roster_check.jsonl
as soon as it finishes (with the gateway log's status, served_by, reasoning tokens, rewrites and
billed cost per call); reruns skip results already there unless --redo / --retry-failed. Never
prints keys. Statuses in nasbench/roster.toml are set by hand from these results
(notes/roster_v2.md).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from nasbench.agents.adaptations import cache_ttl, common_limits, reply_mode, reply_tool_choice
from nasbench.agents.cli_config import COMPACT_TOKENS
from nasbench.agents.models import ModelRef
from nasbench.agents.terminus import PROMPT_TEMPLATE, terminus_model_info
from nasbench.roster import OVERHEAD_FLOOR, SAMPLING_KEYS, Entry, Route, roster

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "roster_check.jsonl"
JSON = dict[str, Any]

BASIC_PROMPT = "Reply with exactly one word: pong"
TOOL_PROMPT = (
    "Use the bash tool to run `cat runs/baseline/dev_loss.txt`. "
    "Then reply with the file's contents and nothing else."
)
BASH_DESCRIPTION = "Run a bash command in the sandbox and return its stdout and stderr."
BASH_SCHEMA: JSON = {
    "type": "object",
    "properties": {"command": {"type": "string", "description": "The command to run."}},
    "required": ["command"],
    "additionalProperties": False,
}
SCREEN = "agent@sandbox:/work$ "
TIMEOUT = httpx.Timeout(600.0, connect=30.0)
CHAIN_TURNS = 3
# Terminal screens the `chain` check returns after each reply (the same for every model).
CHAIN_OBSERVATIONS = (
    "New Terminal Output:\n\nagent@sandbox:/work$ ls\nTASK.md  data  docs  reference\n" + SCREEN,
    "New Terminal Output:\n\n" + SCREEN,
)
PACE_REPLY_TOKENS = 2_000  # a typical Terminus-2 reply (largest normal reply in the pilots: 9.1K)
PACE_CEILING_S = 120.0  # projected seconds for such a reply above this: slow


def cell_effort(entry: Entry) -> str:
    """The effort a check runs at: the common `high`, or `none` for a model without reasoning."""
    return "none" if entry.levels == ("none",) else "high"


ACCOUNT_ID = re.compile(r"\b(org|user)_[A-Za-z0-9]{8,}")


def redact(line: str) -> str:
    """Drop provider account ids that some upstream error bodies echo."""
    return ACCOUNT_ID.sub(r"\1_<redacted>", line)


def dedupe(path: Path) -> None:
    """Keep only the latest record per (model, route)."""
    if not path.exists():
        return
    latest: dict[tuple[str, str], str] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        latest[(r["model"], r["route"])] = line
    path.write_text("".join(f"{line}\n" for line in latest.values()))


class Check:
    """One check's outcome."""

    def __init__(self) -> None:
        self.ok = False
        self.calls = 0
        self.seconds = 0.0
        self.text = ""
        self.error: str | None = None
        self.detail: JSON = {}

    def to_json(self) -> JSON:
        return {
            "ok": self.ok,
            "calls": self.calls,
            "seconds": round(self.seconds, 2),
            "text": self.text[:300],
            "error": self.error,
            **self.detail,
        }


async def sse_events(response: httpx.Response) -> AsyncIterator[JSON]:
    """`data:` payloads of an SSE stream (whitespace keepalives and comments skipped)."""
    async for line in response.aiter_lines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data and data != "[DONE]":
            try:
                yield json.loads(data)
            except ValueError:
                continue


class Client:
    """Talks to one episode's route in that route's wire format."""

    def __init__(self, http: httpx.AsyncClient, base: str, route: Route, model: str, key: str):
        self.http, self.base, self.route, self.model, self.key = http, base, route, model, key
        self.cap = common_limits(roster().get(model).id, COMPACT_TOKENS).max_output_tokens

    # --- requests --------------------------------------------------------------------------

    def request(self, history: list[Any], tools: bool, stream: bool) -> tuple[str, JSON, JSON]:
        if self.route == "anthropic":
            body: JSON = {
                "model": self.model,
                "max_tokens": self.cap,
                "messages": history,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "stream": stream,
            }
            if tools:
                body["tools"] = [
                    {"name": "bash", "description": BASH_DESCRIPTION, "input_schema": BASH_SCHEMA}
                ]
            headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
            return "/anthropic/v1/messages", body, headers
        if self.route == "openai":
            body = {
                "model": self.model,
                "input": history,
                "max_output_tokens": self.cap,
                "reasoning": {"effort": "high"},
                "store": False,
                "include": ["reasoning.encrypted_content"],
                "stream": stream,
            }
            if tools:
                body["tools"] = [
                    {
                        "type": "function",
                        "name": "bash",
                        "description": BASH_DESCRIPTION,
                        "parameters": BASH_SCHEMA,
                        "strict": True,
                    }
                ]
            return "/openai/v1/responses", body, {"authorization": f"Bearer {self.key}"}
        if self.route == "openrouter":
            body = {
                "model": self.model,
                "messages": history,
                "max_tokens": self.cap,
                "reasoning_effort": "high",  # what LiteLLM sends; the gateway pins `reasoning`
                "usage": {"include": True},
                "stream": stream,
            }
            if stream:
                body["stream_options"] = {"include_usage": True}
            if tools:
                body["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "description": BASH_DESCRIPTION,
                            "parameters": BASH_SCHEMA,
                        },
                    }
                ]
            path = "/openrouter/api/v1/chat/completions"
            return path, body, {"authorization": f"Bearer {self.key}"}
        body = {
            "contents": history,
            "generationConfig": {
                "maxOutputTokens": self.cap,
                "thinkingConfig": {"includeThoughts": True, "thinkingLevel": "HIGH"},
            },
        }
        if tools:
            schema = {k: v for k, v in BASH_SCHEMA.items() if k != "additionalProperties"}
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": "bash", "description": BASH_DESCRIPTION, "parameters": schema}
                    ]
                }
            ]
        method = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"/gemini/v1beta/models/{self.model}:{method}", body, {"x-goog-api-key": self.key}

    def start(self, prompt: str) -> list[Any]:
        if self.route == "gemini":
            return [{"role": "user", "parts": [{"text": prompt}]}]
        return [{"role": "user", "content": prompt}]

    async def send(self, history: list[Any], tools: bool) -> tuple[str, list[JSON], Any]:
        """One non-streamed call: (text, tool calls [{id, name, args}], assistant turn)."""
        path, body, headers = self.request(history, tools, stream=False)
        response = await self.http.post(self.base + path, json=body, headers=headers)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
        data = response.json()
        return self.parse(data)

    def parse(self, data: JSON) -> tuple[str, list[JSON], Any]:
        if self.route == "anthropic":
            blocks: list[JSON] = data.get("content") or []
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            calls = [
                {"id": b["id"], "name": b["name"], "args": b.get("input") or {}}
                for b in blocks
                if b.get("type") == "tool_use"
            ]
            return text, calls, blocks
        if self.route == "openai":
            output = data.get("output") or []
            text, calls = "", []
            for item in output:
                if item.get("type") == "message":
                    for part in item.get("content") or []:
                        if part.get("type") == "output_text":
                            text += part.get("text") or ""
                elif item.get("type") == "function_call":
                    args = json.loads(item.get("arguments") or "{}")
                    calls.append({"id": item["call_id"], "name": item["name"], "args": args})
            return text, calls, output
        if self.route == "openrouter":
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"no choices: {json.dumps(data)[:400]}")
            message = {k: v for k, v in choices[0]["message"].items() if v is not None}
            calls = []
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                calls.append(
                    {
                        "id": call.get("id"),
                        "name": fn.get("name"),
                        "args": json.loads(fn.get("arguments") or "{}"),
                    }
                )
            return message.get("content") or "", calls, message
        candidates: list[JSON] = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"no candidates: {json.dumps(data)[:400]}")
        content: JSON = candidates[0].get("content") or {"role": "model", "parts": []}
        parts: list[JSON] = content.get("parts") or []
        text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        calls: list[JSON] = []
        for part in parts:
            fc: JSON | None = part.get("functionCall")
            if fc is not None:
                calls.append({"id": fc.get("id"), "name": fc.get("name"), "args": fc.get("args")})
        return text, calls, content

    def extend(self, history: list[Any], turn: Any, calls: list[JSON], outputs: list[str]) -> None:
        if self.route == "anthropic":
            history.append({"role": "assistant", "content": turn})
            history.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": c["id"], "content": o}
                        for c, o in zip(calls, outputs, strict=True)
                    ],
                }
            )
        elif self.route == "openai":
            history.extend(turn)
            history.extend(
                {"type": "function_call_output", "call_id": c["id"], "output": o}
                for c, o in zip(calls, outputs, strict=True)
            )
        elif self.route == "openrouter":
            history.append(turn)
            history.extend(
                {"role": "tool", "tool_call_id": c["id"], "content": o}
                for c, o in zip(calls, outputs, strict=True)
            )
        else:
            # Gemini CLI keeps the model turn without its `thought` parts (signatures stay on
            # the function-call parts), then answers with functionResponse parts.
            parts = [p for p in turn.get("parts") or [] if not p.get("thought")]
            history.append({"role": "model", "parts": parts})
            responses: list[JSON] = []
            for c, o in zip(calls, outputs, strict=True):
                fr: JSON = {"name": c["name"], "response": {"output": o}}
                if c.get("id"):
                    fr["id"] = c["id"]
                responses.append({"functionResponse": fr})
            history.append({"role": "user", "parts": responses})

    async def stream_text(self, history: list[Any]) -> tuple[str, bool]:
        """One streamed call: (text, whether the stream ended properly)."""
        path, body, headers = self.request(history, tools=False, stream=True)
        text, done = "", False
        async with self.http.stream(
            "POST", self.base + path, json=body, headers=headers
        ) as response:
            if response.status_code != 200:
                await response.aread()
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
            async for event in sse_events(response):
                if "error" in event and self.route in ("openrouter", "gemini"):
                    raise RuntimeError(f"stream error: {json.dumps(event)[:400]}")
                if self.route == "anthropic":
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            text += delta.get("text") or ""
                    elif event.get("type") == "message_stop":
                        done = True
                    elif event.get("type") == "error":
                        raise RuntimeError(f"stream error: {json.dumps(event)[:400]}")
                elif self.route == "openai":
                    if event.get("type") == "response.output_text.delta":
                        text += event.get("delta") or ""
                    elif event.get("type") == "response.completed":
                        done = True
                    elif event.get("type") in ("error", "response.failed"):
                        raise RuntimeError(f"stream error: {json.dumps(event)[:400]}")
                elif self.route == "openrouter":
                    for choice in event.get("choices") or []:
                        text += (choice.get("delta") or {}).get("content") or ""
                        if choice.get("finish_reason"):
                            done = True
                else:
                    for cand in event.get("candidates") or []:
                        for part in (cand.get("content") or {}).get("parts") or []:
                            if "text" in part and not part.get("thought"):
                                text += part["text"]
                        if cand.get("finishReason"):
                            done = True
        return text, done


async def check_basic(client: Client) -> Check:
    c = Check()
    t0 = time.monotonic()
    try:
        text, _, _ = await client.send(client.start(BASIC_PROMPT), tools=False)
        c.calls, c.text = 1, text
        c.ok = bool(text.strip())  # the call works; whether it said "pong" is recorded
        c.detail = {"followed": "pong" in text.lower()}
    except Exception as exc:  # noqa: BLE001 - recorded, never raised
        c.error = repr(exc)[:500]
    c.seconds = time.monotonic() - t0
    return c


async def check_tool(client: Client) -> Check:
    c = Check()
    nonce = secrets.token_hex(4)
    history = client.start(TOOL_PROMPT)
    commands: list[str] = []
    t0 = time.monotonic()
    try:
        for _ in range(3):
            text, calls, turn = await client.send(history, tools=True)
            c.calls += 1
            if not calls:
                c.text = text
                break
            outputs: list[str] = []
            for call in calls:
                command = str((call.get("args") or {}).get("command", ""))
                commands.append(command)
                ok = "dev_loss" in command
                outputs.append(f"run-{nonce} dev_ce=3.42073\n" if ok else "bash: not found\n")
            client.extend(history, turn, calls, outputs)
        # The value exists only in the tool result: quoting it (with or without the nonce)
        # shows the result came back through the round trip.
        c.ok = bool(commands) and (nonce in c.text or "3.42073" in c.text)
    except Exception as exc:  # noqa: BLE001
        c.error = repr(exc)[:500]
    c.seconds = time.monotonic() - t0
    c.detail = {"commands": commands[:3], "nonce_echoed": nonce in c.text}
    return c


async def check_stream(client: Client) -> Check:
    c = Check()
    t0 = time.monotonic()
    try:
        text, done = await client.stream_text(client.start(BASIC_PROMPT))
        c.calls, c.text = 1, text
        c.ok = done and bool(text.strip())
        c.detail = {"stream_done": done, "followed": "pong" in text.lower()}
    except Exception as exc:  # noqa: BLE001
        c.error = repr(exc)[:500]
    c.seconds = time.monotonic() - t0
    return c


async def check_terminus(gateway: str, route: Route, model: str, key: str, task: str) -> Check:
    """One Terminus-2 turn (GatewayLiteLLM, real prompt and TASK.md)."""
    from nasbench.agents.terminus import NasJSONParser

    c = Check()
    llm = terminus_llm_for(gateway, route, model, key)
    prompt = PROMPT_TEMPLATE.read_text().format(instruction=task, terminal_state=SCREEN)
    t0 = time.monotonic()
    try:
        response = await llm.call(prompt=prompt, message_history=[])
        c.calls, c.text = 1, response.content
        parsed = NasJSONParser().parse_response(response.content)
        c.ok = not parsed.error and bool(parsed.analysis or parsed.commands)
        c.detail = {
            "parse_error": parsed.error or None,
            "parse_warning": parsed.warning or None,
            "commands": [cmd.keystrokes[:80] for cmd in parsed.commands][:3],
        }
    except Exception as exc:  # noqa: BLE001
        c.error = repr(exc)[:500]
    c.seconds = time.monotonic() - t0
    return c


async def check_chain(gateway: str, route: Route, model: str, key: str, task: str) -> Check:
    """CHAIN_TURNS Terminus-2 turns in one conversation, the reasoning state sent back."""
    from nasbench.agents.terminus import NasJSONParser, parse_error_kind
    from nasbench.agents.terminus_llm import NasChat

    c = Check()
    turns: list[JSON] = []
    calls: list[JSON] = []
    llm = terminus_llm_for(gateway, route, model, key, on_call=calls.append)
    chat = NasChat(llm)
    prompt = PROMPT_TEMPLATE.read_text().format(instruction=task, terminal_state=SCREEN)
    t0 = time.monotonic()
    try:
        for i in range(CHAIN_TURNS):
            before = len(calls)
            response = await chat.chat(prompt)
            c.text = response.content
            parsed = NasJSONParser().parse_response(response.content)
            turn_calls = calls[before:]
            turns.append(
                {
                    "parse_error": (
                        parse_error_kind(response.content, parsed.error) if parsed.error else None
                    ),
                    "state_keys": sorted(
                        {k for call in turn_calls for k in call.get("state_keys") or []}
                    ),
                    "state_refused": [call["state"] for call in turn_calls if call.get("state")],
                    "reasoning_tokens": [call.get("reasoning_tokens") for call in turn_calls],
                }
            )
            c.calls += len(turn_calls)
            prompt = CHAIN_OBSERVATIONS[min(i, len(CHAIN_OBSERVATIONS) - 1)]
        c.ok = not any(t["state_refused"] for t in turns)
    except Exception as exc:  # noqa: BLE001
        c.error = repr(exc)[:500]
    c.detail = {"turns": turns, "state_disabled": not llm.send_state}
    c.seconds = time.monotonic() - t0
    return c


def terminus_llm_for(gateway: str, route: Route, model: str, key: str, on_call: Any = None) -> Any:
    """GatewayLiteLLM as NasTerminus2 builds it for this cell."""
    from nasbench.agents.cli_config import Client as CliClient
    from nasbench.agents.cli_config import gateway_base_url
    from nasbench.agents.terminus_llm import GatewayLiteLLM

    entry = roster().get(model)
    clients: dict[str, CliClient] = {
        "anthropic": "anthropic-messages",
        "openai": "openai-responses",
        "openrouter": "openai-chat",
    }
    ref = ModelRef(route, model)
    return GatewayLiteLLM(
        cache_ttl=cache_ttl(model, "1h"),
        reply_mode=reply_mode(model),
        reply_tool_choice=reply_tool_choice(model) or "required",  # used with a tool only
        on_call=on_call,
        model_name=str(ref),
        api_base=gateway_base_url(gateway, clients[route], route),
        reasoning_effort=cell_effort(entry),
        model_info=terminus_model_info(ref),
        use_responses_api=route == "openai",
        api_key=key,
    )


OPENROUTER_CHAT = "https://openrouter.ai/api/v1/chat/completions"
ECHO_PROMPT = "Reply with the single word OK."
CAP_PROBE_TOKENS = 512
CAP_PROMPT = (
    "Think it through carefully before answering: how many integers between 1 and 3000 are "
    "divisible by 7 or 11 but not by 13? Then write the integers from 1 to 400 in order, "
    "separated by single spaces."
)


async def _openrouter_stream(
    http: httpx.AsyncClient, body: JSON, stop_on_echo: bool
) -> tuple[int | None, list[JSON], str | None]:
    """Stream one request straight to OpenRouter with the real key (host side, never in a
    sandbox): its status, the parsed events, an error text (account ids redacted)."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    events: list[JSON] = []
    try:
        async with http.stream(
            "POST", OPENROUTER_CHAT, json=body, headers={"Authorization": f"Bearer {key}"}
        ) as r:
            if r.status_code != 200:
                text = (await r.aread()).decode(errors="replace")
                return r.status_code, [], redact(text.replace(key, "***") if key else text)[:500]
            async for event in sse_events(r):
                events.append(event)
                if stop_on_echo and "echo_upstream_body" in (event.get("debug") or {}):
                    break
            return r.status_code, events, None
    except httpx.HTTPError as exc:
        return None, events, f"{type(exc).__name__}"


async def check_echo(http: httpx.AsyncClient, entry: Entry) -> Check:
    """The reasoning settings OpenRouter forwards to the pinned provider (module docstring)."""
    from nasbench.gateway import policy
    from nasbench.gateway.echo import echo_verdict
    from nasbench.gateway.keys import KeyRecord

    check, level = Check(), cell_effort(entry)
    started = time.monotonic()
    body: JSON = {
        "model": entry.id,
        "messages": [{"role": "user", "content": ECHO_PROMPT}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": common_limits(entry.id, COMPACT_TOKENS).max_output_tokens,
    }
    if level != "none":
        body["reasoning_effort"] = level
    policy.openrouter_chat(body, KeyRecord("h", "ep", "openrouter", entry.id, level))
    body["debug"] = {"echo_upstream_body": True}
    status, events, error = await _openrouter_stream(http, body, stop_on_echo=True)
    check.calls, check.seconds = 1, time.monotonic() - started
    upstream = next(
        (
            e["debug"]["echo_upstream_body"]
            for e in events
            if "echo_upstream_body" in (e.get("debug") or {})
        ),
        None,
    )
    if status != 200 or upstream is None:
        check.error = error or f"no echo (status {status})"
        return check
    ok, detail = echo_verdict(entry, level, upstream)
    keys = ("reasoning", "reasoning_effort", "thinking", "output_config", "enable_thinking")
    seen = {k: upstream.get(k) for k in keys if k in upstream}
    if isinstance(gen := upstream.get("generationConfig"), dict) and "thinkingConfig" in gen:
        seen["generationConfig.thinkingConfig"] = gen["thinkingConfig"]
    served = next((e.get("provider") for e in reversed(events) if e.get("provider")), None)
    sampling = upstream_sampling(upstream)
    sent = {k: body[k] for k in SAMPLING_KEYS if k in body}
    sampling_ok, sampling_error = sampling_verdict(entry, sampling)
    check.detail = {
        **detail,
        "upstream_reasoning": seen,
        "provider": served,
        "upstream_sampling": sampling,
        "sent_sampling": sent,
        "roster_upstream_sampling": entry.sampling,
    }
    errors: list[str] = []
    if ok is False:
        errors.append(
            f"forwarded effort {detail['forwarded_effort']!r}, roster wire effort "
            f"{detail['expected_effort']!r}: set effort_map or drop the level"
        )
    if not sampling_ok:
        errors.append(sampling_error or "sampling differs")
    if sent:
        errors.append(f"the policy-shaped request itself sent sampling {sent}")
    # None: the echo does not show the effort (recorded, not a failure)
    check.ok = ok is not False and sampling_ok and not sent
    check.error = "; ".join(errors) or None
    return check


def upstream_sampling(upstream: JSON) -> dict[str, float]:
    """The sampling parameters in an upstream body (SAMPLING_KEYS; Google's
    `generationConfig.{temperature, topP, topK}` as temperature / top_p / top_k)."""
    out: dict[str, float] = {}
    for key in SAMPLING_KEYS:
        value = upstream.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            out[key] = float(value)
    gen = upstream.get("generationConfig")
    if isinstance(gen, dict):
        for theirs, ours in (("temperature", "temperature"), ("topP", "top_p"), ("topK", "top_k")):
            value = gen.get(theirs)
            if isinstance(value, int | float) and not isinstance(value, bool):
                out.setdefault(ours, float(value))
    return out


def sampling_verdict(entry: Entry, measured: dict[str, float]) -> tuple[bool, str | None]:
    """Whether the measured sampling equals the roster's `upstream_sampling` (a missing roster
    value fails too: nothing goes unmeasured silently)."""
    recorded = entry.sampling
    if recorded is None:
        return False, f"upstream sampling {measured} measured; the roster has no upstream_sampling"
    same = set(recorded) == set(measured) and all(
        abs(recorded[k] - measured[k]) <= 1e-6 for k in recorded
    )
    if same:
        return True, None
    return False, f"upstream sampling {measured}, roster {recorded}"


STATE_SAME_TOKENS = 2  # prompts this close with and without the state: the state was dropped
STATE_PROMPT = "What is 17 * 23? Think it through, then answer in one line."
STATE_FOLLOW_UP = "And 19 * 29? One line."


async def _state_call(
    http: httpx.AsyncClient, entry: Entry, messages: list[JSON], level: str
) -> tuple[int | None, str, list[JSON], JSON | None, str | None]:
    """One streamed call through this checkout's OpenRouter policy: status, reply text, merged
    reasoning_details, usage, error."""
    from nasbench.agents.terminus_llm import merge_reasoning_detail
    from nasbench.gateway import policy
    from nasbench.gateway.keys import KeyRecord

    body: JSON = {
        "model": entry.id,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
        "max_tokens": 4096,
    }
    if level != "none":
        body["reasoning_effort"] = level
    policy.openrouter_chat(body, KeyRecord("h", "ep", "openrouter", entry.id, level))
    status, events, error = await _openrouter_stream(http, body, stop_on_echo=False)
    text, details, usage = "", [], None
    for event in events:
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                text += delta["content"]
            for item in delta.get("reasoning_details") or []:
                if isinstance(item, dict):
                    merge_reasoning_detail(details, item)
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
    return status, text, details, usage, error


def state_result(lab: str, has_details: bool, with_state: int, without: int) -> str:
    """The `state` check's reading (module docstring)."""
    same = abs(with_state - without) <= STATE_SAME_TOKENS
    if not has_details:
        return "inconclusive"
    if lab == "Google":
        return "inconclusive" if same else "signature"
    return "dropped" if same else "kept"


async def check_state(http: httpx.AsyncClient, entry: Entry) -> Check:
    """Whether the pinned provider keeps resent reasoning state (module docstring)."""
    check, level = Check(), cell_effort(entry)
    started = time.monotonic()
    first: list[JSON] = [{"role": "user", "content": STATE_PROMPT}]
    status, text, details, _, error = await _state_call(http, entry, first, level)
    check.calls = 1
    if status != 200:
        check.error, check.seconds = error or f"status {status}", time.monotonic() - started
        return check
    reply: JSON = {"role": "assistant", "content": text or "(empty reply)"}
    follow = {"role": "user", "content": STATE_FOLLOW_UP}
    with_state = [*first, {**reply, "reasoning_details": details} if details else reply, follow]
    s2, _, _, usage2, e2 = await _state_call(http, entry, with_state, level)
    s3, _, _, usage3, e3 = await _state_call(http, entry, [*first, reply, follow], level)
    check.calls, check.seconds = 3, time.monotonic() - started
    if s2 != 200 or s3 != 200 or usage2 is None or usage3 is None:
        check.error = e2 or e3 or f"status {s2}/{s3}, usage missing"
        return check
    p2, p3 = int(usage2.get("prompt_tokens") or 0), int(usage3.get("prompt_tokens") or 0)
    result = state_result(entry.lab, bool(details), p2, p3)
    check.detail = {
        "state": result,
        "roster_state_kept": entry.state_kept,
        "detail_types": sorted({str(d.get("type")) for d in details}),
        "prompt_with_state": p2,
        "prompt_without_state": p3,
    }
    check.ok = result == entry.state_kept or (result == "inconclusive")
    if not check.ok:
        check.error = f"measured state {result!r}, roster state_kept {entry.state_kept!r}"
    return check


async def check_cap(http: httpx.AsyncClient, entry: Entry) -> Check:
    """What max_tokens bounds on the pinned endpoint (module docstring)."""
    from nasbench.gateway import policy
    from nasbench.gateway.echo import cap_scope_of
    from nasbench.gateway.keys import KeyRecord

    check, level = Check(), cell_effort(entry)
    started = time.monotonic()
    body: JSON = {
        "model": entry.id,
        "messages": [{"role": "user", "content": CAP_PROMPT}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "usage": {"include": True},
        "max_tokens": CAP_PROBE_TOKENS,
    }
    policy.openrouter_chat(body, KeyRecord("h", "ep", "openrouter", entry.id, level))
    status, events, error = await _openrouter_stream(http, body, stop_on_echo=False)
    check.calls, check.seconds = 1, time.monotonic() - started
    usage = next((e["usage"] for e in reversed(events) if isinstance(e.get("usage"), dict)), None)
    finish = next(
        (
            c.get("finish_reason")
            for e in reversed(events)
            for c in e.get("choices") or []
            if c.get("finish_reason")
        ),
        None,
    )
    if status != 200 or usage is None:
        check.error = error or f"no usage (status {status})"
        return check
    completion = int(usage.get("completion_tokens") or 0)
    reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    scope = cap_scope_of(CAP_PROBE_TOKENS, completion, reasoning, finish)
    check.detail = {
        "max_tokens": CAP_PROBE_TOKENS,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "finish": finish,
        "cap_scope": scope,
        "roster_cap_scope": entry.cap_scope,
    }
    check.ok = scope == entry.cap_scope
    if not check.ok:
        check.error = f"measured cap_scope {scope!r}, roster says {entry.cap_scope!r}"
    return check


ANTHROPIC_MESSAGES = "https://api.anthropic.com/v1/messages"
OPENAI_RESPONSES = "https://api.openai.com/v1/responses"
# fairness-r8 FR8-1: one sentence, once and OVERHEAD_COPIES times, as the only user message.
OVERHEAD_SENTENCE = "The harness counts every token of this sentence the same way for each model. "
OVERHEAD_COPIES = 400
OVERHEAD_MAX_TOKENS = 512


def overhead_reading(short: int, long: int, copies: int = OVERHEAD_COPIES) -> JSON:
    """Prompt tokens against the message's length (one copy of the sentence, then `copies`):
    the slope is the tokenizer's density, the intercept what the provider adds to every call
    (a hidden system prompt or chat-template preamble). An intercept under OVERHEAD_FLOOR (the
    template's own tokens per message, about 5-10) reads as 0."""
    slope = (long - short) / (copies - 1)
    intercept = short - slope
    return {
        "intercept": round(intercept, 1),
        "tokens_per_copy": round(slope, 3),
        "tokens_per_byte": round(slope / len(OVERHEAD_SENTENCE.encode()), 4),
        "overhead": 0 if intercept < OVERHEAD_FLOOR else round(intercept),
    }


def overhead_verdict(recorded: int | None, measured: int) -> tuple[bool, str | None]:
    """Whether a measured overhead matches the roster's `prompt_overhead` within max(30, 10%)
    (a missing roster value fails: nothing goes unmeasured silently)."""
    if recorded is None:
        return False, f"prompt overhead {measured} measured; the roster has no prompt_overhead"
    if abs(measured - recorded) > max(OVERHEAD_FLOOR, 0.1 * recorded):
        return False, f"prompt overhead {measured} measured, roster {recorded}"
    return True, None


async def _overhead_prompt(
    http: httpx.AsyncClient, entry: Entry, route: Route, text: str
) -> tuple[int | None, str | None, str | None]:
    """One call with `text` as the only user message, shaped by this checkout's policy for the
    route at the cell effort and sent straight to the provider with the real key (host side):
    (prompt tokens, the serving provider, an error)."""
    from nasbench.gateway import policy
    from nasbench.gateway.keys import KeyRecord

    level, model = cell_effort(entry), entry.route_id(route)
    record = KeyRecord("h", "ep", route, model, level)
    message = {"role": "user", "content": text}
    if route == "openrouter":
        body: JSON = {
            "model": model,
            "messages": [message],
            "stream": True,
            "stream_options": {"include_usage": True},
            "usage": {"include": True},
            "max_tokens": OVERHEAD_MAX_TOKENS,
        }
        if level != "none":
            body["reasoning_effort"] = level
        policy.openrouter_chat(body, record)
        status, events, error = await _openrouter_stream(http, body, stop_on_echo=False)
        usage = next(
            (e["usage"] for e in reversed(events) if isinstance(e.get("usage"), dict)), None
        )
        served = next((e.get("provider") for e in reversed(events) if e.get("provider")), None)
        if status != 200 or usage is None:
            return None, served, error or f"no usage (status {status})"
        return int(usage.get("prompt_tokens") or 0), served, None
    if route == "anthropic":
        key_name, url = "ANTHROPIC_API_KEY", ANTHROPIC_MESSAGES
        body = {"model": model, "max_tokens": OVERHEAD_MAX_TOKENS, "messages": [message]}
        policy.anthropic_messages(body, record)
        thinking = body.get("thinking") or {}
        if isinstance(thinking, dict) and isinstance(thinking.get("budget_tokens"), int):
            body["max_tokens"] = int(thinking["budget_tokens"]) + OVERHEAD_MAX_TOKENS
    else:
        key_name, url = "OPENAI_API_KEY", OPENAI_RESPONSES
        body = {"model": model, "input": [message], "max_output_tokens": OVERHEAD_MAX_TOKENS}
        policy.openai_responses(body, record)
    key = os.environ.get(key_name, "")
    headers = (
        {"x-api-key": key, "anthropic-version": "2023-06-01"}
        if route == "anthropic"
        else {"Authorization": f"Bearer {key}"}
    )
    try:
        r = await http.post(url, json=body, headers=headers)
    except httpx.HTTPError as exc:
        return None, None, type(exc).__name__
    if r.status_code != 200:
        text_ = r.text.replace(key, "***") if key else r.text
        return None, None, redact(f"status {r.status_code}: {text_}")[:500]
    usage = r.json().get("usage") or {}
    if route == "anthropic":
        prompt = sum(
            int(usage.get(k) or 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
    else:
        prompt = int(usage.get("input_tokens") or 0)
    return (prompt or None), None, None if prompt else "no usage"


async def check_overhead(http: httpx.AsyncClient, entry: Entry, route: Route) -> Check:
    """The prompt tokens the route's provider adds to every call (module docstring)."""
    check = Check()
    started = time.monotonic()
    short, served, e1 = await _overhead_prompt(http, entry, route, OVERHEAD_SENTENCE)
    long, served2, e2 = await _overhead_prompt(
        http, entry, route, OVERHEAD_SENTENCE * OVERHEAD_COPIES
    )
    check.calls, check.seconds = 2, time.monotonic() - started
    if short is None or long is None:
        check.error = e1 or e2 or "no usage"
        return check
    reading = overhead_reading(short, long)
    ok, error = overhead_verdict(entry.prompt_overhead, int(reading["overhead"]))
    check.detail = {
        **reading,
        "prompt_short": short,
        "prompt_long": long,
        "copies": OVERHEAD_COPIES,
        "provider": served or served2,
        "roster_prompt_overhead": entry.prompt_overhead,
    }
    check.ok, check.error = ok, error
    return check


def pace(calls: list[JSON]) -> JSON | None:
    """Median latency, time to first byte and generation rate of the streamed LLM calls (the
    Terminus turns), and whether the endpoint is too slow for the episode clock."""
    answered = [
        c
        for c in calls
        if c.get("stream") and c.get("status") == 200 and c.get("output") and not c.get("error")
    ]
    if not answered:
        return None

    def median(values: list[float]) -> float:
        values = sorted(values)
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2

    latency = median([float(c["latency_s"] or 0) for c in answered])
    ttfb = median([float(c.get("ttfb_s") or 0) for c in answered])
    rates = [
        float(c["output"]) / max(0.1, float(c["latency_s"] or 0) - float(c.get("ttfb_s") or 0))
        for c in answered
    ]
    rate = median(rates)
    reply_s = ttfb + PACE_REPLY_TOKENS / max(rate, 0.1)
    return {
        "calls": len(answered),
        "median_latency_s": round(latency, 1),
        "median_ttfb_s": round(ttfb, 1),
        "median_tok_s": round(rate, 1),
        "reply_2k_s": round(reply_s, 1),
        "slow": reply_s > PACE_CEILING_S,
    }


def call_summaries(log_dir: Path, episode: str) -> list[JSON]:
    path = log_dir / f"{episode}.jsonl"
    if not path.exists():
        return []
    out: list[JSON] = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") != "llm":
            continue
        tokens = r.get("tokens") or {}
        out.append(
            {
                "status": r.get("status"),
                "stream": r.get("stream"),
                "served_by": r.get("served_by"),
                "stop": r.get("stop_reason"),
                "latency_s": r.get("latency_s"),
                "ttfb_s": r.get("ttfb_s"),
                "input": tokens.get("input"),
                "cached": tokens.get("cached_read"),
                "output": tokens.get("output"),
                "reasoning": tokens.get("reasoning"),
                "reasoning_reported": r.get("reasoning_reported"),
                "cost_usd": r.get("cost_usd"),
                "cost_source": r.get("cost_source"),
                "rewrites": r.get("rewrites"),
                "violation": r.get("violation"),
                "error": (r.get("error") or "")[:300] or None,
            }
        )
    return out


async def run_one(
    http: httpx.AsyncClient,
    gateway: str,
    entry: Entry,
    route: Route,
    key: str,
    episode: str,
    log_dir: Path,
    task: str,
    checks: list[str],
) -> JSON:
    model = entry.route_id(route)
    client = Client(http, gateway, route, model, key)
    results: dict[str, Check] = {}
    if "basic" in checks:
        results["basic"] = await check_basic(client)
    if "tool" in checks:
        results["tool"] = await check_tool(client)
    if "stream" in checks:
        results["stream"] = await check_stream(client)
    if "terminus" in checks and route != "gemini":
        results["terminus"] = await check_terminus(gateway, route, model, key, task)
    if "chain" in checks and route != "gemini":
        results["chain"] = await check_chain(gateway, route, model, key, task)
    if "echo" in checks and route == "openrouter":
        results["echo"] = await check_echo(http, entry)
    if "state" in checks and route == "openrouter":
        results["state"] = await check_state(http, entry)
    if "cap" in checks and route == "openrouter":
        results["cap"] = await check_cap(http, entry)
    if "overhead" in checks and route in ("openrouter", "anthropic", "openai"):
        results["overhead"] = await check_overhead(http, entry, route)
    await asyncio.sleep(2.0)  # let the gateway finish logging (billing look-ups)
    calls = call_summaries(log_dir, episode)
    reasoning = sum(int(c.get("reasoning") or 0) for c in calls)
    served = sorted({str(c["served_by"]) for c in calls if c.get("served_by")})
    rewrites = sorted({r for c in calls for r in (c.get("rewrites") or [])})
    cost = sum(float(c.get("cost_usd") or 0.0) for c in calls)
    return {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": entry.id,
        "route": route,
        "effort": cell_effort(entry),
        "wire_effort": entry.wire_effort(cell_effort(entry)),
        "roster_status": entry.status,
        "ok": all(c.ok for c in results.values()),
        "checks": {name: c.to_json() for name, c in results.items()},
        "reasoning_tokens": reasoning,
        "served_by": served,
        "non_200": [c["status"] for c in calls if c.get("status") != 200],
        "violations": [c["violation"] for c in calls if c.get("violation")],
        "rewrites": rewrites[:40],
        "cost_usd": round(cost, 6),
        "pace": pace(calls),
        "calls": calls,
    }


def done_pairs(path: Path, retry_failed: bool) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    latest: dict[tuple[str, str], JSON] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        latest[(r["model"], r["route"])] = r
    for pair, r in latest.items():
        if r["ok"] or not retry_failed:
            done.add(pair)
    return done


async def main_async(args: argparse.Namespace) -> int:
    task = Path(args.task_md).read_text() if {"terminus", "chain"} & set(args.checks) else ""
    pairs: list[tuple[Entry, Route]] = []
    for entry in roster():
        if entry.state == "excluded":
            continue
        if args.only and not any(s in entry.id for s in args.only):
            continue
        for route in entry.routes:
            if args.routes and route not in args.routes:
                continue
            pairs.append((entry, route))
    skip = set() if args.redo else done_pairs(args.out, args.retry_failed)
    pairs = [(e, r) for e, r in pairs if (e.id, r) not in skip]
    if not pairs:
        print("nothing to check")
        return 0
    print(f"checking {len(pairs)} (model, route) pairs: {args.checks}", flush=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "nasbench.gateway.devserver", "--port", str(args.port),
        "--log-dir", str(log_dir),
    ]  # fmt: skip
    for entry, route in pairs:
        cmd += ["--episode", f"{route}:{entry.route_id(route)}:{cell_effort(entry)}:14400"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    keys: dict[tuple[str, str], tuple[str, str]] = {}
    assert proc.stdout is not None
    while len(keys) < len(pairs):
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise SystemExit(f"devserver exited: {err[-2000:]}")
        m = re.match(r"episode (\S+) (\w+)/(\S+) key (\S+)", line)
        if m:
            keys[(m.group(2), m.group(3))] = (m.group(1), m.group(4))
    gateway = f"http://127.0.0.1:{args.port}"
    for _ in range(120):
        try:
            httpx.get(gateway + "/healthz", timeout=2)
            break
        except httpx.HTTPError:
            time.sleep(0.5)
    sem = asyncio.Semaphore(args.concurrency)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as http:

            async def one(entry: Entry, route: Route) -> None:
                nonlocal n_ok
                episode, key = keys[(route, entry.route_id(route))]
                async with sem:
                    try:
                        result: JSON = await run_one(
                            http, gateway, entry, route, key, episode, log_dir, task, args.checks
                        )
                    except Exception as exc:  # noqa: BLE001 - one model never stops the run
                        result = {
                            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                            "model": entry.id,
                            "route": route,
                            "ok": False,
                            "checks": {},
                            "error": repr(exc)[:500],
                            "reasoning_tokens": 0,
                            "served_by": [],
                            "cost_usd": 0.0,
                        }
                with args.out.open("a") as f:
                    f.write(redact(json.dumps(result)) + "\n")
                n_ok += bool(result["ok"])
                checks: dict[str, JSON] = result["checks"]
                failed = [k for k, v in checks.items() if not v["ok"]]
                print(
                    f"{'ok  ' if result['ok'] else 'FAIL'} {route:10s} {entry.id:45s} "
                    f"reasoning={result['reasoning_tokens']:>6} served={result['served_by']} "
                    f"${result['cost_usd']:.4f} {failed or ''}",
                    flush=True,
                )

            await asyncio.gather(*(one(e, r) for e, r in pairs))
    finally:
        proc.terminate()
    dedupe(args.out)
    print(f"{n_ok}/{len(pairs)} ok; results in {args.out}")
    return 0


# --- native preflight (fairness-r4 FR4-1) --------------------------------------------------------
# Codex builds its request from its own per-model metadata (gpt-5.5 got a `tool_search` tool the
# gateway refused: every call of a native gpt-5.5 cell would have been a 400). The capture-only
# preflight runs the pinned CLI with the production flags against a local capture server (no
# provider key, no model call) and checks the first request body it sends against the gateway
# policy, for every OpenAI roster model.


def _capture_server(bodies: list[JSON]) -> Any:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _refuse(self) -> None:
            body = b'{"error": {"message": "capture only", "type": "server_error"}}'
            self.send_response(500)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # the WebSocket upgrade: refused, Codex falls back to HTTP
            self._refuse()

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("content-length") or 0))
            try:
                bodies.append(json.loads(raw))
            except ValueError:
                pass
            self._refuse()

        def log_message(self, format: str, *args: Any) -> None:
            return None

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def codex_preflight_one(model: str, binary: str, effort: str = "high") -> JSON:
    """One `codex exec` with the production flags against a capture server; the first request
    body checked against `policy.openai_responses` (the gateway's own check)."""
    import shlex
    import tempfile
    import threading

    from nasbench.agents.cli_config import codex_overrides
    from nasbench.agents.codex import _EXEC_FLAGS  # pyright: ignore[reportPrivateUsage]
    from nasbench.gateway import policy
    from nasbench.gateway.keys import KeyRecord

    bodies: list[JSON] = []
    server = _capture_server(bodies)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    with tempfile.TemporaryDirectory(prefix="nb_codex_preflight_") as home:
        command = [
            binary,
            "exec",
            *shlex.split(_EXEC_FLAGS),
            *codex_overrides(model=model, effort=effort),
            "-c",
            f"openai_base_url=http://127.0.0.1:{port}/openai/v1",
            "-C",
            home,
            "Reply with the single word OK.",
        ]
        env = {**os.environ, "HOME": home, "CODEX_HOME": home, "CODEX_API_KEY": "sk-capture-only"}
        env.pop("OPENAI_API_KEY", None)
        try:
            subprocess.run(
                command, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=90
            )
        except subprocess.TimeoutExpired:
            pass
    server.shutdown()
    if not bodies:
        return {"model": model, "ok": False, "error": "no request captured"}
    body = bodies[0]
    tools = [t.get("type") for t in body.get("tools") or [] if isinstance(t, dict)]
    key = KeyRecord(key_hash="h", episode_id="ep-preflight", route="openai", model=model,
                    effort=effort)  # fmt: skip
    try:
        rewrites = policy.openai_responses(json.loads(json.dumps(body)), key)
    except policy.PolicyViolation as violation:
        return {"model": model, "ok": False, "tools": tools, "violation": violation.message}
    return {"model": model, "ok": True, "tools": tools, "rewrites": rewrites,
            "reasoning": body.get("reasoning")}  # fmt: skip


def codex_preflight(binary: str, only: list[str], out: Path | None) -> int:
    """`--native-preflight codex`: every usable OpenAI roster model (or `--only`)."""
    from nasbench.agents.codex import NasCodex

    version = subprocess.run([binary, "--version"], capture_output=True, text=True).stdout
    if NasCodex.PINNED_VERSION not in version:
        raise SystemExit(f"{binary} is {version.strip()!r}, not Codex {NasCodex.PINNED_VERSION}")
    models = [e.id for e in roster() if "openai" in e.routes and e.state != "excluded"]
    models = [m for m in models if not only or any(o in m for o in only)]
    failed = 0
    for model in models:
        result = codex_preflight_one(model, binary)
        failed += not result["ok"]
        print(
            f"{'ok  ' if result['ok'] else 'FAIL'} codex {model:20s} tools={result.get('tools')} "
            f"{result.get('violation') or result.get('error') or ''}",
            flush=True,
        )
        if out is not None:
            with out.open("a") as handle:
                stamp = datetime.now(UTC).isoformat(timespec="seconds")
                handle.write(
                    json.dumps({"ts": stamp, "check": "native_preflight", **result}) + "\n"
                )
    print(f"{len(models) - failed}/{len(models)} ok")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--native-preflight",
        choices=["codex"],
        help="capture-only: the native CLI's first request per OpenAI model against the gateway "
        "policy (no key, no model call)",
    )
    parser.add_argument("--codex-binary", default="codex")
    parser.add_argument("--task-md", default="runs/my_batch/tasks/minparams/instruction.md")
    parser.add_argument("--only", nargs="*", default=[], help="substrings of model ids")
    parser.add_argument("--routes", nargs="*", default=[])
    parser.add_argument("--checks", nargs="*", default=["basic", "tool", "stream", "terminus"])
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--log-dir", default="/tmp/nb_roster_check_logs")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.native_preflight == "codex":
        raise SystemExit(codex_preflight(args.codex_binary, args.only, None))
    os.environ.setdefault("LITELLM_LOG", "ERROR")
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
