"""Terminus-2's gateway LLM client against a fake gateway (real LiteLLM requests): full history
on the Responses API, Anthropic cache TTL, the reply adapters and their tool_choice (Gemini 4
and 3.5-3.8 Flash `reply` required, Claude Sonnet 5.5 `reply` auto, Mistral Large 4 and
Nemotron 3 Nano `respond` required; notes/format_adapters.md), and Terminus-2's per-turn
accounting."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from harbor.llms.chat import Chat
from tenacity import wait_none

from nasbench.agents.adaptations import RAW_CONTROL_FIX
from nasbench.agents.terminus import NasTerminus2, turn_accounting
from nasbench.agents.terminus_llm import (
    MAX_CACHE_BREAKPOINTS,
    REPLY_TOOL_NAME,
    RESPOND_TOOL_NAME,
    GatewayLiteLLM,
    add_cache_breakpoints,
    called_tool,
    reply_from_message,
    reply_mode,
    reply_tool_choice,
    respond_from_message,
    uses_reply_tool,
)

REPLY_JSON = '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\\n"}]}'


def chat_reply(tool: str | None, text: str = REPLY_JSON) -> dict[str, Any]:
    if tool is not None:
        args = {"text": text} if tool == REPLY_TOOL_NAME else json.loads(text)
        call = {
            "id": "c1",
            "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args)},
        }
        message: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": [call]}
        finish = "tool_calls"
    else:
        message, finish = {"role": "assistant", "content": text}, "stop"
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    choice = {"index": 0, "finish_reason": finish, "message": message}
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "model": "m",
        "choices": [choice],
        "usage": usage,
    }


ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": REPLY_JSON}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


def responses_reply(n: int, reply: str = REPLY_JSON) -> dict[str, Any]:
    text = {"type": "output_text", "text": reply, "annotations": []}
    message = {
        "type": "message",
        "id": "m1",
        "role": "assistant",
        "status": "completed",
        "content": [text],
    }
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    return {
        "id": f"resp_{n}",
        "object": "response",
        "created_at": 1_700_000_000,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [message],
        "usage": usage,
    }


def chat_stream(answer: dict[str, Any]) -> list[dict[str, Any]]:
    """`answer` as Chat Completions stream chunks (content or tool calls, finish, usage)."""
    base = {"id": answer["id"], "object": "chat.completion.chunk", "created": 1, "model": "m"}
    message, choice = answer["choices"][0]["message"], answer["choices"][0]
    delta: dict[str, Any] = {"role": "assistant"}
    if message.get("content"):
        delta["content"] = message["content"]
    if message.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(message["tool_calls"])]
    return [
        {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
        {**base, "choices": [], "usage": answer["usage"]},
    ]


def anthropic_stream(answer: dict[str, Any], tool: str | None = None) -> list[dict[str, Any]]:
    """`answer` as Messages stream events: a thinking block, then the text as a text block or,
    with `tool`, as that tool's `text` input (stop_reason tool_use)."""
    start = {**answer, "content": [], "stop_reason": None}
    text = answer["content"][0]["text"]
    usage = {"output_tokens": answer["usage"]["output_tokens"]}
    thinking = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Let me look."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "s"},
        },
        {"type": "content_block_stop", "index": 0},
    ]
    if tool is None:
        block = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": text}
        stop = answer["stop_reason"]
    else:
        block = {"type": "tool_use", "id": "toolu_1", "name": tool, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps({"text": text})}
        stop = "tool_use" if answer["stop_reason"] == "end_turn" else answer["stop_reason"]
    return [
        {"type": "message_start", "message": start},
        *thinking,
        {"type": "content_block_start", "index": 1, "content_block": block},
        {"type": "content_block_delta", "index": 1, "delta": delta},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage},
        {"type": "message_stop"},
    ]


def responses_stream(answer: dict[str, Any]) -> list[dict[str, Any]]:
    started = {**answer, "status": "in_progress", "output": [], "usage": None}
    kind = "response.completed" if answer["status"] == "completed" else "response.incomplete"
    return [
        {"type": "response.created", "sequence_number": 0, "response": started},
        {"type": kind, "sequence_number": 1, "response": answer},
    ]


class FakeGateway:
    """Records request bodies by path and answers in the route's format (streamed when the
    request asks for a stream, as Terminus-2's calls now always do)."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.tool_replies = True  # answer through the declared tool, if any
        self.truncate = False
        self.texts: list[str] = []  # reply texts to send next (else REPLY_JSON)
        # Per request, in order: the usage's prompt and output tokens to report (else 10 and 5)
        # and a delay before answering (a slow call).
        self.prompt_tokens: list[int] = []
        self.output_tokens: list[int] = []
        self.delays: list[float] = []
        self.fail = 0  # answer the next `fail` requests with a 500
        # (status, message): the next request gets the gateway's early 200 SSE headers, then the
        # upstream's error in-band (relay `_late_error`; fairness-r6 FR6-9)
        self.late_error: tuple[int, str] | None = None
        # Request numbers (1-based, in arrival order) answered with the provider's 400
        # context-length refusal before any header, in the route's error format (the
        # reactive summarization path; integration RC-9).
        self.context_errors: set[int] = set()
        # Text the next request streams before an in-band provider error and no terminal event
        # (Anthropic's 'Internal server error' after a runaway; soak-r9 SOAK-R9-1).
        self.midstream_error: str | None = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append((self.path, body))
                if outer.late_error is not None:
                    from nasbench.gateway.relay import SSE_KEEPALIVE, in_band_error

                    status, message = outer.late_error
                    outer.late_error = None
                    fmt = (
                        "responses"
                        if self.path.endswith("/responses")
                        else "chat" if self.path.endswith("/chat/completions") else "anthropic"
                    )
                    text = f"nasbench gateway: upstream {status}: {message}"
                    data = SSE_KEEPALIVE + in_band_error(fmt, status, text)  # type: ignore[arg-type]
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if outer.midstream_error is not None:
                    partial, outer.midstream_error = outer.midstream_error, None
                    if self.path.endswith("/responses"):
                        events = [
                            {
                                "type": "response.created",
                                "response": {"id": "r", "status": "in_progress"},
                            },
                            {"type": "response.output_text.delta", "delta": partial},
                            {"type": "error", "message": "Internal server error"},
                        ]
                    elif self.path.endswith("/chat/completions"):
                        base = {"id": "g", "object": "chat.completion.chunk", "created": 1}
                        base["model"] = "m"
                        delta = {"role": "assistant", "content": partial}
                        events = [
                            {**base, "choices": [{"index": 0, "delta": delta}]},
                            {
                                **base,
                                "error": {"code": 502, "message": "Internal server error"},
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
                            },
                        ]
                    else:
                        start = {**ANTHROPIC_REPLY, "content": [], "stop_reason": None}
                        start["usage"] = {"input_tokens": 10, "output_tokens": 1}
                        events = [
                            {"type": "message_start", "message": start},
                            {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {"type": "text", "text": ""},
                            },
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": partial},
                            },
                            {
                                "type": "error",
                                "error": {"type": "api_error", "message": "Internal server error"},
                            },
                        ]
                    data = "".join(
                        (f"event: {e['type']}\n" if "type" in e else "")
                        + f"data: {json.dumps(e)}\n\n"
                        for e in events
                    ).encode()
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if len(outer.requests) in outer.context_errors:
                    message = (
                        "prompt is too long: 210000 tokens > 200000 maximum; This model's "
                        "maximum context length is 200000 tokens"
                    )
                    if self.path.endswith(("/responses", "/chat/completions")):
                        error = {
                            "error": {
                                "message": message,
                                "type": "invalid_request_error",
                                "code": "context_length_exceeded",
                            }
                        }
                    else:
                        error = {
                            "type": "error",
                            "error": {"type": "invalid_request_error", "message": message},
                        }
                    data = json.dumps(error).encode()
                    self.send_response(400)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if outer.fail > 0:
                    outer.fail -= 1
                    error = b'{"error": {"message": "upstream overloaded", "type": "server_error"}}'
                    self.send_response(500)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(error)))
                    self.end_headers()
                    self.wfile.write(error)
                    return
                text = outer.texts.pop(0) if outer.texts else REPLY_JSON
                prompt_n = outer.prompt_tokens.pop(0) if outer.prompt_tokens else 10
                output_n = outer.output_tokens.pop(0) if outer.output_tokens else 5
                if outer.delays:
                    time.sleep(outer.delays.pop(0))
                tools = body.get("tools") if outer.tool_replies else None
                if self.path.endswith("/responses"):
                    answer = responses_reply(len(outer.requests), text)
                    answer["usage"] |= {
                        "input_tokens": prompt_n,
                        "output_tokens": output_n,
                        "total_tokens": prompt_n + output_n,
                    }
                    if outer.truncate:
                        answer["status"] = "incomplete"
                        answer["incomplete_details"] = {"reason": "max_output_tokens"}
                    events = responses_stream(answer)
                elif self.path.endswith("/chat/completions"):
                    answer = chat_reply(tools[0]["function"]["name"] if tools else None, text)
                    answer["usage"] |= {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": output_n,
                        "total_tokens": prompt_n + output_n,
                    }
                    if outer.truncate:
                        answer["choices"][0]["finish_reason"] = "length"
                    events = chat_stream(answer)
                else:
                    answer = {**ANTHROPIC_REPLY, "content": [{"type": "text", "text": text}]}
                    answer["usage"] = {"input_tokens": prompt_n, "output_tokens": output_n}
                    if outer.truncate:
                        answer["stop_reason"] = "max_tokens"
                    events = anthropic_stream(answer, tools[0]["name"] if tools else None)
                if body.get("stream"):
                    lines = [
                        (f"event: {e['type']}\n" if "type" in e else "")
                        + f"data: {json.dumps(e)}\n\n"
                        for e in events
                    ]
                    data = "".join(lines + ["data: [DONE]\n\n"]).encode()
                    content_type = "text/event-stream"
                else:
                    data, content_type = json.dumps(answer).encode(), "application/json"
                self.send_response(200)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def fake_gateway() -> Iterator[FakeGateway]:
    gw = FakeGateway()
    thread = threading.Thread(target=gw.server.serve_forever, daemon=True)
    thread.start()
    yield gw
    gw.server.shutdown()


def llm_for(tmp_path: Path, url: str, model: str, **options: Any) -> GatewayLiteLLM:
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name=model,
        nas_task="minparams",
        nas_wallclock_sec=600,
        nas_gateway_url=url,
        nas_gateway_host="real-gw.example.modal.run",
        nas_admin="fake",
        **options,
    )
    llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
    assert isinstance(llm, GatewayLiteLLM)
    return llm


async def two_turns(llm: GatewayLiteLLM) -> list[str]:
    chat = Chat(llm)
    return [(await chat.chat(prompt)).content for prompt in ("first", "second")]


def test_responses_api_sends_the_whole_history_every_call(
    tmp_path: Path, fake_gateway: FakeGateway
) -> None:
    """Harbor's Chat chains calls with previous_response_id, which the gateway refuses over
    HTTP (store=false): every call must carry the conversation itself."""
    llm = llm_for(tmp_path, fake_gateway.url, "openai/gpt-6-luna")
    assert asyncio.run(two_turns(llm)) == [REPLY_JSON, REPLY_JSON]
    (path1, first), (path2, second) = fake_gateway.requests
    assert path1 == path2 == "/openai/v1/responses"
    assert "previous_response_id" not in first and "previous_response_id" not in second
    assert [(m["role"], m["content"]) for m in second["input"]] == [
        ("user", "first"),
        ("assistant", REPLY_JSON),
        ("user", "second"),
    ]
    # gpt-6-luna is a reasoning_context model (fairness-r4 FR4-4)
    assert second["reasoning"] == {"effort": "high", "context": "all_turns"}


@pytest.mark.parametrize("ttl", ["1h", "5m"])
def test_anthropic_breakpoints_carry_the_episode_ttl(
    tmp_path: Path, fake_gateway: FakeGateway, ttl: str
) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, "anthropic/claude-haiku-5-5", nas_cache_ttl=ttl)
    asyncio.run(two_turns(llm))
    _, body = fake_gateway.requests[-1]
    controls = [
        block["cache_control"]
        for message in body["messages"]
        for block in message["content"]
        if "cache_control" in block
    ]
    expected = {"type": "ephemeral"} if ttl == "5m" else {"type": "ephemeral", "ttl": "1h"}
    assert controls == [expected] * 3
    assert "tools" not in body


def test_openrouter_claude_also_gets_the_ttl(tmp_path: Path, fake_gateway: FakeGateway) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, "openrouter/anthropic/claude-fable-5.2")
    asyncio.run(two_turns(llm))
    path, body = fake_gateway.requests[-1]
    assert path == "/openrouter/api/v1/chat/completions"
    first_block = body["messages"][0]["content"][0]
    assert first_block["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_gemini_4_replies_through_the_reply_tool(tmp_path: Path, fake_gateway: FakeGateway) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, "openrouter/google/gemini-4-hydrogen")
    assert llm.reply_tool
    assert asyncio.run(two_turns(llm)) == [REPLY_JSON, REPLY_JSON]
    _, body = fake_gateway.requests[-1]
    assert [t["function"]["name"] for t in body["tools"]] == [REPLY_TOOL_NAME]
    assert body["tool_choice"] == "required"
    # The history holds the reply text itself, as for every other model; no cache markers.
    assert body["messages"][1] == {"role": "assistant", "content": REPLY_JSON}
    assert isinstance(body["messages"][0]["content"], str)


# notes/format_adapters.md: the Gemini reply adapter for these Flash models (12: kept after the
# reasoning-state fix); Gemini 3.5 and 3.8 Flash went back to text (12), and Gemini 3.1 Pro,
# 3 Flash Preview and 2.5 Pro stay on text.
NEW_GEMINI_REPLY = [
    "google/gemini-3.7-flash",
    "google/gemini-3.5-flash-lite",
]
GEMINI_TEXT = [
    "google/gemini-2.5-pro",
    "google/gemini-3.1-pro-preview",
    "google/gemini-3-flash-preview",
    "google/gemini-3.8-flash",
    "google/gemini-3.5-flash",
]
CLAUDE_TEXT = ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]


@pytest.mark.parametrize("model", NEW_GEMINI_REPLY)
def test_gemini_3_family_replies_through_the_reply_tool(
    tmp_path: Path, fake_gateway: FakeGateway, model: str
) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, f"openrouter/{model}")
    assert (llm.reply_mode, llm.reply_tool_choice) == ("reply", "required")
    assert asyncio.run(two_turns(llm)) == [REPLY_JSON, REPLY_JSON]
    _, body = fake_gateway.requests[-1]
    assert [t["function"]["name"] for t in body["tools"]] == [REPLY_TOOL_NAME]
    assert body["tool_choice"] == "required"
    assert body["messages"][1] == {"role": "assistant", "content": REPLY_JSON}


@pytest.mark.parametrize("model", GEMINI_TEXT)
def test_other_gemini_models_keep_plain_text(
    tmp_path: Path, fake_gateway: FakeGateway, model: str
) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, f"openrouter/{model}")
    assert not llm.reply_tool
    assert asyncio.run(two_turns(llm))[1] == REPLY_JSON
    _, body = fake_gateway.requests[-1]
    assert "tools" not in body and "tool_choice" not in body


def test_uses_reply_tool() -> None:
    assert uses_reply_tool("google/gemini-4-carbon") and uses_reply_tool("google/gemini-4-argon")
    assert all(uses_reply_tool(model) for model in NEW_GEMINI_REPLY)
    assert not any(uses_reply_tool(model) for model in CLAUDE_TEXT)
    assert not any(uses_reply_tool(model) for model in GEMINI_TEXT)
    assert reply_mode("google/gemini-4-hydrogen") == "reply"
    assert reply_mode("mistralai/mistral-large-4-0") == "respond"
    assert reply_mode("nvidia/nemotron-3-nano-30b-a3b") == "respond"
    assert reply_mode("moonshotai/kimi-k3") == reply_mode("x-ai/grok-4.7") == "text"
    assert reply_tool_choice("claude-sonnet-5-5") is None
    assert reply_tool_choice("google/gemini-3.7-flash") == "required"
    assert reply_tool_choice("google/gemini-3.8-flash") is None
    assert reply_tool_choice("nvidia/nemotron-3-nano-30b-a3b") == "required"
    assert reply_tool_choice("claude-haiku-5-5") is None


@pytest.mark.parametrize("model", CLAUDE_TEXT)
def test_claude_models_reply_in_text(tmp_path: Path, fake_gateway: FakeGateway, model: str) -> None:
    """notes/format_adapters.md 9: every Claude model, Sonnet 5.5 included, replies in text (the
    reply tool cut Sonnet 5.5's thinking in paired replays). LiteLLM reports 0 reasoning tokens
    for every Anthropic call, so the turn records say None (the gateway log has the count)."""
    llm = llm_for(tmp_path, fake_gateway.url, f"anthropic/{model}")
    calls: list[dict[str, Any]] = []
    llm.on_call = calls.append
    assert (llm.reply_mode, llm.reply_tool_choice) == ("text", "required")  # no tool is sent
    assert asyncio.run(two_turns(llm)) == [REPLY_JSON, REPLY_JSON]
    _, body = fake_gateway.requests[-1]
    assert "tools" not in body and "tool_choice" not in body
    assert body["thinking"] == {"type": "adaptive"}
    assert [(c["via"], c["reasoning_tokens"]) for c in calls] == [("text", None)] * 2


def test_reply_tool_auto_keeps_thinking_on_claude(
    tmp_path: Path, fake_gateway: FakeGateway
) -> None:
    """The `reply_tool_auto` transport (no roster model carries it now; notes/format_adapters.md
    9), as Terminus-2 would send it for a Claude model: the reply tool with tool_choice auto,
    adaptive thinking and the cell's effort. A forced tool_choice (`any`) would be a 400 or turn
    thinking off, which is why the roster allows only this adapter on Claude."""
    llm = llm_for(tmp_path, fake_gateway.url, "anthropic/claude-sonnet-5-5")
    llm.reply_mode, llm.reply_tool_choice = "reply", "auto"
    calls: list[dict[str, Any]] = []
    llm.on_call = calls.append
    fake_gateway.texts = ["first reply", "second reply"]
    assert asyncio.run(two_turns(llm)) == ["first reply", "second reply"]
    path, body = fake_gateway.requests[-1]
    assert path == "/anthropic/v1/messages"
    assert [t["name"] for t in body["tools"]] == [REPLY_TOOL_NAME]
    assert body["tool_choice"] == {"type": "auto"}
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    assert body["max_tokens"] == 32_768
    # History: the reply as plain assistant text (not a tool_use block), cache TTL as usual.
    assert body["messages"][1]["role"] == "assistant"
    assert [b["text"] for b in body["messages"][1]["content"]] == ["first reply"]
    assert [c["via"] for c in calls] == ["tool", "tool"]
    assert {c["outcome"] for c in calls} == {"ok"}


def test_auto_reply_without_a_tool_call_takes_the_message_text(
    tmp_path: Path, fake_gateway: FakeGateway
) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, "anthropic/claude-sonnet-5-5")
    llm.reply_mode, llm.reply_tool_choice = "reply", "auto"
    calls: list[dict[str, Any]] = []
    llm.on_call = calls.append
    fake_gateway.tool_replies = False  # the model answers in text although the tool is declared
    response = asyncio.run(llm.call("first"))
    assert response.content == REPLY_JSON
    assert calls[0]["via"] == "text"
    assert fake_gateway.requests[-1][1]["tool_choice"] == {"type": "auto"}


def test_nemotron_3_nano_replies_through_respond(tmp_path: Path, fake_gateway: FakeGateway) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, "openrouter/nvidia/nemotron-3-nano-30b-a3b")
    assert (llm.reply_mode, llm.reply_tool_choice) == ("respond", "required")
    replies = asyncio.run(two_turns(llm))
    assert [json.loads(r) for r in replies] == [json.loads(REPLY_JSON)] * 2
    _, body = fake_gateway.requests[-1]
    assert [t["function"]["name"] for t in body["tools"]] == [RESPOND_TOOL_NAME]
    assert body["tool_choice"] == "required"


def test_mistral_large_4_replies_through_respond(tmp_path: Path, fake_gateway: FakeGateway) -> None:
    llm = llm_for(tmp_path, fake_gateway.url, "openrouter/mistralai/mistral-large-4-0")
    assert llm.reply_mode == "respond" and llm.reply_tool
    replies = asyncio.run(two_turns(llm))
    assert [json.loads(r) for r in replies] == [json.loads(REPLY_JSON)] * 2
    _, body = fake_gateway.requests[-1]
    assert [t["function"]["name"] for t in body["tools"]] == [RESPOND_TOOL_NAME]
    params = body["tools"][0]["function"]["parameters"]
    assert set(params["properties"]) == {"analysis", "plan", "commands", "task_complete"}
    assert body["tool_choice"] == "required"
    # The history holds the serialized Terminus JSON, never an empty assistant turn.
    assert body["messages"][1] == {"role": "assistant", "content": replies[0]}


def _respond(args: Any) -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"type": "function", "function": {"name": RESPOND_TOOL_NAME, "arguments": raw}}


def test_respond_from_message() -> None:
    first = {"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\n", "duration": 1}]}
    second = {"analysis": "b", "plan": "q", "commands": [{"keystrokes": "pwd\n"}]}
    done = {"analysis": "c", "plan": "r", "commands": [], "task_complete": True}
    one = respond_from_message({"tool_calls": [_respond(first)]})
    assert json.loads(one) == first
    # One call per command: all commands run, in order; task_complete if any call set it.
    merged = json.loads(
        respond_from_message({"tool_calls": [_respond(first), _respond(second), _respond(done)]})
    )
    assert merged["analysis"] == "a" and merged["task_complete"] is True
    assert [c["keystrokes"] for c in merged["commands"]] == ["ls\n", "pwd\n"]
    # Malformed arguments go to the Terminus parser as they came; no call -> message text.
    assert respond_from_message({"tool_calls": [_respond("{not json")]}) == "{not json"
    assert respond_from_message({"tool_calls": [_respond("[1]")]}) == "[1]"
    assert respond_from_message({"content": "plain", "tool_calls": []}) == "plain"
    other = {"type": "function", "function": {"name": "bash", "arguments": "{}"}}
    assert respond_from_message({"content": None, "tool_calls": [other]}) == ""


def test_reply_from_message() -> None:
    def call(name: str, arguments: str) -> dict[str, Any]:
        return {"function": {"name": name, "arguments": arguments}}

    text = json.dumps({"text": "hello"})
    assert reply_from_message({"tool_calls": [call("reply", text)]}) == "hello"
    assert reply_from_message({"tool_calls": [call("other", text), call("reply", text)]}) == "hello"
    # Not a JSON object with a string `text`: passed on as written (Terminus reports it).
    assert reply_from_message({"tool_calls": [call("reply", "{bad")]}) == "{bad"
    assert reply_from_message({"tool_calls": [call("reply", '{"t": 1}')]}) == '{"t": 1}'
    assert reply_from_message({"content": "plain", "tool_calls": None}) == "plain"
    assert reply_from_message({"content": None}) == ""
    # tool_choice auto: a preamble in the message text is dropped when the tool carries the reply.
    both = {"content": "Sure, here it is.", "tool_calls": [call("reply", text)]}
    assert reply_from_message(both) == "hello"
    assert called_tool(both, "reply") and not called_tool(both, "respond")
    assert not called_tool({"content": "x", "tool_calls": None}, "reply")


def test_add_cache_breakpoints_caps_and_keeps_input() -> None:
    blocks = [{"type": "text", "text": str(i)} for i in range(3)]
    messages: list[Any] = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": blocks},
    ]
    marked = add_cache_breakpoints(messages, "1h")
    flat = [b for m in marked for b in (m["content"] if isinstance(m["content"], list) else [])]
    assert sum("cache_control" in b for b in flat) == MAX_CACHE_BREAKPOINTS
    assert marked[0]["content"] == "a"  # the oldest message is past the limit: left as is
    assert messages[0]["content"] == "a" and "cache_control" not in blocks[0]  # input untouched


@pytest.mark.parametrize(
    ("model", "path", "cap_field", "cap"),
    [
        ("anthropic/claude-haiku-5-5", "/anthropic/v1/messages", "max_tokens", 32_768),
        ("openai/gpt-6-luna", "/openai/v1/responses", "max_output_tokens", 32_768),
        ("openrouter/x-ai/grok-4.7", "/openrouter/api/v1/chat/completions", "max_tokens", 32_768),
        (
            "openrouter/nvidia/nemotron-3-ultra-550b-a55b",
            "/openrouter/api/v1/chat/completions",
            "max_tokens",
            16_384,  # the model's own limit is lower than the common cap
        ),
    ],
)
def test_every_route_streams_with_the_common_output_cap(
    tmp_path: Path, fake_gateway: FakeGateway, model: str, path: str, cap_field: str, cap: int
) -> None:
    """notes/pilot_gpu.md 5.2 and 9.3.5: one output cap per call for every common-track model
    (min(model limit, 32,768)), and every call streams so no response waits 150 s to start."""
    llm = llm_for(tmp_path, fake_gateway.url, model)
    assert asyncio.run(two_turns(llm)) == [REPLY_JSON, REPLY_JSON]
    for sent_path, body in fake_gateway.requests:
        assert sent_path == path and body["stream"] is True
        assert body[cap_field] == cap
    assert llm.get_model_output_limit() == cap


@pytest.mark.parametrize(
    "model", ["anthropic/claude-haiku-5-5", "openai/gpt-6-luna", "openrouter/x-ai/grok-4.7"]
)
def test_truncated_replies_are_reported_then_raised(
    tmp_path: Path, fake_gateway: FakeGateway, model: str
) -> None:
    from harbor.llms.base import OutputLengthExceededError

    seen: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, fake_gateway.url, model)
    llm.on_truncation = seen.append
    fake_gateway.truncate = True
    with pytest.raises(OutputLengthExceededError) as raised:
        asyncio.run(llm.call("first"))
    assert getattr(raised.value, "truncated_response", None) == REPLY_JSON
    assert seen == [
        {
            "model": model,
            "max_output_tokens": 32_768,
            "truncated_chars": len(REPLY_JSON),
            "text": REPLY_JSON,  # the cut reply is kept in the host log (review e2ereview)
        }
    ]


def test_a_long_cut_reply_is_logged_up_to_the_limit(
    tmp_path: Path, fake_gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    from harbor.llms.base import OutputLengthExceededError

    import nasbench.agents.terminus_llm as terminus_llm

    monkeypatch.setattr(terminus_llm, "TRUNCATED_TEXT_MAX_CHARS", 10)
    seen: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, fake_gateway.url, "anthropic/claude-haiku-5-5")
    llm.on_truncation = seen.append
    fake_gateway.truncate = True
    with pytest.raises(OutputLengthExceededError):
        asyncio.run(llm.call("first"))
    assert seen[0]["text"] == REPLY_JSON[:10]
    assert seen[0]["truncated_chars"] == len(REPLY_JSON)


@pytest.mark.parametrize(
    "model", ["anthropic/claude-haiku-5-5", "openai/gpt-6-luna", "openrouter/x-ai/grok-4.7"]
)
def test_a_reply_that_fails_midway_keeps_its_text(
    tmp_path: Path, fake_gateway: FakeGateway, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """soak-r9 SOAK-R9-1: an attempt whose stream ends in an in-band provider error after
    content arrived (LiteLLM's MidStreamFallbackError on the chat routes) lost its text; the
    call record now has `partial_chars` and `on_failed_output` the text (host log event
    `output_failed_midstream`), as a cut reply's goes to `on_truncation`. The retry answers."""
    monkeypatch.setattr(GatewayLiteLLM._call.retry, "wait", wait_none())  # pyright: ignore
    calls: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, fake_gateway.url, model)
    llm.on_call, llm.on_failed_output = calls.append, failed.append
    partial = "runaway " * 500
    fake_gateway.midstream_error = partial
    assert asyncio.run(llm.call("first")).content == REPLY_JSON
    assert [c["outcome"] for c in calls] == ["error", "ok"]
    assert calls[0]["partial_chars"] == len(partial) and "partial_chars" not in calls[1]
    (event,) = failed
    assert event["text"] == partial and event["chars"] == len(partial)
    assert event["model"] == model and event["max_output_tokens"] == 32_768
    assert event["error"] == calls[0]["error"]


def test_terminus_logs_truncations(tmp_path: Path) -> None:
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="anthropic/claude-haiku-5-5",
        nas_task="minparams",
        nas_wallclock_sec=600,
        nas_gateway_url="http://gw",
        nas_gateway_host="real-gw.example.modal.run",
        nas_admin="fake",
    )
    llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
    assert isinstance(llm, GatewayLiteLLM) and llm.on_truncation is not None
    assert llm.on_failed_output is not None


RAW_NEWLINE_REPLY = (
    '{"analysis": "list\nfiles", "plan": "p", "commands": [{"keystrokes": "ls -la\n", '
    '"duration": 1}]}'
)
XML_REPLY = (
    '<function_calls><invoke name="bash"><parameter name="command">rm -rf runs\n'
    "</parameter></invoke></function_calls>"
)
ESCAPED_REPLY = '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\\\\n"}]}'


def test_terminus_accounts_every_turn(
    tmp_path: Path, fake_gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    """notes/format_adapters.md: one `turn` record per LLM interaction in nas/terminus.jsonl
    (reporting only): attempts (a failed, retried call is lost), the parse outcome (the raw-newline
    auto-fix fires and the model is told; XML text is a lost turn and runs nothing), and turns
    whose keystrokes all end in a literal backslash-n (lost, typed as written, never rewritten)."""
    monkeypatch.setattr(GatewayLiteLLM._call.retry, "wait", wait_none())  # pyright: ignore
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="openrouter/google/gemini-3.7-flash",
        nas_task="minparams",
        nas_wallclock_sec=600,
        nas_gateway_url=fake_gateway.url,
        nas_gateway_host="real-gw.example.modal.run",
        nas_admin="fake",
    )
    agent._llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
    session = SimpleNamespace(nas_dir=tmp_path / "nas", seconds_left=lambda: 3_000.0)
    agent._episode_session = cast(Any, session)  # pyright: ignore[reportPrivateUsage]
    fake_gateway.fail = 1
    fake_gateway.texts = [RAW_NEWLINE_REPLY, XML_REPLY, ESCAPED_REPLY]

    async def three_turns() -> list[tuple[Any, ...]]:
        chat = Chat(agent._llm)  # pyright: ignore[reportPrivateUsage]
        handle = agent._handle_llm_interaction  # pyright: ignore[reportPrivateUsage]
        return [await handle(chat, f"prompt {i}") for i in range(3)]

    (fixed, _, fixed_feedback, *_), (xml, _, xml_feedback, *_), (escaped, *_) = asyncio.run(
        three_turns()
    )
    assert [c.keystrokes for c in fixed] == ["ls -la\n"]
    assert f"AUTO-CORRECTED: {RAW_CONTROL_FIX} - please fix this in future" in fixed_feedback
    assert xml == [] and xml_feedback.startswith("ERROR:")
    assert [c.keystrokes for c in escaped] == ["ls\\n"]  # typed as written
    records = [json.loads(line) for line in (tmp_path / "nas" / "terminus.jsonl").open()]
    turns = [r for r in records if r["event"] == "turn"]
    assert [t["turn"] for t in turns] == [1, 2, 3]
    assert [(t["reply_mode"], t["tool_choice"]) for t in turns] == [("reply", "required")] * 3
    first = turns[0]
    assert [c["outcome"] for c in first["calls"]] == ["error", "ok"]
    assert first["auto_fix"] == RAW_CONTROL_FIX and first["parse_error"] is None
    assert first["lost"] == {"parse_error": 0, "truncated": 0, "failed_call": 1, "esc_newline": 0}
    assert turns[1]["parse_error"] == "xml" and turns[1]["commands"] == 0
    assert turns[2]["esc_newline"] is True and turns[2]["lost"]["esc_newline"] == 1
    totals = turn_accounting(records)
    assert totals == {
        **totals,
        "turns": 3,
        "unfinished_turns": 0,
        "calls": 4,
        "lost": 3,
        "lost_by_kind": {"parse_error": 1, "truncated": 0, "failed_call": 1, "esc_newline": 1},
        "parse_errors": {"xml": 1},
        "auto_fixes": {RAW_CONTROL_FIX: 1},
        "via": {"tool": 3},
        "reasoning_per_call": 3.0,
    }


@pytest.mark.parametrize(
    "model",
    ["anthropic/claude-haiku-5-5", "openai/gpt-6-luna", "openrouter/google/gemini-3.8-flash"],
)
def test_a_late_400_is_a_refusal_on_every_route(
    tmp_path: Path, fake_gateway: FakeGateway, model: str
) -> None:
    """fairness-r6 FR6-9: a provider 400 that arrives after the gateway's early headers (> 30 s)
    reached LiteLLM as an in-band error; only OpenRouter's carries a code, so on the anthropic
    and openai routes it was retried with the state like an outage. The status now stays in
    the text and GatewayLiteLLM raises it as a BadRequestError on every route; a late 429 or a
    5xx stays a failure to retry."""
    from litellm.exceptions import BadRequestError

    llm = llm_for(tmp_path, fake_gateway.url, model)
    fake_gateway.late_error = (400, "messages.1.content.0: Invalid `signature` in `thinking` block")
    dispatch = llm._dispatch  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(BadRequestError, match="upstream 400"):
        asyncio.run(dispatch("hi", [], None))
    fake_gateway.late_error = (429, "rate limited")
    with pytest.raises(Exception) as info:
        asyncio.run(dispatch("hi", [], None))
    assert not isinstance(info.value, BadRequestError)
