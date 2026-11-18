"""The common track sends each reply's reasoning state back with the history (terminus_llm,
module docstring item 5; notes/roster_mock/google.md 2.1): OpenRouter `reasoning_details`,
Anthropic thinking blocks and OpenAI reasoning items, through real LiteLLM requests to a fake
gateway; a refused state is dropped; a truncated reply keeps its state. Also Terminus-2's empty
`commands` wait and the reply in flight at the deadline (notes/roster_mock/west.md H2,
cn2.md H1)."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat

from nasbench.agents.terminus import (
    DEADLINE_MARKER,
    EMPTY_REPLY_WAIT_S,
    NasTerminus2,
)
from nasbench.agents.terminus_llm import (
    ANTHROPIC_STATE_KEY,
    OPENROUTER_STATE_KEY,
    RESPONSES_STATE_KEY,
    STATE_FAILURE_LIMIT,
    STATE_PROBE_FIRST_S,
    STATE_PROBE_MAX_S,
    GatewayLiteLLM,
    NasChat,
    chat_reasoning_state,
    has_state,
    merge_reasoning_detail,
    without_state,
)

REPLY = '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\\n"}]}'
GEMINI_DETAILS = [
    {"type": "reasoning.text", "text": "Let me ", "format": "google-gemini-v1", "index": 0},
    {"type": "reasoning.text", "text": "look.", "format": "google-gemini-v1", "index": 0},
    {"type": "reasoning.encrypted", "data": "SIG", "format": "google-gemini-v1", "index": 0},
    {"type": "reasoning.encrypted", "data": "==", "format": "google-gemini-v1", "index": 0},
]
MERGED = [
    {"type": "reasoning.text", "text": "Let me look.", "format": "google-gemini-v1", "index": 0},
    {"type": "reasoning.encrypted", "data": "SIG==", "format": "google-gemini-v1", "index": 0},
]


def chat_events(n: int, truncated: bool = False) -> list[dict[str, Any]]:
    base = {"id": f"gen-{n}", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    deltas: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "reasoning": "Let me ", "reasoning_details": [d]}
        for d in GEMINI_DETAILS[:1]
    ]
    deltas += [{"reasoning_details": [d]} for d in GEMINI_DETAILS[1:]]
    deltas.append({"content": REPLY})
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    return [
        *({**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas),
        {
            **base,
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "length" if truncated else "stop"}
            ],
        },
        {**base, "choices": [], "usage": usage},
    ]


def anthropic_events(n: int, truncated: bool = False) -> list[dict[str, Any]]:
    start = {
        "id": f"msg_{n}",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }

    def delta(index: int, **fields: str) -> dict[str, Any]:
        return {"type": "content_block_delta", "index": index, "delta": fields}

    def block(index: int, **fields: str) -> dict[str, Any]:
        return {"type": "content_block_start", "index": index, "content_block": fields}

    return [
        {"type": "message_start", "message": start},
        block(0, type="thinking", thinking="", signature=""),
        delta(0, type="thinking_delta", thinking="Hm, "),
        delta(0, type="thinking_delta", thinking="ls."),
        delta(0, type="signature_delta", signature=f"S{n}"),
        {"type": "content_block_stop", "index": 0},
        block(1, type="redacted_thinking", data=f"R{n}"),
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": REPLY}},
        {"type": "content_block_stop", "index": 2},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "max_tokens" if truncated else "end_turn"},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]  # fmt: skip


def responses_events(n: int) -> list[dict[str, Any]]:
    output = [
        {"type": "reasoning", "id": f"rs_{n}", "summary": [], "encrypted_content": f"ENC{n}"},
        {
            "type": "message",
            "id": f"msg_{n}",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": REPLY, "annotations": []}],
        },
    ]
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 3},
    }
    answer = {
        "id": f"resp_{n}",
        "object": "response",
        "created_at": 1_700_000_000,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": output,
        "usage": usage,
    }
    started = {**answer, "status": "in_progress", "output": [], "usage": None}
    return [
        {"type": "response.created", "sequence_number": 0, "response": started},
        {"type": "response.completed", "sequence_number": 1, "response": answer},
    ]


def interleaved_events(n: int, truncated: bool = False) -> list[dict[str, Any]]:
    """An Anthropic reply whose thinking and text interleave (T x T x T x, as Opus 5.5 answers
    a long first turn; fairness-r4 FR4-2), the third thinking block signed with empty text."""
    start = {
        "id": f"msg_{n}",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    events: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    index = 0
    parts = (("Plan. ", REPLY[:13]), ("More.", REPLY[13:18]), ("", REPLY[18:]))
    for k, (thought, text) in enumerate(parts):
        events.append(
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            }
        )
        if thought:
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "thinking_delta", "thinking": thought},
                }
            )
        events.append(
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "signature_delta", "signature": f"S{n}.{k}"},
            }
        )
        events.append({"type": "content_block_stop", "index": index})
        index += 1
        events.append(
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "text", "text": ""},
            }
        )
        events.append(
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": text},
            }
        )
        events.append({"type": "content_block_stop", "index": index})
        index += 1
    events.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 5},
        }
    )
    events.append({"type": "message_stop"})
    return events  # fmt: skip


def served_layout(events: list[dict[str, Any]]) -> list[str]:
    """The block layout of a served Anthropic reply: "x" for text, the signature for thinking."""
    layout: list[str] = []
    for e in events:
        if e["type"] == "content_block_start":
            layout.append("x" if e["content_block"]["type"] == "text" else "")
        elif e["type"] == "content_block_delta" and e["delta"]["type"] == "signature_delta":
            layout[-1] = e["delta"]["signature"]
    return layout


def sent_layout(content: Any) -> list[str]:
    if not isinstance(content, list):
        return ["x"]
    out: list[str] = []
    for block in content:
        if block.get("type") == "text":
            if not out or out[-1] != "x":
                out.append("x")
        else:
            out.append(block.get("signature") or block.get("type"))
    return out


class StateGateway:
    """Answers each route with a reply that carries reasoning state; records request bodies.
    `refuse_state` answers a request that carries state with a 400, `refuse_numbers` the
    requests with those numbers (1-based) if they carry state, `truncate` cuts replies,
    `interleave` serves Anthropic replies with interleaved thinking; an Anthropic request whose
    assistant turn does not keep a served reply's block layout gets the API's 400."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.user_agents: list[str | None] = []
        self.headers: list[dict[str, str]] = []
        self.refuse_state = False
        self.refuse_numbers: set[int] = set()
        self.refuse_all: str | None = None  # a 400 with this message for every later request
        self.truncate = False
        self.interleave = False
        self.layouts: dict[str, list[str]] = {}  # first signature -> the served layout
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def layout_error(self, body: dict[str, Any]) -> str | None:
                for i, message in enumerate(body.get("messages") or []):
                    if message.get("role") != "assistant":
                        continue
                    sent = sent_layout(message.get("content"))
                    first = next((x for x in sent if x not in ("x", "")), None)
                    served = outer.layouts.get(first or "")
                    if served is not None and sent != served:
                        return (
                            f"messages.{i}.content.1: `thinking` or `redacted_thinking` blocks "
                            "in the latest assistant message cannot be modified. These blocks "
                            "must remain as they were in the original response."
                        )
                return None

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append((self.path, body))
                outer.user_agents.append(self.headers.get("user-agent"))
                outer.headers.append({k.lower(): v for k, v in self.headers.items()})
                n = len(outer.requests)
                text = json.dumps(body)
                stateful = any(
                    k in text for k in ('"reasoning_details"', '"thinking"', '"encrypted_content"')
                )
                layout = (
                    None
                    if self.path.endswith(("/responses", "/chat/completions"))
                    else (self.layout_error(body))
                )
                refused = (outer.refuse_state or n in outer.refuse_numbers) and stateful
                if refused or outer.refuse_all is not None or layout is not None:
                    message = outer.refuse_all or layout or "Invalid signature in thinking block"
                    error = json.dumps(
                        {"error": {"message": message, "type": "invalid_request_error"}}
                    ).encode()
                    self.send_response(400)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(error)))
                    self.end_headers()
                    self.wfile.write(error)
                    return
                if self.path.endswith("/responses"):
                    events = responses_events(n)
                elif self.path.endswith("/chat/completions"):
                    events = chat_events(n, outer.truncate)
                elif outer.interleave:
                    events = interleaved_events(n, outer.truncate)
                    layout_served = served_layout(events)
                    outer.layouts[layout_served[0]] = layout_served
                else:
                    events = anthropic_events(n, outer.truncate)
                lines = [
                    (f"event: {e['type']}\n" if "type" in e else "") + f"data: {json.dumps(e)}\n\n"
                    for e in events
                ]
                data = "".join(lines + ["data: [DONE]\n\n"]).encode()
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def gateway() -> Iterator[StateGateway]:
    gw = StateGateway()
    thread = threading.Thread(target=gw.server.serve_forever, daemon=True)
    thread.start()
    yield gw
    gw.server.shutdown()


OPTIONS: dict[str, Any] = {
    "nas_task": "minparams",
    "nas_wallclock_sec": 600,
    "nas_gateway_host": "real-gw.example.modal.run",
    "nas_admin": "fake",
}


def agent_for(tmp_path: Path, url: str, model: str) -> NasTerminus2:
    return NasTerminus2(logs_dir=tmp_path, model_name=model, nas_gateway_url=url, **OPTIONS)


def llm_for(tmp_path: Path, url: str, model: str) -> GatewayLiteLLM:
    agent = agent_for(tmp_path, url, model)
    llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
    assert isinstance(llm, GatewayLiteLLM)
    llm._call.retry.wait = lambda *_: 0  # pyright: ignore  # no tenacity backoff in tests
    return llm


async def turns(llm: GatewayLiteLLM, n: int = 2) -> NasChat:
    chat = NasChat(llm)
    for i in range(n):
        await chat.chat(f"prompt {i}")
    return chat


def test_merge_reasoning_detail_joins_streamed_pieces() -> None:
    details: list[dict[str, Any]] = []
    for item in GEMINI_DETAILS:
        merge_reasoning_detail(details, dict(item))
    assert details == MERGED


def test_openrouter_reasoning_details_go_back_unchanged(
    tmp_path: Path, gateway: StateGateway
) -> None:
    llm = llm_for(tmp_path, gateway.url, "openrouter/google/gemini-3.5-flash")
    chat = asyncio.run(turns(llm))
    _, second = gateway.requests[-1]
    assert second["messages"][1] == {
        "role": "assistant",
        "content": REPLY,
        "reasoning_details": MERGED,
    }
    assert chat.messages[1][OPENROUTER_STATE_KEY] == MERGED
    assert "reasoning_details" not in gateway.requests[0][1]["messages"][0]


def test_reply_tool_models_keep_their_state_too(tmp_path: Path, gateway: StateGateway) -> None:
    """The rule is the same for every model: Gemini 4 replies through the tool, and its
    reasoning state goes back with the reply text."""
    llm = llm_for(tmp_path, gateway.url, "openrouter/google/gemini-4-hydrogen")
    asyncio.run(turns(llm))
    _, second = gateway.requests[-1]
    assert second["messages"][1]["reasoning_details"] == MERGED


def test_anthropic_thinking_blocks_go_back_before_the_text(
    tmp_path: Path, gateway: StateGateway
) -> None:
    llm = llm_for(tmp_path, gateway.url, "anthropic/claude-haiku-5-5")
    chat = asyncio.run(turns(llm, 3))
    _, third = gateway.requests[-1]
    for i, message in ((1, third["messages"][1]), (2, third["messages"][3])):
        blocks = message["content"]
        assert blocks[0] == {"type": "thinking", "thinking": "Hm, ls.", "signature": f"S{i}"}
        assert blocks[1] == {"type": "redacted_thinking", "data": f"R{i}"}
        assert blocks[2]["type"] == "text" and blocks[2]["text"] == REPLY
    assert chat.messages[1][ANTHROPIC_STATE_KEY][0]["signature"] == "S1"
    # Only the route's own form is kept (no OpenRouter fields on the Anthropic route).
    assert OPENROUTER_STATE_KEY not in chat.messages[1]


def test_responses_reasoning_items_replace_the_plain_assistant_turn(
    tmp_path: Path, gateway: StateGateway
) -> None:
    llm = llm_for(tmp_path, gateway.url, "openai/gpt-6-luna")
    asyncio.run(turns(llm))
    (_, first), (_, second) = gateway.requests
    assert first["include"] == ["reasoning.encrypted_content"]
    items = second["input"]
    assert items[0] == {"role": "user", "content": "prompt 0"}
    assert items[1]["type"] == "reasoning" and items[1]["encrypted_content"] == "ENC1"
    assert items[2]["type"] == "message" and items[2]["id"] == "msg_1"
    assert items[2]["content"][0]["text"] == REPLY
    assert items[3] == {"role": "user", "content": "prompt 1"}
    assert RESPONSES_STATE_KEY in llm_history_keys(second)


def llm_history_keys(body: dict[str, Any]) -> set[str]:
    return (
        {RESPONSES_STATE_KEY} if any(i.get("type") == "reasoning" for i in body["input"]) else set()
    )


def test_refused_state_is_dropped_for_the_call_then_until_the_next_retry(
    tmp_path: Path, gateway: StateGateway
) -> None:
    records: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, gateway.url, "openrouter/google/gemini-3.5-flash")
    llm.on_call = records.append
    gateway.refuse_state = True
    chat = asyncio.run(turns(llm, STATE_FAILURE_LIMIT + 2))
    stateful = [b for _, b in gateway.requests if "reasoning_details" in json.dumps(b)]
    # turns 2..: a refused try with state, one more with state (faults-r4 FR4-2: was it
    # transient?), then the same request without it; after the limit no state is sent until
    # the next retry with the state (faults-r5 FR5-3: STATE_PROBE_FIRST_S later; this test
    # runs in well under that), but every reply's state is still kept in the history.
    assert len(stateful) == 2 * STATE_FAILURE_LIMIT
    notes = [r["state"] for r in records if r.get("state")]
    assert [n["failures"] for n in notes] == list(range(1, STATE_FAILURE_LIMIT + 1))
    assert [n["total"] for n in notes] == list(range(1, STATE_FAILURE_LIMIT + 1))
    assert all(n["blamed"] and not n["transient"] for n in notes)  # stateless answered each time
    assert notes[-1]["disabled"] and not llm.send_state
    assert llm.next_state_probe is not None
    assert "Invalid signature" in notes[0]["refused"]
    assert all(r["outcome"] == "ok" for r in records)
    assert OPENROUTER_STATE_KEY in chat.messages[-1]  # kept for the next retry
    assert "reasoning_details" not in json.dumps(gateway.requests[-1][1])
    assert without_state(chat.messages) == [
        {k: v for k, v in m.items() if k != OPENROUTER_STATE_KEY} for m in chat.messages
    ]


COHERE_400 = (
    "Provider returned error: invalid request: invalid message provided at index 3: must have "
    "non-empty content or tool calls."
)


def test_a_400_without_and_with_state_does_not_blame_the_state(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """fairness-r2 FR2-5: Cohere refused the history (an empty message), with state and
    without; each such call counted as a state failure, and 3 of them turned the state off for
    the episode. Now the state is blamed only if the stateless retry is answered."""
    from nasbench.agents.terminus_llm import HARNESS_USER_AGENT

    records: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, gateway.url, "openrouter/google/gemini-3.5-flash")
    llm.on_call = records.append
    chat = asyncio.run(turns(llm, 2))  # two answered turns: the history now carries state
    assert has_state(chat.messages)
    gateway.refuse_all = COHERE_400
    for _ in range(STATE_FAILURE_LIMIT + 1):
        with pytest.raises(Exception, match="index 3"):
            asyncio.run(llm.call(prompt="again", message_history=chat.messages))
    notes = [r["state"] for r in records if r.get("state")]
    assert notes and all(not n["blamed"] for n in notes)
    assert llm.consecutive_state_failures == 0 and llm.state_failures_total == 0
    assert llm.send_state
    assert all(isinstance(r.get("started"), float) for r in records)
    assert set(gateway.user_agents) == {HARNESS_USER_AGENT}  # SEC-R2-4


def test_a_truncated_reply_keeps_its_state_in_the_history(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """Terminus-2 stores a reply cut at the output cap itself and asks again; its reasoning
    state goes with it, so the chain of thinking blocks has no gap."""
    agent = agent_for(tmp_path, gateway.url, "anthropic/claude-haiku-5-5")
    llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
    assert isinstance(llm, GatewayLiteLLM)
    agent._llm = llm  # pyright: ignore[reportPrivateUsage]
    chat = NasChat(llm)

    async def scenario() -> None:
        gateway.truncate = True
        task = asyncio.ensure_future(agent._query_llm(chat, "prompt 0"))  # pyright: ignore
        while len(gateway.requests) < 1:
            await asyncio.sleep(0.01)
        gateway.truncate = False
        await task

    asyncio.run(scenario())
    first_assistant = chat.messages[1]
    assert first_assistant["role"] == "assistant"
    assert first_assistant[ANTHROPIC_STATE_KEY][0]["signature"] == "S1"
    _, retry = gateway.requests[-1]
    assert retry["messages"][1]["content"][0]["signature"] == "S1"


def test_chat_reasoning_state_drops_an_unsigned_block() -> None:
    class Delta:
        def __init__(self, blocks: list[dict[str, Any]]) -> None:
            self.provider_specific_fields = {"thinking_blocks": blocks}

    chunks = [
        {"choices": [{"delta": Delta([{"type": "thinking", "thinking": "a"}])}]},
        {"choices": [{"delta": Delta([{"type": "thinking", "thinking": "a", "signature": "s"}])}]},
        {"choices": [{"delta": Delta([{"type": "thinking", "thinking": "cut"}])}]},
    ]
    assert chat_reasoning_state(chunks) == {
        ANTHROPIC_STATE_KEY: [{"type": "thinking", "thinking": "a", "signature": "s"}]
    }


class FakeSandbox:
    async def exec(self, command: str, **kwargs: Any) -> Any:
        return type("R", (), {"return_code": 1, "stdout": "", "stderr": ""})()


def test_an_empty_commands_array_waits_like_an_empty_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="anthropic/claude-haiku-5-5",
        nas_gateway_url="https://gw.example.modal.run",
        **OPTIONS,
    )
    reply = json.dumps({"analysis": "idle", "plan": "wait", "commands": []})

    async def upstream(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return [], False, "", "idle", "wait", LLMResponse(content=reply)

    monkeypatch.setattr(Terminus2, "_handle_llm_interaction", upstream)
    session = SimpleNamespace(seconds_left=lambda: 500.0, nas_dir=tmp_path)
    agent._episode_session = cast(Any, session)  # pyright: ignore[reportPrivateUsage]
    handle = agent._handle_llm_interaction  # pyright: ignore[reportPrivateUsage]
    commands, complete, *_ = asyncio.run(handle(cast(Chat, None), "prompt"))
    assert complete is False
    assert [(c.keystrokes, c.duration_sec) for c in commands] == [("", EMPTY_REPLY_WAIT_S)]
    turn = json.loads((tmp_path / "terminus.jsonl").read_text().splitlines()[-1])
    assert turn["empty_wait"] is True and turn["commands"] == 0
    # A parse error or a task_complete reply is not turned into a wait.
    bad = "not json"

    async def broken(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return [], False, "ERROR: x", "", "", LLMResponse(content=bad)

    monkeypatch.setattr(Terminus2, "_handle_llm_interaction", broken)
    commands, *_ = asyncio.run(handle(cast(Chat, None), "prompt"))
    assert commands == []


def test_the_reply_running_at_the_deadline_reaches_the_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="anthropic/claude-haiku-5-5",
        nas_gateway_url="https://gw.example.modal.run",
        **OPTIONS,
    )
    agent._episode_session = cast(Any, type("S", (), {"nas_dir": tmp_path})())  # pyright: ignore
    response = LLMResponse(content=REPLY, reasoning_content="thought", model_name="m")
    agent._inflight = {  # pyright: ignore[reportPrivateUsage]
        "timestamp": "2026-11-13T22:00:00+00:00",
        "response": response,
        "analysis": "a",
        "plan": "p",
        "commands": [Command(keystrokes="nas wait --timeout 540\n", duration_sec=540.0)],
        "complete": False,
        "turn": 7,
    }

    class Pane:
        async def get_incremental_output(self) -> str:
            return "agent@sandbox:/work$ nas wait --timeout 540\n"

        async def send_keys(self, *args: Any, **kwargs: Any) -> None:
            return None

    async def blocked(*args: Any, **kwargs: Any) -> tuple[bool, str]:
        await asyncio.sleep(3600)
        return False, ""

    monkeypatch.setattr(agent, "_run_commands", blocked)

    async def scenario() -> None:
        execute = agent._execute_commands  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(execute([], cast(Any, Pane())), 0.05)

    asyncio.run(scenario())
    (step,) = agent._trajectory_steps  # pyright: ignore[reportPrivateUsage]
    assert step.source == "agent" and step.message == "Analysis: a\nPlan: p"
    assert step.reasoning_content == "thought"
    assert step.extra == {"deadline_reached": True, "nas_turn": 7}
    assert step.tool_calls and step.tool_calls[0].arguments["keystrokes"].startswith("nas wait")
    observation = step.observation.results[0].content if step.observation else ""
    assert isinstance(observation, str) and observation.startswith(DEADLINE_MARKER)
    assert "nas wait --timeout 540" in observation
    assert agent._inflight is None  # pyright: ignore[reportPrivateUsage]


def test_upstream_records_a_finished_step_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="anthropic/claude-haiku-5-5",
        nas_gateway_url="https://gw.example.modal.run",
        **OPTIONS,
    )
    agent._inflight = {"turn": 1}  # pyright: ignore[reportPrivateUsage]

    async def done(*args: Any, **kwargs: Any) -> tuple[bool, str]:
        return False, "out"

    monkeypatch.setattr(agent, "_run_commands", done)
    execute = agent._execute_commands  # pyright: ignore[reportPrivateUsage]
    assert asyncio.run(execute([], cast(Any, None))) == (False, "out")
    assert agent._inflight is None and agent._trajectory_steps == []  # pyright: ignore


def test_nas_chat_continues_an_upstream_chat(tmp_path: Path, gateway: StateGateway) -> None:
    llm = llm_for(tmp_path, gateway.url, "openrouter/google/gemini-3.5-flash")
    upstream = Chat(llm)
    upstream._messages.append({"role": "user", "content": "x"})  # pyright: ignore
    nas = NasChat.from_chat(upstream)
    assert nas.messages is upstream.messages and nas._model is llm  # pyright: ignore
    _ = cast(BaseEnvironment, None)


def test_an_empty_reply_is_marked_in_the_history(tmp_path: Path, gateway: StateGateway) -> None:
    """notes/roster_v2.md 5.2: Cohere refuses an assistant message with empty content, so an
    all-reasoning reply poisoned every later call; it is stored as EMPTY_REPLY (state kept)."""
    from nasbench.agents.terminus_llm import EMPTY_REPLY, mark_empty_reply

    message: dict[str, Any] = {"role": "assistant", "content": "  ", "reasoning_details": []}
    mark_empty_reply(message)
    assert message == {"role": "assistant", "content": EMPTY_REPLY, "reasoning_details": []}
    kept = {"role": "assistant", "content": REPLY}
    mark_empty_reply(kept)
    assert kept["content"] == REPLY

    async def empty_call(*args: Any, **kwargs: Any) -> Any:
        from nasbench.agents.terminus_llm import StatefulLLMResponse

        return StatefulLLMResponse(content="", history_state={"reasoning_details": [{"x": 1}]})

    llm = llm_for(tmp_path, gateway.url, "openrouter/cohere/command-a-plus")
    chat = NasChat(llm)
    chat._model = cast(Any, SimpleNamespace(call=empty_call))  # pyright: ignore[reportPrivateUsage]
    asyncio.run(chat.chat("prompt"))
    assert chat.messages[-1]["content"] == EMPTY_REPLY
    assert chat.messages[-1]["reasoning_details"] == [{"x": 1}]


@pytest.mark.parametrize(
    "model", ["openrouter/google/gemini-3.8-flash", "openrouter/anthropic/claude-fable-5.2"]
)
def test_terminus_openrouter_bodies_pass_the_chat_part_allowlist(
    tmp_path: Path, gateway: StateGateway, model: str
) -> None:
    """security-r4 SEC-R4-1: the gateway now holds OpenRouter chat messages and parts to their
    known keys; the bodies LiteLLM sends for Terminus-2 (cache_control with ttl on Claude models,
    reasoning_details on assistant turns) pass with no rewrite beyond the pins."""
    from nasbench.gateway import policy
    from nasbench.gateway.keys import KeyRecord

    llm = llm_for(tmp_path, gateway.url, model)
    asyncio.run(turns(llm, 3))
    wire = model.removeprefix("openrouter/")
    k = KeyRecord(key_hash="h", episode_id="ep-1", route="openrouter", model=wire, effort="high")
    for _, body in gateway.requests:
        messages = json.loads(json.dumps(body["messages"]))
        rewrites = policy.openrouter_chat(body, k)
        assert all(
            r.startswith(("provider:", "reasoning:", "removed reasoning_effort")) for r in rewrites
        ), rewrites
        assert body["messages"] == messages


# --- hardening round 4 -------------------------------------------------------------------------


def test_single_transient_refusals_keep_the_state(tmp_path: Path, gateway: StateGateway) -> None:
    """faults-r4 FR4-2 (ep-b03ea63095e5): three single refusals minutes apart, each answered on
    the stateless retry, turned Gemini 3.8 Flash's state off for the episode (later calls
    reasoned on 1 of 13). A refused stateful call is now tried once more with its state, and only
    consecutive blamed refusals count: single refusals at turns 10, 25 and 40 keep the state."""
    records: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, gateway.url, "openrouter/google/gemini-3.8-flash")
    llm.on_call = records.append
    numbers: dict[int, int] = {}  # turn -> its first request's number

    async def run() -> NasChat:
        chat = NasChat(llm)
        for turn in range(45):
            numbers[turn] = len(gateway.requests) + 1
            if turn in (10, 25, 40):
                gateway.refuse_numbers.add(numbers[turn])
            await chat.chat(f"prompt {turn}")
        return chat

    chat = asyncio.run(run())
    notes = [r["state"] for r in records if r.get("state")]
    assert len(notes) == 3
    assert all(n["transient"] and not n["blamed"] for n in notes)
    assert llm.send_state and llm.consecutive_state_failures == 0
    assert llm.state_failures_total == 0
    assert OPENROUTER_STATE_KEY in chat.messages[-1]
    _, last = gateway.requests[-1]
    assert sum("reasoning_details" in m for m in last["messages"]) == 44


def test_a_transient_refusal_is_not_blamed_and_blamed_ones_count_only_in_a_row(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """A refusal whose stateful retry is answered leaves the counters as they were; blamed
    refusals (refused twice with the state, answered without) count only in a row: an answered
    call with state in between resets the count."""
    records: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, gateway.url, "openrouter/google/gemini-3.8-flash")
    llm.on_call = records.append

    async def run() -> None:
        chat = NasChat(llm)
        await chat.chat("prompt 0")
        # turn 1: refused once with state, answered on the stateful retry
        gateway.refuse_numbers.add(len(gateway.requests) + 1)
        await chat.chat("prompt 1")
        assert llm.consecutive_state_failures == 0 and llm.state_failures_total == 0
        for k in range(2 * (STATE_FAILURE_LIMIT - 1)):
            if k % 2 == 0:  # a blamed refusal: both stateful tries refused
                first = len(gateway.requests) + 1
                gateway.refuse_numbers |= {first, first + 1}
            await chat.chat(f"prompt {k + 2}")
        assert llm.send_state  # blamed refusals alternated with answered stateful calls

    asyncio.run(run())
    notes = [r["state"] for r in records if r.get("state")]
    assert notes[0]["transient"] and not notes[0]["blamed"]
    blamed = [n for n in notes if n["blamed"]]
    assert [n["failures"] for n in blamed] == [1] * (STATE_FAILURE_LIMIT - 1)
    assert [n["total"] for n in blamed] == list(range(1, STATE_FAILURE_LIMIT))
    assert llm.state_failures_total == STATE_FAILURE_LIMIT - 1


def test_an_interleaved_reply_goes_back_in_its_own_block_order(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """fairness-r4 FR4-2: Opus 5.5 answers long first turns with interleaved thinking (T x T x
    ...); LiteLLM resent all thinking blocks first and the text joined after them, and the API
    refused it ("... cannot be modified"), 3 times turned the state off for the episode. The
    blocks now go back in the order served, with their signatures (also a signed block with
    empty thinking), as the latest and as an older assistant message; the fake API refuses any
    other layout."""
    from nasbench.agents.terminus_llm import ANTHROPIC_BLOCKS_KEY

    gateway.interleave = True
    records: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, gateway.url, "anthropic/claude-opus-5-5")
    llm.on_call = records.append
    chat = asyncio.run(turns(llm, 3))
    assert not [r for r in records if r.get("state")]  # no refusal: every layout was kept
    assert len(gateway.requests) == 3
    _, third = gateway.requests[-1]
    for i, n in ((1, 1), (3, 2)):
        blocks = third["messages"][i]["content"]
        assert sent_layout(blocks) == [f"S{n}.0", "x", f"S{n}.1", "x", f"S{n}.2", "x"]
        assert blocks[0] == {"type": "thinking", "thinking": "Plan. ", "signature": f"S{n}.0"}
        assert blocks[4] == {"type": "thinking", "thinking": "", "signature": f"S{n}.2"}
        assert "".join(b["text"] for b in blocks if b["type"] == "text") == REPLY
    # The newest text block carries the cache breakpoint; thinking blocks never do.
    assert all("cache_control" not in b for b in third["messages"][3]["content"][:-1])
    assert third["messages"][3]["content"][-1]["cache_control"]["type"] == "ephemeral"
    assert chat.messages[1]["content"] == REPLY  # Terminus-2 still sees the joined text
    assert [b["type"] for b in chat.messages[1][ANTHROPIC_BLOCKS_KEY]].count("text") == 3


def test_the_usual_thinking_then_text_layout_is_sent_as_before(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """A reply of thinking blocks then text records no block order: its request is what LiteLLM
    sent before (thinking blocks first, then the text), byte for byte."""
    from nasbench.agents.terminus_llm import ANTHROPIC_BLOCKS_KEY

    llm = llm_for(tmp_path, gateway.url, "anthropic/claude-haiku-5-5")
    chat = asyncio.run(turns(llm, 2))
    assert ANTHROPIC_BLOCKS_KEY not in chat.messages[1]
    _, second = gateway.requests[-1]
    assert [b["type"] for b in second["messages"][1]["content"]] == [
        "thinking",
        "redacted_thinking",
        "text",
    ]


def test_a_refusal_naming_one_message_drops_only_its_state(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """The narrower fallback: a "cannot be modified" refusal naming messages.N drops the state
    of that message only (for the rest of the episode), retries, and counts nothing."""
    llm = llm_for(tmp_path, gateway.url, "anthropic/claude-opus-5-5")
    records: list[dict[str, Any]] = []
    llm.on_call = records.append
    gateway.interleave = True
    chat = asyncio.run(turns(llm, 2))
    # The fake API now remembers another layout for reply 1: its own resend is "modified".
    gateway.layouts["S1.0"] = ["S1.0", "x"]
    asyncio.run(chat.chat("prompt 2"))
    note = next(r["state"] for r in records if r.get("state"))
    assert note["dropped_message"] == [1] and not note["blamed"] and not note["transient"]
    assert llm.consecutive_state_failures == 0 and llm.send_state
    assert not has_state([chat.messages[1]]) and has_state([chat.messages[3]])
    _, retried = gateway.requests[-1]
    assert retried["messages"][1]["content"][0]["type"] == "text"  # no state for message 1
    assert retried["messages"][3]["content"][0]["signature"] == "S2.0"


def test_the_anthropic_route_keeps_all_thinking_like_claude_code(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """fairness-r4 FR4-3: Claude Code sends clear_thinking_20251015 keep: all on every request;
    the API default strips earlier thinking for Haiku 4.5 and Sonnet 4.5. Terminus-2 sends the
    same edit on the direct anthropic route only (LiteLLM adds the beta), also on a
    summarization call; never on OpenRouter or OpenAI."""
    from nasbench.agents.terminus_llm import KEEP_ALL_THINKING

    for model in ("anthropic/claude-haiku-4-5-20251001", "anthropic/claude-opus-5-5"):
        gateway.requests.clear()
        gateway.headers.clear()
        llm = llm_for(tmp_path, gateway.url, model)
        asyncio.run(turns(llm, 1))
        llm.summarizing = True
        asyncio.run(turns(llm, 1))
        for (_, body), headers in zip(gateway.requests, gateway.headers, strict=True):
            assert body["context_management"] == KEEP_ALL_THINKING
            assert "context-management-2025-06-27" in headers.get("anthropic-beta", "")
    for model in ("openrouter/anthropic/claude-fable-5.2", "openai/gpt-6-luna"):
        gateway.requests.clear()
        llm = llm_for(tmp_path, gateway.url, model)
        asyncio.run(turns(llm, 1))
        assert all("context_management" not in body for _, body in gateway.requests)


ALL_TURNS = {
    "gpt-6.2-astra",  # v1.1 roster additions (2026-11-17), as their GPT-6.x siblings
    "gpt-6.2-sol",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
}
NO_CONTEXT = {"gpt-5.3-codex", "gpt-5.2", "gpt-5.1", "gpt-5", "o3"}


def test_the_roster_sets_reasoning_context_on_exactly_the_models_that_take_it() -> None:
    """fairness-r4 FR4-4: all_turns keeps earlier turns' reasoning items on gpt-5.5 / 5.4 /
    5.4-mini (the default drops them) and changes nothing measurable on GPT-6.x and 5.6 (the
    default counts them); on 5.3-codex and older it is a 400."""
    from nasbench.roster import RosterError, parse, roster

    openai = {e.id: e for e in roster() if "openai" in e.routes}
    assert {m for m, e in openai.items() if e.reasoning_context == "all_turns"} == ALL_TURNS
    assert all(openai[m].reasoning_context is None for m in NO_CONTEXT)
    assert set(openai) == ALL_TURNS | NO_CONTEXT
    head = 'schema = 2\nchecked = "x"\n[[model]]\n'
    base = (
        'lab = "X"\nfamily = "f"\nreleased = "2026"\ntier = "mid"\ncontext = 1000\n'
        "max_output = 100\nprice = { input = 1.0, cache_read = 0.1, cache_write = 1.0, "
        'output = 2.0 }\nlevels = ["high"]\nstatus = "usable"\n'
    )
    good = head + 'id = "m"\nroutes = ["openai"]\neffort = "reasoning_effort"\n'
    assert parse((good + base + 'reasoning_context = "all_turns"\n').encode())
    for bad in (
        good + base + 'reasoning_context = "current_turn"\n',
        head
        + 'id = "m"\nroutes = ["openrouter"]\nprovider = ["x"]\neffort = "on_off"\n'
        + base
        + 'reasoning_context = "all_turns"\n',
    ):
        with pytest.raises(RosterError, match="reasoning_context"):
            parse(bad.encode())


@pytest.mark.parametrize("model", sorted(ALL_TURNS | NO_CONTEXT))
def test_terminus_sends_reasoning_context_only_where_the_roster_says(
    tmp_path: Path, gateway: StateGateway, model: str
) -> None:
    """The Responses body Terminus-2 sends: reasoning.context all_turns with the state on the 13
    models, never on the others, never on the one retry without state after a 400, and never
    once the state is off."""
    llm = llm_for(tmp_path, gateway.url, f"openai/{model}")
    asyncio.run(turns(llm, 2))
    for _, body in gateway.requests:
        expected = {"effort": "high", "context": "all_turns"} if model in ALL_TURNS else None
        assert body["reasoning"] == (expected or {"effort": "high"})
    # A refused stateful request: two tries with the state (and its context), then one without.
    gateway.requests.clear()
    gateway.refuse_state = True
    chat = NasChat(llm)
    chat._messages = [  # pyright: ignore[reportPrivateUsage]
        {"role": "user", "content": "p"},
        {"role": "assistant", "content": REPLY, RESPONSES_STATE_KEY: responses_events(1)[1][
            "response"]["output"]},
    ]  # fmt: skip
    asyncio.run(chat.chat("again"))
    sent = [b["reasoning"].get("context") for _, b in gateway.requests]
    want = "all_turns" if model in ALL_TURNS else None
    assert sent == [want, want, None]
    gateway.requests.clear()
    gateway.refuse_state = False
    llm.send_state = False
    asyncio.run(chat.chat("later"))
    assert all("context" not in b["reasoning"] for _, b in gateway.requests)


# --- hardening round 5 -------------------------------------------------------------------------


class Clock:
    """A virtual clock for the state probes: `advance` per turn."""

    def __init__(self) -> None:
        self.now = 1_794_679_000.0

    def __call__(self) -> float:
        return self.now


def test_the_state_comes_back_at_the_first_retry_after_the_wait(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """faults-r5 FR5-3 (faults-r5-state, DeepSeek V4.1 Flash): a 300-s window of state refusals
    turned Terminus-2's state off for the rest of the episode (turn 17), while the Gemini route
    restored it once the window ended. Now refusals on turns 5-8 turn it off, the first retry
    STATE_PROBE_FIRST_S later is answered, and that retry carries the state of every reply,
    also of those made while it was off."""
    records: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, gateway.url, "openrouter/deepseek/deepseek-v4.1-flash")
    llm.on_call = records.append
    clock = Clock()
    llm.clock = clock

    async def run() -> NasChat:
        chat = NasChat(llm)
        for turn in range(16):
            gateway.refuse_state = 5 <= turn <= 8  # the provider refuses any state
            await chat.chat(f"prompt {turn}")
            clock.now += 40.0  # a turn every 40 s
        return chat

    chat = asyncio.run(run())
    notes = [(i, r["state"]) for i, r in enumerate(records) if r.get("state")]
    blamed = [n for _, n in notes if n["blamed"]]
    assert len(blamed) == STATE_FAILURE_LIMIT and blamed[-1]["disabled"]  # turns 5, 6, 7
    probes = [(i, n) for i, n in notes if n.get("probe")]
    (at, probe), *_ = probes
    assert probe["reenabled"] and probe["off_s"] == STATE_PROBE_FIRST_S
    assert len(probes) == 1 and llm.send_state and llm.state_reenables == 1
    # The retry: turn 7 + 120 s / 40 s per turn = turn 10, with every earlier reply's state.
    assert at == 10
    probe_body = next(b for _, b in reversed(gateway.requests) if b["messages"][-1]["content"]
                      == "prompt 10")  # fmt: skip
    assistants = [m for m in probe_body["messages"] if m["role"] == "assistant"]
    assert len(assistants) == 10 and all("reasoning_details" in m for m in assistants)
    # turns 8 and 9 (state off) sent none; every turn after the retry sends it again
    for turn in (8, 9):
        body = next(
            b for _, b in gateway.requests if b["messages"][-1]["content"] == f"prompt {turn}"
        )
        assert "reasoning_details" not in json.dumps(body)
    _, last = gateway.requests[-1]
    assert sum("reasoning_details" in m for m in last["messages"]) == 15
    assert OPENROUTER_STATE_KEY in chat.messages[-1]


def test_a_permanent_refusal_is_retried_only_on_the_backoff_schedule(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """faults-r5 FR5-3: a provider that never takes the state costs one extra 400 per retry, at
    2, then 4, 8, ... min after the state went off (capped at STATE_PROBE_MAX_S)."""
    records: list[dict[str, Any]] = []
    llm = llm_for(tmp_path, gateway.url, "openrouter/deepseek/deepseek-v4.1-flash")
    llm.on_call = records.append
    clock = Clock()
    llm.clock = clock
    gateway.refuse_state = True
    step = 30.0
    asked: list[float] = []

    async def run() -> None:
        chat = NasChat(llm)
        for turn in range(int(4 * 3600 / step)):  # a 4-h episode, a call every 30 s
            asked.append(clock.now)
            await chat.chat(f"prompt {turn}")
            clock.now += step

    asyncio.run(run())
    notes = [(i, r["state"]) for i, r in enumerate(records) if r.get("state")]
    disabled_at = next(i for i, n in notes if n.get("disabled"))
    probes = [(i, n) for i, n in notes if n.get("probe")]
    assert all(not n["reenabled"] and n["disabled"] for _, n in probes)
    off = asked[disabled_at]
    waits = [asked[i] - off for i, _ in probes]
    expected, due = [], 0.0
    for k in range(len(waits)):
        due += min(2**k * STATE_PROBE_FIRST_S, STATE_PROBE_MAX_S)
        expected.append(due)
    # each retry is the first call at or after its due time (calls every 30 s)
    assert all(e <= w < e + step for w, e in zip(waits, expected, strict=True))
    assert len(probes) == 7  # 2, 6, 14, 30, 62, 122, 182 min (+242 is past 4 h)
    assert [n["next_probe_s"] for _, n in probes][:6] == [240, 480, 960, 1920, 3600, 3600]
    # each retry costs one refused request: no second stateful try
    stateful = [b for _, b in gateway.requests if "reasoning_details" in json.dumps(b)]
    assert len(stateful) == 2 * STATE_FAILURE_LIMIT + len(probes)
    assert not llm.send_state


def test_responses_items_are_kept_while_the_state_is_off(
    tmp_path: Path, gateway: StateGateway
) -> None:
    """faults-r5 FR5-3 on the Responses route: while the state is off the encrypted items are
    still asked for (`include`) and kept, the requests carry none and no `reasoning.context`,
    and the retry sends them all with the context."""
    llm = llm_for(tmp_path, gateway.url, "openai/gpt-5.5")
    clock = Clock()
    llm.clock = clock

    async def run() -> NasChat:
        chat = NasChat(llm)
        for turn in range(8):
            gateway.refuse_state = 1 <= turn <= 3
            await chat.chat(f"prompt {turn}")
            clock.now += 60.0
        return chat

    chat = asyncio.run(run())
    bodies = [b for _, b in gateway.requests]
    off = [b for b in bodies if b["input"][-1]["content"] == "prompt 4"]
    assert off and all(b["include"] == ["reasoning.encrypted_content"] for b in off)
    assert all("context" not in b["reasoning"] for b in off)
    assert not any(i.get("type") == "reasoning" for i in off[-1]["input"])
    (probe,) = [b for b in bodies if b["input"][-1]["content"] == "prompt 5"]
    assert probe["reasoning"]["context"] == "all_turns"
    assert sum(i.get("type") == "reasoning" for i in probe["input"]) == 5
    assert llm.send_state and RESPONSES_STATE_KEY in chat.messages[-1]


def test_the_anthropic_thinking_request_is_recorded_per_cell() -> None:
    """fairness-r5 FR5-4: Terminus-2's Anthropic thinking request (adaptive, API-default display,
    its output cap, LiteLLM's context-management beta) differs from Claude Code's (display
    "updates", max_tokens 128000, its betas) with no measured effect: recorded per cell with the
    measurement, not equalized."""
    from nasbench.agents.adaptations import cell_adaptations

    opus = cell_adaptations("terminus-2", "anthropic", "claude-opus-5-5", "high", 230_000)
    text = opus["thinking_request"]
    assert text.startswith("thinking {type: adaptive} (API-default display), max_tokens 32,768")
    assert 'display: "updates"' in text and "x0.95 [0.81, 1.10]" in text
    haiku45 = cell_adaptations("terminus-2", "anthropic", "claude-haiku-4-5-20251001", "high",
                               230_000)  # fmt: skip
    assert "budget_tokens: 16,384" in haiku45["thinking_request"]
    fable = cell_adaptations("terminus-2", "openrouter", "anthropic/claude-fable-5.2", "high",
                             230_000)  # fmt: skip
    # fairness-r6 FR6-10: what OpenRouter sends Anthropic for these cells (debug echo)
    assert fable["thinking_request"].startswith(
        "OpenRouter sends thinking {type: adaptive, display: summarized}, output_config effort high"
    )
    assert fable["thinking_kept"].startswith("the API default keeps earlier thinking")
