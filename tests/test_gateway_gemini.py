"""The Gemini route: Gemini generateContent <-> OpenRouter chat translation, thought signatures
round-tripping through Gemini CLI's history, early headers and keepalives (notes/pilot_gpu.md
9.3.1 and 9.3.2)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from nasbench.gateway.gemini import (
    SIGNATURE_PREFIX,
    GeminiStream,
    SignaturePayload,
    ThoughtSigner,
    normalize_schema,
    to_chat,
)
from nasbench.gateway.policy import PolicyViolation
from nasbench.gateway.relay import upstream_headers

from .test_gateway_app import GEM_KEY, OAI_KEY, SSE, gateway, respond, wait_for_logs

SIGNER = ThoughtSigner.from_upstream_key("sk-or-real")  # the gateway fixture's OpenRouter key
ENCRYPTED = {
    "type": "reasoning.encrypted",
    "data": "AY89a19M+dnuIKoKzWbw74p602pw" * 40,
    "format": "google-gemini-v1",
    "id": "call_3137203391207983058",
    "index": 0,
}
SUMMARY = "**Developing Strategy**\n\nI'm exploring parallel command execution."


def chunk(delta: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "id": "gen-1",
        "model": "google/gemini-4-carbon",
        "provider": "Google",
        "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, **extra}],
    }


# A tool-call turn as OpenRouter streams it for Gemini 4 Carbon (shape recorded 2026-11-13,
# scratch/reviewfix/or_reasoning_probe.py): summary, encrypted signature, two parallel calls.
TOOL_TURN: list[dict[str, Any]] = [
    chunk(
        {
            "reasoning": SUMMARY[:20],
            "reasoning_details": [
                {
                    "type": "reasoning.text",
                    "text": SUMMARY[:20],
                    "format": "google-gemini-v1",
                    "index": 0,
                }
            ],
        }
    ),
    chunk(
        {
            "reasoning_details": [
                {
                    "type": "reasoning.text",
                    "text": SUMMARY[20:],
                    "format": "google-gemini-v1",
                    "index": 0,
                }
            ]
        }
    ),
    chunk({"reasoning_details": [ENCRYPTED]}),
    chunk(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_3137203391207983058",
                    "type": "function",
                    "function": {"name": "run_shell_command", "arguments": ""},
                }
            ]
        }
    ),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"command":"wc -l a"}'}}]}),
    chunk(
        {
            "tool_calls": [
                {
                    "index": 1,
                    "id": "call_3137203391207983595",
                    "type": "function",
                    "function": {"name": "run_shell_command", "arguments": '{"command":"wc -l b"}'},
                }
            ]
        }
    ),
    chunk({}, finish_reason="tool_calls", native_finish_reason="STOP"),
    {
        **chunk({}, finish_reason="tool_calls", native_finish_reason="STOP"),
        "usage": {
            "prompt_tokens": 112,
            "completion_tokens": 346,
            "cost": 0.003684,
            "prompt_tokens_details": {"cached_tokens": 64},
            "completion_tokens_details": {"reasoning_tokens": 290},
        },
    },
]


def streamed(chunks: list[dict[str, Any]], include_thoughts: bool = True) -> tuple[list[Any], Any]:
    stream = GeminiStream(SIGNER, "gemini-4-carbon", include_thoughts)
    events = [event for c in chunks for event in stream.feed(c)]
    return events, stream.finish()


def cli_history(final: dict[str, Any]) -> dict[str, Any]:
    """What Gemini CLI 0.68.0 keeps of a model response: non-thought parts, function-call ids
    prefixed `<name>__` (processStreamResponse), the thought signature kept on its part."""
    parts = []
    for part in final["candidates"][0]["content"]["parts"]:
        if part.get("thought"):
            continue
        part = json.loads(json.dumps(part))
        call = part.get("functionCall")
        if call and call.get("id"):
            call["id"] = f"{call['name']}__{call['id']}"
        parts.append(part)
    return {"role": "model", "parts": parts}


# --- thought signatures ------------------------------------------------------------------------


def test_signature_round_trip_and_rejection() -> None:
    payload = SignaturePayload([ENCRYPTED], ["call_1", "call_2"])
    signature = SIGNER.encode(payload)
    assert signature.startswith(SIGNATURE_PREFIX)
    assert len(signature) < len(json.dumps(ENCRYPTED))  # compressed
    assert SIGNER.decode(signature) == payload
    body, _, mac = signature.rpartition(".")
    assert SIGNER.decode(body[:-1] + ("A" if body[-1] != "A" else "B") + "." + mac) is None
    assert ThoughtSigner.from_upstream_key("another key").decode(signature) is None
    for foreign in ("skip_thought_signature_validator", "", None, 7, SIGNATURE_PREFIX + "x.y"):
        assert SIGNER.decode(foreign) is None


# --- request translation -----------------------------------------------------------------------


def test_request_translation() -> None:
    body = {
        "systemInstruction": {"parts": [{"text": "You are a CLI."}, {"text": "Be brief."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "list files"}]},
            {
                "role": "model",
                "parts": [
                    {"text": "thinking...", "thought": True},
                    {"text": "Listing."},
                    {"functionCall": {"name": "ls", "args": {"dir": "/"}}},
                    {"functionCall": {"name": "ls", "args": {"dir": "/tmp"}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "ls", "response": {"output": "a b"}}},
                    {"functionResponse": {"name": "ls", "response": {"output": "c"}}},
                    {"text": "and now?"},
                    {"inlineData": {"mimeType": "image/png", "data": "iVBORw0K"}},
                ],
            },
        ],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "ls",
                        "description": "list",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {"dir": {"type": "STRING"}},
                            "propertyOrdering": ["dir"],
                        },
                    },
                    {"name": "noop"},
                ]
            }
        ],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["ls"]}},
        "generationConfig": {
            "temperature": 0.5,
            "maxOutputTokens": 999,
            "topK": 40,
            "thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True},
            "responseModalities": ["TEXT"],
        },
        "safetySettings": [{"category": "x", "threshold": "y"}],
    }
    request = to_chat(body, "gemini-4-carbon", SIGNER)
    chat = request.body
    assert chat["model"] == "google/gemini-4-carbon" and chat["stream"] is True
    assert chat["stream_options"] == {"include_usage": True}
    assert request.include_thoughts
    roles = [m["role"] for m in chat["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user"]
    assert chat["messages"][0]["content"] == "You are a CLI.\nBe brief."
    assistant = chat["messages"][2]
    assert assistant["content"] == "Listing." and "reasoning_details" not in assistant
    ids = [c["id"] for c in assistant["tool_calls"]]
    assert ids == ["call_1_0", "call_1_1"]  # no ids from the client: unique, stable per position
    assert json.loads(assistant["tool_calls"][1]["function"]["arguments"]) == {"dir": "/tmp"}
    assert [m["tool_call_id"] for m in chat["messages"][3:5]] == ids
    assert json.loads(chat["messages"][3]["content"]) == {"output": "a b"}
    assert chat["messages"][5]["content"] == [
        {"type": "text", "text": "and now?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}},
    ]
    ls, noop = chat["tools"]
    assert ls["function"]["parameters"] == {
        "type": "object",
        "properties": {"dir": {"type": "string"}},
    }
    assert noop["function"]["parameters"] == {"type": "object", "properties": {}}
    assert chat["tool_choice"] == {"type": "function", "function": {"name": "ls"}}
    assert (chat["temperature"], chat["max_tokens"], chat["top_k"]) == (0.5, 999, 40)
    assert "generationConfig fields not forwarded: ['responseModalities']" in request.notes
    assert "safetySettings not forwarded" in request.notes


def test_json_mode_tool_modes_and_candidate_count() -> None:
    schema = {"type": "OBJECT", "properties": {"next": {"type": "STRING", "enum": ["user"]}}}
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": "who?"}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": schema},
        "tools": [
            {"functionDeclarations": [{"name": "f", "parametersJsonSchema": {"type": "object"}}]}
        ],
        "toolConfig": {"functionCallingConfig": {"mode": "NONE"}},
    }
    chat = to_chat(body, "google/gemini-3.8-flash", SIGNER).body
    assert chat["model"] == "google/gemini-3.8-flash"
    assert chat["response_format"]["json_schema"]["schema"] == normalize_schema(schema)
    assert (
        chat["response_format"]["json_schema"]["schema"]["properties"]["next"]["type"] == "string"
    )
    assert chat["tool_choice"] == "none"
    body["generationConfig"] = {"responseMimeType": "application/json", "candidateCount": 2}
    with pytest.raises(PolicyViolation):
        to_chat(body, "gemini-3.8-flash", SIGNER)
    body["generationConfig"] = {"responseMimeType": "application/json"}
    assert to_chat(body, "gemini-3.8-flash", SIGNER).body["response_format"] == {
        "type": "json_object"
    }


# --- response translation and the round trip ---------------------------------------------------


def test_stream_translation_and_signature_round_trip() -> None:
    """The fix for 9.3.1: a tool-call turn's encrypted reasoning reaches OpenRouter again on the
    next request, attached to the same tool-call ids, after passing through Gemini CLI's history.
    Thought summaries are streamed as `thought` parts but never sent back."""
    events, final = streamed(TOOL_TURN)
    assert [e["candidates"][0]["content"]["parts"] for e in events] == [
        [{"text": SUMMARY[:20], "thought": True}],
        [{"text": SUMMARY[20:], "thought": True}],
    ]
    candidate = final["candidates"][0]
    assert candidate["finishReason"] == "STOP"
    parts = candidate["content"]["parts"]
    assert [p["functionCall"] for p in parts] == [
        {
            "name": "run_shell_command",
            "args": {"command": "wc -l a"},
            "id": "call_3137203391207983058",
        },
        {
            "name": "run_shell_command",
            "args": {"command": "wc -l b"},
            "id": "call_3137203391207983595",
        },
    ]
    assert "thoughtSignature" in parts[0] and "thoughtSignature" not in parts[1]
    assert final["usageMetadata"] == {
        "promptTokenCount": 112,
        "candidatesTokenCount": 56,
        "totalTokenCount": 458,
        "thoughtsTokenCount": 290,
        "cachedContentTokenCount": 64,
    }
    assert final["responseId"] == "gen-1" and final["modelVersion"] == "gemini-4-carbon"

    history = cli_history(final)
    results = {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "id": f"run_shell_command__{c}",
                    "name": "run_shell_command",
                    "response": {"output": o},
                }
            }
            for c, o in (("call_3137203391207983058", "3 a"), ("call_3137203391207983595", "5 b"))
        ],
    }
    body = {"contents": [{"role": "user", "parts": [{"text": "count"}]}, history, results]}
    request = to_chat(body, "gemini-4-carbon", SIGNER)
    assistant = request.body["messages"][1]
    assert assistant["reasoning_details"] == [ENCRYPTED]  # exactly what OpenRouter sent
    ids = [c["id"] for c in assistant["tool_calls"]]
    assert ids == ["call_3137203391207983058", "call_3137203391207983595"]
    assert [m["tool_call_id"] for m in request.body["messages"][2:]] == ids
    assert "thought signatures restored: 1" in request.notes


def test_foreign_signatures_and_order_based_pairing() -> None:
    """Gemini CLI's synthetic signature is dropped (noted); calls without ids pair with their
    results by name, then order; a text-only turn keeps its signature on its single text part."""
    _, final = streamed(
        [
            chunk({"content": "Done."}),
            chunk({"reasoning_details": [ENCRYPTED]}),
            chunk({}, finish_reason="stop", native_finish_reason="STOP"),
        ],
        include_thoughts=False,
    )
    (part,) = final["candidates"][0]["content"]["parts"]
    assert part["text"] == "Done." and part["thoughtSignature"].startswith(SIGNATURE_PREFIX)
    body = {
        "contents": [
            {"role": "user", "parts": [{"text": "go"}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"name": "a", "args": {}},
                        "thoughtSignature": "skip_thought_signature_validator",
                    },
                    {"functionCall": {"name": "b", "args": {}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "b", "response": {}}},
                    {"functionResponse": {"name": "a", "response": {}}},
                ],
            },
            {"role": "model", "parts": [part]},
            {"role": "user", "parts": [{"text": "next"}]},
        ]
    }
    request = to_chat(body, "gemini-4-carbon", SIGNER)
    messages = request.body["messages"]
    assert [c["id"] for c in messages[1]["tool_calls"]] == ["call_1_0", "call_1_1"]
    assert [m["tool_call_id"] for m in messages[2:4]] == ["call_1_1", "call_1_0"]
    assert messages[4] == {
        "role": "assistant",
        "content": "Done.",
        "reasoning_details": [ENCRYPTED],
    }
    assert "thought signatures not issued here dropped: 1" in request.notes


def test_malformed_arguments_and_upstream_errors() -> None:
    _, final = streamed(
        [
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "c", "function": {"name": "f", "arguments": "{oops"}}
                    ]
                }
            ),
            chunk({}, finish_reason="tool_calls"),
        ]
    )
    assert final["candidates"][0]["finishReason"] == "MALFORMED_FUNCTION_CALL"
    assert final["candidates"][0]["content"]["parts"] == []
    stream = GeminiStream(SIGNER, "gemini-4-carbon", False)
    stream.feed({"error": {"code": 502, "message": "Google: upstream 502"}})
    assert stream.error_body() == {
        "error": {
            "code": 502,
            "message": "nasbench gateway: upstream error: Google: upstream 502",
            "status": "UNAVAILABLE",
        }
    }


# --- through the gateway -----------------------------------------------------------------------


def sse_body(chunks: list[dict[str, Any]], done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    return "".join(lines + (["data: [DONE]\n\n"] if done else [])).encode()


def gemini_events(raw: bytes) -> list[dict[str, Any]]:
    """Parse a response the way the Google GenAI SDK 1.x in Gemini CLI 0.68.0 does: events must
    match /^\\s*data: (.*)(\\n\\n|\\r\\r|\\r\\n\\r\\n)/ from the start of the buffer."""
    import re

    pattern = re.compile(r"^\s*data: (.*?)(?:\n\n|\r\r|\r\n\r\n)")
    buffer, events = raw.decode(), []
    while match := pattern.match(buffer):
        events.append(json.loads(match.group(1)))
        buffer = buffer[match.end() :]
    assert buffer.strip() == "", f"the SDK would stall on {buffer[:80]!r}"
    return events


URL = "/gemini/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse&api_base=x"
BODY = {
    "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
    "generationConfig": {"thinkingConfig": {"thinkingLevel": "LOW", "includeThoughts": True}},
}


async def test_gemini_route_translates_and_pins() -> None:
    sent: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer sk-or-real"
        sent.append(json.loads(await request.aread()))
        content = sse_body(TOOL_TURN)
        return respond(200, content=content, content_type=SSE, x_generation_id="gen-1")

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + URL, headers={"x-goog-api-key": GEM_KEY}, json=BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200 and resp.headers["content-type"].startswith(SSE)
    events = gemini_events(resp.content)
    assert len(events) == 3 and events[-1]["usageMetadata"]["thoughtsTokenCount"] == 290
    (body,) = sent
    assert body["model"] == "google/gemini-3.8-flash"
    assert body["reasoning"] == {"effort": "high"}  # the key's effort, not the client's LOW
    assert body["provider"] == {
        "order": ["google-vertex", "google-ai-studio"],
        "allow_fallbacks": False,
    }
    assert rec["route"] == "gemini" and rec["episode"] == "ep-gemini" and rec["status"] == 200
    assert rec["tokens"]["input"] == 112 and rec["tokens"]["reasoning"] == 290
    assert rec["cost_usd"] == 0.003684 and rec["cost_source"] == "provider"
    assert rec["served_by"] == "Google" and rec["stop_reason"] == "STOP"
    assert rec["upstream_request_id"] == "gen-1" and rec["error"] is None
    assert "removed query parameter 'api_base'" in rec["rewrites"]
    assert "openrouter: reasoning: None -> {'effort': 'high'}" in rec["rewrites"]


async def test_gemini_headers_go_out_at_once_with_keepalives_until_the_first_token() -> None:
    """9.3.2: OpenRouter may hold its headers until the first token (minutes for a long thought);
    Gemini CLI gives up after 60 s without headers. The gateway answers 200 after the grace period
    and sends whitespace keepalives, which the GenAI SDK's parser skips."""
    release = asyncio.Event()

    async def late_upstream(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return respond(200, content=sse_body(TOOL_TURN), content_type=SSE)

    async with gateway(late_upstream, gemini_timing=(0.05, 0.05)) as gw, httpx.AsyncClient() as c:
        headers = {"x-goog-api-key": GEM_KEY}
        async with c.stream("POST", gw.url + URL, headers=headers, json=BODY) as resp:
            assert resp.status_code == 200  # before the upstream answered at all
            raw = b""
            async for piece in resp.aiter_raw():
                raw += piece
                if raw.count(b"\n") >= 3 and not release.is_set():
                    release.set()
        await wait_for_logs(gw, 1)
    assert raw.startswith(b"\n\n\n")
    assert len(gemini_events(raw)) == 3


async def test_gemini_upstream_errors_before_and_after_the_headers() -> None:
    async def refused(request: httpx.Request) -> httpx.Response:
        return respond(429, {"error": {"message": "rate limited", "code": 429}})

    async with gateway(refused) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + URL, headers={"x-goog-api-key": GEM_KEY}, json=BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 429  # a real HTTP error: Gemini CLI backs off and retries
    assert resp.json()["error"]["status"] == "RESOURCE_EXHAUSTED"
    assert rec["status"] == 429 and "rate limited" in rec["error"]

    async def fails_mid_stream(request: httpx.Request) -> httpx.Response:
        content = sse_body(
            [chunk({"content": "x"}), {"error": {"code": 502, "message": "Google 502"}}]
        )
        return respond(200, content=content, content_type=SSE)

    async with gateway(fails_mid_stream) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + URL, headers={"x-goog-api-key": GEM_KEY}, json=BODY)
        (rec,) = await wait_for_logs(gw, 1)
    # Google's in-stream error: a bare JSON chunk the SDK raises as ApiError(502).
    assert resp.status_code == 200
    error = json.loads(resp.content.decode().strip())
    assert error["error"]["code"] == 502 and "Google 502" in error["error"]["message"]
    assert rec["status"] == 200 and "Google 502" in rec["error"]


async def test_gemini_unary_count_tokens_and_rejections() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, content=sse_body(TOOL_TURN), content_type=SSE)

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        base = gw.url + "/gemini/v1beta/models/"
        auth = {"x-goog-api-key": GEM_KEY}
        unary = await c.post(base + "gemini-3.8-flash:generateContent", headers=auth, json=BODY)
        assert unary.status_code == 200
        assert unary.json()["candidates"][0]["content"]["parts"][0]["functionCall"]["name"]
        array = await c.post(
            base + "gemini-3.8-flash:streamGenerateContent", headers=auth, json=BODY
        )
        assert isinstance(array.json(), list) and len(array.json()) == 1
        contents = {"contents": BODY["contents"]}
        count = await c.post(base + "gemini-3.8-flash:countTokens", headers=auth, json=contents)
        assert count.status_code == 200 and count.json()["totalTokens"] > 0
        search = {**BODY, "tools": [{"googleSearch": {}}]}
        bad_tool = await c.post(
            base + "gemini-3.8-flash:generateContent", headers=auth, json=search
        )
        assert bad_tool.status_code == 400
        assert bad_tool.json()["error"]["status"] == "INVALID_ARGUMENT"
        other = await c.post(base + "gemini-4-carbon:generateContent", headers=auth, json={})
        assert other.status_code == 400
        wrong = await c.post(
            base + "gemini-3.8-flash:generateContent", headers={"x-goog-api-key": OAI_KEY}, json={}
        )
        assert wrong.status_code == 403
        records = await wait_for_logs(gw, 6)
    assert len(gw.upstream.requests) == 2  # countTokens and the rejections never went upstream
    kinds = [(r["kind"], r["status"]) for r in records]
    assert ("other", 200) in kinds  # countTokens: not an LLM call


async def test_cut_gemini_call_takes_the_billed_generation() -> None:
    """Gemini CLI interrupted mid-answer (deadline): the record gets OpenRouter's billing record of
    the generation, as on the other OpenRouter routes."""
    closed = asyncio.Event()
    generation = {
        "id": "gen-1",
        "total_cost": 0.05,
        "native_tokens_prompt": 900,
        "native_tokens_completion": 40,
    }

    async def stream_forever() -> AsyncIterator[bytes]:
        try:
            yield sse_body(
                [
                    chunk(
                        {
                            "reasoning_details": [
                                {"type": "reasoning.text", "text": "hm", "index": 0}
                            ]
                        }
                    )
                ],
                done=False,
            )
            while True:
                await asyncio.sleep(0.05)
                yield b": OPENROUTER PROCESSING\n\n"
        finally:
            closed.set()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generation":
            return respond(200, {"data": generation})
        return httpx.Response(200, headers={"content-type": SSE}, content=stream_forever())

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        headers = {"x-goog-api-key": GEM_KEY}
        async with c.stream("POST", gw.url + URL, headers=headers, json=BODY) as resp:
            await anext(resp.aiter_raw())
        await asyncio.wait_for(closed.wait(), 5)
        (rec,) = await wait_for_logs(gw, 1)
    assert "client disconnected" in rec["error"]
    assert rec["usage_source"] == "openrouter_generation" and rec["cost_usd"] == 0.05


async def test_cut_gemini_call_without_billing_record_is_priced_at_list() -> None:
    """No billing record (the generation runs past the look-ups): the estimate is priced at the
    model's list price, though the record carries the Gemini API id, not the OpenRouter slug."""
    closed = asyncio.Event()

    async def stream_forever() -> AsyncIterator[bytes]:
        try:
            thought = {"reasoning_details": [{"type": "reasoning.text", "text": "hm", "index": 0}]}
            yield sse_body([chunk(thought), chunk({"content": "x" * 400})], done=False)
            while True:
                await asyncio.sleep(0.05)
                yield b": OPENROUTER PROCESSING\n\n"
        finally:
            closed.set()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generation":
            return respond(404, {"error": {"message": "not found"}})
        return httpx.Response(200, headers={"content-type": SSE}, content=stream_forever())

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        headers = {"x-goog-api-key": GEM_KEY}
        async with c.stream("POST", gw.url + URL, headers=headers, json=BODY) as resp:
            await anext(resp.aiter_raw())
        await asyncio.wait_for(closed.wait(), 5)
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["usage_source"] == "estimated" and rec["tokens"]["output"] >= 100
    assert rec["cost_source"] == "list" and rec["cost_usd"] > 0


def test_upstream_headers_helper_is_what_the_route_sends() -> None:
    headers = upstream_headers(
        [("content-type", "application/json")], {"authorization": "Bearer k"}
    )
    assert headers == {
        "content-type": "application/json",
        "accept-encoding": "identity",
        "authorization": "Bearer k",
    }


def signed_history_body() -> dict[str, Any]:
    """A Gemini CLI request whose history carries one of our thought signatures (turn 1's tool
    calls and their results), so the translation restores reasoning_details."""
    _, final = streamed(TOOL_TURN)
    history = cli_history(final)
    results = {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "id": f"run_shell_command__{c}",
                    "name": "run_shell_command",
                    "response": {"output": "1"},
                }
            }
            for c in ("call_3137203391207983058", "call_3137203391207983595")
        ],
    }
    return {"contents": [{"role": "user", "parts": [{"text": "count"}]}, history, results]}


async def test_a_refused_restored_state_is_resent_once_without_it() -> None:
    """faults-r4 FR4-1: OpenRouter answered requests carrying reasoning_details with 400
    "Corrupted thought signature"; Gemini CLI does not retry a 400: it exited (144) and was
    resumed 30 s later, ten times in five minutes. The route now resends such a request once
    without the restored state before anything went to the client, and logs it."""
    sent: list[dict[str, Any]] = []

    async def refuses_state(request: httpx.Request) -> httpx.Response:
        body = json.loads(await request.aread())
        sent.append(body)
        if any("reasoning_details" in m for m in body["messages"]):
            return respond(400, {"error": {"message": "Corrupted thought signature", "code": 400}})
        return respond(200, content=sse_body(TOOL_TURN), content_type=SSE)

    async with gateway(refuses_state) as gw, httpx.AsyncClient() as c:
        headers = {"x-goog-api-key": GEM_KEY}
        resp = await c.post(gw.url + URL, headers=headers, json=signed_history_body())
        first = await c.post(gw.url + URL, headers=headers, json=BODY)  # no state: no resend
        recs = await wait_for_logs(gw, 2)
    assert resp.status_code == 200
    final = gemini_events(resp.content)[-1]["candidates"][0]["content"]["parts"]
    assert final[0]["functionCall"]["name"] == "run_shell_command"
    assert first.status_code == 200
    assert len(sent) == 3
    assert "reasoning_details" in sent[0]["messages"][1]
    assert "reasoning_details" not in sent[1]["messages"][1]
    assert sent[1]["messages"][1]["tool_calls"] == sent[0]["messages"][1]["tool_calls"]
    rec = next(r for r in recs if any("state: refused" in w for w in r["rewrites"]))
    assert rec["status"] == 200 and rec["error"] is None
    assert any("Corrupted thought signature" in w for w in rec["rewrites"])
    other = next(r for r in recs if r is not rec)
    assert not any("state: refused" in w for w in other["rewrites"])


async def test_a_refusal_of_the_stateless_resend_reaches_the_client() -> None:
    """A 400 both ways (the request itself is bad) goes to the client as before, once resent."""
    sent: list[int] = []

    async def refuses_all(request: httpx.Request) -> httpx.Response:
        sent.append(1)
        return respond(400, {"error": {"message": "bad request", "code": 400}})

    async with gateway(refuses_all) as gw, httpx.AsyncClient() as c:
        headers = {"x-goog-api-key": GEM_KEY}
        resp = await c.post(gw.url + URL, headers=headers, json=signed_history_body())
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 400 and len(sent) == 2
    assert rec["status"] == 400 and "bad request" in rec["error"]
