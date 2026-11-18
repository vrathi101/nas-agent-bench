"""Usage of responses cut before their final usage event (client disconnect at a deadline):
OpenRouter's billing record looked up by generation id, else an estimate flagged as such; and the
gateway summary's abnormal finish reasons (notes/pilot_mock.md, issues 2 and 3)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from nasbench.gateway.logs import abnormal_stop, summarize
from nasbench.gateway.pricing import Usage
from nasbench.gateway.usage import (
    UsageTap,
    estimate_cut_usage,
    openrouter_generation_usage,
    prompt_chars,
    streamed_text_chars,
)

from .test_gateway_app import (
    ANT_BODY,
    ANT_HEADERS,
    MESSAGE_START,
    OAI_KEY,
    SSE,
    gateway,
    key_store,
    record,
    respond,
    sse,
    wait_for_logs,
)

OR_KEY = "nbk_" + "f" * 32
GENERATION = {  # GET /api/v1/generation `data` (fields as OpenRouter returns them)
    "id": "gen-cut",
    "total_cost": 0.140268,
    "tokens_prompt": 68000,
    "tokens_completion": 240,
    "native_tokens_prompt": 68919,
    "native_tokens_completion": 243,
    "native_tokens_reasoning": 0,
    "native_tokens_cached": 0,
    "native_finish_reason": None,
    "provider_name": "Google",
}


def store_with_openrouter() -> Any:
    store = key_store()
    store.add(OR_KEY, record("openrouter", "google/gemini-4-carbon"))
    return store


def chat_chunk(text: str) -> bytes:
    event = {"id": "gen-cut", "choices": [{"delta": {"content": text}}]}
    return f"data: {json.dumps(event)}\n\n".encode()


async def cut_stream(first: list[bytes], closed: asyncio.Event) -> AsyncIterator[bytes]:
    """`first`, then pings until the gateway stops reading (the client went away)."""
    try:
        for chunk in first:
            yield chunk
        while True:
            await asyncio.sleep(0.05)
            yield b": ping\n\n"
    finally:
        closed.set()


async def read_then_disconnect(url: str, headers: dict[str, str], body: dict[str, Any]) -> None:
    async with (
        httpx.AsyncClient() as client,
        client.stream("POST", url, headers=headers, json=body) as resp,
    ):
        assert resp.status_code == 200
        await anext(resp.aiter_raw())


async def test_cut_openrouter_call_takes_the_billed_generation() -> None:
    closed = asyncio.Event()
    lookups: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generation":
            lookups.append(request.url.params["id"])
            assert request.headers["authorization"] == "Bearer sk-or-real"
            if len(lookups) == 1:  # not published yet
                return respond(404, {"error": {"message": "not found"}})
            return respond(200, {"data": GENERATION})
        content = cut_stream([chat_chunk("Hello"), chat_chunk(" wor")], closed)
        return httpx.Response(
            200, headers={"content-type": SSE, "x-generation-id": "gen-cut"}, content=content
        )

    async with gateway(handler, store=store_with_openrouter()) as gw:
        body = {"model": "google/gemini-4-carbon", "stream": True, "messages": []}
        url = gw.url + "/openrouter/api/v1/chat/completions"
        await read_then_disconnect(url, {"authorization": f"Bearer {OR_KEY}"}, body)
        await asyncio.wait_for(closed.wait(), 5)
        (rec,) = await wait_for_logs(gw, 1)
    assert lookups == ["gen-cut", "gen-cut"]
    assert "client disconnected" in rec["error"]
    assert rec["usage_source"] == "openrouter_generation"
    assert rec["tokens"]["input"] == 68919 and rec["tokens"]["output"] == 243
    assert rec["cost_usd"] == 0.140268 and rec["cost_source"] == "provider"
    assert summarize([rec])["usage_sources"] == {"openrouter_generation": 1}


async def test_cut_openrouter_call_without_billing_record_is_estimated() -> None:
    closed = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generation":
            return respond(404, {"error": {"message": "not found"}})
        content = cut_stream([chat_chunk("x" * 400)], closed)
        return httpx.Response(200, headers={"content-type": SSE}, content=content)

    async with gateway(handler, store=store_with_openrouter()) as gw:
        prompt = "p" * 4000
        body = {
            "model": "google/gemini-4-carbon",
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
        url = gw.url + "/openrouter/api/v1/chat/completions"
        await read_then_disconnect(url, {"authorization": f"Bearer {OR_KEY}"}, body)
        await asyncio.wait_for(closed.wait(), 5)
        (rec,) = await wait_for_logs(gw, 1)
    # The generation id came from the stream (no header); the lookup failed, so: an estimate.
    assert rec["usage_source"] == "estimated" and rec["cost_source"] == "list"
    assert rec["tokens"]["input"] == 1000 and rec["tokens"]["output"] == 100
    totals = summarize([rec])
    assert totals["estimated_cost_usd"] == totals["cost_usd"] > 0


async def test_billing_lookup_does_not_hold_a_broken_stream() -> None:
    """The upstream stream breaks while the client still reads: the client sees the end at once
    (it would otherwise wait out every look-up, about a minute in production); the billed usage
    is looked up after that and logged. The record's latency is the call's, not the call's plus
    the look-up's (lost time is counted from it)."""
    client_done = asyncio.Event()
    lookup_delay_s = 0.5

    async def broken() -> AsyncIterator[bytes]:
        yield chat_chunk("Hello")
        raise httpx.RemoteProtocolError("peer closed connection")

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generation":
            await client_done.wait()  # published only once the client has seen the end
            return respond(200, {"data": GENERATION})
        return httpx.Response(200, headers={"content-type": SSE}, content=broken())

    async def read_to_end(client: httpx.AsyncClient, url: str, body: dict[str, Any]) -> None:
        headers = {"authorization": f"Bearer {OR_KEY}"}
        with contextlib.suppress(httpx.HTTPError):  # the relay ends the broken response
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                async for _ in resp.aiter_raw():
                    pass

    async with (
        gateway(handler, store=store_with_openrouter()) as gw,
        httpx.AsyncClient() as client,
    ):
        body = {"model": "google/gemini-4-carbon", "stream": True, "messages": []}
        url = gw.url + "/openrouter/api/v1/chat/completions"
        started = time.perf_counter()
        await asyncio.wait_for(read_to_end(client, url, body), 5)
        call_s = time.perf_counter() - started
        await asyncio.sleep(lookup_delay_s)
        assert not gw.logs.records  # the look-up is still running
        client_done.set()
        (rec,) = await wait_for_logs(gw, 1)
    assert "upstream stream broke" in rec["error"]
    assert rec["usage_source"] == "openrouter_generation" and rec["tokens"]["input"] == 68919
    assert rec["latency_s"] < call_s + lookup_delay_s / 2


async def test_shutdown_logs_a_pending_lookup_with_an_estimate() -> None:
    closed = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generation":
            await asyncio.Event().wait()  # never published
        content = cut_stream([chat_chunk("x" * 40)], closed)
        return httpx.Response(200, headers={"content-type": SSE}, content=content)

    async with gateway(handler, store=store_with_openrouter()) as gw:
        body = {"model": "google/gemini-4-carbon", "stream": True, "messages": []}
        url = gw.url + "/openrouter/api/v1/chat/completions"
        await read_then_disconnect(url, {"authorization": f"Bearer {OR_KEY}"}, body)
        await asyncio.wait_for(closed.wait(), 5)
        await asyncio.sleep(0.05)
        assert not gw.logs.records
    (rec,) = gw.logs.records  # logged by the gateway's shutdown
    assert rec["usage_source"] == "estimated" and rec["tokens"]["output"] == 10


async def test_cut_anthropic_stream_keeps_exact_prompt_and_counts_streamed_output() -> None:
    closed = asyncio.Event()
    deltas = [
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "a" * 80},
        }
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        content = cut_stream([b"".join(sse(MESSAGE_START, *deltas))], closed)
        return httpx.Response(200, headers={"content-type": SSE}, content=content)

    async with gateway(handler) as gw:
        await read_then_disconnect(gw.url + "/anthropic/v1/messages", ANT_HEADERS, ANT_BODY)
        await asyncio.wait_for(closed.wait(), 5)
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["usage_source"] == "estimated"
    # message_start's prompt (10 uncached + 90 cache reads) is exact; 80 chars ~ 20 tokens.
    assert rec["tokens"]["input"] == 100 and rec["tokens"]["cached_read"] == 90
    assert rec["tokens"]["output"] == 20


async def test_complete_streams_are_not_estimated() -> None:
    end = [
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        content = b"".join(sse(MESSAGE_START, *end))
        return respond(200, content=content, content_type=SSE)

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        resp = await client.post(
            gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY
        )
        assert resp.status_code == 200
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["usage_source"] is None and rec["tokens"]["output"] == 3


async def test_cut_openai_stream_estimates_from_the_request_and_the_last_prompt() -> None:
    closed = asyncio.Event()
    usage = {"input_tokens": 600, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 1}
    done = {"id": "resp_1", "status": "completed", "model": "gpt-6-luna", "usage": usage}
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:  # a complete call: its prompt is the next estimate's cached prefix
            event = {"type": "response.completed", "response": done}
            return respond(200, content=f"data: {json.dumps(event)}\n\n".encode(), content_type=SSE)
        delta = {"type": "response.output_text.delta", "delta": "y" * 40}
        content = cut_stream([f"data: {json.dumps(delta)}\n\n".encode()], closed)
        return httpx.Response(200, headers={"content-type": SSE}, content=content)

    headers = {"authorization": f"Bearer {OAI_KEY}"}
    body = {
        "model": "gpt-6-luna",
        "stream": True,
        "store": False,
        "reasoning": {"effort": "high"},
        "input": [{"role": "user", "content": "q" * 3200}],
    }
    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/openai/v1/responses"
        assert (await client.post(url, headers=headers, json=body)).status_code == 200
        await read_then_disconnect(url, headers, body)
        await asyncio.wait_for(closed.wait(), 5)
        first, cut = await wait_for_logs(gw, 2)
    assert first["usage_source"] is None
    assert cut["usage_source"] == "estimated"
    # 3,204 characters of request text (the prompt and "high") ~ 801 tokens, of which the last
    # call's 600-token prompt counts as cache reads.
    assert cut["tokens"]["input"] == 801 and cut["tokens"]["cached_read"] == 600
    assert cut["tokens"]["output"] == 10


def test_tap_tracks_streamed_text_and_completion() -> None:
    tap = UsageTap("anthropic", stream=True)
    tap.feed(b"".join(sse(MESSAGE_START)))
    delta = {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "abc"}}
    tap.feed(b"".join(sse(delta)))
    assert tap.streamed_chars == 3 and not tap.complete
    tap.feed(b"".join(sse({"type": "message_stop"})))
    assert tap.complete
    chat = UsageTap("chat", stream=True)
    tool = {"function": {"arguments": '{"a":1}'}}
    chat.feed_event({"choices": [{"delta": {"content": "hi", "tool_calls": [tool]}}]})
    assert chat.streamed_chars == 9 and not chat.complete
    chat.feed_event({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
    assert chat.complete


def test_streamed_text_chars_and_prompt_chars() -> None:
    assert streamed_text_chars("responses", {"type": "response.output_text.delta", "delta": "ab"})
    assert not streamed_text_chars("responses", {"type": "response.created", "delta": "ab"})
    assert streamed_text_chars("gemini", {"candidates": []}) == 0
    body = {
        "model": "m",
        "input": [{"type": "reasoning", "encrypted_content": "z" * 99, "id": "r1"}, "abcd"],
    }
    assert prompt_chars(body) == 4  # ids, roles and opaque blobs are not prompt text
    deep: Any = "ab"
    for _ in range(5000):  # deeper than the recursion limit: still counted, no RecursionError
        deep = [{"content": deep}]
    assert prompt_chars({"messages": deep}) == 2


def test_estimate_cut_usage() -> None:
    start = Usage(input_tokens=100, cached_tokens=90, output_tokens=1, cache_write_tokens=5)
    est = estimate_cut_usage(start, streamed_chars=8, prompt_estimate=999)
    assert est == Usage(input_tokens=100, cached_tokens=90, cache_write_tokens=5, output_tokens=2)
    # No prompt at the stream start: the request's estimate; a continuation adds the last prompt.
    assert estimate_cut_usage(None, 0, 50, previous_input=300) == Usage(
        input_tokens=50, cached_tokens=50
    )
    assert estimate_cut_usage(None, 4, 50, previous_input=300, continues_previous=True) == Usage(
        input_tokens=350, cached_tokens=300, output_tokens=1
    )
    assert estimate_cut_usage(None, 4, None) is None


def test_openrouter_generation_usage() -> None:
    usage = openrouter_generation_usage(GENERATION)
    assert usage == Usage(
        input_tokens=68919, output_tokens=243, reasoning_tokens=0, provider_cost_usd=0.140268
    )
    fallback = openrouter_generation_usage({"tokens_prompt": 7, "tokens_completion": 2})
    assert (fallback.input_tokens, fallback.output_tokens) == (7, 2)


def test_summary_counts_abnormal_finishes_and_unbilled_calls() -> None:
    def llm(stop: str | None, tokens: dict[str, int] | None, status: int = 200) -> dict[str, Any]:
        return {"kind": "llm", "status": status, "stop_reason": stop, "tokens": tokens}

    zero = {"input": 0, "output": 0}
    records = [
        llm("STOP", {"input": 10}),
        llm("MALFORMED_FUNCTION_CALL", zero),
        llm("MALFORMED_FUNCTION_CALL", zero),
        llm("UNEXPECTED_TOOL_CALL", zero),
        llm("end_turn", {"input": 5}),
        llm("tool_calls", {"input": 5}),
        llm("refusal", {"input": 5}),
        llm("error", None, status=502),  # an error status is counted in `errors`, not here
    ]
    totals = summarize(records)
    assert totals["abnormal_finishes"] == {
        "MALFORMED_FUNCTION_CALL": 2,
        "UNEXPECTED_TOOL_CALL": 1,
        "refusal": 1,
    }
    assert totals["no_usage_calls"] == 3 and totals["errors"] == 1
    assert abnormal_stop({"kind": "nas", "status": 200, "stop_reason": "error"}) is None


async def test_deeply_nested_body_is_still_logged() -> None:
    """The prompt-size estimate runs on every request before the policy check; a body nested
    deeper than Python's recursion limit allows twice over must not end in an unlogged 500."""

    async def handler(request: httpx.Request) -> httpx.Response:
        usage = {"input_tokens": 1, "output_tokens": 1}
        return respond(200, {"type": "message", "stop_reason": "end_turn", "usage": usage})

    depth = 700  # json.loads accepts it; a recursive walk (two frames per level) did not
    raw = '{"model":"claude-haiku-5-5","max_tokens":5,"messages":' + "[" * depth + "]" * depth + "}"
    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        headers = {**ANT_HEADERS, "content-type": "application/json"}
        resp = await client.post(gw.url + "/anthropic/v1/messages", headers=headers, content=raw)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code != 500 and rec["status"] == resp.status_code


async def test_openrouter_non_streaming_whitespace_reaches_the_client_before_the_body() -> None:
    """OpenRouter keeps a non-streaming call alive with whitespace until the JSON (measured: a
    newline-and-spaces chunk every ~3 s); those bytes must reach the client at once, or a call
    over 150 s would hit Modal's first-byte limit. So OpenRouter bodies are not read whole."""
    release = asyncio.Event()
    completion = {"id": "gen-1", "choices": [{"message": {"content": "hi"}}]}
    completion |= {"usage": {"prompt_tokens": 3, "completion_tokens": 1}}

    async def handler(request: httpx.Request) -> httpx.Response:
        async def body() -> AsyncIterator[bytes]:
            yield b"\n         \n"
            await release.wait()
            yield json.dumps(completion).encode()

        return httpx.Response(200, headers={"content-type": "application/json"}, content=body())

    async with (
        gateway(handler, store=store_with_openrouter()) as gw,
        httpx.AsyncClient() as c,
    ):
        body = {"model": "google/gemini-4-carbon", "stream": False, "messages": []}
        url = gw.url + "/openrouter/api/v1/chat/completions"
        async with c.stream(
            "POST", url, headers={"authorization": f"Bearer {OR_KEY}"}, json=body
        ) as resp:
            assert resp.status_code == 200
            pieces = resp.aiter_raw()
            assert (await asyncio.wait_for(anext(pieces), 5)).strip() == b""
            release.set()
            rest = b"".join([piece async for piece in pieces])
    assert json.loads(rest) == completion


async def test_an_in_band_failure_without_usage_is_estimated() -> None:
    """soak-r3 SOAK-R3-4: a 200 stream that ends in an in-band error (OpenRouter's error finish)
    with no usage left the call's cost unknown; it is now recovered or estimated like a cut
    call, and the checker counts it as failed."""
    from nasbench.scoring.fairness import failed_call

    error = {"id": "gen-cut", "error": {"code": 502, "message": "Provider returned error"}}
    error |= {"choices": [{"delta": {}, "finish_reason": "error"}]}
    chunks = [chat_chunk("x" * 400), f"data: {json.dumps(error)}\n\n".encode(), b"data: [DONE]\n\n"]

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generation":
            return respond(404, {"error": {"message": "not found"}})
        return respond(200, content=b"".join(chunks), content_type=SSE)

    async with gateway(handler, store=store_with_openrouter()) as gw, httpx.AsyncClient() as c:
        body = {
            "model": "google/gemini-4-carbon",
            "stream": True,
            "messages": [{"role": "user", "content": "p" * 4000}],
        }
        url = gw.url + "/openrouter/api/v1/chat/completions"
        resp = await c.post(url, headers={"authorization": f"Bearer {OR_KEY}"}, json=body)
        assert resp.status_code == 200
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["status"] == 200 and rec["error"]
    assert rec["usage_source"] == "estimated" and rec["tokens"]["output"] == 100
    assert rec["cost_usd"] > 0 and failed_call(rec)


async def test_a_responses_stream_that_ends_without_its_terminal_event_is_a_provider_fault() -> (
    None
):
    """fairness-r4 FR4-8: an OpenAI Responses stream that reached EOF without
    response.completed / incomplete / failed was logged as a clean 200 with no usage. It now
    ends with the route's in-band error and is logged as a provider fault with an estimated
    usage; a complete stream is unchanged."""
    from nasbench.gateway.logs import call_fault

    delta = {"type": "response.output_text.delta", "delta": "y" * 40}
    created = {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}
    truncated = [f"data: {json.dumps(e)}\n\n" for e in (created, delta)]

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, content="".join(truncated).encode(), content_type=SSE)

    headers = {"authorization": f"Bearer {OAI_KEY}"}
    body = {"model": "gpt-6-luna", "stream": True, "store": False, "input": "q" * 400}
    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        resp = await client.post(gw.url + "/openai/v1/responses", headers=headers, json=body)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200
    last = [line for line in resp.text.splitlines() if line.startswith("data: ")][-1]
    assert json.loads(last[6:])["type"] == "error"
    assert rec["status"] == 200 and "without its terminal event" in rec["error"]
    assert call_fault(rec) == "provider"
    assert rec["usage_source"] == "estimated"


async def _anthropic_stream_record(events: list[dict[str, Any]]) -> dict[str, Any]:
    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, content=b"".join(sse(*events)), content_type=SSE)

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        resp = await client.post(
            gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY
        )
        assert resp.status_code == 200
        (rec,) = await wait_for_logs(gw, 1)
    return rec


def _text_deltas(chars: int, piece: int = 4000) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for start in range(0, chars, piece):
        text = "t" * min(piece, chars - start)
        out.append(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            }
        )
    return out


ANTHROPIC_ERROR = {
    "type": "error",
    "error": {"type": "api_error", "message": "Internal server error"},
}


async def test_an_anthropic_in_band_error_after_a_runaway_is_estimated() -> None:
    """soak-r9 SOAK-R9-1: message_start (exact prompt, placeholder output 1), about 100K chars
    of text, then Anthropic's in-band 'Internal server error' and no message_stop. It was
    logged with output 1 and no usage_source (message_start's input made the call look
    billed); the output is now estimated from the streamed text, the prompt stays exact, and
    the call stays a provider fault."""
    from nasbench.gateway.logs import call_fault

    rec = await _anthropic_stream_record([MESSAGE_START, *_text_deltas(100_000), ANTHROPIC_ERROR])
    assert rec["status"] == 200 and "Internal server error" in rec["error"]
    assert rec["usage_source"] == "estimated"
    assert rec["tokens"]["output"] == 25_000
    assert rec["tokens"]["input"] == 100 and rec["tokens"]["cached_read"] == 90
    assert call_fault(rec) == "provider"


async def test_an_anthropic_stream_without_message_stop_is_estimated() -> None:
    """The same stream with no error and no message_stop (fairness-r4 FR4-8's gateway error on
    the anthropic route): estimated as well."""
    from nasbench.gateway.logs import call_fault

    rec = await _anthropic_stream_record([MESSAGE_START, *_text_deltas(8_000)])
    assert "without its terminal event" in rec["error"]
    assert rec["usage_source"] == "estimated" and rec["tokens"]["output"] == 2_000
    assert call_fault(rec) == "provider"


async def test_an_in_band_error_after_message_delta_keeps_the_larger_output() -> None:
    """A message_delta's cumulative output count, then an error: the output is the larger of
    the delta's count and the streamed-text estimate."""
    delta = {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 9_000}}
    rec = await _anthropic_stream_record(
        [MESSAGE_START, *_text_deltas(4_000), delta, ANTHROPIC_ERROR]
    )
    assert rec["usage_source"] == "estimated" and rec["tokens"]["output"] == 9_000
    rec = await _anthropic_stream_record(
        [MESSAGE_START, *_text_deltas(40_000), delta, ANTHROPIC_ERROR]
    )
    assert rec["usage_source"] == "estimated" and rec["tokens"]["output"] == 10_000


async def test_an_error_after_message_stop_is_not_estimated() -> None:
    """A stream that reached message_stop keeps its real usage, whatever follows."""
    end = [
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 7},
        },
        {"type": "message_stop"},
    ]
    rec = await _anthropic_stream_record([MESSAGE_START, *_text_deltas(4_000), *end])
    assert rec["usage_source"] is None and rec["tokens"]["output"] == 7
