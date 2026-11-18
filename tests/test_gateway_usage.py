"""Usage extraction from provider responses, list-price cost, and log summaries."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from nasbench.gateway.logs import summarize
from nasbench.gateway.pricing import PRICES, Usage, call_cost, list_cost_usd
from nasbench.gateway.usage import MAX_ERROR_TEXT, SSEDecoder, UsageTap
from nasbench.roster import roster

ROOT = Path(__file__).resolve().parents[1]


def sse(*events: dict[str, Any], crlf: bool = False) -> bytes:
    text = "".join(f"event: {e.get('type', 'x')}\ndata: {json.dumps(e)}\n\n" for e in events)
    return (text.replace("\n", "\r\n") if crlf else text).encode()


def feed_in_pieces(tap: UsageTap, raw: bytes, size: int) -> None:
    for i in range(0, len(raw), size):
        tap.feed(raw[i : i + size])


ANTHROPIC_EVENTS = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "model": "claude-haiku-5-5",
            "usage": {
                "input_tokens": 22,
                "cache_creation_input_tokens": 2003,
                "cache_read_input_tokens": 0,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 0,
                    "ephemeral_1h_input_tokens": 2003,
                },
                "output_tokens": 6,
            },
        },
    },
    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {
            "input_tokens": 22,
            "cache_creation_input_tokens": 2003,
            "cache_read_input_tokens": 0,
            "output_tokens": 87,
            "output_tokens_details": {"thinking_tokens": 77},
        },
    },
    {"type": "message_stop"},
]


@pytest.mark.parametrize("size", [1, 7, 10_000])
@pytest.mark.parametrize("crlf", [False, True])
def test_anthropic_stream_usage(size: int, crlf: bool) -> None:
    seen: list[Usage] = []
    tap = UsageTap("anthropic", stream=True, on_usage=seen.append)
    feed_in_pieces(tap, sse(*ANTHROPIC_EVENTS, crlf=crlf), size)
    result = tap.finish()
    assert result.usage == Usage(
        input_tokens=2025,
        cached_tokens=0,
        cache_write_tokens=2003,
        cache_write_1h_tokens=2003,
        output_tokens=87,
        reasoning_tokens=77,
    )
    assert (result.model, result.response_id, result.stop_reason) == (
        "claude-haiku-5-5",
        "msg_1",
        "end_turn",
    )
    assert seen == [result.usage]  # reported exactly once, at message_stop


def test_anthropic_old_style_delta_keeps_start_counts() -> None:
    events = [
        ANTHROPIC_EVENTS[0],
        {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 40}},
    ]
    tap = UsageTap("anthropic", stream=True)
    tap.feed(sse(*events))
    usage = tap.finish().usage
    assert usage is not None and usage.input_tokens == 2025 and usage.output_tokens == 40


REFUSAL_DETAILS = {
    "type": "refusal",
    "category": "reasoning_extraction",
    "explanation": "x" * 1000,
    "fallback_credit_token": "secret-ish opaque token",
}


@pytest.mark.parametrize("where", ["delta", "event"])
def test_anthropic_refusal_stop_details_are_kept(where: str) -> None:
    """Review e2ereview: 44 Opus 5.5 refusals in e2e-3h were logged without their category."""
    delta: dict[str, Any] = {"stop_reason": "refusal"}
    end: dict[str, Any] = {"type": "message_delta", "delta": delta, "usage": {"output_tokens": 0}}
    if where == "delta":
        delta["stop_details"] = REFUSAL_DETAILS
    else:
        end["stop_details"] = REFUSAL_DETAILS
    tap = UsageTap("anthropic", stream=True)
    tap.feed(sse(ANTHROPIC_EVENTS[0], end, {"type": "message_stop"}))
    result = tap.finish()
    assert result.stop_reason == "refusal"
    # documented fields only, each cut to MAX_ERROR_TEXT; nothing else is kept
    assert result.stop_details == {
        "type": "refusal",
        "category": "reasoning_extraction",
        "explanation": "x" * MAX_ERROR_TEXT,
    }


def test_anthropic_stop_details_absent_or_odd() -> None:
    tap = UsageTap("anthropic", stream=True)
    tap.feed(sse(*ANTHROPIC_EVENTS))
    assert tap.finish().stop_details is None  # an ordinary end has none
    odd = {"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_details": "?"}}
    tap = UsageTap("anthropic", stream=True)
    tap.feed(sse(ANTHROPIC_EVENTS[0], odd))
    assert tap.finish().stop_details is None
    body = {
        "type": "message",
        "id": "m",
        "model": "claude-opus-5-5",
        "stop_reason": "refusal",
        "stop_details": {"type": "refusal", "category": None},
        "usage": {"input_tokens": 18, "output_tokens": 0},
    }
    tap = UsageTap("anthropic", stream=False)
    tap.feed(json.dumps(body).encode())
    details = tap.finish().stop_details
    assert details == {"type": "refusal", "category": None, "explanation": None}


def test_anthropic_midstream_error_recorded() -> None:
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    tap = UsageTap("anthropic", stream=True)
    tap.feed(sse(ANTHROPIC_EVENTS[0], error))
    assert tap.finish().error == "Overloaded"


def test_anthropic_json_and_openrouter_cost() -> None:
    body = {
        "type": "message",
        "id": "m",
        "model": "anthropic/claude-haiku-5.5",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 18, "output_tokens": 10, "cost": 6.8e-06},
    }
    tap = UsageTap("anthropic", stream=False)
    tap.feed(json.dumps(body).encode())
    usage = tap.finish().usage
    assert usage == Usage(input_tokens=18, output_tokens=10, provider_cost_usd=6.8e-06)


def test_responses_stream_usage() -> None:
    done = {
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "object": "response",
            "model": "gpt-6-luna",
            "status": "completed",
            "usage": {
                "input_tokens": 1222,
                "input_tokens_details": {"cache_write_tokens": 1219, "cached_tokens": 0},
                "output_tokens": 35,
                "output_tokens_details": {"reasoning_tokens": 24},
            },
        },
    }
    tap = UsageTap("responses", stream=True)
    feed_in_pieces(tap, sse({"type": "response.created", "response": {}}, done), 5)
    result = tap.finish()
    assert result.usage == Usage(
        input_tokens=1222, cache_write_tokens=1219, output_tokens=35, reasoning_tokens=24
    )
    assert (result.response_id, result.stop_reason) == ("resp_1", "completed")


def test_responses_incomplete_and_json() -> None:
    resp = {
        "object": "response",
        "id": "r",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {"input_tokens": 5, "output_tokens": 9},
    }
    tap = UsageTap("responses", stream=False)
    tap.feed(json.dumps(resp).encode())
    result = tap.finish()
    assert result.stop_reason == "incomplete:max_output_tokens"
    assert result.usage == Usage(input_tokens=5, output_tokens=9)


def test_chat_stream_usage_with_cost_and_done_marker() -> None:
    chunk = {"id": "gen-1", "model": "google/gemini-3.8-flash", "provider": "Google", "choices": []}
    final = {
        **chunk,
        "choices": [{"finish_reason": "stop", "native_finish_reason": "STOP", "delta": {}}],
        "usage": {
            "prompt_tokens": 1214,
            "completion_tokens": 274,
            "cost": 0.001938,
            "prompt_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 269},
        },
    }
    raw = (
        f"data: {json.dumps(chunk)}\n\n: OPENROUTER PROCESSING\n\n"
        f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n"
    )
    seen: list[Usage] = []
    tap = UsageTap("chat", stream=True, on_usage=seen.append)
    tap.feed(raw.encode())
    assert seen, "usage must be reported as soon as the usage chunk is parsed"
    result = tap.finish()
    assert result.usage == Usage(
        input_tokens=1214,
        cached_tokens=1000,
        output_tokens=274,
        reasoning_tokens=269,
        provider_cost_usd=0.001938,
    )
    assert (result.served_by, result.stop_reason) == ("Google", "STOP")
    assert call_cost("google/gemini-3.8-flash", seen[0]) == (0.001938, "provider")


def test_gemini_usage_metadata() -> None:
    chunk = {
        "candidates": [{"finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 6,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 4,
        },
    }
    tap = UsageTap("gemini", stream=True)
    tap.feed(f"data: {json.dumps(chunk)}\r\n\r\n".encode())
    assert tap.finish().usage == Usage(input_tokens=6, output_tokens=14, reasoning_tokens=4)


def test_error_status_body_is_summarized() -> None:
    tap = UsageTap("anthropic", stream=True, status=429)
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    tap.feed(json.dumps(body).encode())
    result = tap.finish()
    assert (result.error, result.usage) == ("slow down", None)


def test_sse_decoder_overflow_stops_parsing() -> None:
    decoder = SSEDecoder()
    assert decoder.feed(b"data: " + b"x" * (17 * 1024 * 1024)) == []
    assert decoder.overflow and decoder.feed(b"\n\ndata: {}\n\n") == []


# --- pricing ------------------------------------------------------------------------------------


def test_anthropic_list_cost_with_1h_writes() -> None:
    usage = Usage(
        input_tokens=1_000_000 + 2_000_000 + 400_000,
        cached_tokens=2_000_000,
        cache_write_tokens=400_000,
        cache_write_1h_tokens=100_000,
        output_tokens=1_000_000,
    )
    # opus 5.5: 1M uncached x 4 + 2M x 0.20 + 300K x 5 + 100K x 8 + 1M x 20
    expected = 4.0 + 0.4 + 1.5 + 0.8 + 20.0
    assert list_cost_usd("claude-opus-5-5", usage) == pytest.approx(expected)


def test_haiku_long_context_multiplier() -> None:
    short = Usage(input_tokens=100_000, output_tokens=1000)
    long = Usage(input_tokens=100_001, output_tokens=1000)
    assert list_cost_usd("claude-haiku-5-5", short) == pytest.approx(
        (100_000 * 0.10 + 1000 * 0.5) / 1e6
    )
    assert list_cost_usd("claude-haiku-5-5", long) == pytest.approx(
        5 * (100_001 * 0.10 + 1000 * 0.5) / 1e6
    )


def test_openai_list_cost_matches_codex_numbers() -> None:
    usage = Usage(
        input_tokens=10086, cache_write_tokens=10083, output_tokens=213, reasoning_tokens=32
    )
    expected = (3 * 0.10 + 10083 * 0.125 + 213 * 0.50) / 1e6
    assert list_cost_usd("gpt-6-luna", usage) == pytest.approx(expected)
    assert call_cost("unknown-model", usage) == (None, None)


def test_gemini_route_ids_have_the_openrouter_price() -> None:
    """The Gemini route logs the Gemini API id; an estimated (cut) call still gets a list cost."""
    usage = Usage(input_tokens=40_000, cached_tokens=30_000, output_tokens=2_000)
    expected = (10_000 * 2.0 + 30_000 * 0.10 + 2_000 * 10.0) / 1e6
    assert list_cost_usd("gemini-4-carbon", usage) == pytest.approx(expected)
    assert list_cost_usd("gemini-4-carbon", usage) == list_cost_usd("google/gemini-4-carbon", usage)
    assert call_cost("gemini-unknown", usage) == (None, None)


def test_prices_come_from_the_roster() -> None:
    """One price table: the gateway's and the cost table's prices are the roster's, by every id
    a client sends (Gemini API ids included)."""
    spec = importlib.util.spec_from_file_location("roster_costs", ROOT / "scripts" / "roster.py")
    assert spec is not None and spec.loader is not None
    costs = importlib.util.module_from_spec(spec)
    sys.modules["roster_costs"] = costs  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(costs)
    usable = roster().usable()
    assert {c.model for c in costs.CANDIDATES} == {e.id for e in usable}
    for entry in usable:
        assert entry.price is not None
        for route in entry.routes:
            assert PRICES[entry.route_id(route)] is entry.price, (entry.id, route)
    assert "| anthropic:claude-opus-5-5 | flagship |" in costs.cost_table()


def test_usage_addition() -> None:
    a = Usage(input_tokens=1, output_tokens=2, provider_cost_usd=0.5)
    b = Usage(input_tokens=3, output_tokens=4, reasoning_tokens=1)
    assert a + b == Usage(
        input_tokens=4, output_tokens=6, reasoning_tokens=1, provider_cost_usd=0.5
    )


def test_summarize() -> None:
    records = [
        {
            "kind": "llm",
            "model": "m",
            "status": 200,
            "cost_usd": 0.5,
            "tokens": {"input": 10, "output": 2},
        },
        {"kind": "llm", "model": "m", "status": 400, "violation": "model: x"},
        {"kind": "nas", "status": 503},
    ]
    totals = summarize(records)
    assert totals["llm_calls"] == 2 and totals["nas_calls"] == 1
    assert totals["violations"] == 1 and totals["errors"] == 1
    assert totals["cost_usd"] == 0.5 and totals["tokens"]["input"] == 10
    assert totals["models"] == {"m": 2}


def test_reasoning_text_without_reasoning_tokens_is_not_reported() -> None:
    """notes/roster_mock/cn2.md P2: MiMo V2.5 Pro (DigitalOcean) and StepFun's endpoint return
    reasoning text but report 0 reasoning tokens; the record says "not reported" (None) instead
    of 0, and the summary counts such calls."""
    from nasbench.gateway.logs import CallRecord

    def chunk(delta: dict[str, Any], usage: dict[str, Any] | None = None) -> dict[str, Any]:
        event: dict[str, Any] = {"id": "gen-1", "choices": [{"index": 0, "delta": delta}]}
        if usage is not None:
            event["usage"] = usage
        return event

    usage = {"prompt_tokens": 100, "completion_tokens": 50, "completion_tokens_details": {}}
    tap = UsageTap("chat", stream=True)
    tap.feed(sse(chunk({"reasoning": "Let me think about it."}), chunk({"content": "ok"}, usage)))
    assert tap.reasoning_chars == len("Let me think about it.")
    call = CallRecord(route="openrouter", path="/x", method="POST", model="xiaomi/mimo-v2.5-pro")
    call.usage, call.reasoning_chars, call.status = tap.result.usage, tap.reasoning_chars, 200
    record: dict[str, Any] = {**call.to_json(), "kind": "llm"}
    tokens: dict[str, Any] = record["tokens"]
    assert record["reasoning_reported"] is False and tokens["reasoning"] is None
    assert summarize([record])["reasoning_unreported_calls"] == 1
    usage["completion_tokens_details"] = {"reasoning_tokens": 7}
    tap = UsageTap("chat", stream=True)
    tap.feed(sse(chunk({"reasoning": "Hm."}), chunk({"content": "ok"}, usage)))
    call.usage, call.reasoning_chars = tap.result.usage, tap.reasoning_chars
    assert call.to_json()["reasoning_reported"] is True
    call.reasoning_chars = 0
    call.usage = Usage(input_tokens=1, output_tokens=1, reasoning_tokens=0)
    assert call.to_json()["reasoning_reported"] is None  # no reasoning at all


# security-r2 SEC-R2-2 (live, ep-50ba72b81852, claude-haiku-5-5): a server-side compaction pass
# read 96,918 tokens, but the top-level usage covered only the final message (271 / 268); the
# gateway logged $0.0001611 for a call that cost about $0.0100 at list price.
COMPACTION_USAGE: dict[str, Any] = {
    "input_tokens": 271,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
    "output_tokens": 268,
    "iterations": [
        {"type": "compaction", "input_tokens": 96918, "output_tokens": 204},
        {"type": "message", "input_tokens": 271, "output_tokens": 268},
    ],
}


def _check_compaction_usage(usage: Usage | None) -> None:
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (97_189, 472)
    assert [kind for kind, _ in usage.iterations] == ["compaction", "message"]
    cost, source = call_cost("claude-haiku-5-5", usage)
    assert source == "list" and cost == pytest.approx(0.0099549, abs=1e-9)
    assert usage.iterations_json() == [
        {"type": "compaction", "tokens": Usage(96918, output_tokens=204).to_json()},
        {"type": "message", "tokens": Usage(271, output_tokens=268).to_json()},
    ]


def test_anthropic_iterations_are_summed_and_priced_json() -> None:
    body = {
        "type": "message",
        "id": "msg_c",
        "model": "claude-haiku-5-5",
        "content": [{"type": "compaction"}, {"type": "thinking"}, {"type": "text", "text": "x"}],
        "stop_reason": "end_turn",
        "usage": COMPACTION_USAGE,
    }
    tap = UsageTap("anthropic", stream=False)
    tap.feed(json.dumps(body).encode())
    _check_compaction_usage(tap.finish().usage)


def test_anthropic_iterations_are_summed_and_priced_sse() -> None:
    start_usage = {k: v for k, v in COMPACTION_USAGE.items() if k != "iterations"}
    events = [
        {"type": "message_start", "message": {"id": "m", "model": "x", "usage": start_usage}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": COMPACTION_USAGE},
        {"type": "message_stop"},
    ]
    tap = UsageTap("anthropic", stream=True)
    tap.feed(sse(*events))
    _check_compaction_usage(tap.finish().usage)


def test_each_iteration_gets_its_own_long_context_check() -> None:
    """A 180K compaction pass is over Haiku 5.5's 100K threshold (5x); the 2K message is not."""
    u = dict(COMPACTION_USAGE)
    u["iterations"] = [
        {"type": "compaction", "input_tokens": 180_000, "output_tokens": 300},
        {"type": "message", "input_tokens": 2_000, "output_tokens": 100},
    ]
    tap = UsageTap("anthropic", stream=False)
    tap.feed(json.dumps({"type": "message", "usage": u}).encode())
    usage = tap.finish().usage
    assert usage is not None and usage.input_tokens == 182_000
    compaction = (180_000 * 0.1 + 300 * 0.5) * 5 / 1e6
    message = (2_000 * 0.1 + 100 * 0.5) / 1e6
    assert list_cost_usd("claude-haiku-5-5", usage) == pytest.approx(compaction + message)
    # priced as one request, the 182K total would have put the message pass at 5x too
    flat = Usage(182_000, output_tokens=400)
    assert list_cost_usd("claude-haiku-5-5", flat) == pytest.approx((18_200 + 200) * 5 / 1e6)


def test_the_call_record_logs_the_iterations_and_their_cost() -> None:
    from nasbench.gateway.logs import CallRecord
    from nasbench.gateway.usage import anthropic_usage

    record = CallRecord("anthropic", "/anthropic/v1/messages", "POST", model="claude-haiku-5-5")
    record.usage = anthropic_usage(COMPACTION_USAGE)
    out = record.to_json()
    assert out["tokens"]["input"] == 97_189 and out["tokens"]["output"] == 472
    assert out["cost_usd"] == pytest.approx(0.0099549) and out["cost_source"] == "list"
    assert [i["type"] for i in out["iterations"]] == ["compaction", "message"]
    record.usage = Usage(10, output_tokens=2)
    assert "iterations" not in record.to_json()


# --- hardening round 5 -------------------------------------------------------------------------

COMPACTION_BODY: dict[str, Any] = {  # `/v1/responses/compact`'s answer (security-r5 SEC-R5-1)
    "id": "cmp_1",
    "object": "response.compaction",
    "created_at": 1794600000,
    "output": [{"type": "compaction", "encrypted_content": "gAAAA..."}],
    "usage": {
        "input_tokens": 37733,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 58,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 37791,
    },
}


def test_a_compaction_body_carries_its_usage() -> None:
    """security-r5 SEC-R5-1: the tap read a non-streamed Responses body only for `"object":
    "response"`, so `/responses/compact` answers (`response.compaction`) were logged with no
    tokens and $0."""
    tap = UsageTap("responses", stream=False)
    tap.feed(json.dumps(COMPACTION_BODY).encode())
    usage = tap.finish().usage
    assert usage == Usage(37733, output_tokens=58, reasoning_tokens=0)
    assert tap.result.stop_reason is None  # a compaction has no status


# security-r6 SEC-R6-1: the live web_fetch answer (ep-0575ddc528bb), non-streamed and streamed.
FETCH_MESSAGE: dict[str, Any] = {
    "type": "message",
    "id": "msg_1",
    "model": "claude-haiku-5-5",
    "stop_reason": "end_turn",
    "content": [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_fetch", "input": {}},
        {"type": "web_fetch_tool_result", "tool_use_id": "srvtoolu_1", "content": {}},
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "origin 203.0.113.10"},
    ],
    "usage": {
        "input_tokens": 4000,
        "output_tokens": 80,
        "server_tool_use": {"web_fetch_requests": 1, "web_search_requests": 2},
    },
}


def test_server_tool_uses_are_counted_streamed_and_whole() -> None:
    tap = UsageTap("anthropic", stream=False)
    tap.feed(json.dumps(FETCH_MESSAGE).encode())
    result = tap.finish()
    assert (result.server_tool_requests, result.web_search_requests) == (3, 2)
    assert result.server_tool_blocks == 2
    events = [
        {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 9}}},
        {"type": "content_block_start", "index": 0, "content_block": FETCH_MESSAGE["content"][0]},
        {"type": "content_block_start", "index": 1, "content_block": FETCH_MESSAGE["content"][1]},
        {"type": "message_delta", "delta": {}, "usage": FETCH_MESSAGE["usage"]},
        {"type": "message_stop"},
    ]
    stream = UsageTap("anthropic", stream=True)
    for event in events:
        stream.feed(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
    result = stream.finish()
    assert (result.server_tool_requests, result.server_tool_blocks) == (3, 2)
    plain = UsageTap("anthropic", stream=False)
    plain.feed(json.dumps({**FETCH_MESSAGE, "content": [], "usage": {"input_tokens": 1}}).encode())
    assert plain.finish().server_tool_requests == 0


def test_a_web_search_fee_is_added_to_a_list_cost() -> None:
    from nasbench.gateway.logs import CallRecord, server_tool_call

    call = CallRecord(route="anthropic", path="/anthropic/v1/messages", method="POST")
    call.model, call.status = "claude-haiku-5-5", 200
    call.usage = Usage(4000, output_tokens=80)
    plain, _ = call.cost()
    call.server_tool_requests, call.web_search_requests = 3, 2
    record = call.to_json()
    assert record["cost_usd"] == pytest.approx((plain or 0) + 0.02)
    assert record["server_tools"] == {"requests": 3, "web_search_requests": 2, "blocks": 0}
    assert server_tool_call(record)


@pytest.mark.parametrize(
    ("fmt", "event", "content"),
    [
        ("anthropic", {"type": "message_start", "message": {}}, False),
        ("anthropic", {"type": "ping"}, False),
        ("anthropic", {"type": "content_block_start", "content_block": {"type": "text"}}, True),
        ("anthropic", {"type": "message_delta", "usage": {"output_tokens": 3}}, True),
        ("responses", {"type": "response.created", "response": {}}, False),
        ("responses", {"type": "response.in_progress", "response": {}}, False),
        ("responses", {"type": "response.output_item.added", "item": {}}, True),
        ("responses", {"type": "response.output_text.delta", "delta": "x"}, True),
        ("chat", {"choices": [{"delta": {"role": "assistant", "content": ""}}]}, False),
        ("chat", {"choices": [{"delta": {"reasoning": "hm"}}]}, True),
        ("chat", {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}, True),
        ("chat", {"choices": [], "usage": {"prompt_tokens": 1}}, True),
        ("gemini", {"candidates": [{"content": {"parts": []}}]}, False),
        ("gemini", {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}, True),
    ],
)
def test_content_events_exclude_framing_and_keepalives(
    fmt: Any, event: dict[str, Any], content: bool
) -> None:
    """faults-r6 FR6-1: `ttfc_s` starts at real content, not at stream framing."""
    from nasbench.gateway.usage import content_event

    assert content_event(fmt, event) is content
