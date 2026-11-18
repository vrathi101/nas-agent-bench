"""Gateway app over a real local HTTP server with fake upstreams: streaming relay, auth, logs,
in-flight caps and the /nas relay (the Gemini route: test_gateway_gemini.py)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import uvicorn

from nasbench.broker.keys import hash_key as broker_hash_key
from nasbench.gateway import app as gateway_app
from nasbench.gateway import relay as gateway_relay
from nasbench.gateway.app import create_app
from nasbench.gateway.keys import InMemoryKeyStore, extract_key, hash_key
from nasbench.gateway.logs import MemoryLogSink, call_fault
from nasbench.gateway.spend import History

ANT_KEY = "nbk_" + "a" * 32
OAI_KEY = "nbk_" + "b" * 32
GEM_KEY = "nbk_" + "c" * 32
DEAD_KEY = "nbk_" + "d" * 32
OLD_KEY = "nbk_" + "e" * 32
REAL = {"anthropic": "sk-ant-real", "openai": "sk-oai-real", "openrouter": "sk-or-real"}

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]
SSE = "text/event-stream"


def record(route: str, model: str, **extra: Any) -> dict[str, Any]:
    return {
        "episode_id": f"ep-{route}",
        "route": route,
        "model": model,
        "effort": "high",
        "max_inflight": 8,
        "revoked": False,
        "expires_utc": "2099-01-01T00:00:00Z",
        **extra,
    }


def key_store() -> InMemoryKeyStore:
    store = InMemoryKeyStore()
    store.add(ANT_KEY, record("anthropic", "claude-haiku-5-5", max_inflight=1))
    store.add(OAI_KEY, record("openai", "gpt-6-luna"))
    store.add(GEM_KEY, record("gemini", "gemini-3.8-flash"))
    store.add(DEAD_KEY, record("anthropic", "claude-haiku-5-5", revoked=True))
    store.add(OLD_KEY, record("anthropic", "claude-haiku-5-5", expires_utc="2020-01-01T00:00:00Z"))
    return store


@dataclass
class FakeBroker:
    calls: list[tuple[str, str, dict[str, Any]]] = field(default_factory=lambda: [])
    fail: bool = False
    hold_waits: asyncio.Event | None = None  # if set, `wait` calls block until it is set

    async def agent_op(self, episode_id: str, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((episode_id, op, payload))
        if self.fail:
            raise ConnectionError("broker down")
        if op == "wait" and self.hold_waits is not None:
            await self.hold_waits.wait()
        if op == "job":
            return {"ok": False, "status": 404, "error": "no such job"}
        return {"ok": True, "result": {"op": op, "episode": episode_id}}


@dataclass
class Upstream:
    """Records upstream requests and answers them with a per-test handler."""

    handler: Handler
    requests: list[httpx.Request] = field(default_factory=lambda: [])
    bodies: list[bytes] = field(default_factory=lambda: [])

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(await request.aread())
        return await self.handler(request)


@contextlib.asynccontextmanager
async def serve(app: Any) -> AsyncGenerator[str]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="warning", lifespan="on", timeout_graceful_shutdown=2)
    )
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


@dataclass
class Gateway:
    url: str
    upstream: Upstream
    logs: MemoryLogSink
    broker: FakeBroker


@contextlib.asynccontextmanager
async def gateway(
    handler: Handler,
    spend_history: History | None = None,
    store: InMemoryKeyStore | None = None,
    gemini_timing: tuple[float, float] = (5.0, 10.0),
    stream_timing: tuple[float, float] = (30.0, 15.0),
) -> AsyncGenerator[Gateway]:
    upstream = Upstream(handler)
    logs = MemoryLogSink()
    broker = FakeBroker()
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    app = create_app(
        store or key_store(),
        broker,
        REAL,
        logs,
        http_client=client,
        key_cache_ttl_s=0,
        spend_history=spend_history,
        usage_lookup_delays_s=(0.0, 0.01, 0.01),
        gemini_timing=gemini_timing,
        stream_timing=stream_timing,
    )
    async with serve(app) as url:
        yield Gateway(url, upstream, logs, broker)
    await client.aclose()


def respond(
    status: int, body: Any = None, content: bytes | None = None, **headers: str
) -> httpx.Response:
    """A streamed fake upstream response (real transports never pre-load the body)."""
    raw = content if content is not None else json.dumps(body).encode()

    async def chunks() -> AsyncIterator[bytes]:
        yield raw

    if content is None:
        headers.setdefault("content_type", "application/json")
    return httpx.Response(
        status, headers={k.replace("_", "-"): v for k, v in headers.items()}, content=chunks()
    )


def sse(*events: dict[str, Any]) -> list[bytes]:
    return [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events]


MESSAGE_START = {
    "type": "message_start",
    "message": {
        "id": "msg_1",
        "model": "claude-haiku-5-5",
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 1},
    },
}
MESSAGE_END = [
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}},
    {"type": "message_stop"},
]
ANT_HEADERS = {
    "x-api-key": ANT_KEY,
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "context-management-2025-06-27",
}
ANT_BODY = {  # already in the pinned shape (as Claude Code and LiteLLM send it)
    "model": "claude-haiku-5-5",
    "max_tokens": 100,
    "stream": True,
    "thinking": {"type": "adaptive"},
    "output_config": {"effort": "high"},
    "messages": [{"role": "user", "content": "hi"}],
}


async def wait_for_logs(gw: Gateway, n: int) -> list[dict[str, Any]]:
    for _ in range(200):
        if len(gw.logs.records) >= n:
            break
        await asyncio.sleep(0.01)
    return gw.logs.records


async def test_stream_is_relayed_chunk_by_chunk_with_usage() -> None:
    release = asyncio.Event()

    async def body() -> AsyncIterator[bytes]:
        for chunk in sse(MESSAGE_START):
            yield chunk
        await release.wait()  # the client must see message_start before the upstream finishes
        for chunk in sse(*MESSAGE_END):
            yield chunk

    async def handler(request: httpx.Request) -> httpx.Response:
        headers = {"content-type": "text/event-stream", "request-id": "req_1", "set-cookie": "x=1"}
        return httpx.Response(200, headers=headers, content=body())

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/anthropic/v1/messages?beta=true"
        raw = json.dumps(ANT_BODY).encode()
        async with client.stream("POST", url, headers=ANT_HEADERS, content=raw) as resp:
            chunks = resp.aiter_raw()
            first = await asyncio.wait_for(anext(chunks), 2)
            assert b"message_start" in first
            release.set()
            rest = b"".join([c async for c in chunks])
        assert resp.status_code == 200 and b"message_stop" in rest
        assert resp.headers["request-id"] == "req_1" and "set-cookie" not in resp.headers
        (records,) = [await wait_for_logs(gw, 1)]
    sent = gw.upstream.requests[0]
    assert str(sent.url) == "https://api.anthropic.com/v1/messages?beta=true"
    assert sent.headers["x-api-key"] == "sk-ant-real"
    assert ANT_KEY not in str(sent.headers) and "authorization" not in sent.headers
    assert sent.headers["anthropic-beta"] == "context-management-2025-06-27"
    assert gw.upstream.bodies[0] == raw  # unchanged bodies are forwarded byte for byte
    (rec,) = records
    assert rec["episode"] == "ep-anthropic" and rec["status"] == 200 and rec["violation"] is None
    assert rec["tokens"]["input"] == 100 and rec["tokens"]["cached_read"] == 90
    assert rec["tokens"]["output"] == 20 and rec["cost_source"] == "list"
    assert rec["cost_usd"] == pytest.approx((10 * 0.10 + 90 * 0.01 + 20 * 0.5) / 1e6)
    assert rec["upstream_request_id"] == "req_1" and rec["stop_reason"] == "end_turn"
    assert rec["ttfb_s"] is not None and rec["latency_s"] >= rec["ttfb_s"]


async def test_a_refusal_is_logged_with_its_stop_details() -> None:
    """Review e2ereview: the record names the refusal's category; other records carry no key."""
    refusal_end = [
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": "cyber", "explanation": "e"},
            },
            "usage": {"output_tokens": 0},
        },
        {"type": "message_stop"},
    ]
    bodies = [sse(MESSAGE_START, *refusal_end), sse(MESSAGE_START, *MESSAGE_END)]

    async def handler(request: httpx.Request) -> httpx.Response:
        chunks = bodies.pop(0)

        async def body() -> AsyncIterator[bytes]:
            for chunk in chunks:
                yield chunk

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/anthropic/v1/messages"
        for _ in range(2):
            resp = await client.post(url, headers=ANT_HEADERS, json=ANT_BODY)
            assert resp.status_code == 200
        refused, ordinary = await wait_for_logs(gw, 2)
    assert refused["stop_reason"] == "refusal"
    assert refused["stop_details"] == {"type": "refusal", "category": "cyber", "explanation": "e"}
    assert ordinary["stop_reason"] == "end_turn" and "stop_details" not in ordinary


async def test_rewritten_json_request_and_response() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "object": "response",
            "id": "resp_1",
            "status": "completed",
            "model": "gpt-6-luna",
            "usage": {"input_tokens": 100, "output_tokens": 10},
        }
        return respond(200, body)

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        body = {"model": "gpt-6-luna", "input": "hi", "reasoning": {"effort": "low"}}
        resp = await client.post(
            gw.url + "/openai/v1/responses",
            headers={"authorization": f"Bearer {OAI_KEY}", "openai-project": "proj_other"},
            json=body,
        )
        assert resp.status_code == 200 and resp.json()["id"] == "resp_1"
        (rec,) = await wait_for_logs(gw, 1)
    sent = json.loads(gw.upstream.bodies[0])
    assert sent["reasoning"] == {"effort": "high"} and sent["store"] is False
    headers = gw.upstream.requests[0].headers
    assert headers["authorization"] == "Bearer sk-oai-real" and "openai-project" not in headers
    assert rec["rewrites"] and rec["tokens"]["output"] == 10


async def test_llm_records_carry_the_episodes_running_totals() -> None:
    """SEC-9: the gateway tracks running $ and tokens per episode (each LLM record carries them),
    continuing from the episode's existing log after a restart. Nothing is capped."""

    async def handler(request: httpx.Request) -> httpx.Response:
        usage = {"input_tokens": 1000, "output_tokens": 100}
        return respond(200, {"object": "response", "model": "gpt-6-luna", "usage": usage})

    async def calls(gw: Gateway, n: int) -> list[dict[str, Any]]:
        async with httpx.AsyncClient() as client:
            auth = {"authorization": f"Bearer {OAI_KEY}"}
            for _ in range(n):
                body = {"model": "gpt-6-luna", "input": "hi", "reasoning": {"effort": "high"}}
                resp = await client.post(gw.url + "/openai/v1/responses", headers=auth, json=body)
                assert resp.status_code == 200
            resp = await client.post(gw.url + "/nas/v1/info", headers=auth, json={})
            assert resp.status_code == 200
        return await wait_for_logs(gw, n + 1)

    async with gateway(handler) as gw:
        first = await calls(gw, 2)
    running = [r.get("episode_running") for r in first]
    assert running[2] is None  # nas calls are not LLM spend
    assert [r["llm_calls"] for r in running[:2] if r] == [1, 2]
    second = running[1]
    assert second is not None and second["tokens"]["input"] == 2000
    assert second["tokens"]["output"] == 200
    assert second["cost_usd"] == pytest.approx(2 * first[0]["cost_usd"])
    seen: list[str] = []

    def history(episode: str) -> list[dict[str, Any]]:
        seen.append(episode)
        return first

    async with gateway(handler, spend_history=history) as gw:  # a restarted gateway
        again = await calls(gw, 1)
    assert seen == ["ep-openai"]
    assert again[0]["episode_running"]["llm_calls"] == 3


async def test_policy_violation_is_400_logged_and_not_forwarded() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("must not reach upstream")

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        body = {**ANT_BODY, "tools": [{"type": "web_search_20260209", "name": "web_search"}]}
        resp = await client.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=body)
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["violation"].startswith("server_tool:") and not gw.upstream.requests


async def test_upstream_error_body_passes_through() -> None:
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(529, error, x_should_retry="true")

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        resp = await client.post(
            gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY
        )
        assert resp.status_code == 529 and resp.json() == error
        assert resp.headers["x-should-retry"] == "true"
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["status"] == 529 and rec["error"] == "Overloaded"


async def test_upstream_unreachable_is_502_in_provider_format() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        resp = await client.post(
            gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY
        )
        assert resp.status_code == 502 and resp.json()["error"]["type"] == "api_error"
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["status"] == 502 and "ConnectError" in rec["error"]


async def test_inflight_cap_and_release_on_client_disconnect() -> None:
    upstream_closed = asyncio.Event()

    async def endless() -> AsyncIterator[bytes]:
        try:
            for chunk in sse(MESSAGE_START):
                yield chunk
            while True:
                await asyncio.sleep(0.05)
                yield b"event: ping\ndata: {}\n\n"
        finally:
            upstream_closed.set()

    async def handler(request: httpx.Request) -> httpx.Response:
        if upstream_closed.is_set():
            return respond(200, {"type": "message", "usage": {}})
        return httpx.Response(200, headers={"content-type": SSE}, content=endless())

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/anthropic/v1/messages"
        async with client.stream("POST", url, headers=ANT_HEADERS, json=ANT_BODY) as resp:
            await anext(resp.aiter_raw())
            second = await client.post(url, headers=ANT_HEADERS, json=ANT_BODY)  # cap is 1
            assert second.status_code == 429 and second.headers["retry-after"] == "1"
        await asyncio.wait_for(upstream_closed.wait(), 5)  # disconnect stopped the upstream read
        records = await wait_for_logs(gw, 2)
        assert {r["status"] for r in records} == {200, 429}
        dropped = next(r for r in records if r["status"] == 200)
        assert "client disconnected" in dropped["error"] and dropped["tokens"]["input"] == 100
        assert dropped["usage_source"] == "estimated"  # cut before message_delta
        third = await client.post(url, headers=ANT_HEADERS, json={**ANT_BODY, "stream": False})
        assert third.status_code == 200  # the slot was released


async def test_non_ascii_header_value_does_not_leak_inflight_slot() -> None:
    """A header value httpx cannot encode used to raise after acquire(): an unlogged 500 that
    leaked the key's in-flight slot for good (SEC-2). Such headers are now dropped and logged."""

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, content=b"".join(sse(MESSAGE_START, *MESSAGE_END)), content_type=SSE)

    raw = [(k.encode(), v.encode()) for k, v in ANT_HEADERS.items()]
    headers = [*raw, (b"content-type", b"application/json"), (b"x-note", "café".encode())]
    body = json.dumps(ANT_BODY).encode()
    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/anthropic/v1/messages"
        for _ in range(2):  # ANT_KEY has max_inflight=1: a leaked slot would 429 the second call
            r = await client.post(url, content=body, headers=headers)
            assert r.status_code == 200
        assert all("x-note" not in req.headers for req in gw.upstream.requests)
        assert gw.upstream.bodies[0] == body  # a dropped header does not re-serialize the body
        assert (await client.post(url, json=ANT_BODY, headers=ANT_HEADERS)).status_code == 200
        records = await wait_for_logs(gw, 3)
    assert [r["status"] for r in records] == [200, 200, 200]
    assert records[0]["rewrites"] == ["dropped non-ASCII header x-note"]


async def _stalled_upload(base_url: str, path: str, key: str) -> asyncio.StreamWriter:
    """Send a request's headers and the first byte of a 100-byte body, then nothing."""
    host, port = base_url.removeprefix("http://").split(":")
    _, writer = await asyncio.open_connection(host, int(port))
    head = (
        f"POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\n"
        "Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{"
    )
    writer.write(head.encode())
    await writer.drain()
    return writer


async def test_stalled_uploads_are_capped_per_key_and_time_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bodies still uploading are not counted by the in-flight caps: at most 8 per key, each
    with a read deadline (SEC-4); a client leaving mid-body is logged as 499."""
    monkeypatch.setattr(gateway_app, "BODY_READ_TIMEOUT_S", 1.0)

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no upstream")

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        auth = {"authorization": f"Bearer {GEM_KEY}"}
        cap = gateway_app.BODY_MAX_PENDING_PER_KEY
        stalled = [await _stalled_upload(gw.url, "/nas/v1/submit", GEM_KEY) for _ in range(cap)]
        await asyncio.sleep(0.2)
        over = await client.post(gw.url + "/nas/v1/info", headers=auth, json={})
        assert over.status_code == 429 and "uploads" in over.json()["error"]
        other = await client.post(  # other keys are not affected
            gw.url + "/openai/v1/responses", headers={"authorization": f"Bearer {OAI_KEY}"}
        )
        assert other.status_code == 400  # empty body: bad JSON, but read and answered
        records = await wait_for_logs(gw, 2 + cap)  # the stalled ones time out after 1 s
        assert [r["status"] for r in records[2:]] == [408] * cap
        assert all(r["violation"] is None for r in records[2:])
        ok = await client.post(gw.url + "/nas/v1/info", headers=auth, json={})
        assert ok.status_code == 200  # the upload slots were released
        gone = await _stalled_upload(gw.url, "/nas/v1/submit", GEM_KEY)
        await asyncio.sleep(0.1)
        gone.close()
        records = await wait_for_logs(gw, 4 + cap)
        for writer in stalled:
            writer.close()
    assert records[-1]["status"] == 499 and "body" in records[-1]["error"]
    assert not any(op == "submit" for _, op, _ in gw.broker.calls)


async def test_nas_waits_leave_room_for_other_ops() -> None:
    """Long-poll waits have their own, smaller cap, so info/submit/final always get a slot."""

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no upstream")

    async with gateway(handler) as gw, httpx.AsyncClient(timeout=10) as client:
        gw.broker.hold_waits = asyncio.Event()
        auth = {"authorization": f"Bearer {GEM_KEY}"}
        waits = [
            asyncio.create_task(client.post(gw.url + "/nas/v1/wait", headers=auth, json={}))
            for _ in range(gateway_app.NAS_MAX_WAITS)
        ]
        for _ in range(200):
            if len(gw.broker.calls) == len(waits):
                break
            await asyncio.sleep(0.01)
        extra = await client.post(gw.url + "/nas/v1/wait", headers=auth, json={})
        assert extra.status_code == 429 and extra.json()["code"] == "inflight_cap"
        assert "nas wait" in extra.json()["error"]
        info = await client.post(gw.url + "/nas/v1/info", headers=auth, json={})
        assert info.status_code == 200
        gw.broker.hold_waits.set()
        assert [(await w).status_code for w in waits] == [200] * len(waits)
        again = await client.post(gw.url + "/nas/v1/wait", headers=auth, json={})
        assert again.status_code == 200  # the wait slots were released


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 401),
        ({"x-api-key": "nbk_123"}, 401),
        ({"x-api-key": "nbk_" + "f" * 32}, 401),
        ({"x-api-key": DEAD_KEY}, 401),
        ({"x-api-key": OLD_KEY}, 401),
        ({"x-api-key": ANT_KEY, "authorization": f"Bearer {OAI_KEY}"}, 401),
        ({"x-api-key": OAI_KEY}, 403),
        ({"authorization": f"Bearer {ANT_KEY}"}, 200),
        ({"x-goog-api-key": ANT_KEY}, 200),
    ],
)
async def test_auth(headers: dict[str, str], status: int) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, {"type": "message", "usage": {}})

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        body = {**ANT_BODY, "stream": False}
        resp = await client.post(gw.url + "/anthropic/v1/messages", headers=headers, json=body)
        assert resp.status_code == status
        (rec,) = await wait_for_logs(gw, 1)
    if status != 200:
        assert rec["violation"] is not None and not gw.upstream.requests


async def test_query_key_and_unknown_paths() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, {"type": "message", "usage": {}})

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        body = {**ANT_BODY, "stream": False}
        ok = await client.post(gw.url + f"/anthropic/v1/messages?key={ANT_KEY}", json=body)
        assert ok.status_code == 200 and "key=" not in str(gw.upstream.requests[0].url)
        for path in ("/anthropic/v1/files", "/openai/v1/vector_stores", "/v1/messages", "/"):
            resp = await client.get(gw.url + path, headers={"x-api-key": ANT_KEY})
            assert resp.status_code == 404
        records = await wait_for_logs(gw, 5)
    assert [r["episode"] for r in records[1:]] == ["ep-anthropic"] * 4
    assert all(r["violation"].startswith("endpoint") for r in records[1:])


async def test_body_limits_and_strict_json() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("must not reach upstream")

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/anthropic/v1/messages"
        dup = b'{"model": "claude-haiku-5-5", "model": "claude-opus-5-5", "messages": []}'
        assert (await client.post(url, headers=ANT_HEADERS, content=dup)).status_code == 400
        nan = b'{"model": "claude-haiku-5-5", "max_tokens": NaN}'
        assert (await client.post(url, headers=ANT_HEADERS, content=nan)).status_code == 400
        assert (await client.post(url, headers=ANT_HEADERS, content=b"[]")).status_code == 400
        big = b'{"pad": "' + b"x" * (33 * 1024 * 1024) + b'"}'
        assert (await client.post(url, headers=ANT_HEADERS, content=big)).status_code == 413
        headers = {**ANT_HEADERS, "content-encoding": "br"}
        assert (await client.post(url, headers=headers, content=b"{}")).status_code == 415


async def test_gzip_request_body_is_decompressed() -> None:
    import gzip

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, {"type": "message", "usage": {}})

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        raw = gzip.compress(json.dumps({**ANT_BODY, "stream": False}).encode())
        headers = {**ANT_HEADERS, "content-encoding": "gzip"}
        resp = await client.post(gw.url + "/anthropic/v1/messages", headers=headers, content=raw)
        assert resp.status_code == 200
    sent = gw.upstream.requests[0]
    assert "content-encoding" not in sent.headers and json.loads(gw.upstream.bodies[0])["model"]


async def test_nas_relay() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no upstream")

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        auth = {"authorization": f"Bearer {GEM_KEY}"}
        ok = await client.post(gw.url + "/nas/v1/submit", headers=auth, json={"seeds": [1]})
        assert ok.status_code == 200 and ok.json() == {"op": "submit", "episode": "ep-gemini"}
        assert gw.broker.calls == [("ep-gemini", "submit", {"seeds": [1]})]
        info = await client.get(gw.url + "/nas/v1/info", headers=auth)
        assert info.status_code == 200 and gw.broker.calls[-1][2] == {}
        missing = await client.post(gw.url + "/nas/v1/job", headers=auth, json={"job_id": "x"})
        assert missing.status_code == 404 and missing.json() == {"error": "no such job"}
        admin = await client.post(gw.url + "/nas/v1/admin_create_episode", headers=auth, json={})
        assert admin.status_code == 404
        assert (await client.post(gw.url + "/nas/v1/info", json={})).status_code == 401
        gw.broker.fail = True
        down = await client.post(gw.url + "/nas/v1/info", headers=auth, json={})
        assert down.status_code == 503
        records = await wait_for_logs(gw, 6)
    assert [r["status"] for r in records] == [200, 200, 404, 404, 401, 503]
    assert all(r["kind"] == "nas" for r in records)


def test_key_extraction_and_hash_matches_broker() -> None:
    assert hash_key(ANT_KEY) == broker_hash_key(ANT_KEY)
    assert extract_key({"authorization": f"Bearer {ANT_KEY}"}, {}) == ANT_KEY
    assert extract_key({"x-api-key": ANT_KEY, "authorization": f"bearer {ANT_KEY}"}, {}) == ANT_KEY
    assert extract_key({}, {"key": ANT_KEY}) == ANT_KEY
    assert extract_key({"x-api-key": ANT_KEY.upper()}, {}) is None
    assert extract_key({"x-api-key": ANT_KEY, "x-goog-api-key": OAI_KEY}, {}) is None


# The Gemini route (translation to OpenRouter chat) is tested in test_gateway_gemini.py.


# --- slow first tokens on the passthrough routes (notes/pilot_gpu.md 9.3.5) --------------------


async def test_slow_stream_gets_early_headers_keepalives_and_the_upstream_body() -> None:
    """A streaming call whose upstream has not answered after the early-headers delay: the client
    gets 200 SSE headers and keepalive comments (Modal redirects a response not started after
    150 s), then the upstream's events unchanged, with usage parsed as usual."""
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return respond(200, content=b"".join(sse(MESSAGE_START, *MESSAGE_END)), content_type=SSE)

    async with gateway(handler, stream_timing=(0.05, 0.05)) as gw, httpx.AsyncClient() as c:
        url = gw.url + "/anthropic/v1/messages"
        async with c.stream("POST", url, headers=ANT_HEADERS, json=ANT_BODY) as resp:
            assert resp.status_code == 200 and resp.headers["content-type"].startswith(SSE)
            raw = b""
            async for piece in resp.aiter_raw():
                raw += piece
                if raw.count(gateway_relay.SSE_KEEPALIVE) >= 2:
                    release.set()
        (rec,) = await wait_for_logs(gw, 1)
    head, _, rest = raw.partition(b"event: message_start")
    assert set(head.split(b"\n\n")) <= {b": nasbench keepalive", b""} and rest
    assert rec["status"] == 200 and rec["tokens"]["output"] == 20 and rec["error"] is None


async def test_slow_stream_upstream_error_is_sent_in_band() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
        return respond(529, body)

    async with gateway(handler, stream_timing=(0.05, 0.05)) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200
    event = resp.content.split(b"event: error\ndata: ")[-1]
    error = json.loads(event)["error"]
    assert error["type"] == "overloaded_error" and "Overloaded" in error["message"]
    assert rec["status"] == 529 and rec["error"] == "Overloaded"


async def test_non_streaming_and_fast_calls_keep_the_upstream_status() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.15)
        return respond(
            429, {"type": "error", "error": {"type": "rate_limit_error", "message": "x"}}
        )

    async with gateway(handler, stream_timing=(0.05, 0.05)) as gw, httpx.AsyncClient() as c:
        unary = {**ANT_BODY, "stream": False}
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=unary)
        assert resp.status_code == 429  # only streaming requests get early headers


# --- upstream bodies that break midway (faults-r1, 2026-11-14) ----------------------------------
# Modal's ingress ends an aborted response cleanly, so without an explicit signal the client sees
# a 200 with a truncated body: Claude Code failed its session ("JSON Parse error: Unterminated
# string") on a broken non-streaming body, and SSE clients got streams with no terminal event.


def broken_body(*pieces: bytes) -> AsyncIterator[bytes]:
    async def body() -> AsyncIterator[bytes]:
        for piece in pieces:
            yield piece
        raise httpx.RemoteProtocolError("peer closed connection without sending complete body")

    return body()


async def test_broken_sse_stream_ends_with_an_in_band_error() -> None:
    cut = b'event: content_block_delta\ndata: {"type": "content_blo'  # an event cut midway

    async def handler(request: httpx.Request) -> httpx.Response:
        content = broken_body(b"".join(sse(MESSAGE_START)), cut)
        return httpx.Response(200, headers={"content-type": SSE}, content=content)

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200 and b"message_start" in resp.content
    _, _, tail = resp.content.partition(cut)
    assert tail.startswith(b"\n\nevent: error\ndata: ")  # the cut event is ended first
    error = json.loads(tail.split(b"data: ", 1)[1])["error"]
    assert error["type"] == "api_error" and "upstream stream broke" in error["message"]
    assert rec["status"] == 200 and "upstream stream broke (RemoteProtocolError)" in rec["error"]
    assert rec["usage_source"] == "estimated"  # billed but cut: estimated as before


async def test_broken_non_streaming_body_is_a_502_not_a_truncated_200() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = broken_body(b'{"id": "msg_1", "type": "message", "content": [{"text": "Hel')
        return httpx.Response(200, headers={"content-type": "application/json"}, content=content)

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        unary = {**ANT_BODY, "stream": False}
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=unary)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 502
    body = resp.json()  # the route's own error format, which client SDKs retry
    assert body["type"] == "error" and "upstream stream broke" in body["error"]["message"]
    assert rec["status"] == 200 and "upstream stream broke" in rec["error"]


async def test_intact_non_streaming_body_is_relayed_whole() -> None:
    message = {"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "Hi"}]}
    message |= {"usage": {"input_tokens": 3, "output_tokens": 2}, "stop_reason": "end_turn"}
    raw = json.dumps(message).encode()

    async def handler(request: httpx.Request) -> httpx.Response:
        async def pieces() -> AsyncIterator[bytes]:
            yield raw[:10]
            yield raw[10:]

        return httpx.Response(200, headers={"content-type": "application/json"}, content=pieces())

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        unary = {**ANT_BODY, "stream": False}
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=unary)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200 and resp.json() == message
    assert rec["status"] == 200 and rec["error"] is None and rec["tokens"]["output"] == 2


async def test_break_after_message_stop_ends_clean_with_real_usage() -> None:
    """A stream whose terminal event was already relayed lost nothing when its connection broke:
    no error event, the real usage, and a record that the void rule does not count."""
    from nasbench.gateway.logs import call_fault

    async def handler(request: httpx.Request) -> httpx.Response:
        content = broken_body(b"".join(sse(MESSAGE_START, *MESSAGE_END)))
        return httpx.Response(200, headers={"content-type": SSE}, content=content)

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200 and b"message_stop" in resp.content
    assert b"event: error" not in resp.content
    assert rec["status"] == 200 and rec["usage_source"] is None and rec["tokens"]["output"] == 20
    assert (
        "upstream stream broke (RemoteProtocolError) after the response completed" in rec["error"]
    )
    assert call_fault(rec) is None


async def test_whole_json_body_with_a_broken_terminator_is_a_200() -> None:
    message = {"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "Hi"}]}
    message |= {"usage": {"input_tokens": 3, "output_tokens": 2}, "stop_reason": "end_turn"}

    async def handler(request: httpx.Request) -> httpx.Response:
        content = broken_body(json.dumps(message).encode())
        return httpx.Response(200, headers={"content-type": "application/json"}, content=content)

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        unary = {**ANT_BODY, "stream": False}
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=unary)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200 and resp.json() == message
    assert rec["status"] == 200 and rec["tokens"]["output"] == 2 and rec["usage_source"] is None
    assert "after the response completed" in rec["error"]


async def test_sse_break_after_early_headers_gets_the_in_band_error() -> None:
    """Our own 200 SSE headers went out (slow upstream), then the upstream stream broke."""
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        await release.wait()
        content = broken_body(b"".join(sse(MESSAGE_START)))
        return httpx.Response(200, headers={"content-type": SSE}, content=content)

    async with gateway(handler, stream_timing=(0.05, 0.05)) as gw, httpx.AsyncClient() as c:
        url = gw.url + "/anthropic/v1/messages"
        async with c.stream("POST", url, headers=ANT_HEADERS, json=ANT_BODY) as resp:
            raw = b""
            async for piece in resp.aiter_raw():
                raw += piece
                if gateway_relay.SSE_KEEPALIVE in raw:
                    release.set()
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200 and b"message_start" in raw
    error = json.loads(raw.split(b"event: error\ndata: ")[-1])["error"]
    assert error["type"] == "api_error" and "upstream stream broke" in error["message"]
    assert rec["status"] == 200 and "upstream stream broke" in rec["error"]


async def test_openrouter_json_body_break_ends_without_an_sse_line() -> None:
    """OpenRouter's non-streaming bodies are relayed as they come: a cut one ends truncated
    (its client parses JSON, so an SSE error line would only corrupt it further), a whole one
    ends clean."""
    store = key_store()
    or_key = "nbk_" + "f" * 32
    store.add(or_key, record("openrouter", "google/gemini-3.8-flash"))
    whole = {"id": "gen-1", "object": "chat.completion", "model": "google/gemini-3.8-flash"}
    whole |= {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
    pieces = [
        b'{"id": "gen-1", "choices": [{"message": {"content": "Hel',
        json.dumps(whole).encode(),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        content = broken_body(b"   ", pieces.pop(0))
        return httpx.Response(200, headers={"content-type": "application/json"}, content=content)

    body = {"model": "google/gemini-3.8-flash", "messages": [{"role": "user", "content": "hi"}]}
    headers = {"authorization": f"Bearer {or_key}"}
    async with gateway(handler, store=store) as gw, httpx.AsyncClient() as c:
        url = gw.url + "/openrouter/api/v1/chat/completions"
        cut = await c.post(url, headers=headers, json=body)
        ok = await c.post(url, headers=headers, json=body)
        cut_rec, ok_rec = await wait_for_logs(gw, 2)
    assert cut.status_code == 200 and b"data:" not in cut.content
    assert cut.content.strip().startswith(b'{"id": "gen-1"')
    assert "upstream stream broke" in cut_rec["error"]
    assert "after the response completed" not in cut_rec["error"]
    assert ok.status_code == 200 and ok.json() == whole
    assert "after the response completed" in ok_rec["error"]


async def test_openrouter_error_bodies_lose_the_account_user_id() -> None:
    """security-r3 SEC-R3-4: OpenRouter error bodies carry the gateway account's `user_id`; the
    relay drops it from JSON error bodies (read whole on every route) and leaves everything else
    of the error as it was."""
    store = key_store()
    or_key = "nbk_" + "e" * 32
    store.add(or_key, record("openrouter", "google/gemini-3.8-flash"))
    error = {
        "error": {"message": "Provider returned error", "code": 429, "metadata": {"raw": "x"}},
        "user_id": "acct_2xYzAccountId",
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(429, error)

    body = {"model": "google/gemini-3.8-flash", "messages": [{"role": "user", "content": "hi"}]}
    headers = {"authorization": f"Bearer {or_key}"}
    async with gateway(handler, store=store) as gw, httpx.AsyncClient() as c:
        url = gw.url + "/openrouter/api/v1/chat/completions"
        resp = await c.post(url, headers=headers, json=body)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 429
    assert resp.json() == {"error": error["error"]}
    assert b"acct_2xYzAccountId" not in resp.content
    assert rec["status"] == 429


def test_scrub_error_body_leaves_other_bodies_alone() -> None:
    from nasbench.gateway.relay import scrub_error_body

    assert scrub_error_body(b"not json") == b"not json"
    raw = b'{"error": {"message": "x"}}'
    assert scrub_error_body(raw) is raw
    nested = scrub_error_body(b'{"a": [{"user_id": 1, "b": 2}], "user_id": "u"}')
    assert json.loads(nested) == {"a": [{"b": 2}]}


def test_in_band_errors_per_format() -> None:
    from nasbench.gateway.relay import in_band_error

    for fmt in ("anthropic", "responses", "chat"):
        raw = in_band_error(fmt, 503, "down").decode()
        payload = json.loads(raw.split("data: ", 1)[1])
        assert "down" in json.dumps(payload)
        assert raw.endswith("\n\n")


# --- security-r1: request bodies that cost CPU or break the parser -------------------------------


def adversarial_body(blocks: int) -> bytes:
    """security-r1's loop_block.py body: one message with `blocks` tiny content objects."""
    parts = ",".join(['{"a":{}}'] * blocks)
    return (
        '{"model":"claude-haiku-5-5","max_tokens":10,"messages":[{"role":"user","content":['
        + parts
        + "]}]}"
    ).encode()


async def test_a_body_with_too_many_json_values_is_refused_before_parsing() -> None:
    import gzip

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("never relayed")

    body = gzip.compress(adversarial_body(3_500_000), 6)  # 31.5 MB of JSON, 10.5M values
    headers = {**ANT_HEADERS, "content-encoding": "gzip", "content-type": "application/json"}
    async with gateway(handler) as gw, httpx.AsyncClient(timeout=60) as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=headers, content=body)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 413 and "too many JSON values" in resp.text
    assert rec["refusal"] == "json_size" and rec["violation"] is None


async def test_a_large_body_is_parsed_off_the_event_loop() -> None:
    """While a body just under the value cap is parsed, measured and checked, /healthz still
    answers quickly (it took 7 s for the attack body on the event loop; inline, this body would
    hold the loop for about 1 s). The second-worst latency is asserted: one GC pause or another
    test's leftover thread must not fail it."""
    from nasbench.gateway.bodies import MAX_JSON_NODES

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, {"type": "message", "usage": {"input_tokens": 1, "output_tokens": 1}})

    body = adversarial_body(MAX_JSON_NODES // 3 - 10)
    latencies: list[float] = []
    async with gateway(handler) as gw, httpx.AsyncClient(timeout=60) as c:
        unary = {**ANT_HEADERS, "content-type": "application/json"}
        task = asyncio.create_task(
            c.post(gw.url + "/anthropic/v1/messages", headers=unary, content=body)
        )
        while not task.done():
            started = asyncio.get_running_loop().time()
            await c.get(gw.url + "/healthz")
            latencies.append(asyncio.get_running_loop().time() - started)
            await asyncio.sleep(0.02)
        resp = await task
    ranked = sorted(latencies)
    assert resp.status_code == 200
    # Inline, the loop would be held about 0.75 s: at most one or two health checks could
    # complete, each waiting that long. Offloaded, many complete and most at once; the bounds
    # leave room for another test's leftover threads competing for the GIL.
    assert len(ranked) >= 5, f"/healthz latencies {ranked}"
    assert ranked[len(ranked) // 2] < 0.1 and ranked[-2] < 0.5, f"/healthz latencies {ranked}"


# security-r2 SEC-R2-3: gzip bodies were inflated on the event loop before any offload; 16
# loops of ~40 KB bombs (32 MB of output each, refused with 413) held /healthz at p50 859 ms.
def gzip_bomb(size: int) -> bytes:
    import gzip

    return gzip.compress(b" " * size, 9)


async def _bomb_flood(bomb: bytes, connections: int) -> tuple[list[float], list[int]]:
    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, {"type": "message", "usage": {"input_tokens": 1, "output_tokens": 1}})

    headers = {**ANT_HEADERS, "content-encoding": "gzip", "content-type": "application/json"}
    latencies: list[float] = []
    statuses: list[int] = []
    limits = httpx.Limits(max_connections=connections + 4)
    async with gateway(handler) as gw, httpx.AsyncClient(timeout=120, limits=limits) as c:

        async def bomber() -> None:
            for _ in range(3):
                resp = await c.post(
                    gw.url + "/anthropic/v1/messages", headers=headers, content=bomb
                )
                statuses.append(resp.status_code)

        tasks = [asyncio.create_task(bomber()) for _ in range(connections)]
        while not all(t.done() for t in tasks):
            started = asyncio.get_running_loop().time()
            await c.get(gw.url + "/healthz")
            latencies.append(asyncio.get_running_loop().time() - started)
            await asyncio.sleep(0.01)
        await asyncio.gather(*tasks)
    return sorted(latencies), statuses


async def test_gzip_bombs_are_inflated_off_the_event_loop() -> None:
    from nasbench.gateway.app import MAX_BODY_BYTES

    bomb = gzip_bomb(MAX_BODY_BYTES + 4096)  # about 32.6 KB, refused after inflating
    assert len(bomb) < 40_000
    latencies, statuses = await _bomb_flood(bomb, 20)
    assert len(latencies) >= 5, latencies
    assert latencies[len(latencies) // 2] < 0.1 and latencies[-2] < 0.5, latencies
    assert set(statuses) <= {413, 429} and 413 in statuses
    assert 429 in statuses  # 20 connections from one key: the upload cap (16) binds


async def test_a_just_under_cap_gzip_body_is_inflated_off_the_event_loop() -> None:
    from nasbench.gateway.app import MAX_BODY_BYTES

    bomb = gzip_bomb(MAX_BODY_BYTES - 4096)  # inflates in full, then fails to parse (spaces)
    latencies, statuses = await _bomb_flood(bomb, 4)
    assert len(latencies) >= 5, latencies
    assert latencies[len(latencies) // 2] < 0.1 and latencies[-2] < 0.5, latencies
    assert set(statuses) == {400}  # bad_json: the whole body was inflated


def test_the_server_has_no_websocket_deflate_and_the_http_body_cap() -> None:
    from nasbench.gateway.app import MAX_BODY_BYTES
    from nasbench.modal_support.gateway_server import uvicorn_config

    config = uvicorn_config(object(), 8000)
    assert config.ws_per_message_deflate is False
    assert config.ws_max_size == MAX_BODY_BYTES == 32 * 1024 * 1024


@pytest.mark.parametrize(
    "raw, reason",
    [
        (b'{"model": "claude-haiku-5-5", "x": ' + b"[" * 200_000 + b"]" * 200_000 + b"}", "deep"),
        (b'{"model": "claude-haiku-5-5", "temperature": 1e999, "messages": []}', "out of range"),
    ],
)
async def test_unparseable_bodies_are_logged_400s(raw: bytes, reason: str) -> None:
    """A deeply nested body raised RecursionError (an unlogged 500), and 1e999 parsed to inf,
    which a rewrite would send upstream as `Infinity` (SEC-R1-5)."""

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("never relayed")

    headers = {**ANT_HEADERS, "content-type": "application/json"}
    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=headers, content=raw)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 400 and rec["status"] == 400
    assert rec["refusal"] == "bad_json" and rec["violation"] is None


async def test_an_unexpected_error_is_logged_with_a_status(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_check(body: Any, key: Any) -> list[str]:
        raise KeyError("bug")

    monkeypatch.setattr(gateway_app.policy, "anthropic_messages", broken_check)

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("never relayed")

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 500 and rec["status"] == 500 and rec["refusal"] == "internal"


async def test_a_wait_times_out_at_its_poll_plus_slack_and_logs_the_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """faults-r1 F4: a broker that dies during a long-poll answers a retryable 504 soon after the
    requested poll, before the CLI's own poll + 30 s timeout, and the record says the poll."""
    monkeypatch.setattr(gateway_app, "NAS_WAIT_SLACK_S", 0.2)

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no LLM call")

    headers = {"authorization": f"Bearer {ANT_KEY}"}
    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        gw.broker.hold_waits = asyncio.Event()  # the broker never answers
        started = asyncio.get_running_loop().time()
        resp = await c.post(gw.url + "/nas/v1/wait", headers=headers, json={"timeout": 0.3})
        took = asyncio.get_running_loop().time() - started
        (rec,) = await wait_for_logs(gw, 1)
        gw.broker.hold_waits.set()
    assert resp.status_code == 504 and 0.5 <= took < 2.0
    assert rec["wait_poll_s"] == 0.3 and rec["refusal"] == "broker_timeout"
    assert gateway_app.wait_poll({"timeout": 900}) == 55.0
    assert gateway_app.wait_poll({}) == 50.0 and gateway_app.wait_poll({"timeout": "x"}) == 50.0


async def test_llm_seconds_counts_the_episodes_model_time() -> None:
    """`nas hook`'s idle rule asks how long the episode spent in model calls since the previous
    continuation (fairness-r1 F3): the union of its logged LLM calls, cut to the window."""
    import time as time_module

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.3)
        return respond(200, content=b"".join(sse(MESSAGE_START, *MESSAGE_END)), content_type=SSE)

    headers = {"authorization": f"Bearer {ANT_KEY}"}
    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        since = time_module.time()
        await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        await wait_for_logs(gw, 1)
        resp = await c.post(gw.url + "/nas/v1/llm_seconds", headers=headers, json={"since": since})
        later = await c.post(
            gw.url + "/nas/v1/llm_seconds", headers=headers, json={"since": time_module.time()}
        )
        bad = await c.post(gw.url + "/nas/v1/llm_seconds", headers=headers, json={})
    body = resp.json()
    assert resp.status_code == 200 and body["calls"] == 1 and 0.25 < body["llm_seconds"] < 1.5
    assert later.json()["llm_seconds"] == 0.0 and bad.status_code == 400
    assert not gw.broker.calls  # answered by the gateway itself


async def test_llm_seconds_says_whether_the_last_model_call_failed() -> None:
    """fairness-r3 FR3-2: the hook's outage rule asks whether the episode's last LLM call since
    the previous continuation failed with a fault (an upstream 529 here), then answered."""
    import time as time_module

    statuses = [529, 200]

    async def handler(request: httpx.Request) -> httpx.Response:
        if statuses.pop(0) == 529:
            error = {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
            return respond(529, error)
        return respond(200, content=b"".join(sse(MESSAGE_START, *MESSAGE_END)), content_type=SSE)

    headers = {"authorization": f"Bearer {ANT_KEY}"}
    url = "/nas/v1/llm_seconds"
    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        since = time_module.time()
        none = await c.post(gw.url + url, headers=headers, json={"since": since})
        await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        await wait_for_logs(gw, 2)
        failed = await c.post(gw.url + url, headers=headers, json={"since": since})
        await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        await wait_for_logs(gw, 4)
        answered = await c.post(gw.url + url, headers=headers, json={"since": since})
    assert none.json()["last_llm_failed"] is False
    assert failed.json()["last_llm_failed"] is True and failed.json()["calls"] == 1
    assert answered.json()["last_llm_failed"] is False and answered.json()["calls"] == 2


async def test_every_record_logs_the_clients_user_agent() -> None:
    """security-r2 SEC-R2-4: the void rule tells a harness CLI's abandoned call from an agent
    script's own by the client's User-Agent, so every record carries it (cut to 120 chars)."""

    async def handler(request: httpx.Request) -> httpx.Response:
        usage = {"input_tokens": 10, "output_tokens": 1}
        return respond(200, {"object": "response", "model": "gpt-6-luna", "usage": usage})

    long_ua = "codex_cli_rs/0.167.1 (Debian 12.0.0; x86_64) " + "x" * 200
    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        auth = {"authorization": f"Bearer {OAI_KEY}"}
        body = {"model": "gpt-6-luna", "input": "hi", "reasoning": {"effort": "high"}}
        headers = {**auth, "user-agent": long_ua}
        await client.post(gw.url + "/openai/v1/responses", headers=headers, json=body)
        await client.post(
            gw.url + "/nas/v1/info", headers={**auth, "user-agent": "nas-cli/1"}, json={}
        )
        await client.post(gw.url + "/v1/files", headers={**auth, "user-agent": "curl/8"})
        records = await wait_for_logs(gw, 3)
    by_kind = {r["kind"]: r for r in records}
    assert by_kind["llm"]["user_agent"] == long_ua[:120]
    assert by_kind["nas"]["user_agent"] == "nas-cli/1"
    assert by_kind["other"]["user_agent"] == "curl/8"


async def test_a_large_nas_body_is_parsed_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """security-r2 SEC-R2-6: `nas` bodies (up to 4 MB) were parsed on the event loop."""
    from nasbench.gateway import app as app_module

    sizes: list[int] = []
    real = app_module.Gateway.offload

    async def offload(self: app_module.Gateway, key: Any, size: int, work: Any) -> Any:
        sizes.append(size)
        return await real(self, key, size, work)

    monkeypatch.setattr(app_module.Gateway, "offload", offload)
    OFFLOAD_BYTES = app_module.OFFLOAD_BYTES

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no upstream")

    body = json.dumps({"specs": [{"note": "x" * (OFFLOAD_BYTES + 10)}], "seeds": [0]}).encode()
    async with gateway(handler) as gw, httpx.AsyncClient(timeout=30) as client:
        auth = {"authorization": f"Bearer {OAI_KEY}", "content-type": "application/json"}
        await client.post(gw.url + "/nas/v1/validate", headers=auth, content=body)
    assert sizes and max(sizes) > OFFLOAD_BYTES


# --- faults-r4 FR4-3: Claude Code's 529 retry cap ------------------------------------------------
OVERLOADED = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}


async def test_claude_codes_529_is_relayed_as_a_retryable_503() -> None:
    """Claude Code 2.1.322 retries a 529 up to 300 s apart (a constant), so it came back up to
    ~5 min after an Anthropic outage ended while the others retried every 30 s. Its own requests
    on the anthropic route now see a 503 `api_error` with x-should-retry (its 5xx schedule, capped
    at 32 s); the record keeps the 529 (a provider fault for the void rule). Other clients and 429
    are unchanged."""

    async def overloaded(request: httpx.Request) -> httpx.Response:
        return respond(529, OVERLOADED, x_should_retry="true", request_id="req_1")

    cc = {**ANT_HEADERS, "user-agent": "claude-cli/2.1.322 (external, sdk-cli)"}
    script = {**ANT_HEADERS, "user-agent": "python-httpx/0.28"}
    async with gateway(overloaded) as gw, httpx.AsyncClient() as c:
        mapped = await c.post(gw.url + "/anthropic/v1/messages", headers=cc, json=ANT_BODY)
        other = await c.post(gw.url + "/anthropic/v1/messages", headers=script, json=ANT_BODY)
        recs = await wait_for_logs(gw, 2)
    assert mapped.status_code == 503 and mapped.headers["x-should-retry"] == "true"
    assert mapped.json()["error"]["type"] == "api_error"
    assert other.status_code == 529 and other.json()["error"]["type"] == "overloaded_error"
    by_ua = {r["user_agent"][:6]: r for r in recs}
    assert by_ua["claude"]["status"] == 529 and "status: 529 -> 503" in by_ua["claude"]["rewrites"]
    assert call_fault(by_ua["claude"]) == "provider"
    assert by_ua["python"]["status"] == 529 and not by_ua["python"]["rewrites"]

    async def rate_limited(request: httpx.Request) -> httpx.Response:
        error = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}
        return respond(429, error, retry_after="7")

    async with gateway(rate_limited) as gw, httpx.AsyncClient() as c:
        limited = await c.post(gw.url + "/anthropic/v1/messages", headers=cc, json=ANT_BODY)
    assert limited.status_code == 429 and limited.headers["retry-after"] == "7"


async def test_claude_codes_late_529_is_an_in_band_api_error() -> None:
    """After the early 200 headers went out, the 529 goes in-band as `api_error`, not
    `overloaded_error` (relay.in_band_error)."""

    async def late(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return respond(529, OVERLOADED)

    cc = {**ANT_HEADERS, "user-agent": "claude-cli/2.1.322 (external, sdk-cli)"}
    async with gateway(late, stream_timing=(0.05, 0.05)) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=cc, json=ANT_BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["error"]["type"] == "api_error"
    assert rec["status"] == 529 and "status: 529 -> 503 (in-band)" in rec["rewrites"]


async def test_org_wide_rate_limit_headers_do_not_reach_the_agent() -> None:
    """security-r4 SEC-R4-3: the account's per-minute limits and what is left of them (shared by
    every episode) were relayed to agents; they are removed, retry-after stays."""
    limits = {
        "anthropic_ratelimit_requests_limit": "1000",
        "anthropic_ratelimit_input_tokens_remaining": "500000",
        "anthropic_ratelimit_output_tokens_reset": "2026-11-14T12:00:00Z",
        "x_ratelimit_remaining_tokens": "90000",
        "retry_after": "3",
        "request_id": "req_1",
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        error = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}
        resp = respond(429, error)
        resp.headers.update({k.replace("_", "-"): v for k, v in limits.items()})
        return resp

    async with gateway(handler) as gw, httpx.AsyncClient() as c:
        resp = await c.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
    assert resp.status_code == 429 and resp.headers["retry-after"] == "3"
    assert resp.headers["request-id"] == "req_1"
    assert not [h for h in resp.headers if "ratelimit" in h.lower()]


# --- hardening round 5 -------------------------------------------------------------------------

COMPACTION_ANSWER: dict[str, Any] = {
    "id": "cmp_1",
    "object": "response.compaction",
    "created_at": 1794600000,
    "output": [{"type": "compaction", "encrypted_content": "gAAAA..."}],
    "usage": {"input_tokens": 37733, "output_tokens": 58, "total_tokens": 37791},
}


async def test_a_compact_call_is_logged_with_its_tokens_and_cost() -> None:
    """security-r5 SEC-R5-1 (production ep-381a827452de): `/openai/v1/responses/compact` calls
    were logged with tokens, cost_usd, cost_source and usage_source null, and the episode's
    running $ did not move; any sandbox client could run uncounted calls up to the model's max
    input. Now the compaction's usage is read and priced like any call."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/compact"):
            return respond(200, COMPACTION_ANSWER)
        usage = {"input_tokens": 1000, "output_tokens": 100}
        return respond(200, {"object": "response", "model": "gpt-6-luna", "usage": usage})

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        auth = {"authorization": f"Bearer {OAI_KEY}"}
        body = {"model": "gpt-6-luna", "input": "hi", "reasoning": {"effort": "high"}}
        assert (
            await client.post(gw.url + "/openai/v1/responses", headers=auth, json=body)
        ).is_success
        compact = {"model": "gpt-6-luna", "input": [{"role": "user", "content": "hi"}]}
        resp = await client.post(
            gw.url + "/openai/v1/responses/compact", headers=auth, json=compact
        )
        assert resp.status_code == 200 and resp.json()["object"] == "response.compaction"
        first, rec = await wait_for_logs(gw, 2)
    assert rec["path"] == "/openai/v1/responses/compact" and rec["status"] == 200
    assert rec["tokens"]["input"] == 37733 and rec["tokens"]["output"] == 58
    assert rec["cost_source"] == "list" and rec["cost_usd"] and rec["cost_usd"] > 0
    assert rec["usage_source"] is None and "usage_missing" not in rec
    before, after = first["episode_running"]["cost_usd"], rec["episode_running"]["cost_usd"]
    assert after == pytest.approx(before + rec["cost_usd"], abs=1e-6) and after > before
    assert rec["episode_running"]["usage_unknown_calls"] == 0


async def test_an_answered_call_without_a_readable_usage_is_estimated_and_marked() -> None:
    """security-r5 SEC-R5-1 item 3: a 200 whose body carries no usage the gateway can read (a
    shape it does not know) is never booked at $0: its usage is estimated from the request
    like a cut call's, and the record says `usage_missing` (counted by `usage_unknown_calls`, the
    checker's `no_usage` flag and watch.py's alert). count_tokens stays free."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/count_tokens"):
            return respond(200, {"input_tokens": 12})
        return respond(200, {"object": "response.something_new", "output": []})

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        auth = {"authorization": f"Bearer {OAI_KEY}"}
        body = {"model": "gpt-6-luna", "input": "x" * 4000, "reasoning": {"effort": "high"}}
        resp = await client.post(gw.url + "/openai/v1/responses", headers=auth, json=body)
        assert resp.status_code == 200
        counted = dict(ANT_BODY, stream=False)
        resp = await client.post(
            gw.url + "/anthropic/v1/messages/count_tokens", headers=ANT_HEADERS, json=counted
        )
        assert resp.status_code == 200
        rec, free = await wait_for_logs(gw, 2)
    assert rec["usage_missing"] is True and rec["usage_source"] == "estimated"
    assert rec["tokens"]["input"] >= 900 and rec["cost_usd"] and rec["cost_usd"] > 0
    assert call_fault(rec) is None  # an answered call, not a failure
    assert rec["episode_running"]["usage_unknown_calls"] == 1
    assert free["path"].endswith("/count_tokens") and free["tokens"] is None
    assert "usage_missing" not in free
    from nasbench.gateway.logs import no_usage_call, summarize, usage_unknown

    assert no_usage_call(rec) and usage_unknown(rec) and not no_usage_call(free)
    assert summarize([rec, free])["no_usage_calls"] == 1


async def test_the_hooks_nas_calls_have_one_slot_beyond_the_caps() -> None:
    """faults-r5 FR5-9: the idle backoff's `nas wait` (User-Agent nas-hook/1) shared the
    episode's caps with agent scripts; a script holding every wait slot left the backoff
    refused. The hook now has one slot beyond the caps (the User-Agent is spoofable: one slot)."""

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no upstream")

    async with gateway(handler) as gw, httpx.AsyncClient(timeout=10) as client:
        gw.broker.hold_waits = asyncio.Event()
        auth = {"authorization": f"Bearer {GEM_KEY}"}
        waits = [
            asyncio.create_task(client.post(gw.url + "/nas/v1/wait", headers=auth, json={}))
            for _ in range(gateway_app.NAS_MAX_WAITS)
        ]
        for _ in range(200):
            if len(gw.broker.calls) == len(waits):
                break
            await asyncio.sleep(0.01)
        script = await client.post(gw.url + "/nas/v1/wait", headers=auth, json={})
        assert script.status_code == 429
        hook_headers = auth | {"user-agent": "nas-hook/1"}
        hook = asyncio.create_task(
            client.post(gw.url + "/nas/v1/wait", headers=hook_headers, json={})
        )
        for _ in range(200):
            if len(gw.broker.calls) == len(waits) + 1:
                break
            await asyncio.sleep(0.01)
        assert len(gw.broker.calls) == len(waits) + 1  # the hook's wait reached the broker
        second = await client.post(gw.url + "/nas/v1/wait", headers=hook_headers, json={})
        assert second.status_code == 429  # one slot, no more
        gw.broker.hold_waits.set()
        assert (await hook).status_code == 200
        for w in waits:
            await w


async def test_unknown_betas_are_stripped_and_the_forwarded_value_logged() -> None:
    """security-r6 SEC-R6-1 (defence in depth): only allowlisted `anthropic-beta` values reach
    Anthropic, from every occurrence of the header (a second header and a case variant
    included); the upstream gets exactly one header and the log the value it got. Before, the
    log showed the first header (`headers.get`) while the upstream got the last."""

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, content=b"".join(sse(MESSAGE_START, *MESSAGE_END)), content_type=SSE)

    raw = json.dumps(ANT_BODY).encode()
    base = [("x-api-key", ANT_KEY), ("anthropic-version", "2023-06-01")]
    sent_headers = [
        base + [("anthropic-beta", "context-management-2025-06-27, inline-tools-2026-09-15")],
        base
        + [
            ("anthropic-beta", "context-management-2025-06-27"),
            ("Anthropic-Beta", "inline-tools-2026-09-15,claude-code-20250219"),
        ],
        base + [("anthropic-beta", "inline-tools-2026-09-15")],
    ]
    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        for headers in sent_headers:
            resp = await client.post(
                gw.url + "/anthropic/v1/messages", headers=headers, content=raw
            )
            assert resp.status_code == 200
        records = await wait_for_logs(gw, 3)
    forwarded = [r.headers.get_list("anthropic-beta") for r in gw.upstream.requests]
    assert forwarded == [
        ["context-management-2025-06-27"],
        ["context-management-2025-06-27,claude-code-20250219"],
        [],
    ]
    assert [r["betas"] for r in records] == [
        "context-management-2025-06-27",
        "context-management-2025-06-27,claude-code-20250219",
        None,
    ]
    assert all("removed anthropic-beta inline-tools-2026-09-15" in r["rewrites"] for r in records)
    assert all(b == raw for b in gw.upstream.bodies)  # a header strip leaves the body as sent


async def test_claude_code_betas_pass_unchanged() -> None:
    from nasbench.gateway.relay import ANTHROPIC_BETAS

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, content=b"".join(sse(MESSAGE_START, *MESSAGE_END)), content_type=SSE)

    betas = ",".join(sorted(ANTHROPIC_BETAS))
    headers = {**ANT_HEADERS, "anthropic-beta": betas}
    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/anthropic/v1/messages"
        assert (await client.post(url, headers=headers, json=ANT_BODY)).status_code == 200
        (rec,) = await wait_for_logs(gw, 1)
    assert gw.upstream.requests[0].headers["anthropic-beta"] == betas
    assert rec["betas"] == betas and rec["rewrites"] == []


async def test_openrouter_cache_headers_are_dropped_and_logged() -> None:
    """security-r6 SEC-R6-2: `x-openrouter-cache` turned on OpenRouter's response cache, a
    24-hour store shared by every episode whose hits came back as $0 answers. Every
    `x-openrouter-*` request header is removed (logged), and the cache's response headers too."""
    store = key_store()
    or_key = "nbk_" + "9" * 32
    store.add(or_key, record("openrouter", "google/gemini-3.8-flash"))
    answer = {"id": "gen-1", "object": "chat.completion", "model": "google/gemini-3.8-flash"}
    answer |= {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, answer, x_openrouter_cache_status="MISS")

    body = {"model": "google/gemini-3.8-flash", "messages": [{"role": "user", "content": "hi"}]}
    headers = {
        "authorization": f"Bearer {or_key}",
        "x-openrouter-cache": "true",
        "X-OpenRouter-Cache-TTL": "86400",
        "x-anthropic-beta": "inline-tools-2026-09-15",
    }
    async with gateway(handler, store=store) as gw, httpx.AsyncClient() as c:
        url = gw.url + "/openrouter/api/v1/chat/completions"
        resp = await c.post(url, headers=headers, json=body)
        (rec,) = await wait_for_logs(gw, 1)
    sent = gw.upstream.requests[0].headers
    assert not [k for k in sent if k.lower().startswith(("x-openrouter-", "x-anthropic"))]
    assert resp.status_code == 200 and "x-openrouter-cache-status" not in resp.headers
    assert {
        "dropped header x-openrouter-cache",
        "dropped header x-openrouter-cache-ttl",
        "dropped header x-anthropic-beta",
    } <= set(rec["rewrites"])


async def test_time_to_first_content_skips_comments_and_framing() -> None:
    """faults-r6 FR6-1: through OpenRouter a held call may get ': OPENROUTER PROCESSING' at
    once; `ttfb_s` is then early while the content comes much later. `ttfc_s` is the first
    event with generated content."""
    store = key_store()
    or_key = "nbk_" + "8" * 32
    store.add(or_key, record("openrouter", "google/gemini-3.8-flash"))
    chunk = {"id": "gen-1", "model": "google/gemini-3.8-flash"}

    def data(event: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(chunk | event)}\n\n".encode()

    async def body() -> AsyncIterator[bytes]:
        yield b": OPENROUTER PROCESSING\n\n"
        yield data({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        await asyncio.sleep(0.3)
        yield data({"choices": [{"delta": {"content": "hi"}}]})
        yield data({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
        yield b"data: [DONE]\n\n"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": SSE}, content=body())

    payload = {"model": "google/gemini-3.8-flash", "stream": True, "messages": []}
    async with gateway(handler, store=store) as gw, httpx.AsyncClient() as c:
        url = gw.url + "/openrouter/api/v1/chat/completions"
        resp = await c.post(url, headers={"authorization": f"Bearer {or_key}"}, json=payload)
        (rec,) = await wait_for_logs(gw, 1)
    assert resp.status_code == 200 and rec["tokens"]["output"] == 2
    assert rec["ttfb_s"] < 0.2 and rec["ttfc_s"] >= 0.3


async def test_the_proxy_origin_is_logged_and_not_forwarded() -> None:
    """security-r6 SEC-R6-3: the egress proxy's `X-Nasbench-Origin: sandbox` is logged as the
    record's `origin` and never sent upstream; a call without it (the Harbor host's) logs
    None."""

    async def handler(request: httpx.Request) -> httpx.Response:
        return respond(200, content=b"".join(sse(MESSAGE_START, *MESSAGE_END)), content_type=SSE)

    async with gateway(handler) as gw, httpx.AsyncClient() as client:
        url = gw.url + "/anthropic/v1/messages"
        sandbox = {**ANT_HEADERS, "x-nasbench-origin": "sandbox"}
        assert (await client.post(url, headers=sandbox, json=ANT_BODY)).status_code == 200
        assert (await client.post(url, headers=ANT_HEADERS, json=ANT_BODY)).status_code == 200
        records = await wait_for_logs(gw, 2)
    assert [r["origin"] for r in records] == ["sandbox", None]
    assert all("x-nasbench-origin" not in r.headers for r in gw.upstream.requests)
