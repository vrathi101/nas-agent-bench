"""OpenAI Responses WebSocket relay (Codex's transport): real local server, fake upstream socket."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any

import pytest
import uvicorn
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK, InvalidStatus
from websockets.frames import Close

from nasbench.gateway.app import WS_MAX_PER_KEY, create_app
from nasbench.gateway.keys import InMemoryKeyStore, hash_key
from nasbench.gateway.logs import MemoryLogSink

KEY = "nbk_" + "a" * 32
ANT_KEY = "nbk_" + "b" * 32
CAP_KEY = "nbk_" + "c" * 32
SANDBOX_KEY = "nbk_" + "5" * 32  # a split episode's nas-only key (hardening key split)
HOST_KEY = "nbk_" + "6" * 32  # the same episode's LLM-only key


class FakeUpstream:
    """Answers each response.create with response.created + response.completed, unless the
    request's metadata says `hold` (then it never answers)."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.handshake_headers = [("x-request-id", "req_ws")]
        self.closed = False

    async def send(self, message: str) -> None:
        body = json.loads(message)
        self.sent.append(body)
        if body.get("metadata", {}).get("hold"):
            return
        rid = f"resp_{len(self.sent)}"
        await self.queue.put(json.dumps({"type": "response.created", "response": {"id": rid}}))
        usage = {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 40},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 2},
        }
        done = {"id": rid, "status": "completed", "model": body["model"], "usage": usage}
        await self.queue.put(json.dumps({"type": "response.completed", "response": done}))

    async def recv(self) -> str | bytes:
        message = await self.queue.get()
        if message is None:
            raise ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True)
        return message

    async def close(self) -> None:
        self.closed = True
        await self.queue.put(None)


class NoBroker:
    async def agent_op(self, episode_id: str, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("unused")


@dataclass
class Setup:
    url: str
    logs: MemoryLogSink
    store: InMemoryKeyStore
    upstreams: list[FakeUpstream] = field(default_factory=lambda: [])
    connects: list[dict[str, str]] = field(default_factory=lambda: [])

    async def wait_logs(self, n: int) -> list[dict[str, Any]]:
        """The first `n` call records (each socket's own lifecycle record, `ws`, left out)."""
        for _ in range(200):
            if len(self.calls()) >= n:
                break
            await asyncio.sleep(0.01)
        return self.calls()

    def calls(self) -> list[dict[str, Any]]:
        return [r for r in self.logs.records if "ws" not in r]

    async def sessions(self, n: int) -> list[dict[str, Any]]:
        for _ in range(200):
            if sum("ws" in r for r in self.logs.records) >= n:
                break
            await asyncio.sleep(0.01)
        return [r for r in self.logs.records if "ws" in r]


@pytest.fixture
async def setup() -> AsyncGenerator[Setup]:
    store = InMemoryKeyStore()
    base = {"effort": "high", "max_inflight": 8, "expires_utc": "2099-01-01T00:00:00Z"}
    store.add(KEY, {"episode_id": "ep-1", "route": "openai", "model": "gpt-6-luna", **base})
    store.add(ANT_KEY, {"episode_id": "ep-2", "route": "anthropic", "model": "m", **base})
    capped = {**base, "max_inflight": 1}
    store.add(CAP_KEY, {"episode_id": "ep-3", "route": "openai", "model": "gpt-6-luna", **capped})
    split = {"episode_id": "ep-4", "route": "openai", "model": "gpt-6-luna", **base}
    store.add(SANDBOX_KEY, {**split, "scope": "nas"})
    store.add(HOST_KEY, {**split, "scope": "llm"})
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    state = Setup(url=f"ws://127.0.0.1:{sock.getsockname()[1]}", logs=MemoryLogSink(), store=store)

    async def fake_connect(url: str, headers: Mapping[str, str]) -> FakeUpstream:
        assert url == "wss://api.openai.com/v1/responses"
        state.connects.append(dict(headers))
        state.upstreams.append(FakeUpstream())
        return state.upstreams[-1]

    app = create_app(
        store,
        NoBroker(),
        {"openai": "sk-real"},
        state.logs,
        ws_connect=fake_connect,
        key_cache_ttl_s=0,
    )
    config = uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    yield state
    server.should_exit = True
    await task


@contextlib.asynccontextmanager
async def ws(setup: Setup, **headers: str) -> AsyncGenerator[ClientConnection]:
    named = {k.replace("_", "-"): v for k, v in headers.items()}
    async with connect(setup.url + "/openai/v1/responses", additional_headers=named) as conn:
        yield conn


def create(**extra: Any) -> str:
    body = {"type": "response.create", "model": "gpt-6-luna", "store": False}
    return json.dumps({**body, "reasoning": {"effort": "high"}, "input": [], **extra})


async def receive(conn: ClientConnection) -> dict[str, Any]:
    return json.loads(await asyncio.wait_for(conn.recv(), 5))


async def test_ws_relays_checks_and_logs(setup: Setup) -> None:
    auth = f"Bearer {KEY}"
    codex_ua = "codex_cli_rs/0.167.1 (Debian 12.0.0; x86_64)"
    beta = "responses_websockets=2026-02-06"
    async with ws(setup, authorization=auth, openai_beta=beta, user_agent=codex_ua) as c:
        assert c.response is not None and c.response.headers["x-request-id"] == "req_ws"
        await c.send(create(generate=False))
        assert (await receive(c))["type"] == "response.created"
        assert (await receive(c))["type"] == "response.completed"
        await c.send(create(previous_response_id="resp_1", reasoning={"effort": "low"}))
        await receive(c)
        await receive(c)
        await c.send(create(tools=[{"type": "web_search"}]))
        error = await receive(c)
        assert error["type"] == "error" and error["status"] == 400
        assert error["error"]["code"] == "server_tool"
        await c.send(create(model="gpt-6-astra"))
        assert (await receive(c))["error"]["code"] == "model"
        await c.send(json.dumps({"type": "session.update"}))
        assert (await receive(c))["error"]["code"] == "ws_event"
        await c.send("not json")
        assert (await receive(c))["error"]["code"] == "bad_json"
        await c.send(create()[:-1] + ', "model": "gpt-6-astra"}')  # duplicate key smuggling
        assert (await receive(c))["error"]["code"] == "bad_json"
    records = await setup.wait_logs(7)
    (upstream,) = setup.upstreams
    assert len(upstream.sent) == 2  # refused messages never reach the provider
    assert upstream.sent[1]["reasoning"]["effort"] == "high"
    assert upstream.sent[1]["previous_response_id"] == "resp_1"
    sent_headers = {k.lower(): v for k, v in setup.connects[0].items()}
    assert sent_headers["authorization"] == "Bearer sk-real"
    assert sent_headers["openai-beta"] == "responses_websockets=2026-02-06"
    assert not any(k.startswith("sec-websocket") for k in sent_headers)
    for _ in range(100):
        if upstream.closed:
            break
        await asyncio.sleep(0.01)
    assert upstream.closed
    assert [r["status"] for r in records] == [200, 200, 400, 400, 400, 400, 400]
    ok = records[0]
    assert ok["transport"] == "ws" and ok["episode"] == "ep-1"
    assert {r["user_agent"] for r in records} == {codex_ua}  # the handshake's (SEC-R2-4)
    assert ok["tokens"] == {
        "input": 100,
        "cached_read": 60,
        "cache_write": 40,
        "cache_write_1h": 0,
        "output": 5,
        "reasoning": 2,
    }
    assert ok["cost_usd"] == pytest.approx((60 * 0.01 + 40 * 0.125 + 5 * 0.5) / 1e6)
    assert records[1]["rewrites"] == ["reasoning.effort: 'low' -> 'high'"]
    assert records[2]["violation"].startswith("server_tool")


async def test_ws_response_cut_by_the_client_is_estimated(setup: Setup) -> None:
    """Codex SIGINTed at the deadline mid-response: the pending call is logged 499 with an
    estimate (its prompt continues the previous response on this socket)."""
    async with ws(setup, authorization=f"Bearer {KEY}") as c:
        await c.send(create())
        await receive(c)
        await receive(c)
        held = create(previous_response_id="resp_1", metadata={"hold": True}, input=["x" * 400])
        await c.send(held)
        for _ in range(100):  # until the upstream has the held request
            if len(setup.upstreams[0].sent) == 2:
                break
            await asyncio.sleep(0.01)
    first, cut = await setup.wait_logs(2)
    assert first["usage_source"] is None and first["tokens"]["input"] == 100
    assert cut["status"] == 499 and cut["usage_source"] == "estimated"
    # 400 + 4 ("high") characters ~ 101 new tokens on top of the previous 100-token prompt.
    assert cut["tokens"]["input"] == 201 and cut["tokens"]["cached_read"] == 100
    assert cut["cost_usd"] is not None and cut["cost_usd"] > 0


@pytest.mark.parametrize("key", [None, "nbk_" + "f" * 32, ANT_KEY])
async def test_ws_refuses_bad_keys(setup: Setup, key: str | None) -> None:
    headers = {"authorization": f"Bearer {key}"} if key else {}
    with pytest.raises((InvalidStatus, ConnectionClosed)):
        async with ws(setup, **headers) as c:
            await c.recv()
    records = await setup.wait_logs(1)
    assert not setup.upstreams and records[0]["violation"] is not None


@pytest.mark.parametrize("placement", ["authorization", "x-api-key", "x-goog-api-key", "query"])
async def test_ws_refuses_the_sandbox_key(setup: Setup, placement: str) -> None:
    """A split episode's nas-only key gets no relay: one in-band error event with status 403
    (Modal's ingress turns a refused upgrade into a 500, `app.refuse_ws_in_band`), a 1008
    close, nothing reaches the provider, and the attempt is logged as a violation (hardening
    key split)."""
    url = setup.url + "/openai/v1/responses"
    headers: dict[str, str] = {}
    if placement == "query":
        url += f"?key={SANDBOX_KEY}"
    elif placement == "authorization":
        headers["authorization"] = f"Bearer {SANDBOX_KEY}"
    else:
        headers[placement] = SANDBOX_KEY
    async with connect(url, additional_headers=headers) as c:
        error = await receive(c)
        assert error["type"] == "error" and error["status"] == 403
        assert error["error"]["code"] == "key_scope"
        with pytest.raises(ConnectionClosed) as closed:
            await c.send(create())
            await c.recv()
    assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008
    (rec,) = await setup.wait_logs(1)
    assert not setup.upstreams and not setup.connects
    assert rec["refusal"] == "key_scope" and rec["status"] == 403
    assert str(rec["violation"]).startswith("key_scope:") and rec["key_scope"] == "nas"
    assert rec["episode"] == "ep-4" and rec["kind"] == "other"


async def test_ws_relays_the_host_key(setup: Setup) -> None:
    async with ws(setup, authorization=f"Bearer {HOST_KEY}") as c:
        await c.send(create())
        assert (await receive(c))["type"] == "response.created"
        assert (await receive(c))["type"] == "response.completed"
    (rec,) = await setup.wait_logs(1)
    assert rec["status"] == 200 and rec["key_scope"] == "llm" and rec["episode"] == "ep-4"
    sessions = await setup.sessions(1)
    assert sessions[0]["key_scope"] == "llm"


async def test_ws_inflight_cap(setup: Setup) -> None:
    async with ws(setup, authorization=f"Bearer {CAP_KEY}") as c:
        await c.send(create(metadata={"hold": "1"}))  # the upstream keeps this one open
        await c.send(create())
        error = await receive(c)
        assert error["status"] == 429 and error["error"]["code"] == "inflight_cap"
    records = await setup.wait_logs(2)
    assert len(setup.upstreams[0].sent) == 1
    assert sorted(r["status"] for r in records) == [429, 499]  # held call closed with the socket


async def test_ws_connections_capped_per_key(setup: Setup) -> None:
    """Open sockets do not count against the in-flight cap, so they have their own (SEC-4)."""
    async with contextlib.AsyncExitStack() as stack:
        auth = {"authorization": f"Bearer {KEY}"}
        conns = [await stack.enter_async_context(ws(setup, **auth)) for _ in range(WS_MAX_PER_KEY)]
        with pytest.raises(InvalidStatus) as refused:
            await stack.enter_async_context(ws(setup, **auth))
        assert refused.value.response.status_code == 403
        async with ws(setup, authorization=f"Bearer {CAP_KEY}") as other:  # other keys unaffected
            await other.send(create())
            assert (await receive(other))["type"] == "response.created"
        await conns[0].close()
        for _ in range(100):  # the server side of the closed socket finishes asynchronously
            try:
                await stack.enter_async_context(ws(setup, **auth))
                break
            except InvalidStatus:
                await asyncio.sleep(0.02)
        else:
            raise AssertionError("closing a socket did not free its slot")
    refusal = next(r for r in setup.logs.records if r["status"] == 429)
    assert refusal["violation"].startswith("ws_cap") and refusal["episode"] == "ep-1"
    assert len(setup.upstreams) == WS_MAX_PER_KEY + 2  # no upstream socket for the refused one


async def test_ws_stops_when_key_is_revoked(setup: Setup) -> None:
    """A socket opened before the episode closed must not keep calling the model (SEC-5)."""
    async with ws(setup, authorization=f"Bearer {KEY}") as c:
        await c.send(create())
        await receive(c)
        assert (await receive(c))["type"] == "response.completed"
        record = dict(await setup.store.get(hash_key(KEY)) or {})
        setup.store.add(KEY, {**record, "revoked": True})  # the broker closed the episode
        await c.send(create())
        error = await receive(c)
        assert error["status"] == 401 and error["error"]["code"] == "auth"
        with pytest.raises(ConnectionClosed):
            await receive(c)
        assert c.close_code == 1008
    assert len(setup.upstreams[0].sent) == 1
    records = await setup.wait_logs(2)
    assert [r["status"] for r in records] == [200, 401]
    assert records[1]["violation"].startswith("auth") and records[1]["episode"] == "ep-1"


async def test_ws_lifecycle_is_logged_and_an_upstream_close_is_the_providers(
    setup: Setup,
) -> None:
    """faults-r1 F2: Codex's socket was recycled by OpenAI at exactly 60 minutes and the gateway
    logged nothing about why. Each socket now gets a lifecycle record, and a call cut by the
    upstream closing the socket is a provider fault (502), not the client's (499)."""
    from nasbench.gateway.logs import call_fault

    async with ws(setup, authorization=f"Bearer {KEY}") as c:
        await c.send(create())
        await receive(c)
        await receive(c)
        await c.send(create(metadata={"hold": True}))
        for _ in range(100):
            if len(setup.upstreams[0].sent) == 2:
                break
            await asyncio.sleep(0.01)
        upstream = setup.upstreams[0]
        await upstream.queue.put(None)  # OpenAI closes the socket (1000) mid-response
        with pytest.raises(ConnectionClosed):
            await receive(c)
    first, cut = await setup.wait_logs(2)
    assert first["status"] == 200 and call_fault(first) is None
    assert cut["status"] == 502 and "upstream websocket closed mid-response" in cut["error"]
    assert call_fault(cut) == "provider"
    (session,) = await setup.sessions(1)
    assert session["kind"] == "other" and session["status"] == 101 and session["latency_s"] > 0
    assert session["ws"] == {"closed_by": "upstream", "close_code": 1000, "close_reason": "",
                             "calls": 2}  # fmt: skip
    async with ws(setup, authorization=f"Bearer {KEY}") as c:
        await c.send(create())
        await receive(c)
        await receive(c)
    sessions = await setup.sessions(2)
    assert sessions[-1]["ws"]["closed_by"] == "client" and sessions[-1]["ws"]["calls"] == 1


@pytest.mark.parametrize(
    "path", ["/openai/v1/responses/", "/openai/v1/responses/compact", "/anthropic/v1/messages"]
)
async def test_ws_on_an_unknown_path_is_logged_and_refused(setup: Setup, path: str) -> None:
    """security-r8 SEC-R8-6: a WebSocket upgrade on any path but the Responses socket was
    refused by the framework before the gateway saw it (Modal's ingress then answered 500) and
    never logged; now it is a logged 404 `endpoint` violation attributed to the key's episode,
    refused in-band with a 1008 close."""
    async with connect(
        setup.url + path, additional_headers={"authorization": f"Bearer {SANDBOX_KEY}"}
    ) as c:
        error = await receive(c)
        assert error["type"] == "error" and error["status"] == 404
        assert error["error"]["code"] == "endpoint"
        with pytest.raises(ConnectionClosed) as closed:
            await c.recv()
    assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008
    (rec,) = await setup.wait_logs(1)
    assert not setup.upstreams and not setup.connects
    assert rec["status"] == 404 and rec["refusal"] == "endpoint" and rec["kind"] == "other"
    assert str(rec["violation"]).startswith("endpoint:") and rec["episode"] == "ep-4"
    assert rec["path"] == path and rec["transport"] == "ws"
