"""Terminus-2's own HTTP client per episode and its no-event watchdog (soak-r7 SOAK-R7-1).

LiteLLM 1.97 caches one async HTTP client per provider for every caller in the process, for
`_DEFAULT_TTL_FOR_HTTPX_CLIENTS` (3600 s). The first call after the TTL builds a new client and
evicts the old one, whose `AsyncHTTPHandler.__del__` closes its aiohttp session: a stream still
being read on it (another trial's) was cut and then never returned or raised (soak-r7-2h, Grok
4.7, 60 minutes lost). These tests run the real `litellm.acompletion` / `litellm.aresponses`
against a local SSE server with the TTL shortened to 1 s, as scratch/soak-r7/repro_client_ttl.py
did: a GatewayLiteLLM stream in flight across a replacement must finish, on OpenRouter chat and
on the OpenAI Responses route (and the Anthropic route stays unaffected); the shared-client path
itself is shown to hang, so the test notices if LiteLLM changes. A stream that goes silent
raises HarnessStreamStall within the watchdog's limit.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import litellm
import pytest
from aiohttp import web
from litellm.llms.custom_httpx import http_handler
from tenacity import wait_none

from nasbench.agents.terminus_llm import GatewayLiteLLM, HarnessStreamStall
from tests.test_agents_terminus_llm import ANTHROPIC_REPLY, llm_for, responses_reply

CHUNKS = 16  # events of the slow stream
CHUNK_GAP_S = 0.25  # 4 s in all: longer than the shortened TTL plus the second call
TTL_S = 1.0


def _sse(event: dict[str, Any]) -> bytes:
    name = f"event: {event['type']}\n" if "type" in event else ""
    return f"{name}data: {json.dumps(event)}\n\n".encode()


def chat_events(n: int) -> list[dict[str, Any]]:
    base: dict[str, Any] = {
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
    }
    out: list[dict[str, Any]] = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}}]}
    ]
    out += [
        {**base, "choices": [{"index": 0, "delta": {"content": f"t{i} "}, "finish_reason": None}]}
        for i in range(n)
    ]
    usage = {"prompt_tokens": 10, "completion_tokens": n, "total_tokens": 10 + n}
    out.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    out.append({**base, "choices": [], "usage": usage})
    return out


def responses_events(n: int) -> list[dict[str, Any]]:
    answer = responses_reply(1)
    started = {**answer, "status": "in_progress", "output": [], "usage": None}
    out: list[dict[str, Any]] = [
        {"type": "response.created", "sequence_number": 0, "response": started}
    ]
    out += [
        {"type": "response.in_progress", "sequence_number": i + 1, "response": started}
        for i in range(n)
    ]
    out.append({"type": "response.completed", "sequence_number": n + 1, "response": answer})
    return out


def anthropic_events(n: int) -> list[dict[str, Any]]:
    start = {**ANTHROPIC_REPLY, "content": [], "stop_reason": None}
    out: list[dict[str, Any]] = [
        {"type": "message_start", "message": start},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ]
    out += [
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x"}}
        for _ in range(n)
    ]
    out += [
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": n},
        },
        {"type": "message_stop"},
    ]
    return out


class SlowServer:
    """A local SSE server for the three wire formats: a request whose last user text is "A"
    streams CHUNKS events CHUNK_GAP_S apart; "stall" sends its first event and then nothing
    (the connection stays open); any other request answers at once. `closed` records the
    streams the client closed early."""

    def __init__(self) -> None:
        self.closed: list[str] = []
        self.url = ""
        self._runner: web.AppRunner | None = None

    @staticmethod
    def _tag(body: dict[str, Any]) -> str:
        items = body.get("messages") or body.get("input") or []
        last = items[-1] if items else {}
        content = last.get("content") if isinstance(last, dict) else None
        if isinstance(content, list) and content:
            content = content[-1].get("text")
        return str(content)

    async def handle(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        tag = self._tag(body)
        path = request.path
        slow = tag in ("A", "stall")
        n = CHUNKS if slow else 2
        if path.endswith("/responses"):
            events = responses_events(n)
        elif path.endswith("/chat/completions"):
            events = chat_events(n)
        else:
            events = anthropic_events(n)
        response = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await response.prepare(request)
        try:
            for i, event in enumerate(events):
                await response.write(_sse(event))
                if tag == "stall" and i == 1:  # silent, the connection open, until the client goes
                    while request.transport is not None and not request.transport.is_closing():
                        await asyncio.sleep(0.05)
                    self.closed.append(tag)
                    return response
                if slow:
                    await asyncio.sleep(CHUNK_GAP_S)
            if not path.endswith("/messages"):
                await response.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            self.closed.append(tag)
            raise
        return response

    async def __aenter__(self) -> SlowServer:
        app = web.Application()
        app.router.add_post("/{tail:.*}", self.handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # pyright: ignore
        self.url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._runner is not None:
            await self._runner.cleanup()


@pytest.fixture(autouse=True)
def short_ttl(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """LiteLLM's shared clients expire after TTL_S (the only change from production)."""
    monkeypatch.setattr(http_handler, "_DEFAULT_TTL_FOR_HTTPX_CLIENTS", TTL_S)
    cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if cache is not None:
        cache.flush_cache()
    yield
    if cache is not None:
        cache.flush_cache()


async def other_trial_call(url: str, model: str) -> None:
    """Another trial's call on the same provider, on LiteLLM's shared client (no `client=`):
    after the TTL it builds a new shared client and evicts the old one."""
    if model.startswith("openai/"):
        stream: Any = await litellm.aresponses(
            model=model, api_base=f"{url}/openai/v1", api_key="k", input="B", stream=True
        )
    elif model.startswith("openrouter/"):
        stream = await litellm.acompletion(
            model=model,
            api_base=f"{url}/openrouter/api/v1",
            api_key="k",
            messages=[{"role": "user", "content": "B"}],
            stream=True,
        )
    else:
        stream = await litellm.acompletion(
            model=model,
            api_base=f"{url}/anthropic",
            api_key="k",
            messages=[{"role": "user", "content": "B"}],
            stream=True,
            max_tokens=10,
        )
    async for _ in stream:
        pass


async def stream_across_a_replacement(
    tmp_path: Path, model: str, shared_first: bool
) -> tuple[float, SlowServer]:
    """Stream A through GatewayLiteLLM; a shared-client call made before it (`shared_first`)
    and one after the TTL expired (the replacement). Returns A's duration."""
    async with SlowServer() as server:
        llm = llm_for(tmp_path, server.url, model)
        if shared_first:
            await other_trial_call(server.url, model)
        t0 = time.monotonic()
        task = asyncio.create_task(llm.call("A"))
        await asyncio.sleep(TTL_S + 0.5)
        await other_trial_call(server.url, model)  # replaces the expired shared client
        await asyncio.wait_for(task, CHUNKS * CHUNK_GAP_S + 10)
        await llm.aclose()
        return time.monotonic() - t0, server


@pytest.mark.parametrize(
    "model", ["openrouter/x-ai/grok-4.7", "openai/gpt-6-luna", "anthropic/claude-haiku-5-5"]
)
def test_a_stream_in_flight_survives_the_shared_client_replacement(
    tmp_path: Path, model: str
) -> None:
    """Every route: GatewayLiteLLM's stream runs on its own client, so another caller's
    replacement of LiteLLM's shared client (after its TTL) neither cuts nor hangs it."""
    seconds, server = asyncio.run(stream_across_a_replacement(tmp_path, model, True))
    assert seconds < CHUNKS * CHUNK_GAP_S + 5
    assert "A" not in server.closed


def test_the_episode_client_is_never_in_litellms_shared_cache(tmp_path: Path) -> None:
    """The client passed to LiteLLM is the episode's, the same for each call of the episode and
    closed with it; LiteLLM's shared cache never holds it."""

    async def run() -> None:
        async with SlowServer() as server:
            llm = llm_for(tmp_path, server.url, "openrouter/x-ai/grok-4.7")
            first = llm.http_client()
            await llm.call("hi")
            await llm.call("hi again")
            assert llm.http_client() is first
            cache = litellm.in_memory_llm_clients_cache
            assert all(v is not first for v in cache.cache_dict.values())
            kwargs = llm._build_base_kwargs()  # pyright: ignore[reportPrivateUsage]
            assert kwargs["client"] is first
            await llm.aclose()
            assert first._client.is_closed  # pyright: ignore[reportPrivateUsage]
            assert llm.http_client() is not first

    asyncio.run(run())


def test_the_shared_client_hazard_is_real() -> None:
    """The hazard the per-episode client avoids (LiteLLM 1.97.0): a stream read on LiteLLM's
    shared OpenRouter client is closed by the next caller after the TTL and then hangs (no
    chunk, no error). If LiteLLM fixes this the test fails, and the note in
    terminus_llm (item 6) should say so."""

    async def run() -> str:
        async with SlowServer() as server:

            async def a() -> int:
                stream: Any = await litellm.acompletion(
                    model="openrouter/x-ai/grok-4.7",
                    api_base=f"{server.url}/openrouter/api/v1",
                    api_key="k",
                    messages=[{"role": "user", "content": "A"}],
                    stream=True,
                )
                return len([c async for c in stream])

            task = asyncio.create_task(a())
            await asyncio.sleep(TTL_S + 0.5)
            await other_trial_call(server.url, "openrouter/x-ai/grok-4.7")
            try:
                await asyncio.wait_for(asyncio.shield(task), CHUNKS * CHUNK_GAP_S + 4)
            except TimeoutError:
                task.cancel()
                return "hung"
            except Exception as exc:  # noqa: BLE001 - cut and raised (the httpx transport)
                return f"raised {type(exc).__name__}"
            return "finished"

    assert asyncio.run(run()) in ("hung", "raised MidStreamFallbackError")


@pytest.mark.parametrize("model", ["openrouter/x-ai/grok-4.7", "openai/gpt-6-luna"])
def test_a_silent_stream_raises_a_harness_stall(
    tmp_path: Path, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watchdog: a stream with no event for `no_event_timeout_s` raises HarnessStreamStall
    (retried by the call's policy, then raised) and is closed, instead of hanging the turn."""
    monkeypatch.setattr(GatewayLiteLLM._call.retry, "wait", wait_none())  # pyright: ignore

    async def run() -> tuple[float, SlowServer, list[dict[str, Any]]]:
        async with SlowServer() as server:
            calls: list[dict[str, Any]] = []
            llm = llm_for(tmp_path, server.url, model)
            llm.on_call = calls.append
            llm.no_event_timeout_s = 1.0
            t0 = time.monotonic()
            with pytest.raises(HarnessStreamStall, match="no stream event for 1 s"):
                await llm.call("stall")
            seconds = time.monotonic() - t0
            await llm.aclose()
            await asyncio.sleep(0.2)
            return seconds, server, calls

    seconds, server, calls = asyncio.run(run())
    assert seconds < 3 * (1.0 + 2.0)  # three tries, each about 1 s plus the first events
    assert [c["outcome"] for c in calls] == ["error"] * 3
    assert all(str(c["error"]).startswith("HarnessStreamStall") for c in calls)
    assert server.closed.count("stall") >= 1


def test_a_cancelled_call_is_recorded(tmp_path: Path) -> None:
    """soak-r7 SOAK-R7-2: a call cancelled in flight (the deadline) reports itself with outcome
    "cancelled", its start and latency, so the cancelled turn's record shows it."""

    async def run() -> list[dict[str, Any]]:
        async with SlowServer() as server:
            calls: list[dict[str, Any]] = []
            llm = llm_for(tmp_path, server.url, "openrouter/x-ai/grok-4.7")
            llm.on_call = calls.append
            task = asyncio.create_task(llm.call("A"))
            await asyncio.sleep(1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await llm.aclose()
            return calls

    calls = asyncio.run(run())
    assert len(calls) == 1
    assert calls[0]["outcome"] == "cancelled"
    assert calls[0]["latency_s"] >= 0.9 and isinstance(calls[0]["started"], float)


def test_gateway_llm_is_a_harness_client(tmp_path: Path) -> None:
    llm = llm_for(tmp_path, "http://127.0.0.1:9", "openrouter/x-ai/grok-4.7")
    assert isinstance(llm, GatewayLiteLLM)
    assert llm.no_event_timeout_s == 1800.0
