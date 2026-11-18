"""The gateway's Modal adapters: Dict key store, RPC broker client, provider keys, log commits."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import httpx
import pytest

from nasbench.broker.testing import Harness
from nasbench.gateway.app import create_app
from nasbench.gateway.logs import MemoryLogSink
from nasbench.modal_support.gateway_server import (
    DictKeyStore,
    PeriodicCommit,
    RpcBrokerClient,
    upstream_keys,
)


class AioGet:
    """Stands in for `modal.Dict(...).get`."""

    def __init__(self, harness: Harness) -> None:
        self.harness = harness

    async def aio(self, key: Any, default: Any = None) -> Any:
        return self.harness.broker.keys.kv.get(key, default)


class AioAgentOp:
    """Stands in for `Broker().agent_op.remote`."""

    def __init__(self, harness: Harness) -> None:
        self.harness = harness

    async def aio(self, *args: Any) -> Any:
        return await asyncio.to_thread(self.harness.broker.agent_op, *args)


def _episode(harness: Harness) -> tuple[str, str]:
    result = harness.admin(
        "create_episode",
        task="minparams",
        wallclock_sec=3600,
        slots=1,
        model="claude-haiku-5-5",
        route="anthropic",
        effort="high",
        idempotency_key="k1",
    )
    return result["episode_id"], result["agent_key"]


async def test_nas_ops_reach_the_broker_through_the_adapters() -> None:
    harness = Harness()
    episode_id, key = _episode(harness)
    app = create_app(
        DictKeyStore(AioGet(harness)), RpcBrokerClient(AioAgentOp(harness)), {}, MemoryLogSink()
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        headers = {"authorization": f"Bearer {key}"}
        info = await client.post("/nas/v1/info", headers=headers, json={})
        assert info.status_code == 200 and info.json()["episode_id"] == episode_id
        missing = await client.post("/nas/v1/job", headers=headers, json={"job_id": "j-nope"})
        assert missing.status_code == 404 and "unknown job id" in missing.json()["error"]
        bad_key = await client.post("/nas/v1/info", headers={"authorization": "Bearer nbk_0"})
        assert bad_key.status_code == 401


async def test_the_key_store_ignores_non_records() -> None:
    harness = Harness()
    harness.broker.keys.kv.put("h1", "not a record")
    store = DictKeyStore(AioGet(harness))
    assert await store.get("h1") is None and await store.get("absent") is None


async def test_a_malformed_broker_reply_is_an_error() -> None:
    class Weird:
        async def aio(self, *args: Any) -> Any:
            return ["not", "an", "envelope"]

    with pytest.raises(TypeError):
        await RpcBrokerClient(Weird()).agent_op("ep-1", "info", {})


def test_upstream_keys_skip_missing_and_unresolved_references() -> None:
    env = {
        "ANTHROPIC_API_KEY": "sk-ant-x",
        "OPENAI_API_KEY": "secret://vault/openai",
        "PATH": "/bin",
    }
    assert upstream_keys(env) == {"anthropic": "sk-ant-x"}


def test_periodic_commit_commits_on_schedule_and_on_stop() -> None:
    commits: list[int] = []
    ticked = threading.Event()

    def commit() -> None:
        commits.append(1)
        if len(commits) >= 2:
            ticked.set()
        if len(commits) == 1:
            raise OSError("volume busy")  # logged, never fatal

    committer = PeriodicCommit(commit, interval_s=0.01)
    committer.start()
    assert ticked.wait(5)
    committer.stop()
    assert len(commits) >= 3


async def test_without_an_openrouter_key_the_gemini_route_is_503_and_nas_still_works() -> None:
    harness = Harness()
    gemini = harness.admin(
        "create_episode",
        task="minparams",
        wallclock_sec=3600,
        slots=1,
        model="gemini-3.8-flash",
        route="gemini",
        effort="high",
        idempotency_key="k-gemini",
    )["agent_key"]
    app = create_app(
        DictKeyStore(AioGet(harness)), RpcBrokerClient(AioAgentOp(harness)), {}, MemoryLogSink()
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        down = await client.post(
            "/gemini/v1beta/models/gemini-3.8-flash:generateContent",
            headers={"x-goog-api-key": gemini},
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )
        assert down.status_code == 503
        info = await client.post("/nas/v1/info", headers={"x-goog-api-key": gemini}, json={})
        assert info.status_code == 200
