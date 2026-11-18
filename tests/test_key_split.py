"""The common track's key split (notes/hardening.md, "Key split"): a sandbox key that only the nas
routes accept and an LLM-only key that only the Harbor host holds. Broker issue, hashing,
rotation and revocation; the gateway's scope check on every model route and every nas op
(adversarial: every credential placement); Terminus-2 keeping the LLM-only key out of the
sandbox, its files, commands and logs; native cells keeping one combined key; attribution, the
void rule and the checker by key."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import LLMResponse

from nasbench.agents.adaptations import cell_adaptations
from nasbench.agents.admin import Episode, EpisodeRequest, FakeEpisodeAdmin
from nasbench.agents.claude_code import NasClaudeCode
from nasbench.agents.episode import NAS_ENV_PATH
from nasbench.agents.hostlogs import host_dir_for
from nasbench.agents.terminus import NasTerminus2
from nasbench.agents.tracks import key_mode
from nasbench.broker.devserver import create_app as create_app_devserver
from nasbench.broker.keys import KeyRegistry, hash_key
from nasbench.broker.store import MemoryKV
from nasbench.broker.testing import Harness
from nasbench.gateway.app import AGENT_OPS, GATEWAY_OPS, create_app
from nasbench.gateway.keys import InMemoryKeyStore, KeyRecord
from nasbench.gateway.logs import MemoryLogSink, harness_client, lost_time
from nasbench.scoring.fairness import key_metrics
from tests.test_agents_loop import OPTIONS, FakeSandbox
from tests.test_gateway_app import (
    ANT_BODY,
    MESSAGE_END,
    MESSAGE_START,
    FakeBroker,
    gateway,
    record,
    sse,
    wait_for_logs,
)

SANDBOX_KEY = "nbk_" + "5" * 32  # scope "nas": /etc/nas/env
HOST_KEY = "nbk_" + "6" * 32  # scope "llm": the Harbor host's memory
COMBINED_KEY = "nbk_" + "7" * 32  # scope "all": a native cell's
TERMINUS_UA = "nasbench-terminus/1"


# --- broker ---------------------------------------------------------------------------------


def _create(h: Harness, key: str = "trial-split", **extra: Any) -> dict[str, Any]:
    return h.admin(
        "create_episode",
        task="minparams",
        wallclock_sec=3600,
        slots=1,
        model="claude-haiku-5-5",
        route="anthropic",
        effort="high",
        idempotency_key=key,
        key_split=True,
        **extra,
    )


def test_a_split_episode_gets_two_scoped_keys_bound_to_it() -> None:
    h = Harness()
    created = _create(h)
    ep, sandbox, host = created["episode_id"], created["agent_key"], created["llm_key"]
    assert sandbox != host and sandbox.startswith("nbk_") and host.startswith("nbk_")
    nas = h.broker.keys.resolve(sandbox, h.clock())
    llm = h.broker.keys.resolve(host, h.clock())
    assert nas is not None and llm is not None
    assert (nas["scope"], llm["scope"]) == ("nas", "llm")
    for rec in (nas, llm):  # the same episode, model, effort and route policy
        assert (rec["episode_id"], rec["model"], rec["effort"], rec["route"]) == (
            ep,
            "claude-haiku-5-5",
            "high",
            "anthropic",
        )
    # agent ops resolve the sandbox key only
    assert h.broker.resolve_key(sandbox) == ep and h.broker.resolve_key(host) is None
    assert h.admin("export", episode_id=ep)["episode"]["keys"] == "split"
    # a combined episode is unchanged: one key, scope "all", no llm_key
    combined = h.admin(
        "create_episode",
        task="minparams",
        wallclock_sec=3600,
        slots=1,
        model="m",
        route="anthropic",
        effort="high",
        idempotency_key="trial-combined",
    )
    assert combined["llm_key"] is None
    rec = h.broker.keys.resolve(combined["agent_key"], h.clock())
    assert rec is not None and rec["scope"] == "all"
    export = h.admin("export", episode_id=combined["episode_id"])
    assert export["episode"]["keys"] == "combined"


def test_keys_are_stored_only_as_hashes() -> None:
    kv = MemoryKV()
    h = Harness(keys=KeyRegistry(kv))
    created = _create(h)
    rotated = _create(h, rotate_key=True)
    h.admin("close_episode", episode_id=created["episode_id"])
    keys = [created["agent_key"], created["llm_key"], rotated["agent_key"], rotated["llm_key"]]
    log = "\n".join(json.dumps(e) for e in h.store.replay())
    stored = json.dumps({k: kv.get(k) for k in kv.keys()})
    for key in keys:
        assert key not in log and key not in stored  # never the key itself
        assert hash_key(key) in log and hash_key(key) in stored
    for view in (h.admin("list"), h.admin("export", episode_id=created["episode_id"])):
        assert not any(key in json.dumps(view) for key in keys)


def test_rotation_replaces_both_keys_and_close_revokes_every_key() -> None:
    h = Harness()
    first = _create(h)
    second = _create(h, rotate_key=True)
    assert second["existing"] and second["episode_id"] == first["episode_id"]
    assert {second["agent_key"], second["llm_key"]}.isdisjoint(
        {first["agent_key"], first["llm_key"]}
    )
    for old in (first["agent_key"], first["llm_key"]):
        assert h.broker.keys.resolve(old, h.clock()) is None  # revoked at rotation
    live = [second["agent_key"], second["llm_key"]]
    assert all(h.broker.keys.resolve(k, h.clock()) is not None for k in live)
    # a repeat without rotation shows no key at all
    again = _create(h)
    assert again["agent_key"] is None and again["llm_key"] is None
    h.admin("close_episode", episode_id=first["episode_id"])
    assert all(h.broker.keys.resolve(k, h.clock()) is None for k in live)
    # rebuilt from the event log, both keys stay revoked
    h2 = Harness(store=h.store, clock=h.clock)
    assert all(h2.broker.keys.resolve(k, h.clock()) is None for k in live)
    record_ = h2.broker.keys.get(hash_key(second["llm_key"]))
    assert record_ is not None and record_["scope"] == "llm" and record_["revoked"]


def test_a_repeat_with_the_other_key_mode_is_refused() -> None:
    h = Harness()
    _create(h)
    envelope = h.broker.admin_op(
        "create_episode",
        {
            "task": "minparams",
            "wallclock_sec": 3600,
            "slots": 1,
            "model": "claude-haiku-5-5",
            "route": "anthropic",
            "effort": "high",
            "idempotency_key": "trial-split",
            "rotate_key": True,
        },
    )
    assert not envelope["ok"] and envelope["status"] == 409


def test_split_keys_survive_a_broker_restart() -> None:
    h = Harness()
    created = _create(h)
    h2 = Harness(store=h.store, clock=h.clock)
    assert h2.broker.resolve_key(created["agent_key"]) == created["episode_id"]
    host = h2.broker.keys.resolve(created["llm_key"], h.clock())
    assert host is not None and host["scope"] == "llm"
    assert h2.broker.resolve_key(created["llm_key"]) is None


def test_the_devservers_nas_routes_refuse_the_host_key() -> None:
    h = Harness()
    created = _create(h)
    client = TestClient(create_app_devserver(h.broker, admin_hosts=frozenset({"testclient"})))
    host = {"Authorization": f"Bearer {created['llm_key']}"}
    sandbox = {"Authorization": f"Bearer {created['agent_key']}"}
    refused = client.post("/nas/v1/info", headers=host)
    assert refused.status_code == 403 and "not valid on nas routes" in refused.text
    info = client.post("/nas/v1/info", headers=sandbox)
    assert info.status_code == 200 and info.json()["episode_id"] == created["episode_id"]
    # the admin routes take no key at all (loopback only), so neither key is an admin credential
    assert client.post("/admin/status", headers=host, json={}).status_code == 200
    remote = TestClient(create_app_devserver(h.broker))  # "testclient" is not loopback
    assert remote.post("/admin/status", headers=host, json={}).status_code == 403


# --- gateway --------------------------------------------------------------------------------


def split_store() -> InMemoryKeyStore:
    store = InMemoryKeyStore()
    store.add(SANDBOX_KEY, record("anthropic", "claude-haiku-5-5", scope="nas"))
    store.add(HOST_KEY, record("anthropic", "claude-haiku-5-5", scope="llm"))
    store.add(COMBINED_KEY, record("anthropic", "claude-haiku-5-5", scope="all"))
    return store


# Every model path the gateway serves over HTTP (checked against the app's routes below).
MODEL_PATHS = (
    "/anthropic/v1/messages",
    "/anthropic/v1/messages/count_tokens",
    "/openai/v1/responses",
    "/openai/v1/responses/compact",
    "/openrouter/api/v1/chat/completions",
    "/openrouter/api/v1/responses",
    "/openrouter/api/v1/messages",
    "/gemini/v1beta/models/gemini-3.8-flash:generateContent",
    "/gemini/v1beta/models/gemini-3.8-flash:streamGenerateContent",
    "/gemini/v1beta/models/gemini-3.8-flash:countTokens",
)
PLACEMENTS = ("bearer", "x-api-key", "x-goog-api-key", "query")


def _credential(key: str, placement: str) -> tuple[dict[str, str], dict[str, str]]:
    """(headers, query parameters) that present `key` the given way."""
    if placement == "bearer":
        return {"authorization": f"Bearer {key}"}, {}
    if placement == "query":
        return {}, {"key": key}
    return {placement: key}, {}


async def _never(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"a refused request reached the provider: {request.url}")


def test_every_model_route_of_the_app_is_probed() -> None:
    """A new model route must be added to MODEL_PATHS (and so to the adversarial tests)."""
    app = create_app(InMemoryKeyStore(), FakeBroker(), {}, MemoryLogSink())
    paths = {r.path for r in app.routes if isinstance(r, APIRoute)}
    served = paths - {"/nas/v1/{op}", "/healthz", "/{path:path}"}
    probed = {
        p if not p.startswith("/gemini/") else "/gemini/v1beta/models/{target}" for p in MODEL_PATHS
    }
    assert served == probed


@pytest.mark.parametrize("placement", PLACEMENTS)
async def test_the_sandbox_key_is_refused_on_every_model_route(placement: str) -> None:
    async with gateway(_never, store=split_store()) as gw, httpx.AsyncClient() as client:
        for path in MODEL_PATHS:
            headers, params = _credential(SANDBOX_KEY, placement)
            resp = await client.post(gw.url + path, headers=headers, params=params, json=ANT_BODY)
            assert resp.status_code == 403, (path, resp.text)
            assert "not valid on model routes" in resp.text
        records = await wait_for_logs(gw, len(MODEL_PATHS))
    assert not gw.upstream.requests
    assert len(records) == len(MODEL_PATHS)
    for rec in records:
        assert rec["status"] == 403 and rec["refusal"] == "key_scope"
        assert str(rec["violation"]).startswith("key_scope:")
        assert rec["key_scope"] == "nas" and rec["episode"] == "ep-anthropic"
        assert rec["kind"] == "other"  # an attempt, not a model call: no tokens, no LLM seconds


async def test_refused_attempts_are_no_llm_seconds_and_nas_still_works() -> None:
    async with gateway(_never, store=split_store()) as gw, httpx.AsyncClient() as client:
        bearer = {"authorization": f"Bearer {SANDBOX_KEY}"}
        for _ in range(3):
            await client.post(gw.url + "/anthropic/v1/messages", headers=bearer, json=ANT_BODY)
        seconds = await client.post(
            gw.url + "/nas/v1/llm_seconds", headers=bearer, json={"since": 0}
        )
        info = await client.post(gw.url + "/nas/v1/info", headers=bearer, json={})
    assert seconds.status_code == 200 and seconds.json()["calls"] == 0
    assert info.status_code == 200 and gw.broker.calls == [("ep-anthropic", "info", {})]


@pytest.mark.parametrize("placement", PLACEMENTS)
async def test_the_host_key_is_refused_on_every_nas_op(placement: str) -> None:
    async with gateway(_never, store=split_store()) as gw, httpx.AsyncClient() as client:
        ops = sorted(AGENT_OPS | GATEWAY_OPS)
        for op in ops:
            headers, params = _credential(HOST_KEY, placement)
            resp = await client.post(
                gw.url + f"/nas/v1/{op}", headers=headers, params=params, json={"since": 0}
            )
            assert resp.status_code == 403 and "not valid on nas routes" in resp.text, op
        headers, params = _credential(HOST_KEY, placement)
        get = await client.get(gw.url + "/nas/v1/info", headers=headers, params=params)
        assert get.status_code == 403
        records = await wait_for_logs(gw, len(ops) + 1)
    assert not gw.broker.calls  # nothing reached the broker
    assert all(r["refusal"] == "key_scope" and r["key_scope"] == "llm" for r in records)
    assert all(r["violation"] is not None and r["kind"] == "other" for r in records)


async def test_the_host_key_is_no_admin_credential() -> None:
    """The gateway serves no admin route (admin ops are Modal RPC calls made with the deployer's
    Modal credentials only): the host
    key on an admin-like path is a logged 404, attributed to its episode and scope."""
    async with gateway(_never, store=split_store()) as gw, httpx.AsyncClient() as client:
        auth = {"authorization": f"Bearer {HOST_KEY}"}
        for path in ("/admin/status", "/admin/create_episode", "/nas/admin/list", "/v1/messages"):
            resp = await client.post(gw.url + path, headers=auth, json={})
            assert resp.status_code == 404, path
        records = await wait_for_logs(gw, 4)
    assert all(r["route"] == "other" and r["key_scope"] == "llm" for r in records)
    assert not gw.broker.calls and not gw.upstream.requests


async def test_each_key_works_within_its_scope() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        async def body() -> AsyncIterator[bytes]:
            for chunk in sse(MESSAGE_START, *MESSAGE_END):
                yield chunk

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    async with gateway(handler, store=split_store()) as gw, httpx.AsyncClient() as client:
        headers = {"x-api-key": HOST_KEY, "anthropic-version": "2023-06-01"}
        resp = await client.post(gw.url + "/anthropic/v1/messages", headers=headers, json=ANT_BODY)
        assert resp.status_code == 200 and b"message_stop" in resp.content
        nas = await client.post(
            gw.url + "/nas/v1/info", headers={"authorization": f"Bearer {SANDBOX_KEY}"}, json={}
        )
        assert nas.status_code == 200
        combined = {"x-api-key": COMBINED_KEY, "anthropic-version": "2023-06-01"}
        both = await client.post(gw.url + "/anthropic/v1/messages", headers=combined, json=ANT_BODY)
        info = await client.post(
            gw.url + "/nas/v1/info", headers={"authorization": f"Bearer {COMBINED_KEY}"}, json={}
        )
        assert both.status_code == 200 and info.status_code == 200
        records = await wait_for_logs(gw, 4)
    sent = gw.upstream.requests[0]
    assert sent.headers["x-api-key"] == "sk-ant-real" and HOST_KEY not in str(sent.headers)
    llm = [r for r in records if r["kind"] == "llm"]
    assert [r["key_scope"] for r in llm] == ["llm", "all"]
    assert all(r["status"] == 200 and r["violation"] is None for r in records)


def test_an_unknown_scope_is_refused_never_widened() -> None:
    with pytest.raises(ValueError, match="scope"):
        KeyRecord.parse("h", record("anthropic", "m", scope="admin"))
    assert KeyRecord.parse("h", record("anthropic", "m")).scope == "all"  # before the split
    sandbox = KeyRecord.parse("h", record("anthropic", "m", scope="nas"))
    host = KeyRecord.parse("h", record("anthropic", "m", scope="llm"))
    assert sandbox.allows("nas") and not sandbox.allows("llm")
    assert host.allows("llm") and not host.allows("nas")


# --- agents ---------------------------------------------------------------------------------


def _files_text(root: Path) -> str:
    return "\n".join(p.read_text(errors="replace") for p in sorted(root.rglob("*")) if p.is_file())


def test_terminus_keeps_the_llm_key_out_of_the_sandbox_and_its_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs = tmp_path / "agent"
    logs.mkdir()
    agent = NasTerminus2(
        logs_dir=logs, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=3600, **OPTIONS
    )
    sandbox = FakeSandbox(version="", exit_codes=[], segment_s=0)
    reply = json.dumps({"analysis": "a", "plan": "p", "commands": [], "task_complete": False})

    async def upstream(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return [], False, "", "a", "p", LLMResponse(content=reply)

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    monkeypatch.setattr(Terminus2, "_handle_llm_interaction", upstream)
    monkeypatch.setattr(Terminus2, "setup", no_tmux)

    async def scenario() -> Episode:
        await agent.setup(cast(BaseEnvironment, sandbox))
        handle = agent._handle_llm_interaction  # pyright: ignore[reportPrivateUsage]
        await handle(cast(Any, None), "prompt")
        episode = agent.session.episode
        await agent.session.close(cast(BaseEnvironment, sandbox), "deadline")
        return episode

    episode = asyncio.run(scenario())
    assert agent.session.key_split and key_mode("terminus-2") == "split"
    assert episode.llm_key is not None and episode.llm_key != episode.agent_key
    # the sandbox gets its nas-only key in /etc/nas/env, and nothing anywhere holds the LLM key
    assert f"NAS_KEY={episode.agent_key}\n" in sandbox.files[NAS_ENV_PATH]
    assert not any(episode.llm_key in text for text in sandbox.files.values())
    assert not any(episode.llm_key in command for command in sandbox.commands)
    assert not any(episode.llm_key in json.dumps(env) for _, env in sandbox.segments)
    assert list((tmp_path / "heartbeats").glob("*.json"))  # scanned below
    assert episode.llm_key not in _files_text(tmp_path)  # trajectories, nas/*.jsonl, heartbeats
    assert episode.agent_key not in _files_text(tmp_path)
    # the host's LLM client holds the LLM key; Harbor's per-call log files would hash it
    llm = agent._llm  # pyright: ignore[reportPrivateUsage]
    assert llm._llm_kwargs["api_key"] == episode.llm_key  # pyright: ignore
    assert episode.llm_key not in repr(episode) and episode.agent_key not in repr(episode)
    created = [
        json.loads(line)
        for line in (host_dir_for(logs) / "nas" / "episode.jsonl").read_text().splitlines()
        if '"created"' in line
    ]
    assert created[0]["request"]["key_split"] is True


def test_native_cells_keep_one_combined_key(tmp_path: Path) -> None:
    agent = NasClaudeCode(
        logs_dir=tmp_path,
        model_name="anthropic/claude-haiku-5-5",
        nas_wallclock_sec=3600,
        **OPTIONS,
    )
    sandbox = FakeSandbox(version="2.1.322 (Claude Code)", exit_codes=[0], segment_s=0)
    asyncio.run(agent.setup(cast(BaseEnvironment, sandbox)))
    episode = agent.session.episode
    assert not agent.session.key_split and key_mode("claude-code") == "combined"
    assert episode.llm_key is None
    assert f"NAS_KEY={episode.agent_key}\n" in sandbox.files[NAS_ENV_PATH]
    request = EpisodeRequest("minparams", 60, 1, "", "m", "anthropic", "high", "k")
    assert "key_split" not in request.payload()  # a combined request is the old payload


def test_a_split_request_answered_without_the_llm_key_is_an_error() -> None:
    answer = {
        "episode_id": "ep-1",
        "agent_key": SANDBOX_KEY,
        "deadline_utc": "2099-01-01T00:00:00Z",
    }
    assert Episode.from_response(answer).llm_key is None
    with pytest.raises(RuntimeError, match="LLM-only key"):
        Episode.from_response(answer, key_split=True)
    with pytest.raises(RuntimeError, match="LLM-only key"):
        Episode.from_response(answer | {"llm_key": None}, key_split=True)


def test_the_fake_admin_issues_split_keys_on_request() -> None:
    admin = FakeEpisodeAdmin()
    split = asyncio.run(
        admin.create_episode(
            EpisodeRequest("minparams", 60, 1, "", "m", "anthropic", "high", "a", key_split=True)
        )
    )
    combined = asyncio.run(
        admin.create_episode(EpisodeRequest("minparams", 60, 1, "", "m", "anthropic", "high", "b"))
    )
    assert split.llm_key is not None and split.llm_key != split.agent_key
    assert combined.llm_key is None


def test_cells_record_their_credentials() -> None:
    common = cell_adaptations("terminus-2", "anthropic", "claude-haiku-5-5", "high", 230_000)
    native = cell_adaptations("claude-code", "anthropic", "claude-haiku-5-5", "high", 230_000)
    assert common["credentials"].startswith("split: the sandbox's key")
    assert native["credentials"].startswith("combined: one episode key in the sandbox")


# --- attribution, void rule, checker --------------------------------------------------------


def _llm_record(**extra: Any) -> dict[str, Any]:
    return {
        "ts": "2026-11-15T10:00:00.000+00:00",
        "episode": "ep-1",
        "kind": "llm",
        "route": "anthropic",
        "path": "/anthropic/v1/messages",
        "status": 200,
        "latency_s": 1.0,
        "user_agent": TERMINUS_UA,
        **extra,
    }


def test_attribution_by_key_beats_every_user_agent_rule() -> None:
    prefixes = ("nasbench-terminus/", "litellm/")
    # the LLM-only key is the harness's whatever the User-Agent (only the host holds it)
    assert harness_client(_llm_record(key_scope="llm", user_agent="curl/8"), prefixes)
    assert harness_client(_llm_record(key_scope="llm", user_agent=None), prefixes)
    # the nas-only key is never the harness's, even with a forged harness User-Agent
    assert not harness_client(_llm_record(key_scope="nas"), prefixes)
    # combined keys and records before the split keep the User-Agent rule
    assert harness_client(_llm_record(key_scope="all"), prefixes)
    assert not harness_client(_llm_record(key_scope="all", user_agent="curl/8"), prefixes)
    assert not harness_client(_llm_record(user_agent="curl/8"), prefixes)


def test_a_host_key_abort_is_harness_time_whatever_its_user_agent() -> None:
    """A Terminus-2 call it abandoned (499) counts as harness lost time by its key alone."""
    records = [
        _llm_record(
            status=499,
            error="client disconnected",
            latency_s=120.0,
            user_agent=None,
            key_scope="llm",
        ),
        _llm_record(ts="2026-11-15T10:05:00.000+00:00", key_scope="llm"),
    ]
    split = lost_time(records, None, harness_uas=("nasbench-terminus/",))
    assert split["harness_error_seconds"] > 0
    before = [{k: v for k, v in r.items() if k != "key_scope"} for r in records]
    assert (
        lost_time(before, None, harness_uas=("nasbench-terminus/",))["harness_error_seconds"] == 0
    )


def test_the_checker_flags_sandbox_attempts_and_a_leaked_host_key() -> None:
    attempt = {
        "kind": "other",
        "route": "openai",
        "path": "/openai/v1/responses",
        "status": 403,
        "refusal": "key_scope",
        "violation": "key_scope: this key is not valid on model routes",
        "key_scope": "nas",
        "user_agent": "python-urllib/3.12",
    }
    clean = [_llm_record(key_scope="llm"), {"kind": "nas", "route": "nas", "key_scope": "nas"}]
    m = key_metrics(clean, "terminus-2")
    assert m["keys"] == "split" and not m["sandbox_llm_attempts"] and not m["llm_key_misuse"]
    m = key_metrics([*clean, attempt, attempt], "terminus-2")
    assert m["sandbox_llm_attempts"] == 2
    assert m["sandbox_llm_attempt_routes"] == {"/openai/v1/responses": 2}
    leaked = [
        {"kind": "other", "route": "nas", "key_scope": "llm", "refusal": "key_scope"},
        _llm_record(key_scope="llm", user_agent="python-httpx/0.28"),
    ]
    m = key_metrics([*clean, *leaked], "terminus-2")
    assert m["llm_key_misuse"] == 1 and m["llm_key_foreign_calls"] == 1
    assert key_metrics([_llm_record(key_scope="all")], "claude-code")["keys"] == "combined"
    assert key_metrics([_llm_record()], "terminus-2")["keys"] is None
