"""Batch planning, resumable state, trial configs, manifests and the reaper."""

from __future__ import annotations

import asyncio
import os
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from harbor.models.environment_type import EnvironmentType

from nasbench.agents.admin import AdminError, FakeEpisodeAdmin
from nasbench.agents.batch import AgentText, BatchConfig, TaskText
from nasbench.agents.heartbeat import Heartbeat, read_all, write
from nasbench.agents.matrix import (
    MatrixState,
    build_manifest,
    deployment_problems,
    episode_id_of,
    manifest_drift,
    plan_units,
    scrub_provider_keys,
    trial_config,
)
from nasbench.agents.reaper import judge, orphans, reap
from nasbench.modal_support.names import APP_NAME

# Calibrated noise facts of TASK.md (TaskText requires them).
NOISE = {"pair_sd": "0.0110", "pair_sd_lo": "0.0040", "pair_sd_hi": "0.0190", "rerun_sd": "0.0026"}

CELLS = [
    {"agent": "claude-code", "route": "anthropic", "model": "claude-opus-5-5"},
    {"agent": "codex", "route": "openai", "model": "gpt-6-astra"},
    {"agent": "gemini-cli", "route": "gemini", "model": "gemini-4-carbon"},
    {"agent": "terminus-2", "route": "openrouter", "model": "google/gemini-4-carbon"},
]


TEXT = {"placeholder": True, "rule": "paired_t20", "base_mean": "3.42", "base_sd": "0.015"}


def _config(**overrides: Any) -> BatchConfig:
    """A pilot batch with placeholder numbers (`pilot=False` with `text=None`: a scored one)."""
    data: dict[str, Any] = {
        "batch": "full-a",
        "task": "minparams",
        "pilot": True,
        "wallclock_sec": 4 * 3600,
        "slots": 4,
        "n": 3,
        "gateway_url": "https://gw.example.modal.run",
        "text": {**TEXT, **NOISE},
        "cells": CELLS,
        **overrides,
    }
    return BatchConfig.model_validate(data)


def _text(config: BatchConfig) -> TaskText:
    assert config.text is not None
    return config.text


def test_plan_is_balanced_blocks() -> None:
    units = plan_units(_config())
    assert [u.index for u in units] == list(range(12))
    for replicate in range(3):
        block = [u.cell.agent for u in units if u.replicate == replicate]
        assert sorted(block) == sorted(c["agent"] for c in CELLS)
    assert Counter(u.cell.agent for u in units) == {c["agent"]: 3 for c in CELLS}
    assert plan_units(_config()) == units  # deterministic
    orders = {tuple(u.cell.agent for u in plan_units(_config(block_seed=s))[:4]) for s in range(8)}
    assert len(orders) > 1  # shuffled within blocks


def test_state_resume(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    units = plan_units(_config(n=1))
    state = MatrixState.load(path, "full-a")
    state.mark(units[0], "done", attempts=1, trials=["full-a-u000-a1"])
    state.mark(units[1], "running", attempts=1, trials=["full-a-u001-a1"])
    state.mark(units[2], "failed", attempts=1, trials=["full-a-u002-a1"])
    state.save(path)

    reloaded = MatrixState.load(path, "full-a")
    assert reloaded.recover() == ["full-a-u001-a1"]
    assert [reloaded.runnable(u, rerun_failed=False) for u in units] == [False, True, False, True]
    assert reloaded.runnable(units[2], rerun_failed=True)
    reloaded.mark(units[1], "interrupted", attempts=2)
    assert not reloaded.runnable(units[1], rerun_failed=False)  # rerun at most once


PROXY = "https://ta-01m7-8000-abc.w.modal.host"


def test_trial_config(tmp_path: Path) -> None:
    config = _config()
    unit = plan_units(config)[0]
    trial = trial_config(config, unit, 1, tmp_path / "task", tmp_path / "trials", PROXY + "/")
    assert trial.trial_name == "full-a-u000-a1"
    assert len(f"{trial.trial_name}__env") <= 64  # Modal sandbox name limit
    assert trial.agent.import_path is not None and trial.agent.import_path.startswith("nasbench.")
    assert trial.agent.model_name == unit.cell.harbor_model
    # SEC-1: the sandbox may reach only its own egress proxy, from creation on.
    assert trial.agent.extra_allowed_hosts == ["ta-01m7-8000-abc.w.modal.host"]
    assert trial.environment.extra_allowed_hosts == ["ta-01m7-8000-abc.w.modal.host"]
    assert trial.agent.kwargs["nas_gateway_url"] == PROXY
    assert trial.agent.kwargs["nas_gateway_host"] == "gw.example.modal.run"
    assert trial.agent.kwargs["nas_egress"] == "proxy"
    assert trial.agent.kwargs["nas_wallclock_sec"] == 4 * 3600
    # UX-3: each cell gets its track's policy; the episode meta records pilot and policy
    assert trial.agent.kwargs["nas_context_policy"] == config.policy_for(unit.cell)
    assert trial.agent.kwargs["nas_pilot"] is True
    policies = {
        u.cell.agent: trial_config(config, u, 1, tmp_path, tmp_path, PROXY).agent.kwargs[
            "nas_context_policy"
        ]
        for u in plan_units(config)
    }
    assert policies["terminus-2"] == "equal" and policies["claude-code"] == "native"
    assert trial.agent.kwargs["nas_compact_tokens"] == 230_000
    assert trial.agent.kwargs["nas_cache_ttl"] == "1h"  # Claude prompt cache outlives a wait
    short = _config(anthropic_cache_ttl="5m")
    assert (
        trial_config(short, unit, 1, tmp_path, tmp_path, PROXY).agent.kwargs["nas_cache_ttl"]
        == "5m"
    )
    assert trial.environment.type == EnvironmentType.MODAL
    assert trial.environment.kwargs == {
        "app_name": "nasbench-agents",
        "sandbox_timeout_secs": 4 * 3600 + 1800,
    }
    assert trial.verifier.disable


def test_manifest_drift() -> None:
    old = {
        "render": {"instruction_sha256": "a", "nas_cli_sha256": "b"},
        "image_id": "im-1",
        "cli_versions": {"codex": "0.167.1"},
    }
    same = {**old, "created_utc": "later"}
    assert manifest_drift(old, same) == []
    changed = {**old, "render": {"instruction_sha256": "z", "nas_cli_sha256": "b"}, "image_id": "x"}
    assert manifest_drift(old, changed) == ["instruction_sha256", "image_id"]


def test_scrub_provider_keys() -> None:
    environ = {"ANTHROPIC_API_KEY": "secret", "MODAL_TOKEN_ID": "keep", "PATH": "/bin"}
    assert scrub_provider_keys(environ) == ["ANTHROPIC_API_KEY"]
    assert environ == {"MODAL_TOKEN_ID": "keep", "PATH": "/bin"}


def test_episode_id_of(tmp_path: Path) -> None:
    assert episode_id_of(tmp_path) is None
    log = tmp_path / "agent" / "nas" / "episode.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"episode_id": "ep-1", "event": "created"}\n{"episode_id": "ep-1"}\n')
    assert episode_id_of(tmp_path) == "ep-1"


def _heartbeat(name: str, age_s: float, *, closed: bool = False, pid: int = 0) -> Heartbeat:
    return Heartbeat(
        trial_name=name,
        sandbox_name=f"{name}__env",
        episode_id=f"ep-{name}",
        deadline_unix=None,
        host=os.uname().nodename,
        pid=pid or os.getpid(),
        updated_unix=time.time() - age_s,
        closed=closed,
    )


def test_reaper(tmp_path: Path) -> None:
    dead_pid = 2**22 + 12345  # beyond pid_max on this box: no such process
    write(_heartbeat("fresh", 5), tmp_path)
    write(_heartbeat("done", 900, closed=True), tmp_path)
    write(_heartbeat("dead", 900, pid=dead_pid), tmp_path)
    write(_heartbeat("hung", 900), tmp_path)  # this process is alive
    assert judge(_heartbeat("x", 900, pid=dead_pid), time.time()).action == "reap"

    admin = FakeEpisodeAdmin()
    terminated: list[str] = []

    async def terminate(name: str, app: str | None) -> bool:
        terminated.append(name)
        return True

    verdicts = asyncio.run(reap(tmp_path, admin, terminate))
    assert {v.record.trial_name: v.action for v in verdicts} == {
        "fresh": "alive",
        "done": "closed",
        "dead": "reap",
        "hung": "hung",
    }
    # the trial's sandbox and its egress proxy (SEC-1)
    assert admin.closed == {"ep-dead": "harness_lost"} and terminated == ["dead__env", "eg-dead"]
    assert {r.trial_name for r in read_all(tmp_path) if r.closed} == {"done", "dead"}
    reaped_again = asyncio.run(reap(tmp_path, admin, terminate))
    assert reaped_again and terminated == ["dead__env", "eg-dead"]

    names = ["fresh__env", "eg-fresh", "dead__env", "eg-dead", "stray__env"]
    stray = ["dead__env", "eg-dead", "stray__env"]
    assert orphans(names, read_all(tmp_path), time.time()) == stray


class _UnknownEpisodeAdmin(FakeEpisodeAdmin):
    """Like the deployed broker: closing an episode it does not know fails (404); `down`
    episodes fail as if the broker were unreachable (503)."""

    def __init__(self, known: set[str], down: set[str] | None = None) -> None:
        super().__init__()
        self.known = known
        self.down = down or set()

    async def close_episode(self, episode_id: str, reason: str) -> dict[str, Any]:
        if episode_id in self.down:
            raise AdminError("admin close_episode failed (503): broker is being replaced", 503)
        if episode_id not in self.known:
            message = f"admin close_episode failed (404): unknown episode {episode_id}"
            raise AdminError(message, 404)
        return await super().close_episode(episode_id, reason)


def test_reaper_skips_other_apps_and_survives_a_failing_record(tmp_path: Path) -> None:
    """faults-r1 (2026-11-14): the heartbeat directory is shared by every checkout, and one
    record whose close failed (an episode of another broker) stopped the reaper before it reached
    the real dead trial, every time it ran. An episode the broker does not know has nothing to
    close (its sandbox and proxy are still terminated, and the record is closed with a note); a
    close that fails for another reason is an error, retried next pass, but the sandbox and proxy
    are terminated anyway (faults-r1 F7 follow-ups)."""
    dead_pid = 2**22 + 12345
    write(replace(_heartbeat("a-other-app", 900, pid=dead_pid), app="nasbench-dev-x"), tmp_path)
    write(replace(_heartbeat("b-unknown", 900, pid=dead_pid), app=APP_NAME), tmp_path)
    write(_heartbeat("c-old-record", 900, pid=dead_pid), tmp_path)  # no app: written before
    write(replace(_heartbeat("d-dead", 900, pid=dead_pid), app=APP_NAME), tmp_path)
    write(replace(_heartbeat("e-broker-down", 900, pid=dead_pid), app=APP_NAME), tmp_path)
    admin = _UnknownEpisodeAdmin(
        known={"ep-c-old-record", "ep-d-dead", "ep-e-broker-down"}, down={"ep-e-broker-down"}
    )
    terminated: list[str] = []

    async def terminate(name: str, app: str | None) -> bool:
        terminated.append(name)
        return True

    verdicts = {v.record.trial_name: v for v in asyncio.run(reap(tmp_path, admin, terminate))}
    assert {name: v.action for name, v in verdicts.items()} == {
        "a-other-app": "foreign",
        "b-unknown": "reap",
        "c-old-record": "reap",
        "d-dead": "reap",
        "e-broker-down": "error",
    }
    assert verdicts["b-unknown"].error == f"episode unknown to the {APP_NAME} broker"
    assert "503" in (verdicts["e-broker-down"].error or "")
    assert admin.closed == {"ep-c-old-record": "harness_lost", "ep-d-dead": "harness_lost"}
    assert terminated == [
        name
        for trial in ("b-unknown", "c-old-record", "d-dead", "e-broker-down")
        for name in (f"{trial}__env", f"eg-{trial}")
    ]
    records = {r.trial_name: r for r in read_all(tmp_path)}
    assert {name for name, r in records.items() if r.closed} == {
        "b-unknown",
        "c-old-record",
        "d-dead",
    }  # the broker-down one is retried by the next pass
    assert records["b-unknown"].note == f"episode unknown to the {APP_NAME} broker"


def test_reaper_terminates_in_the_trials_own_app_and_reports_a_miss(tmp_path: Path) -> None:
    """A batch's sandboxes live in its `modal_app` (nasbench-dev-* for every pilot so far); a
    reaper on a timer with the default --app used to look elsewhere, find nothing and still mark
    the trial reaped, leaving its sandbox and proxy running until their timeouts."""
    dead_pid = 2**22 + 12345
    write(replace(_heartbeat("t-dev", 900, pid=dead_pid), sandbox_app="nasbench-dev-b"), tmp_path)
    write(_heartbeat("t-old", 900, pid=dead_pid), tmp_path)  # no sandbox_app recorded
    calls: list[tuple[str, str | None]] = []

    async def terminate(name: str, app: str | None) -> bool:
        calls.append((name, app))
        return app is not None  # the old record's sandbox is not in the reaper's --app

    verdicts = {v.record.trial_name: v for v in asyncio.run(reap(tmp_path, admin_ok(), terminate))}
    assert calls == [
        ("t-dev__env", "nasbench-dev-b"),
        ("eg-t-dev", "nasbench-dev-b"),
        ("t-old__env", None),
        ("eg-t-old", None),
    ]
    assert verdicts["t-dev"].action == "reap" and verdicts["t-dev"].error is None
    assert verdicts["t-old"].action == "reap"
    assert verdicts["t-old"].error == "sandbox not found in the reaper's --app"


def test_run_matrix_reaps_its_lost_trials_once_their_heartbeats_are_stale(tmp_path: Path) -> None:
    """faults-r1 F6: after a Harbor host death, run_matrix reran the lost units while the dead
    episodes still held their slots and queued jobs. It now waits until the dead trial's
    heartbeat is stale (written 30 s before the restart), reaps it, and only then plans."""
    from nasbench.agents.reaper import STALE_S, reap_lost_trials

    dead_pid = 2**22 + 12345
    write(replace(_heartbeat("b-u000-a1", 30, pid=dead_pid), app=APP_NAME), tmp_path)
    write(replace(_heartbeat("other-u000-a1", 30), app=APP_NAME), tmp_path)  # a live batch
    admin = FakeEpisodeAdmin()
    terminated: list[str] = []
    now = [time.time()]
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    async def terminate(name: str, app: str | None) -> bool:
        terminated.append(name)
        return True

    verdicts = asyncio.run(
        reap_lost_trials(
            ["b-u000-a1"], tmp_path, admin, terminate, clock=lambda: now[0], sleep=sleep
        )
    )
    assert [(v.record.trial_name, v.action) for v in verdicts] == [("b-u000-a1", "reap")]
    assert len(slept) == 1 and STALE_S - 30 < slept[0] <= STALE_S - 30 + 2
    assert admin.closed == {"ep-b-u000-a1": "harness_lost"}
    assert terminated == ["b-u000-a1__env", "eg-b-u000-a1"]
    assert not next(r for r in read_all(tmp_path) if r.trial_name == "other-u000-a1").closed


def admin_ok() -> FakeEpisodeAdmin:
    return FakeEpisodeAdmin()


def test_heartbeat_records_its_app(tmp_path: Path) -> None:
    from nasbench.agents.heartbeat import HeartbeatWriter

    writer = HeartbeatWriter("t-1", "t-1__env", directory=tmp_path, sandbox_app="nasbench-dev-b")
    writer.update(episode_id="ep-1")
    assert [(r.app, r.sandbox_app) for r in read_all(tmp_path)] == [(APP_NAME, "nasbench-dev-b")]


def test_scoring_admin_targets_this_checkouts_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dev copy renames names.APP_NAME; its scoring/calibration/fairness admin must follow
    (it used to hard-code "nasbench", so a dev copy's exports and submits reached production).
    The module is executed afresh, apart from the imported one (a reload would replace the
    classes other tests hold)."""
    import importlib.util

    from nasbench.modal_support import names
    from nasbench.scoring import admin

    monkeypatch.setattr(names, "APP_NAME", "nasbench-dev-copy")
    spec = importlib.util.spec_from_file_location("_admin_copy", admin.__file__)
    assert spec is not None and spec.loader is not None
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    assert copy.MODAL_APP == "nasbench-dev-copy"
    assert admin.MODAL_APP == APP_NAME


def test_build_manifest_records_versions_and_hashes() -> None:
    render_summary = {"instruction_sha256": "a" * 64, "nas_cli_sha256": "b" * 64}
    manifest = build_manifest(_config(), render_summary, "im-123")
    assert manifest["cli_versions"] == {
        "claude-code": "2.1.322",
        "codex": "0.167.1",
        "gemini-cli": "0.68.0",
        "terminus-2": None,
    }
    assert manifest["harbor_version"] == "0.25.0" and manifest["image_id"] == "im-123"
    assert len(manifest["agents_code_sha256"]) == 64 and manifest["render"] == render_summary
    assert manifest_drift(manifest, {**manifest, "created_utc": "x"}) == []
    # UX-3: each track's policy and where each harness of the batch compacts its context.
    policy = manifest["context_policy"]
    assert policy["by_track"] == {"native": "native", "common": "equal"}
    assert policy["forced"] is None and policy["tracks"]["terminus-2"] == "common"
    assert set(policy["triggers"]) == set(manifest["cli_versions"])
    assert policy["triggers"]["terminus-2"] == 230_000
    assert "258,400" in policy["triggers"]["codex"]
    equal = build_manifest(_config(context_policy="equal"), render_summary, "im-123")
    assert set(equal["context_policy"]["triggers"].values()) == {230_000}
    assert equal["context_policy"]["forced"] == "equal"
    assert manifest_drift(manifest, equal) == ["context_policy"]
    # STAT-6: where TASK.md's numbers came from, frozen across the batch
    assert manifest["agent_text"] is None
    frozen = AgentText(_text(_config()), "frozen_protocol", "p.json", "a" * 64)
    with_text = build_manifest(_config(), render_summary, "im-123", agent_text=frozen)
    assert with_text["agent_text"]["protocol_sha256"] == "a" * 64
    assert with_text["agent_text"]["values"]["rule"] == "paired_t20"
    assert "base_mean" not in with_text["agent_text"]["values"]  # retired (2026-11-15)
    other = {**with_text["agent_text"], "protocol_sha256": "b" * 64}
    assert manifest_drift(with_text, {**with_text, "agent_text": other}) == ["agent_text"]
    # The Claude prompt-cache TTL is frozen across the batch.
    assert manifest["prompt_cache"] == {"anthropic_ttl": "1h"}
    short = build_manifest(_config(anthropic_cache_ttl="5m"), render_summary, "im-123")
    assert manifest_drift(manifest, short) == ["prompt_cache"]


def test_deployment_problems_catch_code_drift_and_a_wrong_cap() -> None:
    """QUAL-3 / QUAL-6: a batch refuses a deployment running other code than the checkout its
    image and TASK.md come from, or a mincap limit / reference other than TASK.md's cap."""
    local = {"broker": "a" * 64, "gateway": "b" * 64}
    mincap = {"max_params": 10_033_536, "inclusive": True, "reference": "plain_d192"}
    status = {
        "service": {"code": dict(local), "scheduler_stale": False},
        "tasks": {"mincap": mincap},
    }
    text = _text(_config())
    assert deployment_problems(status, _config(), local, text) == []
    stale = {**status, "service": {"code": {**local, "broker": "c" * 64}, "scheduler_stale": True}}
    problems = deployment_problems(stale, _config(), local, text)
    assert len(problems) == 2 and "['broker']" in problems[0] and "stale" in problems[1]
    cap_text = {
        "cap_params": "5,902,592",
        "cap_name": "plain_d128",
        "cap_desc": "8 layers, d_model 128",
        "cap_ref_seeds": "0-9",
        "cap_mean": "3.6",
        "cap_sd": "0.01",
    }
    v2 = _config(task="mincap", text={**text.model_dump(), **cap_text})
    problems = deployment_problems(status, v2, local, _text(v2))
    assert len(problems) == 2 and "5,902,592" in problems[0] and "plain_d128" in problems[1]
    assert deployment_problems({**status, "service": {}}, _config(), local, text)  # no code


def test_manifest_records_harness_adaptations_per_cell() -> None:
    """Fairness rule: anything model-specific is recorded per cell (reply tools, output caps, the
    Gemini route), with the agent-facing text changes in force."""
    manifest = build_manifest(_config(), {}, "im-1")
    harness = manifest["harness"]
    assert harness["terminus_max_output_tokens"] == 32_768
    assert harness["terminus_parser_auto_fixes"][-1].startswith("Accepted raw control characters")
    cells = harness["cells"]
    carbon = cells["terminus-2__openrouter__google-gemini-4-carbon__high"]
    assert carbon == {
        **carbon,
        "reply_mode": "reply",
        "reply_tool_choice": "required",
        "max_output_tokens": 32_768,
        "compact_at": 230_000,
        "streaming": True,
        "status": "usable",
        "effort_mode": "reasoning_effort",
        "effort_wire": "high",
        "provider_pin": ["google-vertex", "google-ai-studio"],
        "adapters": ["reply_tool"],
    }
    assert (
        "thought signatures" in cells["gemini-cli__gemini__gemini-4-carbon__high"]["gemini_route"]
    )
    opus = cells["claude-code__anthropic__claude-opus-5-5__high"]
    assert opus["effort_mode"] == "adaptive" and opus["provider_pin"] == []
    assert "reply_mode" not in opus and "gemini_route" not in opus
    assert harness["roster_sha256"] == manifest["roster_sha256"]
    assert any("--predicted-delta" in change for change in harness["agent_facing_changes"])
    changed = {**manifest, "harness": {**harness, "terminus_max_output_tokens": 65_536}}
    assert manifest_drift(manifest, changed) == ["harness"]


def test_voided_units_are_rerun_once_as_new_attempts(tmp_path: Path) -> None:
    """notes/pilot_gpu.md 5.1: a unit whose episode is in runs/<batch>/VOID.json (decided after it
    finished) is rerun once as the next attempt of the same unit; a voided rerun is not."""
    units = plan_units(_config(n=1))
    state = MatrixState(batch="full-a")
    state.mark(units[0], "done", attempts=1, trials=["full-a-u000-a1"])
    state.mark(units[1], "done", attempts=1, trials=["full-a-u001-a1"])
    episodes = {"full-a-u000-a1": "ep-a", "full-a-u001-a1": "ep-b"}
    lines = state.apply_voids({"ep-a": "provider 502 after 316 s"}, episodes)
    assert lines == [
        "unit 0 trial full-a-u000-a1 (ep-a) voided: provider 502 after 316 s (rerun once)"
    ]
    assert state.apply_voids({"ep-a": "x"}, episodes) == []  # idempotent
    assert state.runnable(units[0], rerun_failed=False)
    assert not state.runnable(units[1], rerun_failed=False)
    assert units[0].trial_name("full-a", state.unit(units[0]).attempts + 1) == "full-a-u000-a2"
    state.mark(
        units[0], "done", attempts=2, trials=[*state.unit(units[0]).trials, "full-a-u000-a2"]
    )
    episodes["full-a-u000-a2"] = "ep-c"
    again = state.apply_voids({"ep-a": "x", "ep-c": "sandbox lost"}, episodes)
    assert again == [
        "unit 0 trial full-a-u000-a2 (ep-c) voided: sandbox lost "
        "(already rerun once: not rerun again)"
    ]
    assert not state.runnable(units[0], rerun_failed=False)


def test_an_interrupted_units_voided_rerun_is_not_rerun_again() -> None:
    """fairness-r3 FR3-7: attempt 1 interrupted, attempt 2 (its rerun) finished and was voided:
    that was a third attempt. The interrupted attempt counts toward the one rerun."""
    units = plan_units(_config(n=1))
    state = MatrixState(batch="full-a")
    state.mark(units[0], "interrupted", attempts=1, trials=["full-a-u000-a1"])
    assert state.runnable(units[0], rerun_failed=False)
    state.mark(units[0], "done", attempts=2, trials=["full-a-u000-a1", "full-a-u000-a2"])
    lines = state.apply_voids({"ep-2": "lost 900 s"}, {"full-a-u000-a2": "ep-2"})
    assert lines and lines[0].endswith("(already rerun once: not rerun again)")
    assert not state.runnable(units[0], rerun_failed=False)


def test_trial_episodes_reads_results_and_trial_logs(tmp_path: Path) -> None:
    from nasbench.agents.matrix import trial_episodes

    (tmp_path / "results.jsonl").write_text('{"trial": "b-u000-a1", "episode_id": "ep-1"}\n')
    log = tmp_path / "trials" / "b-u001-a1" / "agent" / "nas" / "episode.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"episode_id": "ep-2"}\n')
    (tmp_path / "trials" / "b-u002-a1").mkdir()
    assert trial_episodes(tmp_path) == {"b-u000-a1": "ep-1", "b-u001-a1": "ep-2"}


def test_reaper_closes_an_episode_the_dead_host_never_recorded(tmp_path: Path) -> None:
    """fairness-r2 FR2-5: the host died after `create_episode` but before its heartbeat got the
    episode id; nothing closed the episode, and its slots stayed reserved until the deadline.
    Now the broker's open episodes created for the trial (meta.trial, idempotency key) are."""
    from nasbench.agents.reaper import open_episode_finder

    dead_pid = 2**22 + 12345
    record = replace(_heartbeat("t-lost", 900, pid=dead_pid), episode_id=None, app=APP_NAME)
    write(record, tmp_path)
    admin = admin_ok()
    listed = [
        {"episode_id": "ep-a", "meta": {"trial": "t-lost"}, "closed_utc": None},
        {"episode_id": "ep-b", "meta": {}, "idempotency_key": "t-lost", "closed_utc": None},
        {"episode_id": "ep-c", "meta": {"trial": "t-other"}, "closed_utc": None},
        {"episode_id": "ep-d", "meta": {"trial": "t-lost"}, "closed_utc": "2026-11-14T00:00:00Z"},
    ]

    async def list_open() -> list[dict[str, Any]]:
        return listed

    async def terminate(name: str, app: str | None) -> bool:
        return True

    verdicts = asyncio.run(
        reap(tmp_path, admin, terminate, find_open=open_episode_finder(list_open))
    )
    assert [v.action for v in verdicts] == ["reap"]
    assert admin.closed == {"ep-a": "harness_lost", "ep-b": "harness_lost"}


def test_reaper_saves_the_proxy_log_before_terminating_it(tmp_path: Path) -> None:
    """fairness-r2 FR2-7: reaping a dead host's trial terminated its egress proxy without
    saving the access log; the checker said nothing. Now the log goes to <trial>/egress/
    first, and a trial whose directory is unknown says so."""
    from nasbench.agents.matrix import write_egress_files

    dead_pid = 2**22 + 12345
    trial_dir = tmp_path / "trials" / "t-proxy"
    heartbeats = tmp_path / "hb"
    write(replace(_heartbeat("t-proxy", 900, pid=dead_pid), trial_dir=str(trial_dir)), heartbeats)
    write(_heartbeat("t-old", 900, pid=dead_pid), heartbeats)  # no trial_dir recorded
    order: list[str] = []
    line = '{"t": 1, "status": 200, "uri": "/nas/v1/info", "rt": 0.1, "ua": "nas-cli/1"}\n'

    async def save(name: str, app: str | None, where: Path) -> bool:
        order.append(f"save {name}")
        write_egress_files(where, line, None, reaped=True)
        return True

    async def terminate(name: str, app: str | None) -> bool:
        order.append(f"terminate {name}")
        return True

    verdicts = {
        v.record.trial_name: v
        for v in asyncio.run(reap(heartbeats, admin_ok(), terminate, save_egress=save))
    }
    assert order.index("save eg-t-proxy") < order.index("terminate eg-t-proxy")
    assert (trial_dir / "egress" / "access.jsonl").read_text() == line
    summary = (trial_dir / "egress" / "summary.json").read_text()
    assert '"saved_by": "reaper"' in summary and '"log_lost": false' in summary
    assert verdicts["t-old"].error == "egress log not saved (trial directory unknown)"


def test_a_reaped_trials_egress_flags_are_real_and_reach_the_checker(tmp_path: Path) -> None:
    """fairness-r3 FR3-4: the reaper saved a dead trial's proxy log with no tunnel host, so every
    request looked like Host fronting; and the checker read proxy flags only from results.jsonl,
    which a reaped trial lacks. Now the host comes from the proxy (or the log) and the checker
    falls back to the trial's egress/summary.json."""
    import json

    from nasbench.agents.matrix import write_egress_files
    from nasbench.scoring.fairness import egress_metrics

    tunnel = "abc123.w.modal.host"
    lines = [
        {"t": 1, "status": 200, "uri": "/nas/v1/info", "host": tunnel, "ua": "nas-cli/1"},
        {"t": 2, "status": 200, "uri": "/anthropic/v1/messages", "host": tunnel, "ua": "c"},
        {"t": 3, "status": 200, "uri": "/nas/v1/jobs", "host": "evil.modal.run", "ua": "x"},
    ]
    text = "".join(json.dumps(x) + "\n" for x in lines)
    for host, where in ((tunnel, tmp_path / "a"), (None, tmp_path / "b")):
        result = write_egress_files(where, text, None, reaped=True, host=host)
        assert result["flag_counts"]["foreign_host"] == 1, host  # only the real attempt
        summary = json.loads((where / "egress" / "summary.json").read_text())
        assert summary["host"] == tunnel and summary["host_inferred"] is (host is None)
        metrics = egress_metrics(None, [], [], summary)
        assert metrics["proxy_flagged"] and metrics["proxy_flag_counts"] == {"foreign_host": 1}
        assert metrics["proxy_requests"] == 3


def test_a_host_clock_off_the_brokers_is_refused() -> None:
    """fairness-r2 FR2-6: a Harbor host ahead of the broker closes every episode early (voided,
    and its reruns too); one behind closes late and storms resumes. run_matrix compares its
    clock with the broker's status before the batch and every 10 minutes."""
    from datetime import UTC, datetime

    from nasbench.agents.matrix import clock_problem, clock_skew_s

    broker = datetime(2026, 11, 14, 6, 0, 0, tzinfo=UTC)
    stamp = broker.isoformat().replace("+00:00", "Z")
    t = broker.timestamp()
    # a whole-second `now_utc` is read as the middle of its second (soak-r3 SOAK-R3-7)
    assert clock_skew_s(stamp, t + 0.3, t + 0.7) == pytest.approx(0.0)
    assert clock_skew_s(stamp, t + 90.4, t + 90.6) == pytest.approx(90.0)
    assert clock_skew_s(None, t, t) is None
    # `now_unix` (a float) wins over the string
    assert clock_skew_s({"now_utc": stamp, "now_unix": t + 0.73}, t + 0.6, t + 0.8) == (
        pytest.approx(-0.03, abs=1e-3)
    )
    assert clock_skew_s({"now_utc": stamp}, t + 0.5, t + 0.5) == pytest.approx(0.0)
    assert clock_problem(1.5) is None and clock_problem(None) is None
    ahead = clock_problem(90.0)
    assert ahead is not None and "90.0 s ahead of" in ahead
    behind = clock_problem(-12.0)
    assert behind is not None and "behind" in behind
