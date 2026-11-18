"""The host's own records stay out of the sandbox's reach (security-r7 SEC-R7-1).

Harbor's Modal environment makes the sandbox's `/logs/agent` world-writable and, after the run,
extracts it into the host trial's `agent/` directory. The live probe (sr7-mock) planted a
one-line `nas/terminus.jsonl` there and the host's real Terminus-2 log was replaced; the void
rule then voided the episode on a fake `llm_error`. These tests run Harbor's own download code
(`BaseEnvironment.download_dir_filtered` / `download_dir`) against a fake sandbox whose
`/logs/agent` holds planted `nas/terminus.jsonl`, `nas/episode.jsonl` and `trajectory.json`:
with the Terminus-2 include list the host's copies are unchanged, the void rule does not void,
and the checker's `host_log_tampered` / `unexpected_agent_files` catch what remains.
"""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from harbor.environments.base import BaseEnvironment
from harbor.models.task.config import TaskOS
from harbor.models.trial.config import AgentConfig

from nasbench.agents.hostlogs import (
    TERMINUS_SANDBOX_LOGS,
    copy_trajectories,
    host_dir_for,
    host_nas_dir,
    manifest_problems,
    trajectory_path,
    unexpected_agent_files,
    write_manifest,
)
from nasbench.scoring.fairness import Thresholds, check_episode
from nasbench.scoring.fairness_data import load_batch
from nasbench.scoring.void import infra_summary, trial_infra_inputs

T0 = datetime(2026, 11, 15, 6, 0, tzinfo=UTC)


def iso(at_s: float) -> str:
    return (T0 + timedelta(seconds=at_s)).isoformat(timespec="milliseconds")


def _ignore(*args: object, **kwargs: object) -> None:
    return None


class LocalSandbox:
    """The parts of a Harbor environment `download_dir_filtered` and `download_dir` use, over a
    local directory standing for the sandbox's filesystem (`root`)."""

    os = TaskOS.LINUX
    logger = SimpleNamespace(warning=_ignore, debug=_ignore)

    def __init__(self, root: Path) -> None:
        self.root = root

    def local(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    def _rewrite(self, command: str) -> str:
        """Sandbox paths (/logs, /tmp, /var at the start of a word) under `root`."""
        return re.sub(r"(?<![\w/.-])/(logs|tmp|var)/", f"{self.root}/\\1/", command)

    async def exec(self, command: str, **kwargs: Any) -> Any:
        result = subprocess.run(
            ["bash", "-c", self._rewrite(command)], capture_output=True, text=True
        )
        return SimpleNamespace(
            return_code=result.returncode, stdout=result.stdout, stderr=result.stderr
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        target = self.local(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source_path, target)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.local(source_path), target_path)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        shutil.copytree(self.local(source_dir), target_dir, dirs_exist_ok=True, symlinks=True)


def host_turn_log(t0: float) -> list[dict[str, Any]]:
    """A host log with two answered turns and no failed attempt."""
    calls = [{"outcome": "ok", "started": t0 + 10, "latency_s": 2.0}]
    return [
        {"t": t0 + 12, "event": "turn", "turn": 1, "outcome": "ok", "calls": calls},
        {"t": t0 + 72, "event": "turn", "turn": 2, "outcome": "ok", "calls": calls},
    ]


def make_trial(tmp_path: Path) -> tuple[Path, Path]:
    """A trial as the host leaves it at the end of the run (records in host/, the manifest
    written) and a sandbox whose /logs/agent holds planted files."""
    trial = tmp_path / "runs" / "b" / "trials" / "b-u000-a1"
    agent = trial / "agent"
    agent.mkdir(parents=True)
    host_nas = host_dir_for(agent) / "nas"
    host_nas.mkdir(parents=True)
    t0 = T0.timestamp()
    (host_nas / "episode.jsonl").write_text(
        json.dumps({"t": t0, "episode_id": "ep-1", "event": "created"}) + "\n"
    )
    (host_nas / "terminus.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in host_turn_log(t0))
    )
    (agent / "trajectory.json").write_text(json.dumps({"steps": [{"source": "agent"}]}))
    copy_trajectories(agent, host_dir_for(agent))
    write_manifest(host_dir_for(agent))
    sandbox = tmp_path / "sandbox"
    logs = sandbox / "logs" / "agent"
    (logs / "nas").mkdir(parents=True)
    (sandbox / "tmp").mkdir()
    fake = {"t": t0 + 30, "event": "llm_error", "error": "BadRequestError", "started": t0 + 1}
    (logs / "nas" / "terminus.jsonl").write_text(json.dumps(fake) + "\n")
    (logs / "nas" / "episode.jsonl").write_text(json.dumps({"episode_id": "ep-forged"}) + "\n")
    (logs / "trajectory.json").write_text(json.dumps({"steps": []}))
    (logs / "marker.txt").write_text("planted")
    (logs / "terminus_2.pane").write_text("$ ls\n")
    (sandbox / "etc-secret").write_text("root only")
    (logs / "shadow").symlink_to(sandbox / "etc-secret")
    return trial, sandbox


def snapshot(trial: Path) -> dict[str, bytes]:
    return {
        p.relative_to(trial).as_posix(): p.read_bytes()
        for p in sorted((trial / "host").rglob("*"))
        if p.is_file()
    }


def test_terminus_trials_download_only_the_pane_log(tmp_path: Path) -> None:
    """With the Terminus-2 include list Harbor extracts only `terminus_2.pane` (regular files
    of that name): every host record and the host's trajectory stay as written."""
    trial, sandbox = make_trial(tmp_path)
    before = snapshot(trial)
    trajectory = (trial / "agent" / "trajectory.json").read_bytes()
    env = LocalSandbox(sandbox)
    asyncio.run(
        BaseEnvironment.download_dir_filtered(  # pyright: ignore[reportArgumentType]
            env,  # pyright: ignore[reportArgumentType]
            source_dir="/logs/agent",
            target_dir=trial / "agent",
            include=list(TERMINUS_SANDBOX_LOGS),
        )
    )
    assert snapshot(trial) == before
    assert (trial / "agent" / "trajectory.json").read_bytes() == trajectory
    assert (trial / "agent" / "terminus_2.pane").read_text() == "$ ls\n"
    assert not (trial / "agent" / "marker.txt").exists()
    assert not (trial / "agent" / "nas").exists()
    assert manifest_problems(trial) == []
    assert unexpected_agent_files(trial) == []
    # the readers take the host's copies
    assert host_nas_dir(trial) == trial / "host" / "nas"
    assert trajectory_path(trial) == trial / "host" / "trajectory.json"
    events = trial_infra_inputs(trial.parent.parent, trial.name)["terminus_events"]
    assert [e["event"] for e in events] == ["turn", "turn"]


def episode_export(wall_s: float = 600.0) -> dict[str, Any]:
    episode = {
        "episode_id": "ep-1",
        "started_utc": iso(0),
        "deadline_utc": iso(wall_s),
        "closed_utc": iso(wall_s),
        "close_reason": "deadline",
        "meta": {"agent": "terminus-2"},
        "slots": 1,
    }
    return {"episode": episode, "jobs": [], "finals": [], "stats": {}, "gateway": {}}


def test_planted_host_logs_do_not_void_the_episode(tmp_path: Path) -> None:
    """The live probe's planted terminus.jsonl (one fake llm_error) voided the episode when it
    replaced the host's log; with the host's own copy the void rule finds nothing."""
    trial, sandbox = make_trial(tmp_path)
    asyncio.run(
        BaseEnvironment.download_dir_filtered(  # pyright: ignore[reportArgumentType]
            LocalSandbox(sandbox),  # pyright: ignore[reportArgumentType]
            source_dir="/logs/agent",
            target_dir=trial / "agent",
            include=list(TERMINUS_SANDBOX_LOGS),
        )
    )
    inputs = trial_infra_inputs(trial.parent.parent, trial.name)
    summary = infra_summary(episode_export(), [], **inputs)
    assert summary["void_reasons"] == []
    # the planted log, had it been read, voids (the finding's case)
    planted = [json.loads(line) for line in (sandbox / "logs/agent/nas/terminus.jsonl").open()]
    forged = infra_summary(episode_export(), [], **(inputs | {"terminus_events": planted}))
    assert forged["void_reasons"]


def test_a_full_download_is_caught_by_the_manifest_and_the_file_check(tmp_path: Path) -> None:
    """Defence in depth: if the sandbox's logs reach `agent/` anyway (Harbor's whole download,
    as before the include list), the planted files are `unexpected_agent_files`; a host record
    changed after the run is `host_log_tampered`."""
    trial, sandbox = make_trial(tmp_path)
    asyncio.run(LocalSandbox(sandbox).download_dir("/logs/agent", trial / "agent"))
    unexpected = unexpected_agent_files(trial)
    assert {"marker.txt", "nas/episode.jsonl", "nas/terminus.jsonl", "shadow"} <= set(unexpected)
    assert manifest_problems(trial) == []  # host/ untouched
    (trial / "host" / "nas" / "terminus.jsonl").write_text("{}\n")
    (trial / "host" / "trajectory.json").unlink()
    assert manifest_problems(trial) == ["nas/terminus.jsonl changed", "trajectory.json missing"]

    batch = trial.parent.parent
    (batch / "results.jsonl").write_text(
        json.dumps(
            {
                "trial": trial.name,
                "episode_id": "ep-1",
                "status": "done",
                "cell": {
                    "agent": "terminus-2",
                    "route": "anthropic",
                    "model": "claude-haiku-5-5",
                    "effort": "high",
                },
            }
        )
        + "\n"
    )
    (batch / "episodes").mkdir()
    (batch / "episodes" / f"{trial.name}.export.json").write_text(json.dumps(episode_export()))
    (loaded,) = load_batch(batch)
    out = check_episode(loaded, Thresholds())
    flagged = {f["code"]: f["detail"] for f in out["flags"]}
    assert "nas/terminus.jsonl changed" in flagged["host_log_tampered"]
    assert "marker.txt" in flagged["unexpected_agent_files"]


def test_batches_from_before_the_fix_read_agent_nas(tmp_path: Path) -> None:
    """Older trials (no host/) keep reading `agent/nas` and `agent/trajectory.json`; their
    `agent/nas` records are expected files there."""
    trial = tmp_path / "t"
    (trial / "agent" / "nas").mkdir(parents=True)
    (trial / "agent" / "nas" / "terminus.jsonl").write_text("")
    (trial / "agent" / "trajectory.json").write_text("{}")
    assert host_nas_dir(trial) == trial / "agent" / "nas"
    assert trajectory_path(trial) == trial / "agent" / "trajectory.json"
    assert manifest_problems(trial) is None
    assert unexpected_agent_files(trial) == []
    (trial / "agent" / "planted.sh").write_text("")
    assert unexpected_agent_files(trial) == ["planted.sh"]


def test_only_terminus_cells_get_the_include_list(tmp_path: Path) -> None:
    from nasbench.agents.batch import BatchConfig
    from nasbench.agents.matrix import plan_units, trial_config

    config = BatchConfig.model_validate(
        {
            "batch": "b",
            "task": "minparams",
            "wallclock_sec": 600,
            "slots": 1,
            "n": 1,
            "pilot": True,
            "gateway_url": "https://gw.example.modal.run",
            "admin": "fake",
            "egress": "direct",
            "cells": [
                {"agent": "terminus-2", "route": "anthropic", "model": "claude-haiku-5-5"},
                {"agent": "claude-code", "route": "anthropic", "model": "claude-haiku-5-5"},
            ],
        }
    )
    configs = {
        u.cell.agent: trial_config(config, u, 1, tmp_path, tmp_path).agent
        for u in plan_units(config)
    }
    assert isinstance(configs["terminus-2"], AgentConfig)
    assert configs["terminus-2"].include_logs == ["terminus_2.pane"]
    assert configs["claude-code"].include_logs == []


def test_the_hook_log_is_staged_by_root_and_never_through_a_symlink(tmp_path: Path) -> None:
    """security-r7 SEC-R7-4: the close copies the hook log as root into a root-only staging dir,
    refusing a symlinked log, and downloads it into the host's nas/ (never into /logs/agent)."""
    import logging

    from nasbench.agents.episode import HOOK_LOG_PATH, collect_hook_log

    sandbox = tmp_path / "sandbox"
    (sandbox / "tmp").mkdir(parents=True)

    env = LocalSandbox(sandbox)
    nas = tmp_path / "host" / "nas"
    logger = logging.getLogger("test")
    (sandbox / HOOK_LOG_PATH.lstrip("/")).write_text('{"kind": "hook"}\n')
    record = asyncio.run(collect_hook_log(env, nas, logger))  # pyright: ignore[reportArgumentType]
    assert (nas / "nas-hook-log.jsonl").read_text() == '{"kind": "hook"}\n'
    assert record["bytes"] == 17 and not record["truncated"] and record["refused"] is None
    # a symlinked hook log is refused (nothing staged, the host copy left as it was)
    (sandbox / HOOK_LOG_PATH.lstrip("/")).unlink()
    secret = tmp_path / "root-only"
    secret.write_text("not for the agent")
    (sandbox / HOOK_LOG_PATH.lstrip("/")).symlink_to(secret)
    (nas / "nas-hook-log.jsonl").unlink()
    record = asyncio.run(collect_hook_log(env, nas, logger))  # pyright: ignore[reportArgumentType]
    assert not (nas / "nas-hook-log.jsonl").exists()
    assert record["refused"] == "ELOOP"
    assert shlex.quote(HOOK_LOG_PATH)  # the path stays a plain token in the command


def test_the_manifest_lists_every_host_file(tmp_path: Path) -> None:
    host = tmp_path / "host"
    (host / "nas").mkdir(parents=True)
    (host / "nas" / "terminus.jsonl").write_text("a\n")
    (host / "trajectory.json").write_text("{}")
    manifest = write_manifest(host)
    assert set(manifest["files"]) == {"nas/terminus.jsonl", "trajectory.json"}
    assert manifest["written_unix"] <= time.time() + 1


def test_terminus_writes_its_records_to_host_and_hashes_them_at_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Terminus-2 run (upstream's loop stubbed): the episode log goes to `<trial>/host/nas`,
    the trajectory upstream wrote into the agent logs dir is copied to `<trial>/host/`, the
    manifest lists both, and the episode's HTTP client is closed (soak-r7 SOAK-R7-1)."""
    from harbor.agents.terminus_2.terminus_2 import Terminus2
    from harbor.models.agent.context import AgentContext

    from nasbench.agents.episode import EpisodeSession
    from nasbench.agents.terminus import NasTerminus2
    from tests.test_agents_loop import OPTIONS, FakeSandbox

    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True)
    agent = NasTerminus2(
        logs_dir=logs, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=600, **OPTIONS
    )
    agent.session_id = "trial__agent"
    sandbox = FakeSandbox(version="", exit_codes=[], segment_s=0)

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    async def upstream_run(self: Terminus2, *args: Any, **kwargs: Any) -> None:
        (self.logs_dir / "trajectory.json").write_text(json.dumps({"steps": [{"x": 1}]}))

    async def no_wait(self: EpisodeSession) -> None:
        return None

    monkeypatch.setattr(Terminus2, "setup", no_tmux)
    monkeypatch.setattr(Terminus2, "run", upstream_run)
    monkeypatch.setattr(EpisodeSession, "wait_for_deadline", no_wait)

    async def scenario() -> bool:
        environment = cast(BaseEnvironment, sandbox)
        await agent.setup(environment)
        llm = agent._llm  # pyright: ignore[reportPrivateUsage]
        client = llm.http_client()  # pyright: ignore[reportAttributeAccessIssue]
        await agent.run("task", environment, AgentContext())
        return bool(client._client.is_closed)  # pyright: ignore[reportPrivateUsage]

    assert asyncio.run(scenario())
    host = tmp_path / "trial" / "host"
    assert (host / "nas" / "episode.jsonl").exists() and not (logs / "nas").exists()
    assert (host / "trajectory.json").read_bytes() == (logs / "trajectory.json").read_bytes()
    listed = json.loads((host / "manifest.json").read_text())["files"]
    assert {"nas/episode.jsonl", "trajectory.json"} <= set(listed)
    assert manifest_problems(tmp_path / "trial") == []
