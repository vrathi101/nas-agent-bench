"""Hardening round 8 regressions (notes/hardening.md round 8): the hook log's capped, no-follow
staging (security-r8 SEC-R8-1), the capped pane log and egress log on the host's event loop
(SEC-R8-2), an agent that ends its own terminal (SEC-R8-3) and a late close during a broker
outage (faults-r8 FR8-3)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from nasbench.agents import episode as episode_mod
from nasbench.agents.adaptations import TerminalEndedPolicy
from nasbench.agents.episode import (
    HOOK_LOG_PATH,
    PANE_LOG_HEAD_BYTES,
    PANE_LOG_TAIL_BYTES,
    EpisodeSession,
    collect_hook_log,
    stage_pane_log,
)
from nasbench.agents.hostlogs import TERMINUS_SANDBOX_LOGS, TRIAL_PHASES, set_trial_phase
from nasbench.agents.matrix import finish_egress, watch_host_stalls, write_egress_files
from nasbench.agents.terminus import NasTerminus2, TerminalEndedError
from nasbench.modal_support.egress import split_access_log
from nasbench.scoring.fairness import Thresholds, check_episode
from nasbench.scoring.void import NORMAL_CLOSE, infra_summary
from tests.test_agents_loop import OPTIONS, FakeSandbox, LocalShell
from tests.test_fairness import export, inputs, iso, llm
from tests.test_host_logs import LocalSandbox

LOG = logging.getLogger("test_harden_r8")
MIB = 1024 * 1024


def _sandbox(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    for sub in ("tmp", "var", "logs/agent"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "logs").chmod(0o755)  # root-owned and closed to others, as in the Modal sandbox
    (root / "logs" / "agent").chmod(0o777)  # Harbor makes the agent's log dir world-writable
    return root


def _hook(root: Path) -> Path:
    return root / HOOK_LOG_PATH.lstrip("/")


# --- security-r8 SEC-R8-1: the hook log at close ---------------------------------------------


def test_a_huge_sparse_hook_log_is_staged_and_downloaded_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 1-GiB sparse plant (`truncate -s`): at most the cap is staged and downloaded, and the
    cut is recorded (it staged and downloaded 512 MB in 8 s before, about 140 GB within the
    staging limit)."""
    monkeypatch.setattr(episode_mod, "HOOK_LOG_MAX_BYTES", 1 * MIB)
    root = _sandbox(tmp_path)
    with _hook(root).open("wb") as handle:
        handle.truncate(1024 * MIB)
    nas = tmp_path / "host" / "nas"
    record = asyncio.run(collect_hook_log(cast(BaseEnvironment, LocalSandbox(root)), nas, LOG))
    kept = nas / "nas-hook-log.jsonl"
    assert kept.stat().st_size == 1 * MIB
    assert record["bytes"] == 1 * MIB and record["truncated"] is True
    assert record["original_size"] == 1024 * MIB and record["refused"] is None
    assert not (nas / "nas-hook-log.jsonl.part").exists()
    staged = root / "var" / "lib" / "nas-harness"
    assert (staged.stat().st_mode & 0o777) == 0o700
    assert (staged / "nas-hook-log.jsonl").stat().st_size == 1 * MIB


def test_a_flipping_symlink_never_stages_anything_but_a_capped_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check-then-copy race (65 of 400 runs staged a symlink, which the download followed as
    root to a root-only marker and to /dev/zero): an agent process swaps the path between a
    hard-linked regular file and symlinks with rename(2) while the host closes many times.
    Every download is the regular file's bytes, within the cap, or nothing."""
    monkeypatch.setattr(episode_mod, "HOOK_LOG_MAX_BYTES", 64 * 1024)
    root = _sandbox(tmp_path)
    hook = _hook(root)
    regular = root / "tmp" / "regular.jsonl"
    regular.write_text('{"decision": "block"}\n')
    marker = tmp_path / "root-only-marker"
    marker.write_text("root-only-marker-sr8")
    stop = threading.Event()

    def flip() -> None:
        n = 0
        while not stop.is_set():
            n += 1
            tmp = root / "tmp" / f".flip-{n}"
            if n % 3 == 0:
                os.link(regular, tmp)
            else:
                os.symlink(marker if n % 3 == 1 else "/dev/zero", tmp)
            os.rename(tmp, hook)

    flipper = threading.Thread(target=flip, daemon=True)
    flipper.start()
    nas = tmp_path / "host" / "nas"
    outcomes: list[str] = []
    try:
        for _ in range(60):
            (nas / "nas-hook-log.jsonl").unlink(missing_ok=True)
            env = cast(BaseEnvironment, LocalSandbox(root))
            record = asyncio.run(collect_hook_log(env, nas, LOG))
            kept = nas / "nas-hook-log.jsonl"
            if kept.exists():
                assert not kept.is_symlink()
                assert kept.read_bytes() == regular.read_bytes()
                outcomes.append("regular")
            else:
                outcomes.append(str(record["refused"]))
            staged = root / "var" / "lib" / "nas-harness" / "nas-hook-log.jsonl"
            assert not staged.is_symlink()
    finally:
        stop.set()
        flipper.join()
    assert "regular" in outcomes and "ELOOP" in outcomes  # both sides of the race were hit
    assert all(o in ("regular", "ELOOP") for o in outcomes)


def test_a_fifo_at_the_hook_log_path_neither_hangs_nor_is_staged(tmp_path: Path) -> None:
    root = _sandbox(tmp_path)
    os.mkfifo(_hook(root))
    nas = tmp_path / "host" / "nas"
    env = cast(BaseEnvironment, LocalSandbox(root))
    started = time.monotonic()
    record = asyncio.run(asyncio.wait_for(collect_hook_log(env, nas, LOG), 30))
    assert time.monotonic() - started < 20
    assert record["refused"] == "not a regular file"
    assert not (nas / "nas-hook-log.jsonl").exists()
    assert not (root / "var" / "lib" / "nas-harness" / "nas-hook-log.jsonl").exists()


class HangingDownload(LocalSandbox):
    """A sandbox whose file download never returns (Modal's copy_to_local has no timeout)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.download_started = asyncio.Event()

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        self.download_started.set()
        await asyncio.Event().wait()


def test_a_download_that_never_returns_is_given_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episode_mod, "HOOK_FETCH_TIMEOUT_S", 0.5)
    root = _sandbox(tmp_path)
    _hook(root).write_text('{"k": 1}\n')
    nas = tmp_path / "host" / "nas"
    started = time.monotonic()
    env = cast(BaseEnvironment, HangingDownload(root))
    record = asyncio.run(collect_hook_log(env, nas, LOG))
    assert time.monotonic() - started < 10
    assert record["refused"] == "timed out"
    assert not (nas / "nas-hook-log.jsonl").exists()
    assert not (nas / "nas-hook-log.jsonl.part").exists()


class StagingFakeSandbox(FakeSandbox):
    """test_agents_loop's FakeSandbox (setup, the egress check, the agent's commands) with the
    end-of-run staging commands run for real against a local directory, and a hanging download."""

    def __init__(self, root: Path, hang: bool) -> None:
        super().__init__(version="", exit_codes=[], segment_s=0)
        self.local_sandbox = HangingDownload(root) if hang else LocalSandbox(root)

    async def exec(self, command: str, *args: Any, **kwargs: Any) -> Any:
        if command.startswith(("cd / && python3 -I -c", "stat -c")):
            return await self.local_sandbox.exec(command)
        return await super().exec(command, *args, **kwargs)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self.local_sandbox.download_file(source_path, target_path)


def _terminus_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox: FakeSandbox, upstream: Any
) -> tuple[NasTerminus2, Path]:
    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True)
    agent = NasTerminus2(
        logs_dir=logs, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=600, **OPTIONS
    )
    agent.session_id = "trial__agent"

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    async def no_wait(self: EpisodeSession) -> None:
        return None

    monkeypatch.setattr(Terminus2, "setup", no_tmux)
    monkeypatch.setattr(Terminus2, "run", upstream)
    monkeypatch.setattr(EpisodeSession, "wait_for_deadline", no_wait)
    return agent, tmp_path / "trial" / "host"


def _episode_log(host: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (host / "nas" / "episode.jsonl").read_text().splitlines()]


def test_the_close_writes_the_manifest_when_the_hook_download_hangs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The advisory fetch is bounded: a download that never returns is given up, and the run
    still closes its client and writes host/manifest.json; the cut is recorded."""
    monkeypatch.setattr(episode_mod, "HOOK_FETCH_TIMEOUT_S", 0.5)
    root = _sandbox(tmp_path)
    _hook(root).write_text('{"k": 1}\n')
    sandbox = StagingFakeSandbox(root, hang=True)

    async def upstream(self: Terminus2, *args: Any, **kwargs: Any) -> None:
        (self.logs_dir / "trajectory.json").write_text(json.dumps({"steps": []}))

    agent, host = _terminus_run(tmp_path, monkeypatch, sandbox, upstream)

    async def scenario() -> None:
        environment = cast(BaseEnvironment, sandbox)
        await agent.setup(environment)
        await agent.run("task", environment, AgentContext())

    asyncio.run(asyncio.wait_for(scenario(), 60))
    assert (host / "manifest.json").exists()
    records = {r["event"]: r for r in _episode_log(host)}
    assert records["closed"]["reason"] == "deadline"
    assert records["hook_log"]["refused"] == "timed out"
    assert records["pane_log"]["refused"] == "absent"  # no pane in this sandbox


def test_a_cancellation_during_the_close_still_writes_the_host_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Harbor's backstop cancels the run while the close waits on the hook log's download: the
    pane is still staged, the client closed and host/manifest.json written (before, the
    cancellation skipped all three)."""
    monkeypatch.setattr(episode_mod, "HOOK_FETCH_TIMEOUT_S", 600.0)
    root = _sandbox(tmp_path)
    _hook(root).write_text('{"k": 1}\n')
    (root / "logs" / "agent" / "terminus_2.pane").write_text("$ ls\n")
    sandbox = StagingFakeSandbox(root, hang=True)

    async def upstream(self: Terminus2, *args: Any, **kwargs: Any) -> None:
        (self.logs_dir / "trajectory.json").write_text(json.dumps({"steps": []}))

    agent, host = _terminus_run(tmp_path, monkeypatch, sandbox, upstream)

    async def scenario() -> bool:
        environment = cast(BaseEnvironment, sandbox)
        await agent.setup(environment)
        llm_client = agent._llm  # pyright: ignore[reportPrivateUsage]
        client = llm_client.http_client()  # pyright: ignore[reportAttributeAccessIssue]
        task = asyncio.create_task(agent.run("task", environment, AgentContext()))
        local = cast(HangingDownload, sandbox.local_sandbox)
        await asyncio.wait_for(local.download_started.wait(), 30)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return bool(client._client.is_closed)  # pyright: ignore[reportPrivateUsage]

    assert asyncio.run(scenario())
    assert (host / "manifest.json").exists()
    events = [r["event"] for r in _episode_log(host)]
    assert "pane_log" in events
    assert (root / "logs" / "agent" / "terminus_2.pane").read_text() == "$ ls\n"


# --- security-r8 SEC-R8-2: the pane log and the egress log on the host's event loop ----------


class AsyncLocalSandbox(LocalSandbox):
    """LocalSandbox whose exec and transfers do not block the event loop (a Modal sandbox's
    don't), so a stall the host's own code causes shows in `watch_host_stalls`."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.find_lines: list[int] = []

    async def exec(self, command: str, **kwargs: Any) -> Any:
        from types import SimpleNamespace

        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", self._rewrite(command),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
        out, err = await proc.communicate()
        if "find . -type f" in command:
            self.find_lines.append(len(out.splitlines()))
        return SimpleNamespace(
            return_code=proc.returncode, stdout=out.decode(), stderr=err.decode()
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        def copy() -> None:
            target = self.local(target_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source_path, target)

        await asyncio.to_thread(copy)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        def copy() -> None:
            Path(target_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(self.local(source_path), target_path)

        await asyncio.to_thread(copy)


@contextlib.asynccontextmanager
async def stall_watch(batch: Path) -> AsyncGenerator[None]:
    """`watch_host_stalls` at a 1-s lateness threshold, wakes every 50 ms."""
    task = asyncio.create_task(watch_host_stalls(batch, interval_s=0.05, late_s=1.0))
    await asyncio.sleep(0.2)
    try:
        yield
    finally:
        await asyncio.sleep(0.2)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _harbor_download(env: AsyncLocalSandbox, target: Path) -> Any:
    return BaseEnvironment.download_dir_filtered(  # pyright: ignore[reportArgumentType]
        env,  # pyright: ignore[reportArgumentType]
        source_dir="/logs/agent",
        target_dir=target,
        include=list(TERMINUS_SANDBOX_LOGS),
    )


def _stalls(batch: Path) -> list[dict[str, Any]]:
    path = batch / "host_stalls.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def no_agent_user(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(episode_mod, "SANDBOX_AGENT_USER", "nasbench-test-no-such-user")
    yield


def test_a_huge_sparse_pane_reaches_the_host_capped_without_a_stall(
    tmp_path: Path, no_agent_user: None
) -> None:
    """A 2-GiB sparse pane log (security-r8 SEC-R8-2 planted 8 GB in 0.4 s; Harbor's extraction
    of 4 GB froze the loop 9.5 s): after the swap Harbor's own download extracts one capped file
    and the host's event loop never stalls for a second."""
    root = _sandbox(tmp_path)
    pane = root / "logs" / "agent" / "terminus_2.pane"
    with pane.open("wb") as handle:
        handle.write(b"first line\n")
        handle.truncate(2048 * MIB)
        handle.seek(2048 * MIB - 10)
        handle.write(b"last line\n")
    env = AsyncLocalSandbox(root)
    batch = tmp_path / "batch"
    batch.mkdir()
    trial = tmp_path / "trial"

    async def scenario() -> dict[str, Any]:
        async with stall_watch(batch):
            record = await stage_pane_log(cast(BaseEnvironment, env), LOG)
            await _harbor_download(env, trial / "agent")
        return record

    record = asyncio.run(scenario())
    kept = trial / "agent" / "terminus_2.pane"
    cap = PANE_LOG_HEAD_BYTES + PANE_LOG_TAIL_BYTES
    assert record["truncated"] is True and record["original_size"] == 2048 * MIB
    assert record["bytes"] == cap and kept.stat().st_size <= cap + 200
    data = kept.read_bytes()
    assert data.startswith(b"first line\n") and data.endswith(b"last line\n")
    assert b"bytes of the pane log left out" in data
    assert _stalls(batch) == []
    fresh = root / "logs" / "agent"
    assert (fresh.stat().st_mode & 0o777) == 0o755 and os.listdir(fresh) == ["terminus_2.pane"]
    assert (root / "logs" / "agent.sandbox" / "terminus_2.pane").stat().st_size == 2048 * MIB


def test_a_symlinked_pane_is_refused(tmp_path: Path, no_agent_user: None) -> None:
    root = _sandbox(tmp_path)
    marker = tmp_path / "root-only-marker"
    marker.write_text("root-only-marker-sr8")
    (root / "logs" / "agent" / "terminus_2.pane").symlink_to(marker)
    env = AsyncLocalSandbox(root)
    trial = tmp_path / "trial"

    async def scenario() -> dict[str, Any]:
        record = await stage_pane_log(cast(BaseEnvironment, env), LOG)
        await _harbor_download(env, trial / "agent")
        return record

    record = asyncio.run(scenario())
    assert record["refused"] == "ELOOP" and record["bytes"] == 0
    assert not (trial / "agent" / "terminus_2.pane").exists()
    assert os.listdir(root / "logs" / "agent") == []


def test_many_files_in_the_agent_log_dir_reach_neither_harbor_nor_the_loop(
    tmp_path: Path, no_agent_user: None
) -> None:
    """A /logs/agent with many files (the finding: 1M): after the swap Harbor's `find` lists the
    pane log alone, so neither its listing nor its filter runs over the agent's files."""
    root = _sandbox(tmp_path)
    agent_dir = root / "logs" / "agent"
    (agent_dir / "terminus_2.pane").write_text("$ ls\n")
    for i in range(20_000):
        (agent_dir / f"f{i:05d}").touch()
    env = AsyncLocalSandbox(root)
    batch = tmp_path / "batch"
    batch.mkdir()

    async def scenario() -> None:
        async with stall_watch(batch):
            await stage_pane_log(cast(BaseEnvironment, env), LOG)
            await _harbor_download(env, tmp_path / "trial" / "agent")

    asyncio.run(scenario())
    assert env.find_lines == [1]
    assert _stalls(batch) == []
    assert os.listdir(tmp_path / "trial" / "agent") == ["terminus_2.pane"]


def test_the_pane_staging_stops_the_agent_user_when_logs_is_not_root_only(
    tmp_path: Path, no_agent_user: None
) -> None:
    """If `/logs` itself were writable by others, the agent could recreate `/logs/agent` between
    the rename and the mkdir: its processes are stopped first, and that is recorded."""
    root = _sandbox(tmp_path)
    (root / "logs").chmod(0o777)
    (root / "logs" / "agent" / "terminus_2.pane").write_text("x")
    record = asyncio.run(stage_pane_log(cast(BaseEnvironment, AsyncLocalSandbox(root)), LOG))
    assert record["killed"] is True and record["bytes"] == 1


class BigLogProxy:
    """An egress handle whose access log has `lines` requests; read capped at `cap` bytes."""

    def __init__(self, lines: int, cap: int | None = None) -> None:
        line = json.dumps(
            {"t": 1.0, "method": "GET", "uri": "/nas/v1/x", "host": "eg.example", "status": 400}
        )
        text = "\n".join([line] * lines) + "\n"
        self.access_log_bytes = len(text.encode())
        self.text = text if cap is None else text[:cap]
        self.info = None

    async def access_log(self) -> str:
        return self.text

    async def stop(self) -> None:
        return None


def test_a_huge_access_log_is_parsed_off_the_loop_and_its_cut_recorded(tmp_path: Path) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    proxy = BigLogProxy(300_000, cap=20 * MIB)

    async def scenario() -> dict[str, Any]:
        async with stall_watch(batch):
            return await finish_egress(cast(Any, proxy), tmp_path / "trial")

    summary = asyncio.run(scenario())
    assert _stalls(batch) == []
    assert summary["log_truncated"] is True
    full = json.loads((tmp_path / "trial" / "egress" / "summary.json").read_text())
    assert full["log_truncated"] is True and full["log_bytes"] == proxy.access_log_bytes
    whole = write_egress_files(tmp_path / "t2", "", None, log_bytes=0)
    assert whole["log_truncated"] is False


def test_the_capped_access_log_read_splits_size_and_text() -> None:
    assert split_access_log('123\n{"a": 1}\n') == ('{"a": 1}\n', 123)
    assert split_access_log("") == ("", None)
    assert split_access_log("0\n") == ("", 0)


def test_a_host_stall_names_the_trials_in_an_end_of_run_phase(tmp_path: Path) -> None:
    """The stall row names the trial whose teardown was running (security-r8 SEC-R8-2), and the
    checker's host_stall flag says so."""
    clock = iter([0.0, 1.0, 9.0, 10.0])
    wall = iter([100.0, 108.0, 109.0])
    calls = 0

    async def sleep(_: float) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            set_trial_phase("b-u001-a1", "harbor_teardown")
        if calls > 3:
            raise asyncio.CancelledError

    async def run() -> None:
        with contextlib.suppress(asyncio.CancelledError):
            await watch_host_stalls(
                tmp_path, interval_s=1.0, late_s=5.0, clock=lambda: next(clock),
                wall=lambda: next(wall), sleep=sleep,
            )  # fmt: skip

    try:
        asyncio.run(run())
    finally:
        set_trial_phase("b-u001-a1", None)
    (row,) = _stalls(tmp_path)
    assert row["phases"] == {"b-u001-a1": "harbor_teardown"} and row["seconds"] == 7.0
    assert TRIAL_PHASES == {}
    start = iso(0)
    from datetime import datetime

    t0 = datetime.fromisoformat(start).timestamp()
    rows = [{"start": t0 + 100, "end": t0 + 200, "seconds": 100.0, "phases": row["phases"]}]
    checked = check_episode(inputs(host_stalls=rows), Thresholds())
    detail = next(f["detail"] for f in checked["flags"] if f["code"] == "host_stall")
    assert "during b-u001-a1 harbor_teardown" in detail


# --- security-r8 SEC-R8-3: the agent ends its own terminal ------------------------------------


class TmuxShell(LocalShell):
    """LocalShell with the attribute Harbor's TmuxSession names in its send errors."""

    session_id = "local"


def _local_tmux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: TerminalEndedPolicy = "end"
) -> tuple[NasTerminus2, Any]:
    """An agent and a real local tmux session. The round-8 tests run policy (a), "end", which
    must stay as it was (TERMINAL_ENDED_POLICY's alternative since 2026-11-16, when "restart"
    became the track rule; tests/test_precompact_restart.py has the restart tests)."""
    monkeypatch.setattr("nasbench.agents.terminus.POLL_INTERVAL_S", 0.05)
    shell = TmuxShell(tmp_path)
    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("nasbench.agents.adaptations.TERMINAL_ENDED_POLICY", policy)
    agent = NasTerminus2(
        logs_dir=logs, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=60, **OPTIONS
    )
    assert agent._terminal_policy == policy  # pyright: ignore[reportPrivateUsage]
    from types import SimpleNamespace

    # The host's records only (no episode): `nas/terminus.jsonl` under the trial's host/.
    agent._episode_session = cast(  # pyright: ignore[reportPrivateUsage]
        EpisodeSession,
        SimpleNamespace(nas_dir=tmp_path / "trial" / "host" / "nas", seconds_left=lambda: 600.0),
    )
    session = TmuxSession(
        session_name=agent.name(),
        environment=cast(BaseEnvironment, shell),
        logging_path=tmp_path / "terminus_2.pane",  # pyright: ignore[reportArgumentType]
        local_asciinema_recording_path=None,
        remote_asciinema_recording_path=None,
    )
    return agent, session


async def _start(shell_session: Any) -> None:
    command = "tmux new-session -d -s terminus-2 -x 160 -y 40 'bash --norc --noprofile'"
    await shell_session.environment.exec(command)


needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="needs tmux")


@needs_tmux
@pytest.mark.parametrize(
    "keys",
    [["tmux kill-server\n", "ls\n"], ["exit\n", "echo hi\n"], ["kill -9 $$\n", "echo hi\n"]],
)
def test_a_send_after_the_agent_ended_its_terminal_is_terminal_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keys: list[str]
) -> None:
    """A real tmux: the reply's first command ends the terminal (the server, the last shell),
    the next send fails. Before, that RuntimeError ended the run as an 'error' (voided, rerun
    once); now it is `TerminalEndedError`, logged, and the reply goes to the trajectory."""
    agent, session = _local_tmux(tmp_path, monkeypatch)
    calls = [Command(keystrokes=k, duration_sec=0.5) for k in keys]

    async def scenario() -> None:
        await _start(session)
        execute = agent._execute_commands  # pyright: ignore[reportPrivateUsage]
        agent._inflight = {  # pyright: ignore[reportPrivateUsage]
            "timestamp": "2026-11-15T06:00:00+00:00",
            "response": type("R", (), {"usage": None, "model_name": None,
                                       "reasoning_content": None})(),
            "analysis": "a", "plan": "p", "commands": calls, "complete": False, "turn": 3,
        }  # fmt: skip
        try:
            await execute(calls, session)
        finally:
            await session.environment.exec("tmux kill-server")

    with pytest.raises(TerminalEndedError):
        asyncio.run(scenario())
    steps = agent._trajectory_steps  # pyright: ignore[reportPrivateUsage]
    assert steps and (steps[-1].extra or {}).get("terminal_ended") is True
    log = tmp_path / "trial" / "host" / "nas" / "terminus.jsonl"
    events = [json.loads(x) for x in log.read_text().splitlines()]
    assert [e["event"] for e in events] == ["terminal_ended", "terminal_ended_inflight"]
    assert events[0]["where"] == "send_keys" and events[0]["turn"] == 0


@needs_tmux
def test_a_send_failing_while_the_terminal_lives_is_still_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, session = _local_tmux(tmp_path, monkeypatch)

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("failed to send non-blocking keys")

    async def scenario() -> None:
        await _start(session)
        monkeypatch.setattr(session, "send_keys", broken)
        try:
            await agent._run_commands(  # pyright: ignore[reportPrivateUsage]
                [Command(keystrokes="ls\n", duration_sec=0.2)], session
            )
        finally:
            await session.environment.exec("tmux kill-server")

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(scenario())
    assert not isinstance(caught.value, TerminalEndedError)


@needs_tmux
@pytest.mark.parametrize("kill", ["tmux kill-server\n", "(sleep 0.3; tmux kill-server) &\n"])
def test_upstreams_check_before_a_turn_is_the_same_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill: str
) -> None:
    """A lone `tmux kill-server` (or a background kill landing during the next, slow LLM call):
    upstream's loop sees the session gone before its next turn and returns quietly, which ended
    the run as 'deadline'; now it is the same `TerminalEndedError`."""
    agent, session = _local_tmux(tmp_path, monkeypatch)

    async def upstream_loop(self: Terminus2, *args: Any, **kwargs: Any) -> None:
        await self._execute_commands(  # pyright: ignore[reportPrivateUsage]
            [Command(keystrokes=kill, duration_sec=0.2)], session
        )
        await asyncio.sleep(1.0)  # the next LLM call
        assert not await session.is_session_alive()  # upstream's check: it returns

    monkeypatch.setattr(Terminus2, "_run_agent_loop", upstream_loop)
    agent._session = session  # pyright: ignore[reportPrivateUsage]

    async def scenario() -> None:
        await _start(session)
        try:
            from nasbench.agents.terminus_llm import NasChat

            chat = object.__new__(NasChat)  # upstream's loop is stubbed: the chat is not used
            await agent._run_agent_loop("prompt", chat)  # pyright: ignore[reportPrivateUsage]
        finally:
            await session.environment.exec("tmux kill-server")

    with pytest.raises(TerminalEndedError):
        asyncio.run(scenario())
    log = tmp_path / "trial" / "host" / "nas" / "terminus.jsonl"
    events = [json.loads(x) for x in log.read_text().splitlines()]
    assert [(e["event"], e["where"]) for e in events] == [("terminal_ended", "turn_start")]


def test_an_ended_terminal_closes_at_the_deadline_and_is_not_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run: TerminalEndedError ends the loop, the host waits for the deadline and closes as
    'terminal_ended', a normal close: the void rule finds nothing (an 'error' close before the
    deadline is 'closed early'), the checker flags it for review."""
    sandbox = FakeSandbox(version="", exit_codes=[], segment_s=0)

    async def upstream(self: Terminus2, *args: Any, **kwargs: Any) -> None:
        (self.logs_dir / "trajectory.json").write_text(json.dumps({"steps": []}))
        raise TerminalEndedError("the terminal session ended")

    agent, host = _terminus_run(tmp_path, monkeypatch, sandbox, upstream)

    async def scenario() -> None:
        environment = cast(BaseEnvironment, sandbox)
        await agent.setup(environment)
        await agent.run("task", environment, AgentContext())

    asyncio.run(scenario())
    closed = next(r for r in _episode_log(host) if r["event"] == "closed")
    assert closed["reason"] == "terminal_ended" and "terminal_ended" in NORMAL_CLOSE
    ended = export(wall_s=600, close_reason="terminal_ended")
    assert infra_summary(ended, [llm(10)])["void_reasons"] == []
    early = export(wall_s=600, close_reason="error", closed_utc=iso(300))
    assert infra_summary(early, [llm(10)])["void_reasons"] == ["closed early (error)"]
    from datetime import datetime

    t0 = datetime.fromisoformat(iso(0)).timestamp()
    events = [{"t": t0 + 300, "event": "terminal_ended", "turn": 4, "where": "send_keys"}]
    checked = check_episode(
        inputs(export=export(close_reason="terminal_ended"), terminus_events=events),
        Thresholds(),
    )
    codes = {f["code"] for f in checked["flags"]}
    assert "terminal_ended" in codes and "void_rule" not in codes


# --- faults-r8 FR8-3: a late close during a broker outage -----------------------------------


def test_a_late_close_during_a_broker_restart_is_not_the_host_clock() -> None:
    restart = {"restarted_utc": iso(1260), "down_from_utc": iso(1190), "down_s": 70.0}
    late = export(closed_utc=iso(1262))
    late["stats"]["broker_restarts"] = [restart]
    checked = check_episode(inputs(export=late), Thresholds())
    codes = {f["code"]: f["detail"] for f in checked["flags"]}
    assert "host_clock" not in codes
    assert "broker unreachable at close" in codes["broker_unreachable_at_close"]
    # the host's own close record written that late: its call waited, the clock did not run late
    from datetime import datetime

    deadline = datetime.fromisoformat(iso(1200)).timestamp()
    log = [{"t": deadline + 61.0, "event": "closed", "reason": "deadline"}]
    checked = check_episode(
        inputs(export=export(closed_utc=iso(1262)), episode_log=log), Thresholds()
    )
    codes = {f["code"] for f in checked["flags"]}
    assert "broker_unreachable_at_close" in codes and "host_clock" not in codes
    # neither: the host clock stays the suspect
    checked = check_episode(inputs(export=export(closed_utc=iso(1262))), Thresholds())
    assert "host_clock" in {f["code"] for f in checked["flags"]}


# --- faults-r8 FR8-4: an egress outage starts at the last passing check ----------------------


class FreezingProxy:
    """Passes its first health checks, then (frozen) fails each after a 30-s timeout, then
    recovers."""

    info = None

    def __init__(self, passes: int, failures: int) -> None:
        self.passes, self.failures, self.calls = passes, failures, 0

    async def alive(self) -> bool:
        return True

    async def healthy(self) -> tuple[bool, str]:
        self.calls += 1
        failing = self.passes < self.calls <= self.passes + self.failures
        return (not failing), "timed out" if failing else "ok"

    async def gateway_healthy(self) -> tuple[bool, str]:
        return True, "ok"

    async def access_log(self) -> str:
        return ""

    async def stop(self) -> None:
        return None


def test_a_freeze_just_after_a_passing_check_counts_from_that_check(tmp_path: Path) -> None:
    """The proxy froze right after a check passed at t=30 (the watch polls every 30 s): the
    outage counts from that check, conservatively, not from the next (failing) one at t=60."""
    from nasbench.agents.matrix import watch_egress

    now = [0.0]
    proxy = FreezingProxy(passes=1, failures=2)
    original = proxy.healthy

    async def alive() -> bool:
        now[0] += 30.0  # the watch interval passes before each poll
        return True

    async def healthy() -> tuple[bool, str]:
        ok, detail = await original()
        if not ok:
            now[0] += 30.0  # a failing probe times out after 30 s
        return ok, detail

    proxy.alive = alive  # type: ignore[method-assign]
    proxy.healthy = healthy  # type: ignore[method-assign]

    async def run() -> None:
        async def trial() -> None:
            await asyncio.sleep(0.3)

        task = asyncio.create_task(trial())
        events = tmp_path / "events.jsonl"
        await watch_egress(cast(Any, proxy), task, events, interval_s=0.01, clock=lambda: now[0])

    asyncio.run(run())
    rows = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    (start,) = [r for r in rows if r["event"] == "egress_outage_start"]
    end = [r for r in rows if r["event"] == "egress_outage_end"][0]
    # the passing check ends at 30; failing checks sent at 60 and 120 (each timing out after
    # 30 s); the next one passes at 180: the outage runs 30 -> 180 (it ran 60 -> 180 before)
    assert start["start"] == 30.0
    assert end["seconds"] == 150.0 and not end.get("open_at_end")


# --- faults-r8 FR8-1: failed calls retried inside a Terminus-2 turn ---------------------------


def _t(seconds: float) -> float:
    from datetime import datetime

    return datetime.fromisoformat(iso(seconds)).timestamp()


def test_a_watchdog_abort_then_an_answer_counts_the_watchdogs_wait() -> None:
    """A stream gone quiet that the host's no-event watchdog aborted (HarnessStreamStall) and
    the retry answered, inside one attempt: no `llm_error` event, so the void rule never saw
    it; the turn's failed call now counts from its start to the retry's, as the harness's."""
    from nasbench.scoring.void import terminus_lost_spans

    calls = [
        {"outcome": "error", "error": "HarnessStreamStall('no event for 1800 s')",
         "started": _t(100), "latency_s": 1800.0},
        {"outcome": "ok", "started": _t(1904), "latency_s": 5.0},
    ]  # fmt: skip
    turn = {"t": _t(1910), "event": "turn", "turn": 3, "outcome": "ok", "calls": calls}
    spans = terminus_lost_spans([turn], end=_t(7200), start=_t(0))
    assert spans == [(_t(100), _t(1904), "harness")]
    summary = infra_summary(export(wall_s=7200), [llm(50)], terminus_events=[turn])
    assert summary["lost"]["terminus_error_seconds"] == 1804.0
    assert summary["void_reasons"]  # over the 360-s limit of a 2-h episode


def test_a_call_cut_mid_stream_with_no_gateway_record_counts_from_the_host_log() -> None:
    """A provider-looking cut the gateway never logged (its record lost to a restart): the host
    log's failed call counts as the provider's, from its start to the retry's; a harness
    abort logged by the gateway during it makes it the harness's."""
    from nasbench.scoring.void import terminus_lost_spans

    calls = [
        {"outcome": "error", "error": "MidStreamFallbackError('Provider returned error')",
         "started": _t(200), "latency_s": 40.0},
        {"outcome": "error", "error": "ContextLengthExceededError('too long')",
         "started": _t(244), "latency_s": 1.0},
        {"outcome": "ok", "started": _t(246), "latency_s": 5.0},
    ]  # fmt: skip
    turn = {"t": _t(252), "event": "turn", "turn": 5, "outcome": "ok", "calls": calls}
    assert terminus_lost_spans([turn], end=_t(1200)) == [(_t(200), _t(244), "provider")]
    aborted = terminus_lost_spans([turn], end=_t(1200), harness_aborts=[_t(240)])
    assert aborted == [(_t(200), _t(244), "harness")]
    # a turn whose retries all failed is the llm_error path's (unchanged), counted once
    failed = {"t": _t(400), "event": "llm_error", "error": "APIError('x')", "started": _t(300)}
    later = {"t": _t(460), "event": "turn", "turn": 6, "outcome": "ok",
             "calls": [{"outcome": "error", "error": "APIError('x')", "started": _t(300),
                        "latency_s": 2.0},
                       {"outcome": "ok", "started": _t(450), "latency_s": 2.0}]}  # fmt: skip
    summary = infra_summary(export(), [llm(50)], terminus_events=[failed, later])
    assert summary["lost"]["terminus_error_seconds"] == 150.0


# --- fairness-r8 FR8-1: the prompt providers add to every call --------------------------------

ROSTER_BASE = (
    'schema = 2\n[[model]]\nid = "x/y"\nlab = "X"\nfamily = "y"\nroutes = ["openrouter"]\n'
    'released = "2026"\ntier = "small"\nprice = { input = 1, cache_read = 1, cache_write = 1,'
    ' output = 1 }\ncontext = 1000\nmax_output = 100\neffort = "reasoning_effort"\n'
    'levels = ["high"]\nprovider = ["p"]\nstatus = "usable"\n'
)


def test_the_roster_validates_prompt_overhead() -> None:
    from nasbench.roster import RosterError, parse, roster

    assert parse((ROSTER_BASE + "prompt_overhead = 1243\n").encode()).entries[0].prompt_overhead
    assert parse((ROSTER_BASE + "prompt_overhead = 0\n").encode()).entries[0].prompt_overhead == 0
    assert parse(ROSTER_BASE.encode()).entries[0].prompt_overhead is None  # unmeasured
    for bad in ("prompt_overhead = -3\n", "prompt_overhead = 12\n", "prompt_overhead = 1.5\n",
                'prompt_overhead = "1K"\n', "prompt_overhead = true\n"):  # fmt: skip
        with pytest.raises(RosterError):
            parse((ROSTER_BASE + bad).encode())
    r = roster()  # results/roster_check_r8.jsonl
    assert 1100 < (r.get("x-ai/grok-4.7").prompt_overhead or 0) < 1400
    assert r.get("z-ai/glm-5.3").prompt_overhead == 0
    assert r.get("claude-opus-5-5").prompt_overhead == 0
    assert r.get("gpt-6-luna").prompt_overhead == 0
    assert r.get("meta-llama/llama-4-scout").prompt_overhead is None  # no endpoint left


def test_cells_record_and_the_report_names_a_hidden_prompt() -> None:
    from nasbench.agents.adaptations import cell_adaptations, roster_facts
    from nasbench.scoring.report import adaptation_parts

    grok = cell_adaptations("terminus-2", "openrouter", "x-ai/grok-4.7", "high", 230_000)
    assert grok["provider_prompt_overhead"] == roster_facts("x-ai/grok-4.7")["prompt_overhead"]
    hidden = [p for p in adaptation_parts(grok, "high") if "hidden system prompt" in p]
    assert hidden and hidden[0].startswith("provider adds ~1,2")
    glm = cell_adaptations("terminus-2", "openrouter", "z-ai/glm-5.3", "high", 230_000)
    assert glm["provider_prompt_overhead"] == 0
    assert not any("hidden" in p for p in adaptation_parts(glm, "high"))
    # under 100 tokens is not named (Kimi K3.1 Pro: 87)
    kimi = cell_adaptations("terminus-2", "openrouter", "moonshotai/kimi-k3.1-pro", "high", 230_000)
    assert not any("hidden" in p for p in adaptation_parts(kimi, "high"))
    # a manifest from before the record falls back to the roster's value, labelled
    old = {"reply_mode": "text"}
    fallback = adaptation_parts(old, "high", overhead_model="x-ai/grok-4.7")
    assert any(
        "hidden system prompt" in p and "not in this batch's manifest" in p for p in fallback
    )
    assert not any("hidden" in p for p in adaptation_parts(old, "high"))
    # native cells carry no such fact (the common track only)
    native = cell_adaptations("claude-code", "anthropic", "claude-haiku-5-5", "high", 230_000)
    assert "provider_prompt_overhead" not in native


def soak_r7_cells() -> list[dict[str, Any]]:
    """soak-r7-2h's common-track cells: the first prompt's provider tokens (the same 14.3 KB
    for every text-mode cell), each cell's trigger, and the roster's measured overheads."""
    first = {
        "gpt-6-luna": 3447, "gpt-6.1-sol": 3447, "z-ai/glm-5.3": 3448,
        "moonshotai/kimi-k3.1-pro": 3505, "deepseek/deepseek-v4.1-flash": 3539,
        "qwen/qwen3.8-max-prime": 3675, "google/gemini-3.8-flash": 3696,
        "google/gemini-4-carbon": 3997, "x-ai/grok-4.7": 4714, "claude-sonnet-5-5": 5086,
        "claude-haiku-5-5": 5086, "claude-opus-5-5": 5086,
    }  # fmt: skip
    from nasbench.roster import roster

    cells: list[dict[str, Any]] = []
    for model, tokens in first.items():
        cells.append(
            {
                "cell": model,
                "track": "common",
                "first_prompt_tokens": tokens,
                "compact_at": 230_000,
                "prompt_overhead": roster().get(model).prompt_overhead,
                "reply_tool_schema": model == "google/gemini-4-carbon",
            }
        )
    return cells


def test_trigger_content_equiv_subtracts_the_providers_own_prompt() -> None:
    """fairness-r8 FR8-1: on soak-r7-2h, FR7-4's metric read Grok 4.7's 1.2K hidden tokens as
    a denser tokenizer (168K, named); less its own prompt it is about 226K, near GLM, and is not
    named. Claude's density is real (156K, named); Carbon's first prompt carries the reply
    tool's schema and is named apart."""
    from nasbench.scoring.report import set_trigger_content_equiv, trigger_content_note

    cells = soak_r7_cells()
    set_trigger_content_equiv(cells)
    equiv = {c["cell"]: c["trigger_content_equiv"] for c in cells}
    assert 220_000 < equiv["x-ai/grok-4.7"] < 230_000
    # the leanest, less its own prompt, is Kimi K3.1 Pro (3,505 - 87): GPT-6 and GLM read 228K
    assert all(226_000 < equiv[m] <= 230_000 for m in ("gpt-6-luna", "z-ai/glm-5.3"))
    assert 153_000 < equiv["claude-opus-5-5"] < 157_000
    note = trigger_content_note(cells) or ""
    assert "x-ai/grok-4.7" not in note
    assert f"claude-opus-5-5 {equiv['claude-opus-5-5'] // 1000}K" in note
    assert "reply-tool schema" in note and "google/gemini-4-carbon" in note
    # without the overheads (FR7-4's metric) Grok was named
    for c in cells:
        c["prompt_overhead"] = 0
    set_trigger_content_equiv(cells)
    assert "x-ai/grok-4.7 168K" in (trigger_content_note(cells) or "")


# --- fairness-r8 FR8-3: one reading of reasoning-state retention per cell ---------------------


def test_one_state_retention_per_cell_for_checker_counter_and_report() -> None:
    """The openai route's older models drop resent reasoning by API default (gpt-5.3-codex: a
    false `state_retention` flag before); Fable 5.1 on OpenRouter is unmeasured; Gemini's
    signature cells are named in the report; ContextCounter leaves the reasoning out of the
    anchor where it is not counted."""
    from nasbench.agents.adaptations import cell_adaptations
    from nasbench.agents.models import ModelRef
    from nasbench.agents.terminus import cell_state_retention
    from nasbench.scoring.report import adaptation_parts
    from tests.test_fairness import busy_jobs

    def chain(model: str, route: Literal["openai", "openrouter"]) -> list[dict[str, Any]]:
        out, prompt = [], 10_000
        path = (
            "/openai/v1/responses" if route == "openai" else "/openrouter/api/v1/chat/completions"
        )
        for k in range(15):
            tokens = {"input": prompt, "output": 2_000, "reasoning": 1_500}
            out.append(llm(10 + 60 * k, 5.0, model=model, path=path, tokens=tokens))
            prompt += 800  # short pairs: the resent reasoning did not count
        return out

    def flags(model: str, route: Literal["openai", "openrouter"]) -> list[str]:
        cell = {"agent": "terminus-2", "route": route, "model": model, "effort": "high"}
        ex = export(model=model, route=route, jobs=busy_jobs(1200))
        checked = check_episode(inputs(chain(model, route), cell=cell, export=ex), Thresholds())
        assert checked["metrics"]["state_kept"] == cell_state_retention(ModelRef(route, model))
        return [f["code"] for f in checked["flags"]]

    assert "state_retention" not in flags("gpt-5.3-codex", "openai")  # dropped by API default
    assert "state_retention" in flags("gpt-6-luna", "openai")  # kept: short pairs are flagged
    fable = cell_adaptations("terminus-2", "openrouter", "anthropic/claude-fable-5.1", "high",
                             230_000)  # fmt: skip
    assert fable["state_kept_by_provider"] == "unmeasured"
    assert fable["state_retention"] == "unmeasured"
    assert "state retention unmeasured" in adaptation_parts(fable, "high")
    codex = cell_adaptations("terminus-2", "openai", "gpt-5.3-codex", "high", 230_000)
    assert codex["state_retention"] == "dropped" and "not counted" in codex["compact_unit"]
    carbon = cell_adaptations("terminus-2", "openrouter", "google/gemini-4-carbon", "high",
                              230_000)  # fmt: skip
    assert "thought signatures resent (reasoning not counted)" in adaptation_parts(carbon, "high")
    assert cell_state_retention(ModelRef("anthropic", "claude-opus-5-5")) == "kept"


# --- fairness-r8 FR8-2: one client read timeout on every route --------------------------------


@pytest.mark.parametrize(
    "model", ["openrouter/x-ai/grok-4.7", "openai/gpt-6-luna", "anthropic/claude-haiku-5-5"]
)
def test_every_route_reads_with_the_watchdogs_timeout(tmp_path: Path, model: str) -> None:
    """LiteLLM's own defaults gave the request 600 s on OpenRouter and Anthropic and 6,000 s on
    OpenAI Responses (the documented single limit is 1,800 s); now every route's request carries
    one read timeout, the watchdog's 1,800 s plus 30 s (the watchdog fires first, as the
    harness's own failure)."""
    import httpx

    from nasbench.agents.terminus_llm import READ_TIMEOUT_S
    from tests.test_agents_http_client import SlowServer
    from tests.test_agents_terminus_llm import llm_for

    seen: list[Any] = []
    original = httpx.AsyncClient.send

    async def send(self: httpx.AsyncClient, request: httpx.Request, *a: Any, **k: Any) -> Any:
        seen.append(request.extensions.get("timeout"))
        return await original(self, request, *a, **k)

    async def scenario() -> None:
        async with SlowServer() as server:
            llm = llm_for(tmp_path, server.url, model)
            try:
                await llm.call("hi")
            finally:
                await llm.aclose()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(httpx.AsyncClient, "send", send)
        asyncio.run(scenario())
    assert seen and all(t and t.get("read") == READ_TIMEOUT_S == 1830.0 for t in seen)


def test_the_manifest_records_the_read_timeout_and_the_libraries() -> None:
    """fairness-r8 FR8-2 / FR8-5: the read timeout is a common-track rule field; LiteLLM's
    version and the lock file's hash are recorded, a changed one stops a resume (drift) and a
    report pooling the batches (MixedHarnessError)."""
    from nasbench.agents.matrix import build_manifest, manifest_drift
    from nasbench.scoring.report import MixedHarnessError, check_batch_versions
    from tests.test_agents_matrix import _config  # pyright: ignore[reportPrivateUsage]

    manifest = build_manifest(_config(), {"instruction_sha256": "a" * 64}, "im-1")
    assert manifest["harness"]["terminus_read_timeout_s"] == 1830.0
    assert manifest["harness"]["terminus_no_event_timeout_s"] == 1800.0
    assert manifest["litellm_version"] and len(manifest["uv_lock_sha256"]) == 64
    for key in ("litellm_version", "harbor_version", "uv_lock_sha256"):
        assert manifest_drift(manifest, {**manifest, key: "other"}) == [key]
    row = {"task": "minparams", "track": "common", "agent": "terminus-2", "route": "openai",
           "model": "gpt-6-luna", "effort": "high"}  # fmt: skip
    rows = [row | {"batch": "a"}, row | {"batch": "b"}]
    newer = {**manifest, "litellm_version": "99.0.0"}
    with pytest.raises(MixedHarnessError) as info:
        check_batch_versions(rows, {"a": [manifest], "b": [newer]}, False, [])
    assert "litellm_version" in str(info.value)
    assert check_batch_versions(rows, {"a": [manifest], "b": [manifest]}, False, []).labels


# --- soak-r8 SOAK-R8-2 / SOAK-R8-3: the checker -----------------------------------------------


def test_the_gateway_overhead_is_measured_and_an_outlier_flagged() -> None:
    from nasbench.scoring.fairness import add_outliers

    def records(overhead: float) -> list[dict[str, Any]]:
        return [llm(10 + 60 * k, overhead_s=overhead) for k in range(19)]

    episodes = {}
    for i, overhead in enumerate([0.04, 0.05, 0.045, 0.05, 0.9]):
        checked = check_episode(inputs(records(overhead)), Thresholds())
        episodes[f"ep-{i}"] = checked
    assert episodes["ep-4"]["metrics"]["median_gateway_overhead_s"] == 0.9
    add_outliers(episodes, Thresholds())
    codes = {f["code"] for f in episodes["ep-4"]["flags"]}
    assert "outlier:median_gateway_overhead_s" in codes
    assert not any(
        f["code"].startswith("outlier:median_gateway") for f in episodes["ep-0"]["flags"]
    )


def test_a_mid_run_check_of_an_open_episode_flags_no_silence_or_lost_egress() -> None:
    """soak-r8 SOAK-R8-3: a check while the episode runs (no close, no egress log saved yet)
    flagged `host_silence` and `egress` on every episode."""
    open_export = export(closed_utc=None, close_reason=None)
    checked = check_episode(
        inputs(export=open_export, result=None, egress_missing=True), Thresholds()
    )
    codes = {f["code"] for f in checked["flags"]}
    assert "host_silence" not in codes and "egress" not in codes
    assert checked["metrics"]["host_silence_s"] is None
    assert any("not saved yet" in n for n in checked["notes"])
    closed = check_episode(inputs(result=None, egress_missing=True), Thresholds())
    assert "egress" in {f["code"] for f in closed["flags"]}  # a closed episode's is lost
