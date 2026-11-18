"""Agent setup, the continuation loop and Terminus-2 deferral, against a scripted fake sandbox."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext

from nasbench.agents.admin import FakeEpisodeAdmin
from nasbench.agents.claude_code import NasClaudeCode
from nasbench.agents.codex import NasCodex
from nasbench.agents.episode import DEADLINE_TOKEN, NAS_ENV_PATH, TASK_MD_PATH, EpisodeSession
from nasbench.agents.gemini_cli import NasGeminiCli
from nasbench.agents.heartbeat import read_all
from nasbench.agents.hostlogs import host_dir_for
from nasbench.agents.native import SandboxLostError
from nasbench.agents.terminus import (
    MAX_COMMAND_WAIT_S,
    NasTerminus2,
    pane_idle_from_state,
    pane_state_command,
)

# nas_gateway_url plays the episode's egress proxy URL; nas_gateway_host is the gateway itself.
OPTIONS = {
    "nas_task": "minparams",
    "nas_gateway_url": "https://gw.example.modal.run",
    "nas_gateway_host": "real-gw.example.modal.run",
    "nas_admin": "fake",
}
HEALTHZ = {"status": "HTTP/1.1 200 OK", "body": '{"ok":true}'}
BLOCKED = {"error": "ConnectionResetError: [Errno 104] Connection reset by peer"}
EGRESS_OK = {
    "egress_healthz": HEALTHZ,
    "egress_front_canary": HEALTHZ,
    "gateway_direct": BLOCKED,
    "internet": BLOCKED,
}


class FakeSandbox:
    """Answers the commands the agents send; CLI segments return scripted exit codes."""

    session_id = "trial-x__env"
    default_user = "agent"

    def __init__(
        self,
        *,
        version: str,
        exit_codes: list[int],
        segment_s: float,
        render_ok: bool = True,
        lost_streams: int = 0,
        egress: dict[str, Any] | None = None,
    ):
        self.egress = EGRESS_OK if egress is None else egress
        self.egress_users: list[str | int | None] = []
        self.lost_streams = lost_streams  # first N segments: the exec stream breaks
        self.pgrep_calls = 0
        self.version = version
        self.exit_codes: Iterator[int] = iter(exit_codes)
        self.segment_s = segment_s
        self.render_ok = render_ok
        self.files: dict[str, str] = {}
        self.segments: list[tuple[str, dict[str, str]]] = []
        self.commands: list[str] = []

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.commands.append(command)
        if command.endswith("--version"):
            return ExecResult(stdout=self.version, return_code=0)
        if command.startswith("python3 /tmp/nas-egress-check.py"):
            self.egress_users.append(user)
            return ExecResult(stdout=json.dumps(self.egress), return_code=0)
        if "setsid -w timeout" in command:
            self.segments.append((command, env or {}))
            await asyncio.sleep(self.segment_s)
            if len(self.segments) <= self.lost_streams:
                raise ConnectionError("exec stream lost")
            return ExecResult(return_code=next(self.exit_codes, 0))
        if command.startswith("pgrep"):
            self.pgrep_calls += 1
            return ExecResult(return_code=0 if self.pgrep_calls == 1 else 1)
        if command.startswith("nas hook --render"):
            if not self.render_ok:
                return ExecResult(stderr="nas: broken", return_code=1)
            return ExecResult(stdout="[nas harness, automatic message] keep going", return_code=0)
        if command.startswith(("ls ", "grep ")):
            found = bool(self.segments)
            stdout = '{"type":"thread.started","thread_id":"th-1"}\n' if found else ""
            return ExecResult(stdout=stdout, return_code=0 if found else 2)
        return ExecResult(stdout="", return_code=0)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.files[target_path] = Path(source_path).read_text()


@pytest.fixture(autouse=True)
def deadline_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Skips the wait for the deadline after an early stop; records the seconds it would wait."""
    waits: list[float] = []

    async def record(self: EpisodeSession) -> None:
        waits.append(self.seconds_left())

    monkeypatch.setattr(EpisodeSession, "wait_for_deadline", record)
    return waits


@pytest.fixture(autouse=True)
def _heartbeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "heartbeats"
    monkeypatch.setenv("NASBENCH_HEARTBEAT_DIR", str(directory))
    return directory


def _prompts(sandbox: FakeSandbox) -> list[str]:
    return [sandbox.files[path] for path in sorted(p for p in sandbox.files if "/prompt-" in p)]


def _segments_log(logs: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (host_dir_for(logs) / "nas" / "segments.jsonl").read_text().splitlines()
    ]


def test_claude_code_runs_until_the_deadline(
    tmp_path: Path, _heartbeats: Path, deadline_waits: list[float]
) -> None:
    logs = tmp_path / "agent"
    agent = NasClaudeCode(
        logs_dir=logs, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=123, **OPTIONS
    )
    agent.session_id = "trial-x__agent"
    sandbox = FakeSandbox(version="2.1.322 (Claude Code)", exit_codes=[1, 0], segment_s=0.4)
    environment = cast(BaseEnvironment, sandbox)

    async def scenario() -> None:
        await agent.setup(environment)
        await agent.run(f"Deadline: {DEADLINE_TOKEN}. Do the task.", environment, AgentContext())

    asyncio.run(scenario())

    settings = json.loads(sandbox.files["/etc/claude-code/managed-settings.json"])
    assert settings["env"]["ANTHROPIC_BASE_URL"] == "https://gw.example.modal.run/anthropic"
    env_file = sandbox.files[NAS_ENV_PATH]
    assert "NAS_GATEWAY_URL=https://gw.example.modal.run\n" in env_file
    assert "NAS_KEY=nbk_" in env_file and "NAS_DEADLINE_UTC=" in env_file
    assert DEADLINE_TOKEN not in sandbox.files[TASK_MD_PATH]
    assert "UTC" in sandbox.files[TASK_MD_PATH]

    assert len(sandbox.segments) >= 3
    first, first_env = sandbox.segments[0]
    assert "--session-id" in first and "setsid -w timeout -s INT -k 60" in first
    assert first_env["ANTHROPIC_API_KEY"].startswith("nbk_")
    assert all("--resume" in command for command, _ in sandbox.segments[1:])
    prompts = _prompts(sandbox)
    assert prompts[0] == sandbox.files[TASK_MD_PATH]
    assert all(p.startswith("[nas harness") for p in prompts[1:])

    records = _segments_log(logs)
    assert [r["return_code"] for r in records[:2]] == [1, 0]
    assert records[1]["resume_text_source"] == "nas"
    assert records[-1]["seconds_left_at_end"] <= 120

    # The CLI may stop in the last 120 s; the episode stays open until the deadline, then closes.
    assert len(deadline_waits) == 1 and 0 < deadline_waits[0] <= 120
    admin = cast(FakeEpisodeAdmin, agent.session.admin)
    assert list(admin.closed.values()) == ["deadline"]
    (heartbeat,) = read_all(_heartbeats)
    assert heartbeat.closed and heartbeat.trial_name == "trial-x"
    # where the reaper saves the proxy log (fairness-r2 FR2-7): absolute, the trial directory
    assert heartbeat.trial_dir == str(logs.parent.resolve())
    records = [json.loads(line) for line in (host_dir_for(logs) / "nas" / "episode.jsonl").open()]
    # the close's hook-log fetch is recorded too (security-r8 SEC-R8-1; staging fails here)
    assert [r["event"] for r in records] == ["created", "egress_check", "closed", "hook_log"]
    # score.py and report.py read these from the episode: pilot unless run_matrix says otherwise
    meta = records[0]["request"]["meta"]
    assert meta["pilot"] is True and meta["context_policy"] == "native"
    assert sandbox.egress_users == ["agent"]  # checked as the agent user, before the agent runs
    check = next(c for c in sandbox.commands if c.startswith("python3 /tmp/nas-egress-check"))
    assert sandbox.commands.index(check) < sandbox.commands.index(sandbox.segments[0][0])


def test_codex_falls_back_when_the_renderer_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_backoff(streak: int) -> float:
        return 0.0

    monkeypatch.setattr("nasbench.agents.native.idle_backoff_s", no_backoff)
    monkeypatch.setattr("nasbench.agents.native.OUTAGE_WAIT_S", 0.0)
    agent = NasCodex(
        logs_dir=tmp_path, model_name="openai/gpt-6-luna", nas_wallclock_sec=122, **OPTIONS
    )
    sandbox = FakeSandbox(
        version="codex-cli 0.167.1", exit_codes=[2], segment_s=0.2, render_ok=False
    )
    environment = cast(BaseEnvironment, sandbox)

    async def scenario() -> None:
        await agent.setup(environment)
        await agent.run("task", environment, AgentContext())

    asyncio.run(scenario())
    assert "/etc/codex/config.toml" in sandbox.files
    records = _segments_log(tmp_path)
    assert records[1]["resume_text_source"] == "fallback"
    assert "Codex exited (exit code 2)" in _prompts(sandbox)[1]
    assert "codex exec resume" in sandbox.segments[1][0] and " th-1 " in sandbox.segments[1][0]
    # fairness-r3 FR3-2: the hook gets the exit code (its outage rule)
    renders = [c for c in sandbox.commands if c.startswith("nas hook --render-resume")]
    assert renders and renders[0].endswith("--exit-code 2")


def test_setup_refuses_an_unpinned_cli(tmp_path: Path) -> None:
    agent = NasClaudeCode(
        logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=600, **OPTIONS
    )
    sandbox = FakeSandbox(version="2.1.400 (Claude Code)", exit_codes=[], segment_s=0)
    with pytest.raises(RuntimeError, match="not installed in the image"):
        asyncio.run(agent.setup(cast(BaseEnvironment, sandbox)))


def test_terminus_defers_task_complete_and_allows_long_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="anthropic/claude-haiku-5-5",
        nas_wallclock_sec=3600,
        **OPTIONS,
    )
    sandbox = FakeSandbox(version="", exit_codes=[], segment_s=0)
    content = json.dumps(
        {
            "analysis": "done",
            "plan": "wait",
            "commands": [{"keystrokes": "nas wait --timeout 540\n", "duration": 550}],
            "task_complete": True,
        }
    )

    async def upstream(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return [], True, "", "done", "wait", LLMResponse(content=content)

    monkeypatch.setattr(Terminus2, "_handle_llm_interaction", upstream)

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    monkeypatch.setattr(Terminus2, "setup", no_tmux)

    async def scenario() -> tuple[Any, ...]:
        await agent.setup(cast(BaseEnvironment, sandbox))
        handle = agent._handle_llm_interaction  # pyright: ignore[reportPrivateUsage]
        return await handle(cast(Any, None), "prompt")

    commands, complete, *_ = asyncio.run(scenario())
    assert complete is False
    assert [c.duration_sec for c in commands] == [min(550, MAX_COMMAND_WAIT_S)]
    assert agent._completion_deferred  # pyright: ignore[reportPrivateUsage]
    assert "at most 600" in agent._prompt_template  # pyright: ignore[reportPrivateUsage]
    llm = agent._llm  # pyright: ignore[reportPrivateUsage]
    assert llm._api_base == "https://gw.example.modal.run/anthropic"  # pyright: ignore
    assert llm.get_model_context_limit() == 238_000  # the common cap, not Haiku's 1M


class TypingPane:
    """Just enough of a TmuxSession for `_run_commands`: typed keys and an idle shell."""

    def __init__(self, environment: FakeSandbox) -> None:
        self.environment = environment
        self.sent: list[str] = []

    async def send_keys(self, keys: str, block: bool = False, min_timeout_sec: float = 0) -> None:
        self.sent.append(keys)

    async def get_incremental_output(self) -> str:
        return "$ "


def test_terminus_renders_every_deferred_stop_without_an_activity_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """soak-r3 SOAK-R3-1: Terminus-2's host no longer judges its stops itself (`--idle` /
    `--active` by the commands typed, a looser rule than the CLIs'); the sandbox's hook applies
    the one work rule, with its own state file and clock, whatever the reply typed."""
    from harbor.agents.terminus_2.terminus_2 import Command

    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="openai/gpt-6-luna", nas_wallclock_sec=3600, **OPTIONS
    )
    sandbox = FakeSandbox(version="", exit_codes=[], segment_s=0)
    pane = TypingPane(sandbox)

    async def idle_pane(self: NasTerminus2, session: Any, duration_s: float) -> None:
        return None

    monkeypatch.setattr(NasTerminus2, "_wait_until_idle", idle_pane)

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    monkeypatch.setattr(Terminus2, "setup", no_tmux)

    async def stop(commands: list[Command]) -> str:
        agent._completion_deferred = True  # pyright: ignore[reportPrivateUsage]
        run = agent._run_commands  # pyright: ignore[reportPrivateUsage]
        await run(commands, cast(Any, pane))
        return next(c for c in reversed(sandbox.commands) if c.startswith("nas hook"))

    async def scenario() -> list[str]:
        await agent.setup(cast(BaseEnvironment, sandbox))
        typed = [Command(keystrokes="nas jobs\n", duration_sec=5)]
        empty = [Command(keystrokes="", duration_sec=0)]
        return [await stop(typed), await stop(empty), await stop([])]

    assert asyncio.run(scenario()) == ["nas hook --render-terminus"] * 3


def test_terminus_fallback_applies_the_work_rule_with_host_llm_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `nas hook` fails, the host keeps its own previous-continuation time and judges each
    stop by wall time minus `HostNas.llm_seconds` (the native fallback's rule), not by the
    commands typed: quick stops back off 60, 120 s; a stop after real work resets the streak."""
    from nasbench.agents import continuation as co

    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="openai/gpt-6-luna", nas_wallclock_sec=3600, **OPTIONS
    )
    sandbox = FakeSandbox(version="", exit_codes=[], segment_s=0, render_ok=False)
    now = [1_900_000_000.0]
    asked: list[float] = []
    waits: list[float] = []

    async def llm_seconds(self: co.HostNas, since: float) -> float:
        asked.append(since)
        return 4.0  # the model's own call time since the previous continuation

    async def backoff_wait(self: co.HostNas, seconds: float) -> tuple[float, bool]:
        waits.append(seconds)
        now[0] += seconds
        return seconds, False

    monkeypatch.setattr(co.HostNas, "llm_seconds", llm_seconds)
    monkeypatch.setattr(co.HostNas, "backoff_wait", backoff_wait)
    monkeypatch.setattr("nasbench.agents.terminus.time.time", lambda: now[0])

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    monkeypatch.setattr(Terminus2, "setup", no_tmux)

    def plenty(self: EpisodeSession) -> float:
        return 3000.0

    monkeypatch.setattr(EpisodeSession, "seconds_left", plenty)

    async def scenario() -> None:
        await agent.setup(cast(BaseEnvironment, sandbox))
        text = agent._continuation_text  # pyright: ignore[reportPrivateUsage]
        for gap in (0.0, 10.0, 10.0, 100.0, 10.0):  # wall time since the previous continuation
            now[0] += gap
            assert (await text()).startswith("[nas harness, automatic message] task_complete")

    asyncio.run(scenario())
    assert waits == [60.0, 120.0, 60.0]  # 6 s, 6 s of work: quick; 96 s: busy; 6 s: quick
    assert len(asked) == 4 and asked[0] == 1_900_000_000.0


def test_terminus_logs_every_summarization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="openai/gpt-6-luna", nas_wallclock_sec=3600, **OPTIONS
    )

    async def summarize(*args: Any) -> tuple[str, None]:
        return "summary", None

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    monkeypatch.setattr(Terminus2, "_summarize", summarize)
    monkeypatch.setattr(Terminus2, "setup", no_tmux)

    def count_tokens(self: NasTerminus2, chat: Any) -> int:
        return 230_123

    monkeypatch.setattr(NasTerminus2, "_count_total_tokens", count_tokens)

    async def scenario() -> tuple[str, Any]:
        await agent.setup(
            cast(BaseEnvironment, FakeSandbox(version="", exit_codes=[], segment_s=0))
        )
        summarize_ = agent._summarize  # pyright: ignore[reportPrivateUsage]
        return await summarize_(cast(Any, None), "task", cast(Any, None))

    assert asyncio.run(scenario()) == ("summary", None)
    lines = (tmp_path / "host" / "nas" / "terminus.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    assert [(e["event"], e["prompt_tokens"], e["outcome"]) for e in events] == [
        ("summarize", 230_123, "ok")
    ]

    async def broken(*args: Any) -> tuple[str, None]:  # soak-r3 SOAK-R3-2: failures are visible
        raise RuntimeError("context_length_exceeded")

    monkeypatch.setattr(Terminus2, "_summarize", broken)

    async def failing() -> None:
        summarize_ = agent._summarize  # pyright: ignore[reportPrivateUsage]
        await summarize_(cast(Any, None), "task", cast(Any, None))

    with pytest.raises(RuntimeError):
        asyncio.run(failing())
    last = json.loads((tmp_path / "host" / "nas" / "terminus.jsonl").read_text().splitlines()[-1])
    assert last["outcome"] == "error" and "context_length_exceeded" in last["error"]
    assert agent._llm.summarizing is False  # pyright: ignore

    async def cut(*args: Any) -> tuple[str, None]:  # the deadline cancels the loop meanwhile
        raise asyncio.CancelledError

    monkeypatch.setattr(Terminus2, "_summarize", cut)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(failing())
    last = json.loads((tmp_path / "host" / "nas" / "terminus.jsonl").read_text().splitlines()[-1])
    assert last["outcome"] == "cancelled"
    from nasbench.scoring.fairness import summarization_counts

    events = [
        json.loads(x)
        for x in (tmp_path / "host" / "nas" / "terminus.jsonl").read_text().splitlines()
    ]
    counts = summarization_counts(events)
    assert (counts["summarizations"], counts["failed_summarizations"]) == (1, 1)


@pytest.mark.parametrize(
    ("agent_class", "model", "version", "config_path", "marker"),
    [
        (
            NasClaudeCode,
            "anthropic/claude-haiku-5-5",
            "2.1.322 (Claude Code)",
            "/etc/claude-code/managed-settings.json",
            '"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "230000"',
        ),
        (
            NasCodex,
            "openai/gpt-6-luna",
            "codex-cli 0.167.1",
            "/etc/codex/config.toml",
            "model_auto_compact_token_limit = 230000",
        ),
        (
            NasGeminiCli,
            "gemini/gemini-3.8-flash",
            "0.68.0",
            "/etc/gemini-cli/settings.json",
            '"compressionThreshold": 0.2193',
        ),
    ],
)
def test_equal_context_policy_reaches_every_vendor_cli(
    tmp_path: Path,
    agent_class: type[NasClaudeCode | NasCodex | NasGeminiCli],
    model: str,
    version: str,
    config_path: str,
    marker: str,
) -> None:
    def make(policy: str) -> tuple[Any, FakeSandbox]:
        agent = agent_class(
            logs_dir=tmp_path / policy,
            model_name=model,
            nas_wallclock_sec=600,
            nas_context_policy=policy,
            **OPTIONS,
        )
        sandbox = FakeSandbox(version=version, exit_codes=[], segment_s=0)
        asyncio.run(agent.setup(cast(BaseEnvironment, sandbox)))
        return agent, sandbox

    agent, sandbox = make("equal")
    assert marker in sandbox.files[config_path]
    if agent_class is NasClaudeCode:
        assert agent.cli_env()["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "230000"
    if agent_class is NasCodex:
        assert "model_auto_compact_token_limit=230000" in agent.cli_command("/tmp/p", False)
    agent, sandbox = make("native")
    assert "230000" not in sandbox.files[config_path] and "0.2193" not in sandbox.files[config_path]


# `pane_state_command` output measured in a Modal (gVisor) sandbox (scratch/diversereview/
# idle_probe2.py): tmux names the shell even while a command runs.
PANE_BUSY = "13 0 3 bash\n1\n\n"  # `nas wait` blocked on a long-poll
PANE_IDLE = "13 19 39 bash\n0\nagent@modal:/work$\n"


class FakePane:
    """A tmux session whose shell is busy for the first `busy_polls` polls, then idle (and that
    exists: `tmux has-session` answers, as the restart policy's check after a reply asks)."""

    _session_name = "terminus-2"
    _user = None

    def __init__(self, busy_polls: int) -> None:
        self.busy_polls = busy_polls
        self.sent: list[str] = []
        self.events: list[str] = []
        self.environment = self

    async def exec(self, command: str, **kwargs: Any) -> ExecResult:
        if "tcflush" in command:
            self.events.append("flush")
            return ExecResult(stdout="", return_code=0)
        if command == "tmux has-session -t terminus-2":
            return ExecResult(stdout="", return_code=0)
        assert command == pane_state_command("terminus-2")
        self.busy_polls -= 1
        return ExecResult(stdout=PANE_BUSY if self.busy_polls >= 0 else PANE_IDLE, return_code=0)

    async def send_keys(self, keys: str, **kwargs: Any) -> None:
        self.sent.append(keys)
        self.events.append(f"send {keys!r}")

    async def get_incremental_output(self) -> str:
        return "output"


@pytest.mark.parametrize(
    ("keystrokes", "busy_polls", "expected_s"),
    [
        ("nas wait\n", 2, 5.0),  # a command: returns soon after it finishes
        ("", 0, 240.0),  # an explicit wait with nothing running: the full duration
        ("", 2, 3.0),  # waiting again for a running command: returns when it finishes
    ],
)
def test_terminus_waits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keystrokes: str,
    busy_polls: int,
    expected_s: float,
) -> None:
    clock = [0.0]

    async def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr("nasbench.agents.terminus.asyncio.sleep", fake_sleep)
    monkeypatch.setattr("nasbench.agents.terminus.time.monotonic", lambda: clock[0])
    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=60, **OPTIONS
    )
    pane = FakePane(busy_polls)
    command = Command(keystrokes=keystrokes, duration_sec=240.0)
    execute = agent._execute_commands  # pyright: ignore[reportPrivateUsage]
    timeout, output = asyncio.run(execute([command], cast(Any, pane)))
    assert (timeout, output) == (False, "output")
    assert clock[0] == expected_s
    assert pane.sent == ([keystrokes] if keystrokes else [])
    assert "flush" not in pane.events


@pytest.mark.parametrize(
    ("state", "idle"),
    [
        # Measured in a Modal (gVisor) sandbox, where pane_current_command is always the shell
        # (scratch/diversereview/idle_probe2.py, 21 of 21 scenarios as expected).
        ("13 19 0 bash\n0\nagent@modal:/work$\n", True),  # prompt, no children
        ("13 0 1 bash\n1\n\n", False),  # sleep 30
        ("13 0 3 bash\n1\n\n", False),  # nas wait blocked on a long-poll
        ("13 19 39 bash\n1\nagent@modal:/work$\n", True),  # a background job, prompt shown
        ("13 18 39 bash\n2\nagent@modal:/tmp$\n", True),  # two background jobs, other cwd
        ("13 0 39 bash\n3\n\n", False),  # background jobs + a foreground sleep
        ("13 4 39 bash\n3\n>>>\n", False),  # interactive python3
        ("13 17 39 bash\n1\n/etc/passwd (END)\n", False),  # less
        ("13 28 39 bash\n2\nno-newlineagent@modal:/tmp$\n", True),  # output without a newline
        ("13 2 39 bash\n0\n>\n", True),  # heredoc being typed: the shell reads lines
        # Kernels that report the foreground program (Linux tmux): busy whatever else holds.
        ("13 0 5 python3\n1\n\n", False),
        ("13 19 5 python3\n0\nagent@modal:/work$\n", False),
        # Text typed after a prompt, unreadable or missing output: busy.
        ("13 19 39 bash\n1\nagent@modal:/work$ nas jobs\n", False),
        ("13 19 39 bash\n1\n", False),
        ("bash", False),
        ("", False),
        # soak-r5 SOAK-R5-2: typed-ahead input still queued in the tty (second number): busy,
        # also in a gap between children; none queued: as before.
        ("13 19 0 bash\n0 0\nagent@modal:/work$\n", True),
        ("13 0 39 bash\n0 47\n\n", False),
        ("13 19 39 bash\n1 12\nagent@modal:/work$\n", False),
    ],
)
def test_terminus_pane_idle_from_state(state: str, idle: bool) -> None:
    assert pane_idle_from_state(state) is idle


class LocalShell:
    """A sandbox stand-in that runs exec commands on this host, against a tmux server of its own
    (TMUX_TMPDIR), as the agent user would in the sandbox."""

    def __init__(self, tmp: Path) -> None:
        import os

        self.env = dict(os.environ, TMUX_TMPDIR=str(tmp))
        self.environment = self

    async def exec(self, command: str, **kwargs: Any) -> ExecResult:
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command, env=self.env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
        out, err = await proc.communicate()
        code = proc.returncode if proc.returncode is not None else 1
        return ExecResult(stdout=out.decode(), stderr=err.decode(), return_code=code)

    async def keys(self, *keys: str) -> None:
        for key in keys:
            await self.exec(f"tmux send-keys -t terminus-2 {key!r} Enter")


@pytest.mark.skipif(__import__("shutil").which("tmux") is None, reason="needs tmux")
def test_terminus_does_not_return_between_queued_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """soak-r5 SOAK-R5-2: commands the model typed while an earlier one ran wait in the tty; in
    the gap between them (or between the short child processes of a queued `for` loop) the
    shell has no child, and Terminus-2 returned control there although queued commands were
    still to run. A real bash in tmux: a running command, then a queued `for` loop whose rounds
    are a short child plus some builtin work (no child), then one more queued command. The
    pane reads busy whenever input is still queued, so the wait returns only once everything
    ran."""
    import time

    monkeypatch.setattr("nasbench.agents.terminus.POLL_INTERVAL_S", 0.05)
    shell = LocalShell(tmp_path)

    async def scenario() -> tuple[float, list[tuple[bool, bool]]]:
        await shell.exec("tmux new-session -d -s terminus-2 -x 160 -y 40 'bash --norc --noprofile'")
        try:
            busy = "x=0; while [ $x -lt 40000 ]; do x=$((x+1)); done"  # no child: a gap
            await shell.keys("sleep 0.6")
            await shell.keys(f"for i in 1 2 3 4 5 6; do sleep 0.1; {busy}; done", "sleep 0.2")
            samples: list[tuple[bool, bool]] = []  # (old rule idle, new rule idle) while queued
            agent = NasTerminus2(
                logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5",
                nas_wallclock_sec=60, **OPTIONS,
            )  # fmt: skip
            start = time.monotonic()

            async def sample() -> None:
                while time.monotonic() - start < 30:
                    out = (await shell.exec(pane_state_command("terminus-2"))).stdout or ""
                    lines = out.split("\n")
                    counts = lines[1].split() if len(lines) > 1 else []
                    if len(counts) == 2 and int(counts[1]) > 0:
                        old = "\n".join([lines[0], counts[0], *lines[2:]])
                        samples.append((pane_idle_from_state(old), pane_idle_from_state(out)))
                    await asyncio.sleep(0.01)

            sampler = asyncio.ensure_future(sample())
            wait = agent._wait_until_idle  # pyright: ignore[reportPrivateUsage]
            await wait(cast(Any, shell), 30.0)
            elapsed = time.monotonic() - start
            sampler.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sampler
            done = await shell.exec("tmux capture-pane -p -t terminus-2")
            assert "$" in (done.stdout or "").strip().splitlines()[-1]  # back at the prompt
            return elapsed, samples
        finally:
            await shell.exec("tmux kill-server")

    elapsed, samples = asyncio.run(scenario())
    assert samples, "never saw queued input"
    assert not any(new for _, new in samples)  # never idle while input is queued
    assert any(old for old, _ in samples)  # the old rule saw such gaps as idle
    assert elapsed < 30


def test_pane_state_command_quotes_the_target() -> None:
    command = pane_state_command("terminus-2")
    assert command.startswith("command -v ps > /dev/null || exit 1; ")  # no ps: busy, not idle
    assert command.count("-t terminus-2 ") == 3
    assert "'#{pane_pid} #{cursor_x} #{cursor_y} #{pane_current_command}'" in command
    assert "-t 'a b'" in pane_state_command("a b")


def test_terminus_flushes_typed_ahead_input_before_a_signal_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gVisor leaves ^C unprocessed behind a pending line, so a signal key first discards the
    tty's unread input (as Linux does on delivering the signal); other keys are untouched."""

    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr("nasbench.agents.terminus.asyncio.sleep", fake_sleep)
    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=60, **OPTIONS
    )
    pane = FakePane(busy_polls=0)
    keys = ["nas wait\n", "nas info\n", "C-c", "C-c\n", "C-z", "C-d", "^C", "c-c", "\x03", "C-\\"]
    commands = [Command(keystrokes=k, duration_sec=1.0) for k in keys]
    execute = agent._execute_commands  # pyright: ignore[reportPrivateUsage]
    asyncio.run(execute(commands, cast(Any, pane)))
    sends = [e for e in pane.events if e != "flush"]
    assert sends == [f"send {k!r}" for k in keys]
    assert pane.events.index("flush") == pane.events.index("send 'C-c'") - 1
    # Every notation of ^C / ^Z / ^\ that tmux accepts, and the raw byte (Luna sent "\x03" in
    # the GPU pilot, notes/pilot_gpu.md 9.3.3); "C-c\n" is literal text and C-d no signal.
    flushed = [pane.events[i + 1] for i, e in enumerate(pane.events) if e == "flush"]
    assert flushed == [f"send {k!r}" for k in ("C-c", "C-z", "^C", "c-c", "\x03", "C-\\")]


def test_lost_exec_stream_waits_for_the_running_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nasbench.agents.native.SEGMENT_POLL_S", 0.01)
    agent = NasClaudeCode(
        logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=122, **OPTIONS
    )
    sandbox = FakeSandbox(
        version="2.1.322 (Claude Code)", exit_codes=[], segment_s=0.2, lost_streams=1
    )
    environment = cast(BaseEnvironment, sandbox)

    async def scenario() -> None:
        await agent.setup(environment)
        await agent.run("task", environment, AgentContext())

    asyncio.run(scenario())
    records = _segments_log(tmp_path)
    assert records[0]["return_code"] is None and "exec stream lost" in records[0]["error"]
    assert records[1]["return_code"] == 0
    assert sandbox.pgrep_calls == 2  # polled until the old CLI was gone, then resumed
    first_pgrep = sandbox.commands.index(next(c for c in sandbox.commands if c.startswith("pgrep")))
    assert all("setsid" not in c for c in sandbox.commands[first_pgrep : first_pgrep + 2])


def test_sandbox_lost_after_repeated_failures(tmp_path: Path) -> None:
    agent = NasClaudeCode(
        logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=600, **OPTIONS
    )
    sandbox = FakeSandbox(
        version="2.1.322 (Claude Code)", exit_codes=[], segment_s=0.0, lost_streams=99
    )
    sandbox.pgrep_calls = 10  # pgrep finds nothing
    environment = cast(BaseEnvironment, sandbox)

    async def scenario() -> None:
        await agent.setup(environment)
        await agent.run("task", environment, AgentContext())

    with pytest.raises(SandboxLostError):
        asyncio.run(scenario())
    admin = cast(FakeEpisodeAdmin, agent.session.admin)
    assert list(admin.closed.values()) == ["sandbox_lost"]


def _setup_with_egress(
    tmp_path: Path, egress: dict[str, Any], **options: Any
) -> tuple[NasClaudeCode, FakeSandbox, BaseException | None]:
    agent = NasClaudeCode(
        logs_dir=tmp_path / "agent",
        model_name="anthropic/claude-haiku-5-5",
        nas_wallclock_sec=123,
        **(OPTIONS | options),
    )
    agent.session_id = "trial-x__agent"
    sandbox = FakeSandbox(
        version="2.1.322 (Claude Code)", exit_codes=[], segment_s=0, egress=egress
    )
    error: BaseException | None = None
    try:
        asyncio.run(agent.setup(cast(BaseEnvironment, sandbox)))
    except Exception as exc:
        error = exc
    return agent, sandbox, error


def _episode_log(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "host" / "nas" / "episode.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_egress_check_passes_and_is_recorded(tmp_path: Path) -> None:
    _, sandbox, error = _setup_with_egress(tmp_path, EGRESS_OK)
    assert error is None
    (check,) = [r for r in _episode_log(tmp_path) if r["event"] == "egress_check"]
    assert check["ok"] and check["mode"] == "proxy"
    assert set(check["checks"]) == {
        "egress_healthz",
        "internet_blocked",
        "front_canary_reaches_gateway",
        "gateway_direct_blocked",
    }
    command = next(c for c in sandbox.commands if c.startswith("python3 /tmp/nas-egress-check"))
    assert "https://gw.example.modal.run real-gw.example.modal.run" in command
    assert "nasbench-egress-canary" in command and command.endswith("nasbench-egress-watch")
    assert "/tmp/nas-egress-check.py" in sandbox.files


@pytest.mark.parametrize(
    "broken",
    [
        # the egress host routes by Host: the canary request got Modal's 404 (SEC-1)
        {"egress_front_canary": {"status": "HTTP/1.1 404 Not Found", "body": ""}},
        # the sandbox reaches the gateway's *.modal.run host directly
        {"gateway_direct": HEALTHZ},
        {"internet": {"status": "HTTP/1.1 404 Not Found", "body": ""}},
        {"egress_healthz": BLOCKED},
    ],
)
def test_egress_check_failure_stops_the_episode(
    tmp_path: Path, broken: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nasbench.agents.episode.EGRESS_CHECK_RETRY_S", 0.0)
    _, sandbox, error = _setup_with_egress(tmp_path, EGRESS_OK | broken)
    assert type(error).__name__ == "EgressCheckError"
    events = [r["event"] for r in _episode_log(tmp_path)]
    assert events == [
        "created", "egress_check", "egress_check", "egress_check", "closed", "hook_log"
    ]  # fmt: skip
    assert _episode_log(tmp_path)[-2]["reason"] == "setup_failed"
    assert not sandbox.segments  # the agent never started


def test_direct_egress_records_but_does_not_enforce(tmp_path: Path) -> None:
    fronted = EGRESS_OK | {
        "egress_front_canary": {"status": "HTTP/1.1 404 Not Found", "body": ""},
        "gateway_direct": HEALTHZ,
    }
    _, _, error = _setup_with_egress(tmp_path, fronted, nas_egress="direct")
    assert error is None
    (check,) = [r for r in _episode_log(tmp_path) if r["event"] == "egress_check"]
    assert check["ok"] and set(check["checks"]) == {"egress_healthz", "internet_blocked"}


def test_proxy_egress_needs_the_gateway_host() -> None:
    with pytest.raises(ValueError, match="nas_gateway_host"):
        NasClaudeCode(
            logs_dir=Path("/tmp/x"),
            model_name="anthropic/claude-haiku-5-5",
            nas_wallclock_sec=60,
            **(OPTIONS | {"nas_gateway_host": ""}),
        )


def test_terminus_shows_whole_docs_up_to_30000_bytes(tmp_path: Path) -> None:
    """fairness-r3 FR3-3: upstream's 10,000-byte cut dropped bytes 5,000-10,611 of `cat
    docs/CLI.md` (nas jobs..final, the job statuses, nasbench_client). At 30,000 bytes the
    docs come through whole, alone or catted together; past that upstream's marker shows the
    cut, and the cell's manifest records it as a Terminus-2 interaction."""
    from nasbench.agents.adaptations import TERMINUS_OBSERVATION_BYTES, cell_adaptations

    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="openai/gpt-6-luna", nas_wallclock_sec=600, **OPTIONS
    )
    docs = Path(__file__).parents[1] / "harbor_tasks" / "_shared" / "docs"
    cli, spec = (docs / "CLI.md").read_text(), (docs / "SPEC.md").read_text()
    assert len(cli.encode()) > 10_000
    limit = agent._limit_output_length  # pyright: ignore[reportPrivateUsage]
    assert limit(cli) == cli and limit(spec + cli) == spec + cli
    big = "x" * 40_000
    cut = limit(big)  # 2 x 14,950 bytes kept: room for the marker (soak-r6 SOAK-R6-1)
    assert "[... output limited to 30000 bytes; 10100 interior bytes omitted ...]" in cut
    assert TERMINUS_OBSERVATION_BYTES == 30_000
    facts = cell_adaptations("terminus-2", "openai", "gpt-6-luna", "high", 230_000)
    assert any("cuts each turn's combined pane output" in i for i in facts["interactions"])
    assert facts["observation_bytes"] == 30_000
    native = cell_adaptations("codex", "openai", "gpt-6-luna", "high", 230_000)
    assert not any("pane output" in i for i in native["interactions"])
    assert native["output_cap"].startswith("none set") and "multi_agent" in native["subagents"]
    assert "30 s" in native["retry_policy"]


def test_respond_tool_summaries_go_in_text_mode(tmp_path: Path) -> None:
    """fairness-r3 FR3-7: while Terminus-2 summarizes, a `respond`-tool model's calls carry no
    reply tool (the summary prompts ask for prose); its turns keep the tool."""
    from nasbench.agents.terminus_llm import GatewayLiteLLM

    llm = GatewayLiteLLM(model_name="openrouter/mistralai/mistral-large-2512", reply_mode="respond")
    assert llm.call_mode == "respond"
    llm.summarizing = True
    assert llm.call_mode == "text"
    reply = GatewayLiteLLM(model_name="openrouter/google/gemini-4-carbon", reply_mode="reply")
    reply.summarizing = True
    assert reply.call_mode == "reply"  # reply(text) carries prose already


def test_a_cli_is_not_resumed_when_the_brokers_clock_says_the_end_is_near(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fairness-r3 FR3-10: with the host clock behind the broker's, the hook already allows the
    stop (T-120 s by the broker) while the host still sees time left, and resumed the CLI again
    and again; the broker's `seconds_left` now ends the loop."""
    from nasbench.agents import continuation as co

    async def near_end(self: co.HostNas) -> float:
        return 100.0

    monkeypatch.setattr(co.HostNas, "seconds_left", near_end)
    agent = NasCodex(
        logs_dir=tmp_path, model_name="openai/gpt-6-luna", nas_wallclock_sec=3600, **OPTIONS
    )
    sandbox = FakeSandbox(version="codex-cli 0.167.1", exit_codes=[0, 0, 0], segment_s=0.01)
    environment = cast(BaseEnvironment, sandbox)

    async def no_wait(self: EpisodeSession) -> None:
        return None

    monkeypatch.setattr(EpisodeSession, "wait_for_deadline", no_wait)

    async def scenario() -> None:
        await agent.setup(environment)
        await agent.run("task", environment, AgentContext())

    asyncio.run(scenario())
    assert len(sandbox.segments) == 1


class DocsPane(FakePane):
    """An idle pane whose turn printed `output` (e.g. several docs files catted together)."""

    def __init__(self, output: str) -> None:
        super().__init__(busy_polls=0)
        self.output = output

    async def get_incremental_output(self) -> str:
        return self.output


def _marker_omitted(text: str) -> list[int]:
    import re

    found = re.findall(
        r"\[\.\.\. output limited to 30000 bytes; (\d+) interior bytes omitted", text
    )
    return [int(n) for n in found]


@pytest.mark.parametrize("deferred", [False, True])
def test_terminus_cuts_the_observation_once_with_the_true_omission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    """soak-r6 SOAK-R6-1: upstream cuts the pane output in `_execute_commands` and again when it
    builds the observation (terminus_2.py, `observation = self._limit_output_length(
    terminal_output)`). The first cut kept 15,000 + a ~70-byte marker + 15,000 bytes, and the
    second one removed that marker and wrote '70 interior bytes omitted' (5 of 10 cells in
    soak-r6-4h; Kimi lost about 2.0 KB of docs/CLI.md). Now the first cut leaves room for the
    marker, the continuation is added before the one cut, and the loop's cut is a no-op."""
    from harbor.agents.terminus_2.terminus_2 import Command

    async def no_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr("nasbench.agents.terminus.asyncio.sleep", no_sleep)
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="openrouter/moonshotai/kimi-k3.1-pro",
        nas_wallclock_sec=600,
        **OPTIONS,
    )
    docs = Path(__file__).parents[1] / "harbor_tasks" / "_shared" / "docs"
    raw = (docs / "SPEC.md").read_text() + (docs / "CLI.md").read_text() + "z" * 19_000
    assert len(raw.encode()) > 40_000
    continuation = "[nasbench] continue: 3h 12m left. " * 3
    if deferred:
        agent._completion_deferred = True  # pyright: ignore[reportPrivateUsage]

        async def text(self: NasTerminus2) -> str:
            return continuation

        monkeypatch.setattr(NasTerminus2, "_continuation_text", text)
    execute = agent._execute_commands  # pyright: ignore[reportPrivateUsage]
    pane = DocsPane(raw)
    _, observation = asyncio.run(execute([Command(keystrokes="", duration_sec=1)], cast(Any, pane)))
    looped = agent._limit_output_length(observation)  # pyright: ignore[reportPrivateUsage]
    assert looped == observation  # upstream's second cut changes nothing
    assert len(observation.encode()) <= 30_000
    shown = (f"{continuation}\n\n{raw}" if deferred else raw).encode()
    kept = observation.encode()
    marker = observation[observation.index("\n[... output") : observation.index("...]\n") + 5]
    (omitted,) = _marker_omitted(observation)  # exactly one marker
    assert omitted == len(shown) - (len(kept) - len(marker.encode()))
    assert omitted > 10_000
    if deferred:
        deferred_now = agent._completion_deferred  # pyright: ignore[reportPrivateUsage]
        assert observation.startswith(continuation) and not deferred_now


def test_upstream_still_cuts_the_observation_a_second_time() -> None:
    """The loop's own cut of the observation (the reason the first cut must leave room for its
    marker): a Harbor upgrade that changes it should be looked at (soak-r6 SOAK-R6-1)."""
    import inspect

    from harbor.agents.terminus_2.terminus_2 import Terminus2

    source = inspect.getsource(Terminus2._run_agent_loop)  # pyright: ignore[reportPrivateUsage]
    assert "self._limit_output_length(terminal_output)" in source


def test_the_cut_is_idempotent_and_logged(tmp_path: Path) -> None:
    from nasbench.agents.terminus import cut_output, limit_output

    for size in (30_000, 30_001, 45_000, 1_000_000):
        text = "é" * (size // 2) + "x" * (size % 2)  # 2-byte characters split at the cut
        once, omitted_now = cut_output(text, 30_000)
        assert once == limit_output(text, 30_000)
        if len(text.encode()) > 30_000:
            assert _marker_omitted(once) == [omitted_now]
        assert len(once.encode()) <= 30_000 and limit_output(once, 30_000) == once
        if len(text.encode()) > 30_000:
            (omitted,) = _marker_omitted(once)
            body = once.encode()
            marker = once[once.index("\n[... output") : once.index("...]\n") + 5].encode()
            assert omitted == len(text.encode()) - (len(body) - len(marker))
    assert limit_output("short", 30_000) == "short"


# soak-r6 SOAK-R6-2: the live answers replies' shapes (Gemini 3.8 Flash at minute 219.4 of
# soak-r6-4h; Gemini 3.8 Flash in faults-r6-compact, which answered in the analysis).
LOOKUP = json.dumps(
    {
        "analysis": "To provide exact, empirical answers to the incoming agent's questions, we "
        "need to query /work/.nas/ledger.jsonl",
        "plan": "Run the ledger and summarize.",
        "commands": [{"keystrokes": "nas ledger --out /tmp/l.jsonl\n", "duration": 5}] * 2,
    },
    indent=2,
)
ANSWERED = json.dumps(
    {
        "analysis": "Here are detailed answers to each of the six questions:\n\n"
        + "1. **Precomputed baselines**: seeds 0-49, mean 3.4052. " * 30,
        "plan": "",
        "commands": [{"keystrokes": "nas info\n", "duration": 1}],
    }
)


@pytest.mark.parametrize(
    ("reply", "fmt", "unanswered"),
    [
        (LOOKUP, "json", True),
        ("```json\n" + LOOKUP + "\n```", "fenced_json", True),
        (ANSWERED, "json", False),  # answers in the analysis, commands appended
        ("Here are detailed answers:\n1. The final is 2c41ab.", "prose", False),
        (json.dumps({"analysis": "short", "commands": []}), "json", False),
    ],
)
def test_a_summarizations_answers_reply_is_classified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: str, fmt: str, unanswered: bool
) -> None:
    """soak-r6 SOAK-R6-2: upstream's answers step hands its reply over verbatim and runs none of
    its commands, so a Terminus-JSON plan to look the answers up leaves the questions
    unanswered. The `summarize` event records the reply's shape (reporting only: the request
    is unchanged), and the checker counts the unanswered ones per episode."""
    from harbor.llms.base import LLMResponse

    from nasbench.scoring.fairness import summarization_counts

    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="openrouter/google/gemini-3.8-flash",
        nas_wallclock_sec=3600,
        **OPTIONS,
    )
    sent: list[str] = []

    async def base_subagent(self: Terminus2, prompt: str, *args: Any, **kwargs: Any) -> Any:
        sent.append(prompt)
        return LLMResponse(content="summary" if len(sent) == 1 else reply), None

    async def summarize(self: Terminus2, chat: Any, instruction: str, session: Any) -> Any:
        run = self._run_subagent  # pyright: ignore[reportPrivateUsage]
        await run("summary prompt", [], [], "s-summary", "a", "summary", "x")
        answers, _ = await run(
            "The next agent has a few questions", [], [], "s", "a", "answers", "x"
        )
        return answers.content, None

    async def no_tmux(self: Terminus2, environment: BaseEnvironment) -> None:
        return None

    monkeypatch.setattr(Terminus2, "_run_subagent", base_subagent)
    monkeypatch.setattr(Terminus2, "_summarize", summarize)
    monkeypatch.setattr(Terminus2, "setup", no_tmux)

    def count_tokens(self: NasTerminus2, chat: Any) -> int:
        return 230_000

    monkeypatch.setattr(NasTerminus2, "_count_total_tokens", count_tokens)

    async def scenario() -> Any:
        await agent.setup(
            cast(BaseEnvironment, FakeSandbox(version="", exit_codes=[], segment_s=0))
        )
        summarize_ = agent._summarize  # pyright: ignore[reportPrivateUsage]
        return await summarize_(cast(Any, None), "task", cast(Any, None))

    assert asyncio.run(scenario()) == (reply, None)
    assert sent == ["summary prompt", "The next agent has a few questions"]  # unchanged requests
    events = [
        json.loads(x)
        for x in (tmp_path / "host" / "nas" / "terminus.jsonl").read_text().splitlines()
    ]
    (event,) = events
    assert event["answers_format"] == fmt and event["answers_unanswered"] is unanswered
    assert event["answers_commands"] == (2 if "ledger" in reply else 1 if reply == ANSWERED else 0)
    counts = summarization_counts(events)
    assert counts["summary_answers_unanswered"] == int(unanswered)
    assert counts["summary_answers_json"] == int(fmt != "prose")
