"""The pre-compaction notice and the terminal restart (2026-11-16; notes/hardening.md
"Pre-compaction notice and terminal restart"): Terminus-2's real upstream loop on a real local tmux
session, its model calls through the real LiteLLM client to a fake gateway (text, `respond`-tool and
`reply`-tool cells), and the records, the void rule and the checker."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override

import pytest
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext
from harbor.models.metric.usage_info import UsageInfo
from tenacity import wait_none

from nasbench.agents import adaptations
from nasbench.agents.adaptations import (
    PRECOMPACT_NOTICE,
    PRECOMPACT_OUTPUT_LABEL,
    SUMMARY_FREE_TOKENS,
    TERMINAL_RESTART_MAX,
    TERMINAL_RESTART_NOTE,
    TerminalEndedPolicy,
    cell_adaptations,
)
from nasbench.agents.episode import EpisodeSession
from nasbench.agents.terminus import (
    DeadlineReachedError,
    NasTerminus2,
    NasTmuxSession,
    TerminalEndedError,
    text_tokens_bound,
)
from nasbench.agents.terminus_llm import GatewayLiteLLM, NasChat
from nasbench.scoring.fairness import (
    Thresholds,
    check_episode,
    final_terminal_ends,
    precompact_metrics,
)
from nasbench.scoring.void import infra_summary
from tests.test_agents_terminus_llm import FakeGateway
from tests.test_fairness import export, inputs, iso, llm
from tests.test_harden_r8 import TmuxShell, needs_tmux

HAIKU = "anthropic/claude-haiku-5-5"
CELLS = [
    HAIKU,  # text, Anthropic thinking blocks resent
    "openai/gpt-6-luna",  # text, Responses API
    "openrouter/mistralai/mistral-large-4-0",  # respond tool
    "openrouter/google/gemini-3.7-flash",  # reply tool
]


def reply(*keys: str, complete: bool = False, duration: float = 1.0) -> str:
    commands = [{"keystrokes": k, "duration": duration} for k in keys]
    return json.dumps(
        {"analysis": "a", "plan": "p", "commands": commands, "task_complete": complete}
    )


class LocalSession(NasTmuxSession):
    """NasTmuxSession on the test's own tmux server (TMUX_TMPDIR) with a plain bash instead of
    `bash --login`, which would read this host user's profile; otherwise upstream's start
    command."""

    @property
    @override
    def _tmux_start_session(self) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
        command = super()._tmux_start_session
        return command.replace("'bash --login'", "'bash --norc --noprofile'")


@pytest.fixture
def gateway() -> Any:
    import threading

    gw = FakeGateway()
    thread = threading.Thread(target=gw.server.serve_forever, daemon=True)
    thread.start()
    yield gw
    gw.server.shutdown()


class Loop:
    """An agent with its host records, a real local tmux session and the fake gateway."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        gateway: FakeGateway,
        model: str = HAIKU,
        policy: TerminalEndedPolicy = "restart",
        compact: int = 30_000,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        monkeypatch.setattr("nasbench.agents.terminus.POLL_INTERVAL_S", 0.05)
        monkeypatch.setattr("nasbench.agents.terminus.RESTART_SETTLE_S", 0.2)
        monkeypatch.setattr("nasbench.agents.terminus.SESSION_RECHECK_S", 0.1)
        monkeypatch.setattr("nasbench.agents.terminus.RESTART_RETRY_WAITS_S", (0.2, 0.3))
        monkeypatch.setattr("nasbench.agents.terminus.WORK_DIR", str(tmp_path / "work"))
        monkeypatch.setattr("nasbench.agents.adaptations.TERMINAL_ENDED_POLICY", policy)
        monkeypatch.setattr(GatewayLiteLLM._call.retry, "wait", wait_none())  # pyright: ignore
        (tmp_path / "work").mkdir(exist_ok=True)
        self.tmp = tmp_path
        self.work = tmp_path / "work"
        self.gateway = gateway
        self.shell = TmuxShell(tmp_path)
        logs = tmp_path / "trial" / "agent"
        logs.mkdir(parents=True, exist_ok=True)
        self.agent = NasTerminus2(
            logs_dir=logs,
            model_name=model,
            nas_task="minparams",
            nas_wallclock_sec=600,
            nas_gateway_url=gateway.url,
            nas_gateway_host="real-gw.example.modal.run",
            nas_admin="fake",
            nas_compact_tokens=compact,
        )
        agent = self.agent
        agent._llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
        self.stop_turn = 1_000
        self.left = 600.0
        session = SimpleNamespace(
            nas_dir=tmp_path / "trial" / "host" / "nas", seconds_left=self.seconds_left
        )
        agent._episode_session = cast(EpisodeSession, session)  # pyright: ignore
        self.session = LocalSession(
            session_name=agent.name(),
            environment=cast(BaseEnvironment, self.shell),
            logging_path=tmp_path / "terminus_2.pane",  # pyright: ignore[reportArgumentType]
            local_asciinema_recording_path=None,
            remote_asciinema_recording_path=None,
            extra_env=extra_env,
        )
        agent._session = self.session  # pyright: ignore[reportPrivateUsage]

    def seconds_left(self) -> float:
        return self.left if self.agent._turn < self.stop_turn else 0.0  # pyright: ignore

    async def start(self) -> None:
        """Upstream's start, then what `_run_agent_loop` records before its loop under "restart"
        (the first pane's history limit, RC-4)."""
        await self.session.start()
        if self.agent._terminal_policy == "restart":  # pyright: ignore[reportPrivateUsage]
            await self.agent._record_pane_history_limit(self.session)  # pyright: ignore

    def fail_execs(self, rule: Callable[[str], ExecResult | None]) -> None:
        """Every sandbox exec first asks `rule`: an ExecResult is the exec's answer (it never
        runs), None runs it."""
        original = self.shell.exec

        async def exec_(command: str, **kwargs: Any) -> ExecResult:
            failed = rule(command)
            return failed if failed is not None else await original(command, **kwargs)

        self.shell.exec = exec_  # type: ignore[method-assign]

    async def stop(self) -> None:
        await self.shell.exec("tmux kill-server")

    async def run(self, stop_turn: int) -> None:
        """Upstream's loop until the deadline at the start of turn `stop_turn`."""
        self.stop_turn = stop_turn
        agent = self.agent
        agent._reset_per_run_state()  # pyright: ignore[reportPrivateUsage]
        agent._context = AgentContext()  # pyright: ignore[reportPrivateUsage]
        chat = NasChat(agent._llm)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(DeadlineReachedError):
            await agent._run_agent_loop(  # pyright: ignore[reportPrivateUsage]
                "initial prompt", chat, "the task"
            )

    def events(self, *names: str) -> list[dict[str, Any]]:
        path = self.tmp / "trial" / "host" / "nas" / "terminus.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        return [r for r in rows if not names or r["event"] in names]

    @property
    def steps(self) -> list[Any]:
        return self.agent._trajectory_steps  # pyright: ignore[reportPrivateUsage]


def user_text(body: dict[str, Any]) -> str:
    """The last user message's text of a request, on every route."""
    messages = body.get("messages") or body.get("input") or []
    last = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"][-1]
    content = last["content"]
    if isinstance(content, str):
        return content
    return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))


def has_tools(body: dict[str, Any]) -> bool:
    return bool(body.get("tools"))


# --- A. the pre-compaction notice ---------------------------------------------------------------


def test_the_summary_prompt_with_task_md_fits_the_free_tokens() -> None:
    """The window rule counts the summary prompt (upstream's, with the whole TASK.md as the
    original instruction) at SUMMARY_FREE_TOKENS: rendered TASK.md of both tasks, at 2 bytes per
    token, fits."""
    from nasbench.agents import render
    from tests.test_agents_render import D128, _config  # pyright: ignore[reportPrivateUsage]

    for task, extra in (("minparams", {}), ("mincap", D128)):
        config = _config(task, **extra)
        assert config.text is not None
        variables = render.template_vars(config, render.Sources(), config.text)
        template = render.REPO / "harbor_tasks" / task / "instruction.md.j2"
        instruction = render.render_template(template, variables)
        # true on every track and on the reactive path (precompact review F7)
        assert "Your context may be compacted over these hours (on some harnesses after a " in (
            instruction
        )
        assert "notice), so keep /work/NOTES.md current" in instruction
        assert "Keep your terminal alive." in instruction
        prompts: list[str] = []

        async def subagent(
            self: Terminus2, prompt: str, *args: Any, seen: list[str] = prompts, **kwargs: Any
        ) -> Any:
            seen.append(prompt)
            return LLMResponse(content="text"), None

        agent = NasTerminus2(
            logs_dir=Path("/tmp/unused"),
            model_name=HAIKU,
            nas_task="minparams",
            nas_wallclock_sec=600,
            nas_gateway_url="https://gw.example.modal.run",
            nas_gateway_host="real-gw.example.modal.run",
            nas_admin="fake",
        )
        agent._reset_per_run_state()  # pyright: ignore[reportPrivateUsage]
        agent._run_subagent = subagent.__get__(agent)  # type: ignore[method-assign]
        chat = NasChat(cast(Any, None))
        chat._messages = [{"role": "user", "content": "x"}]  # pyright: ignore[reportPrivateUsage]

        class Screen:
            async def capture_pane(self, capture_entire: bool = False) -> str:
                return "screen"

        summarize = Terminus2._summarize  # pyright: ignore[reportPrivateUsage]
        asyncio.run(summarize(agent, chat, instruction, cast(Any, Screen())))
        summary_prompt = prompts[0]
        assert instruction in summary_prompt
        assert text_tokens_bound(summary_prompt) <= SUMMARY_FREE_TOKENS, task


@needs_tmux
@pytest.mark.parametrize("model", CELLS)
def test_the_notice_turn_then_the_summarization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway, model: str
) -> None:
    """The check before turn 3 passes the trigger (30K): no summarization yet; turn 3's user
    message starts with the notice (then turn 2's observation), the model saves its notes with a
    normal command, and the check before turn 4 summarizes (upstream's three calls). One notice;
    the records link the summarization to the notice turn; the trajectory shows the notice; the
    count after the extra turn is anchored on its call; the notice turn's reasoning state goes
    to the summary call (H1); the notice turn's own output, which the summary steps do not see,
    leads the handoff (PCP-1 option (b)). The same on every transport: text, `respond` and
    `reply` tools."""
    loop = Loop(tmp_path, monkeypatch, gateway, model)
    notes = loop.work / "NOTES.md"
    gateway.texts = [
        reply("echo one\n"),
        reply("echo two\n"),
        reply(f"echo plan-and-job-ids > {notes}; echo saved-$((40+2))\n"),  # the notice turn
        "SUMMARY of the work",
        "QUESTIONS: 1. what is the final?",
        "ANSWERS: 1. the final is spec 2c41ab",
        reply("cat " + str(notes) + "\n"),
    ]
    gateway.prompt_tokens = [1_000, 40_000, 41_000, 41_100, 900, 42_000, 2_000]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=5)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    bodies = [body for _, body in gateway.requests]
    assert len(bodies) == 7
    notice_prompt = user_text(bodies[2])
    assert notice_prompt.startswith(PRECOMPACT_NOTICE + "\n\n")
    assert "echo two" in notice_prompt  # turn 2's observation follows the notice
    assert not any(PRECOMPACT_NOTICE in user_text(b) for i, b in enumerate(bodies) if i != 2)
    assert notes.read_text().strip() == "plan-and-job-ids"  # the notice turn's command ran
    assert "hand off your work" in user_text(bodies[3])  # upstream's summary prompt
    # PCP-1 (b): the notice turn's output leads the handoff; the summary steps never saw it
    handoff = user_text(bodies[6])
    assert handoff.startswith(PRECOMPACT_OUTPUT_LABEL + "\n")
    at = handoff.index("Here are the answers the other agent provided")
    assert "saved-42" in handoff[:at]
    # (the summary and answers steps see the commands, not their output; the questions step
    # sees the 40-line screen, which here still shows it)
    assert "saved-42" not in json.dumps([bodies[3], bodies[5]])
    events = loop.events("precompact_notice", "precompact_notice_turn", "summarize", "turn")
    kinds = [(e["event"], e.get("turn")) for e in events]
    assert kinds == [
        ("turn", 1),
        ("turn", 2),
        ("precompact_notice", 3),
        ("turn", 3),
        ("precompact_notice_turn", 3),
        ("summarize", None),
        ("turn", 4),
        ("turn", 5),  # cut by the deadline before its call
    ]
    notice = events[2]
    assert notice["notice"] == 1 and notice["compact_at"] == 30_000
    assert notice["context_tokens"] > 30_000
    turn = events[4]
    assert turn["commands"] == [f"echo plan-and-job-ids > {notes}; echo saved-$((40+2))\n"]
    assert turn["n_commands"] == 1 and turn["attempt"] == 1
    assert turn["task_complete"] is False and turn["parse_error"] is None
    summary = events[5]
    assert summary["trigger"] == "notice" and summary["notice_turn"] == 3
    assert summary["notice_output_bytes"] > 0 and "notice_retried" not in summary
    assert summary["outcome"] == "ok" and len(summary["calls"]) == 3
    assert summary["work_files_modified"]["files"] == [str(notes)]
    # anchored on the notice turn's call: its prompt and output, nothing appended since
    assert summary["prompt_tokens"] >= 41_000
    if model == HAIKU:
        assert summary["prompt_tokens"] == 41_005
        # H1: the notice turn's reply goes to the summary call with its signed thinking block
        messages = bodies[3]["messages"]
        at = next(i for i, m in enumerate(messages) if PRECOMPACT_NOTICE in json.dumps(m))
        assert any(
            block.get("type") == "thinking" for block in messages[at + 1]["content"]
        ), messages[at + 1]
    if model.startswith("openrouter/mistralai"):  # respond: turns by the tool, summaries in text
        assert has_tools(bodies[2]) and not any(has_tools(b) for b in bodies[3:6])
    if model.startswith("openrouter/google"):  # reply(text) carries the summaries too
        assert all(has_tools(b) for b in bodies)
    # the trajectory: turn 2's step shows the user message as the model saw it
    step = next(s for s in loop.steps if (s.extra or {}).get("nas_notes"))
    assert step.extra["nas_notes"] == ["precompact_notice"]
    assert str(step.observation.results[0].content).startswith(PRECOMPACT_NOTICE)
    handoff_step = next(s for s in loop.steps if s.source == "user" and s.message == handoff)
    assert handoff_step.step_id > step.step_id
    counts = precompact_metrics(loop.events())
    assert counts == {
        **counts,
        "precompact_notices": 1,
        "precompact_notice_retries": 0,
        "precompact_turns_without_commands": 0,
        "precompact_turns_without_work_writes": 0,
        "summaries_after_notice": 1,
        "summaries_without_notice": 0,
    }


@needs_tmux
def test_a_notice_turn_that_does_not_parse_gets_one_more_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """F2: a notice-turn reply with no JSON is not the turn: the next user message is the notice
    again, then upstream's parse-error message; that retry turn's command saves the notes and
    the check after it summarizes, linked to the retry turn. One notice, one retry; the
    handoff carries the retry turn's output."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    notes = loop.work / "NOTES.md"
    gateway.texts = [
        reply("echo one\n"),
        "I will save my notes now.",  # the notice turn: no JSON
        reply(f"echo saved > {notes}; echo kept-$((40+2))\n"),  # the retry turn
        "S",
        "Q",
        "A",
        reply("echo done\n"),
    ]
    gateway.prompt_tokens = [40_000, 41_000, 41_500, 41_600, 900, 42_000, 1_000]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=5)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    bodies = [body for _, body in gateway.requests]
    assert len(bodies) == 7
    assert user_text(bodies[1]).startswith(PRECOMPACT_NOTICE + "\n\n")
    retry = user_text(bodies[2])
    assert retry.startswith(PRECOMPACT_NOTICE + "\n\nPrevious response had parsing errors:")
    assert "hand off your work" in user_text(bodies[3])
    assert notes.read_text().strip() == "saved"
    handoff = user_text(bodies[6])
    assert handoff.startswith(PRECOMPACT_OUTPUT_LABEL) and "kept-42" in handoff
    (notice,) = loop.events("precompact_notice")
    assert notice["turn"] == 2
    (event,) = loop.events("precompact_notice_retry")
    assert event == {**event, "after_turn": 2, "parse_error": "no_json"} and "skipped" not in event
    turns = loop.events("precompact_notice_turn")
    assert [(t["turn"], t["attempt"], t["n_commands"]) for t in turns] == [(2, 1, 0), (3, 2, 1)]
    (summary,) = loop.events("summarize")
    assert summary["trigger"] == "notice" and summary["notice_turn"] == 3
    assert summary["notice_retried"] is True
    assert summary["work_files_modified"]["files"] == [str(notes)]
    step = next(s for s in loop.steps if str(s.message or "") == "I will save my notes now.")
    assert str(step.observation.results[0].content).startswith(PRECOMPACT_NOTICE)
    counts = precompact_metrics(loop.events())
    assert counts == {
        **counts,
        "precompact_notices": 1,
        "precompact_notice_turns": 2,
        "precompact_notice_retries": 1,
        "precompact_notice_retries_skipped": 0,
        "precompact_turns_without_commands": 0,  # the cycle's last attempt sent one
        "summaries_after_notice": 1,
    }


@needs_tmux
def test_two_notice_replies_that_do_not_parse_count_as_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """F2: the retry is used once per cycle: a second reply that does not parse counts as the
    turn; the check after it summarizes, and the handoff (not the parse error, and no notice
    output: no command ran) goes next."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    gateway.texts = [reply("echo one\n"), "no json", "still no json", "S", "Q", "A"]
    gateway.texts += [reply("echo done\n")]
    gateway.prompt_tokens = [40_000, 41_000, 41_500, 41_600, 900, 42_000, 1_000]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=5)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    bodies = [body for _, body in gateway.requests]
    assert len(bodies) == 7
    assert user_text(bodies[2]).startswith(PRECOMPACT_NOTICE)
    assert user_text(bodies[6]).startswith("Here are the answers")  # not the parse error
    turns = loop.events("precompact_notice_turn")
    assert [(t["turn"], t["attempt"], t["parse_error"]) for t in turns] == [
        (2, 1, "no_json"),
        (3, 2, "no_json"),
    ]
    assert len(loop.events("precompact_notice_retry")) == 1
    (summary,) = loop.events("summarize")
    assert summary["notice_turn"] == 3 and "work_files_modified" not in summary
    assert "notice_output_bytes" not in summary
    counts = precompact_metrics(loop.events())
    assert counts["precompact_turns_without_commands"] == 1  # one cycle, its last attempt
    assert counts["precompact_notice_retries"] == 1 and counts["precompact_notices"] == 1


@needs_tmux
def test_a_notice_retry_without_room_summarizes_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """F2's room gate: a notice turn whose unparsed reply leaves the context too near the window
    (Haiku 5.5, 1M) for one more reply plus the summary call with a full output cap summarizes at
    once, logged `skipped` "room"; no retry turn, no compact_at moves."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    gateway.texts = [reply("echo one\n"), "x" * 2_000, "S", "Q", "A", reply("echo done\n")]
    # the notice turn's call: 940K in (its count then leaves under 2 caps + 8K + notes)
    gateway.prompt_tokens = [40_000, 940_000, 940_100, 900, 950_000, 1_000]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=4)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    (event,) = loop.events("precompact_notice_retry")
    assert event["skipped"] == "room" and event["after_turn"] == 2
    (summary,) = loop.events("summarize")
    assert summary["notice_turn"] == 2 and "notice_retried" not in summary
    bodies = [body for _, body in gateway.requests]
    assert "hand off your work" in user_text(bodies[2])  # the summary call, right after
    assert not any(PRECOMPACT_NOTICE in user_text(b) for b in bodies[2:])
    counts = precompact_metrics(loop.events())
    assert counts["precompact_notice_retries"] == 0
    assert counts["precompact_notice_retries_skipped"] == 1


@needs_tmux
def test_task_complete_and_a_long_command_in_the_notice_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """task_complete in the notice turn is deferred as on any turn (its continuation computed),
    and a long blocking command (a `nas wait`) runs to its end before the summarization starts."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    continued: list[float] = []

    async def continuation(self: NasTerminus2) -> str:
        continued.append(1.0)
        return "[nas harness, automatic message] continue"

    monkeypatch.setattr(NasTerminus2, "_continuation_text", continuation)
    gateway.texts = [
        reply("echo one\n"),
        reply("sleep 2; echo waited\n", complete=True, duration=10),
        "S",
        "Q",
        "A",
        reply("echo done\n"),  # (an empty commands array would wait 60 s)
    ]
    gateway.prompt_tokens = [40_000, 41_000, 41_100, 900, 42_000, 1_000]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=4)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    (turn,) = loop.events("precompact_notice_turn")
    assert turn["task_complete"] is True and turn["n_commands"] == 1
    assert continued == [1.0]  # the deferred task_complete's continuation
    (summary,) = loop.events("summarize")
    assert summary["trigger"] == "notice" and summary["t"] - turn["t"] >= 2.0


@needs_tmux
def test_a_failed_summarization_after_a_notice_gives_a_new_notice_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """The summary call fails (3 tries): logged as a failed summarization, the loop goes on, the
    cycle is reset, so the next check past the trigger gives a new notice before trying again."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    original = gateway.server.RequestHandlerClass.do_POST  # type: ignore[attr-defined]
    seen = [0]

    def do_post(handler: Any) -> None:  # the 3 tries of the first summary call fail
        seen[0] += 1
        if seen[0] == 3:
            gateway.fail = 3
        original(handler)

    gateway.server.RequestHandlerClass.do_POST = do_post  # type: ignore[attr-defined]
    gateway.texts = [reply("echo 1\n"), reply("echo 2\n"), reply("echo 3\n"), reply("echo 4\n")]
    gateway.texts += ["S", "Q", "A"]
    # (the failed tries take no text and no usage)
    gateway.prompt_tokens = [40_000, 41_000, 42_000, 43_000, 43_100, 900, 44_000]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=5)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    notices = loop.events("precompact_notice")
    assert [n["turn"] for n in notices] == [2, 4]  # turn 3 had none: a new cycle
    summaries = loop.events("summarize")
    assert [(s["outcome"], s["notice_turn"]) for s in summaries] == [("error", 2), ("ok", 4)]
    counts = precompact_metrics(loop.events())
    assert counts["precompact_notices"] == 2 and counts["summaries_after_notice"] == 2


@needs_tmux
def test_the_deadline_during_the_notice_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """The deadline cancels the loop while the notice turn's command runs: the in-flight reply
    goes to the trajectory as on any turn, and no summarization starts."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    gateway.texts = [reply("echo one\n"), reply("sleep 20\n", duration=30)]
    gateway.prompt_tokens = [40_000, 41_000]

    async def scenario() -> None:
        await loop.start()
        agent = loop.agent
        agent._reset_per_run_state()  # pyright: ignore[reportPrivateUsage]
        agent._context = AgentContext()  # pyright: ignore[reportPrivateUsage]
        chat = NasChat(agent._llm)  # pyright: ignore[reportPrivateUsage]
        task = asyncio.create_task(
            agent._run_agent_loop("initial prompt", chat, "the task")  # pyright: ignore
        )
        try:
            while not loop.events("precompact_notice_turn"):
                await asyncio.sleep(0.05)
            await asyncio.sleep(1.0)  # inside `sleep 20`
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            await loop.stop()

    asyncio.run(scenario())
    assert loop.events("summarize") == []
    assert [e["turn"] for e in loop.events("deadline_inflight")] == [2]
    last = loop.steps[-1]
    assert (last.extra or {}).get("deadline_reached") is True
    assert last.tool_calls[0].arguments["keystrokes"] == "sleep 20\n"


def test_a_reactive_summarization_gets_no_notice_and_resets_the_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A summarization after a context-length error (upstream's reactive path, here during a
    notice turn's own call) is logged as such and starts a new cycle. Inside a notice turn it is
    counted apart and not flagged (the model had its notice; precompact review F9); outside one
    it is flagged `summarize_without_notice`."""

    async def summarize(self: Terminus2, *args: Any) -> tuple[str, None]:
        return "summary", None

    monkeypatch.setattr(Terminus2, "_summarize", summarize)
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name=HAIKU,
        nas_task="minparams",
        nas_wallclock_sec=600,
        nas_gateway_url="https://gw.example.modal.run",
        nas_gateway_host="real-gw.example.modal.run",
        nas_admin="fake",
    )
    session = SimpleNamespace(nas_dir=tmp_path / "nas", seconds_left=lambda: 600.0)
    agent._episode_session = cast(EpisodeSession, session)  # pyright: ignore[reportPrivateUsage]

    def count(self: NasTerminus2, chat: Any) -> int:
        return 12_345

    monkeypatch.setattr(NasTerminus2, "_count_total_tokens", count)
    agent._notice_turn = 7  # pyright: ignore[reportPrivateUsage]
    agent._notice_due = {"context_tokens": 1}  # pyright: ignore[reportPrivateUsage]
    run = agent._summarize  # pyright: ignore[reportPrivateUsage]
    assert asyncio.run(run(cast(Any, None), "task", cast(Any, None))) == ("summary", None)
    (event,) = [
        json.loads(x) for x in (tmp_path / "nas" / "terminus.jsonl").read_text().splitlines()
    ]
    assert event["trigger"] == "context_length_error" and event["in_notice_turn"] == 7
    assert agent._notice_turn is None and agent._notice_due is None  # pyright: ignore
    counts = precompact_metrics([event])
    assert counts["summaries_without_notice"] == 0
    assert counts["summaries_reactive_in_notice_turn"] == 1
    checked = check_episode(inputs(terminus_events=[event]), Thresholds())
    assert "summarize_without_notice" not in {f["code"] for f in checked["flags"]}
    # outside a notice turn: no notice at all, flagged
    outside = {**event, "in_notice_turn": None}
    counts = precompact_metrics([outside])
    assert counts["summaries_without_notice"] == 1
    assert counts["summaries_reactive_in_notice_turn"] == 0
    checked = check_episode(inputs(terminus_events=[outside]), Thresholds())
    assert "summarize_without_notice" in {f["code"] for f in checked["flags"]}


def test_summarization_calls_get_the_room_the_window_leaves(
    tmp_path: Path, gateway: FakeGateway
) -> None:
    """o3 (200K window, cap 22,000): the answers call's prompt adds the summary (here 20,000
    output tokens on a 160,000-token summary prompt) and the questions, so it asks for the room
    left; a prompt that leaves none is not sent."""
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name="openai/o3",
        nas_task="minparams",
        nas_wallclock_sec=600,
        nas_gateway_url=gateway.url,
        nas_gateway_host="real-gw.example.modal.run",
        nas_admin="fake",
    )
    agent._llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
    session = SimpleNamespace(nas_dir=tmp_path / "nas", seconds_left=lambda: 600.0)
    agent._episode_session = cast(EpisodeSession, session)  # pyright: ignore[reportPrivateUsage]
    agent._trajectory_steps = []  # pyright: ignore[reportPrivateUsage]
    gateway.prompt_tokens = [160_000, 500, 181_000]
    gateway.output_tokens = [20_000, 300, 900]
    # A summary whose text is the 20,000 output tokens (40,000 bytes): the answers call resends
    # the text, not the reasoning (round 9, fairness-r9 FR9-5).
    gateway.texts = ["s" * 40_000]
    run = agent._run_subagent  # pyright: ignore[reportPrivateUsage]
    history = [{"role": "user", "content": "x" * 100}]
    questions = "QUESTIONS " * 50

    async def scenario() -> None:
        await run("summary prompt", history, [], "s1", "a", "summary", "x")
        await run("questions prompt", [], [], "s2", "a", "questions", "x")
        await run("answers " + questions, history, [], "s3", "a", "answers", "x")

    asyncio.run(scenario())
    limits = [body.get("max_output_tokens") for _, body in gateway.requests]
    room = 200_000 - (160_000 + 20_000 + 64) - text_tokens_bound("answers " + questions)
    assert limits == [22_000, 22_000, room] and room < 22_000
    assert agent._summary_rooms == {"answers": room}  # pyright: ignore[reportPrivateUsage]
    llm_ = agent._llm  # pyright: ignore[reportPrivateUsage]
    assert isinstance(llm_, GatewayLiteLLM) and llm_.output_room is None
    agent._summary_responses = {  # pyright: ignore[reportPrivateUsage]
        "summary": LLMResponse(
            content="s" * 24_000, usage=UsageInfo(prompt_tokens=190_000, completion_tokens=12_000,
                                                  cache_tokens=0, cost_usd=0.0)
        )
    }  # fmt: skip
    from harbor.llms.base import ContextLengthExceededError

    with pytest.raises(ContextLengthExceededError):
        asyncio.run(run("answers", history, [], "s4", "a", "answers", "x"))
    assert len(gateway.requests) == 3  # not sent


def _bare_agent(tmp_path: Path, gateway: FakeGateway, model: str) -> NasTerminus2:
    agent = NasTerminus2(
        logs_dir=tmp_path,
        model_name=model,
        nas_task="minparams",
        nas_wallclock_sec=600,
        nas_gateway_url=gateway.url,
        nas_gateway_host="real-gw.example.modal.run",
        nas_admin="fake",
    )
    agent._llm = agent._gateway_llm("nbk_test")  # pyright: ignore[reportPrivateUsage]
    session = SimpleNamespace(nas_dir=tmp_path / "nas", seconds_left=lambda: 600.0)
    agent._episode_session = cast(EpisodeSession, session)  # pyright: ignore[reportPrivateUsage]
    agent._trajectory_steps = []  # pyright: ignore[reportPrivateUsage]
    return agent


def test_a_summary_call_past_the_prompt_limit_is_not_sent(
    tmp_path: Path, gateway: FakeGateway
) -> None:
    """RC-2: gpt-5.4-mini's window is 400K but its documented prompt limit 272K. A summary call
    whose prompt bound passes 272K is refused by the provider, so it is not sent (a
    context-length error, recorded "input_limit"), although the window alone leaves room; just
    under the limit it goes out with the full cap."""
    from harbor.llms.base import ContextLengthExceededError

    agent = _bare_agent(tmp_path, gateway, "openai/gpt-5.4-mini")
    history = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "reply"}]
    counter = agent._context_counter()  # pyright: ignore[reportPrivateUsage]
    counter.observe(history, 268_000, 4_000)  # 272,000 counted: the bound adds the prompt
    run = agent._run_subagent  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ContextLengthExceededError, match="prompt limit"):
        asyncio.run(run("summary prompt", history, [], "s1", "a", "summary", "x"))
    assert gateway.requests == []
    assert agent._summary_rooms == {"summary": "input_limit"}  # pyright: ignore
    room = agent._summary_room("summary prompt", history, "summary")  # pyright: ignore
    assert room is not None and room > 32_768  # the window alone had room
    counter.observe(history, 260_000, 4_000)
    agent._summary_rooms = {}  # pyright: ignore[reportPrivateUsage]
    asyncio.run(run("summary prompt", history, [], "s2", "a", "summary", "x"))
    assert [body.get("max_output_tokens") for _, body in gateway.requests] == [32_768]
    assert agent._summary_rooms == {}  # pyright: ignore[reportPrivateUsage]


def test_a_reply_cut_at_a_cut_room_is_kept(tmp_path: Path, gateway: FakeGateway) -> None:
    """RC-3: a summarization call whose output room the window cut below the cap and whose
    reply ends at that room keeps the reply (the answers so far), marked `cut_kept`; a reply
    cut at the full cap still raises, as upstream's client does."""
    from harbor.llms.base import OutputLengthExceededError

    agent = _bare_agent(tmp_path, gateway, "openai/o3")
    agent._summary_responses = {  # pyright: ignore[reportPrivateUsage]
        "summary": LLMResponse(
            content="s" * 40_000, usage=UsageInfo(prompt_tokens=160_000, completion_tokens=20_000,
                                                  cache_tokens=0, cost_usd=0.0)
        )
    }  # fmt: skip
    gateway.truncate = True
    gateway.texts = ["ANSWERS: 1. the final is", "SUMMARY cut"]
    history = [{"role": "user", "content": "x" * 100}]
    run = agent._run_subagent  # pyright: ignore[reportPrivateUsage]
    response, _ = asyncio.run(run("answers " + "Q " * 500, history, [], "s3", "a", "answers", "x"))
    assert response.content == "ANSWERS: 1. the final is"
    assert agent._summary_cut_kept == ["answers"]  # pyright: ignore[reportPrivateUsage]
    rooms = agent._summary_rooms  # pyright: ignore[reportPrivateUsage]
    assert isinstance(rooms["answers"], int) and rooms["answers"] < 22_000
    agent._summary_responses = {}  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(OutputLengthExceededError):  # the full cap: not the window's doing
        asyncio.run(run("summary prompt", history, [], "s1", "a", "summary", "x"))
    assert agent._summary_cut_kept == ["answers"]  # pyright: ignore[reportPrivateUsage]


# --- B. the terminal restart --------------------------------------------------------------------


async def _send(loop: Loop, keys: list[str]) -> tuple[bool, str]:
    return await _send_commands(loop, [(k, 1.0) for k in keys])


async def _send_commands(loop: Loop, commands: list[tuple[str, float]]) -> tuple[bool, str]:
    """One reply's commands (keystrokes, duration) as turn 3."""
    agent = loop.agent
    agent._turn = 3  # pyright: ignore[reportPrivateUsage]
    run = [Command(keystrokes=k, duration_sec=d) for k, d in commands]
    return await agent._execute_commands(run, loop.session)  # pyright: ignore


KILLS = [
    "exit\n",
    "tmux kill-server\n",
    "kill -9 $$\n",
    # `kill -9 -1` as the agent user SIGKILLs every process of the user, the tmux server and its
    # shell included (here only the server: the test runs as that user).
    "kill -9 $(tmux display-message -p '#{pid}')\n",
]


@needs_tmux
@pytest.mark.parametrize("kill", KILLS)
def test_an_ended_terminal_is_restarted_and_the_reply_rest_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway, kill: str
) -> None:
    """The reply's first command ends the terminal: a new one is started, the rest of the reply
    is not sent (recorded), the turn's observation is the new terminal's screen, the next user
    message starts with the note, and the new terminal works."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    marker = loop.work / "never"

    async def scenario() -> tuple[str, str]:
        await loop.start()
        try:
            _, output = await _send(loop, [kill, f"touch {marker}\n"])
            await loop.shell.exec("tmux send-keys -t terminus-2 'echo alive-$((40+2))' Enter")
            await asyncio.sleep(0.5)
            screen = await loop.session.capture_pane()
            return output, screen
        finally:
            await loop.stop()

    output, screen = asyncio.run(scenario())
    assert not marker.exists()  # dropped, never sent
    assert output.startswith("Current Terminal Screen:")
    assert "alive-42" in screen
    ended, restart = loop.events("terminal_ended", "terminal_restart")
    assert ended["action"] == "restart" and ended["restarts"] == 1 and ended["turn"] == 3
    assert ended["where"] in ("send_keys", "pane_poll")
    assert restart["restart"] == 1 and restart["dropped"] == [f"touch {marker}\n"]
    assert restart["commands_sent"] == 1  # the command that ended the terminal
    agent = loop.agent
    assert agent._restart_note_due  # pyright: ignore[reportPrivateUsage]
    notes = agent._take_notes()  # pyright: ignore[reportPrivateUsage]
    assert notes == [TERMINAL_RESTART_NOTE]
    assert final_terminal_ends(loop.events()) == []


@needs_tmux
def test_the_restarted_terminal_is_set_up_as_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """The same start command as upstream's (the session's environment, pane size, name, shell,
    the pane log piped; here a plain bash: see LocalSession), the same history limits (the
    pane's own and the global option; RC-4), the same user and working directory; the pane log
    keeps the first terminal's output."""
    loop = Loop(tmp_path, monkeypatch, gateway, extra_env={"NAS_TEST_ENV": "kept"})
    pane_log = tmp_path / "terminus_2.pane"

    async def facts() -> dict[str, str]:
        out: dict[str, str] = {}
        for name, command in (
            ("size", "tmux display-message -p -t terminus-2 '#{window_width}x#{window_height}'"),
            ("history", "tmux show-options -g history-limit"),
            ("pane_history", "tmux display-message -p -t terminus-2 '#{history_limit}'"),
            ("env", "tmux show-environment -t terminus-2 NAS_TEST_ENV"),
            ("cwd", "tmux display-message -p -t terminus-2 '#{pane_current_path}'"),
        ):
            out[name] = ((await loop.shell.exec(command)).stdout or "").strip()
        return out

    sent: list[tuple[str, Any]] = []
    original = loop.shell.exec

    async def recording_exec(command: str, **kwargs: Any) -> Any:
        sent.append((command, kwargs.get("user")))
        return await original(command, **kwargs)

    async def scenario() -> tuple[dict[str, str], dict[str, str]]:
        await loop.start()
        try:
            await loop.shell.exec("tmux send-keys -t terminus-2 'echo first-terminal' Enter")
            await asyncio.sleep(0.4)
            before = await facts()
            loop.shell.exec = recording_exec  # type: ignore[method-assign]
            await _send(loop, ["tmux kill-server\n"])  # restarted after the reply's commands
            loop.shell.exec = original  # type: ignore[method-assign]
            await loop.shell.exec("tmux send-keys -t terminus-2 'echo second-$NAS_TEST_ENV' Enter")
            await asyncio.sleep(0.4)
            return before, await facts()
        finally:
            await loop.stop()

    before, after = asyncio.run(scenario())
    assert before == after and after["size"] == "160x40"
    assert after["history"] == "history-limit 10000000" and after["env"] == "NAS_TEST_ENV=kept"
    # upstream sets the global option after the first session starts: the first pane keeps
    # tmux's default, and so does the new one
    limit = loop.agent._pane_history_limit  # pyright: ignore[reportPrivateUsage]
    assert after["pane_history"] == str(limit) and limit == 2000
    start = loop.session._tmux_start_session  # pyright: ignore[reportPrivateUsage]
    restarted = [(c, u) for c, u in sent if "new-session" in c]
    expected = start.replace("'cat > ", "'cat >> ").replace(
        "tmux new-session ", f"tmux set-option -g history-limit {limit} \\; new-session "
    )
    assert restarted == [(expected, None)]  # the session's user
    (restart,) = loop.events("terminal_restart")
    assert restart["history_limit"] == limit
    log = pane_log.read_text()
    assert "first-terminal" in log and "second-kept" in log  # appended, not truncated


@needs_tmux
def test_a_kill_during_a_slow_llm_call_and_one_before_a_reply_that_does_not_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """Upstream's loop: a background kill lands during the next (slow) LLM call, whose reply's
    send then fails (restart, its command dropped); a second one lands before a reply that does
    not parse, so upstream's check before the next turn finds the session gone (restart there,
    the hook of NasTmuxSession). Each next user message starts with the note; the loop goes
    on to the deadline."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    killer = "(sleep 0.3; tmux kill-server) &\n"
    gateway.texts = [
        reply(killer, duration=0.2),
        reply("echo dropped\n"),
        reply(killer, duration=0.2),
        "no json here",
        reply("echo fine\n"),
    ]
    gateway.delays = [0.0, 1.0, 0.0, 1.0, 0.0]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=6)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    restarts = loop.events("terminal_restart")
    # (a restart before a turn is logged with the turn before it)
    assert [(r["turn"], r["where"]) for r in restarts] == [(2, "send_keys"), (4, "turn_start")]
    assert restarts[0]["dropped"] == ["echo dropped\n"]
    bodies = [body for _, body in gateway.requests]
    assert user_text(bodies[2]).startswith(TERMINAL_RESTART_NOTE + "\n\n")
    assert user_text(bodies[4]).startswith(TERMINAL_RESTART_NOTE + "\n\nPrevious response had")
    step = next(s for s in loop.steps if (s.extra or {}).get("commands_not_sent"))
    assert step.extra["commands_not_sent"] == ["echo dropped\n"]
    assert loop.agent._terminal_restarts == 2  # pyright: ignore[reportPrivateUsage]


@needs_tmux
def test_the_restart_cap_falls_back_to_policy_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """The 25th end is restarted; the 26th ends the loop as policy (a) does (logged with its
    reason, the reply recorded in the trajectory)."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    agent = loop.agent
    agent._terminal_restarts = TERMINAL_RESTART_MAX - 1  # pyright: ignore[reportPrivateUsage]

    async def scenario() -> None:
        await loop.start()
        try:
            await _send(loop, ["tmux kill-server\n", "echo a\n"])
            agent._inflight = {  # pyright: ignore[reportPrivateUsage]
                "timestamp": "2026-11-16T06:00:00+00:00",
                "response": LLMResponse(content="x"),
                "analysis": "a", "plan": "p", "complete": False, "turn": 4,
                "commands": [Command(keystrokes="tmux kill-server\n", duration_sec=1.0)],
            }  # fmt: skip
            with pytest.raises(TerminalEndedError):
                await _send(loop, ["tmux kill-server\n", "echo b\n"])
        finally:
            await loop.stop()

    asyncio.run(scenario())
    ended = loop.events("terminal_ended")
    assert [e["action"] for e in ended] == ["restart", "end"]
    assert ended[1]["reason"] == "restart_cap" and ended[1]["restarts"] == TERMINAL_RESTART_MAX
    assert final_terminal_ends(loop.events()) == [ended[1]]
    assert (loop.steps[-1].extra or {}).get("terminal_ended") is True


@needs_tmux
def test_a_failed_restart_falls_back_to_policy_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """A new session that cannot start (here its shell exits at once) ends the loop as policy
    (a): no way to force an early close."""
    loop = Loop(tmp_path, monkeypatch, gateway)

    class Broken(LocalSession):
        @property
        @override
        def _tmux_start_session(self) -> str:  # pyright: ignore
            return super()._tmux_start_session.replace("'bash --norc --noprofile'", "'true'")

    async def scenario() -> None:
        await loop.start()
        loop.session.__class__ = Broken
        try:
            with pytest.raises(TerminalEndedError):
                await _send(loop, ["tmux kill-server\n", "echo a\n"])
        finally:
            await loop.stop()

    asyncio.run(scenario())
    (ended,) = loop.events("terminal_ended")
    assert ended["action"] == "end" and ended["reason"] == "restart_failed"
    assert loop.events("terminal_restart") == []


@needs_tmux
def test_policy_end_ends_the_loop_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """The switch's other value: policy (a) bit for bit (no restart, no pane-poll detection,
    the round-8 records)."""
    loop = Loop(tmp_path, monkeypatch, gateway, policy="end")
    loop.agent._inflight = {  # pyright: ignore[reportPrivateUsage]
        "timestamp": "2026-11-16T06:00:00+00:00",
        "response": LLMResponse(content="x"),
        "analysis": "a", "plan": "p", "complete": False, "turn": 3,
        "commands": [Command(keystrokes="tmux kill-server\n", duration_sec=1.0)],
    }  # fmt: skip

    async def scenario() -> None:
        await loop.start()
        try:
            with pytest.raises(TerminalEndedError):
                await _send(loop, ["tmux kill-server\n", "echo a\n"])
        finally:
            await loop.stop()

    asyncio.run(scenario())
    events = loop.events()
    assert [e["event"] for e in events] == ["terminal_ended", "terminal_ended_inflight"]
    assert set(events[0]) == {"t", "event", "turn", "where", "error"}
    assert events[0]["where"] == "send_keys"


# --- C. checks that read a live terminal as ended (precompact-fix RC-1, RC-4) ------------------

FORK = ExecResult(
    stdout="", stderr="su: cannot fork: Resource temporarily unavailable", return_code=1
)


@needs_tmux
@pytest.mark.parametrize("policy", ["restart", "end"])
def test_a_transient_exec_failure_is_not_an_ended_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway, policy: str
) -> None:
    """RC-1 (a): every sandbox exec fails ("su: cannot fork", the agent's own memory or pid
    pressure) for 3 s while `sleep 6` runs; the terminal stays alive. The pane polls read busy,
    the reply goes on (its second command runs) and nothing ends or restarts, under both
    policies; under "restart" each failed poll is logged with its return code and stderr."""
    loop = Loop(tmp_path, monkeypatch, gateway, policy=cast(TerminalEndedPolicy, policy))
    marker = loop.work / "second_command_ran"
    window = [0.0, 0.0]

    async def scenario() -> None:
        await loop.start()
        loop.fail_execs(lambda c: FORK if window[0] <= time.monotonic() < window[1] else None)
        try:
            now = time.monotonic()
            window[:] = [now + 1.5, now + 4.5]
            await _send_commands(loop, [("sleep 6\n", 10.0), (f"touch {marker}\n", 1.0)])
        finally:
            window[:] = [0.0, 0.0]
            await loop.stop()

    asyncio.run(scenario())
    assert marker.exists()
    assert loop.events("terminal_ended", "terminal_restart", "terminal_check_spurious") == []
    errors = loop.events("pane_state_error")
    if policy == "end":
        assert errors == []  # policy (a) bit for bit: a failed poll reads busy, unlogged
    else:
        assert errors and all(e["return_code"] == 1 for e in errors)
        assert all("cannot fork" in e["error"] and e["session_alive"] is None for e in errors)
    assert not loop.agent._restart_note_due  # pyright: ignore[reportPrivateUsage]


@needs_tmux
@pytest.mark.parametrize("policy", ["restart", "end"])
@pytest.mark.parametrize("answer", ["su: cannot fork", "can't find session: terminus-2"])
def test_a_failed_check_while_the_session_lives_is_no_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gateway: FakeGateway,
    answer: str,
    policy: str,
) -> None:
    """RC-1 (b): one failed pane poll and one failed `has-session` while the session is alive.
    A failure that is no evidence ("su: cannot fork") reads busy; a false "can't find session"
    leads to a restart try whose `new-session` answers "duplicate session": logged
    `terminal_check_spurious`, no restart, no dropped command, no note, and the reply resumes
    (here the rest of `sleep 3`'s wait, then its second command). Policy "end" is unchanged."""
    loop = Loop(tmp_path, monkeypatch, gateway, policy=cast(TerminalEndedPolicy, policy))
    marker = loop.work / "second_command_ran"
    flaky = {"pane": 1, "has": 1}
    armed = [False]

    def rule(command: str) -> ExecResult | None:
        if not armed[0]:
            return None
        if "pane_pid" in command and flaky["pane"]:
            flaky["pane"] -= 1
            return FORK
        if command.startswith("tmux has-session") and flaky["has"]:
            flaky["has"] -= 1
            return ExecResult(stdout="", stderr=answer, return_code=1)
        return None

    async def scenario() -> None:
        await loop.start()
        loop.fail_execs(rule)
        try:
            armed[0] = True
            await _send_commands(loop, [("sleep 3\n", 5.0), (f"touch {marker}\n", 1.0)])
        finally:
            armed[0] = False
            await loop.stop()

    asyncio.run(scenario())
    assert marker.exists()
    assert loop.events("terminal_ended", "terminal_restart") == []
    agent = loop.agent
    assert not agent._restart_note_due and agent._terminal_restarts == 0  # pyright: ignore
    spurious = loop.events("terminal_check_spurious")
    if policy == "restart" and answer.startswith("can't"):
        (event,) = spurious
        assert event["where"] == "pane_poll" and "duplicate session" in event["detail"]
    else:
        assert spurious == []
    counts = check_episode(inputs(terminus_events=loop.events()), Thresholds())["metrics"]
    assert counts["terminal_checks_spurious"] == len(spurious)
    assert counts["terminal_restarts"] == 0 and counts["terminal_ended"] == 0


@needs_tmux
def test_a_failed_send_on_a_live_session_is_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """RC-1: a send that fails while `has-session` falsely says "no server running" leads to a
    restart try that finds the session ("duplicate session"): the command is sent again and runs
    once, nothing is dropped."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    out = loop.work / "lines"
    flaky = {"send": 1, "has": 1}

    def rule(command: str) -> ExecResult | None:
        if "send-keys" in command and "echo line" in command and flaky["send"]:
            flaky["send"] -= 1
            return ExecResult(stdout="", stderr="lost server", return_code=1)
        if command.startswith("tmux has-session") and flaky["has"]:
            flaky["has"] -= 1
            return ExecResult(stdout="", stderr="no server running on /tmp/x", return_code=1)
        return None

    async def scenario() -> None:
        await loop.start()
        loop.fail_execs(rule)
        try:
            await _send_commands(loop, [(f"echo line >> {out}\n", 1.0)])
        finally:
            await loop.stop()

    asyncio.run(scenario())
    assert out.read_text() == "line\n"
    (event,) = loop.events("terminal_check_spurious")
    assert event["where"] == "send_keys"
    assert loop.events("terminal_restart") == []


@needs_tmux
@pytest.mark.parametrize("kill", ["tmux kill-server\n", "tmux kill-session -t terminus-2\n"])
def test_a_real_kill_still_restarts_through_a_racing_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway, kill: str
) -> None:
    """RC-1 (c): a real `tmux kill-server` or `kill-session` still restarts the terminal, even
    when the first check after it races the server's exit ("server exited unexpectedly": no
    evidence, rechecked). The new pane has the first pane's own history limit (RC-4)."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    marker = loop.work / "never"
    racing = [1]
    armed = [False]

    def rule(command: str) -> ExecResult | None:
        if armed[0] and command.startswith("tmux has-session") and racing[0]:
            racing[0] -= 1
            return ExecResult(stdout="", stderr="server exited unexpectedly", return_code=1)
        return None

    async def scenario() -> str:
        await loop.start()
        loop.fail_execs(rule)
        try:
            armed[0] = True
            await _send_commands(loop, [(kill, 1.0), (f"touch {marker}\n", 1.0)])
            pane = "tmux display-message -p -t terminus-2 '#{history_limit}'"
            return ((await loop.shell.exec(pane)).stdout or "").strip()
        finally:
            await loop.stop()

    pane_history = asyncio.run(scenario())
    assert not marker.exists() and racing == [0]
    (restart,) = loop.events("terminal_restart")
    assert restart["dropped"] == [f"touch {marker}\n"]
    assert pane_history == str(restart["history_limit"])


@needs_tmux
def test_a_racing_check_before_a_turn_is_rechecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """RC-1: upstream's check before a turn fails; a check with no evidence lets the turn go on
    (logged), and after a real kill the racing answer is rechecked and the terminal restarted."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    answers = ["su: cannot fork", "su: cannot fork", "su: cannot fork"]
    answers += ["server exited unexpectedly"]

    def rule(command: str) -> ExecResult | None:
        if command.startswith("tmux has-session") and answers:
            return ExecResult(stdout="", stderr=answers.pop(0), return_code=1)
        return None

    async def scenario() -> tuple[bool, bool]:
        await loop.start()
        loop.agent._session = loop.session  # pyright: ignore[reportPrivateUsage]
        loop.session.on_ended = loop.agent._restart_before_turn  # pyright: ignore
        loop.fail_execs(rule)
        try:
            # upstream's check, then the recheck: no evidence either way, the turn goes on
            first = await loop.session.is_session_alive()
            await loop.shell.exec("tmux kill-server")
            # upstream's check (no evidence), then a racing answer, then the real one: restart
            second = await loop.session.is_session_alive()
            return first, second
        finally:
            await loop.stop()

    first, second = asyncio.run(scenario())
    assert first is True and second is True
    spurious = loop.events("terminal_check_spurious")
    assert [e["where"] for e in spurious] == ["turn_start"]
    assert "no evidence" in spurious[0]["detail"]
    (restart,) = loop.events("terminal_restart")
    assert restart["where"] == "turn_start"


@needs_tmux
def test_a_restart_in_a_surviving_server_keeps_the_first_panes_history_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """RC-4: the agent keeps a tmux session of its own and kills only Terminus-2's: the server
    survives with upstream's 10,000,000-line global option, which a plain `new-session` would
    give the new pane; it gets the first pane's own limit, and the global option stays."""
    loop = Loop(tmp_path, monkeypatch, gateway)

    async def scenario() -> tuple[str, str, str]:
        await loop.start()
        try:
            await loop.shell.exec("tmux new-session -d -s mine 'bash --norc --noprofile'")
            await _send_commands(loop, [("tmux kill-session -t terminus-2\n", 1.0)])
            pane = "tmux display-message -p -t terminus-2 '#{history_limit}'"
            mine = "tmux display-message -p -t mine '#{history_limit}'"
            glob = "tmux show-options -g history-limit"
            out = [((await loop.shell.exec(c)).stdout or "").strip() for c in (pane, mine, glob)]
            return out[0], out[1], out[2]
        finally:
            await loop.stop()

    pane, mine, glob = asyncio.run(scenario())
    limit = loop.agent._pane_history_limit  # pyright: ignore[reportPrivateUsage]
    assert limit == 2000 and pane == "2000"
    assert mine == "10000000" and glob == "history-limit 10000000"
    (restart,) = loop.events("terminal_restart")
    assert restart["history_limit"] == 2000


@needs_tmux
def test_a_restart_that_keeps_failing_retries_then_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """RC-1 (4): before a final `restart_failed` the restart is tried RESTART_RETRY_WAITS_S + 1
    times, each later try after rechecking the original session; a transient that clears in
    between restarts on a later try (here the first two `new-session` execs cannot fork)."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    forks = [2]

    def rule(command: str) -> ExecResult | None:
        if "new-session" in command and forks[0]:
            forks[0] -= 1
            return FORK
        return None

    async def scenario() -> None:
        await loop.start()
        loop.fail_execs(rule)
        try:
            await _send_commands(loop, [("tmux kill-server\n", 1.0)])
        finally:
            await loop.stop()

    asyncio.run(scenario())
    (restart,) = loop.events("terminal_restart")
    assert restart["retried"].startswith("3 tries") and "cannot fork" in restart["retried"]
    assert [e["action"] for e in loop.events("terminal_ended")] == ["restart"]


def test_restarts_are_no_void_reason_and_the_checker_flags_them() -> None:
    """Restarts are the agent's own doing: no lost time, no void reason, counted by
    infra_summary and flagged for review; only a final end stops the host-silence window."""
    from datetime import datetime

    t0 = datetime.fromisoformat(iso(0)).timestamp()
    events: list[dict[str, Any]] = [
        {"t": t0 + 100, "event": "terminal_ended", "turn": 3, "where": "send_keys",
         "action": "restart", "restarts": 1},
        {"t": t0 + 101, "event": "terminal_restart", "turn": 3, "where": "send_keys",
         "restart": 1, "commands_dropped": 2, "dropped": ["a", "b"]},
    ]  # fmt: skip
    summary = infra_summary(export(wall_s=600), [llm(10)], terminus_events=events)
    assert summary["void_reasons"] == [] and summary["terminal_restarts"] == 1
    checked = check_episode(inputs(terminus_events=events), Thresholds())
    codes = {f["code"]: f["detail"] for f in checked["flags"]}
    assert "terminal_ended" not in codes and "void_rule" not in codes
    assert "restarted 1 times" in codes["terminal_restart"]
    assert checked["metrics"]["terminal_restarts"] == 1
    assert checked["metrics"]["terminal_restart_dropped_commands"] == 2
    assert final_terminal_ends(events) == []
    # a host loop silent from minute 5: a restart at minute 4 does not end the window (the loop
    # goes on), a final end does
    from tests.test_harden_r7 import silent_host_inputs

    def silence(at: float, action: str) -> float:
        quiet = silent_host_inputs(abort=False)
        event = {"t": t0 + at, "event": "terminal_ended", "turn": 4, "where": "send_keys",
                 "action": action}  # fmt: skip
        out = check_episode(replace(quiet, terminus_events=[event]), Thresholds())
        return float(out["metrics"]["host_silence_s"])

    assert silence(240, "restart") > 800 and silence(240, "end") < 60
    final = {"t": t0 + 200, "event": "terminal_ended", "turn": 9, "where": "send_keys",
             "action": "end", "reason": "restart_cap", "restarts": 25}  # fmt: skip
    checked = check_episode(
        inputs(export=export(close_reason="terminal_ended"), terminus_events=[*events, final]),
        Thresholds(),
    )
    codes = {f["code"]: f["detail"] for f in checked["flags"]}
    assert "restart_cap after 25 restarts" in codes["terminal_ended"]


def test_the_manifest_and_meta_record_the_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    """The track rule fields (pooling needs `--allow-mixed-harness` across the change) and the
    episode meta; the agent-facing changes list both texts."""
    from nasbench.agents.batch import BatchConfig
    from nasbench.agents.matrix import harness_manifest
    from nasbench.scoring.report import TRACK_RULE_KEYS

    config = BatchConfig.model_validate(
        {
            "batch": "unit",
            "task": "minparams",
            "pilot": True,
            "wallclock_sec": 600,
            "slots": 1,
            "gateway_url": "https://gw.example.modal.run",
            "text": {"placeholder": True, "rule": "welch20v50"},
            "cells": [{"agent": "terminus-2", "route": "anthropic", "model": "claude-haiku-5-5"}],
        }
    )
    harness = harness_manifest(config)
    assert harness["terminus_precompact_notice"]["text"] == PRECOMPACT_NOTICE
    ended = harness["terminus_terminal_ended"]
    assert ended["policy"] == "restart" and ended["restart_max"] == 25
    assert TERMINAL_RESTART_NOTE in ended["rule"]
    assert {"terminus_precompact_notice", "terminus_terminal_ended"} <= set(
        TRACK_RULE_KEYS["common"]
    )
    changes = " ".join(adaptations.AGENT_FACING_CHANGES)
    assert PRECOMPACT_NOTICE in changes and TERMINAL_RESTART_NOTE in changes
    facts = cell_adaptations("terminus-2", "anthropic", "claude-haiku-5-5", "high", 230_000)
    assert any("pre-compaction notice turn" in i for i in facts["interactions"])
    monkeypatch.setattr("nasbench.agents.adaptations.TERMINAL_ENDED_POLICY", "end")
    assert harness_manifest(config)["terminus_terminal_ended"]["policy"] == "end"
    session = EpisodeSession.__new__(EpisodeSession)
    session.agent_name = "terminus-2"
    session.options = SimpleNamespace(  # type: ignore[assignment]
        nas_effort="high", nas_context_policy="equal", nas_compact_tokens=230_000
    )
    session.model = SimpleNamespace(model="o3")  # type: ignore[assignment]
    facts = session.cell_facts()
    assert facts["precompact_notice"] is True and facts["terminal_ended_policy"] == "end"
    assert facts["terminal_restart_max"] == 25 and facts["compact_at"] == 95_635
