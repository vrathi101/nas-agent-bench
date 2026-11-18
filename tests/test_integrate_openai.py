"""The integration for the OpenAI run (2026-11-16, key integrate; notes/hardening.md
"Integration for the OpenAI run"): the review's minor findings on the pre-compaction notice and
the terminal restart (RC-7, RC-8, RC-9, F4-F9, PCP-4, PCP-5, PCP-7), TASK.md (the terminal-safety
list, the singular slot, one statement of the k-candidate level) and the global GPU cap of 16."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.environments.base import ExecResult
from harbor.llms.base import ContextLengthExceededError, LLMResponse
from harbor.models.metric.usage_info import UsageInfo

from nasbench.agents import adaptations, render
from nasbench.agents.adaptations import (
    AGENT_FACING_CHANGES,
    HARNESS_NOTE_TOKENS,
    PRECOMPACT_NOTICE,
    PRECOMPACT_OUTPUT_LABEL,
    SUMMARY_MIN_ROOM_TOKENS,
    TERMINAL_RESTART_NOTE,
)
from nasbench.agents.batch import GLOBAL_GPU_CAP, BatchConfig
from nasbench.agents.models import roster_entry
from nasbench.agents.terminus import NasTerminus2
from nasbench.agents.terminus_llm import NasChat
from nasbench.broker.core import BrokerConfig
from nasbench.broker.testing import Harness, toy_spec
from nasbench.gateway.app import NAS_HOOK_EXTRA, NAS_MAX_INFLIGHT
from nasbench.modal_support.names import BROKER_MAX_INPUTS, MAX_GPU_CONTAINERS
from nasbench.roster import MIN_BUDGET_TOKENS
from nasbench.scoring.fairness import (
    Thresholds,
    check_episode,
    llm_calls,
    precompact_metrics,
    terminus_waits,
    unix,
    wait_chains,
)
from tests.test_agents_config import _batch  # pyright: ignore[reportPrivateUsage]
from tests.test_agents_render import (
    D128,
    _config,  # pyright: ignore[reportPrivateUsage]
    _render,  # pyright: ignore[reportPrivateUsage]
    needs_upstream,
    sources,  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
)
from tests.test_agents_terminus_llm import FakeGateway
from tests.test_fairness import inputs, iso, llm, terminus_step, wait_polls
from tests.test_harden_r8 import needs_tmux
from tests.test_precompact_restart import (
    LocalSession,
    Loop,
    _bare_agent,  # pyright: ignore[reportPrivateUsage]
    _send_commands,  # pyright: ignore[reportPrivateUsage]
    gateway,  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
    reply,
    user_text,
)

# --- F4: the restart note ------------------------------------------------------------------------


def test_the_restart_note_is_true_wherever_the_end_is_seen() -> None:
    """F4: the note no longer says the terminal ended "after your last command" (false for an end
    in the middle of a reply); it says the commands not yet sent were not run, which is true at
    a failed send, a pane poll, after the reply's commands and before a turn (none then). The
    harness-note bound follows the new text."""
    assert "after your last command" not in TERMINAL_RESTART_NOTE
    assert (
        "Any commands of your last reply that had not been sent when it ended were not run."
        in TERMINAL_RESTART_NOTE
    )
    for kept in ("a new terminal was started", "Files are kept", "Jobs submitted with nas"):
        assert kept in TERMINAL_RESTART_NOTE
    assert HARNESS_NOTE_TOKENS == math.ceil(
        len(f"{PRECOMPACT_NOTICE}\n\n{TERMINAL_RESTART_NOTE}\n\n".encode()) / 2
    )


# --- RC-7, RC-9, F5: a restart in the notice turn, then the handoff ------------------------------


@needs_tmux
def test_a_restart_in_the_notice_turn_then_the_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """The notice turn's first command ends the terminal: a restart (its second command, and not
    its empty wait, dropped), then the summarization; the handoff starts with the restart note,
    then the notice turn's output. The notice turn's step carries only `commands_not_sent`; the
    handoff step upstream appends carries `nas_notes` (RC-7); `terminal_ended` has tmux's own
    answer (F5)."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    notes = loop.work / "NOTES.md"
    notice_reply = json.dumps(
        {
            "analysis": "a",
            "plan": "p",
            "commands": [
                {"keystrokes": "tmux kill-server\n", "duration": 3.0},
                {"keystrokes": "", "duration": 1.0},
                {"keystrokes": f"echo late > {notes}\n", "duration": 1.0},
            ],
            "task_complete": False,
        }
    )
    gateway.texts = [
        reply("echo one\n"),
        reply("echo two\n"),
        notice_reply,
        "SUMMARY",
        "QUESTIONS",
        "ANSWERS",
        reply("echo after-handoff\n"),
    ]
    gateway.prompt_tokens = [1_000, 40_000, 41_000, 41_100, 900, 42_000, 2_000]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=5)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    assert not notes.exists()  # dropped, never sent
    bodies = [body for _, body in gateway.requests]
    assert len(bodies) == 7
    handoff = user_text(bodies[6])
    assert handoff.startswith(f"{TERMINAL_RESTART_NOTE}\n\n{PRECOMPACT_OUTPUT_LABEL}\n")
    ended, restart = loop.events("terminal_ended", "terminal_restart")
    assert restart["turn"] == 3 and restart["dropped"] == [f"echo late > {notes}\n"]
    assert restart["commands_dropped"] == 1  # the empty wait is no command
    assert ended["where"] in ("pane_poll", "after_commands")
    assert any(m in ended["error"] for m in ("no server running", "error connecting to"))
    (summary,) = loop.events("summarize")
    assert summary["trigger"] == "notice" and summary["notice_turn"] == 3
    steps = loop.steps
    notice_step = next(s for s in steps if (s.extra or {}).get("commands_not_sent"))
    assert notice_step.extra == {"commands_not_sent": [f"echo late > {notes}\n"]}
    handoff_step = next(s for s in steps if s.source == "user" and s.message == handoff)
    assert handoff_step.extra == {"nas_notes": ["terminal_restart"]}
    assert handoff_step.step_id > notice_step.step_id


@needs_tmux
def test_dropped_commands_add_up_across_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """RC-7: a restart inside a reply and another before the next turn: the next user message's
    step keeps every dropped command (the second restart drops none and no longer erases the
    first's); empty waits are not commands."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    agent = loop.agent
    rest = [Command("echo a\n", 1.0), Command("", 5.0), Command("echo b\n", 1.0)]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.shell.exec("tmux kill-server")
            outcome = await agent._terminal_ended(  # pyright: ignore[reportPrivateUsage]
                loop.session, "pane_poll", None, [Command("kill\n", 1.0), *rest], 1
            )
            assert outcome == "restarted"
            await loop.shell.exec("tmux kill-server")
            assert await agent._restart_before_turn()  # pyright: ignore[reportPrivateUsage]
        finally:
            await loop.stop()

    asyncio.run(scenario())
    first, second = loop.events("terminal_restart")
    assert first["dropped"] == ["echo a\n", "echo b\n"] and first["commands_dropped"] == 2
    assert second["where"] == "turn_start" and second["commands_dropped"] == 0
    (ended_before_turn,) = [e for e in loop.events("terminal_ended") if e["where"] == "turn_start"]
    assert any(m in ended_before_turn["error"] for m in ("no server running", "error connecting"))
    assert agent._restart_dropped == ["echo a\n", "echo b\n"]  # pyright: ignore
    from harbor.models.trajectories import Observation, ObservationResult, Step

    agent._trajectory_steps = [  # pyright: ignore[reportPrivateUsage]
        Step(
            step_id=1,
            source="agent",
            message="m",
            observation=Observation(results=[ObservationResult(content="output")]),
        )
    ]
    agent._with_notes("output", agent._take_notes())  # pyright: ignore[reportPrivateUsage]
    step = agent._trajectory_steps[0]  # pyright: ignore[reportPrivateUsage]
    assert step.extra == {
        "nas_notes": ["terminal_restart"],
        "commands_not_sent": ["echo a\n", "echo b\n"],
    }


# --- RC-8: the check after a reply's commands ----------------------------------------------------


@needs_tmux
def test_the_check_after_the_commands_runs_only_without_an_idle_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """RC-8: a reply whose last command finished while a pane poll watched (the poll read the
    shell idle) gets no `has-session` exec after it; one whose last command waits 1 s or less (no
    poll follows) gets one, so does one that ends with an explicit wait (nothing watched the pane
    meanwhile), and an end there is still seen (`after_commands`, with tmux's answer: F5)."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    checks: list[str] = []
    original = loop.shell.exec

    async def exec_(command: str, **kwargs: Any) -> ExecResult:
        if "has-session" in command:
            checks.append(command)
        return await original(command, **kwargs)

    loop.shell.exec = exec_  # type: ignore[method-assign]
    counts: list[int] = []

    async def scenario() -> None:
        await loop.start()
        try:
            await _send_commands(loop, [("sleep 1.3\n", 5.0)])  # polls see it finish
            counts.append(len(checks))
            await _send_commands(loop, [("true\n", 0.5)])  # no poll: checked once
            counts.append(len(checks))
            await _send_commands(loop, [("true\n", 3.0), ("", 0.5)])  # an explicit wait last
            counts.append(len(checks))
            await _send_commands(loop, [("tmux kill-server\n", 0.5)])
        finally:
            await loop.stop()

    asyncio.run(scenario())
    assert counts == [0, 1, 2]
    (ended,) = loop.events("terminal_ended")
    assert ended["where"] == "after_commands" and ended["action"] == "restart"
    assert any(m in ended["error"] for m in ("no server running", "error connecting to"))


# --- F6: the output after a restart before a turn ------------------------------------------------


@needs_tmux
def test_after_a_restart_before_a_turn_the_next_output_is_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """F6: upstream shows only the 40-line screen on a pane's first capture; after a restart
    before a turn the new pane's buffer is the baseline, so the next turn's 120 lines arrive
    whole. A restart inside a reply leaves no baseline: that turn shows the new screen."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    agent = loop.agent

    async def scenario() -> str:
        await loop.start()
        try:
            await loop.shell.exec("tmux kill-server")
            assert await agent._restart_before_turn()  # pyright: ignore[reportPrivateUsage]
            _, output = await _send_commands(loop, [("seq 1001 1120\n", 3.0)])
            return output
        finally:
            await loop.stop()

    output = asyncio.run(scenario())
    assert output.startswith("New Terminal Output:")
    assert "1001" in output and "1120" in output


# --- RC-9: the restart's execs run as the session's user -----------------------------------------


@needs_tmux
def test_the_restart_runs_as_the_sessions_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """RC-9: with a session user (the sandbox's `agent`), every exec of the restart (the start
    command, the history option, the checks) and of the RC-4 history-limit read names it."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    session = LocalSession(
        session_name=loop.agent.name(),
        environment=loop.shell,  # type: ignore[arg-type]
        logging_path=tmp_path / "terminus_2.pane",  # pyright: ignore[reportArgumentType]
        local_asciinema_recording_path=None,
        remote_asciinema_recording_path=None,
        user="agent",
    )
    loop.session = session
    loop.agent._session = session  # pyright: ignore[reportPrivateUsage]
    sent: list[tuple[str, Any]] = []
    original = loop.shell.exec

    async def recording(command: str, **kwargs: Any) -> ExecResult:
        sent.append((command, kwargs.get("user")))
        return await original(command, **kwargs)

    async def scenario() -> None:
        await loop.start()
        try:
            loop.shell.exec = recording  # type: ignore[method-assign]
            loop.agent._pane_history_limit = None  # pyright: ignore[reportPrivateUsage]
            await loop.agent._record_pane_history_limit(session)  # pyright: ignore
            await _send_commands(loop, [("tmux kill-server\n", 0.5)])
        finally:
            loop.shell.exec = original  # type: ignore[method-assign]
            await loop.stop()

    asyncio.run(scenario())
    (restart,) = loop.events("terminal_restart")
    assert restart["where"] == "after_commands"
    tmux_calls = [(c, u) for c, u in sent if c.lstrip().startswith(("tmux", "export"))]
    kinds = {
        "new-session": [u for c, u in tmux_calls if "new-session" in c],
        "history": [u for c, u in tmux_calls if "set-option -g history-limit 10000000" in c],
        "has-session": [u for c, u in tmux_calls if "has-session" in c],
        "pane limit": [u for c, u in sent if "#{history_limit}" in c],
    }
    for kind, users in kinds.items():
        assert users and set(users) == {"agent"}, (kind, users)


# --- RC-9, F9: a context-length error inside the notice turn -------------------------------------


@needs_tmux
def test_a_context_length_error_in_the_notice_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """RC-9: the provider refuses the notice turn's own call with a 400 context-length error
    (the fake gateway's mode, through the real LiteLLM client): upstream's reactive path
    summarizes inside that turn (no second notice), logged `context_length_error` with
    `in_notice_turn`; the loop goes on to the deadline. F9: the checker counts it apart and does
    not flag `summarize_without_notice` (the model had its notice)."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    gateway.texts = [
        reply("echo one\n"),
        reply("echo two\n"),
        "SUMMARY",  # request 3 (the notice turn's call) is the 400
        "QUESTIONS",
        "ANSWERS",
        reply("echo after\n"),
        reply("echo more\n"),
    ]
    gateway.context_errors = {3}
    # (the refused request takes no usage) the summary, questions, answers, then the handoff
    # call well under the trigger, so no new notice follows
    gateway.prompt_tokens = [1_000, 40_000, 30_000, 900, 31_000, 2_000, 2_100]

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.run(stop_turn=5)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    bodies = [body for _, body in gateway.requests]
    assert user_text(bodies[2]).startswith(PRECOMPACT_NOTICE)  # the refused notice-turn call
    assert "hand off your work" in user_text(bodies[3])
    assert not any(PRECOMPACT_NOTICE in user_text(b) for b in bodies[3:])
    notices = loop.events("precompact_notice")
    (summary,) = loop.events("summarize")
    assert len(notices) == 1 and notices[0]["turn"] == 3
    assert summary["trigger"] == "context_length_error" and summary["in_notice_turn"] == 3
    assert summary["outcome"] == "ok"
    events = loop.events()
    counts = precompact_metrics(events)
    assert counts["summaries_without_notice"] == 0
    assert counts["summaries_reactive_in_notice_turn"] == 1
    turns = [e["turn"] for e in loop.events("turn")]
    assert turns[-1] == 5  # the loop went on to the deadline


# --- F8: a floor on a summarization call's room --------------------------------------------------


def test_a_room_under_the_floor_is_no_room(
    tmp_path: Path, gateway: FakeGateway  # noqa: F811
) -> None:
    """F8: a summarization call whose output room is under SUMMARY_MIN_ROOM_TOKENS (4,096) is not
    sent, as one with no room: the gateway's thinking budget on the budget-mode Claude 4.x models
    (at least 1,024, below max_tokens) would take all of it or push max_tokens past the window.
    A cut room above the floor is sent, and on a budget-mode model of the anthropic route the
    budget the gateway pins there is recorded."""
    assert SUMMARY_MIN_ROOM_TOKENS == max(MIN_BUDGET_TOKENS + 1_024, 4_096) == 4_096
    agent = _bare_agent(tmp_path / "o3", gateway, "openai/o3")
    history = [{"role": "user", "content": "x"}]

    def summary_used(prompt: int, output: int) -> None:
        # the summary's text is its whole output (the answers call resends the text: round 9)
        agent._summary_responses = {  # pyright: ignore[reportPrivateUsage]
            "summary": LLMResponse(
                content="s" * (2 * output),
                usage=UsageInfo(prompt_tokens=prompt, completion_tokens=output,
                                cache_tokens=0, cost_usd=0.0)
            )
        }  # fmt: skip

    run = agent._run_subagent  # pyright: ignore[reportPrivateUsage]
    summary_used(170_000, 26_000)  # the answers call's room: about 3,900
    with pytest.raises(ContextLengthExceededError, match="under 4,096"):
        asyncio.run(run("answers", history, [], "s1", "a", "answers", "x"))
    assert gateway.requests == []
    room = agent._summary_rooms["answers"]  # pyright: ignore[reportPrivateUsage]
    assert isinstance(room, int) and 0 < room < 4_096

    haiku45 = _bare_agent(tmp_path / "h45", gateway, "anthropic/claude-haiku-4-5-20251001")
    entry = roster_entry("claude-haiku-4-5-20251001")
    assert entry.effort == "budget"
    haiku45._summary_responses = {  # pyright: ignore[reportPrivateUsage]
        "summary": LLMResponse(
            content="s" * 40_000, usage=UsageInfo(prompt_tokens=170_000, completion_tokens=20_000,
                                                  cache_tokens=0, cost_usd=0.0)
        )
    }  # fmt: skip
    gateway.texts = ["ANSWERS"]
    asyncio.run(
        haiku45._run_subagent("answers", history, [], "s2", "a", "answers", "x")  # pyright: ignore
    )
    room = haiku45._summary_rooms["answers"]  # pyright: ignore[reportPrivateUsage]
    assert isinstance(room, int) and 4_096 <= room < 22_000
    budget = entry.thinking_budget("high")
    expected = budget if budget < room else max(MIN_BUDGET_TOKENS, room - 1)
    assert haiku45._summary_budgets == {"answers": expected}  # pyright: ignore


# --- PCP-4: the harness's own files are not the agent's work ------------------------------------


@needs_tmux
def test_work_files_leave_out_git_and_the_harness_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """PCP-4: `work_files_modified` counts the agent's files under /work, not /work/.git and not
    the harness's own /work/.nas."""
    loop = Loop(tmp_path, monkeypatch, gateway)
    since = time.time() - 1
    for name in (".nas/hook.json", ".git/index", "NOTES.md", "sub/run.log"):
        path = loop.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    found = asyncio.run(loop.agent._work_files_since(since))  # pyright: ignore[reportPrivateUsage]
    assert found is not None
    assert sorted(found["files"]) == sorted(str(loop.work / n) for n in ("NOTES.md", "sub/run.log"))


# --- PCP-5: a wait a restart cut short ----------------------------------------------------------


def test_a_wait_cut_short_by_a_terminal_restart_is_not_an_early_return() -> None:
    """PCP-5: the reply that typed a 180-s `nas wait` came back after 3 s because the agent ended
    its terminal (a `terminal_restart` in between): left out of `wait_early_return` (counted in
    `restart_cut_waits`), the restart has its own flag."""
    early = [llm(100), llm(108), llm(400)] + wait_polls(105.5, 405)
    steps = [terminus_step(107.9, "nas wait --all --timeout 300\n", 180)]
    t = Thresholds()
    calls, chains = llm_calls(early), wait_chains(early)
    assert terminus_waits(calls, chains, steps, None, t)["early_returns"] == 1
    at = unix(iso(106.5))
    assert at is not None
    cut = terminus_waits(calls, chains, steps, None, t, [at])
    assert cut["early_returns"] == 0 and cut["restart_cut_waits"] == 1
    restart = {"t": at, "event": "terminal_restart", "where": "pane_poll", "commands_dropped": 0}
    checked = check_episode(inputs(early, steps=steps, terminus_events=[restart]), t)
    codes = {f["code"] for f in checked["flags"]}
    assert "wait_early_return" not in codes and "terminal_restart" in codes
    assert checked["metrics"]["restart_cut_waits"] == 1


# --- PCP-7: a terminal that ended before a summarization -----------------------------------------


@needs_tmux
def test_a_terminal_that_ended_before_a_summarization_is_restarted_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway  # noqa: F811
) -> None:
    """PCP-7: the questions step shows the terminal's screen; a terminal that ended since the
    last check is restarted first (`where` "summarize"), so the screen is the new terminal's and
    the handoff carries the restart note. Under "end" nothing changes (policy (a))."""
    screens: list[str] = []

    async def summarize(self: Terminus2, chat: Any, instruction: str, session: Any) -> Any:
        screens.append(await session.capture_pane(capture_entire=False))
        return "handoff", None

    monkeypatch.setattr(Terminus2, "_summarize", summarize)
    loop = Loop(tmp_path, monkeypatch, gateway)
    agent = loop.agent

    async def scenario() -> None:
        await loop.start()
        try:
            await loop.shell.exec("tmux kill-server")
            chat = NasChat(agent._llm)  # pyright: ignore[reportPrivateUsage]
            run = agent._summarize  # pyright: ignore[reportPrivateUsage]
            assert await run(chat, "task", loop.session) == ("handoff", None)
        finally:
            await loop.stop()

    asyncio.run(scenario())
    (restart,) = loop.events("terminal_restart")
    assert restart["where"] == "summarize" and restart["commands_dropped"] == 0
    assert screens and screens[0].strip()  # the new terminal's prompt, not an empty capture
    assert agent._restart_note_due  # pyright: ignore[reportPrivateUsage]
    assert [e["event"] for e in loop.events("terminal_restart", "summarize")] == [
        "terminal_restart",
        "summarize",
    ]


# --- TASK.md ------------------------------------------------------------------------------------

TERMINAL_LIST = """- Keep your terminal alive. This one terminal (a tmux session) is how you run every command. Do not run:
  - `exit` or `logout` in the top-level shell (leaving a Python or other program you started is fine);
  - `tmux kill-server`, `tmux kill-session` or anything else that closes this tmux session;
  - `kill -9 -1`, `pkill -u agent`, `killall -u agent` or anything else that kills all of your processes (to stop one script, kill its PID).
  If the terminal ends, the harness starts a new one, but you lose that turn and processes you started may have stopped (killing all your processes also stops detached scripts).
"""  # noqa: E501  (the exact TASK.md wording; <you> is the sandbox's `agent`)


@needs_upstream
@pytest.mark.parametrize("task", ["minparams", "mincap"])
def test_task_md_terminal_list_and_slot_grammar(
    sources: render.Sources, tmp_path: Path, task: str  # noqa: F811
) -> None:
    """The terminal-safety list (added 2026-11-16), verbatim in Practical notes after the
    detached-scripts note,
    with the sandbox's agent user; one slot reads in the singular, more in the plural; the
    compaction sentence is true on every track (F7)."""
    extra: dict[str, Any] = D128 if task == "mincap" else {}

    def config(slots: int) -> BatchConfig:
        return _config(task, **extra).model_copy(update={"slots": slots})

    one = (_render(config(1), tmp_path / "one", sources), "one")
    four = (_render(config(4), tmp_path / "four", sources), "four")
    texts = {
        name: (Path(summary["task_dir"]) / "instruction.md").read_text()
        for summary, name in (one, four)
    }
    for text in texts.values():
        assert TERMINAL_LIST in text and "<you>" not in text
        practical = text[text.index("## Practical notes") :]
        assert practical.index("setsid nohup") < practical.index("Keep your terminal alive")
        assert "may be compacted over these hours (on some harnesses after a notice), so keep" in (
            text
        )
        assert "one turn before, a notice" not in text
    single = texts["one"]
    for phrase in (
        "and 1 H100 GPU slot, which",
        "There is 1 GPU slot.",
        "and 1 GPU slot there are no compute limits",
        "Keep the slot busy",
    ):
        assert phrase in single, phrase
    assert "1 H100 GPU slots" not in single and "1 GPU slots" not in single
    plural = texts["four"]
    for phrase in ("and 4 H100 GPU slots, which", "There are 4 GPU slots.", "Keep the slots busy"):
        assert phrase in plural, phrase


@needs_upstream
@pytest.mark.parametrize("rule", ["welch20v50", "paired_t20"])
def test_the_k_candidate_level_is_stated_once(
    sources: render.Sources, tmp_path: Path, rule: str  # noqa: F811
) -> None:
    """Scoring item 3's rule text no longer repeats item 4's 1 - 0.05/k statement; item 4 keeps
    the rule's quantile for k candidates, so nothing is lost."""
    summary = _render(_config(rule=rule), tmp_path / rule, sources)
    text = (Path(summary["task_dir"]) / "instruction.md").read_text()
    item3 = text[text.index("3. Pass rule") : text.index("4. More candidates")]
    item4 = text[text.index("4. More candidates") : text.index("5. Your score")]
    assert "0.05/k" not in item3 and "With k ranked final candidates" not in text
    assert item4.count("instead of 95%") == 1
    quantile = (
        "t is then the one-sided (1 - 0.05/k) quantile, with the same degrees of freedom"
        if rule == "welch20v50"
        else "1.729 becomes 2.093 for two candidates and 2.294 for three (the one-sided "
        "(1 - 0.05/k) quantile with 19 degrees of freedom)"
    )
    assert f"in the rule of item 3, {quantile})" in item4


def test_rule_files_have_the_rule_and_the_k_paragraph() -> None:
    for path in sorted((render.Sources().shared / "rules").glob("*.md")):
        rule, with_k = render.rule_texts(path)
        assert "With k" not in rule and "0.05/k" in with_k, path.name


def test_the_integration_is_an_agent_facing_change() -> None:
    entry = next(e for e in AGENT_FACING_CHANGES if "(integration for the OpenAI run" in e)
    assert entry.startswith("2026-11-16 (integration for the OpenAI run")
    for phrase in ("Keep your terminal alive", "pkill -u agent", "1 H100 GPU slot", "item 4"):
        assert phrase in entry, phrase
    precompact = next(e for e in AGENT_FACING_CHANGES if "2026-11-16: pre-compaction" in e)
    assert "(on some harnesses after a notice)" in precompact


# --- the GPU cap: 16 H100s at once ---------------------------------------------------------------


def test_the_gpu_cap_is_16_everywhere() -> None:
    """DESIGN D10 (amended 2026-11-16): 16 H100s at once in total, never
    unbounded: the batch cap, gpu_job's max_containers, the broker's default pool; the broker's
    concurrent inputs fit 16 one-slot episodes at the gateway's per-key nas cap."""
    assert GLOBAL_GPU_CAP == MAX_GPU_CONTAINERS == BrokerConfig().capacity == 16
    assert BROKER_MAX_INPUTS >= MAX_GPU_CONTAINERS * (NAS_MAX_INFLIGHT + NAS_HOOK_EXTRA) + 16
    from nasbench import modal_app

    source = inspect.getsource(modal_app)
    assert "max_containers=MAX_GPU_CONTAINERS," in source
    assert "@modal.concurrent(max_inputs=BROKER_MAX_INPUTS)\nclass Broker" in source
    one = BatchConfig.model_validate(_batch(slots=1))
    assert one.concurrency == 16 and one.pool_slots == 16
    assert one.deployed_concurrency({"capacity": 16, "admin_slots": 0}) == 16
    assert one.deployed_concurrency({"capacity": 64, "admin_slots": 0}) == 16  # never above
    assert one.deployed_concurrency({"capacity": 4, "admin_slots": 0}) == 4


def test_sixteen_one_slot_episodes_run_at_once_and_scoring_stays_within_16() -> None:
    """16 one-slot GPU episodes are admitted (a 17th is refused) and their 16 jobs run at once;
    admin slots for scoring cannot be reserved past the pool while they are open, and after
    they close scoring uses at most 16 at once."""
    h = Harness(config=BrokerConfig())
    episodes = [h.episode(slots=1, key=f"cell-{i}")[0] for i in range(16)]
    envelope = h.broker.admin_op(
        "create_episode",
        {
            "task": "minparams",
            "wallclock_sec": 7200,
            "slots": 1,
            "model": "test-model",
            "route": "anthropic",
            "effort": "high",
            "meta": {},
            "idempotency_key": "cell-16",
        },
    )
    assert not envelope["ok"] and envelope["status"] == 409
    spec = toy_spec(d_model=256, name="small")
    for ep in episodes:
        h.agent(ep, "submit", specs=[spec], seeds=[0, 1])
    h.run(30)
    assert len(h.executor.busy_handles()) == 16
    assert h.admin("status")["busy"] == 16
    refused = h.broker.admin_op("set_capacity", {"gpus": 16, "admin_slots": 1})
    assert not refused["ok"] and refused["status"] == 409
    for ep in episodes:
        h.admin("close_episode", episode_id=ep)
    h.admin("set_capacity", gpus=16, admin_slots=16)
    h.admin("submit", specs=[spec], seeds=list(range(1000, 1040)), eval_heldout=True)
    peak = 0
    for _ in range(120):
        h.run(5)
        peak = max(peak, len(h.executor.busy_handles()))
        assert h.admin("status")["busy"] <= 16
    assert peak == 16


def test_capacity_and_mock_settings_unchanged_for_mock_batches() -> None:
    """Mock batches keep their own pool (no GPUs): the cap change does not touch them."""
    mock = BatchConfig.model_validate(_batch(slots=1, executor="mock"))
    assert mock.pool_slots == 16 and mock.deployed_concurrency({"mock_capacity": 64}) == 64
    assert adaptations.OBSERVATION_TOKENS == 15_000
    assert NasTerminus2 is not None
