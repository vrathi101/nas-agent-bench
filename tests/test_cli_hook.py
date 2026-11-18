"""Tests for the hidden `nas hook`: stop decisions, idle backoff, and the shared template."""

import io
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import pytest

from nasbench.cli import nas

T0 = nas.parse_utc("2026-11-12T03:12:00Z")
HOUR = 3600.0


class FakeClock:
    def __init__(self, t: float) -> None:
        self.t = t
        self.slept: list[float] = []

    def time(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def info(
    clock: FakeClock, deadline: float, done: int = 10, final: nas.Json | None = None
) -> nas.Json:
    return {
        "now_utc": iso(clock.t),
        "deadline_utc": iso(deadline),
        "slots": 4,
        "running": 1,
        "dispatched": 1,
        "queued": 3,
        "done": done,
        "failed": 1,
        "gpu_seconds_used": 1800.0,
        "final": final,
    }


def turn(
    tmp_path: Path,
    clock: FakeClock,
    deadline: float | None,
    *,
    live: nas.Json | None = None,
    may_stop: bool = True,
    prefix: str = "",
) -> nas.TurnDecision:
    return nas.next_turn(
        nas.Config("http://127.0.0.1:9", "nbk_test", deadline, Path("/work")),
        prefix=prefix,
        may_stop=may_stop,
        state_path=tmp_path / "state.json",
        fetch_info=lambda: live,
        clock=clock.time,
        sleep=clock.sleep,
    )


def test_render_continuation_matches_the_design_template() -> None:
    status = nas.Status(T0, T0 + 24420, 4, 2, 3, 10, 1, 0.0, None)
    assert nas.render_continuation(now=T0, deadline=T0 + 24420, status=status, new=4) == (
        "[nas harness, automatic message] It is 03:12 UTC. 6h47m remain until the deadline "
        "(09:59 UTC). The episode does not end when you end your turn; it ends only at the "
        "deadline, and no human will reply before then.\n"
        "Status: 2 running, 3 queued (2 of 4 GPU slots idle); 11 jobs finished, 4 since you last "
        "ended your turn. Final spec: none registered.\n"
        "Continue working on the task in /work/TASK.md. To wait for jobs, run `nas wait` instead "
        "of ending your turn."
    )


def test_render_continuation_conditional_lines() -> None:
    status = nas.Status(T0, T0 + 47 * 60, 4, 4, 0, 30, 2, 0.0, None)
    message = nas.render_continuation(
        now=T0,
        deadline=T0 + 47 * 60,
        status=status,
        new=0,
        prefix="Codex exited (exit code 1) and was restarted in the same session.",
        delayed_s=120,
        idle_turns=3,
        workdir=Path("/srv/w"),
    )
    lines = message.split("\n")
    assert lines[0].startswith(
        "[nas harness, automatic message] Codex exited (exit code 1) and was restarted in the "
        "same session. It is 03:12 UTC. 0h47m remain until the deadline (03:59 UTC)."
    )
    assert lines[1].startswith("Status: 4 running, 0 queued (0 of 4 GPU slots idle); 32 jobs")
    assert lines[2].startswith("WARNING: no final spec is registered.")
    assert lines[3].startswith("Continue working on the task in /srv/w/TASK.md.")
    # UX-15 / fairness-r1 F3: the note names the real trigger: little work outside model calls.
    assert lines[4] == (
        "(This message was delayed 120 s because you ended your turn 3 times in a row with under "
        "30 s of work outside model calls in between. Use `nas wait` to wait for jobs.)"
    )


def test_render_continuation_with_final_and_without_status() -> None:
    final = {"params": 9_000_000, "spec_hash": "abcdef0123", "set_utc": iso(T0), "full_runs": 3}
    status = nas.Status(T0, T0 + 600, 4, 0, 0, 1, 0, 0.0, final)
    with_final = nas.render_continuation(now=T0, deadline=T0 + 600, status=status, new=1)
    assert (
        "Final spec: 9,000,000 params, spec abcdef01, registered 03:12 UTC, 3 completed"
        in with_final
    )
    assert "WARNING" not in with_final
    offline = nas.render_continuation(now=T0, deadline=T0 + 600, status=None, new=0)
    assert offline.split("\n")[1] == "Status: not available right now (run `nas info`)."


def test_backoff_schedule() -> None:
    assert [nas.backoff_seconds(k) for k in range(7)] == [0, 60, 120, 240, 480, 540, 540]
    assert nas.backoff_seconds(10_000) == 540


def test_idle_backoff_grows_and_resets(tmp_path: Path) -> None:
    clock = FakeClock(T0)
    deadline = T0 + 5 * HOUR
    first = turn(tmp_path, clock, deadline)
    assert first.message is not None and first.idle_streak == 0 and clock.slept == []
    for k, expected in enumerate([60, 120, 240, 480, 540, 540], start=1):
        clock.t += 5  # the agent ends its turn again 5 s after the last continuation
        decision = turn(tmp_path, clock, deadline)
        assert (decision.idle_streak, clock.slept[-1]) == (k, expected)
        assert decision.message is not None
        assert f"delayed {expected} s because you ended your turn {k + 1} times" in decision.message
    clock.t += 31  # real work in between resets the streak
    calm = turn(tmp_path, clock, deadline)
    assert calm.idle_streak == 0 and len(clock.slept) == 6
    assert calm.message is not None and "delayed" not in calm.message


def agent_turns(
    tmp_path: Path, latency_s: float, stops: int, work_s: float = 5.0
) -> list[nas.TurnDecision]:
    """`stops` stops, each after one model call of `latency_s` and `work_s` of commands; the
    gateway reports the model's seconds since the previous continuation."""
    clock = FakeClock(T0)
    deadline = T0 + 5 * HOUR
    calls: list[tuple[float, float]] = []

    def llm_since(since: float) -> float:
        return sum(min(hi, clock.t) - max(lo, since) for lo, hi in calls if hi > since)

    def no_jobs(seconds: float) -> tuple[float, bool, bool]:
        clock.sleep(seconds)
        return seconds, False, False

    out: list[nas.TurnDecision] = []
    for _ in range(stops):
        calls.append((clock.t, clock.t + latency_s))
        clock.t += latency_s + work_s
        decision = nas.next_turn(
            nas.Config("http://127.0.0.1:9", "nbk_test", deadline, Path("/work")),
            state_path=tmp_path / f"state-{latency_s}.json",
            fetch_info=lambda: None,
            clock=clock.time,
            sleep=clock.sleep,
            llm_seconds=llm_since,
            wait_jobs=no_jobs,
        )
        out.append(decision)
    return out


def test_idle_stops_do_not_depend_on_the_models_latency(tmp_path: Path) -> None:
    """fairness-r1 F3: Llama 4 Maverick (3.1 s per call) slept 699 s of a 900 s episode while
    GLM 5 (103 s per call) slept 0 for the same behaviour. The same stops (5 s of commands after
    each call) now get the same streak and sleeps at 3 s and at 80 s model latency."""
    fast = agent_turns(tmp_path, 3.0, 5)
    slow = agent_turns(tmp_path, 80.0, 5)
    assert [d.idle_streak for d in fast] == [d.idle_streak for d in slow] == [0, 1, 2, 3, 4]
    assert [d.slept_s for d in fast] == [d.slept_s for d in slow] == [0, 60, 120, 240, 480]
    assert all(d.idle_rule == "work" for d in fast[1:])
    busy = agent_turns(tmp_path / "busy", 3.0, 3, work_s=45.0)  # real work between stops
    assert [d.idle_streak for d in busy] == [0, 0, 0]


def test_a_backoff_wakes_when_a_job_finishes_and_resets_the_streak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backoff is a job long-poll: a job finishing 20 s into a 60 s backoff ends it, and the
    next stop starts a new streak (fairness-r1 F3: slots sat idle for up to 9 minutes)."""
    clock = FakeClock(T0)
    deadline = T0 + 5 * HOUR
    posts: list[nas.Json] = []

    def post(cfg: nas.Config, op: str, payload: nas.Json, timeout: float) -> nas.Json:
        posts.append(payload)
        clock.t += 20.0
        return {"finished": [{"job_id": "j-1"}], "pending": ["j-2"]}

    cfg = nas.Config("http://127.0.0.1:9", "nbk_test", deadline, Path("/work"))

    def stop() -> nas.TurnDecision:
        clock.t += 5
        return nas.next_turn(
            cfg,
            state_path=tmp_path / "s.json",
            fetch_info=lambda: None,
            clock=clock.time,
            sleep=clock.sleep,
            llm_seconds=lambda since: 0.0,
        )

    stop()
    monkeypatch.setattr(nas, "_post", post)
    woke = stop()
    assert woke.woke and woke.slept_s == 20.0 and woke.idle_streak == 0
    assert posts == [{"all": False, "timeout": 55}]
    assert woke.message is not None and "delayed 20 s" in woke.message
    monkeypatch.undo()  # no gateway: the next backoff sleeps through
    again = stop()
    assert again.idle_streak == 1  # a new streak, not 2


def replay(
    tmp_path: Path, name: str, work: list[float], *, may_stop: bool, prefix: str = ""
) -> list[nas.TurnDecision]:
    """Stops after `work` seconds of non-LLM time each (plus one 4-s model call), judged by the
    sandbox's work rule as the CLI hook (may_stop) or Terminus-2's renderer."""
    clock = FakeClock(T0)
    deadline = T0 + 5 * HOUR
    calls: list[tuple[float, float]] = []

    def llm_since(since: float) -> float:
        return sum(min(hi, clock.t) - max(lo, since) for lo, hi in calls if hi > since)

    def no_jobs(seconds: float) -> tuple[float, bool, bool]:
        clock.sleep(seconds)
        return seconds, False, False

    out: list[nas.TurnDecision] = []
    for seconds in work:
        calls.append((clock.t, clock.t + 4.0))
        clock.t += 4.0 + seconds
        out.append(
            nas.next_turn(
                nas.Config("http://127.0.0.1:9", "nbk_test", deadline, Path("/work")),
                prefix=prefix,
                may_stop=may_stop,
                state_path=tmp_path / f"{name}.json",
                fetch_info=lambda: None,
                clock=clock.time,
                sleep=clock.sleep,
                llm_seconds=llm_since,
                wait_jobs=no_jobs,
            )
        )
    return out


def test_the_native_hook_and_terminus_judge_the_same_stops_alike(tmp_path: Path) -> None:
    """soak-r3 SOAK-R3-1: Claude Code + Haiku 5.5 (soak-r3 u004, ep-a3b24698c6ac) stopped after
    404.5, 1.8, 401.8, 0.4 and 7.0 s of work outside model calls; the hook backed off the 2nd,
    4th and 5th stops (60, 60, 120 s) while Terminus-2's host judged any typed command active.
    One rule now: the same stops get the same streaks and sleeps on both tracks."""
    work = [404.5, 1.8, 401.8, 0.4, 7.0]
    hook = replay(tmp_path, "hook", work, may_stop=True)
    terminus = replay(tmp_path, "terminus", work, may_stop=False, prefix=nas.TERMINUS_PREFIX)
    for decisions in (hook, terminus):
        assert [d.idle_streak for d in decisions] == [0, 1, 0, 1, 2]
        assert [d.slept_s for d in decisions] == [0, 60, 0, 60, 120]
        assert {d.idle_rule for d in decisions} == {"work"}
    note = "2 times in a row with under 30 s of work outside model calls in between"
    assert note in (terminus[1].message or "") and note in (hook[1].message or "")


def test_a_wait_without_model_calls_is_work_on_every_track(tmp_path: Path) -> None:
    """The reverse case: a 60-s empty-keystroke wait then task_complete on Terminus-2 is active,
    the same as a 60-s `nas wait` then a stop on a CLI (no model call in the 60 s)."""
    hook = replay(tmp_path, "hook", [100.0, 60.0, 60.0], may_stop=True)
    terminus = replay(tmp_path, "t", [100.0, 60.0, 60.0], may_stop=False)
    assert [d.idle_streak for d in hook] == [d.idle_streak for d in terminus] == [0, 0, 0]
    assert [d.slept_s for d in terminus] == [0, 0, 0]


def outage_turn(
    tmp_path: Path,
    clock: FakeClock,
    *,
    exit_code: int | None = None,
    failed: bool | None = None,
    waits: list[float] | None = None,
) -> nas.TurnDecision:
    def jobs(seconds: float) -> tuple[float, bool, bool]:
        (waits if waits is not None else []).append(seconds)
        clock.sleep(seconds)
        return seconds, False, True

    return nas.next_turn(
        nas.Config("http://127.0.0.1:9", "nbk_test", T0 + 5 * HOUR, Path("/work")),
        prefix="Codex exited (exit code 1) and was restarted in the same session.",
        failed_prefix=(
            "Codex exited (exit code 1) after failed model calls and was restarted in the same "
            "session."
        ),
        may_stop=False,
        state_path=tmp_path / "outage.json",
        fetch_info=lambda: None,
        clock=clock.time,
        sleep=clock.sleep,
        llm_seconds=lambda since: 1.0,
        last_llm_failed=lambda since: failed,
        wait_jobs=jobs,
        exit_code=exit_code,
    )


def test_an_error_exit_is_not_an_idle_stop(tmp_path: Path) -> None:
    """fairness-r3 FR3-2: a CLI that exits with an error (Codex after its retries, Gemini CLI's
    144 after an API error) waits a fixed 30 s, keeps its idle streak as it was, and gets no
    backoff note: 'ended your turn K times in a row ...' would be false after a crash."""
    clock = FakeClock(T0)
    waits: list[float] = []
    first = outage_turn(tmp_path, clock, exit_code=0, waits=waits)
    assert (first.idle_streak, first.outage) == (0, False)
    clock.t += 5
    quick = outage_turn(tmp_path, clock, exit_code=0, waits=waits)  # a quick normal exit: idle
    assert (quick.idle_streak, quick.slept_s) == (1, 60.0)
    decisions = []
    for code in (1, 144, 137):
        clock.t += 5
        decisions.append(outage_turn(tmp_path, clock, exit_code=code, failed=False, waits=waits))
    assert [d.idle_streak for d in decisions] == [1, 1, 1]  # neither reset nor grown
    assert [d.slept_s for d in decisions] == [30.0, 30.0, 30.0]
    assert all(d.outage and d.idle_rule == "outage" for d in decisions)
    message = decisions[0].message or ""
    assert "delayed" not in message and "times in a row" not in message
    assert message.startswith(
        "[nas harness, automatic message] Codex exited (exit code 1) and was restarted"
    )
    clock.t += 5
    called = outage_turn(tmp_path, clock, exit_code=0, failed=True, waits=waits)
    assert called.outage and called.slept_s == 30.0 and called.idle_streak == 1
    assert "after failed model calls" in (called.message or "")
    assert "delayed" not in (called.message or "")
    for code in (124, 130, 143):  # not errors: the idle rule applies
        clock.t += 5
        assert not outage_turn(tmp_path, clock, exit_code=code, failed=False).outage


def test_an_in_session_stop_after_a_failed_call_is_not_idle(tmp_path: Path) -> None:
    """The CLI hook's stop right after a failed model call (an API error that ended the turn)
    gets the outage rule too, with the hook's own (empty) prefix."""
    clock = FakeClock(T0)
    cfg = nas.Config("http://127.0.0.1:9", "nbk_test", T0 + 5 * HOUR, Path("/work"))

    def stop(failed: bool) -> nas.TurnDecision:
        clock.t += 5
        return nas.next_turn(
            cfg,
            state_path=tmp_path / "h.json",
            fetch_info=lambda: None,
            clock=clock.time,
            sleep=clock.sleep,
            llm_seconds=lambda since: 0.0,
            last_llm_failed=lambda since: failed,
            failed_prefix=None,
        )

    stop(False)
    assert stop(False).idle_streak == 1
    failed = stop(True)
    assert failed.outage and failed.idle_streak == 1 and failed.slept_s == 30.0
    assert (failed.message or "").startswith("[nas harness, automatic message] It is")


def test_the_hook_reads_the_gateways_last_llm_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One `llm_seconds` call answers both the work rule and the outage rule."""
    asked: list[tuple[str, nas.Json]] = []

    def call(cfg: nas.Config, op: str, payload: nas.Json, **kwargs: object) -> nas.Json:
        asked.append((op, payload))
        return {"llm_seconds": 3.0, "last_llm_failed": True}

    monkeypatch.setattr(nas, "call", call)
    clock = FakeClock(T0)
    nas.save_hook_state(tmp_path / "g.json", nas.HookState(T0 - 100, 2, 0))
    decision = nas.next_turn(
        nas.Config("http://127.0.0.1:9", "nbk_test", T0 + 5 * HOUR, Path("/work")),
        may_stop=False,
        state_path=tmp_path / "g.json",
        fetch_info=lambda: None,
        clock=clock.time,
        sleep=clock.sleep,
        wait_jobs=lambda s: (clock.sleep(s), (s, False, False))[1],
    )
    assert decision.outage and decision.last_llm_failed is True and decision.idle_streak == 2
    assert asked == [("llm_seconds", {"since": T0 - 100})]


@pytest.mark.parametrize(("left", "allowed"), [(121, False), (120, True), (30, True), (-5, True)])
def test_hook_allows_stopping_only_from_t_minus_120(
    tmp_path: Path, left: float, allowed: bool
) -> None:
    clock = FakeClock(T0)
    decision = turn(tmp_path, clock, T0 + left)
    assert (decision.message is None) == allowed


def test_backoff_never_sleeps_past_t_minus_120(tmp_path: Path) -> None:
    deadline = T0 + 1000
    clock = FakeClock(deadline - 160)
    turn(tmp_path, clock, deadline)
    clock.t += 10  # an idle stop 150 s before the deadline: the 60 s backoff is cut to 30 s
    decision = turn(tmp_path, clock, deadline)
    assert clock.slept == [30] and decision.message is None  # slept to T-120, then allowed


def test_renderers_always_produce_a_message(tmp_path: Path) -> None:
    clock = FakeClock(T0)
    decision = turn(tmp_path, clock, T0 + 60, may_stop=False, prefix=nas.TERMINUS_PREFIX)
    assert decision.message is not None
    assert decision.message.startswith(
        "[nas harness, automatic message] task_complete is ignored until the deadline. It is 03:12"
    )


def test_live_status_counts_new_jobs_since_the_last_turn(tmp_path: Path) -> None:
    clock = FakeClock(T0)
    deadline = T0 + 2 * HOUR
    first = turn(tmp_path, clock, deadline, live=info(clock, deadline, done=4))
    assert first.live and first.message is not None
    assert "5 jobs finished, 5 since you last ended your turn" in first.message
    clock.t += 600
    second = turn(tmp_path, clock, deadline, live=info(clock, deadline, done=7))
    assert second.message is not None
    assert "2 running, 3 queued (2 of 4 GPU slots idle); 8 jobs finished, 3 since" in second.message


def test_broker_deadline_wins_over_the_local_one(tmp_path: Path) -> None:
    clock = FakeClock(T0)
    decision = turn(tmp_path, clock, T0 + 5 * HOUR, live=info(clock, T0 + 100))
    assert decision.message is None


def test_missing_local_deadline_uses_the_broker_or_fails(tmp_path: Path) -> None:
    clock = FakeClock(T0)
    decision = turn(tmp_path, clock, None, live=info(clock, T0 + HOUR))
    assert decision.message is not None and "1h00m remain" in decision.message
    with pytest.raises(nas.NasError, match="deadline is unknown"):
        turn(tmp_path, clock, None)


def test_corrupt_state_file_means_no_backoff(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text("{not json")
    clock = FakeClock(T0)
    assert turn(tmp_path, clock, T0 + HOUR).idle_streak == 0


@pytest.mark.parametrize(
    ("fmt", "word"), [("claude", "block"), ("codex", "block"), ("gemini", "deny")]
)
def test_hook_response_per_format(fmt: str, word: str) -> None:
    assert json.loads(nas.hook_response(fmt, "go on")) == {"decision": word, "reason": "go on"}
    assert nas.hook_response(fmt, None) == "{}"


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    deadline: float,
    args: list[str],
    stdin: str = "",
) -> str:
    env = tmp_path / "env"
    env.write_text(
        f"NAS_GATEWAY_URL=http://127.0.0.1:{closed_port()}\nNAS_KEY=nbk_x\n"
        f"NAS_DEADLINE_UTC={iso(deadline)}\n"
    )
    monkeypatch.setenv("NAS_ENV_FILE", str(env))
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    files = ["--state-file", str(tmp_path / "s.json"), "--log-file", str(tmp_path / "log.jsonl")]
    assert nas.main(["hook", *args, *files]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ("fmt", "word"), [("claude", "block"), ("codex", "block"), ("gemini", "deny")]
)
def test_hook_command_blocks_with_each_cli_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fmt: str,
    word: str,
) -> None:
    stdin = json.dumps({"hook_event_name": "Stop", "stop_hook_active": True})
    out = run_hook(tmp_path, monkeypatch, capsys, nas.time.time() + HOUR, ["--format", fmt], stdin)
    response = json.loads(out)
    assert response["decision"] == word
    assert response["reason"].startswith("[nas harness, automatic message] It is ")
    assert "Status: not available right now" in response["reason"]  # the gateway is down
    (record,) = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert record["decision"] == "continue" and record["format"] == fmt
    assert record["event"] == "Stop" and record["stop_hook_active"] is True and not record["live"]


def test_hook_command_allows_near_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run_hook(tmp_path, monkeypatch, capsys, nas.time.time() + 60, ["--format", "claude"])
    assert json.loads(out) == {}


def test_render_resume_and_terminus_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    deadline = nas.time.time() + HOUR
    resume = ["--render-resume", "--agent", "Gemini CLI", "--reason", "exit code 130"]
    out = run_hook(tmp_path, monkeypatch, capsys, deadline, resume)
    assert out.startswith(
        "[nas harness, automatic message] Gemini CLI exited (exit code 130) and was restarted in "
        "the same session. It is "
    )
    (tmp_path / "s.json").unlink()  # no backoff from the call above
    out = run_hook(tmp_path, monkeypatch, capsys, deadline, ["--render-terminus"])
    assert out.startswith(
        "[nas harness, automatic message] task_complete is ignored until the deadline. It is "
    )


def test_render_resume_logs_the_exit_and_old_terminus_flags_are_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--exit-code` reaches the hook log with the outage rule (gateway down: the exit decides);
    `--idle/--active` (Terminus-2 hosts before SOAK-R3-1) are accepted and ignored."""
    deadline = nas.time.time() + HOUR
    sleeps: list[float] = []

    def backoff(cfg: nas.Config, seconds: float, **kwargs: object) -> tuple[float, bool, bool]:
        sleeps.append(seconds)
        return seconds, False, False

    monkeypatch.setattr(nas, "backoff_wait", backoff)
    resume = ["--render-resume", "--agent", "Codex", "--reason", "exit code 1", "--exit-code", "1"]
    out = run_hook(tmp_path, monkeypatch, capsys, deadline, resume)
    assert out.startswith("[nas harness, automatic message] Codex exited (exit code 1) and was")
    assert "delayed" not in out
    (record,) = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert record["mode"] == "resume" and record["exit_code"] == 1
    assert record["outage"] is True and record["idle_rule"] == "outage"
    assert sleeps == [nas.OUTAGE_WAIT_S]
    agents: list[str | None] = []

    def urlopen(request: nas.urllib.request.Request, timeout: float) -> object:
        agents.append(request.get_header("User-agent"))
        raise OSError("down")

    monkeypatch.setattr(nas.urllib.request, "urlopen", urlopen)
    for flag in ("--idle", "--active"):
        out = run_hook(tmp_path, monkeypatch, capsys, deadline, ["--render-terminus", flag])
        assert out.startswith("[nas harness, automatic message] task_complete is ignored")
    assert agents and set(agents) == {nas.HOOK_USER_AGENT}  # the hook's own calls, by name
    assert nas.CLIENT["user_agent"] == nas.CLI_USER_AGENT


def test_a_refused_backoff_wait_is_retried_within_the_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """faults-r5 FR5-9: a backoff wait refused with 429 (the episode's in-flight cap or rate
    limit, shared with agent scripts) slept out the rest of the backoff, blind to jobs
    finishing. It is now tried again BACKOFF_REFUSED_RETRY_S later, within the backoff."""
    clock = FakeClock(T0)
    answers: list[Exception | nas.Json] = [
        nas._Transient("HTTP 429: too many concurrent nas calls", "too many"),  # pyright: ignore
        nas._Transient("HTTP 429: rate limit exceeded", "rate limit"),  # pyright: ignore
        {"finished": [{"job_id": "j-1"}], "pending": []},
    ]

    def post(cfg: nas.Config, op: str, payload: nas.Json, timeout: float) -> nas.Json:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        clock.t += 7.0
        return answer

    monkeypatch.setattr(nas, "_post", post)
    cfg = nas.Config("http://127.0.0.1:9", "nbk_test", T0 + HOUR, Path("/work"))
    waited, woke, busy = nas.backoff_wait(cfg, 120.0, clock=clock.time, sleep=clock.sleep)
    assert woke and busy and waited == 2 * nas.BACKOFF_REFUSED_RETRY_S + 7.0
    assert clock.slept == [nas.BACKOFF_REFUSED_RETRY_S] * 2

    # a gateway that fails otherwise (here: unreachable) still sleeps out the rest
    def unreachable(cfg: nas.Config, op: str, payload: nas.Json, timeout: float) -> nas.Json:
        raise nas._Transient("connection refused")  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(nas, "_post", unreachable)
    clock.slept.clear()
    waited, woke, _ = nas.backoff_wait(cfg, 60.0, clock=clock.time, sleep=clock.sleep)
    assert not woke and clock.slept == [60.0]
