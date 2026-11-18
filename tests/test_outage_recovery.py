"""One outage rule for every harness (fairness-r3 FR3-1, FR3-2): after a provider outage of L
seconds every harness answers again within L + 60 s, and the void rule counts the time it really
lost. Driven on a virtual clock through the real `nas.next_turn` (native CLIs' resume path), the
real Terminus-2 host backoff and the real `logs.lost_spans` / `void.terminus_lost_spans`."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents.adaptations import HARNESS_USER_AGENTS
from nasbench.agents.continuation import OUTAGE_WAIT_S
from nasbench.agents.terminus import LLM_ERROR_BACKOFF_S
from nasbench.cli import nas
from nasbench.gateway.logs import lost_spans, union_seconds
from nasbench.scoring.void import infra_summary, terminus_lost_spans

T0 = 1_800_000_000.0
DEADLINE = T0 + 4 * 3600
FAIL_S = 0.5  # a provider 5xx answered fast
ANSWER_S = 20.0
UA = {
    "codex": "codex_exec/0.167.1 (Debian 12; x86_64)",
    "gemini-cli": "GeminiCLI/0.68.0/gemini-3.8-flash (linux; x64)",
    "claude-code": "claude-cli/2.1.322 (external, sdk-cli)",
    "terminus-2": "nasbench-terminus/1",
}


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).isoformat()


def llm(t: float, agent: str, ok: bool) -> dict[str, Any]:
    return {
        "ts": iso(t),
        "kind": "llm",
        "status": 200 if ok else 503,
        "latency_s": ANSWER_S if ok else FAIL_S,
        "error": None if ok else "upstream 503",
        "user_agent": UA[agent],
    }


def nas_call(t: float, op: str, latency: float = 0.05, **extra: Any) -> dict[str, Any]:
    path = f"/nas/v1/{op}"
    return {"ts": iso(t), "kind": "nas", "status": 200, "latency_s": latency, "path": path}


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def native(outage_s: float, agent: str, tmp_path: Path) -> tuple[float, list[dict[str, Any]]]:
    """A native CLI in a provider outage: each segment retries with the CLI's own schedule,
    exits with an error, and `nas hook --render-resume --exit-code N` decides the wait."""
    clock = Clock(T0)
    state = tmp_path / f"{agent}.json"
    nas.save_hook_state(state, nas.HookState(T0 - 3600.0, 0, 0))  # a productive session
    cfg = nas.Config("http://127.0.0.1:9", "nbk_x", DEADLINE, Path("/work"))
    records = [llm(T0 - 60.0, agent, True)]
    failed_last: list[bool] = [False]

    def wait_jobs(seconds: float) -> tuple[float, bool, bool]:  # no job finishes meanwhile
        t = clock.t
        while t < clock.t + seconds:
            poll = min(55.0, clock.t + seconds - t)
            records.append({**nas_call(t, "wait", poll), "wait_poll_s": poll})
            t += poll
        clock.t += seconds
        return seconds, False, True

    if agent == "codex":  # a WebSocket attempt, then 5 stream retries (about 6 s in all)
        schedule = [0.0, 6.0, *(0.2 * 2**i for i in range(5))]
        code = 1
    else:  # Gemini CLI 0.68.0: 10 attempts, 5 s doubling to 30 s; exits 144 after an API error
        schedule, delay = [0.0], 5.0
        for _ in range(9):
            schedule.append(delay)
            delay = min(30.0, delay * 2)
        code = 144
    while True:
        clock.t += 3.0  # the CLI starts
        for gap in schedule:
            clock.t += gap
            if clock.t - T0 >= outage_s:
                records.append(llm(clock.t, agent, True))
                return clock.t - T0, records
            records.append(llm(clock.t, agent, False))
            clock.t += FAIL_S
            failed_last[0] = True
        clock.t += 1.0  # the CLI exits; the host runs the resume renderer
        records.append(nas_call(clock.t, "llm_seconds"))
        decision = nas.next_turn(
            cfg,
            prefix=f"{agent} exited (exit code {code}) and was restarted in the same session.",
            may_stop=False,
            state_path=state,
            fetch_info=lambda: None,
            clock=clock,
            sleep=lambda s: None,
            llm_seconds=lambda since: 0.0,
            last_llm_failed=lambda since: failed_last[0],
            wait_jobs=wait_jobs,
            exit_code=code,
        )
        assert decision.outage and decision.idle_streak == 0
        assert "delayed" not in (decision.message or "")
        records.append(nas_call(clock.t, "info"))


def terminus(outage_s: float) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Terminus-2's host loop: one attempt is 3 x 3 tries (4-s tenacity waits inside each
    group of 3), then the host waits LLM_ERROR_BACKOFF_S."""
    t, failures = T0, 0
    records = [llm(T0 - 60.0, "terminus-2", True)]
    events: list[dict[str, Any]] = []
    while True:
        started = t
        for _ in range(3):
            for inner in range(3):
                if t - T0 >= outage_s:
                    records.append(llm(t, "terminus-2", True))
                    call = {"outcome": "ok", "started": t, "latency_s": ANSWER_S}
                    events.append(
                        {"t": t + ANSWER_S, "event": "turn", "outcome": "ok", "calls": [call]}
                    )
                    return t - T0, records, events
                records.append(llm(t, "terminus-2", False))
                t += FAIL_S + (4.0 if inner < 2 else 0.0)
        failures += 1
        error = "litellm.InternalServerError: upstream 503"
        events.append(
            {
                "t": t,
                "event": "llm_error",
                "failures": failures,
                "error": error,
                "started": started,
                "backoff_s": LLM_ERROR_BACKOFF_S,
            }
        )
        t += LLM_ERROR_BACKOFF_S


def claude_code(outage_s: float) -> tuple[float, list[dict[str, Any]]]:
    """CLAUDE_CODE_RETRY_WATCHDOG=1: 5xx retried in the session, min(0.5 * 2^(n-1), 32) s apart
    plus up to 25% jitter (the worst case here)."""
    t, n = T0, 0
    records = [llm(T0 - 60.0, "claude-code", True)]
    while t - T0 < outage_s:
        records.append(llm(t, "claude-code", False))
        n += 1
        t += FAIL_S + min(0.5 * 2 ** (n - 1), 32.0) * 1.25
    records.append(llm(t, "claude-code", True))
    return t - T0, records


def counted(records: list[dict[str, Any]], agent: str, events: Any = None) -> float:
    spans, _ = lost_spans(records, DEADLINE, harness_uas=HARNESS_USER_AGENTS[agent])
    intervals = spans["provider"] + spans["harness"]
    intervals += [(lo, hi) for lo, hi, _ in terminus_lost_spans(events, DEADLINE)]
    return union_seconds(intervals)


@pytest.mark.parametrize("outage_s", [120.0, 300.0, 600.0])
def test_every_harness_recovers_within_a_minute_and_the_loss_is_counted(
    outage_s: float, tmp_path: Path
) -> None:
    """fairness-r3 FR3-2: with the exponential host backoff and the idle backoff after crashes,
    a 300-s outage was answered again at +502 s (Terminus-2) and +480 s (Codex), a 520-s one at
    +994 s and +975 s, while Claude Code recovered at about the outage's end; and the void rule
    counted Codex's 975 s as 490 s (FR3-1). Now every harness recovers within L + 60 s and the
    counted loss is the real one."""
    results: dict[str, tuple[float, float]] = {}
    for agent in ("codex", "gemini-cli"):
        back, records = native(outage_s, agent, tmp_path)
        results[agent] = (back, counted(records, agent))
    back, records, events = terminus(outage_s)
    results["terminus-2"] = (back, counted(records, "terminus-2", events))
    back, records = claude_code(outage_s)
    results["claude-code"] = (back, counted(records, "claude-code"))
    for agent, (back, lost) in results.items():
        assert outage_s <= back <= outage_s + 60.0, (agent, back)
        assert lost >= back - 60.0, (agent, back, lost)
        assert lost <= back + 1.0, (agent, back, lost)


def test_the_outage_wait_is_the_hooks() -> None:
    assert OUTAGE_WAIT_S == nas.OUTAGE_WAIT_S == LLM_ERROR_BACKOFF_S == 30.0
    from nasbench.agents.continuation import NORMAL_EXIT_CODES

    assert NORMAL_EXIT_CODES == nas.NORMAL_EXIT_CODES


def old_codex_records(outage_s: float) -> tuple[float, list[dict[str, Any]]]:
    """A simulation of the old rules (fairness-r3): Codex retries 5
    times 2 s apart and exits; the hook asks `llm_seconds` 0.5 s later, sleeps its idle
    backoff (0, 60, 120, 240, 480 s) as `wait` polls, reads `info`, and restarts it."""
    records, t, k = [llm(T0 - 30.0, "codex", True)], T0, 0
    while True:
        for _ in range(5):
            if t >= T0 + outage_s:
                records.append(llm(t, "codex", True))
                return t - T0, records
            records.append(llm(t, "codex", False))
            t += 2.0
        backoff = 0.0 if k == 0 else float(min(540, 60 * 2 ** (k - 1)))
        k += 1
        records.append(nas_call(t + 0.5, "llm_seconds"))
        w = t + 1.0
        while w < t + 1.0 + backoff:
            poll = min(55.0, t + 1.0 + backoff - w)
            records.append({**nas_call(w, "wait", poll), "wait_poll_s": poll})
            w += poll
        records.append(nas_call(t + 1.0 + backoff, "info"))
        t += 5.0 + backoff


def old_terminus(outage_s: float) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
    """The same outage for Terminus-2 under its old host backoff 30 * 2^(k-1) s."""
    records, events, t, f = [llm(T0 - 30.0, "terminus-2", True)], [], T0, 0
    while True:
        started = t
        for wait in (4.0, 8.0, 0.0):
            if t >= T0 + outage_s:
                records.append(llm(t, "terminus-2", True))
                call = {"outcome": "ok", "started": t, "latency_s": 5.0}
                events.append({"t": t + 5.0, "event": "turn", "outcome": "ok", "calls": [call]})
                return t - T0, records, events
            records.append(llm(t, "terminus-2", False))
            t += 0.3 + wait
        f += 1
        delay = float(min(540, 30 * 2 ** (f - 1)))
        error = "ServiceUnavailableError: upstream 503"
        events.append(
            {
                "t": t,
                "event": "llm_error",
                "failures": f,
                "error": error,
                "started": started,
                "backoff_s": delay,
            }
        )
        t += delay


def export_for(agent: str) -> dict[str, Any]:
    return {
        "episode": {
            "episode_id": "ep-1",
            "started_utc": iso(T0 - 600.0),
            "deadline_utc": iso(T0 - 600.0 + 4 * 3600),
            "close_reason": "deadline",
            "meta": {"agent": agent},
        },
        "gateway": {},
        "stats": {"broker_downtime_s": 0.0, "starved_slot_fraction": 0.0},
    }


def test_a_520_s_outage_counts_the_same_for_codex_and_terminus() -> None:
    """fairness-r3 FR3-1: the harness's own `nas` calls during recovery (the resume hook's
    `llm_seconds`, its backoff waits, `info`) ended Codex's failure run 0.5 s after each exit:
    975 s really lost, 490 s counted, under a 4-h episode's 720-s limit (scored), while the same
    outage voided Terminus-2 (994 s counted). Now a harness LLM run ends only at its next
    answered harness LLM call: both are counted in full and both are voided."""
    back, records = old_codex_records(520.0)
    lost = counted(records, "codex")
    assert back == pytest.approx(975.0, abs=1) and lost == pytest.approx(back, abs=1)
    summary = infra_summary(export_for("codex"), records)
    assert summary["void_reasons"] and summary["lost"]["total_lost_seconds"] > 720
    back, records, events = old_terminus(520.0)
    lost = counted(records, "terminus-2", events)
    assert back == pytest.approx(994.0, abs=1) and lost == pytest.approx(back, abs=1)
    summary = infra_summary(export_for("terminus-2"), records, terminus_events=events)
    assert summary["void_reasons"]


def test_a_native_cli_looping_on_400s_with_resumes_is_voided() -> None:
    """A native CLI whose every call gets an upstream 400 (a request format the provider
    refuses) exits after each, and the resume hook's successful `nas` calls follow within
    seconds: each 400 used to count as its own latency (a refused request the agent moved on
    from). With no answered LLM call of the harness after it, it is a dead model loop counted
    to the deadline, and voided."""
    gemini = "GeminiCLI/0.68.0/gemini-3.8-flash (linux; x64)"
    bad = {"status": 400, "latency_s": 0.4, "error": "invalid argument", "user_agent": gemini}
    records = [
        {
            "ts": iso(T0 - 120.0),
            "kind": "llm",
            "status": 200,
            "latency_s": 9.0,
            "user_agent": gemini,
        }
    ]
    t = T0
    while t < DEADLINE - 600.0:
        for _ in range(3):
            records.append({"ts": iso(t), "kind": "llm", **bad})
            t += 1.0
        records += [nas_call(t + 0.5, "llm_seconds"), nas_call(t + 31.0, "info")]
        t += 34.0
    spans, _ = lost_spans(records, DEADLINE, harness_uas=HARNESS_USER_AGENTS["gemini-cli"])
    assert union_seconds(spans["harness"]) == pytest.approx(DEADLINE - T0, abs=1)
    export = export_for("gemini-cli")
    export["episode"]["deadline_utc"] = iso(DEADLINE)
    assert infra_summary(export, records)["void_reasons"]


def claude_code_529(outage_s: float, mapped: bool) -> tuple[float, list[dict[str, Any]]]:
    """Claude Code in an Anthropic 529 outage. Unmapped (2.1.322's watchdog): 529s retried
    min(0.5 * 2^(n-1), 300) s apart plus up to 25% jitter (worst case), measured live as 2, 2, 3,
    6, 10, 19, 35, 78, 143, 304 s (faults-r4 FR4-3, ep-4c2b32f3c7f5). Mapped (the gateway relays
    Claude Code's 529 as a 503 `api_error`): its 5xx schedule, capped at 32 s. The records keep
    the upstream's 529 either way."""
    cap = 32.0 if mapped else 300.0
    t, n = T0, 0
    records = [llm(T0 - 60.0, "claude-code", True)]
    while t - T0 < outage_s:
        records.append({**llm(t, "claude-code", False), "status": 529, "error": "Overloaded"})
        n += 1
        t += FAIL_S + min(0.5 * 2 ** (n - 1), cap) * 1.25
    records.append(llm(t, "claude-code", True))
    return t - T0, records


@pytest.mark.parametrize("outage_s", [120.0, 300.0, 600.0])
def test_claude_code_recovers_from_a_529_outage_like_the_others(outage_s: float) -> None:
    """faults-r4 FR4-3: Claude Code came back up to ~5 min after a 529 outage ended (its
    capacity retries cap at 300 s), the others within ~30 s. Through the gateway's 529 -> 503
    mapping it uses its 5xx schedule (cap 32 s, 40 s with jitter): back within L + 60 s like the
    rest; unmapped, up to L + 375 s, and the void rule counts the real loss either way."""
    back, records = claude_code_529(outage_s, mapped=True)
    assert outage_s <= back <= outage_s + 60.0
    assert counted(records, "claude-code") == pytest.approx(back, abs=1)
    back, records = claude_code_529(outage_s, mapped=False)
    assert back <= outage_s + 375.0
    assert counted(records, "claude-code") == pytest.approx(back, abs=1)
    starts = [datetime.fromisoformat(r["ts"]).timestamp() for r in records[1:]]
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    if outage_s >= 300.0:  # the retry gaps the mapping removes: past a minute, up to 300 s+
        assert max(gaps) > 60.0
