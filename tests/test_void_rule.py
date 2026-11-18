"""DESIGN section 10's void rule made mechanical: time lost to failed calls by fault (gateway
summary), the void reasons of an export, and the report refusing flagged, unvoided episodes
(notes/pilot_gpu.md 5.1 and 9.3.4)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from nasbench.gateway.logs import call_fault, lost_spans, lost_time, summarize, union_seconds
from nasbench.scoring.report import UnvoidedInfraError, batch_voids, load_rows
from nasbench.scoring.void import infra_summary, lost_limit_s, terminus_lost_spans

T0 = datetime(2026, 11, 13, 6, 0, tzinfo=UTC)
DEADLINE = (T0 + timedelta(hours=4)).timestamp()


def rec(at_s: float, latency_s: float, status: int = 200, **extra: Any) -> dict[str, Any]:
    ts = (T0 + timedelta(seconds=at_s)).isoformat(timespec="milliseconds")
    return {"ts": ts, "kind": "llm", "status": status, "latency_s": latency_s, **extra}


def test_call_fault_classification() -> None:
    assert call_fault(rec(0, 316, stop_reason="error")) == "provider"  # Hydrogen's 502 via OR
    assert call_fault(rec(0, 17, 504, error="upstream timed out")) == "provider"
    assert call_fault(rec(0, 1, 529, error="Overloaded")) == "provider"
    assert call_fault(rec(0, 5, 429, error="rate limited")) == "provider"
    assert call_fault(rec(0, 9, error="upstream stream broke (ReadError)")) == "provider"
    assert call_fault(rec(0, 60.2, error="client disconnected")) == "harness"  # Gemini CLI 60 s
    assert call_fault(rec(0, 3, 400, error="Assistant message must have content")) == "harness"
    assert call_fault(rec(0, 0.1, 503, error="the gemini route is not configured")) == "harness"
    assert call_fault(rec(0, 0, 429, error="too many concurrent model calls")) is None
    assert call_fault(rec(0, 0, 400, violation="model: not allowed")) is None
    assert call_fault(rec(0, 8, stop_reason="STOP")) is None
    assert call_fault(rec(0, 9, stop_reason="MALFORMED_FUNCTION_CALL")) is None  # the model's
    assert call_fault(rec(0, 30, 503, kind="nas", error="broker unavailable")) == "harness"
    assert call_fault(rec(0, 0.1, 404, kind="nas", error="no such job")) is None
    # Hardening round 1: the gateway's refusal of a request's own format is nobody's fault
    # (SEC-R1-4), its own bug is the harness's, and a response complete before its connection
    # broke did not fail (F1).
    assert call_fault(rec(0, 0, 400, error="invalid JSON body", refusal="bad_json")) is None
    assert call_fault(rec(0, 0, 413, error="too many JSON values", refusal="json_size")) is None
    assert call_fault(rec(0, 0, 400, error="malformed compressed body", refusal="encoding")) is None
    assert (
        call_fault(rec(0, 0, 500, error="internal gateway error", refusal="internal")) == "harness"
    )
    broke = "upstream stream broke (ReadError) after the response completed"
    assert call_fault(rec(0, 9, error=broke)) is None


def test_lost_time_unions_spans_and_ignores_the_deadline_close() -> None:
    records = [
        rec(100, 316, stop_reason="error"),
        rec(200, 300, 502, error="upstream unreachable"),  # overlaps: one run 100..500
        rec(500, 10),  # the next success starts as the run's last call ends
        rec(1000, 66, error="client disconnected"),
        rec(1066, 9),
        rec(DEADLINE - T0.timestamp() - 5, 50, error="client disconnected"),  # the close
        rec(DEADLINE - T0.timestamp() - 100, 400, 504, error="upstream timed out"),  # cut at T
        rec(2000, 12),
    ]
    lost = lost_time(records, DEADLINE)
    assert lost == {
        "provider_error_seconds": 500.0,  # 400 s + the last 100 s before the deadline
        "harness_error_seconds": 66.0,
        "provider_error_calls": 3,
        "harness_error_calls": 1,
    }
    assert summarize(records, DEADLINE)["provider_error_seconds"] == 500.0
    assert lost_time(records)["harness_error_seconds"] == 116.0  # no deadline known: counted


def test_lost_time_counts_the_backoff_between_fast_failures() -> None:
    """notes/roster_mock/west.md H1: 429s fail in 0.1-0.6 s, and the time lost is the client's
    retry backoff between them (Muse Glimmer 30B: 25 429s, 5.1 s of call time, 109 s of wall
    time). A run of failures counts from its first failure to the next call that did not fail."""
    overloaded = {"error": "temporarily rate-limited upstream"}
    records = [
        rec(0, 20),
        rec(30, 0.3, 429, **overloaded),
        rec(34.3, 0.2, 429, **overloaded),  # tenacity: 4 s, 8 s
        rec(42.5, 0.4, 429, **overloaded),
        rec(72.9, 0.3, 429, **overloaded),  # Terminus' own 30 s backoff
        rec(77.2, 0.2, 429, **overloaded),
        rec(85.4, 15),  # answered: the run ends here, 55.4 s after it began
        rec(200, 0.5, 503, kind="nas", error="broker unavailable"),
        rec(205, 0.4, 503, kind="nas", error="broker unavailable"),
        # A successful LLM call after the last `nas` failure caps that run's tail (the agent was
        # not stuck on it; amended 2026-11-14): the run counts 200..206, not 200..210.
        rec(206, 3),
        rec(210, 0.1, kind="nas"),
        rec(300, 1, 400, error="Invalid signature in thinking block"),  # a harness 400: 1 s
        rec(301.5, 0.5, 429, **overloaded),  # ... then a provider 429: its own run
        rec(306, 12),
    ]
    lost = lost_time(records, DEADLINE)
    assert lost["provider_error_seconds"] == round(55.4 + (306 - 301.5), 1)
    assert lost["harness_error_seconds"] == round(6 + 1, 1)
    assert lost["provider_error_calls"] == 6 and lost["harness_error_calls"] == 3
    # Failures until the end: counted to the deadline, never past it.
    tail = [rec(0, 5), rec(DEADLINE - T0.timestamp() - 40, 0.2, 429, **overloaded)]
    assert lost_time(tail, DEADLINE)["provider_error_seconds"] == 40.0
    assert lost_time(tail)["provider_error_seconds"] == 0.2  # no deadline: its own span


def test_agent_caused_4xx_cost_their_own_latency_only() -> None:
    """security-r1 SEC-R1-4: a helper script's malformed calls at the start of two 9-minute
    `nas wait` gaps counted as harness failures to the next LLM call, 1138 s in a 4-h episode
    (void limit 720 s). Now a gateway refusal of the request's format is not a fault at all, and
    an upstream 4xx counts its own latency only."""
    llm_every_30 = [rec(30.0 * k, 4.0) for k in range(480)]  # 4 h of main-loop calls
    gaps = [(3600.0, 4140.0), (9000.0, 9540.0)]
    main = [r for r in llm_every_30 if not any(lo <= _at(r) < hi for lo, hi in gaps)]
    polls = [
        rec(lo + 55.5 * i, 55.0, kind="nas", path="/nas/v1/wait", wait_poll_s=55.0)
        for lo, _ in gaps
        for i in range(9)
    ]
    bad_json = [
        rec(lo + 1, 0.05, 400, error="invalid JSON body (Expecting value)", refusal="bad_json")
        for lo, _ in gaps
    ]
    lost = lost_time(main + polls + bad_json, DEADLINE)
    assert lost["harness_error_seconds"] == 0.0 and lost["harness_error_calls"] == 0
    upstream = [rec(lo + 1, 0.8, 400, error="unknown parameter: foo") for lo, _ in gaps]
    lost = lost_time(main + polls + upstream, DEADLINE)
    assert lost["harness_error_seconds"] == 1.6 and lost["harness_error_calls"] == 2
    ex = export(harness_error_seconds=0.0)
    assert infra_summary(ex, main + polls + upstream)["void_reasons"] == []
    # A helper script's malformed call followed only by `nas wait` successes (the agent waits
    # on its jobs, no LLM call for 9 min): still its own latency (fairness-r2 FR2-1).
    bad = "temperature: Input should be a valid number"
    cc = ("claude-cli/",)
    script = [
        rec(0, 3, user_agent="claude-cli/2.1.322"),
        rec(100, 1.2, 400, error=bad, user_agent="python-httpx/0.28.1"),
    ]
    script += [
        rec(102 + 55.5 * i, 55.0, kind="nas", path="/nas/v1/wait", wait_poll_s=55.0)
        for i in range(10)
    ]
    assert lost_time(script, DEADLINE, harness_uas=cc)["harness_error_seconds"] == 1.2
    # The same 400 from the harness client with no answered harness LLM call after it is a dead
    # model loop, whatever `nas` calls follow (fairness-r3 FR3-1).
    harness = [
        {**r, "user_agent": "claude-cli/2.1.322"} if r["kind"] == "llm" else r for r in script
    ]
    dead = lost_time(harness, DEADLINE, harness_uas=cc)["harness_error_seconds"]
    assert dead == DEADLINE - T0.timestamp() - 100


def test_a_400_storm_with_no_success_after_extends_to_the_deadline() -> None:
    """fairness-r2 FR2-1 (roster-mock-rerun u004): a harness's history-format 400s with no
    successful call of any kind after them are a dead loop, not an agent script's refused
    request: the run extends to the next success or the deadline (it cost 2 s)."""
    bad = "invalid message provided at index 3: must have non-empty content or tool calls"
    storm = [rec(0, 11), rec(15, 1.6)]
    storm += [rec(20 + 4.3 * i, 0.2, 400, error=bad) for i in range(9)]  # tenacity triples
    storm += [rec(108 + 4.3 * i, 0.2, 400, error=bad) for i in range(9)]  # after 30 s + ...
    deadline = T0.timestamp() + 900
    lost = lost_time(storm, deadline)
    assert lost["harness_error_seconds"] == 880.0 and lost["harness_error_calls"] == 18
    # The same 400s with the agent still working (a success within 11 min) stay bounded.
    working = storm + [rec(600, 3)]
    assert lost_time(working, deadline)["harness_error_seconds"] == round(18 * 0.2, 1)


def test_a_terminus_host_loop_400_storm_voids() -> None:
    """fairness-r2 FR2-1: Terminus-2 retries a 400 three times in Harbor's tenacity, three
    times again in upstream's _query_llm, then backs off 30, 60, 120 s ... until the deadline.
    The host log (`nas/terminus.jsonl`) knows these are the harness's calls; the span runs
    from the first failed call to the deadline, and the episode is voided."""
    t0 = T0.timestamp()
    deadline = t0 + 3600.0
    error = "litellm.BadRequestError: OpenrouterException - Provider returned error 400"
    events: list[dict[str, Any]] = [
        {"t": t0 + 40.0, "event": "turn", "turn": 1, "outcome": "ok", "calls": []},
    ]
    attempt_start, failures = t0 + 100.0, 0
    while True:
        failures += 1
        end = attempt_start + 9 * 0.3 + 6 * 4.0
        backoff = min(540.0, 30.0 * 2 ** (failures - 1))
        events.append(
            {
                "t": end,
                "event": "llm_error",
                "failures": failures,
                "error": error,
                "started": attempt_start,
                "backoff_s": backoff,
            }
        )
        if deadline - end - backoff <= 0:
            break
        attempt_start = end + backoff
    events.append({"t": end, "event": "turn", "turn": 2, "outcome": "deadline", "calls": []})
    ex = export()
    ex["episode"]["deadline_utc"] = datetime.fromtimestamp(deadline, UTC).isoformat()
    ex["episode"]["closed_utc"] = ex["episode"]["deadline_utc"]
    records = [rec(0, 3), rec(40, 2)]  # the gateway log alone: nothing failed it could see
    infra = infra_summary(ex, records, terminus_events=events)
    assert infra["lost"]["terminus_error_seconds"] == 3500.0
    assert infra["lost"]["harness_error_seconds"] == 3500.0
    assert infra["void_reasons"] and "Terminus-2 host loop 3500 s" in infra["void_reasons"][0]
    # Old logs (no `started`): the first attempt's start is estimated from its calls.
    calls = [{"outcome": "error", "latency_s": 0.3}] * 9
    old = [{k: v for k, v in e.items() if k not in ("started", "backoff_s")} for e in events]
    old[-1] = {**old[-1], "calls": calls}
    est = terminus_lost_spans(old, deadline)
    assert abs(est[0][0] - (t0 + 100.0)) < 0.01 and est[-1][1] == deadline
    # A turn that recovers counts to the start of its answered call, by fault.
    recovered = [
        events[0],
        {
            "t": t0 + 130.0,
            "event": "llm_error",
            "failures": 1,
            "error": "litellm.RateLimitError: 429",
            "started": t0 + 100.0,
        },
        {
            "t": t0 + 170.0,
            "event": "turn",
            "turn": 2,
            "outcome": "ok",
            "calls": [{"outcome": "ok", "started": t0 + 160.0, "latency_s": 10.0}],
        },
    ]
    assert terminus_lost_spans(recovered, deadline) == [(t0 + 100.0, t0 + 160.0, "provider")]


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_the_u004_fixture_is_voided_by_the_void_check() -> None:
    """fairness-r2 FR2-1, the kept files of ep-762e41c1713a: under the round-1 rule it was 'lost
    2+9 s ... ok'; now both the gateway rule (no success after the 400s) and the host log give
    about 880 s of harness time, and the episode is void."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "void_check", Path(__file__).resolve().parents[1] / "scripts" / "void_check.py"
    )
    assert spec is not None and spec.loader is not None
    void_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(void_check)
    ((episode_id, _, infra),) = void_check.local_summaries(FIXTURES / "roster-mock-rerun")
    assert episode_id == "ep-762e41c1713a"
    lost = infra["lost"]
    assert 870 <= lost["harness_error_seconds"] <= 885
    assert 870 <= lost["terminus_error_seconds"] <= 885
    assert infra["void_reasons"] and infra["void_reasons"][0].startswith("88")


def test_a_trailing_script_failure_stops_at_the_next_successful_call_of_any_kind() -> None:
    """An agent script's provider 5xx followed only by successful `nas` calls is not lost to the
    deadline (security-r1 SEC-R1-4); the harness client's own 5xx counts until its next answered
    LLM call, whatever `nas` calls come between (fairness-r3 FR3-1); a dead CLI with no activity
    at all is lost to the deadline."""
    ua = ("codex_exec/",)
    script, codex = "python-requests/2.32", "codex_exec/0.167.1"
    nas = rec(160, 0.2, kind="nas", user_agent="nas-cli/1")
    tail = [rec(0, 5, user_agent=codex), rec(100, 2, 503, error="overloaded", user_agent=script)]
    tail += [nas, rec(400, 5, user_agent=codex)]
    assert lost_time(tail, DEADLINE, harness_uas=ua)["provider_error_seconds"] == 60.0
    own = [rec(0, 5, user_agent=codex), rec(100, 2, 503, error="overloaded", user_agent=codex)]
    own += [nas, rec(400, 5, user_agent=codex)]
    assert lost_time(own, DEADLINE, harness_uas=ua)["provider_error_seconds"] == 300.0
    dead = [rec(0, 5), rec(100, 2, 503, error="overloaded")]
    assert lost_time(dead, DEADLINE)["provider_error_seconds"] == DEADLINE - T0.timestamp() - 100


def _at(record: dict[str, Any]) -> float:
    return datetime.fromisoformat(record["ts"]).timestamp() - T0.timestamp()


def test_a_wait_cut_by_a_broker_crash_costs_its_overdue_time_only() -> None:
    """faults-r1 F4, batch faults-r1-b1 (broker SIGKILLed at 01:00:18): a `nas wait` long-poll
    from 00:59:24 hung in the gateway until its 120 s timeout (504) while the CLI gave up at
    poll + 30 = 85 s; Claude Code's poll from 00:59:42 was abandoned at 85 s too but logged 200
    at 107.8 s. Each lost the time from when its poll would have returned to when the client
    stopped waiting: about 30 s, not 120 s (the episode was voided on 120 s)."""
    base = datetime(2026, 11, 14, 0, 59, 24, 2000, tzinfo=UTC).timestamp() - T0.timestamp()
    terminus = [
        rec(base - 50, 3.0),
        rec(base, 120.0449, 504, kind="nas", path="/nas/v1/wait", error="broker timed out"),
        rec(base + 86.98, 3.35),  # the agent's next call: an LLM call at 01:00:50.98
        rec(base + 90.62, 0.08, kind="nas", path="/nas/v1/info"),
    ]
    deadline = base + 900 + T0.timestamp()
    lost = lost_time(terminus, deadline)
    assert lost["harness_error_seconds"] == 30.0 and lost["harness_error_calls"] == 1
    claude = [
        rec(base + 18.004, 107.7709, kind="nas", path="/nas/v1/wait"),  # 200, but abandoned
        rec(base + 103.343, 0.1, kind="nas", path="/nas/v1/jobs"),  # next call, 01:01:07.35
    ]
    assert lost_time(claude, deadline)["harness_error_seconds"] == 30.0
    # With the logged poll time and the gateway's own timeout (poll + 10 s), a broker crash
    # costs at most 10 s per poll, and the CLI re-polls at once.
    fixed = [
        rec(0, 45.0, 504, kind="nas", path="/nas/v1/wait", wait_poll_s=35.0),
        rec(45.2, 30.0, kind="nas", path="/nas/v1/wait", wait_poll_s=30.0),
    ]
    assert lost_time(fixed, DEADLINE)["harness_error_seconds"] == 10.0
    # A wait that answered in time is no failure; nor is one the broker refused at once (that
    # is an ordinary run of `nas` failures).
    assert lost_time([rec(0, 55.0, kind="nas", path="/nas/v1/wait")])["harness_error_calls"] == 0


def export(**changes: Any) -> dict[str, Any]:
    episode = {
        "episode_id": "ep-1",
        "started_utc": T0.isoformat().replace("+00:00", "Z"),
        "deadline_utc": datetime.fromtimestamp(DEADLINE, UTC).isoformat().replace("+00:00", "Z"),
        "close_reason": "deadline",
    }
    gateway = {"provider_error_seconds": 0.0, "harness_error_seconds": 0.0}
    stats: dict[str, Any] = {"broker_downtime_s": 0.0, "starved_slot_fraction": 0.0}
    for key, value in changes.items():
        for block in (episode, gateway, stats):
            if key in block:
                block[key] = value
    return {"episode": episode, "gateway": gateway, "stats": stats}


def test_void_reasons() -> None:
    assert lost_limit_s(4 * 3600) == 720.0 and lost_limit_s(10 * 3600) == 900.0
    assert lost_limit_s(1200) == 60.0  # a 20-min pilot: 5% is one minute
    assert infra_summary(export())["void_reasons"] == []
    harness = infra_summary(export(harness_error_seconds=500.0, provider_error_seconds=300.0))
    assert harness["void_reasons"] == [
        "800 s lost to failed calls (provider 300 s, harness 500 s) > 720 s "
        "(15 min or 5% of wall time)"
    ]
    assert infra_summary(export(provider_error_seconds=700.0))["void_reasons"] == []
    assert infra_summary(export(broker_downtime_s=1000.0))["void_reasons"] == [
        "broker down 1000 s > 720 s"
    ]
    assert infra_summary(export(starved_slot_fraction=0.08))["void_reasons"] == [
        "starved slots 8.0% > 5%"
    ]
    assert infra_summary(export(close_reason="error"))["void_reasons"] == ["closed early (error)"]
    late = export(close_reason="closed by admin")  # the reaper, after the deadline: not early
    late["episode"]["closed_utc"] = late["episode"]["deadline_utc"]
    assert infra_summary(late)["void_reasons"] == []
    # A host clock 90 s ahead closes the episode "at the deadline" 90 s early (faults-r1).
    skewed = export()
    skewed["episode"]["closed_utc"] = datetime.fromtimestamp(DEADLINE - 90, UTC).isoformat()
    assert infra_summary(skewed)["void_reasons"] == [
        "closed 90 s before its deadline as 'deadline' (the Harbor host's clock ahead of the "
        "broker's?)"
    ]
    on_time = export()
    on_time["episode"]["closed_utc"] = datetime.fromtimestamp(DEADLINE - 8, UTC).isoformat()
    assert infra_summary(on_time)["void_reasons"] == []  # within the grace
    # fairness-r3 FR3-3: the grace is the host clock's tolerance (5 s + 5 s), not 60 s, and the
    # seconds a "deadline" close cut off count as harness lost time
    assert infra_summary(on_time)["lost"]["early_close_seconds"] == 8.0
    thirty = export()
    thirty["episode"]["closed_utc"] = datetime.fromtimestamp(DEADLINE - 30, UTC).isoformat()
    assert infra_summary(thirty)["void_reasons"][0].startswith("closed 30 s before its deadline")
    pilot = export()  # a 20-min pilot (limit 60 s): grace min(10, 30) s
    pilot["episode"]["started_utc"] = datetime.fromtimestamp(DEADLINE - 1200, UTC).isoformat()
    pilot["episode"]["closed_utc"] = datetime.fromtimestamp(DEADLINE - 50, UTC).isoformat()
    assert infra_summary(pilot)["void_reasons"]
    from nasbench.agents.matrix import MAX_CLOCK_SKEW_S
    from nasbench.scoring.void import HOST_CLOCK_TOLERANCE_S, early_close_grace_s

    assert HOST_CLOCK_TOLERANCE_S == MAX_CLOCK_SKEW_S
    assert early_close_grace_s(720.0) == 10.0 and early_close_grace_s(12.0) == 6.0
    old = export()
    del old["gateway"]
    assert infra_summary(old)["lost"] is None  # a broker that predates the summary fields
    failed = [rec(10, 800, 502, error="upstream unreachable"), rec(810, 30)]
    fallback = infra_summary(old, failed)
    assert fallback["lost"]["provider_error_seconds"] == 800.0 and fallback["void_reasons"]


def test_report_refuses_flagged_unvoided_episodes(tmp_path: Path) -> None:
    base = {"batch": "b1", "pilot": False, "status": "no_final", "unit": None, "trial": "t"}
    rows = [
        dict(base, episode_id="ep-ok", infra={"void_reasons": []}),
        dict(base, episode_id="ep-bad", infra={"void_reasons": ["closed early (error)"]}),
    ]
    path = tmp_path / "b1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(UnvoidedInfraError, match="ep-bad: closed early"):
        load_rows([path])
    kept = load_rows([path], keep_flagged=True)
    assert len(kept.rows) == 2 and any("kept despite the void rule ep-bad" in n for n in kept.notes)
    runs = tmp_path / "runs"
    (runs / "b1").mkdir(parents=True)
    (runs / "b1" / "VOID.json").write_text(json.dumps({"ep-bad": "sandbox lost"}))
    void = batch_voids([path], runs)
    assert void == {"ep-bad": "sandbox lost"}
    assert [r["episode_id"] for r in load_rows([path], void).rows] == ["ep-ok"]


def test_void_check_script_writes_flagged_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util

    from nasbench.broker.testing import Harness
    from nasbench.scoring.admin import InProcessAdmin

    spec = importlib.util.spec_from_file_location(
        "void_check", Path(__file__).resolve().parents[1] / "scripts" / "void_check.py"
    )
    assert spec is not None and spec.loader is not None
    void_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(void_check)
    h = Harness()
    lost, _ = h.episode(slots=1, meta={"batch": "b1", "trial": "b1-u000-a1"}, key="k0")
    fine, _ = h.episode(slots=1, meta={"batch": "b1", "trial": "b1-u001-a1"}, key="k1")
    h.episode(slots=1, meta={"batch": "other", "trial": "other-u000-a1"}, key="k2")
    h.admin("close_episode", episode_id=lost, reason="error")  # the sandbox died at once
    h.run(7300)
    h.admin("close_episode", episode_id=fine, reason="deadline")

    def connect(target: str) -> InProcessAdmin:
        return InProcessAdmin(h.broker)

    monkeypatch.setattr(void_check, "connect", connect)
    runs = tmp_path / "runs"
    assert void_check.main(["b1", "--admin", "x", "--runs-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "VOID: closed early (error)" in out and "--write adds them" in out
    assert not (runs / "b1" / "VOID.json").exists()
    assert void_check.main(["b1", "--admin", "x", "--runs-dir", str(runs), "--write"]) == 0
    written = json.loads((runs / "b1" / "VOID.json").read_text())
    assert written == {lost: "infra (b1-u000-a1): closed early (error)"}


# --- security-r2 SEC-R2-4: whose abandoned calls are harness time ---------------------------------
CLI_UA = "claude-cli/2.1.322 (external, sdk-cli)"


def claude_export() -> dict[str, Any]:
    ex = export()
    ex["episode"]["meta"] = {"agent": "claude-code"}
    ex["episode"]["closed_utc"] = ex["episode"]["deadline_utc"]
    return ex


def _sim(abort_ua: str | None) -> list[dict[str, Any]]:
    """A 4-h episode: the CLI answers every 90 s; an agent script's client gives up on 15 calls
    at 60 s (the simulation of the finding: 940 s > the 720-s limit, voided)."""
    cli = [rec(90.0 * k, 4.0, user_agent=CLI_UA) for k in range(160)]
    aborts = [
        rec(900.0 * j + 27.4, 60.0, 499, error="client disconnected", user_agent=abort_ua)
        for j in range(15)
    ]
    return cli + aborts


def test_an_agent_scripts_aborted_calls_are_its_own() -> None:
    infra = infra_summary(claude_export(), _sim("python-httpx/0.28.1"))
    assert infra["lost"]["harness_error_seconds"] == 0.0 and infra["void_reasons"] == []
    # The same aborts from the cell's CLI are the harness's: voided.
    infra = infra_summary(claude_export(), _sim(CLI_UA))
    assert infra["lost"]["harness_error_seconds"] == 939.0 and infra["void_reasons"]
    # Records from before the user agent was logged keep the old rule.
    old = [{k: v for k, v in r.items() if k != "user_agent"} for r in _sim("python-httpx/x")]
    assert infra_summary(claude_export(), old)["lost"]["harness_error_seconds"] == 939.0


def test_a_scripts_abort_during_a_long_cli_sleep_costs_nothing() -> None:
    """Old rule: the abort's run lasted to the CLI's next call, 30 min later (1710 s)."""
    records = [rec(0, 4, user_agent=CLI_UA), rec(1000, 4, user_agent=CLI_UA)]
    records += [rec(1090, 60, 499, error="client disconnected", user_agent="python-requests/2")]
    records += [rec(2800, 4, user_agent=CLI_UA)]
    assert infra_summary(claude_export(), records)["lost"]["harness_error_seconds"] == 0.0
    records[2] = {k: v for k, v in records[2].items() if k != "user_agent"}
    assert infra_summary(claude_export(), records)["lost"]["harness_error_seconds"] == 1710.0


def proxy(at_s: float, rt: float, status: int, uri: str, ua: str = "nas-cli/1") -> dict[str, Any]:
    return {"t": T0.timestamp() + at_s + rt, "rt": rt, "status": status, "uri": uri, "ua": ua}


def test_unlogged_proxy_failures_normalize_paths_like_modals_ingress() -> None:
    from nasbench.scoring.void import gateway_path, unlogged_proxy_failures

    assert gateway_path("//nas/v1/info") is None  # the ingress's own 500 AssertionError
    assert gateway_path("/%2F/nas/v1/wait?x=1") == "/nas/v1/wait"
    assert gateway_path("///anthropic/v1/messages") == "/anthropic/v1/messages"
    records = [
        rec(100, 50, kind="nas", path="/nas/v1/wait"),
        rec(300, 20, 499, path="/anthropic/v1/messages", error="client disconnected"),
    ]
    requests = [
        proxy(10, 0.01, 500, "//nas/v1/info"),  # never reached the gateway: not harness time
        proxy(100.2, 50, 499, "/%2F/nas/v1/wait"),  # matches the gateway's /nas/v1/wait record
        proxy(300.1, 20, 499, "///anthropic/v1/messages", CLI_UA),  # matched too
        proxy(400, 1, 500, "/favicon.ico"),  # not a gateway route
        proxy(500, 9.9, 500, "/nas/v1/info"),  # a real cut call: counted
    ]
    unlogged = unlogged_proxy_failures(requests, records)
    assert [(u["path"], u["status"]) for u in unlogged] == [("/nas/v1/info", 500)]


def test_unlogged_proxy_failures_at_the_deadline_are_the_close() -> None:
    """fairness-r2 FR2-6: calls cut at the deadline were flagged and counted as harness time."""
    from nasbench.scoring.void import unlogged_proxy_failures

    end = DEADLINE - T0.timestamp()
    requests = [
        proxy(end - 40, 42, 499, "/nas/v1/wait"),  # ends 2 s after the deadline
        proxy(end - 40, 38, 499, "/nas/v1/wait"),  # ends 2 s before it
        proxy(end + 1, 0.5, 500, "/nas/v1/info"),  # starts after it
        proxy(end - 600, 10, 500, "/nas/v1/info"),  # well before: counted
    ]
    unlogged = unlogged_proxy_failures(requests, [], DEADLINE)
    assert len(unlogged) == 1 and unlogged[0]["seconds"] == 10


def test_lost_time_of_an_episode_closed_early_ends_at_the_close() -> None:
    """fairness-r2 FR2-8: a failure run with nothing after it ran to the deadline, not the
    close, inflating the void reason of an episode that closed early."""
    ex = claude_export()
    closed = T0.timestamp() + 3600
    ex["episode"]["closed_utc"] = datetime.fromtimestamp(closed, UTC).isoformat()
    ex["episode"]["close_reason"] = "sandbox lost"
    records = [rec(0, 4), rec(3000, 2, 502, error="upstream unreachable")]
    infra = infra_summary(ex, records)
    assert infra["lost"]["provider_error_seconds"] == 600.0
    assert infra["void_reasons"] == ["closed early (sandbox lost)"]


def test_the_broker_export_counts_to_the_close_and_by_harness_client() -> None:
    """The export's gateway summary uses the same window end (FR2-8) and abort rule (SEC-R2-4)
    as the void rule."""
    from nasbench.gateway.spend import export_summary, export_window

    ex = claude_export()
    closed = T0.timestamp() + 3600
    ex["episode"]["closed_utc"] = datetime.fromtimestamp(closed, UTC).isoformat()
    end, uas = export_window(ex["episode"])
    assert end == closed and uas == ("claude-cli/",)
    summary = export_summary(_sim("python-httpx/0.28.1"), deadline_unix=end, harness_uas=uas)
    assert summary["harness_error_seconds"] == 0.0
    assert export_summary(_sim(CLI_UA), deadline_unix=end, harness_uas=uas)[
        "harness_error_seconds"
    ] == round(
        4 * 62.6, 1
    )  # the 4 aborts before the close


def test_a_cli_that_exits_on_each_refusal_is_counted_to_its_next_answer() -> None:
    """faults-r4 FR4-1 (ep-c4a3e37023d7): Gemini CLI exited 144 on each of 10 reasoning-state
    400s in a 300-s provider window and was resumed after the outage rule's 30 s; each 400 was a
    bounded harness 4xx (an answered harness call followed within BOUNDED_FOLLOW_S), so the
    void rule counted 5.8 s. A CLI error exit (host `segments.jsonl`) between a harness 4xx and
    the next answered harness call now makes it a run to that answer: about 325 s, void. The
    Terminus-2 cell of the same batch recovered through its stateless retry: still about 2 s."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "void_check", Path(__file__).resolve().parents[1] / "scripts" / "void_check.py"
    )
    assert spec is not None and spec.loader is not None
    void_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(void_check)
    found = {e: infra for e, _, infra in void_check.local_summaries(FIXTURES / "faults-r4-state")}
    gemini_cli, terminus = found["ep-c4a3e37023d7"], found["ep-b03ea63095e5"]
    assert 315 <= gemini_cli["lost"]["harness_error_seconds"] <= 335
    assert gemini_cli["void_reasons"] and "lost to failed calls" in gemini_cli["void_reasons"][0]
    assert terminus["lost"]["total_lost_seconds"] <= 5 and not terminus["void_reasons"]
    # Without the segments (the old inputs) the same records give the bounded 4xx their own
    # latency only.
    from nasbench.scoring.fairness_data import load_batch

    inputs = {i.episode_id: i for i in load_batch(FIXTURES / "faults-r4-state")}
    cli = inputs["ep-c4a3e37023d7"]
    assert cli.export is not None
    old = infra_summary(cli.export, cli.records)
    assert old["lost"]["harness_error_seconds"] < 10 and not old["void_reasons"]


def test_a_harness_4xx_stays_bounded_without_an_error_exit_before_the_answer() -> None:
    """Claude Code's side-call 400s during a long tool run stay bounded (the 660-s window's
    case): only an error exit between the 4xx and the next answer extends it."""
    ua = ("GeminiCLI",)
    cli = "GeminiCLI/0.68.0"
    calls = [rec(0, 2, user_agent=cli), rec(100, 0.5, 400, error="bad", user_agent=cli)]
    calls += [rec(400, 3, user_agent=cli)]
    base = T0.timestamp()
    assert lost_time(calls, DEADLINE, harness_uas=ua)["harness_error_seconds"] == 0.5
    spans, _ = lost_spans(calls, DEADLINE, harness_uas=ua, error_exits=[base + 101])
    assert union_seconds(spans["harness"]) == 300.0
    # An exit after the answer, or before the 4xx, changes nothing.
    for at in (base + 50, base + 450):
        spans, _ = lost_spans(calls, DEADLINE, harness_uas=ua, error_exits=[at])
        assert union_seconds(spans["harness"]) == 0.5
    # Another client's 4xx is never extended by the CLI's exits.
    script = [rec(0, 2, user_agent=cli), rec(100, 0.5, 400, user_agent="python-httpx/0.28")]
    script += [rec(400, 3, user_agent=cli)]
    spans, _ = lost_spans(script, DEADLINE, harness_uas=ua, error_exits=[base + 101])
    assert union_seconds(spans["harness"]) == 0.5


def test_openais_hourly_socket_recycle_is_not_a_failed_call() -> None:
    """soak-r4 SOAK-R4-7: OpenAI answers the first request after 60 min on a Responses
    WebSocket with a 400 "connection limit reached"; Codex reconnects at once. It was a harness
    fault; it is a provider recycle (no fault, not counted, not a failed call)."""
    error = (
        "Responses websocket connection limit reached (60 minutes). Create a new websocket "
        "connection to continue."
    )
    recycle = rec(0, 1.1, 400, error=error, transport="ws", user_agent="codex_exec/0.167.1")
    assert call_fault(recycle) is None
    assert call_fault({**recycle, "transport": "http"}) == "harness"  # only on the socket
    from nasbench.scoring.fairness import failed_call

    assert not failed_call(recycle)


def test_openrouter_mid_stream_failures_on_terminus_are_provider_faults() -> None:
    """faults-r5 FR5-5: OpenRouter's in-band "Provider returned error" reaches Terminus-2's host
    loop as LiteLLM's APIError (wrapped in MidStreamFallbackError mid-stream); these were counted
    as harness lost time. A refused request (BadRequestError) stays the harness's."""
    from nasbench.scoring.void import terminus_error_fault

    mid = (
        "litellm.MidStreamFallbackError: litellm.APIError: APIError: OpenrouterException - "
        "Message: Provider returned error, Metadata: {'provider_name': 'Alibaba'}"
    )
    assert terminus_error_fault(mid) == "provider"
    assert (
        terminus_error_fault("litellm.APIError: APIError: OpenrouterException - {}") == "provider"
    )
    refused = "litellm.BadRequestError: OpenrouterException - Provider returned error (400)"
    assert terminus_error_fault(refused) == "harness"
    assert terminus_error_fault("ValueError: Terminus-2 sends no response_format") == "harness"


# --- faults-r6 FR6-1: provider stalls -----------------------------------------------------------

TERMINUS_UA = "nasbench-terminus/1"


def short_export(wall_s: float) -> dict[str, Any]:
    """A Terminus-2 episode of `wall_s` seconds (its harness client: nasbench-terminus/)."""
    end = datetime.fromtimestamp(T0.timestamp() + wall_s, UTC).isoformat()
    ex = export()
    ex["episode"] |= {"deadline_utc": end, "closed_utc": end, "meta": {"agent": "terminus-2"}}
    return ex


def turn(
    at_s: float, latency_s: float, ttfc_s: float | None, output: int, **extra: Any
) -> dict[str, Any]:
    tokens = {"input": 20_000, "cached_read": 18_000, "output": output, "reasoning": output // 2}
    fields: dict[str, Any] = {"ttfb_s": ttfc_s, "ttfc_s": ttfc_s, "tokens": tokens}
    fields |= {"user_agent": TERMINUS_UA, "model": "google/gemini-3.8-flash"} | extra
    return rec(at_s, latency_s, **fields)


def normal_turns(times: list[float]) -> list[dict[str, Any]]:
    """Gemini 3.8 Flash's pace in faults-r6 (first content ~4 s, ~200 tok/s)."""
    return [turn(at, 4.0 + 2000 / 200, 4.0, 2000) for at in times]


def test_an_answered_hang_is_provider_lost_time_and_voids_a_short_episode() -> None:
    """faults-r6 FR6-1 (faults-r6-hang ep-1b4e865dae42): the stub held one call 600 s before any
    byte, then let it through; the call ran 614.5 s and was answered, and the void rule counted
    0 s. Now the time beyond what its 1,802-token reply needed is provider lost time."""
    from nasbench.gateway.logs import provider_stalls

    records = normal_turns([10, 40, 70, 100, 130]) + [turn(158, 614.5, 604.5, 1802)]
    records += normal_turns([780, 820])
    (stall,) = provider_stalls(records, (TERMINUS_UA,), T0.timestamp() + 900)
    assert stall["kind"] == "answered" and 590 < stall["excess_s"] < 605
    infra = infra_summary(short_export(900), records)
    assert 590 < infra["lost"]["provider_stall_seconds"] < 605
    assert infra["lost"]["provider_stall_calls"] == 1
    assert infra["lost"]["provider_error_seconds"] == infra["lost"]["provider_stall_seconds"]
    (reason,) = infra["void_reasons"]
    assert "provider stalls without content" in reason and "> 45 s" in reason
    assert summarize(records, T0.timestamp() + 900)["provider_stall_calls"] == 1


def test_a_hang_into_the_deadline_counts_to_the_deadline() -> None:
    """faults-r6-hang ep-0ee31561dd3c (gpt-6-luna): the held call ran into the deadline and was
    cut at the close (a client disconnect, which `lost_spans` treats as the close): counted
    from start + the median first content to the window's end."""
    records = normal_turns([10, 40, 70, 100])
    cut = turn(385.2, 525.1, None, 0, status=None, error="client disconnected")
    cut["tokens"] = None
    infra = infra_summary(short_export(900), [*records, cut])
    assert infra["lost"]["provider_stall_seconds"] == pytest.approx(900 - 385.2 - 4.0, abs=0.2)
    assert infra["lost"]["harness_error_seconds"] == 0.0  # the close, as before
    assert infra["void_reasons"]


def test_a_slow_long_reply_and_whole_answer_calls_are_not_stalls() -> None:
    """A long reply at a fluctuating rate is not a stall (Haiku 5.5's 32,768-token reply in
    87.6 s; expected 1.9 + 32768 / 232 s); nor is a call whose first content is its end (a
    whole answer, as on the native Gemini route: no rate measurable, the slow fallback rate)."""
    from nasbench.gateway.logs import provider_stalls

    haiku = [turn(60 * k, 1.9 + 1500 / 232, 1.9, 1500) for k in range(1, 9)]
    long = turn(700, 87.6, 2.0, 32_768)
    assert provider_stalls([*haiku, long], (TERMINUS_UA,), DEADLINE) == []
    slower = turn(800, 200.0, 2.0, 32_768)  # 26% slower than the cell's rate: still a reply
    assert provider_stalls([*haiku, slower], (TERMINUS_UA,), DEADLINE) == []
    whole = [turn(60 * k, 20.0 + k, 20.0 + k, 1200 + 100 * k) for k in range(1, 9)]
    whole.append(turn(700, 150.0, 150.0, 6000))  # a large reply, answered whole
    assert provider_stalls(whole, (TERMINUS_UA,), DEADLINE) == []


def test_content_held_behind_early_bytes_is_still_a_stall() -> None:
    """Through OpenRouter a held call may get ': OPENROUTER PROCESSING' comments (and our own
    keepalives) at once: its first byte is early, its first content 300 s later. `ttfc_s` is
    read, not `ttfb_s`."""
    from nasbench.gateway.logs import provider_stalls

    records = normal_turns([10, 40, 70, 100])
    held = turn(200, 307.0, 304.0, 699)
    held["ttfb_s"] = 0.4
    (stall,) = provider_stalls([*records, held], (TERMINUS_UA,), DEADLINE)
    assert stall["ttfc_s"] == 304.0 and 290 < stall["excess_s"] < 302
    other = turn(400, 307.0, 304.0, 699, user_agent="python-httpx/0.28")  # an agent script's
    assert len(provider_stalls([*records, held, other], (TERMINUS_UA,), DEADLINE)) == 1


def test_production_logs_have_no_provider_stall() -> None:
    """Every kept production batch (runs/): the largest first byte of an answered call was
    37.8 s, so no call is counted (the rule must not move a production verdict)."""
    import glob

    from nasbench.gateway.logs import provider_stalls
    from nasbench.scoring.void import harness_user_agents

    root = Path(__file__).resolve().parents[1]
    logs = sorted(glob.glob(str(root / "runs" / "*" / "episodes" / "*.gateway.jsonl")))
    if not logs:
        pytest.skip("no kept batches on disk")
    for path in logs:
        export_path = Path(path.replace(".gateway.jsonl", ".export.json"))
        if not export_path.exists():
            continue
        ex = json.loads(export_path.read_text())
        records = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
        episode = ex["episode"]
        ends = [
            datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
            for v in (episode.get("deadline_utc"), episode.get("closed_utc"))
            if v
        ]
        stalls = provider_stalls(records, harness_user_agents(ex), min(ends) if ends else None)
        assert stalls == [], (path, stalls[:2])


# --- faults-r6 FR6-2: job attempts lost after they started -------------------------------------


def lost_job(started_s: float, run_s: float, reason: str) -> dict[str, Any]:
    """An exported job whose first attempt started at `started_s` and was lost `run_s` later
    (requeued), then ran again and finished."""
    t0 = T0.timestamp()
    lost_at = t0 + started_s + run_s
    attempt = {"attempt": 1, "handle": "fc-1", "dispatched": t0 + started_s - 2,
               "started": t0 + started_s, "reason": reason, "ts": lost_at}  # fmt: skip
    retry = {"dispatched": lost_at + 1, "started": lost_at + 3, "finished": lost_at + 200}
    return {"job_id": "j-91aa4468", "status": "done", "attempt": 2, "attempts": [attempt]} | retry


def test_a_late_preemption_voids_the_episode_through_the_lost_slot_time() -> None:
    """faults-r6 FR6-2: a GPU job preempted late in its run (gpu_job is preemptible: Modal does
    not offer non-preemptible GPU Functions) loses up to its 22-min limit of the agent's slot;
    the void rule counted nothing (only `infra_retries`). One attempt lost after 1,297 s in a
    1-slot 4-h episode is 9% of its slot-time: void (5% limit, with the starved share)."""
    ex = export()
    ex["episode"]["slots"] = 1
    ex["jobs"] = [lost_job(3000, 1297, "the container restarted (preempted or crashed)")]
    infra = infra_summary(ex, [])
    (lost,) = infra["lost_attempts"]
    assert lost["seconds"] == pytest.approx(1297, abs=0.01)
    assert infra["infra_lost_slot_fraction"] == round(1297 / 14400, 4)
    assert infra["void_reasons"] == [
        "slots lost to infra 9.0% (starved 0.0%, lost attempts 9.0%) > 5%"
    ]
    # the broker's own export figure, when it has one, is used as is
    ex["stats"] |= {"infra_lost_slot_fraction": 0.01, "lost_attempts": [lost]}
    assert infra_summary(ex, [])["void_reasons"] == []
    # 4 slots: the same loss is 2.2% of the slot-time, plus 3% starved: void together
    ex2 = export(starved_slot_fraction=0.03)
    ex2["episode"]["slots"] = 4
    ex2["jobs"] = ex["jobs"]
    (reason,) = infra_summary(ex2, [])["void_reasons"]
    assert reason.startswith("slots lost to infra 5.2% (starved 3.0%, lost attempts 2.2%)")


def test_a_long_poll_cut_by_a_gateway_restart_counts_from_the_outage() -> None:
    """faults-r6 FR6-3: an unlogged `nas wait` long-poll cut by a gateway restart was counted
    from its own start, though it waited normally until the gateway went down; it now counts
    from the outage's start (less the 10-s heartbeat). Other cut calls keep their own span."""
    from nasbench.scoring.void import unlogged_proxy_failures

    t0 = T0.timestamp()
    restart = {
        "down_from_utc": datetime.fromtimestamp(t0 + 380, UTC).isoformat(),
        "restarted_utc": datetime.fromtimestamp(t0 + 395, UTC).isoformat(),
    }
    requests = [
        proxy(100, 290, 502, "/nas/v1/wait"),  # cut at its 290th second by the restart
        proxy(385, 5, 502, "/nas/v1/info"),  # an ordinary call: its own span
        proxy(1000, 30, 502, "/nas/v1/wait"),  # no restart near it: its own span
    ]
    unlogged = unlogged_proxy_failures(requests, [], DEADLINE, restarts=[restart])
    spans = [(round(u["start"] - t0), round(u["seconds"])) for u in unlogged]
    assert spans == [(370, 20), (385, 5), (1000, 30)]


def test_harness_attribution_needs_a_user_agent() -> None:
    """security-r6 SEC-R6-3: a request with no User-Agent counted as the harness's own call, so
    on a Terminus-2 cell a sandbox script could pile up harness lost time and void its episode.
    A logged record with no User-Agent is not the harness's now. The proxy's `origin` does not
    decide it: Terminus-2's host calls come through the same proxy (hr6-mock)."""
    from nasbench.gateway.logs import harness_client

    uas = ("nasbench-terminus/", "litellm/")
    assert harness_client({"user_agent": "nasbench-terminus/1"}, uas)
    assert harness_client({"user_agent": "nasbench-terminus/1", "origin": "sandbox"}, uas)
    assert not harness_client({"user_agent": None}, uas)  # logged, but absent
    assert harness_client({}, uas)  # logged before the User-Agent was: the old rule
    # a sandbox script's aborted calls without a User-Agent cost the episode nothing
    aborts = [
        rec(100 + 70 * k, 60, 499, error="client disconnected", user_agent=None, origin="sandbox")
        for k in range(20)
    ]
    assert lost_time(aborts, DEADLINE, harness_uas=uas)["harness_error_seconds"] == 0.0
    harness = [a | {"user_agent": "nasbench-terminus/1"} for a in aborts]
    assert lost_time(harness, DEADLINE, harness_uas=uas)["harness_error_seconds"] > 0
