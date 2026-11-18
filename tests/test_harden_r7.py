"""Hardening round 7 regressions (notes/hardening.md round 7): the Harbor host's own stalls
(faults-r7 FR7-1), a silent Terminus-2 host loop (soak-r7 SOAK-R7-2), cut attribution
(soak-r7 SOAK-R7-1), span clipping (security-r7 SEC-R7-2), the egress outage start (faults-r7
FR7-2), the reaper's orphans (faults-r7 FR7-5) and a late context-length refusal (fairness-r7
FR7-9)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from nasbench.agents.matrix import watch_egress, watch_host_stalls
from nasbench.scoring.fairness import Thresholds, check_episode
from nasbench.scoring.fairness_data import load_batch
from nasbench.scoring.void import infra_summary, terminus_lost_spans, trial_infra_inputs
from tests.test_fairness import CELL, busy_jobs, export, inputs, iso, llm, terminus_step

T0 = datetime(2026, 11, 13, 6, 0, tzinfo=UTC)
START = T0.timestamp()


def at(seconds: float) -> float:
    return START + seconds


def stall(lo: float, hi: float) -> dict[str, Any]:
    return {"start": at(lo), "end": at(hi), "seconds": hi - lo, "pid": 1}


def ok_records(wall_s: float, every_s: float = 20.0) -> list[dict[str, Any]]:
    return [llm(5 + every_s * k, 2.0) for k in range(int((wall_s - 10) / every_s))]


# --- faults-r7 FR7-1: the Harbor host's own stalls ------------------------------------------


def test_a_200_s_host_stall_in_a_600_s_episode_voids() -> None:
    """faults-r7-kz: a SIGSTOP of run_matrix froze both Terminus-2 loops for 202 s; nothing
    counted it ('lost 0+0 s ... ok'). Now it is harness lost time."""
    summary = infra_summary(export(wall_s=600), ok_records(600), host_stalls=[stall(200, 402)])
    assert summary["lost"]["host_stall_seconds"] == 202.0
    assert summary["lost"]["total_lost_seconds"] >= 202.0
    assert summary["void_reasons"] and "host stalled 202 s" in summary["void_reasons"][0]
    assert summary["host_stalls"] == [{"start": at(200), "end": at(402), "seconds": 202.0}]


def test_short_and_outside_stalls_are_not_counted_and_a_stall_at_the_close_is_clipped() -> None:
    blips = [stall(100, 102), stall(-500, -100), stall(700, 900)]
    summary = infra_summary(export(wall_s=600), ok_records(600), host_stalls=blips)
    assert summary["lost"]["host_stall_seconds"] == 0.0 and summary["void_reasons"] == []
    crossing = infra_summary(export(wall_s=600), ok_records(600), host_stalls=[stall(590, 700)])
    assert crossing["lost"]["host_stall_seconds"] == 10.0
    before = infra_summary(export(wall_s=600), ok_records(600), host_stalls=[stall(-5, 20)])
    assert before["lost"]["host_stall_seconds"] == 20.0  # clipped to the episode's start


def test_a_host_stall_over_a_provider_span_counts_once() -> None:
    records = [llm(5, 2.0), llm(100, 150.0, status=502, error="upstream unreachable")]
    records += [llm(250 + 20 * k, 2.0) for k in range(15)]
    summary = infra_summary(export(wall_s=600), records, host_stalls=[stall(120, 300)])
    lost = summary["lost"]
    assert lost["provider_error_seconds"] == 150.0 and lost["host_stall_seconds"] == 180.0
    assert lost["total_lost_seconds"] == 200.0  # 100..300, once


def test_the_watcher_writes_one_row_per_stall(tmp_path: Path) -> None:
    """Driven by an injected clock: wakes 1 s apart, then one wake 30 s late, one 2 s late (not
    a stall) and one 8 s late."""
    boot = [0.0, 1.0, 2.0, 33.0, 34.0, 37.0, 38.0, 47.0, 48.0]
    clock: Iterator[float] = iter(boot)
    last = [0.0]

    def read() -> float:
        last[0] = next(clock)
        return last[0]

    def wall() -> float:  # wall time = 1000 + the latest boottime reading
        return 1000.0 + last[0]

    async def sleep(_: float) -> None:
        await asyncio.sleep(0)

    async def run() -> None:
        task = asyncio.create_task(
            watch_host_stalls(
                tmp_path,
                clock=read,
                wall=wall,
                sleep=sleep,
            )
        )
        with pytest.raises((StopIteration, RuntimeError)):
            await task

    asyncio.run(run())
    rows = [json.loads(x) for x in (tmp_path / "host_stalls.jsonl").read_text().splitlines()]
    assert [(r["start"], r["end"], r["seconds"]) for r in rows] == [
        (1003.0, 1033.0, 30.0),
        (1039.0, 1047.0, 8.0),
    ]


def test_load_batch_and_trial_infra_inputs_pass_the_stalls_through(tmp_path: Path) -> None:
    batch = tmp_path / "b"
    trial = batch / "trials" / "b-u000-a1"
    (trial / "host" / "nas").mkdir(parents=True)
    (trial / "host" / "nas" / "episode.jsonl").write_text(json.dumps({"episode_id": "ep-1"}))
    (batch / "episodes").mkdir()
    (batch / "episodes" / "b-u000-a1.export.json").write_text(
        json.dumps(export(wall_s=600, jobs=busy_jobs(600)))
    )
    (batch / "episodes" / "b-u000-a1.gateway.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ok_records(600))
    )
    (batch / "results.jsonl").write_text(
        json.dumps({"trial": "b-u000-a1", "episode_id": "ep-1", "cell": CELL, "status": "done"})
    )
    (batch / "host_stalls.jsonl").write_text(json.dumps(stall(200, 402)) + "\n")
    assert trial_infra_inputs(batch, "b-u000-a1")["host_stalls"] == [stall(200, 402)]
    (loaded,) = load_batch(batch)
    assert loaded.host_stalls == [stall(200, 402)]
    out = check_episode(loaded, Thresholds())
    codes = [f["code"] for f in out["flags"]]
    assert "host_stall" in codes and "void_rule" in codes
    assert out["metrics"]["host_stall_seconds"] == 202.0


# --- soak-r7 SOAK-R7-2: a silent Terminus-2 host loop ---------------------------------------


def silent_host_inputs(abort: bool) -> Any:
    """A 20-min Terminus-2 episode whose host loop goes silent at minute 5 (a call that never
    returned): calls every 60 s with a step after each, then nothing to the deadline."""
    records = [llm(10 + 60 * k, 5.0, key_scope="llm") for k in range(5)]
    steps = [terminus_step(70 + 60 * k - 1, "ls\n", 1) for k in range(5)]
    if abort:  # the cut call: one 'client disconnected' record of 16 s
        records.append(llm(310, 16.0, status=200, error="client disconnected", key_scope="llm"))
    return inputs(records, steps=steps)


@pytest.mark.parametrize("abort", [True, False])
def test_a_silent_host_loop_is_flagged_with_or_without_an_abort_record(abort: bool) -> None:
    out = check_episode(silent_host_inputs(abort), Thresholds())
    m = out["metrics"]
    assert m["host_silence_s"] > 800
    flags = {f["code"]: f["detail"] for f in out["flags"]}
    assert "host_silence" in flags and "no activity" in flags["host_silence"]


def test_long_waits_and_a_completed_task_are_no_silence() -> None:
    """Three 540-s waits back to back (soak-r6 u005: 1,626 s between LLM calls) and a task
    completed in the last 120 s are the agent's own time."""
    records = [llm(10, 5.0), llm(560, 5.0), llm(1110, 5.0)]
    steps = [terminus_step(559, "nas wait\n", 540), terminus_step(1109, "nas wait\n", 540)]
    done = {"source": "agent", "timestamp": iso(1116), "tool_calls": [
        {"function_name": "mark_task_complete", "arguments": {}}]}  # fmt: skip
    out = check_episode(inputs(records, steps=[*steps, done]), Thresholds())
    assert out["metrics"]["host_silence_s"] < 10
    assert "host_silence" not in [f["code"] for f in out["flags"]]


def test_a_split_key_abort_is_attributed_by_the_key() -> None:
    """fairness-r7 FR7-3: with split keys the harness_aborts text names the LLM-only key; the
    User-Agent caveat stays for combined keys."""
    split = [llm(10 + 60 * k, 5.0, key_scope="llm") for k in range(19)]
    split.append(llm(400, 16.0, error="client disconnected", key_scope="llm"))
    detail = {f["code"]: f["detail"] for f in check_episode(inputs(split), Thresholds())["flags"]}
    assert "attributed by the host's LLM-only key" in detail["harness_aborts"]
    ua = {"key_scope": "all", "user_agent": "nasbench-terminus/1"}
    combined = [llm(10 + 60 * k, 5.0, **ua) for k in range(19)]
    combined.append(llm(400, 16.0, error="client disconnected", **ua))
    flags = check_episode(inputs(combined), Thresholds())["flags"]
    detail = {f["code"]: f["detail"] for f in flags}
    assert "the User-Agent is spoofable" in detail["harness_aborts"]


# --- soak-r7 SOAK-R7-1 item 3 / security-r7 SEC-R7-2 ----------------------------------------


def llm_error(t: float, started: float, error: str, backoff: float = 30.0) -> dict[str, Any]:
    return {"t": at(t), "event": "llm_error", "started": at(started), "error": error,
            "backoff_s": backoff, "failures": 1}  # fmt: skip


def turn(t: float, started: float) -> dict[str, Any]:
    calls = [{"outcome": "ok", "started": at(started), "latency_s": t - started}]
    return {"t": at(t), "event": "turn", "outcome": "ok", "calls": calls}


def test_a_provider_looking_cut_with_a_harness_abort_is_the_harnesss() -> None:
    """A stream the host cut itself (LiteLLM's shared client closed under it) surfaces as
    MidStreamFallbackError; the gateway logged the harness client's 'client disconnected'. The
    attempt is the harness's, not the provider's."""
    events = [llm_error(116, 100, "MidStreamFallbackError: litellm.APIError ..."), turn(160, 150)]
    plain = terminus_lost_spans(events, at(600))
    assert [f for *_, f in plain] == ["provider"]
    aborted = terminus_lost_spans(events, at(600), at(0), [at(115.5)])
    assert [f for *_, f in aborted] == ["harness"]
    far = terminus_lost_spans(events, at(600), at(0), [at(40.0)])
    assert [f for *_, f in far] == ["provider"]
    stall = [
        llm_error(1900, 100, "HarnessStreamStall: no stream event for 1800 s"),
        turn(2000, 1990),
    ]
    assert [f for *_, f in terminus_lost_spans(stall, at(4000))] == ["harness"]


def test_host_log_spans_are_clipped_to_the_episode_start() -> None:
    """security-r7 SEC-R7-2: an event whose `started` precedes the window adds no time before
    the episode."""
    events = [llm_error(30, -300, "InternalServerError"), turn(60, 50)]
    (span,) = terminus_lost_spans(events, at(600), at(0))
    assert span[0] == at(0) and span[1] == at(50)
    (unclipped,) = terminus_lost_spans(events, at(600))
    assert unclipped[0] == at(-300)
    summary = infra_summary(export(wall_s=600), ok_records(600), terminus_events=events)
    assert summary["lost"]["terminus_error_seconds"] == 50.0


# --- faults-r7 FR7-2: the egress outage starts with the failing check -----------------------


class SlowProxy:
    info = None

    def __init__(self) -> None:
        self.calls = 0

    async def alive(self) -> bool:
        return True

    async def healthy(self) -> tuple[bool, str]:
        self.calls += 1
        return (self.calls > 3), "timed out" if self.calls <= 3 else "ok"

    async def gateway_healthy(self) -> tuple[bool, str]:
        return True, "ok"

    async def access_log(self) -> str:
        return ""

    async def stop(self) -> None:
        return None


def test_an_outage_is_timed_from_the_start_of_the_failing_check(tmp_path: Path) -> None:
    """A probe that times out after 30 s: the outage starts when that probe was sent."""
    now = [0.0]

    def clock() -> float:
        return now[0]

    proxy = SlowProxy()
    original = proxy.healthy

    async def healthy() -> tuple[bool, str]:
        result = await original()
        if not result[0]:
            now[0] += 30.0  # each failing probe times out after 30 s
        return result

    proxy.healthy = healthy  # type: ignore[method-assign]

    async def run() -> None:
        async def trial() -> None:
            await asyncio.sleep(0.2)

        task = asyncio.create_task(trial())
        events = tmp_path / "events.jsonl"
        await watch_egress(cast(Any, proxy), task, events, interval_s=0.01, clock=clock)

    asyncio.run(run())
    rows = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    (start,) = [r for r in rows if r["event"] == "egress_outage_start"]
    (end,) = [r for r in rows if r["event"] == "egress_outage_end"]
    assert start["start"] == 0.0  # the first failing probe was sent at 0
    assert end["seconds"] == 90.0  # three 30-s probes, not 60


# --- faults-r7 FR7-5: a hung trial's sandbox is no orphan ----------------------------------


def test_a_hung_trials_sandbox_is_not_an_orphan(monkeypatch: pytest.MonkeyPatch) -> None:
    from nasbench.agents import reaper
    from nasbench.agents.heartbeat import Heartbeat

    hung = Heartbeat("b-u000-a1", "b-u000-a1__env", "ep-1", None, "h", 1, 1000.0)
    dead = Heartbeat("b-u001-a1", "b-u001-a1__env", "ep-2", None, "h", 2, 1000.0)

    def alive(record: Heartbeat) -> bool:
        return record.pid == 1

    monkeypatch.setattr(reaper, "process_alive", alive)
    names = ["b-u000-a1__env", "eg-b-u000-a1", "b-u001-a1__env", "eg-b-u001-a1"]
    now = 1000.0 + reaper.STALE_S + 60
    assert reaper.orphans(names, [hung, dead], now) == ["b-u001-a1__env", "eg-b-u001-a1"]


# --- fairness-r7 FR7-9: a late context-length refusal summarizes ---------------------------


@pytest.mark.parametrize(
    "model", ["anthropic/claude-haiku-5-5", "openai/gpt-6-luna", "openrouter/x-ai/grok-4.7"]
)
def test_a_late_context_length_400_is_a_context_length_error(tmp_path: Path, model: str) -> None:
    """A context-length refusal relayed in-band after the gateway's early headers was raised
    as a plain BadRequestError (retried as a state refusal); now it is Harbor's
    ContextLengthExceededError, which makes Terminus-2 summarize."""
    from harbor.llms.base import ContextLengthExceededError

    from tests.test_agents_terminus_llm import FakeGateway, llm_for

    gateway = FakeGateway()
    import threading

    thread = threading.Thread(target=gateway.server.serve_forever, daemon=True)
    thread.start()
    try:
        llm = llm_for(tmp_path, gateway.url, model)
        gateway.late_error = (400, "prompt is too long: 250000 tokens > 200000 maximum")
        dispatch = llm._dispatch  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(ContextLengthExceededError):
            asyncio.run(dispatch("hi", [], None))
    finally:
        gateway.server.shutdown()


def test_the_host_logs_each_attempt_before_it_and_a_cancelled_call_in_its_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """soak-r7 SOAK-R7-2: `llm_call_started` goes out before each attempt, and a call cancelled
    in flight (the deadline) appears in the cancelled turn's `calls` with its start and
    latency (it counts as an attempt, not a failed call)."""
    from harbor.agents.terminus_2.terminus_2 import Terminus2

    from nasbench.agents.terminus import NasTerminus2, turn_accounting
    from tests.test_agents_loop import OPTIONS, FakeSandbox

    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", nas_wallclock_sec=600, **OPTIONS
    )
    sandbox = FakeSandbox(version="", exit_codes=[], segment_s=0)

    async def no_tmux(self: Terminus2, environment: Any) -> None:
        return None

    async def upstream(self: Terminus2, *args: Any, **kwargs: Any) -> Any:
        record = {"outcome": "cancelled", "started": 1.0, "latency_s": 5.0}
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            agent._record_call(record)  # pyright: ignore[reportPrivateUsage]  # as GatewayLiteLLM
            raise

    monkeypatch.setattr(Terminus2, "setup", no_tmux)
    monkeypatch.setattr(Terminus2, "_handle_llm_interaction", upstream)

    async def scenario() -> None:
        await agent.setup(cast(Any, sandbox))
        handle = agent._handle_llm_interaction  # pyright: ignore[reportPrivateUsage]
        task = asyncio.create_task(handle(cast(Any, None), "prompt"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    events = [
        json.loads(x)
        for x in (tmp_path / "host" / "nas" / "terminus.jsonl").read_text().splitlines()
    ]
    kinds = [e["event"] for e in events]
    assert kinds == ["llm_call_started", "turn"]
    assert events[0]["attempt"] == 1 and events[0]["turn"] == 1
    (call,) = events[1]["calls"]
    assert events[1]["outcome"] == "cancelled" and call["outcome"] == "cancelled"
    assert call["started"] == 1.0 and call["latency_s"] == 5.0
    totals = turn_accounting(events)
    assert totals["calls"] == 1 and totals["lost_by_kind"]["failed_call"] == 0


# --- fairness-r7 FR7-1 / FR7-2 / FR7-5..8: roster, cell facts and report wording -----------


def test_the_roster_validates_state_kept_and_upstream_sampling() -> None:
    from nasbench.roster import RosterError, parse, roster

    base = (
        'schema = 2\n[[model]]\nid = "x/y"\nlab = "X"\nfamily = "y"\nroutes = ["openrouter"]\n'
        'released = "2026"\ntier = "small"\nprice = { input = 1, cache_read = 1, cache_write = 1,'
        ' output = 1 }\ncontext = 1000\nmax_output = 100\neffort = "reasoning_effort"\n'
        'levels = ["high"]\nprovider = ["p"]\nstatus = "usable"\n'
    )
    ok = parse((base + 'state_kept = "dropped"\nupstream_sampling = { served_by = "P", '
                'temperature = 0.7 }\n').encode())  # fmt: skip
    (entry,) = ok
    assert entry.state_kept == "dropped" and entry.sampling == {"temperature": 0.7}
    assert parse((base + "upstream_sampling = {}\n").encode()).entries[0].sampling == {}
    assert parse(base.encode()).entries[0].sampling is None
    for bad in ('state_kept = "maybe"\n', "upstream_sampling = { seed = 1 }\n",
                'upstream_sampling = { temperature = "hot" }\n'):  # fmt: skip
        with pytest.raises(RosterError):
            parse((base + bad).encode())
    r = roster()
    assert r.get("deepseek/deepseek-v4.1-flash").state_kept == "dropped"
    assert r.get("z-ai/glm-5.3").state_kept == "kept"
    assert r.get("google/gemini-4-carbon").state_kept == "signature"
    assert r.get("google/gemini-3.1-pro-preview").state_kept is None  # inconclusive
    assert r.get("x-ai/grok-4.7").sampling == {"temperature": 0.7, "top_p": 0.95}
    assert r.get("moonshotai/kimi-k3.1-pro").sampling == {}


def test_cells_record_state_retention_sampling_ttl_and_reply_room() -> None:
    from nasbench.agents.adaptations import cell_adaptations

    def cell(route: str, model: str, ttl: str = "1h") -> dict[str, Any]:
        return cell_adaptations("terminus-2", route, model, "high", 230_000, ttl)  # type: ignore[arg-type]

    deepseek = cell("openrouter", "deepseek/deepseek-v4.1-flash")
    assert deepseek["state_kept_by_provider"] is False and deepseek["state_kept"] == "dropped"
    assert "not counted" in deepseek["compact_unit"]
    assert cell("openrouter", "z-ai/glm-5.3")["state_kept_by_provider"] is True
    assert cell("openrouter", "google/gemini-4-carbon")["state_kept_by_provider"] == "signature"
    assert cell("openrouter", "google/gemini-3.1-pro-preview")["state_kept_by_provider"] == (
        "unmeasured"
    )
    grok = cell("openrouter", "x-ai/grok-4.7")
    assert grok["provider_sampling"] == {"temperature": 0.7, "top_p": 0.95}
    assert grok["provider_sampling_served_by"] == "xAI"
    assert cell("anthropic", "claude-haiku-5-5")["provider_sampling"] == "none sent (API default)"
    assert cell("anthropic", "claude-haiku-5-5", "5m")["prompt_cache"] == (
        "explicit breakpoints (ttl 5m)"
    )
    assert cell("anthropic", "claude-haiku-5-5")["prompt_cache"] == "explicit breakpoints (ttl 1h)"
    gemini = cell("openrouter", "google/gemini-2.5-pro")
    assert gemini["reply_room"] == gemini["max_output_tokens"] - gemini["thinking_budget_provider"]
    # Claude models on OpenRouter carry the reading too since fairness-r8 FR8-3
    assert cell("openrouter", "anthropic/claude-fable-5.2")["state_kept_by_provider"] is True


def test_the_report_words_each_state_and_sampling_fact_apart() -> None:
    from nasbench.agents.adaptations import cell_adaptations
    from nasbench.scoring.report import adaptation_parts

    def parts(model: str, route: str = "openrouter") -> list[str]:
        return adaptation_parts(
            cell_adaptations("terminus-2", route, model, "high", 230_000), "high"
        )

    deepseek = parts("deepseek/deepseek-v4.1-flash")
    assert "earlier reasoning dropped (provider)" in deepseek
    assert "thinking stripped by provider" not in deepseek
    assert "provider sampling: none added (API default)" in deepseek
    assert "thinking stripped by provider" in parts("anthropic/claude-opus-4.1")
    assert "state retention unmeasured" in parts("google/gemini-3.1-pro-preview")
    assert "provider sampling: T 0.7, top_p 0.95 (OpenRouter adds it)" in parts("x-ai/grok-4.7")
    assert "provider sampling: none added (API default)" in parts("claude-haiku-5-5", "anthropic")
    old = {"reply_mode": "text"}  # a manifest from before the sampling record
    fallback = adaptation_parts(old, "high", "x-ai/grok-4.7")
    assert any("measured 2026-11-15, not in this batch's manifest" in p for p in fallback)
    ttl = cell_adaptations("terminus-2", "anthropic", "claude-haiku-5-5", "high", 230_000, "5m")
    assert "cache 5m" in adaptation_parts(ttl, "high")
    room = parts("google/gemini-2.5-pro")
    assert any(p.startswith("reply room ") for p in room)


def test_effort_rungs_use_the_ladder_of_levels_sent() -> None:
    """fairness-r7 FR7-6: medium and high (sent as medium) rank the same on Qwen3.8 2.4T; a
    pre-FR6-1 stamp without `effort_ranked_as` takes the roster's clamp."""
    from nasbench.agents.adaptations import effort_rung
    from nasbench.scoring.report import effort_sent, rung_label

    assert effort_rung("qwen/qwen3.8-2.4t-a95b", "medium")["effort_rank"] == "2 of 3"
    high = effort_rung("qwen/qwen3.8-2.4t-a95b", "high")
    assert high["effort_rank"] == "2 of 3" and high["effort_ranked_as"] == "medium"
    assert effort_rung("claude-haiku-5-5", "high")["effort_rank"] == "3 of 5"
    stale = {"model": "qwen/qwen3.8-2.4t-a95b", "route": "openrouter", "effort": "high",
             "effort_rank": "3 of 4", "effort_above": ["xhigh"]}  # fmt: skip
    assert effort_sent(stale) == "medium"
    assert rung_label(stale) == "medium (pinned high) 2/3"
    # fairness-r7 FR7-5: Qwen3.8 27B is sent what DeepInfra got
    assert rung_label({"model": "qwen/qwen3.8-27b", "route": "openrouter", "effort": "high"}) == (
        "medium (pinned high) 1/1"
    )


def test_an_on_off_echo_must_forward_the_wire_effort() -> None:
    from nasbench.gateway.echo import echo_verdict
    from nasbench.roster import roster

    qwen = roster().get("qwen/qwen3.8-27b")
    assert echo_verdict(qwen, "high", {"reasoning": {"enabled": True, "effort": "medium"}})[0]
    assert echo_verdict(qwen, "high", {"reasoning": {"enabled": True}})[0]
    assert echo_verdict(qwen, "high", {"reasoning": {"enabled": True, "effort": "low"}})[0] is False


def test_the_state_check_reads_the_prompts() -> None:
    script: Any = _roster_check()
    assert script.state_result("DeepSeek", True, 69, 69) == "dropped"
    assert script.state_result("Zhipu AI", True, 107, 74) == "kept"
    assert script.state_result("Google", True, 3233, 117) == "signature"
    assert script.state_result("Google", True, 83, 83) == "inconclusive"
    assert script.state_result("Cohere", False, 30, 30) == "inconclusive"


def _roster_check() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "roster_check.py"
    spec = importlib.util.spec_from_file_location("roster_check_r7", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_checker_flags_state_retention_against_the_roster() -> None:
    """A kept cell whose next prompts grow by less than the previous output, and a dropped cell
    whose prompts always grow by it, are flagged; the measured DeepSeek pattern on a dropped
    cell is not."""

    def chain(model: str, short: bool) -> list[dict[str, Any]]:
        out, prompt = [], 10_000
        for k in range(15):
            tokens = {"input": prompt, "output": 2_000, "reasoning": 1_500}
            path = "/openrouter/api/v1/chat/completions"
            out.append(llm(10 + 60 * k, 5.0, model=model, path=path, tokens=tokens))
            prompt += 800 if short else 2_500
        return out

    def run(model: str, short: bool) -> list[str]:
        cell = {"agent": "terminus-2", "route": "openrouter", "model": model, "effort": "high"}
        ex = export(model=model, route="openrouter", jobs=busy_jobs(1200))
        return [f["code"] for f in check_episode(inputs(chain(model, short), cell=cell, export=ex),
                                                 Thresholds())["flags"]]  # fmt: skip

    assert "state_retention" in run("z-ai/glm-5.3", short=True)
    assert "state_retention" not in run("z-ai/glm-5.3", short=False)
    assert "state_retention" in run("deepseek/deepseek-v4.1-flash", short=False)
    assert "state_retention" not in run("deepseek/deepseek-v4.1-flash", short=True)
    assert "state_retention" not in run("google/gemini-4-carbon", short=True)  # signature
