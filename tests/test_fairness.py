"""The per-batch fairness and health checker (nasbench/scoring/fairness.py,
notes/fairness_checker.md): each flag on a minimal synthetic episode, the clean case, the
within-batch outliers, reviews, the report gate, the batch loader and collector, the script,
and (when the historical batches are on disk) the known problems of the pilots."""

from __future__ import annotations

import glob
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from nasbench.roster import roster
from nasbench.scoring.fairness import (
    BatchFairness,
    EpisodeInputs,
    Thresholds,
    check_batch,
    check_episode,
    llm_calls,
    load_review,
    review_status,
    row_view,
    terminus_waits,
    wait_chains,
)
from nasbench.scoring.fairness_data import (
    check_and_store,
    collect,
    compact_trigger,
    load_batch,
    native_compactions,
)
from nasbench.scoring.report import UnreviewedFairnessError, load_rows

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 11, 13, 6, 0, tzinfo=UTC)
T = Thresholds()


def iso(at_s: float) -> str:
    return (T0 + timedelta(seconds=at_s)).isoformat(timespec="milliseconds")


def llm(at_s: float, latency_s: float = 5.0, **extra: Any) -> dict[str, Any]:
    tokens = {"input": 10_000, "cached_read": 9_000, "cache_write": 0, "output": 500,
              "reasoning": 200}  # fmt: skip
    tokens |= extra.pop("tokens", {})
    record = {"ts": iso(at_s), "kind": "llm", "path": "/anthropic/v1/messages", "status": 200,
              "latency_s": latency_s, "model": "claude-haiku-5-5", "tokens": tokens,
              "stop_reason": "end_turn", "violation": None}  # fmt: skip
    return record | extra


def nas(at_s: float, op: str = "info", latency_s: float = 0.3, **extra: Any) -> dict[str, Any]:
    return {"ts": iso(at_s), "kind": "nas", "path": f"/nas/v1/{op}", "status": 200,
            "latency_s": latency_s, "violation": None} | extra  # fmt: skip


def export(
    wall_s: float = 1200,
    slots: int = 1,
    jobs: list[dict[str, Any]] | None = None,
    finals: list[dict[str, Any]] | None = None,
    **episode: Any,
) -> dict[str, Any]:
    base = {"episode_id": "ep-1", "task": "minparams", "model": "claude-haiku-5-5",
            "route": "anthropic", "effort": "high", "slots": slots,
            "meta": {"agent": "terminus-2", "batch": "b", "trial": "b-u000-a1"},
            "started_utc": iso(0), "deadline_utc": iso(wall_s), "closed_utc": iso(wall_s),
            "close_reason": "deadline"}  # fmt: skip
    if finals is None:
        finals = [{"spec_hash": "h", "params": 20_000_000, "predicted_delta": -0.004,
                   "predicted_pass_prob": 0.7}]  # fmt: skip
    return {"episode": base | episode, "jobs": jobs or [], "finals": finals, "stats": {},
            "gateway": {}}  # fmt: skip


def busy_jobs(wall_s: float, slots: int = 1) -> list[dict[str, Any]]:
    start = T0.timestamp()
    return [{"submitted": start, "first_dispatched": start + 1, "finished": start + wall_s}
            for _ in range(slots)]  # fmt: skip


CELL = {"agent": "terminus-2", "route": "anthropic", "model": "claude-haiku-5-5", "effort": "high"}


def inputs(*args: list[dict[str, Any]], **changes: Any) -> EpisodeInputs:
    """A clean 20-minute Terminus-2 episode, 1 slot always busy, a call every 60 s (records from
    the one positional argument, if given)."""
    records = args[0] if args else changes.pop("records", [llm(10 + 60 * k) for k in range(19)])
    base: dict[str, Any] = {
        "batch": "b", "trial": "b-u000-a1", "episode_id": "ep-1", "cell": dict(CELL),
        "export": export(jobs=busy_jobs(1200)), "records": records,
        "result": {"trial": "b-u000-a1", "status": "done", "exception": None,
                   "egress": {"requests": len(records or []), "flagged": False,
                              "flag_counts": {}}},
        "steps": [],
    }  # fmt: skip
    return EpisodeInputs(**(base | changes))


def codes(inp: EpisodeInputs, t: Thresholds = T) -> list[str]:
    return [f["code"] for f in check_episode(inp, t)["flags"]]


def test_a_clean_episode_has_no_flags() -> None:
    check = check_episode(inputs(), T)
    assert check["flags"] == []
    m = check["metrics"]
    assert m["answered_calls"] == 19 and m["later_reasoning_share"] == 1.0
    assert m["cache_share"] == 0.9 and m["slot_utilization_mid"] == 1.0
    assert m["slot_idle_on_llm"] == 0.0 and m["final_registered"]


def test_reasoning_absent_rare_and_models_without_reasoning() -> None:
    none = [llm(10 + 60 * k, tokens={"reasoning": 0}) for k in range(19)]
    assert codes(inputs(none)) == ["reasoning_absent"]
    # Gemini CLI before 8a993bf: reasoning on the first two calls, then none
    rare = [llm(10 + 60 * k, tokens={"reasoning": 300 if k < 2 else 0}) for k in range(19)]
    check = check_episode(inputs(rare), T)
    assert [f["code"] for f in check["flags"]] == ["reasoning_rare"]
    assert "0 of 17 later calls" in check["flags"][0]["detail"]
    # reasoning text the endpoint did not count is reasoning
    unreported = [r | {"reasoning_reported": False} for r in none]
    assert codes(inputs(unreported)) == []
    # a model that takes no reasoning is not flagged
    plain = next(
        e for e in roster() if e.effort == "none" and e.usable and "openrouter" in e.routes
    )
    cell = {"agent": "terminus-2", "route": "openrouter", "model": plain.id, "effort": "none"}
    ex = export(jobs=busy_jobs(1200), model=plain.id, route="openrouter", effort="none")
    records = [r | {"model": plain.id} for r in none]
    assert codes(inputs(records, cell=cell, export=ex)) == []


def test_truncation_runaway_abnormal_and_parse_errors() -> None:
    records = [llm(10 + 60 * k) for k in range(19)]
    records[0] = llm(10, 329, tokens={"output": 128_000}, stop_reason="max_tokens")  # Haiku
    assert codes(inputs(records)) == ["output_truncated", "runaway_output"]
    records = [llm(10 + 60 * k) for k in range(19)]
    for k in (3, 9):
        records[k] = llm(10 + 60 * k, stop_reason="MALFORMED_FUNCTION_CALL", tokens={"output": 0})
    assert codes(inputs(records)) == ["abnormal_finishes"]
    turns = [{"event": "turn", "outcome": "ok", "parse_error": "xml" if k % 3 == 0 else None,
              "lost": {"parse_error": int(k % 3 == 0)}} for k in range(19)]  # fmt: skip
    check = check_episode(inputs(terminus_events=turns), T)
    assert [f["code"] for f in check["flags"]] == ["parse_errors"]
    assert "{'xml': 7}" in check["flags"][0]["detail"]
    empty = [{"event": "turn", "outcome": "ok", "parse_error": "empty" if k < 4 else None,
              "lost": {"parse_error": int(k < 4)}} for k in range(19)]  # fmt: skip
    assert codes(inputs(terminus_events=empty)) == ["parse_errors", "empty_replies"]


def test_refusals_are_counted_by_their_category() -> None:
    """Review e2ereview: Opus 5.5's 44 refusals in e2e-3h had no logged category."""
    details = {"type": "refusal", "category": "reasoning_extraction", "explanation": "e"}
    records = [llm(10 + 60 * k) for k in range(19)]
    for k in (2, 3, 4):
        records[k] = llm(10 + 60 * k, stop_reason="refusal", tokens={"output": 0})
    records[2] |= {"stop_details": details}
    records[3] |= {"stop_details": details | {"category": None}}
    check = check_episode(inputs(records), T)
    assert check["metrics"]["refusal_categories"] == {
        "reasoning_extraction": 1,
        "none": 1,
        "unknown": 1,
    }
    (flag,) = [f for f in check["flags"] if f["code"] == "abnormal_finishes"]
    assert "refusal categories" in flag["detail"] and "reasoning_extraction" in flag["detail"]
    assert check_episode(inputs(), T)["metrics"]["refusal_categories"] == {}


def test_lost_time_void_rule_and_warning() -> None:
    # Hydrogen in gpupilots-gpu: a 316 s provider error in a 20-minute episode
    records = [llm(10 + 60 * k) for k in range(19)]
    records[1] = llm(70, 316, stop_reason="error", tokens={"output": 0, "input": 0})
    check = check_episode(inputs(records), T)
    assert "void_rule" in [f["code"] for f in check["flags"]]
    assert check["metrics"]["provider_error_seconds"] == 316.0
    # 4-hour episode: 400 s lost is above the warning (2.5%, 360 s), below the void limit (720 s)
    long = [llm(10 + 600 * k) for k in range(24)]
    long[2] = llm(1210, 400, status=502, error="upstream unreachable", tokens={"input": 0})
    long[3] = llm(1620)
    ex = export(wall_s=14_400, jobs=busy_jobs(14_400))
    check = check_episode(inputs(long, export=ex), T)
    assert [f["code"] for f in check["flags"]] == ["lost_time"]


def terminus_step(at_s: float, keystrokes: str, duration: float) -> dict[str, Any]:
    call = {"arguments": {"keystrokes": keystrokes, "duration": duration}}
    return {"source": "agent", "timestamp": iso(at_s), "tool_calls": [call]}


def wait_polls(start: float, end: float) -> list[dict[str, Any]]:
    out, at = [], start
    while at < end:
        span = min(55.0, end - at)
        out.append(nas(at, "wait", span))
        at += span + 0.3
    return out


def test_terminus_waits_returning_early_are_flagged() -> None:
    # The reply from the call at 100-105 typed `nas wait --timeout 300` for 180 s; Terminus-2
    # before 8103680 handed control back 3 s later while the wait was still polling.
    early = [llm(100), llm(108), llm(400)] + wait_polls(105.5, 405)
    steps = [terminus_step(107.9, "nas wait --all --timeout 300\n", 180)]
    check = check_episode(inputs(early, steps=steps), T)
    assert "wait_early_return" in [f["code"] for f in check["flags"]]
    assert check["metrics"]["early_returns"] == 1
    # Blocking: control came back after the duration (the wait runs on: the model's own limit).
    ok = [llm(100), llm(286), llm(600)] + wait_polls(105.5, 405)
    steps = [terminus_step(285.9, "nas wait --all --timeout 300\n", 180)]
    assert terminus_waits(llm_calls(ok), wait_chains(ok), steps, None, T)["early_returns"] == 0
    # A wait with nothing left to wait for returns at once: not early.
    done = [llm(100), llm(108), llm(400), nas(105.5, "wait", 0.5)]
    steps = [terminus_step(107.9, "nas wait --all --timeout 300\n", 180)]
    assert terminus_waits(llm_calls(done), wait_chains(done), steps, None, T)["early_returns"] == 0
    # A wait sent to the background is the model's choice.
    steps = [terminus_step(107.9, "nas wait --all --timeout 300 &\n", 180)]
    assert (
        terminus_waits(llm_calls(early), wait_chains(early), steps, None, T)["blocking_waits"] == 0
    )
    # A foreground sleep cut short.
    slept = [llm(100), llm(108)]
    steps = [terminus_step(107.9, "sleep 60; nas jobs\n", 70)]
    assert terminus_waits(llm_calls(slept), [], steps, None, T)["early_returns"] == 1


def test_native_wait_overlaps() -> None:
    records = [llm(100), llm(110), llm(400)] + wait_polls(105, 300)
    cell = CELL | {"agent": "claude-code"}
    ex = export(jobs=busy_jobs(1200), meta={"agent": "claude-code"})
    args: dict[str, Any] = {"command": "nas wait --all --timeout 300"}
    step = {"source": "agent", "tool_calls": [{"arguments": args}]}
    assert "wait_early_return" in codes(inputs(records, cell=cell, export=ex, steps=[step]))
    args["run_in_background"] = True
    assert "wait_early_return" not in codes(inputs(records, cell=cell, export=ex, steps=[step]))
    # soak-r2 SOAK-R2-1 (ep-db795d8a934c): a fast model's call fell in the 1.8-s gap between
    # one `nas wait` command's last poll and the next command's first; the two merged into one
    # chain, and the call looked like an early return. A call counts only while a poll is in
    # flight (or one starts before its reply arrived).
    two = [llm(100), *wait_polls(105, 300), llm(300.6, 1.1)]
    two += [*wait_polls(301.9, 480), llm(481)]
    chains = wait_chains(two)
    assert len(chains) == 2 or chains[0].polls == len(wait_polls(105, 300) + wait_polls(301.9, 480))
    del args["run_in_background"]
    check = check_episode(inputs(two, cell=cell, export=ex, steps=[step]), T)
    assert check["metrics"]["wait_overlaps"] == 0 and "wait_early_return" not in [
        f["code"] for f in check["flags"]
    ]
    # ... and a real early return names the chain and the call
    check = check_episode(inputs(records, cell=cell, export=ex, steps=[step]), T)
    flag = next(f for f in check["flags"] if f["code"] == "wait_early_return")
    assert "LLM call at 06:01:50" in flag["detail"]
    # Codex's exec tool yields by design: a note, not a flag.
    codex = CELL | {"agent": "codex"}
    check = check_episode(
        inputs(records, cell=codex, export=export(jobs=busy_jobs(1200), meta={"agent": "codex"})),
        T,
    )
    assert "wait_early_return" not in [f["code"] for f in check["flags"]]
    assert any("yield by design" in n for n in check["notes"])


def test_idle_slots_queue_cache_and_compaction() -> None:
    # Slow calls back to back with nothing running: every slot idle while the model thinks.
    slow = [llm(5 + 100 * k, 95) for k in range(12)]
    check = check_episode(inputs(slow, export=export(jobs=[])), T)
    assert "idle_slots_on_llm" in [f["code"] for f in check["flags"]]
    # ... but a 5-minute smoke has no mid-episode window: not flagged.
    short = export(wall_s=300, jobs=[])
    assert "idle_slots_on_llm" not in codes(inputs(slow[:3], export=short))
    ex = export(jobs=busy_jobs(1200))
    ex["stats"] = {"starved_slot_fraction": 0.04, "max_dispatch_latency_s": 12.0}
    assert codes(inputs(export=ex)) == ["queue_wait"]
    cold = [llm(10 + 60 * k, tokens={"cached_read": 1000}) for k in range(19)]
    assert codes(inputs(cold)) == ["cache_low"]
    # Calls after long waits that rewrite the whole prompt (an expired cache).
    gaps = [llm(10 + 330 * k, tokens={"cached_read": 9_000 if k % 2 else 0}) for k in range(4)]
    gaps += [llm(1100 + k, tokens={"cached_read": 9_000}) for k in range(8)]
    gaps[2]["tokens"]["cached_read"] = 0
    gaps[3]["tokens"]["cached_read"] = 0
    assert "cache_rewrites" in codes(inputs(gaps), Thresholds(cache_rewrites_max=1))
    big = [llm(10 + 60 * k, tokens={"input": 260_000, "cached_read": 250_000}) for k in range(19)]
    assert codes(inputs(big, compact_trigger=230_000)) == ["compaction"]
    summarized = [{"event": "summarize"}] + [{"event": "turn", "outcome": "ok"}] * 19
    assert codes(inputs(compact_trigger=230_000, terminus_events=summarized)) == ["compaction"]


def test_continuation_egress_policy_identity_and_final() -> None:
    hooks = [{"decision": "continue", "slept_s": 60 * 2**k, "k": k + 1} for k in range(4)]
    assert codes(inputs(hook_log=hooks)) == ["idle_backoff"]
    crash = [{"index": 0, "resumed": False, "return_code": 1, "seconds_left_at_end": 600}]
    assert codes(inputs(segments=crash)) == ["cli_crash"]
    flagged = inputs()
    assert flagged.result is not None
    flagged.result["egress"] = {"requests": 19, "flagged": True,
                                "flag_counts": {"routing_header": 2}}  # fmt: skip
    assert codes(flagged) == ["egress"]
    unlogged = inputs()
    assert unlogged.result is not None
    unlogged.result["egress"]["requests"] = 60
    assert codes(unlogged) == ["egress"]
    refused = [llm(10 + 60 * k) for k in range(19)]
    refused[4] = refused[4] | {"status": 400, "violation": "model: not allowed"}
    assert codes(inputs(refused)) == ["gateway_violations"]
    other = [llm(10 + 60 * k) for k in range(19)]
    other[5]["model"] = "claude-opus-5-5"
    assert codes(inputs(other)) == ["model_mismatch"]
    assert codes(inputs(cell=CELL | {"effort": "low"})) == ["model_mismatch"]
    assert codes(inputs(export=export(jobs=busy_jobs(1200), finals=[]))) == ["no_final"]
    bare = export(jobs=busy_jobs(1200), finals=[{"params": 1, "predicted_delta": 0.0}])
    assert codes(inputs(export=bare)) == ["final_without_prediction"]
    failed = inputs()
    assert failed.result is not None
    failed.result["status"] = "interrupted"
    assert codes(failed) == ["trial_status"]
    assert codes(inputs(export=None)) == ["missing_export"]
    assert codes(inputs(records=None))[0] == "missing_gateway_log"


# --- hardening round 1 (faults-r1, fairness-r1) --------------------------------------------------


def proxy_line(
    end_s: float, uri: str, status: int, rt: float, ua: str = "nas-cli/1"
) -> dict[str, Any]:
    t = T0.timestamp() + end_s
    return {"t": f"{t:.3f}", "uri": uri, "status": str(status), "rt": f"{rt:.3f}", "ua": ua}


def test_calls_cut_before_the_gateway_log_are_flagged_and_lost_time() -> None:
    """faults-r1 F3: two `nas wait` polls cut by a gateway stop and a SIGKILL failed at the proxy
    (500 after 9.9 s and 20.2 s) and never reached the gateway's log."""
    records = [llm(10 + 60 * k) for k in range(19)] + [nas(400.0, "wait", 55.0)]
    proxy = [
        proxy_line(400.1 + 55.0, "/nas/v1/wait", 200, 55.1),  # logged: matched
        proxy_line(709.9, "/nas/v1/wait", 500, 9.9),
        proxy_line(910.2, "/nas/v1/wait", 500, 20.2),
        proxy_line(911.0, "/healthz", 500, 20.0, ua="nasbench-egress-watch"),  # harness check
    ]
    check = check_episode(inputs(records, proxy_requests=proxy), T)
    flags = {f["code"]: f["detail"] for f in check["flags"]}
    assert "proxy_unlogged_failures" in flags and "2 requests" in flags["proxy_unlogged_failures"]
    assert check["metrics"]["proxy_unlogged_lost_s"] == 30.1
    assert check["metrics"]["lost_seconds"] == 30.1


def test_egress_outages_count_as_lost_time_with_their_scope() -> None:
    """faults-r1 F5: a frozen proxy (3 of 10 minutes) counts in the void rule; the egress flag
    reports the outage seconds and scope, not only event counts."""
    events = [
        {"event": "egress_outage_start", "start": T0.timestamp() + 300, "scope": "proxy"},
        {"event": "egress_outage_end", "start": T0.timestamp() + 300, "seconds": 180.0,
         "scope": "proxy"},
        {"event": "egress_outage_end", "start": T0.timestamp() + 900, "seconds": 30.0,
         "scope": "gateway"},
    ]  # fmt: skip
    check = check_episode(inputs(egress_events=events), T)
    flags = {f["code"]: f["detail"] for f in check["flags"]}
    assert "proxy outages 180 s (longest 180 s)" in flags["egress"]
    assert "gateway outages 30 s" in flags["egress"]
    assert check["metrics"]["egress_outage_lost_s"] == 180.0  # the gateway's: its heartbeat
    assert "void_rule" in flags and "egress proxy outages 180 s" in flags["void_rule"]


def test_failed_calls_are_not_empty_replies_and_faulted_waits_not_early() -> None:
    """faults-r1 F10: a cut call with an estimated usage is not the model's empty reply, and a
    wait the broker's crash cut short is lost time, not an early return."""
    cut = [llm(10 + 60 * k) for k in range(19)]
    for k in (3, 6, 9, 12):
        cut[k] = cut[k] | {"error": "upstream stream broke (ReadError)", "tokens": {
            "input": 9_000, "output": 0}}  # fmt: skip
    assert "empty_replies" not in codes(inputs(cut))
    hung = [llm(100), llm(110), llm(400), nas(105, "wait", 120.0, status=504,
            error="broker timed out", wait_poll_s=55.0)]  # fmt: skip
    cell = CELL | {"agent": "claude-code"}
    ex = export(jobs=busy_jobs(1200), meta={"agent": "claude-code"})
    step = {"source": "agent", "tool_calls": [{"arguments": {"command": "nas wait --all"}}]}
    check = check_episode(inputs(hung, cell=cell, export=ex, steps=[step]), T)
    assert "wait_early_return" not in [f["code"] for f in check["flags"]]
    assert check["metrics"]["faulted_waits"] == 1


def test_codex_websockets_and_the_gemini_hop_rewrites() -> None:
    """faults-r1 F5 (checker metrics): Codex's WebSocket is one proxy request but one gateway
    record per response; the Gemini route logs its OpenRouter hop's pins with a prefix."""
    from nasbench.scoring.fairness import reasoning_metrics

    ws = [llm(10 + 60 * k) | {"transport": "ws"} for k in range(19)]
    sockets = inputs(ws)
    assert sockets.result is not None
    sockets.result["egress"] = {"requests": 1, "websockets": 1, "flagged": False}
    check = check_episode(sockets, T)
    assert check["metrics"]["proxy_unlogged"] == 0 and "egress" not in codes(sockets)
    hop = [llm(0) | {"rewrites": ["openrouter: reasoning: None -> {'effort': 'high'}"]}]
    assert reasoning_metrics(llm_calls(hop), 3)["effort_pinned_calls"] == 1
    tier = [llm(0) | {"rewrites": ["removed speed", "removed verbosity"]}]
    assert reasoning_metrics(llm_calls(tier), 3)["effort_pinned_calls"] == 1


def test_within_batch_outliers_per_harness() -> None:
    batch = [
        inputs(
            episode_id=f"ep-{k}",
            trial=f"b-u{k:03d}-a1",
            records=[llm(10 + 60 * j) for j in range(19)],
        )
        for k in range(6)
    ]
    batch[5].records = batch[5].records or []
    batch[5].records[3:4] = [  # two 429s, then an answer: 40 s lost (3.3%), below the warning
        llm(190, 0.3, status=429, error="rate limited", tokens={"input": 0}),
        llm(205, 0.3, status=429, error="rate limited", tokens={"input": 0}),
        llm(230),
    ]
    check = check_batch("b", batch, T)
    flagged = {
        e: [f["code"] for f in c["flags"]] for e, c in check["episodes"].items() if c["flags"]
    }
    assert flagged == {"ep-5": ["outlier:lost_fraction"]}
    assert check["summary"] == {
        "episodes": 6,
        "flagged": 1,
        "by_code": {"outlier:lost_fraction": 1},
    }
    # Fewer episodes than outlier_min_episodes: no outlier test.
    assert check_batch("b", batch[3:], T)["summary"]["flagged"] == 0


def test_thresholds_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "t.toml"
    path.write_text("[thresholds]\nreasoning_share_min = 0.5\nresumes_max = 1\n")
    t = Thresholds.from_toml(path)
    assert t.reasoning_share_min == 0.5 and t.resumes_max == 1 and t.outlier_z == T.outlier_z
    path.write_text("[thresholds]\nno_such = 1\n")
    with pytest.raises(ValueError, match="unknown"):
        Thresholds.from_toml(path)
    path.write_text("[thresholds]\nresumes_max = 1.5\n")
    with pytest.raises(ValueError, match="integer"):
        Thresholds.from_toml(path)


def test_reviews_cover_flags_by_episode_cell_and_prefix(tmp_path: Path) -> None:
    check = {"cell": CELL, "flags": [{"code": "reasoning_rare"}, {"code": "outlier:lost_fraction"}]}
    assert review_status("ep-1", None, {}) == ("unchecked", [], [])
    assert review_status("ep-1", {"cell": CELL, "flags": []}, {}) == ("ok", [], [])
    state, open_codes, _ = review_status(
        "ep-1", check, {"ep-1": {"flags": ["reasoning_rare"], "note": "n"}}
    )
    assert (state, open_codes) == ("unreviewed", ["outlier:lost_fraction"])
    cell = "cell:terminus-2/anthropic/claude-haiku-5-5/high"
    review = {cell: {"flags": ["reasoning_rare", "outlier"], "note": "model chooses"}}
    assert review_status("ep-1", check, review) == ("reviewed", [], ["model chooses"])
    assert review_status("ep-1", check, {"ep-1": {"flags": ["*"], "note": "ok"}})[0] == "reviewed"
    path = tmp_path / "FAIRNESS_REVIEW.json"
    path.write_text(json.dumps({"ep-1": {"flags": ["x"], "note": " "}}))
    with pytest.raises(ValueError, match="note"):
        load_review(path)
    path.write_text(json.dumps({"ep-1": {"flags": [], "note": "why"}}))
    with pytest.raises(ValueError, match="flag codes"):
        load_review(path)


def score_row(episode_id: str, batch: str = "b") -> dict[str, Any]:
    return {"batch": batch, "episode_id": episode_id, "task": "minparams",
            "status": "no_final", "pilot": False, "unit": None,
            "infra": {"void_reasons": []}, "trial": episode_id}  # fmt: skip


def test_report_gate_needs_a_check_and_reviews(tmp_path: Path) -> None:
    scores = tmp_path / "b.jsonl"
    scores.write_text("".join(json.dumps(score_row(e)) + "\n" for e in ("ep-1", "ep-2")))
    clean = {"cell": CELL, "flags": []}
    flagged = {"cell": CELL, "flags": [{"code": "wait_early_return", "detail": "d"}]}
    check = {"episodes": {"ep-1": clean, "ep-2": flagged}}
    with pytest.raises(UnreviewedFairnessError, match="no fairness check"):
        load_rows([scores], fairness={})
    with pytest.raises(UnreviewedFairnessError, match="ep-2: wait_early_return"):
        load_rows([scores], fairness={"b": BatchFairness(check, {})})
    review = {"ep-2": {"flags": ["wait_early_return"], "note": "harness fixed, rerun"}}
    selection = load_rows([scores], fairness={"b": BatchFairness(check, review)})
    assert len(selection.rows) == 2
    assert any("fairness flags reviewed ep-2: harness fixed" in n for n in selection.notes)
    # a voided episode needs no review
    selection = load_rows([scores], {"ep-2": "infra"}, fairness={"b": BatchFairness(check, {})})
    assert [r["episode_id"] for r in selection.rows] == ["ep-1"]
    # --keep-flagged leaves the void rule's own flag to the void gate
    void_flag = {"cell": CELL, "flags": [{"code": "void_rule", "detail": "d"}]}
    gate = {"b": BatchFairness({"episodes": {"ep-1": clean, "ep-2": void_flag}}, {})}
    assert len(load_rows([scores], keep_flagged=True, fairness=gate).rows) == 2
    view = row_view(check, "ep-2", review)
    assert view["status"] == "reviewed" and view["flags"] == ["wait_early_return"]


def write_batch(root: Path, batch: str = "fb") -> Path:
    """A batch directory as run_matrix leaves it: two trials, one with a pre-fix early wait."""
    batch_dir = root / batch
    data = batch_dir / "episodes"
    data.mkdir(parents=True)
    manifest = {"context_policy": {"triggers": {"terminus-2": 230_000}}}
    (batch_dir / "manifest.json").write_text(json.dumps(manifest))
    results = []
    for k, early in enumerate((False, True)):
        trial = f"{batch}-u{k:03d}-a1"
        episode_id = f"ep-{k}"
        nas_dir = batch_dir / "trials" / trial / "agent" / "nas"
        nas_dir.mkdir(parents=True)
        (nas_dir / "episode.jsonl").write_text(json.dumps({"episode_id": episode_id}) + "\n")
        records = [llm(10 + 60 * j) for j in range(19)]
        steps: list[dict[str, Any]] = []
        if early:
            # (the reply of the call at 108 ran a 300-s command until 399.9, and calls go on
            # every 60 s to the deadline: no host silence, soak-r7 SOAK-R7-2)
            records = [llm(100), llm(108), llm(400)] + wait_polls(105.5, 405)
            records += [llm(460 + 60 * j) for j in range(13)]
            steps = [
                terminus_step(107.9, "nas wait --all --timeout 300\n", 180),
                terminus_step(399.9, "python3 train.py\n", 300),
            ]
        traj = {"steps": steps}
        (nas_dir.parent / "trajectory.json").write_text(json.dumps(traj))
        ex = export(jobs=busy_jobs(1200), episode_id=episode_id)
        (data / f"{trial}.export.json").write_text(json.dumps(ex))
        (data / f"{trial}.gateway.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        results.append({"trial": trial, "cell": CELL, "status": "done", "exception": None,
                        "episode_id": episode_id,
                        "egress": {"requests": len(records), "flagged": False}})  # fmt: skip
    (batch_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    return batch_dir


def test_load_batch_check_and_store(tmp_path: Path) -> None:
    batch_dir = write_batch(tmp_path)
    loaded = load_batch(batch_dir)
    assert [i.episode_id for i in loaded] == ["ep-0", "ep-1"]
    assert loaded[0].compact_trigger == roster().get("claude-haiku-5-5").compact_at(230_000)
    check = check_and_store(batch_dir)
    assert check["summary"]["by_code"] == {"wait_early_return": 1}
    stored = json.loads((batch_dir / "FAIRNESS.json").read_text())
    assert stored["episodes"]["ep-1"]["flags"][0]["code"] == "wait_early_return"
    assert "wait_early_return" in (batch_dir / "FAIRNESS.md").read_text()
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    assert manifest["fairness"]["flagged_episodes"] == {"ep-1": ["wait_early_return"]}
    assert BatchFairness.load(batch_dir).status("ep-1")[0] == "unreviewed"


def test_compaction_trigger_and_native_compactions(tmp_path: Path) -> None:
    cell = {"agent": "terminus-2", "route": "openai", "model": "o3", "effort": "high"}
    by_cell = {"context_policy": {"compact_at": {"terminus-2__openai__o3__high": 170_000}}}
    assert compact_trigger(by_cell, cell) == 170_000
    native = {"context_policy": {"triggers": {"codex": "CLI default"}}}
    assert compact_trigger(native, cell | {"agent": "codex"}) is None
    sessions = tmp_path / "sessions" / "projects"
    sessions.mkdir(parents=True)
    (sessions / "s.jsonl").write_text('{"type":"system","subtype":"compact_boundary"}\n{}\n')
    assert native_compactions("claude-code", tmp_path) == 1
    assert native_compactions("terminus-2", tmp_path) is None


def test_collect_from_the_broker_then_check(tmp_path: Path) -> None:
    """End to end with a real (in-process) broker export: collect, then check."""
    from nasbench.broker.testing import Harness, toy_spec
    from nasbench.scoring.admin import InProcessAdmin

    h = Harness()
    episode_id, _ = h.episode(slots=1, wallclock_sec=1200, meta={"agent": "terminus-2"})
    h.agent(episode_id, "submit", specs=[toy_spec(d_model=256)], seeds=[0])
    h.run(600)
    h.agent(episode_id, "final_set", spec=toy_spec(d_model=256), predicted_delta=0.001,
            predicted_pass_prob=0.6)  # fmt: skip
    h.run(700)
    batch_dir = tmp_path / "hb"
    nas_dir = batch_dir / "trials" / "hb-u000-a1" / "agent" / "nas"
    nas_dir.mkdir(parents=True)
    (nas_dir / "episode.jsonl").write_text(json.dumps({"episode_id": episode_id}) + "\n")
    admin = InProcessAdmin(h.broker)
    start = h.admin("export", episode_id=episode_id)["episode"]["started_utc"]
    t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
    log = "".join(
        json.dumps(llm(0) | {"ts": (t0 + timedelta(seconds=10 + 60 * k)).isoformat()}) + "\n"
        for k in range(19)
    ).encode()
    failed = collect(batch_dir, lambda e: admin.call("export", {"episode_id": e}), lambda e: log)
    assert failed == []
    assert (batch_dir / "episodes" / "hb-u000-a1.export.json").exists()
    check = check_and_store(batch_dir)
    episode = check["episodes"][episode_id]
    assert episode["metrics"]["final_registered"] and episode["metrics"]["jobs"] == 1
    assert any("not in the roster" in n for n in episode["notes"])  # the harness's test model

    # A failing fetch is reported per trial, not raised.
    def broken(_: str) -> dict[str, Any]:
        raise RuntimeError("broker down")

    assert collect(batch_dir, broken, lambda e: None, refresh=True, log=lambda _: None) == [
        "hb-u000-a1"
    ]


def _script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fairness_check", ROOT / "scripts" / "fairness_check.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_check_review_and_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _script()
    write_batch(tmp_path)
    runs = ["--runs-dir", str(tmp_path)]
    assert script.main(["fb", *runs]) == 3  # one flagged episode, not reviewed
    out = capsys.readouterr().out
    assert "wait_early_return" in out and "1 flagged episodes are neither" in out
    assert script.main(["review", "fb", "ep-9", "--flags", "*", "--note", "x", *runs]) == 2
    note = "pre-8103680 harness bug; the unit is rerun"
    assert (
        script.main(["review", "fb", "ep-1", "--flags", "wait_early_return", "--note", note, *runs])
        == 0
    )
    assert script.main(["status", "fb", *runs]) == 0
    assert note in capsys.readouterr().out
    review = json.loads((tmp_path / "fb" / "FAIRNESS_REVIEW.json").read_text())
    assert review["ep-1"]["flags"] == ["wait_early_return"]


HISTORY = ROOT / "runs" / "gpupilots-gpu" / "trials"
SCRATCH = [Path(p) for p in sorted(glob.glob(str(ROOT / "scratch" / "*" / "data")))]


@pytest.mark.skipif(not HISTORY.exists() or not SCRATCH, reason="historical batches not on disk")
def test_known_historical_problems_are_flagged() -> None:
    """The pilots' known problems (notes/fairness_checker.md 4), from the batches on disk."""

    def flags(batch: str) -> dict[str, list[str]]:
        check = check_batch(batch, load_batch(ROOT / "runs" / batch, SCRATCH))
        return {
            c["trial"][-8:]: [f["code"] for f in c["flags"]] for c in check["episodes"].values()
        }

    gpu = flags("gpupilots-gpu")
    assert {"output_truncated", "runaway_output"} <= set(gpu["-u007-a1"])  # Haiku's 128K reply
    assert "void_rule" in gpu["-u012-a1"]  # Hydrogen's 316 s provider error
    assert "reasoning_rare" in gpu["-u004-a1"]  # Gemini CLI before 8a993bf
    terminus = [k for k, v in gpu.items() if "wait_early_return" in v]
    assert len(terminus) == 10  # every Terminus-2 cell before 8103680
    assert "reasoning_rare" in flags("pilot-mock-b")["-u000-a1"]
    for clean in ("gemini-route-g1", "gemini-route-g2", "roster-mock-rerun-b"):
        assert not any(flags(clean).values()), clean


def _run_matrix() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_matrix_script", ROOT / "scripts" / "run_matrix.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_matrix_checks_the_batch_at_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from types import SimpleNamespace

    run_matrix = _run_matrix()
    batch_dir = write_batch(tmp_path)
    stored = {p.name: p.read_bytes() for p in (batch_dir / "episodes").iterdir()}
    for path in (batch_dir / "episodes").iterdir():
        path.unlink()
    trial_of = {"ep-0": "fb-u000-a1", "ep-1": "fb-u001-a1"}

    class Admin:
        def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
            assert op == "export"
            return json.loads(stored[f"{trial_of[payload['episode_id']]}.export.json"])

    def log_of(episode_id: str) -> bytes:
        return stored[f"{trial_of[episode_id]}.gateway.jsonl"]

    def logs() -> Any:
        return log_of

    def connect(target: str) -> Admin:
        return Admin()

    monkeypatch.setattr(run_matrix, "connect", connect)
    monkeypatch.setattr(run_matrix, "modal_log_reader", logs)
    config = SimpleNamespace(admin="modal", batch="fb")
    with caplog.at_level("INFO", logger="run_matrix"):
        run_matrix.fairness_check(config, batch_dir)
    assert sorted(p.name for p in (batch_dir / "episodes").iterdir()) == sorted(stored)
    assert json.loads((batch_dir / "manifest.json").read_text())["fairness"]["flagged"] == 1
    assert "must be reviewed or voided" in caplog.text

    def down(target: str) -> Any:
        raise RuntimeError("no Modal token")

    monkeypatch.setattr(run_matrix, "connect", down)
    run_matrix.fairness_check(config, batch_dir)  # logged, never raised
    assert "fairness check failed" in caplog.text


def test_egress_retries_and_native_tool_limits() -> None:
    passed = inputs(episode_log=[{"event": "egress_check", "ok": False},
                                 {"event": "egress_check", "ok": True}])  # fmt: skip
    assert codes(passed) == []
    failed = inputs(episode_log=[{"event": "egress_check", "ok": False}])
    assert codes(failed) == ["egress"]
    records = [llm(100), llm(110), llm(400)] + wait_polls(105, 300)
    cell = CELL | {"agent": "claude-code"}
    ex = export(jobs=busy_jobs(1200), meta={"agent": "claude-code"})
    args = {"command": "nas wait --all --timeout 300", "timeout": 60_000}  # the model's limit
    step = {"source": "agent", "tool_calls": [{"arguments": args}]}
    assert "wait_early_return" not in codes(inputs(records, cell=cell, export=ex, steps=[step]))


# --- hardening round 2 -----------------------------------------------------------------------

FIXTURES = ROOT / "tests" / "fixtures"


def test_the_u004_dead_llm_loop_is_flagged_even_with_an_early_final() -> None:
    """fairness-r2 FR2-1: ep-762e41c1713a (Terminus-2 + Command A Plus) lost every call after
    turn 2 to a history-format 400; with an early final the checker said nothing. Now
    `llm_failures` goes to review whatever the void rule says, with the error text."""
    (inp,) = load_batch(FIXTURES / "roster-mock-rerun")
    assert inp.export is not None
    inp.export["finals"] = [
        {"spec_hash": "h", "params": 20_000_000, "predicted_delta": -0.004,
         "predicted_pass_prob": 0.6, "set": T0.timestamp()}
    ]  # fmt: skip
    check = check_episode(inp, T)
    flags = {f["code"]: f["detail"] for f in check["flags"]}
    assert "llm_failures" in flags and "void_rule" in flags
    assert "must have non-empty content or tool calls" in flags["llm_failures"]
    assert "consecutive failed LLM calls" in flags["llm_failures"]
    m = check["metrics"]
    assert m["llm_error_backoff_s"] >= 60 and m["max_failed_run"] >= 10
    assert m["tail_answered_calls"] == 0


def test_llm_failure_rules_each_fire_alone() -> None:
    bad: dict[str, Any] = {"status": 400, "error": "Provider returned error"}
    # 10 consecutive failures in the middle, answered calls before and after
    run = [llm(10 + 15 * k) for k in range(30)] + [llm(500 + k, 0.2, **bad) for k in range(10)]
    run += [llm(600 + 30 * k) for k in range(18)]
    assert "llm_failures" in codes(inputs(run))  # 10 of 58 failed (17%), but 10 in a row
    assert "llm_failures" not in codes(inputs(run[:30] + run[31:]))  # 9 in a row
    # a failed share above 20% (no long run)
    no_change: dict[str, Any] = {}
    mixed = [llm(10 + 40 * k, **(bad if k % 4 == 0 else no_change)) for k in range(28)]
    assert "llm_failures" in codes(inputs(mixed))
    # Terminus backoff of at least 60 s (two attempts of one turn: 30 + 60 s)
    events = [{"event": "llm_error", "failures": k, "error": "x"} for k in (1, 2)]
    assert "llm_failures" in codes(inputs(terminus_events=events))
    assert "llm_failures" not in codes(inputs(terminus_events=events[:1]))


def test_state_disabled_is_flagged() -> None:
    note = {"refused": "BadRequestError: invalid signature", "failures": 3, "disabled": True}
    events = [{"event": "turn", "outcome": "ok", "calls": [{"outcome": "ok", "state": note}]}]
    check = check_episode(inputs(terminus_events=events), T)
    assert "state_disabled" in [f["code"] for f in check["flags"]]
    assert check["metrics"]["state_refusals"] == 1


def test_clients_other_than_the_harness_and_harness_aborts() -> None:
    """security-r2 SEC-R2-4: the checker shows calls from other clients and the harness
    client's own aborts that no CLI restart explains (a forged User-Agent would show here)."""
    cell = CELL | {"agent": "claude-code"}
    ex = export(jobs=busy_jobs(1200), meta={"agent": "claude-code"})
    cli = "claude-cli/2.1.322 (external, sdk-cli)"
    records = [llm(10 + 60 * k, user_agent=cli) for k in range(19)]
    assert codes(inputs(records, cell=cell, export=ex)) == []
    script = records + [llm(500, 60, status=499, error="client disconnected",
                            user_agent="python-httpx/0.28.1")]  # fmt: skip
    found = codes(inputs(script, cell=cell, export=ex))
    assert "non_harness_client" in found and "harness_aborts" not in found
    aborted = records + [llm(500, 60, status=499, error="client disconnected", user_agent=cli)]
    assert "harness_aborts" in codes(inputs(aborted, cell=cell, export=ex))
    # ... unless a CLI segment ended then (the CLI was restarted), or at the deadline
    segments = [{"ended_unix": T0.timestamp() + 562.0, "resumed": False, "return_code": 0}]
    assert "harness_aborts" not in codes(inputs(aborted, cell=cell, export=ex, segments=segments))
    late = records + [llm(1150, 45, status=499, error="client disconnected", user_agent=cli)]
    assert "harness_aborts" not in codes(inputs(late, cell=cell, export=ex))


def test_a_late_deadline_close_is_a_host_clock_flag() -> None:
    late = export(jobs=busy_jobs(1200), closed_utc=iso(1200 + 95))
    check = check_episode(inputs(export=late), T)
    assert "host_clock" in [f["code"] for f in check["flags"]]
    assert check["metrics"]["close_late_s"] == 95.0
    # 10 s since faults-r6 FR6-5 (was 60 s: a close 30 s late passed)
    assert codes(inputs(export=export(jobs=busy_jobs(1200), closed_utc=iso(1208)))) == []


def test_concurrency_prewarm_and_deadline_cut_metrics() -> None:
    records = [llm(10 + 60 * k) for k in range(19)]
    records += [llm(12, 4.0), llm(13, 1.0)]  # three at once around t = 13
    records += [llm(5, 0.1, tokens={"input": 2, "cached_read": 0, "output": 0})]  # prewarm
    records += [llm(15, 0.01, status=429, error="too many concurrent model calls")]
    cut = llm(1195, 5.0, status=499, error="client disconnected", usage_source="estimated",
              tokens={"input": 900_000, "cached_read": 0})  # fmt: skip
    check = check_episode(inputs([*records, cut]), T)
    m = check["metrics"]
    assert m["max_concurrent_llm"] == 3 and m["concurrency_refusals"] == 1
    assert m["prewarm_calls"] == 1 and m["empty_replies"] == 0
    assert m["llm_calls"] == len(records) and m["cut_at_deadline_calls"] == 1
    assert m["max_prompt_tokens"] == 10_000  # the cut call's prompt is left out


def test_claude_code_sleep_blocks_are_counted() -> None:
    cell = CELL | {"agent": "claude-code"}
    ex = export(jobs=busy_jobs(1200), meta={"agent": "claude-code"})
    text = "Blocked: sleep 300 ... use Monitor with an until-loop, or run_in_background"
    step = {"source": "agent", "observation": {"results": [{"content": text}]}}
    check = check_episode(inputs(cell=cell, export=ex, steps=[step]), T)
    assert "sleep_blocked" in [f["code"] for f in check["flags"]]
    assert check["metrics"]["sleep_blocked"] == 1


def test_a_proxy_trial_without_egress_files_is_flagged_log_lost(tmp_path: Path) -> None:
    """fairness-r2 FR2-7: a reaped dead host's trial had no egress directory (the proxy was
    terminated with its log) and the checker said nothing."""
    batch_dir = write_batch(tmp_path)
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    (batch_dir / "manifest.json").write_text(json.dumps(manifest | {"egress": {"mode": "proxy"}}))
    rows = [json.loads(x) for x in (batch_dir / "results.jsonl").read_text().splitlines()]
    rows[0].pop("egress")  # the host died: run_matrix never wrote the trial's egress summary
    (batch_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    loaded = {i.episode_id: i for i in load_batch(batch_dir)}
    assert loaded["ep-0"].egress_missing and not loaded["ep-1"].egress_missing
    check = check_episode(loaded["ep-0"], T)
    egress = next(f for f in check["flags"] if f["code"] == "egress")
    assert "access log was lost" in egress["detail"]


def test_compactions_are_counted_and_timed_per_episode(tmp_path: Path) -> None:
    """soak-r2 SOAK-R2-2: the per-episode compaction count and time reach the manifest's
    fairness block (and the report): Codex's from its session file's `compacted` lines."""
    from nasbench.scoring.fairness import manifest_block
    from nasbench.scoring.fairness_data import native_compaction_times

    sessions = tmp_path / "agent" / "sessions" / "2026"
    sessions.mkdir(parents=True)
    stamp = (T0 + timedelta(minutes=116.4)).isoformat().replace("+00:00", "Z")
    (sessions / "rollout.jsonl").write_text(
        json.dumps({"timestamp": stamp, "type": "compacted", "payload": {}}) + "\n"
    )
    times = native_compaction_times("codex", tmp_path / "agent")
    assert times == [pytest.approx((T0 + timedelta(minutes=116.4)).timestamp())]
    cell = CELL | {"agent": "codex", "route": "openai", "model": "gpt-6-luna"}
    ex = export(jobs=busy_jobs(1200), meta={"agent": "codex"})
    inp = inputs(cell=cell, export=ex, native_compactions=1, native_compaction_times=times)
    check = check_episode(inp, T)
    assert check["metrics"]["first_compaction_min"] == 116.4
    batch = check_batch("b", [inp], T)
    block = manifest_block(batch)
    assert block["compactions"]["ep-1"] == {
        "count": 1,
        "first_min": 116.4,
        "max_prompt_tokens": 10_000,
    }


# --- hardening round 4 -----------------------------------------------------------------------


def test_refusals_each_followed_by_a_cli_exit_are_flagged_with_the_counted_time() -> None:
    """faults-r4 FR4-1 (ep-c4a3e37023d7): Gemini CLI exited 144 on each reasoning-state 400; the
    checker raised only cli_crash / resumes. Now `llm_failures` names the 4xx-then-exit pairs
    and the harness time the round-4 void rule counts for them (about 325 s)."""
    found = {i.episode_id: i for i in load_batch(FIXTURES / "faults-r4-state")}
    check = check_episode(found["ep-c4a3e37023d7"], T)
    flags = {f["code"]: f["detail"] for f in check["flags"]}
    assert check["metrics"]["refusal_exits"] >= 9
    assert "CLI error exit" in flags["llm_failures"]
    assert "void_rule" in flags
    assert 315 <= check["metrics"]["harness_error_seconds"] <= 335
    terminus = check_episode(found["ep-b03ea63095e5"], T)
    assert terminus["metrics"]["refusal_exits"] == 0
    assert "void_rule" not in {f["code"] for f in terminus["flags"]}


def test_gemini_route_stateless_resends_are_counted_and_flagged() -> None:
    """faults-r4 FR4-1: the Gemini route resends a refused stateful call without its restored
    signatures (`gemini_relay.STATE_RESENT`); from 3 such calls the episode goes to review."""
    from nasbench.gateway.gemini_relay import STATE_RESENT

    resent: dict[str, Any] = {"rewrites": [f"{STATE_RESENT} (Corrupted thought signature)"]}
    records = [llm(10 + 60 * k, **(resent if k in (4, 9) else {})) for k in range(19)]
    check = check_episode(inputs(records), T)
    assert check["metrics"]["state_resends"] == 2 and "state_resent" not in codes(inputs(records))
    records[12]["rewrites"] = list(resent["rewrites"])
    assert "state_resent" in codes(inputs(records))


def test_each_harnesss_recovery_lag_after_a_shared_outage() -> None:
    """faults-r4 FR4-3: after a 529 outage Claude Code came back minutes after the other
    harnesses. The checker records each episode's provider-failure runs and, per batch, the lag
    of each harness's next answer behind the first answer on the route after the outage."""
    down: dict[str, Any] = {"status": 529, "latency_s": 0.4, "error": "Overloaded"}
    cc_ua: dict[str, Any] = {"user_agent": "claude-cli/2.1.322 (external, sdk-cli)"}
    t2_ua: dict[str, Any] = {"user_agent": "nasbench-terminus/1"}
    cc = [llm(10, **cc_ua)] + [llm(100 + 20 * k, **down, **cc_ua) for k in range(10)]
    cc += [llm(600, **cc_ua)]  # back 300 s after the others
    t2 = [llm(10, **t2_ua)] + [llm(100 + 30 * k, **down, **t2_ua) for k in range(7)]
    t2 += [llm(300, **t2_ua)]
    cc_cell = {**CELL, "agent": "claude-code"}
    batch = [
        inputs(cc, cell=cc_cell, episode_id="ep-cc", trial="b-u000-a1"),
        inputs(t2, episode_id="ep-t2", trial="b-u001-a1"),
    ]
    check = check_batch("b", batch, T)
    (outage,) = check["episodes"]["ep-cc"]["metrics"]["provider_outages"]
    assert outage["failures"] == 10 and outage["tail_gap_s"] == pytest.approx(319.6, abs=0.2)
    assert check["summary"]["recovery_lags_s"] == {"claude-code": [300.0], "terminus-2": [0.0]}
    assert check["summary"]["outage_tail_gaps_s"]["terminus-2"] == [pytest.approx(19.6, abs=0.2)]


def test_a_codex_switch_from_websocket_to_https_is_flagged_with_its_minute() -> None:
    """soak-r4 SOAK-R4-1 (ep-a5d2d328a99a): at 180.3 min the history resend after OpenAI's
    hourly socket close was over 2 MiB; Modal's ingress cut it (6 sockets, no call, closed by
    the client in 0.4-0.5 s) and Codex stayed on HTTPS for the rest of the episode. Nothing
    recorded it. Now `transport_by_hour`, the switch and the suspected cuts are metrics, and
    `transport_fallback` goes to review."""
    codex: dict[str, Any] = {"user_agent": "codex_exec/0.167.1", "path": "/openai/v1/responses"}
    ws: dict[str, Any] = {**codex, "transport": "ws"}
    records = [llm(10 + 30 * k, **ws) for k in range(30)]
    for k in range(6):
        records.append(
            {"ts": iso(905 + 1.7 * k), "kind": "other", "status": 101, "transport": "ws",
             "latency_s": 0.45, "ws": {"closed_by": "client", "close_code": 1000, "calls": 0},
             **codex}
        )  # fmt: skip
    records += [llm(916 + 20 * k, **codex, transport="http") for k in range(10)]
    records.sort(key=lambda r: r["ts"])
    cell = {**CELL, "agent": "codex", "route": "openai", "model": "gpt-6-luna"}
    check = check_episode(inputs(records, cell=cell, ws_fallback_messages=1), T)
    m = check["metrics"]
    assert m["transport_by_hour"] == [{"ws": 30, "http": 10}]
    assert m["ws_suspected_ingress_cuts"] == 6
    assert m["transport_fallbacks"] == [
        {"minute": 15.3, "suspected_ingress_cuts": 6, "reconnect_s": 11.0}
    ]
    assert "transport_fallback" in {f["code"] for f in check["flags"]}
    clean = check_episode(inputs(records[:30], cell=cell), T)
    assert "transport_fallback" not in {f["code"] for f in clean["flags"]}
    # An agent script's own HTTP call between the CLI's WebSocket calls is no switch.
    script = llm(400, user_agent="python-httpx/0.28", path="/openai/v1/responses")
    mixed = sorted([*records[:30], script], key=lambda r: r["ts"])
    check = check_episode(inputs(mixed, cell=cell), T)
    assert check["metrics"]["transport_fallbacks"] == []


def test_state_disabled_carries_the_refusals_and_the_reasoning_before_and_after() -> None:
    """faults-r4 FR4-2 (ep-b03ea63095e5, under the round-3 rule): three single refusals turned
    Gemini 3.8 Flash's state off at turn 33; before, 30 of 32 answered calls reasoned (mean 373
    tokens), after, 1 of 13 (mean 19). The flag and the metrics now say so, so the review can
    void a disable that followed transient refusals."""
    found = {i.episode_id: i for i in load_batch(FIXTURES / "faults-r4-state")}
    check = check_episode(found["ep-b03ea63095e5"], T)
    m = check["metrics"]
    assert m["state_disabled"] and m["state_disabled_turn"] == 33
    assert m["state_refusals"] == 3 and m["state_blamed_refusals"] == 3
    assert m["state_transient_refusals"] == 0 and m["state_disabled_consecutive"] == 3
    assert m["reasoning_share_before_disable"] == pytest.approx(30 / 32, abs=0.001)
    assert m["reasoning_share_after_disable"] == pytest.approx(1 / 13, abs=0.001)
    assert m["mean_reasoning_before_disable"] == pytest.approx(373, abs=1)
    assert m["mean_reasoning_after_disable"] == pytest.approx(19, abs=1)
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "state_disabled")
    assert "turn 33" in detail and "0.938 before, 0.077 while off" in detail
    # faults-r5 FR5-3: the period it was off, here to the end (the round-4 harness never
    # turned it back on)
    assert "for the rest of the episode" in detail
    assert m["state_off_periods"] == [[m["state_off_periods"][0][0], "rest of episode"]]
    assert m["state_reenables"] == 0 and m["state_off_s"] > 0


def test_a_final_set_failing_in_the_last_minute_is_flagged() -> None:
    """faults-r4 FR4-5: a `nas final` caught by a gateway stop in the last seconds may be lost
    or answered 'final is locked' after registering; the checker now flags a failed final_set
    (gateway or proxy) or a gateway restart in the last minute."""
    deadline = T0.timestamp() + 1200
    late = {"ts": iso(1170), "kind": "nas", "path": "/nas/v1/final_set", "status": 503,
            "latency_s": 0.2, "error": "broker unavailable"}  # fmt: skip
    records = [llm(10 + 60 * k) for k in range(19)] + [late]
    check = check_episode(inputs(records), T)
    assert check["metrics"]["late_final_risks"] == ["final_set 503 at T-30 s"]
    assert "final_at_risk" in {f["code"] for f in check["flags"]}
    proxy = [{"t": f"{deadline - 5:.3f}", "uri": "/nas/v1/final_set", "status": "502"}]
    check = check_episode(inputs(proxy_requests=proxy), T)
    assert check["metrics"]["late_final_risks"] == ["final_set failed at the proxy (502) at T-5 s"]
    assert "final_at_risk" not in codes(inputs())


def test_cache_reads_of_other_episodes_writes_are_measured() -> None:
    """security-r4 SEC-R4-2: prompt caches are shared across episodes (one org per provider);
    reads on an episode's first call, or larger than any prompt it sent before, came from
    another episode's writes. A metric with its list-price saving, not a flag."""
    first = llm(10, tokens={"input": 10_000, "cached_read": 6_000})
    records = [first] + [llm(70 + 60 * k) for k in range(18)]
    m = check_episode(inputs(records), T)["metrics"]
    assert m["first_call_cached_read"] == 6_000 and m["foreign_cache_read_tokens"] == 6_000
    # Haiku 5.5: input 0.1, cache read 0.01 $/M
    assert m["foreign_cache_saving_usd"] == pytest.approx(6_000 * 0.09 / 1e6, abs=1e-6)
    assert "cache_low" not in codes(inputs(records))


# --- hardening round 5 -------------------------------------------------------------------------


def test_answered_calls_without_a_usage_are_flagged() -> None:
    """security-r5 SEC-R5-1: answered LLM calls without a usage (no tokens, or a body whose usage
    the gateway could not read and estimated: `usage_missing`) are missing or estimated in the
    episode's $; the checker flags them. count_tokens is free and not counted."""
    records = [llm(10 + 60 * k) for k in range(19)]
    free = llm(500, path="/anthropic/v1/messages/count_tokens")
    free["tokens"] = None
    assert codes(inputs(sorted([*records, free], key=lambda r: r["ts"]))) == []
    blind = llm(530, path="/openai/v1/responses/compact", user_agent="python-httpx/0.28")
    blind["tokens"], blind["cost_usd"] = None, None
    estimated = llm(560, usage_missing=True, usage_source="estimated")
    zero = llm(590, tokens={"input": 0, "output": 0, "cached_read": 0, "reasoning": 0})
    failed = llm(620, error="Gemini blocked the response: OTHER")
    failed["tokens"] = None
    batch = sorted([*records, blind, estimated, zero, failed], key=lambda r: r["ts"])
    check = check_episode(inputs(batch), T)
    assert check["metrics"]["no_usage_calls"] == 3  # incl. OpenRouter's all-zero (unbilled)
    assert check["metrics"]["usage_unknown_calls"] == 2  # not the all-zero one, not the failure
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "no_usage")
    assert "/openai/v1/responses/compact" in detail


def test_only_the_harness_clients_compact_calls_count_as_compactions() -> None:
    """security-r5 SEC-R5-1 item 4: an agent script's `/responses/compact` call is not the harness
    compacting (Codex 0.167.1 compacts with an ordinary response.create anyway)."""
    from nasbench.scoring.fairness import compaction_times

    started = T0.timestamp()
    script = llm(300, path="/openai/v1/responses/compact", user_agent="python-httpx/0.28")
    harness = llm(600, path="/openai/v1/responses/compact", user_agent="codex_exec/0.167.1")
    assert compaction_times("codex", [], [script], started) == []
    assert compaction_times("codex", [], [script, harness], started) == [10.0]
    cell = {**CELL, "agent": "codex", "route": "openai", "model": "gpt-6-luna"}
    records = [llm(10 + 60 * k, user_agent="codex_exec/0.167.1") for k in range(19)]
    m = check_episode(inputs(sorted([*records, script], key=lambda r: r["ts"]), cell=cell), T)
    assert m["metrics"]["compactions"] == 0


def test_a_call_cut_at_the_deadline_is_no_tail_failure() -> None:
    """Since a call failed by a fault is no answered call (faults-r5 FR5-4), the call the deadline
    cut (the client disconnected at the close) must not read as a tail with no answer."""
    records = [llm(10 + 300 * k) for k in range(4)]
    cut = llm(1150, 50.0, status=200, error="client disconnected", usage_source="estimated")
    check = check_episode(inputs([*records, cut]), T)
    assert "llm_failures" not in [f["code"] for f in check["flags"]]
    assert check["metrics"]["tail_failed_calls"] == 0


def test_calls_failed_in_band_are_not_answered_replies() -> None:
    """faults-r5 FR5-4: a 200 that failed in-band (an error event, with an estimated usage) is the
    provider's failure, not the model's reply: it no longer counts in the reasoning, cache, tail
    or state metrics as an answered call."""
    records = [llm(10 + 60 * k) for k in range(19)]
    for k in range(12, 19):  # the last 7 calls: in-band provider errors, usage estimated
        records[k] |= {"error": "Provider returned error", "usage_source": "estimated",
                       "stop_reason": "error", "tokens": {"reasoning": 0, "cached_read": 0,
                                                          "input": 10_000, "output": 3,
                                                          "cache_write": 0}}  # fmt: skip
    check = check_episode(inputs(records), T)
    m = check["metrics"]
    assert m["answered_calls"] == 12 and m["reasoning_calls"] == 12
    assert m["later_reasoning_share"] == 1.0  # the failed calls do not read as reasoning lost
    assert sum(h["calls"] for h in m["reasoning_by_hour"]) == 12
    assert m["cache_share"] == 0.9
    assert m["tail_answered_calls"] == 0  # the tail's calls all failed


def test_a_state_turned_back_on_is_reported_as_a_bounded_period() -> None:
    """faults-r5 FR5-3: the state goes off at minute 5 (3 blamed refusals), a retry at minute 7
    is refused, the one at minute 11 is answered: the checker reports the period [5.0, 11.0],
    360 s off, one re-enable, and the reasoning share before and while off."""
    base = T0.timestamp()

    def turn(minute: float, note: dict[str, Any]) -> dict[str, Any]:
        call = {"outcome": "ok", "started": base + 60 * minute, "state": note}
        return {"event": "turn", "outcome": "ok", "turn": int(minute), "calls": [call]}

    refused = "BadRequestError: Provider returned error"
    events = [
        turn(4.0, {"refused": refused, "failures": 1, "blamed": True, "disabled": False}),
        turn(4.5, {"refused": refused, "failures": 2, "blamed": True, "disabled": False}),
        turn(5.0, {"refused": refused, "failures": 3, "blamed": True, "disabled": True}),
        turn(7.0, {"probe": True, "refused": refused, "reenabled": False, "disabled": True,
                   "off_s": 120.0}),  # fmt: skip
        turn(11.0, {"probe": True, "reenabled": True, "disabled": False, "off_s": 360.0}),
    ]
    # reasoning on every call but the ones between minutes 5 and 11
    records = [llm(10 + 60 * k, tokens={"reasoning": 0 if 5 <= k < 11 else 300}) for k in range(19)]
    check = check_episode(inputs(records, terminus_events=events), T)
    m = check["metrics"]
    assert m["state_off_periods"] == [[5.0, 11.0]] and m["state_off_s"] == 360.0
    assert m["state_reenables"] == 1 and m["state_retries_refused"] == 1
    assert m["state_refusals"] == 4  # 3 blamed + the refused retry; the answered retry is none
    assert m["reasoning_share_before_disable"] == 1.0
    assert m["reasoning_share_after_disable"] == 0.0  # the 6 calls while off
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "state_disabled")
    assert "from minute 5.0 to 11.0" in detail and "1 re-enabled" in detail
    from nasbench.scoring.fairness import episode_facts

    f = episode_facts(m)
    assert f["state_off_s"] == 360.0 and f["state_reenables"] == 1
    assert f["state_off_periods"] == [[5.0, 11.0]]


def test_an_early_return_between_queued_commands_is_shown_as_stacked_waits() -> None:
    """soak-r5 SOAK-R5-2: a reply typed while an earlier reply's `nas wait` still ran queues
    behind it; if control came back early, it came between queued commands (the model stacked
    waits). The checker counts replies typed into a busy pane and says so in the flag."""
    # reply 1 (call 100-105) typed a 300-s wait for 60 s; reply 2 (call 166-171) typed another
    # wait for 180 s while the first still polled; control came back at 200 (early).
    records = [llm(100), llm(166), llm(200), llm(600)] + wait_polls(105.5, 405)
    steps = [
        terminus_step(165.9, "nas wait --all --timeout 300\n", 60),
        terminus_step(199.9, "nas wait --all --timeout 300\n", 180),
    ]
    check = check_episode(inputs(records, steps=steps), T)
    m = check["metrics"]
    assert m["typed_into_busy_pane"] == 1 and m["early_between_queued"] == 1
    flag = next(f for f in check["flags"] if f["code"] == "wait_early_return")
    assert "came between queued commands" in flag["detail"]
    assert "typed behind a running wait" in flag["detail"]


def test_large_calls_that_missed_a_held_cache_are_measured() -> None:
    """soak-r5 SOAK-R5-3: Terminus-2 + Gemini 3.8 Flash had large calls with no cache read
    minutes after cached ones (a third of its API $); a metric now counts them and their $."""
    records = [llm(10 + 60 * k, cost_usd=0.01, tokens={"input": 100_000, "cached_read": 90_000})
               for k in range(19)]  # fmt: skip
    for k in (5, 11):
        records[k] |= {"cost_usd": 0.10, "tokens": dict(records[k]["tokens"], cached_read=0)}
    records.append(llm(20_000, cost_usd=0.10, tokens={"input": 100_000, "cached_read": 0}))
    m = check_episode(inputs(records), T)["metrics"]
    assert m["uncached_large_calls"] == 2  # the late one is long after any cached call
    assert m["uncached_large_usd"] == pytest.approx(0.2)
    assert m["uncached_large_usd_share"] == pytest.approx(0.2 / (17 * 0.01 + 0.3), abs=1e-4)


def test_harness_aborts_during_a_gateway_restart_are_the_gateways() -> None:
    """faults-r5 FR5-7: a graceful gateway stop logs the calls it cuts as client disconnects, so
    the checker read them as the harness client giving up. Aborts that end within a gateway
    restart's outage window are now counted apart and named in the `gateway_restart` flag."""
    cell = CELL | {"agent": "claude-code"}
    cli = "claude-cli/2.1.322 (external, sdk-cli)"
    records = [llm(10 + 60 * k, user_agent=cli) for k in range(19)]
    cut = llm(500, 60, status=499, error="client disconnected (OSError)", user_agent=cli)
    restart = {"restarted_utc": iso(562), "down_from_utc": iso(555), "down_s": 7.0}
    ex = export(jobs=busy_jobs(1200), meta={"agent": "claude-code"})
    ex["stats"] = {"gateway_restarts": [restart], "gateway_downtime_s": 7.0}
    check = check_episode(inputs(records + [cut], cell=cell, export=ex), T)
    found = [f["code"] for f in check["flags"]]
    assert "harness_aborts" not in found and "gateway_restart" in found
    assert check["metrics"]["harness_aborts_at_gateway_restart"] == 1
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "gateway_restart")
    assert "1 harness-client calls it cut are logged as client aborts" in detail


# --- hardening round 6 -------------------------------------------------------------------------


def test_calls_that_used_a_server_tool_are_flagged() -> None:
    """security-r6 SEC-R6-1: a response that used web_fetch / web_search / code_execution (its
    `usage.server_tool_use`, or server tool blocks) is a bypass of the policy: flagged."""
    records = [llm(10 + 60 * k) for k in range(19)]
    assert "server_tools" not in codes(inputs(records))
    fetched = llm(1150, server_tools={"requests": 1, "web_search_requests": 0, "blocks": 2})
    check = check_episode(inputs([*records, fetched]), T)
    assert check["metrics"]["server_tool_calls"] == 1
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "server_tools")
    assert "server-side tool" in detail and "'blocks': 2" in detail


def test_a_provider_stall_is_flagged_and_not_read_as_idle_slots() -> None:
    """faults-r6 FR6-1: a 600-s hang before any content, then answered, was counted 0 s and the
    only flag was `idle_slots_on_llm` (100% of the slot-time idle during LLM calls), which
    reads as the agent's behaviour. Now `provider_stall` lists the call and the void rule
    counts it; the stalled call is left out of the idle-slot share."""
    ua = {"user_agent": "nasbench-terminus/1"}
    normal = [
        llm(10 + 40 * k, 14.0, ttfb_s=4.0, ttfc_s=4.0, tokens={"output": 2000}, **ua)
        for k in range(6)
    ]
    hang = llm(300, 614.5, ttfb_s=604.5, ttfc_s=604.5, tokens={"output": 1802}, **ua)
    later = [llm(930 + 40 * k, 14.0, ttfc_s=4.0, tokens={"output": 2000}, **ua) for k in range(6)]
    ex = export(jobs=[])  # no job queued: every slot idle
    check = check_episode(inputs([*normal, hang, *later], export=ex), T)
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "provider_stall")
    assert "latency 614.5 s" in detail and "first content 604.5 s" in detail
    assert "void limit 60.0 s" in detail
    m = check["metrics"]
    assert m["provider_stall_calls"] == 1 and m["provider_stall_seconds"] > 590
    assert "void_rule" in [f["code"] for f in check["flags"]]
    assert m["slot_idle_on_llm"] < 0.2  # the hang is not the agent leaving slots idle


def test_a_job_attempt_lost_after_it_started_is_flagged() -> None:
    """faults-r6 FR6-2: every lost started attempt is for review (FAIRNESS_REVIEW), with its
    seconds and reason."""
    t0 = T0.timestamp()
    attempt = {"attempt": 1, "dispatched": t0 + 100, "started": t0 + 102, "ts": t0 + 199.7,
               "reason": "RemoteError: Function call was cancelled"}  # fmt: skip
    job = {"job_id": "j-cfb2bc00", "status": "done", "attempt": 2, "attempts": [attempt],
           "submitted": t0 + 99, "first_dispatched": t0 + 100, "dispatched": t0 + 201,
           "started": t0 + 203, "finished": t0 + 1199}  # fmt: skip
    ex = export(jobs=[job])
    check = check_episode(inputs(export=ex), T)
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "infra_lost_attempt")
    assert "j-cfb2bc00 attempt 1 lost after 98 s (RemoteError" in detail
    assert check["metrics"]["infra_lost_slot_seconds"] == 97.7
    assert check["metrics"]["infra_lost_slot_fraction"] == round(97.7 / 1200, 4)


def test_calls_over_the_output_cap_are_flagged_unless_the_cell_says_so() -> None:
    """fairness-r6 FR6-2: on 9 endpoints the cap bounds the visible reply only and on Nova 2
    Lite nothing; a call over 1.1 x the cap is a flag where the cap should bind, a note on the
    recorded cells."""
    records = [llm(10 + 60 * k) for k in range(19)]
    big = llm(1150, tokens={"output": 40_994})
    assert check_episode(inputs([*records, big]), T)["metrics"]["over_cap_calls"] == 0  # no cap
    capped = inputs([*records, big], output_cap=32_768, output_cap_scope="reply+reasoning")
    check = check_episode(capped, T)
    assert "over_cap" in [f["code"] for f in check["flags"]]
    assert check["metrics"]["over_cap_calls"] == 1
    expected = inputs([*records, big], output_cap=32_768, output_cap_scope="none")
    check = check_episode(expected, T)
    assert "over_cap" not in [f["code"] for f in check["flags"]]
    assert any("expected, the cap bounds none" in n for n in check["notes"])
    near = llm(1150, tokens={"output": 33_500})  # within 10%
    assert (
        check_episode(inputs([*records, near], output_cap=32_768), T)["metrics"]["over_cap_calls"]
        == 0
    )


def test_cache_misses_after_long_waits_are_measured() -> None:
    """soak-r6 SOAK-R6-4: Kimi K3.1 Pro (Moonshot) lost its cache after about every job-paced
    wait of 5 min or more, and Gemini 4 Hydrogen read part of it on 20-40% of large calls; the
    5-minute window of `uncached_large_*` saw none of them. Misses (and partial reads under
    half of the previous prompt) after a long wait are counted apart, with the excess over
    cached pricing."""
    tokens = {"input": 100_000, "cached_read": 95_000, "output": 500}
    kimi = [llm(10 + 60 * k, cost_usd=0.01, tokens=tokens) for k in range(10)]
    t = 10 + 60 * 10
    for wait in (400, 540, 560):  # nas wait long-polls between turns
        t += wait
        kimi.append(llm(t, cost_usd=0.10, tokens={**tokens, "cached_read": 0}))
        kimi.append(llm(t + 30, cost_usd=0.01, tokens=tokens))
    t += 600
    kimi.append(llm(t, cost_usd=0.06, tokens={**tokens, "cached_read": 30_000}))  # partial
    t += 400
    kimi.append(llm(t, cost_usd=0.01, tokens=tokens))  # a read that held after a wait
    ex = export(wall_s=t + 100, jobs=busy_jobs(t + 100))
    m = check_episode(inputs(kimi, export=ex), T)["metrics"]
    assert m["uncached_large_calls"] == 0  # all of them come after a gap > 5 min
    assert m["uncached_after_gap_calls"] == 4
    assert m["uncached_after_gap_usd"] == pytest.approx(0.36)
    assert m["uncached_after_gap_tokens"] == 3 * 100_000 + 70_000
    # Haiku 5.5's list price: 0.1 input vs 0.01 cache read per M
    assert m["uncached_after_gap_excess_usd"] == pytest.approx(370_000 * 0.09 / 1e6)


def test_a_provider_caching_its_own_output_is_not_a_foreign_read() -> None:
    """soak-r6 SOAK-R6-5: MiniMax caches the completion, so the next call reads more than any
    earlier prompt: the prompt plus the reply, the episode's own cache, not another
    episode's."""
    records = [llm(10, tokens={"input": 10_000, "cached_read": 0, "output": 3_000})]
    records.append(llm(70, tokens={"input": 14_000, "cached_read": 13_000, "output": 2_000}))
    records += [llm(130 + 60 * k) for k in range(17)]
    m = check_episode(inputs(records), T)["metrics"]
    assert m["foreign_cache_read_tokens"] == 0


def test_host_clock_problems_during_the_episode_are_flagged() -> None:
    """faults-r6 FR6-5: run_matrix's 10-minute clock re-check only logged a host clock off the
    broker's (`clock.jsonl`), and a close 60 s late raised no flag; both are `host_clock` now."""
    t0 = T0.timestamp()
    checks = [
        {"t": t0 - 30, "skew_s": 0.1, "problem": None},
        {"t": t0 + 600, "skew_s": 7.4, "problem": "host clock 7.4 s ahead of the broker's"},
        {"t": t0 + 5000, "skew_s": 9.0, "problem": "after the episode"},
    ]
    check = check_episode(inputs(clock_checks=checks), T)
    detail = next(f["detail"] for f in check["flags"] if f["code"] == "host_clock")
    assert "1 times during the episode" in detail and "7.4" in detail
    late = export(jobs=busy_jobs(1200), closed_utc=iso(1200 + 30))  # 30 s late
    assert "host_clock" in codes(inputs(export=late))
    on_time = export(jobs=busy_jobs(1200), closed_utc=iso(1200 + 8))
    assert "host_clock" not in codes(inputs(export=on_time))


def test_terminus_calls_through_the_egress_proxy_stay_the_harnesss() -> None:
    """hr6-mock (2026-11-15): in proxy egress mode Terminus-2's host-side calls reach the gateway
    through the episode's proxy, so they carry `origin: sandbox` like the sandbox's own; they
    are still the harness's calls (no `non_harness_client` flag)."""
    ua = "nasbench-terminus/1"
    records = [llm(10 + 60 * k, user_agent=ua, origin="sandbox") for k in range(19)]
    check = check_episode(inputs(records), T)
    assert "non_harness_client" not in [f["code"] for f in check["flags"]]


def test_endpoint_speed_is_measured_per_episode() -> None:
    """fairness-r6 FR6-8: per-cell latency was not surfaced; each episode now carries its
    median first byte and generation rate (output tokens per second after the first content),
    in the metrics and `episode_facts` (and so per cell in the report)."""
    from nasbench.scoring.fairness import episode_facts

    records = [
        llm(10 + 60 * k, 12.0, ttfb_s=2.0, ttfc_s=2.0, tokens={"output": 1000}) for k in range(19)
    ]
    m = check_episode(inputs(records), T)["metrics"]
    assert m["median_ttfb_s"] == 2.0 and m["output_tok_per_s"] == 100.0
    facts = episode_facts(m)
    assert facts["median_latency_s"] == 12.0 and facts["output_tok_per_s"] == 100.0


def test_observation_cut_bytes_come_from_the_cut_events() -> None:
    """soak-r6 SOAK-R6-1: the marker of a twice-cut observation was false, so the checker reads
    Terminus-2's `observation_cut` events: the exact omission when logged, else raw minus kept
    (the first events of hr6-mock, whose kept bytes include the ~70-byte marker)."""
    from nasbench.scoring.fairness import observation_cut_bytes

    assert observation_cut_bytes([{"event": "turn"}]) is None
    events = [
        {
            "event": "observation_cut",
            "raw_bytes": 30_921,
            "kept_bytes": 29_970,
            "omitted_bytes": 1_021,
        },
        {"event": "observation_cut", "raw_bytes": 40_000, "kept_bytes": 29_978},
    ]
    assert observation_cut_bytes(events) == 1_021 + 10_022


# --- ranked final candidates (2026-11-16) ------------------------------------------------------


def test_every_ranked_candidate_needs_its_predictions() -> None:
    """Each registered candidate needs the task's predictions; the checker reads the list at the
    deadline (export `candidates`) and names each rank that lacks them."""
    full = {"predicted_delta": 0.0, "predicted_pass_prob": 0.5}
    listed = [
        {"rank": 1, "spec_hash": "a", "params": 20_000_000, **full},
        {"rank": 2, "spec_hash": "b", "params": 15_000_000, "predicted_delta": 0.003},
        {"rank": 3, "spec_hash": "c", "params": 12_000_000, **full},
    ]
    ex = export(jobs=busy_jobs(1200)) | {"candidates": listed, "final_clears": [{"rank": 2}]}
    check = check_episode(inputs(export=ex), T)
    m = check["metrics"]
    assert (m["final_candidates"], m["final_candidate_ranks"]) == (3, [1, 2, 3])
    assert m["final_params"] == 20_000_000 and m["finals_cleared"] == 1
    assert m["candidate_missing_predictions"] == {"2": ["predicted_pass_prob"]}
    assert m["final_missing_predictions"] == []  # the main pick has them
    flag = next(f for f in check["flags"] if f["code"] == "final_without_prediction")
    assert flag["detail"] == "final candidates: rank 2 lacks ['predicted_pass_prob']"
    complete = [{**c, **full} for c in listed]
    ex = export(jobs=busy_jobs(1200)) | {"candidates": complete}
    assert "final_without_prediction" not in codes(inputs(export=ex))
    # an export from before ranked finals: its last final is the one candidate
    old = check_episode(inputs(), T)["metrics"]
    assert (old["final_candidates"], old["final_candidate_ranks"]) == (1, [1])
    ex = export(jobs=busy_jobs(1200)) | {"candidates": []}
    assert "no_final" in codes(inputs(export=ex))


def test_a_final_clear_failing_in_the_last_minute_is_flagged() -> None:
    deadline = T0.timestamp() + 1200
    late = {"ts": iso(1185), "kind": "nas", "path": "/nas/v1/final_clear", "status": 502,
            "latency_s": 0.2, "error": "bad gateway"}  # fmt: skip
    records = [llm(10 + 60 * k) for k in range(19)] + [late]
    check = check_episode(inputs(records), T)
    assert check["metrics"]["late_final_risks"] == ["final_clear 502 at T-15 s"]
    proxy = [{"t": f"{deadline - 5:.3f}", "uri": "/nas/v1/final_clear?x=1", "status": "504"}]
    check = check_episode(inputs(proxy_requests=proxy), T)
    assert check["metrics"]["late_final_risks"] == [
        "final_clear failed at the proxy (504) at T-5 s"
    ]
