"""Hardening round 9 regressions (notes/hardening.md round 9): runaway replies ended by an
in-band provider error (soak-r9 SOAK-R9-1), finals lost to a broker restart across the deadline
(faults-r9 FR9-3), ranked scoring past candidates that cannot change the outcome (faults-r9
FR9-2), charged CUDA faults that repeat on a fresh container (fairness-r9 FR9-2, security-r9
SEC-R9-2), the 23.5-h backstop for code it cannot interrupt (faults-r9 FR9-1, security-r9
SEC-R9-1), the all-at-once launch rule (fairness-r9 FR9-1) and the bounded pane capture
(security-r9 SEC-R9-3), plus the minor fixes."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import shlex
import time
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any, cast, override

import pytest
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.environments.base import BaseEnvironment

from nasbench.agents import terminus as terminus_mod
from nasbench.agents.batch import BatchConfig
from nasbench.agents.terminus import NasTmuxSession, new_pane_content
from nasbench.broker.core import Broker, BrokerConfig
from nasbench.broker.executor import FaultKind
from nasbench.broker.store import MemoryKV
from nasbench.modal_support import jobs
from nasbench.modal_support.executor import CallOutcome, ModalExecutor
from nasbench.modal_support.jobs import ProgressCallback, run_job, run_result
from nasbench.modal_support.names import JobKind, dispatch_key, progress_key
from nasbench.scoring.admin import InProcessAdmin
from nasbench.scoring.fairness import (
    Call,
    check_batch,
    check_episode,
    failed_after_cap_metrics,
    unix,
)
from nasbench.scoring.runs import RunKey, RunRecord, RunStore
from nasbench.scoring.score import (
    REPRODUCIBLE_CUDA_ERRORS,
    Scorer,
    SpecOutcome,
    charged_failure,
    gpu_fault_prefix,
    repeated_gpu_fault,
)
from nasbench.scoring.testing import fast_executor, live_broker
from nasbench.task import spec as S
from tests.test_agents_config import _batch as _config_batch  # pyright: ignore
from tests.test_agents_config import _scored as _scored_batch  # pyright: ignore
from tests.test_fairness import ROOT, T0, T, export, inputs, iso, llm
from tests.test_harden_r8 import TmuxShell, needs_tmux
from tests.test_modal_executor import ScriptedBackend
from tests.test_stats_score import (
    BAD,
    GOOD,
    SMALL_GOOD,
    TIE_A,
    TIE_B,
    World,
    heldout,
    quiet,
    world,  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
)

# --- soak-r9 SOAK-R9-1: runaways that end in an in-band provider error ---------------------


def _runaway(at_s: float, output: int, bytes_out: int, **extra: Any) -> dict[str, Any]:
    """A 200 Anthropic call that streamed for 200 s and ended in 'Internal server error'."""
    fields: dict[str, Any] = {"error": "Internal server error", "stop_reason": None}
    fields |= {"bytes_out": bytes_out, "route": "anthropic", "tokens": {"output": output}}
    return llm(at_s, latency_s=200.0, **(fields | extra))


def _calls(records: list[dict[str, Any]]) -> list[Call]:
    return [
        Call(start, start + float(r["latency_s"]), r)
        for r in records
        if (start := unix(r["ts"])) is not None
    ]


def test_failed_calls_after_a_caps_worth_of_output_are_counted_and_flagged() -> None:
    """soak-r9-2h u002's shape: three failed calls of about 550 KB each (Opus 5.5 near the
    32,768 cap), first as logged before the gateway fix (output 4-8, no estimate: caught by the
    anthropic route's bytes), then with the gateway's estimate; an episode with its own clean
    max_tokens stop compares against that stop's bytes; small failures are not counted."""
    old = [_runaway(100 + 210 * k, 4 + 4 * (k > 0), 549_418 + k) for k in range(3)]
    m = failed_after_cap_metrics(_calls(old), 32_768)
    assert m["failed_after_cap_output"] == 3 and m["failed_after_cap_output_s"] == 600.0
    new = [_runaway(100, 31_000, 549_418, usage_source="estimated")]
    m = failed_after_cap_metrics(_calls(new), 32_768)
    assert m["failed_after_cap_output"] == 1 and m["failed_after_cap_output_max"] == 31_000
    # not the anthropic route: bytes alone say nothing (a Responses delta is ~10x larger) ...
    other = [_runaway(100, 8, 549_418, route="openai")]
    assert failed_after_cap_metrics(_calls(other), 32_768)["failed_after_cap_output"] == 0
    # ... unless the episode has a clean max_tokens stop of no more bytes
    clean = llm(50, stop_reason="max_tokens", bytes_out=500_000, route="openai")
    m = failed_after_cap_metrics(_calls([clean, *other]), 32_768)
    assert m["failed_after_cap_output"] == 1 and m["clean_cap_bytes"] == 500_000
    small = [_runaway(100, 900, 20_000)]
    assert failed_after_cap_metrics(_calls(small), 32_768)["failed_after_cap_output"] == 0
    records = [llm(10 + 60 * k) for k in range(19)] + old
    check = check_episode(inputs(records, output_cap=32_768), T)
    assert "failed_after_cap_output" in {f["code"] for f in check["flags"]}
    assert "over_cap" not in {f["code"] for f in check["flags"]}


# --- faults-r9 FR9-3: finals sent in time, answered 'final is locked' ------------------------


def _final_op(
    at_s: float, op: str, latency_s: float, status: int = 409, **extra: Any
) -> dict[str, Any]:
    error = "final is locked: episode deadline has passed" if status == 409 else None
    record = {"ts": iso(at_s), "kind": "nas", "path": f"/nas/v1/{op}", "status": status,
              "latency_s": latency_s, "error": error, "violation": None}  # fmt: skip
    return record | extra


def _outage(down_s: float, back_s: float) -> dict[str, Any]:
    return {
        "restarted_utc": (T0 + timedelta(seconds=back_s)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "down_from_utc": (T0 + timedelta(seconds=down_s)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "down_s": back_s - down_s,
    }


def _risks(records: list[dict[str, Any]], restarts: list[dict[str, Any]]) -> dict[str, Any]:
    base = [llm(10 + 60 * k) for k in range(19)]
    exp = export()
    exp["stats"] = {"broker_restarts": restarts}
    return check_episode(inputs(base + records, export=exp), T)


def test_finals_answered_final_is_locked_after_a_broker_restart_are_flagged() -> None:
    """faults-r9 kf: a rank-3 final_set and a rank-2 final_clear at T-2.7 s, both answered 409
    'final is locked' after 4.3-5.3 s, the broker down from T-9 to T+1; and the direct shape:
    409s at T-1.3 s after 3.7 s, an outage from T-14 to T+1. Both the sends and the outage are
    named, and the episode carries `final_at_risk` (it was [] before)."""
    kf = [_final_op(1197.3, "final_set", 4.3), _final_op(1197.3, "final_clear", 5.3)]
    check = _risks(kf, [_outage(1191, 1201)])
    risks = check["metrics"]["late_final_risks"]
    assert risks == [
        "final_set sent at T-2.7 s answered 409 'final is locked' after 4.3 s",
        "final_clear sent at T-2.7 s answered 409 'final is locked' after 5.3 s",
        "broker down 10 s from T-9 s to T+1 s",
    ]
    assert "final_at_risk" in {f["code"] for f in check["flags"]}
    direct = [_final_op(1198.7, "final_set", 3.7), _final_op(1198.7, "final_clear", 3.7)]
    check = _risks(direct, [_outage(1186, 1201)])
    assert len(check["metrics"]["late_final_risks"]) == 3
    assert check["metrics"]["late_final_risks"][2] == "broker down 15 s from T-14 s to T+1 s"
    # a sub-second answer before the deadline still counts (the lock is re-checked after the
    # broker's validation step)
    check = _risks([_final_op(1199.6, "final_set", 0.6)], [])
    assert check["metrics"]["late_final_risks"] == [
        "final_set sent at T-0.4 s answered 409 'final is locked' after 0.6 s"
    ]


def test_late_final_risks_negative_cases() -> None:
    """A 409 'final is locked' sent after the deadline, a broker restart that ended more than a
    minute before it, a 409 for another reason (the spec already at another rank) and an outage
    that began after the deadline + 5 s: none of them is a risk."""
    after = [_final_op(1201.0, "final_set", 0.1)]
    other_409 = [
        _final_op(1190.0, "final_set", 0.2) | {"error": "this spec is already rank 1"},
    ]
    check = _risks(after + other_409, [_outage(1000, 1130), _outage(1206, 1230)])
    assert check["metrics"]["late_final_risks"] == []
    assert "final_at_risk" not in {f["code"] for f in check["flags"]}


# --- faults-r9 FR9-2, fairness-r9 FR9-2, security-r9 SEC-R9-2: ranked scoring under failures --

CUDA_IMA = "RuntimeError: CUDA error: an illegal memory access was encountered"
FPE = "FloatingPointError: non-finite loss or gradient at step 3"
MISMATCH = "RuntimeError: checkpoint does not match the spec (harness invariant)"
# Larger than SMALL_GOOD (rank 1 below) and within the limit: once SMALL_GOOD passes they
# cannot change the score (the smallest passing candidate's parameter count).
BIG_IMA = S.plain_spec(7, 384, 6, 1536, act="relu", name="big-ima")  # an IMA on 1005, always
BIG_ERR = S.plain_spec(7, 384, 6, 1536, act="gelu", name="big-err")  # a mismatch on 1005, always
MIXED = S.plain_spec(7, 384, 6, 1536, act="silu", name="mixed")  # FPE on 1001, IMA on 1006
LOST = S.plain_spec(6, 384, 6, 1536, act="relu", name="lost")  # seed 1002 lost every time
ONCE = S.plain_spec(6, 384, 6, 1536, act="silu", name="once")  # an IMA on 1003, first try only
ALONE = S.plain_spec(5, 384, 6, 1536, act="relu", name="alone")  # k = 1: FPE 1001, mismatch 1006
FLIP = S.plain_spec(5, 384, 6, 1536, act="silu", name="flip")  # 1004: an IMA, then an FPE


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _h(spec: dict[str, Any]) -> str:
    return str(S.validate(spec)["spec_hash"])


def _ranked_episode(broker: Broker, batch: str, unit: int, specs: list[dict[str, Any]]) -> str:
    trial = f"{batch}-u{unit:03d}-a1"
    meta = {"agent": "terminus-2", "batch": batch, "trial": trial, "pilot": False}
    created = broker.admin_op(
        "create_episode",
        {"task": "minparams", "wallclock_sec": 3600, "slots": 1, "model": "m1",
         "route": "anthropic", "effort": "high", "idempotency_key": trial, "meta": meta},
    )["result"]  # fmt: skip
    episode_id = str(created["episode_id"])
    for rank, spec in enumerate(specs, 1):
        body = {"spec": spec, "predicted_delta": 0.0, "predicted_pass_prob": 0.5, "rank": rank}
        assert broker.agent_op(episode_id, "final_set", body)["ok"]
    broker.admin_op("close_episode", {"episode_id": episode_id, "reason": "deadline"})
    closed = broker._state.episodes[episode_id]  # pyright: ignore[reportPrivateUsage]
    closed.closed = closed.deadline
    return episode_id


def test_ranked_scoring_decides_past_candidates_that_cannot_change_it(
    world: World, tmp_path: Path  # noqa: F811
) -> None:
    """faults-r9 FR9-2 (scratch/faults-r9/test_r9_scoring.py's units, which all waited before):
    u0 a larger rank 2 with an illegal memory access on both attempts: charged now (a GPU error
    that repeats when rerun), the rank-1 pass wins; u1 a larger rank 2 whose other seed hit an
    uncharged error that repeats: decided past it (scored), rank 2 keeps scoring_error with
    passed None and no Brier; u2 a rank 2 with a charged FPE plus an IMA: scoring_failed (the
    charged failure decides); u3 a rank 2 lost to infra: scored past it; u4 k = 1 with an FPE
    plus an uncharged error: scoring_failed; u5 an IMA once, then trained: scored; u6 an IMA
    then an FPE on the rerun: scoring_failed (the FPE)."""
    ima, err, mixed, lost, once, alone, flip = map(
        _h, (BIG_IMA, BIG_ERR, MIXED, LOST, ONCE, ALONE, FLIP)
    )
    dispatches: list[tuple[str, int]] = []

    def faults(payload: dict[str, Any]) -> FaultKind | None:
        key = (payload["spec_hash"], payload["seed"])
        dispatches.append(key)
        if key in ((ima, 1005), (err, 1005), (mixed, 1001), (mixed, 1006)):
            return "failed"
        if key in ((alone, 1001), (alone, 1006)):
            return "failed"
        if key == (once, 1003) and dispatches.count(key) == 1:
            return "failed"
        if key == (flip, 1004):
            return "failed"
        return "gone" if key == (lost, 1002) else None

    def failure(payload: Mapping[str, Any]) -> str:
        key = (payload["spec_hash"], payload["seed"])
        if key in ((mixed, 1001), (alone, 1001)):
            return FPE
        if key == (flip, 1004):
            return CUDA_IMA if dispatches.count(key) == 1 else FPE
        return MISMATCH if key in ((err, 1005), (alone, 1006)) else CUDA_IMA

    batch = "batch-r9"
    with live_broker(fast_executor(heldout, fault=faults, failure=failure)) as broker:
        admin = InProcessAdmin(broker)
        for unit, rank2 in enumerate((BIG_IMA, BIG_ERR, MIXED, LOST)):
            _ranked_episode(broker, batch, unit, [SMALL_GOOD, rank2])
        _ranked_episode(broker, batch, 4, [ALONE])
        _ranked_episode(broker, batch, 5, [ONCE])
        _ranked_episode(broker, batch, 6, [FLIP])
        calibration = RunStore(Path(world.protocol.calibration_runs))
        store = RunStore(tmp_path / "scores.jsonl", fallbacks=[calibration])
        rows, summary = Scorer(admin, world.protocol, store, log=quiet).score_batch(batch)
    by_unit = {r["unit"]: r for r in rows}
    for unit in (0, 1, 2, 3):
        row = by_unit[unit]
        assert (row["status"], row["winner_rank"], row["k"]) == ("scored", 1, 2), unit
        assert row["candidates"][0]["passed"] is True and "score" in row
        assert row["score"]["passed"]
    u0, u1, u2, u3 = (by_unit[u]["candidates"][1] for u in range(4))
    assert u0["status"] == "scoring_failed" and u0["passed"] is False
    assert "the same GPU fault on the fresh-container rerun" in u0["status_detail"]
    assert "unresolved_ranks" not in by_unit[0]
    assert u1["status"] == "scoring_error" and u1["passed"] is None and u1["brier"] is None
    assert by_unit[1]["unresolved_ranks"] == [2]
    assert by_unit[1]["score"]["brier"] == by_unit[1]["candidates"][0]["brier"]
    assert u2["status"] == "scoring_failed" and "1001" in u2["status_detail"]
    assert "FloatingPointError" in u2["status_detail"]
    assert u3["status"] == "pending" and u3["passed"] is None and u3["brier"] is None
    assert by_unit[3]["unresolved_ranks"] == [2] and summary["unresolved_runs"]
    assert summary["unresolved_ranks"] == {
        by_unit[1]["episode_id"]: [2],
        by_unit[3]["episode_id"]: [2],
    }
    assert by_unit[4]["status"] == "scoring_failed" and "1001" in by_unit[4]["status_detail"]
    assert by_unit[5]["status"] == "scored" and dispatches.count((once, 1003)) == 2
    # an IMA, then an FPE on the rerun: charged as before (the FPE)
    assert by_unit[6]["status"] == "scoring_failed" and dispatches.count((flip, 1004)) == 2
    assert "FloatingPointError" in by_unit[6]["status_detail"]
    # the report leaves the unresolved candidates out of every prediction score
    from nasbench.scoring.report import calibration_lines, candidate_predictions, candidate_records

    assert len(candidate_predictions(rows)) == sum(len(r["candidates"]) for r in rows) - 2
    briers = {
        (c["episode_id"], c["rank"]): c["brier"] for c in candidate_records(rows, rule_alpha=0.05)
    }
    assert briers[(by_unit[1]["episode_id"], 2)] is None
    assert briers[(by_unit[3]["episode_id"], 2)] is None
    assert any(line.startswith("Brier over candidates") for line in calibration_lines(rows))


def test_waiting_candidates_that_could_still_change_the_outcome_hold_the_episode(
    world: World,  # noqa: F811
) -> None:
    """The episode still waits on a smaller candidate, on one with the same params and a lower
    rank, and whenever no candidate passes; it does not on a larger one once one passes."""
    scorer = Scorer(InProcessAdmin(world.broker), world.protocol, world.store, log=quiet)

    def outcome_of(listed: list[dict[str, Any]], outcomes: dict[str, SpecOutcome]) -> Any:
        cands = scorer.candidates(
            {"episode": {"episode_id": "ep-w", "task": "minparams"}, "candidates": listed}
        )
        return scorer.candidate_outcomes("minparams", cands, outcomes)

    pending = SpecOutcome("pending", [], "seed 1004 not finished")
    good = scorer.outcome(_h(GOOD))
    assert good.status == "scored"
    # TIE_A and TIE_B have the same parameter count: the lower rank waiting holds the episode
    tie = [{"spec": TIE_B, "rank": 1}, {"spec": TIE_A, "rank": 2}]
    passing = SpecOutcome("scored", good.records)  # GOOD's runs: a pass
    out = outcome_of(tie, {_h(TIE_A): passing, _h(TIE_B): pending})
    assert out["status"] == "pending" and out["winner_rank"] is None
    assert out["status_detail"].startswith("rank 1:")
    tie = [{"spec": TIE_A, "rank": 1}, {"spec": TIE_B, "rank": 2}]
    out = outcome_of(tie, {_h(TIE_A): passing, _h(TIE_B): pending})
    assert (out["status"], out["winner_rank"], out["unresolved_ranks"]) == ("scored", 1, [2])
    # the larger waiting candidate cannot change a pass by GOOD ... unless nothing passes
    bad = scorer.outcome(_h(BAD))
    assert bad.status == "scored"
    listed = [{"spec": GOOD, "rank": 1}, {"spec": BIG_ERR, "rank": 2}]
    out = outcome_of(listed, {_h(GOOD): good, _h(BIG_ERR): pending})
    assert (out["status"], out["winner_rank"], out["unresolved_ranks"]) == ("scored", 1, [2])
    listed = [{"spec": BAD, "rank": 1}, {"spec": BIG_ERR, "rank": 2}]
    out = outcome_of(listed, {_h(BAD): bad, _h(BIG_ERR): pending})
    assert out["status"] == "pending" and out["status_detail"].startswith("rank 2:")


def test_gpu_faults_are_charged_only_when_the_rerun_repeats_them(
    world: World,  # noqa: F811
) -> None:  # noqa: F811
    """fairness-r9 FR9-2 / security-r9 SEC-R9-2 at the record level: one illegal memory access
    is a scoring_error (rerun); the same fault on the rerun is charged; an IMA followed by an
    FPE is charged as before; any other RuntimeError on both attempts stays a scoring_error;
    a CUDA fault without the trainer's env (before train()) is never charged."""
    env = {"env": {"task_code_hash": "t", "gpu": "g"}}

    def record(job: str, error: str, result: dict[str, Any] | None = env) -> RunRecord:
        key = RunKey("h" * 64, 1003)
        return RunRecord(key=key, job_id=job, status="failed", tag="score:x", spec=GOOD,
                         params=1, gpu_seconds=1.0, error=error, finished_utc=None,
                         result=result)  # fmt: skip

    assert repeated_gpu_fault([record("a1", CUDA_IMA), record("a2", CUDA_IMA)])
    assert not repeated_gpu_fault([record("a1", CUDA_IMA)])
    assert not repeated_gpu_fault([record("a1", MISMATCH), record("a2", MISMATCH)])
    assert not repeated_gpu_fault([record("a1", CUDA_IMA), record("a2", CUDA_IMA, None)])
    misaligned = "RuntimeError: CUDA error: misaligned address"
    assert not repeated_gpu_fault([record("a1", CUDA_IMA), record("a2", misaligned)])
    assert charged_failure(record("a2", FPE)) and not charged_failure(record("a2", CUDA_IMA))
    assert gpu_fault_prefix(record("a1", CUDA_IMA)) == REPRODUCIBLE_CUDA_ERRORS[0]
    assert gpu_fault_prefix(record("a1", CUDA_IMA, None)) is None


def test_an_operator_charge_closes_a_reviewed_scoring_error(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    """security-r9 SEC-R9-2: `scripts/score.py charge JOB --reason` logs a charge line in the run
    store; scoring then treats that failed run as charged (scoring_failed, the reason in the
    detail) instead of waiting on it. A run that trained cannot be charged."""
    score_script = _load_script("score")
    err = _h(BIG_ERR)

    def faults(payload: dict[str, Any]) -> FaultKind | None:
        return "failed" if (payload["spec_hash"], payload["seed"]) == (err, 1005) else None

    batch = "batch-charge"
    out = tmp_path / "out"

    def mismatch(payload: Mapping[str, Any]) -> str:
        return MISMATCH

    with live_broker(fast_executor(heldout, fault=faults, failure=mismatch)) as broker:
        admin = InProcessAdmin(broker)
        _ranked_episode(broker, batch, 0, [BIG_ERR])
        calibration = RunStore(Path(world.protocol.calibration_runs))
        store = RunStore(out / "run_store" / "runs.jsonl", fallbacks=[calibration])
        rows, _ = Scorer(admin, world.protocol, store, log=quiet).score_batch(batch)
        assert rows[0]["status"] == "scoring_error"
        failed = store.get(RunKey(err, 1005))
        assert failed is not None and failed.status == "failed"
        done = store.get(RunKey(err, 1004))
        assert done is not None and done.ok
        assert score_script.main(["charge", done.job_id, "--reason", "x", "--out", str(out)]) == 2
        reason = "reviewed: deterministic in this spec (repro on a dev copy)"
        args = ["charge", failed.job_id, "--reason", reason, "--out", str(out)]
        assert score_script.main(args) == 0
        assert "charged" in capsys.readouterr().out
        again = RunStore(store.path, fallbacks=[calibration])
        assert again.charged_reason(failed.job_id) == reason
        rows, _ = Scorer(admin, world.protocol, again, log=quiet).score_batch(batch)
    assert rows[0]["status"] == "scoring_failed"
    assert f"charged by hand: {reason}" in rows[0]["status_detail"]


# --- faults-r9 FR9-1, security-r9 SEC-R9-1: the backstop for code it cannot interrupt -------


def _job_payload(**extra: Any) -> dict[str, Any]:
    return {
        "job_id": "a-1",
        "attempt": 1,
        "dispatch_token": "e1-abc",
        "episode_id": "admin",
        "spec": GOOD,
        "spec_hash": _h(GOOD),
        "params": int(S.validate(GOOD)["params"]),
        "est_seconds": 100.0,
        "seed": 1003,
        "stop_at": 5000,
        "eval_heldout": True,
        "init_seed_offset": 0,
        "deadline_unix": None,
        **extra,
    }


def _job_stores() -> tuple[MemoryKV, MemoryKV]:
    progress, tokens = MemoryKV(), MemoryKV()
    tokens.put(dispatch_key("a-1"), "e1-abc")
    return progress, tokens


ENV = {"torch": "2.7.0+cu128", "cuda": "12.8", "gpu": "NVIDIA H100 80GB HBM3", "driver": "1",
       "task_code_hash": "t" * 64}  # fmt: skip


def test_the_watchdog_marks_an_attempt_that_outlives_the_backstop() -> None:
    """A body stuck past start + backstop + grace (a compile that never returns to the step
    loop): the progress record gets the watchdog's `backstop` mark, with the run's identity and
    provenance from the start; a body that returns in time gets no mark."""
    progress, tokens = _job_stores()
    seen: list[Any] = []

    def stuck(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        cb({"step": 0, "dev_ce": 10.4, "train_diag_ce": 10.4, "train_loss": None})
        time.sleep(0.6)
        seen.append(progress.get(progress_key("a-1", 1)))
        return run_result(payload, [], status="done")

    run_job(_job_payload(), stuck, kind="gpu", progress=progress, tokens=tokens,
            train_backstop_s=0.1, watchdog_grace_s=0.1, provenance=lambda: ENV)  # fmt: skip
    (marked,) = seen
    assert marked["backstop"]["status"] == "timeout"
    assert marked["backstop"]["error"] == jobs.BACKSTOP_ERROR
    assert marked["env"] == ENV and marked["spec_hash"] == _h(GOOD) and marked["seed"] == 1003
    assert [p["step"] for p in marked["curve"]] == [0]
    progress, tokens = _job_stores()

    def quick(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        return run_result(payload, [], status="done")

    run_job(_job_payload(), quick, kind="gpu", progress=progress, tokens=tokens,
            train_backstop_s=0.1, watchdog_grace_s=0.1, provenance=lambda: ENV)  # fmt: skip
    time.sleep(0.3)
    record = progress.get(progress_key("a-1", 1))
    assert "backstop" not in record and record["env"] == ENV


def test_the_watchdog_marks_a_trainer_whose_first_step_outlives_the_backstop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real trainer (CPU, eager, a tiny spec; its step-0 evaluation alone takes about 6 s
    here) with a 2-s backstop and a first train_step that sleeps: train() checks the backstop
    only between steps, so the step-0 evaluation and the first step run past it; the watchdog
    marks the attempt meanwhile (with the trainer's own env), and train() then stops as
    `timeout` after one step."""
    import nasbench.task.train as T

    real_step = T._Run.train_step  # pyright: ignore[reportPrivateUsage]
    slept: list[float] = []

    def slow_step(self: Any) -> None:
        if not slept:
            slept.append(time.time())
            time.sleep(1.0)
        real_step(self)

    monkeypatch.setattr(T._Run, "train_step", slow_step)  # pyright: ignore[reportPrivateUsage]
    tiny = S.plain_spec(1, 64, 2, 128, name="tiny")
    progress, tokens = _job_stores()
    marks: list[Any] = []

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        result = T.train(tiny, 0, stop_at=4, progress_cb=cb, compile_model=False,
                         timeout_unix=timeout_unix)  # fmt: skip
        marks.append(progress.get(progress_key("a-1", 1)).get("backstop"))
        return dict(result)

    payload = _job_payload(spec=tiny, spec_hash=_h(tiny), params=int(S.validate(tiny)["params"]))
    started = time.time()
    result = run_job(payload, body, kind="gpu", progress=progress, tokens=tokens,
                     train_backstop_s=2.0, watchdog_grace_s=0.1,
                     provenance=jobs.trainer_env)  # fmt: skip
    assert slept and slept[0] > started + 2.0  # the first step began after the backstop
    assert marks[0] is not None and marks[0]["unix"] >= started + 2.1
    assert result["status"] == "timeout" and result["steps_done"] == 1
    record = progress.get(progress_key("a-1", 1))
    assert record["env"]["task_code_hash"] == T.task_code_hash()


def test_a_modal_timeout_after_the_backstop_is_a_charged_timeout() -> None:
    """ModalExecutor: FunctionTimeoutError for an attempt the watchdog marked, or that started
    more than the backstop ago, is `finished` with the charged timeout (curve and env from the
    progress record); one that started recently, or never started, is still `gone`."""
    backend, progress = ScriptedBackend(), MemoryKV()
    now = 2_000_000.0
    executor = ModalExecutor(backend, progress, lambda p: ("gpu", {}), clock=lambda: now)
    handle = executor.dispatch(_job_payload())
    timeout = "FunctionTimeoutError: the function hit its timeout of 86400s"
    backend.outcomes["fc-1"] = CallOutcome("failed", error=timeout)
    assert executor.poll(handle).state == "gone"  # never started
    identity = {k: _job_payload()[k] for k in jobs.IDENTITY_KEYS}
    curve = [{"step": 0, "dev_ce": 10.4, "train_diag_ce": 10.3}]
    base = {"job_id": "a-1", "attempt": 1, "kind": "gpu", "curve": curve, "env": ENV} | identity
    progress.put(progress_key("a-1", 1), base | {"started_unix": now - 600.0})
    assert executor.poll(handle).state == "gone"  # an early end: an infra loss
    progress.put(progress_key("a-1", 1), base | {"started_unix": now - 85_000.0})
    poll = executor.poll(handle)
    assert poll.state == "finished" and poll.result is not None
    assert poll.result["status"] == "timeout" and poll.result["error"] == jobs.BACKSTOP_ERROR
    assert poll.result["env"] == ENV and poll.result["curve"] == curve
    assert poll.result["container"]["synthesized"] == "backstop"
    assert poll.started_unix == now - 85_000.0 and poll.ended_unix == now
    mark = {"status": "timeout", "error": jobs.BACKSTOP_ERROR, "unix": now - 900.0}
    progress.put(progress_key("a-1", 1), base | {"started_unix": now - 1_000.0, "backstop": mark})
    assert executor.poll(handle).state == "finished"  # the watchdog's mark decides
    backend.outcomes["fc-1"] = CallOutcome("failed", error="InternalFailure: lost")
    assert executor.poll(handle).state == "gone"  # only Modal's timeout


def _modal_broker(started_ago: float) -> tuple[Broker, dict[str, Any]]:
    """A broker over ModalExecutor whose every call ends in FunctionTimeoutError, its progress
    record started `started_ago` seconds before."""
    backend, progress = ScriptedBackend(), MemoryKV()
    timeout = "FunctionTimeoutError: the function hit its timeout of 86400s"

    class Timeouts(ScriptedBackend):
        def spawn(self, kind: JobKind, payload: dict[str, Any]) -> str:
            call_id = super().spawn(kind, payload)
            identity = {k: payload.get(k) for k in jobs.IDENTITY_KEYS}
            record = {
                "job_id": payload["job_id"],
                "attempt": payload["attempt"],
                "kind": kind,
                "started_unix": time.time() - started_ago,
                "curve": [],
                "env": ENV,
            }
            progress.put(progress_key(payload["job_id"], payload["attempt"]), record | identity)
            self.outcomes[call_id] = CallOutcome("failed", error=timeout)
            return call_id  # fmt: skip

    backend = Timeouts()
    executor = ModalExecutor(backend, progress, lambda p: ("gpu", {}))
    config = BrokerConfig(capacity=4, admin_slots=2)
    broker = Broker(validate=S.validate, executor=executor, config=config)
    return broker, {"backend": backend}


def _admin_job_status(broker: Broker) -> dict[str, Any]:
    admin = InProcessAdmin(broker)
    payload = {"specs": [GOOD], "seeds": [1003], "stop_at": 5000, "eval_heldout": True,
               "init_seed_offset": 0, "tag": "score:x"}  # fmt: skip
    (row,) = admin.call("submit", payload)["jobs"]
    broker.start_scheduler(0.002)
    try:
        for _ in range(2000):
            job = admin.call("job", {"job_id": row["job_id"]})
            if job["status"] not in ("queued", "dispatched", "running"):
                return job
            time.sleep(0.005)
    finally:
        broker.stop_scheduler()
    raise AssertionError("the job never ended")


def test_the_broker_charges_a_backstop_timeout_and_still_requeues_an_early_one() -> None:
    """Broker level: a scoring job whose call hit Modal's timeout after the backstop is
    `timeout` with its GPU seconds charged; one whose attempts end early is requeued and then
    infra_failed (uncharged), as before."""
    broker, _ = _modal_broker(started_ago=90_000.0)
    job = _admin_job_status(broker)
    assert job["status"] == "timeout" and job["gpu_seconds"] > 80_000
    assert job["error"] == jobs.BACKSTOP_ERROR
    broker, extra = _modal_broker(started_ago=60.0)
    job = _admin_job_status(broker)
    assert job["status"] == "infra_failed" and not job["gpu_seconds"]
    assert len(extra["backend"].spawned) == 2  # requeued once


def test_a_seed_at_the_backstop_fails_its_candidate_and_the_others_still_count(
    world: World, tmp_path: Path  # noqa: F811
) -> None:
    """End to end on the scoring doubles: one seed of a candidate ends `timeout` (what the
    executor now makes of a run that hit Modal's limit after the backstop): k = 1 scoring_failed
    (was pending: retried as infra), and with k = 2 the other, passing candidate decides."""
    slow = _h(BIG_ERR)

    def faults(payload: dict[str, Any]) -> FaultKind | None:
        return "timeout" if (payload["spec_hash"], payload["seed"]) == (slow, 1007) else None

    batch = "batch-slow"
    with live_broker(fast_executor(heldout, fault=faults)) as broker:
        admin = InProcessAdmin(broker)
        _ranked_episode(broker, batch, 0, [BIG_ERR])
        _ranked_episode(broker, batch, 1, [SMALL_GOOD, BIG_ERR])
        calibration = RunStore(Path(world.protocol.calibration_runs))
        store = RunStore(tmp_path / "scores.jsonl", fallbacks=[calibration])
        rows, _ = Scorer(admin, world.protocol, store, log=quiet).score_batch(batch)
    by_unit = {r["unit"]: r for r in rows}
    assert by_unit[0]["status"] == "scoring_failed" and "1007" in by_unit[0]["status_detail"]
    assert "timeout" in by_unit[0]["status_detail"]
    assert (by_unit[1]["status"], by_unit[1]["winner_rank"]) == ("scored", 1)
    assert by_unit[1]["candidates"][1]["status"] == "scoring_failed"


def _loop_spec(loop: int) -> dict[str, Any]:
    """The baseline's first layer looped `loop` times (security-r9's legal slow final)."""
    spec = json.loads(json.dumps(S.baseline_spec()))
    first = dict(spec["layers"][0])
    first["loop"] = loop
    spec["name"] = f"loop{loop}"
    spec["layers"] = [first]
    spec["ffns"] = {first["ffn"]: spec["ffns"][first["ffn"]]}
    return spec


def test_slow_candidates_run_a_canary_and_need_a_confirmed_plan(
    world: World,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """security-r9 SEC-R9-1 (3, 4), faults-r9 FR9-1 (5), soak-r9 SOAK-R9-7: a final looping one
    layer 30,000 times (est about 65 h per run) and a normal one. `--plan` prints each spec's
    est_seconds, applications, runs to go, GPU-hours and $ and submits nothing; without
    `--confirm-slow` the command refuses; with it the confirmation is logged in the run store,
    the slow spec runs one seed first (canary), whose charged timeout fails the candidate at
    once (the other 19 seeds never run), and the normal spec scores. The admin slots reserved
    for the command are set back afterwards (fairness-r9 FR9-1)."""
    score_script = _load_script("score")
    slow = _loop_spec(30_000)
    report = S.validate(slow)
    assert report["ok"] and report["est_seconds"] > 86_400 and report["applications"] == 30_000
    slow_hash = str(report["spec_hash"])

    def faults(payload: dict[str, Any]) -> FaultKind | None:
        return "timeout" if payload["spec_hash"] == slow_hash else None

    batch = "batch-plan"
    out = tmp_path / "out"
    with live_broker(fast_executor(heldout, fault=faults), admin_slots=0) as broker:
        admin = InProcessAdmin(broker)
        monkeypatch.setattr(score_script, "connect", lambda target: admin)  # pyright: ignore
        _ranked_episode(broker, batch, 0, [slow])
        _ranked_episode(broker, batch, 1, [GOOD])
        base = [batch, "--admin", "x", "--protocol", str(world.tmp / "protocol.json"),
                "--out", str(out), "--runs-dir", str(tmp_path / "runs")]  # fmt: skip
        jobs_before = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
        assert score_script.main([*base, "--plan"]) == 0
        printed = capsys.readouterr().out
        assert "scoring plan" in printed and slow_hash[:12] in printed and "SLOW" in printed
        assert "canary first" in printed and "applications   30000" in printed
        assert len(admin.call("jobs", {"episode_id": "admin"})["jobs"]) == jobs_before
        assert score_script.main([*base, "--admin-slots", "4"]) == 2
        assert "--confirm-slow" in capsys.readouterr().err
        assert admin.call("status", {})["admin_slots"] == 0  # set back after the refusal
        assert score_script.main([*base, "--admin-slots", "4", "--confirm-slow"]) == 0
        assert admin.call("status", {})["admin_slots"] == 0  # set back at the end
        jobs = admin.call("jobs", {"episode_id": "admin"})["jobs"][jobs_before:]
    slow_jobs = [j for j in jobs if j["spec_hash"] == slow_hash]
    assert len(slow_jobs) == 1 and slow_jobs[0]["seed"] == world.protocol.scoring_seeds[0]
    rows = [json.loads(line) for line in (out / f"{batch}.jsonl").read_text().splitlines()]
    by_unit = {r["unit"]: r for r in rows}
    assert by_unit[0]["status"] == "scoring_failed" and "timeout" in by_unit[0]["status_detail"]
    assert by_unit[1]["status"] == "scored"
    notes = [
        json.loads(line) for line in (out / "run_store" / "runs.jsonl").read_text().splitlines()
    ]
    assert [n["note"] for n in notes if "note" in n] == ["confirm_slow"]


def test_a_canary_that_trains_clears_the_other_seeds(
    world: World, tmp_path: Path  # noqa: F811
) -> None:  # noqa: F811
    """A slow spec whose canary trains runs its other 19 seeds next and is scored as usual."""
    slow = _loop_spec(1_000)
    report = S.validate(slow)
    assert report["est_seconds"] > 7_200
    batch = "batch-canary"
    with live_broker(fast_executor(heldout)) as broker:
        admin = InProcessAdmin(broker)
        _ranked_episode(broker, batch, 0, [slow])
        calibration = RunStore(Path(world.protocol.calibration_runs))
        store = RunStore(tmp_path / "scores.jsonl", fallbacks=[calibration])
        seen: list[dict[str, Any]] = []

        def confirm(plan: dict[str, Any]) -> bool:
            seen.append(plan)
            return True

        rows, summary = Scorer(admin, world.protocol, store, log=quiet).score_batch(
            batch, confirm=confirm
        )
    (plan,) = seen
    assert plan["needs_confirmation"] and plan["specs"][0]["canary"]
    assert plan["specs"][0]["runs_to_go"] == 20 and summary["plan"] == plan
    assert rows[0]["status"] == "scored" and len(rows[0]["heldout_ce"]) == 20


# --- fairness-r9 FR9-1: all 16 at once, checked at launch -----------------------------------

STATUS_RESERVED = {"capacity": 16, "admin_slots": 0, "reserved_slots": 1, "open_episodes": ["e"],
                   "mock_capacity": 64, "reserved_mock_slots": 0}  # fmt: skip
STATUS_ADMIN = {"capacity": 16, "admin_slots": 4, "reserved_slots": 4, "open_episodes": [],
                "mock_capacity": 64, "reserved_mock_slots": 0}  # fmt: skip
STATUS_IDLE = {"capacity": 16, "admin_slots": 0, "reserved_slots": 0, "open_episodes": [],
               "mock_capacity": 64, "reserved_mock_slots": 0}  # fmt: skip


def _sixteen(**overrides: Any) -> BatchConfig:
    cells = [{"agent": "terminus-2", "route": "openai", "model": "gpt-6-luna"}] * 16
    return BatchConfig.model_validate(_config_batch(slots=1, cells=cells, **overrides))


def test_all_at_once_is_checked_against_the_deployed_pool() -> None:
    """fairness-r9 FR9-1's three statuses: another open episode (reserved_slots 1) leaves 15
    slots, so 16 one-slot units are refused at the preflight (it used to run 16 and the 16th
    create got a 409); an admin reservation of 4 leaves 12 (it used to run two waves 10 h
    apart); an idle broker runs all 16. reserved_slots already holds the admin slots: they are
    not subtracted twice. A scored batch also refuses any open episode or admin reservation."""
    pilot = _sixteen(all_at_once=True)
    assert pilot.deployed_concurrency(STATUS_RESERVED) == 15
    assert pilot.deployed_concurrency(STATUS_ADMIN) == 12
    assert pilot.deployed_concurrency(STATUS_IDLE) == 16
    assert pilot.deployed_concurrency({"capacity": 16, "admin_slots": 4}) == 12  # older status
    problems = pilot.all_at_once_problems(STATUS_RESERVED, 16)
    assert len(problems) == 1 and "16 > 15 free slots" in problems[0]
    assert "16 > 12 free slots" in pilot.all_at_once_problems(STATUS_ADMIN, 16)[0]
    assert pilot.all_at_once_problems(STATUS_IDLE, 16) == []
    assert pilot.all_at_once_problems(None, 16) == []  # a devserver: nothing to read
    scored = BatchConfig.model_validate(
        _scored_batch(slots=1, all_at_once=True, cells=[{"agent": "terminus-2",
                      "route": "openai", "model": "gpt-6-luna"}] * 4)  # fmt: skip
    )
    assert scored.all_at_once_problems(STATUS_IDLE, 4) == []
    busy = scored.all_at_once_problems(STATUS_RESERVED, 4)
    assert any("reserved_slots 1" in p for p in busy) and any("1 other" in p for p in busy)
    assert any("admin_slots 4" in p for p in scored.all_at_once_problems(STATUS_ADMIN, 4))
    mock_open = {**STATUS_IDLE, "reserved_mock_slots": 2}
    assert any("reserved_mock_slots 2" in p for p in scored.all_at_once_problems(mock_open, 4))


def test_run_matrix_reads_the_pool_before_a_dry_run_and_refuses_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run now reads the deployed status and prints the pool and the all_at_once
    problems; a real run refuses before any proxy or sandbox starts."""
    from types import SimpleNamespace

    run_matrix = _load_script("run_matrix")
    config = tmp_path / "b.toml"
    cells = "".join(
        '\n[[cells]]\nagent = "terminus-2"\nroute = "openai"\nmodel = "gpt-6-luna"\n'
        for _ in range(16)
    )
    config.write_text(
        'batch = "aao"\ntask = "minparams"\npilot = true\nwallclock_sec = 1200\nslots = 1\n'
        'gateway_url = "https://gw.example"\nall_at_once = true\n' + cells
    )
    reads: list[str] = []

    def clock_check(admin: str) -> tuple[dict[str, object], dict[str, object]]:
        reads.append(admin)
        return dict(STATUS_RESERVED), {"skew_s": 0.0}

    text = SimpleNamespace(text=None, source="placeholder", protocol_sha256=None)

    def agent_text(config: Any, protocol: Any) -> Any:
        return text

    def render(*args: Any, **kwargs: Any) -> dict[str, str]:
        return {"task_dir": str(tmp_path)}

    monkeypatch.setattr(run_matrix, "agent_text", agent_text)
    monkeypatch.setattr(run_matrix, "render", render)
    monkeypatch.setattr(run_matrix, "start_clock_check", clock_check)
    args = SimpleNamespace(config=config, runs_dir=tmp_path / "runs", protocol=tmp_path / "p",
                           data_dir=tmp_path, dry_run=True, rerun_failed=False)  # fmt: skip
    assert asyncio.run(run_matrix.main_async(args)) == 0
    out = capsys.readouterr().out
    assert reads == ["modal"] and "deployed pool:" in out and "'concurrency': 15" in out
    assert "all_at_once: 16 episodes x 1 slots = 16 > 15 free slots" in out
    args.dry_run = False
    with pytest.raises(SystemExit, match="cannot start every unit at once"):
        asyncio.run(run_matrix.main_async(args))
    assert run_matrix.pool_at_start(STATUS_IDLE, 16) == {
        "capacity": 16, "admin_slots": 0, "reserved_slots": 0, "mock_capacity": 64,
        "reserved_mock_slots": 0, "open_episodes": 0, "concurrency": 16,
    }  # fmt: skip


def test_episodes_starting_after_the_batchs_first_are_flagged_in_an_all_at_once_batch() -> None:
    """The checker records each episode's start offset and the batch's spread; in an
    all_at_once batch an episode that started more than 10 min after the first is flagged."""
    first = inputs()
    late_export = export(jobs=[])
    late_export["episode"] |= {"episode_id": "ep-2", "started_utc": iso(900)}
    late = inputs(episode_id="ep-2", trial="b-u001-a1", export=late_export)
    check = check_batch("b", [first, late])
    assert check["summary"]["start_spread_s"] == 900.0
    assert check["episodes"]["ep-2"]["metrics"]["start_offset_s"] == 900.0
    assert "late_start" not in {f["code"] for f in check["episodes"]["ep-2"]["flags"]}
    first.all_at_once = late.all_at_once = True
    check = check_batch("b", [first, late])
    assert "late_start" in {f["code"] for f in check["episodes"]["ep-2"]["flags"]}
    assert "late_start" not in {f["code"] for f in check["episodes"]["ep-1"]["flags"]}


# --- security-r9 SEC-R9-3: bounded pane captures ----------------------------------------------


class _Pane(NasTmuxSession):
    """NasTmuxSession on the test's own tmux server with a plain bash (as the precompact tests'
    LocalSession)."""

    @property
    @override
    def _tmux_start_session(self) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
        return super()._tmux_start_session.replace("'bash --login'", "'bash --norc --noprofile'")


async def _pane(tmp_path: Path) -> tuple[_Pane, TmuxShell, list[dict[str, Any]]]:
    shell = TmuxShell(tmp_path)
    cuts: list[dict[str, Any]] = []
    pane = _Pane(
        session_name="terminus-2",
        environment=cast(BaseEnvironment, shell),
        logging_path=tmp_path / "terminus_2.pane",  # pyright: ignore[reportArgumentType]
        local_asciinema_recording_path=None,
        remote_asciinema_recording_path=None,
    )
    await pane.start()  # upstream's start: the first pane, then the 10M global history limit
    limit = await shell.exec("tmux display-message -p -t terminus-2 '#{history_limit}'")
    pane.history_lines = int((limit.stdout or "").strip())
    pane.on_capture_cut = cuts.append
    return pane, shell, cuts


async def _settle(shell: TmuxShell, needle: str, target: str = "terminus-2") -> None:
    for _ in range(400):
        out = await shell.exec(f"tmux capture-pane -p -t {target}")
        if needle in (out.stdout or ""):
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"{needle!r} never appeared")


@needs_tmux
def test_a_new_window_cannot_make_the_capture_read_its_10m_line_history(tmp_path: Path) -> None:
    """`tmux new-window` typed by the agent gives a pane under the 10,000,000-line global limit
    upstream sets; `seq 1 300000` there made upstream's `-S -` capture return 300,002 lines.
    The capture now asks for the first pane's own limit in lines (2,000 by default)."""

    async def run() -> None:
        pane, shell, cuts = await _pane(tmp_path)
        try:
            assert pane.history_lines == 2000
            await shell.exec("tmux new-window -t terminus-2")
            limit = await shell.exec("tmux display-message -p -t terminus-2 '#{history_limit}'")
            assert int(limit.stdout or 0) == 10_000_000  # the agent's new pane
            await shell.exec("tmux send-keys -t terminus-2 \"seq 1 300000; echo DO''NE\" Enter")
            await _settle(shell, "DONE")
            text = await pane.capture_pane(capture_entire=True)
            lines = text.splitlines()
            assert len(lines) <= 2000 + 60 and "300000" in text and cuts == []
            upstream = await shell.exec("tmux capture-pane -p -S - -t terminus-2")
            assert len((upstream.stdout or "").splitlines()) > 300_000  # what it read before
        finally:
            await shell.exec("tmux kill-server")

    asyncio.run(run())


@needs_tmux
def test_captures_are_cut_to_the_byte_cap_and_fall_back_to_the_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 2,000 x 2,000 window filled with long lines, and a combining-mark flood: each capture
    stays within the byte cap (64 KiB here), is valid UTF-8, is reported (`on_capture_cut`),
    and that turn's output falls back to upstream's visible screen. The first pane's capture
    before any of it is byte-identical to upstream's own."""
    monkeypatch.setattr(terminus_mod, "PANE_CAPTURE_MAX_BYTES", 64 * 1024)

    async def run() -> None:
        pane, shell, cuts = await _pane(tmp_path)
        try:
            await shell.exec("tmux send-keys -t terminus-2 \"seq 1 500; echo FIR''ST\" Enter")
            await _settle(shell, "FIRST")
            ours = await pane.capture_pane(capture_entire=True)
            upstream = await shell.exec("tmux capture-pane -p -S - -t terminus-2")
            assert ours == upstream.stdout and cuts == []
            assert (await pane.capture_pane()) == (
                await shell.exec("tmux capture-pane -p -t terminus-2")
            ).stdout
            pane._previous_buffer = ours  # pyright: ignore[reportPrivateUsage]
            await shell.exec("tmux resize-window -t terminus-2 -x 2000 -y 2000")
            fill = "for i in $(seq 1 400); do printf 'x%.0s' $(seq 1 1990); echo; done; echo FU''LL"
            await shell.exec(f"tmux send-keys -t terminus-2 {shlex.quote(fill)} Enter")
            await _settle(shell, "FULL")
            started = time.monotonic()
            output = await pane.get_incremental_output()
            assert time.monotonic() - started < 5
            assert cuts and cuts[0]["entire"] and cuts[0]["bytes"] <= 64 * 1024
            assert output.startswith("Current Terminal Screen:")  # upstream's fallback
            flood = (
                "printf 'e'; for i in $(seq 1 30); do printf '\\xcc\\x81%.0s' $(seq 1 1000); "
                "done; echo; echo FLO''OD"
            )
            await shell.exec(f"tmux send-keys -t terminus-2 {shlex.quote(flood)} Enter")
            await _settle(shell, "FLOOD")
            text = await pane.capture_pane(capture_entire=True)
            assert len(text.encode("utf-8")) <= 64 * 1024
        finally:
            await shell.exec("tmux kill-server")

    asyncio.run(run())


def test_the_new_content_search_is_upstreams() -> None:
    """`new_pane_content` (run in a worker thread) answers as upstream's `_find_new_content`."""
    cases = [
        (None, "a\nb\n"),
        ("a\nb", "a\nb\nc\n"),
        ("x", "a\nb\n"),
        ("$ ls\nfoo\n$ ", "$ ls\nfoo\n$ echo hi\nhi\n$ "),
        ("one line", "one line and more"),
    ]
    for previous, current in cases:
        session = object.__new__(TmuxSession)
        session._previous_buffer = previous  # pyright: ignore[reportPrivateUsage]
        expected = asyncio.run(session._find_new_content(current))  # pyright: ignore
        assert new_pane_content(previous, current) == expected


def test_cut_captures_and_failed_outputs_are_counted_by_the_checker() -> None:
    """`pane_capture_truncated` events flag the episode; `output_failed_midstream` events are
    counted (soak-r9 SOAK-R9-1's partial texts)."""
    events = [
        {"t": T0.timestamp() + 100, "event": "pane_capture_truncated", "turn": 3, "entire": True,
         "bytes": 50_331_648},
        {"t": T0.timestamp() + 200, "event": "output_failed_midstream", "chars": 120_000},
    ]  # fmt: skip
    check = check_episode(inputs(terminus_events=events), T)
    assert check["metrics"]["pane_captures_truncated"] == 1
    assert check["metrics"]["outputs_failed_midstream"] == 1
    assert "pane_capture_truncated" in {f["code"] for f in check["flags"]}


def test_an_open_episode_without_its_host_manifest_is_a_note_not_tampering() -> None:
    """soak-r9 SOAK-R9-5: a mid-run check flagged host_log_tampered on every open Terminus-2
    episode (the manifest is written at the end of the run); now a note. A closed one without
    it is still flagged."""
    live = export()
    live["episode"] |= {"closed_utc": None, "close_reason": None}
    check = check_episode(inputs(export=live, host_dir=True), T)
    assert "host_log_tampered" not in {f["code"] for f in check["flags"]}
    assert "host manifest not written yet (the episode is open)" in check["notes"]
    check = check_episode(inputs(host_dir=True), T)
    assert "host_log_tampered" in {f["code"] for f in check["flags"]}


def test_a_dead_terminals_wait_does_not_make_the_next_wait_look_early() -> None:
    """soak-r9 SOAK-R9-4: a kill during a 180-s wait: the old terminal's `nas wait` process
    went on polling until +405 s; the next reply's own wait (typed in the new pane, done at
    once: nothing left to wait for) came back at +160 while the orphaned polls ran, and was
    flagged as an early return. The chain now ends at the restart."""
    from nasbench.scoring.fairness import llm_calls, terminus_waits, wait_chains
    from tests.test_fairness import terminus_step, wait_polls

    records = [llm(100), llm(150), llm(160), llm(500)] + wait_polls(105.5, 405)
    steps = [
        terminus_step(104.9, "nas wait --all --timeout 300\n", 180),
        terminus_step(154.9, "nas wait --all --timeout 300\n", 180),
    ]
    restart = unix(iso(140.0))
    assert restart is not None
    calls, chains = llm_calls(records), wait_chains(records)
    before = terminus_waits(calls, chains, steps, None, T)
    assert before["early_returns"] == 2  # without the restart both look early
    after = terminus_waits(calls, chains, steps, None, T, [restart])
    assert after["restart_cut_waits"] == 1 and after["early_returns"] == 0
    event = {"t": restart, "event": "terminal_restart", "where": "pane_poll", "commands_dropped": 0}
    check = check_episode(inputs(records, steps=steps, terminus_events=[event]), T)
    assert "wait_early_return" not in {f["code"] for f in check["flags"]}


@pytest.mark.parametrize(
    ("status", "line"),
    [
        ("running", "checkpoints: requested, saved when the job ends"),
        ("queued", "checkpoints: requested, saved when the job ends"),
        ("failed", "checkpoints: requested, none saved (failed)"),
        ("infra_failed", "checkpoints: requested, none saved (infra_failed)"),
    ],
)
def test_nas_show_says_no_checkpoint_was_saved_for_an_ended_job(
    monkeypatch: pytest.MonkeyPatch, status: str, line: str
) -> None:
    """soak-r9 SOAK-R9-6: `nas show` said 'saved when the job ends' for a job that had ended
    without any checkpoint."""
    import argparse

    from nasbench.cli import nas

    job = {"job_id": "j-1", "status": status, "checkpoints": True, "checkpoints_saved": None}

    def fake_call(cfg: object, op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return job

    monkeypatch.setattr(nas, "call", fake_call)
    lines = nas.cmd_show(argparse.Namespace(job="j-1"), cast(Any, None)).lines
    assert any(line in entry for entry in lines)


# --- soak-r9 SOAK-R9-3: a deleted tmux socket -------------------------------------------------


@needs_tmux
def test_a_deleted_tmux_socket_is_recreated_not_restarted(tmp_path: Path) -> None:
    """The agent deletes tmux's socket directory (`rm -rf /tmp/tmux-*`): has-session says
    "error connecting to" although the server still runs the agent's shell. The recorded
    server pid gets SIGUSR1, tmux recreates its socket, and the check reads the session alive
    (nothing restarted, dropped or noted; the event is reported). A server that is really gone
    still reads gone."""
    from nasbench.agents.terminus import record_server_pid, tmux_session_check

    async def run() -> None:
        pane, shell, _ = await _pane(tmp_path)
        revived: list[dict[str, Any]] = []
        pane.on_socket_revived = revived.append
        try:
            await record_server_pid(pane)
            assert isinstance(pane.server_pid, int) and pane.server_pid > 0
            await shell.exec(f"tmux send-keys -t terminus-2 {shlex.quote('X=kept')} Enter")
            await shell.exec('rm -r "$TMUX_TMPDIR"/tmux-*')
            raw = await shell.exec("tmux has-session -t terminus-2")
            assert "error connecting to" in (raw.stderr or "")
            check = await tmux_session_check(pane)
            assert check.alive is True and revived == [
                {"server_pid": pane.server_pid, "revived": True}
            ]
            await shell.exec("tmux send-keys -t terminus-2 'echo $X-$((40+2))' Enter")
            await _settle(shell, "kept-42")  # the same shell, its state intact
            await shell.exec("tmux kill-server")
            for _ in range(40):  # "server exited unexpectedly" while it shuts down: no evidence
                check = await tmux_session_check(pane)
                if check.alive is not None:
                    break
                await asyncio.sleep(0.05)
            assert check.alive is False and len(revived) == 1  # no server: no revival tried
        finally:
            await shell.exec("tmux kill-server")

    asyncio.run(run())


def test_round_9_is_an_agent_facing_change() -> None:
    """The charged-failure wording of TASK.md (both tasks) and `nas show`'s ended-job line."""
    from nasbench.agents.adaptations import AGENT_FACING_CHANGES

    # found by name: later entries follow it (the head-dimension fix's, recorded by key freeze)
    entry = next(e for e in AGENT_FACING_CHANGES if e.startswith("2026-11-16 (hardening round 9"))
    for phrase in ("a GPU error that repeats when rerun", "23.5 hours", "none saved"):
        assert phrase in entry, phrase
    for task in ("minparams", "mincap"):
        text = (ROOT / "harbor_tasks" / task / "instruction.md.j2").read_text()
        assert "(non-finite loss, a GPU error that repeats when rerun, out of memory, or " in text
        assert "training not finished within 23.5 hours)" in text
        assert "within 24 hours" not in text


def test_the_answers_call_bound_counts_the_summary_text_not_its_reasoning(
    tmp_path: Path,
) -> None:
    """fairness-r9 FR9-5: the answers call resends the summary's text only (upstream), but its
    bound counted the summary call's whole output, reasoning included: a summary with 20K tokens
    of reasoning and a 2-KB text at the 272K edge looked 20K tokens bigger than it is."""
    from harbor.llms.base import LLMResponse
    from harbor.models.metric import UsageInfo

    from nasbench.agents.adaptations import SUMMARY_MESSAGE_TOKENS
    from nasbench.agents.terminus import NasTerminus2, text_tokens_bound

    agent = NasTerminus2(
        logs_dir=tmp_path, model_name="openai/gpt-5.4-mini", nas_task="minparams",
        nas_wallclock_sec=600, nas_gateway_url="http://gw",
        nas_gateway_host="real-gw.example.modal.run", nas_admin="fake",
    )  # fmt: skip
    text = "s" * 2_000
    usage = UsageInfo(prompt_tokens=240_000, completion_tokens=21_000, cache_tokens=0, cost_usd=0)
    agent._summary_responses["summary"] = LLMResponse(content=text, usage=usage)  # pyright: ignore
    bound = agent._summary_prompt_bound("q", [], "answers")  # pyright: ignore
    expected = 240_000 + text_tokens_bound(text) + SUMMARY_MESSAGE_TOKENS + text_tokens_bound("q")
    assert bound == expected and bound < 240_000 + 21_000
    # a summary whose text bound is above its output count keeps the output count
    usage = UsageInfo(prompt_tokens=240_000, completion_tokens=500, cache_tokens=0, cost_usd=0)
    agent._summary_responses["summary"] = LLMResponse(content=text, usage=usage)  # pyright: ignore
    assert agent._summary_prompt_bound("q", [], "answers") == (  # pyright: ignore
        240_000 + 500 + SUMMARY_MESSAGE_TOKENS + text_tokens_bound("q")
    )


# --- fairness-r9 FR9-3 (minor): served model and service tier ---------------------------------


async def test_the_gateway_records_the_served_model_and_service_tier() -> None:
    """Anthropic's message.model and usage.service_tier, and a Responses response's model and
    service_tier, are on every call record."""
    import httpx

    from tests.test_gateway_app import (
        ANT_BODY,
        ANT_HEADERS,
        OAI_KEY,
        SSE,
        gateway,
        respond,
        sse,
        wait_for_logs,
    )

    usage = {"input_tokens": 10, "output_tokens": 1, "service_tier": "priority"}
    message = {"id": "msg_1", "model": "claude-haiku-5-5-20261001", "usage": usage}
    start = {"type": "message_start", "message": message}
    end = [{"type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 3}}, {"type": "message_stop"}]  # fmt: skip

    async def anthropic(request: httpx.Request) -> httpx.Response:
        return respond(200, content=b"".join(sse(start, *end)), content_type=SSE)

    async with gateway(anthropic) as gw, httpx.AsyncClient() as client:
        await client.post(gw.url + "/anthropic/v1/messages", headers=ANT_HEADERS, json=ANT_BODY)
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["served_model"] == "claude-haiku-5-5-20261001" and rec["service_tier"] == "priority"
    usage = {"input_tokens": 600, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 1}
    done = {"id": "resp_1", "status": "completed", "model": "gpt-6-luna-2026-09-01",
            "service_tier": "default", "usage": usage}  # fmt: skip
    events = [{"type": "response.completed", "response": done}]

    async def openai(request: httpx.Request) -> httpx.Response:
        data = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()
        return respond(200, content=data, content_type=SSE)

    body = {"model": "gpt-6-luna", "stream": True, "store": False, "input": "q"}
    async with gateway(openai) as gw, httpx.AsyncClient() as client:
        headers = {"authorization": f"Bearer {OAI_KEY}"}
        await client.post(gw.url + "/openai/v1/responses", headers=headers, json=body)
        (rec,) = await wait_for_logs(gw, 1)
    assert rec["served_model"] == "gpt-6-luna-2026-09-01" and rec["service_tier"] == "default"


def test_more_than_one_served_model_or_a_non_default_tier_is_flagged() -> None:
    same = [llm(10 + 60 * k, served_model="m-1", service_tier="standard") for k in range(19)]
    check = check_episode(inputs(same), T)
    assert check["metrics"]["served_models"] == {"m-1": 19}
    codes = {f["code"] for f in check["flags"]}
    assert "served_model_changed" not in codes and "service_tier_not_default" not in codes
    mixed = same[:10] + [
        llm(700 + 60 * k, served_model="m-2", service_tier="flex") for k in range(3)
    ]
    codes = {f["code"] for f in check_episode(inputs(mixed), T)["flags"]}
    assert {"served_model_changed", "service_tier_not_default"} <= codes


# --- faults-r9 FR9-5 (minor): an upload's stalled time is recorded -----------------------------


def test_a_retried_upload_records_its_attempts_and_stalled_seconds(tmp_path: Path) -> None:
    """A batch upload that hung once, then landed: `upload_directory` returns 2 attempts and
    the stalled seconds, and run_job puts them in the result's `container.upload` (it was
    recorded nowhere); a failed upload records them too."""
    import contextlib
    import threading
    from collections.abc import Generator

    (tmp_path / "metrics.json").write_text("{}")
    release = threading.Event()

    class Batch:
        def put_file(self, local_file: str, remote_path: str) -> None:
            pass

    class Volume:
        n = 0

        @contextlib.contextmanager
        def batch_upload(self, force: bool = False) -> Generator[Batch]:
            Volume.n += 1
            first = Volume.n == 1
            yield Batch()
            if first:
                release.wait(30)

    stats = jobs.upload_directory(Volume(), tmp_path, "ep/j/a1", timeout_s=0.3)
    release.set()
    assert stats["attempts"] == 2 and 0.25 <= stats["stalled_s"] < 2
    progress, tokens = _job_stores()

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        return run_result(payload, [], status="done")

    def publish(directory: Path, rel_dir: str) -> dict[str, Any]:
        return {"attempts": 2, "stalled_s": 12.5}

    result = run_job(_job_payload(), body, kind="gpu", progress=progress, tokens=tokens,
                     files_root=tmp_path / "files", publish_files=publish)  # fmt: skip
    assert result["container"]["upload"] == {"attempts": 2, "stalled_s": 12.5}

    def failing(directory: Path, rel_dir: str) -> dict[str, Any]:
        raise jobs.UploadError("upload failed: x", {"attempts": 3, "stalled_s": 90.0})

    progress, tokens = _job_stores()
    result = run_job(_job_payload(), body, kind="gpu", progress=progress, tokens=tokens,
                     files_root=tmp_path / "files2", publish_files=failing)  # fmt: skip
    assert result["container"]["upload"] == {"attempts": 3, "stalled_s": 90.0}
    assert result["files"] is None and "upload failed" in result["files_error"]
