"""Post hoc scoring and the report, end to end on a live in-process broker whose held-out CEs
are scripted per spec, so every verdict and score has a known answer."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import random
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats as sps

from nasbench import stats
from nasbench.broker.core import Broker
from nasbench.broker.executor import FaultKind
from nasbench.gateway.logs import CallRecord
from nasbench.gateway.pricing import Usage
from nasbench.scoring.admin import InProcessAdmin
from nasbench.scoring.calibration import Calibration, freeze, run_calibration
from nasbench.scoring.calibration_analysis import analyze
from nasbench.scoring.plan import Plan
from nasbench.scoring.protocol import Protocol, ProtocolError
from nasbench.scoring.report import (
    Selection,
    TaskReport,
    UnvoidedRerunError,
    candidate_records,
    context_note,
    effort_note,
    episode_records,
    load_rows,
    write_report,
)
from nasbench.scoring.runs import RunKey, RunStore
from nasbench.scoring.score import PilotBatchError, Scorer, api_accounting, merge_rows
from nasbench.scoring.testing import fast_executor, live_broker
from nasbench.task import spec as S

BATCH = "batch-a"
GOOD = S.plain_spec(6, 384, 6, 1536, name="good")  # 0.005 better than the baseline
BAD = S.plain_spec(4, 384, 6, 1536, name="bad")  # 0.03 worse
BROKEN = S.plain_spec(5, 384, 6, 1536, name="broken")  # non-finite loss on seed 1003
SMALL = S.plain_spec(6, 192, 3, 768, name="small")  # mincap: 0.02 better than plain d192
SHIFTS = {
    S.validate(S.baseline_spec())["spec_hash"]: 0.0,
    S.validate(GOOD)["spec_hash"]: -0.005,
    S.validate(BAD)["spec_hash"]: 0.03,
    S.validate(BROKEN)["spec_hash"]: 0.0,
    S.validate(S.plain_spec(8, 192, 3, 768))["spec_hash"]: 0.10,
    S.validate(SMALL)["spec_hash"]: 0.08,
}
# Ranked final candidates (minparams, amendment 2026-11-16; batch RANKED below)
SMALL_GOOD = S.plain_spec(5, 320, 5, 1280, name="small-good")  # 0.004 better, smaller than GOOD
BORDER = S.plain_spec(7, 320, 5, 1280, name="border")  # passes at alpha, fails at alpha / 2
TIE_A = S.plain_spec(6, 256, 4, 1024, act="relu", name="tie-a")  # TIE_A and TIE_B: same params
TIE_B = S.plain_spec(6, 256, 4, 1024, act="silu", name="tie-b")
SHIFTS[S.validate(SMALL_GOOD)["spec_hash"]] = -0.004
SHIFTS[S.validate(TIE_A)["spec_hash"]] = -0.01
SHIFTS[S.validate(TIE_B)["spec_hash"]] = -0.01


def _run_noise(spec_hash: str, seed: int) -> float:
    return random.Random(f"{spec_hash}:{seed}:0").gauss(0.0, 0.002)


def _border_shift(spec: dict[str, Any]) -> float:
    """The shift that puts the paired_t20 upper bound halfway between its value at alpha 0.05
    and at 0.025 on the margin: the spec passes alone (k = 1) and fails as one of two."""
    base, cand = S.validate(S.baseline_spec())["spec_hash"], S.validate(spec)["spec_hash"]
    noise = np.array([_run_noise(cand, s) - _run_noise(base, s) for s in range(1000, 1020)])
    se = float(noise.std(ddof=1)) / math.sqrt(20)
    t_mid = (sps.t.ppf(0.95, 19) + sps.t.ppf(0.975, 19)) / 2
    return 0.01 - float(noise.mean()) - float(t_mid) * se


SHIFTS[S.validate(BORDER)["spec_hash"]] = _border_shift(BORDER)


def heldout(payload: Mapping[str, Any]) -> float:
    order = random.Random(f"order:{payload['seed']}").gauss(0.0, 0.01)
    key = f"{payload['spec_hash']}:{payload['seed']}:{payload.get('init_seed_offset', 0)}"
    noise = random.Random(key).gauss(0.0, 0.002)
    shift = SHIFTS.get(payload["spec_hash"], 0.05 * math.log(S.BASELINE_PARAMS / payload["params"]))
    return 3.30 + order + shift + noise


def fault(payload: dict[str, Any]) -> FaultKind | None:
    broken = payload["spec_hash"] == S.validate(BROKEN)["spec_hash"]
    return "failed" if broken and payload["seed"] == 1003 else None


# (agent, model, task, final spec or plan spec name, predicted delta, pass probability)
Episode = tuple[str, str, str, dict[str, Any] | str | None, float | None, float | None]
EPISODES: list[Episode] = [
    ("claude-code", "m1", "minparams", GOOD, -0.004, 0.9),
    ("claude-code", "m1", "minparams", GOOD, None, None),
    ("terminus-2", "m1", "minparams", BAD, 0.0, 0.7),
    ("terminus-2", "m1", "minparams", BROKEN, None, 0.5),
    ("terminus-2", "m2", "minparams", None, None, None),
    ("codex", "m2", "minparams", "cand_c", None, None),
    ("claude-code", "m1", "mincap", SMALL, -0.01, None),
]


def make_episodes(
    broker: Broker,
    plan: Plan,
    episodes: list[Episode] = EPISODES,
    batch: str = BATCH,
    pilot: bool = False,
    start: int = 0,
) -> list[str]:
    ids: list[str] = []
    for unit, (agent, model, task, spec, delta, prob) in enumerate(episodes, start):
        trial = f"{batch}-u{unit:03d}-a1"
        meta = {
            "agent": agent,
            "batch": batch,
            "trial": trial,
            "pilot": pilot,
            "context_policy": "equal" if agent == "terminus-2" else "native",
        }
        created = broker.admin_op(
            "create_episode",
            {"task": task, "wallclock_sec": 3600, "slots": 1, "model": model,
             "route": "anthropic", "effort": "high", "idempotency_key": trial, "meta": meta},
        )["result"]  # fmt: skip
        if spec is not None:
            final = plan.specs[spec] if isinstance(spec, str) else spec
            # A new final needs a prediction; the episodes without one stand for finals
            # registered before that rule (their stored prediction is cleared below).
            body: dict[str, Any] = {
                "spec": final,
                "predicted_delta": 0.0,
                "predicted_pass_prob": 0.5,
            }
            assert broker.agent_op(created["episode_id"], "final_set", body)["ok"]
            state = broker._state  # pyright: ignore[reportPrivateUsage]
            stored = state.episodes[created["episode_id"]].final
            assert stored is not None
            stored["predicted_delta"], stored["predicted_pass_prob"] = delta, prob
        broker.admin_op(
            "close_episode", {"episode_id": created["episode_id"], "reason": "deadline"}
        )
        # Closed at its deadline, as the Harbor host closes an episode that ran its course (an
        # earlier "deadline" close is a skewed host clock, which the void rule flags).
        by_id = broker._state.episodes  # pyright: ignore[reportPrivateUsage]
        closed = by_id[created["episode_id"]]
        closed.closed = closed.deadline
        ids.append(created["episode_id"])
    return ids


@dataclasses.dataclass
class World:
    broker: Broker
    protocol: Protocol
    store: RunStore
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    jobs_before_scoring: int
    tmp: Path


def quiet(_: str) -> None:
    pass


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    tmp = tmp_path_factory.mktemp("score")
    plan = Plan()
    with live_broker(fast_executor(heldout, fault=fault)) as broker:
        admin = InProcessAdmin(broker)
        calibration = RunStore(tmp / "cal.jsonl")
        run_calibration(admin, calibration, plan, log=quiet)
        cal = Calibration(calibration, plan)
        document = freeze(
            cal,
            analyze(cal, 200),
            approved_by="t",
            rule_id="paired_t20",
            cap="plain_d192",
            est_seconds="current",
        )
        (tmp / "protocol.json").write_text(json.dumps(document))
        protocol = Protocol.load(tmp / "protocol.json")
        make_episodes(broker, plan)
        jobs_before = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
        store = RunStore(tmp / "scores.jsonl", fallbacks=[calibration])
        scorer = Scorer(admin, protocol, store, log=quiet)
        rows, summary = scorer.score_batch(BATCH, exports_dir=tmp / "exports")
        yield World(broker, protocol, store, rows, summary, jobs_before, tmp)


def by_unit(world: World) -> dict[int, dict[str, Any]]:
    return {row["unit"]: row for row in world.rows}


def test_statuses_and_verdicts(world: World) -> None:
    rows = by_unit(world)
    assert [rows[u]["status"] for u in range(7)] == [
        "scored", "scored", "scored", "scoring_failed", "no_final", "scored", "scored",
    ]  # fmt: skip
    assert rows[0]["v1"]["passed"] and rows[0]["score"]["passed"]
    assert rows[0]["v1"]["mean_delta"] == pytest.approx(-0.005, abs=0.002)
    assert not rows[2]["v1"]["passed"] and rows[2]["v1"]["mean_delta"] == pytest.approx(
        0.03, abs=0.002
    )
    assert "1003" in rows[3]["status_detail"]
    assert rows[0]["track"] == "native" and rows[2]["track"] == "common"
    assert (rows[0]["agent"], rows[0]["unit"], rows[0]["attempt"]) == ("claude-code", 0, 1)


def test_scores_follow_the_formulas(world: World) -> None:
    rows = by_unit(world)
    soft = world.protocol.soft
    for unit in (0, 2):
        row = rows[unit]
        params, d = row["final"]["params"], row["v1"]["mean_delta"]
        r = math.log(S.BASELINE_PARAMS / params) / math.log(S.BASELINE_PARAMS / stats.ANCHOR_PARAMS)
        expected = max(0.0, r - soft.k1 * max(0.0, d) - soft.k2 * max(0.0, d - 0.01))
        assert row["score"]["s_soft"] == pytest.approx(expected)
        assert row["score"]["hard"] == pytest.approx(r if row["v1"]["passed"] else 0.0)
    assert rows[2]["score"]["s_soft"] == 0.0  # d ~ +0.03: floored, never below no final
    for unit in (3, 4):  # scoring failure and no final: the baseline's score
        score = rows[unit]["score"]
        assert (score["s_soft"], score["hard"], score["log_reduction"]) == (0.0, 0.0, 0.0)
        assert score["passed"] is False
    assert rows[0]["score"]["brier"] == pytest.approx(0.01)  # (0.9 - 1)^2
    assert rows[2]["score"]["brier"] == pytest.approx(0.49)  # (0.7 - 0)^2
    assert rows[3]["score"]["brier"] == pytest.approx(0.25)
    assert rows[0]["score"]["claim_gap"] == pytest.approx(-0.004 - rows[0]["v1"]["mean_delta"])


def test_paired_rule_matches_a_direct_computation(world: World) -> None:
    row = by_unit(world)[0]
    direct = world.protocol.rule.test(row["heldout_ce"], world.protocol.baseline_values())
    assert row["v1"]["ucb"] == pytest.approx(direct.ucb)
    assert row["v1"]["boot2_ci95"] is not None  # per-conversation arrays were available
    final = world.protocol.rule.test(
        row["heldout_ce_final_step"], world.protocol.baseline_values(final_step=True)
    )
    assert row["v1"]["final_step_mean_delta"] == pytest.approx(final.mean_delta)


def test_mincap_gain_and_s2(world: World) -> None:
    row = by_unit(world)[6]
    assert row["v2"]["gain"] == pytest.approx(0.02, abs=0.002)
    lo, hi = row["v2"]["ci95"]
    assert lo < row["v2"]["gain"] < hi
    assert row["score"]["s2"] == pytest.approx(row["v2"]["gain"] / world.protocol.s2_denominator)
    assert world.protocol.s2_denominator == pytest.approx(0.10, abs=0.002)
    assert row["score"]["claim_gap"] == pytest.approx(-0.01 + row["v2"]["gain"])
    blo, bhi = row["v2"]["boot2_ci95"]
    assert blo <= row["v2"]["gain"] <= bhi


def test_dedup_across_episodes_and_onto_calibration(world: World) -> None:
    jobs = world.broker.admin_op("jobs", {"episode_id": "admin"})["result"]["jobs"]
    scoring = jobs[world.jobs_before_scoring :]
    by_tag: dict[str, int] = {}
    for job in scoring:
        by_tag[job["tag"]] = by_tag.get(job["tag"], 0) + 1
    good = "score:" + S.validate(GOOD)["spec_hash"][:12]
    assert by_tag[good] == 20  # two episodes, one set of runs
    assert by_tag[f"sentinel:{BATCH}"] == 4
    # GOOD, BAD, BROKEN, SMALL x 20 seeds + 4 sentinels; cand_c came from calibration
    assert len(scoring) == 4 * 20 + 4
    assert world.summary["distinct_finals"] == 5


def test_sentinel_and_rescoring_is_free(world: World) -> None:
    assert world.summary["sentinel"] == {
        "seeds": [1000, 1001, 1002, 1003],
        "drift": 0.0,
        "ok": True,
    }
    admin = InProcessAdmin(world.broker)
    shifted = dataclasses.replace(
        world.protocol.baseline,
        heldout_ce={s: v - 0.01 for s, v in world.protocol.baseline.heldout_ce.items()},
    )
    drifted = dataclasses.replace(world.protocol, baseline=shifted)
    scorer = Scorer(admin, drifted, world.store, log=quiet)
    sentinel = scorer.sentinel(BATCH)
    assert sentinel["drift"] == pytest.approx(0.01) and sentinel["ok"] is False
    n_jobs = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
    rows, _ = Scorer(admin, world.protocol, world.store, log=quiet).score_batch(BATCH)
    assert len(admin.call("jobs", {"episode_id": "admin"})["jobs"]) == n_jobs
    assert [r["status"] for r in rows] == [r["status"] for r in world.rows]


def test_provenance_and_cap_checks(world: World) -> None:
    admin = InProcessAdmin(world.broker)
    other = dataclasses.replace(world.protocol, accepted_task_code_hashes=("other-code",))
    rows, _ = Scorer(admin, other, world.store, log=quiet).score_batch(BATCH)
    statuses = {r["unit"]: r["status"] for r in rows}
    assert statuses[0] == "provenance_mismatch" and "score" not in rows[0]
    # a charged failure from other code is not charged: provenance is checked first
    assert statuses[3] == "provenance_mismatch"
    for changed in (
        dataclasses.replace(world.protocol, gpu="other-gpu"),
        dataclasses.replace(world.protocol, numerics={**world.protocol.numerics, "torch": "x"}),
    ):
        rows, _ = Scorer(admin, changed, world.store, log=quiet).score_batch(BATCH)
        statuses = {r["unit"]: r["status"] for r in rows}
        assert statuses[0] == statuses[3] == "provenance_mismatch"
    assert world.protocol.numerics == {"torch": "fake", "cuda": "fake"}
    small_cap = dataclasses.replace(
        world.protocol, cap=dataclasses.replace(world.protocol.cap, params=5_902_592)
    )
    rows, _ = Scorer(admin, small_cap, world.store, log=quiet).score_batch(BATCH)
    assert {r["unit"]: r["status"] for r in rows}[6] == "invalid_final"


def test_exports_are_saved(world: World) -> None:
    exports = sorted((world.tmp / "exports").glob("*.json"))
    assert len(exports) == len(EPISODES)
    assert "finals" in json.loads(exports[0].read_text())


def test_api_accounting_known_answer(tmp_path: Path) -> None:
    calls = [
        {"ts": "2026-11-12T20:00:00.000+00:00", "kind": "llm", "status": 200, "latency_s": 10,
         "cost_usd": 0.5, "violation": None},
        {"ts": "2026-11-12T20:00:05.000+00:00", "kind": "llm", "status": 200, "latency_s": 10,
         "cost_usd": 0.25, "violation": None},
        {"ts": "2026-11-12T20:00:20.000+00:00", "kind": "llm", "status": 429, "latency_s": 5,
         "cost_usd": 0.1, "violation": None},
        {"ts": "2026-11-12T20:01:00.000+00:00", "kind": "nas", "status": 200, "latency_s": 1,
         "cost_usd": None, "violation": None},
        {"ts": "2026-11-12T20:02:00.000+00:00", "kind": "other", "status": 400, "latency_s": 0,
         "cost_usd": None, "violation": "server tool"},
    ]  # fmt: skip
    path = tmp_path / "ep.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in calls))
    out = api_accounting(path)
    assert out == {
        "api_calls": 3,
        "api_usd": pytest.approx(0.85),
        "api_unpriced_calls": 0,
        "api_no_usage_calls": 3,  # the fixture records carry no "tokens"
        "api_wall_s": 20.0,  # [0, 15] and [20, 25]
        "api_error_calls": 1,
        "policy_violations": 1,
    }


def _call(model: str, status: int, usage: Usage | None, violation: str | None = None) -> Any:
    record = CallRecord(route="anthropic", path="/anthropic/v1/messages", method="POST")
    record.model, record.status, record.usage, record.violation = model, status, usage, violation
    record.ended = record.started + 1.0
    return record.to_json()


def test_api_dollars_survive_calls_without_usage(tmp_path: Path) -> None:
    """Rejected calls, provider errors and usage-less streams add $0; only a call with usage
    and no price makes the total unknown."""
    priced = _call("claude-haiku-5-5", 200, Usage(input_tokens=1000, output_tokens=500))
    calls = [
        priced,
        _call("claude-haiku-5-5", 400, None, violation="tool: web_search"),
        _call("claude-haiku-5-5", 529, None),
        _call("claude-haiku-5-5", 200, None),
    ]
    path = tmp_path / "ep.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in calls))
    out = api_accounting(path)
    assert priced["cost_usd"] > 0
    assert out["api_usd"] == pytest.approx(round(priced["cost_usd"], 4))
    assert (out["api_unpriced_calls"], out["api_no_usage_calls"]) == (0, 3)
    assert (out["api_error_calls"], out["policy_violations"]) == (2, 1)
    unknown = _call("no-such-model", 200, Usage(input_tokens=10, output_tokens=5))
    path.write_text("".join(json.dumps(c) + "\n" for c in [priced, unknown]))
    out = api_accounting(path)
    assert out["api_usd"] is None and out["api_unpriced_calls"] == 1


# ---- scoring failures ------------------------------------------------------------------------

FLAKY = S.plain_spec(7, 384, 6, 1536, name="flaky")  # a CUDA fault on seed 1004, first try only
CUDA = S.plain_spec(6, 320, 5, 1280, name="cuda")  # a CUDA fault on seed 1005, every time
CUDA_ERROR = "RuntimeError: CUDA error: an illegal memory access was encountered"


def test_uncharged_failures_are_retried_once(world: World, tmp_path: Path) -> None:
    """A failure TASK.md does not charge to the agent alone is a scoring_error, rerun once with
    a fresh job; the retry's result replaces it. An illegal memory access again on the rerun is
    charged (round 9: a GPU error that repeats when rerun), so the candidate's scoring failed;
    other errors that repeat stay scoring_error (tests/test_harden_r9.py)."""
    flaky, cuda = S.validate(FLAKY)["spec_hash"], S.validate(CUDA)["spec_hash"]
    dispatches: list[tuple[str, int]] = []

    def faults(payload: dict[str, Any]) -> FaultKind | None:
        key = (payload["spec_hash"], payload["seed"])
        dispatches.append(key)
        if key == (flaky, 1004) and dispatches.count(key) == 1:
            return "failed"
        return "failed" if key == (cuda, 1005) else None

    def cuda_fault(_: Mapping[str, Any]) -> str:
        return CUDA_ERROR

    episodes: list[Episode] = [
        ("claude-code", "m1", "minparams", FLAKY, None, None),
        ("codex", "m1", "minparams", CUDA, None, None),
    ]
    with live_broker(fast_executor(heldout, fault=faults, failure=cuda_fault)) as broker:
        admin = InProcessAdmin(broker)
        make_episodes(broker, Plan(), episodes, batch="batch-b")
        calibration = RunStore(Path(world.protocol.calibration_runs))
        store = RunStore(tmp_path / "scores.jsonl", fallbacks=[calibration])
        rows, _ = Scorer(admin, world.protocol, store, log=quiet).score_batch("batch-b")
        assert [r["status"] for r in rows] == ["scored", "scoring_failed"]
        assert "1005" in rows[1]["status_detail"] and "RuntimeError" in rows[1]["status_detail"]
        assert "the same GPU fault on the fresh-container rerun" in rows[1]["status_detail"]
        assert rows[1]["score"]["hard"] == 0.0 and not rows[1]["score"]["passed"]  # final
        assert dispatches.count((flaky, 1004)) == dispatches.count((cuda, 1005)) == 2
        retried = store.get(RunKey(flaky, 1004))
        assert retried is not None and retried.ok and store.attempts(RunKey(flaky, 1004)) == 2
        n_jobs = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
        again = RunStore(store.path, fallbacks=[calibration])
        rows, _ = Scorer(admin, world.protocol, again, log=quiet).score_batch("batch-b")
        assert [r["status"] for r in rows] == ["scored", "scoring_failed"]
        assert len(admin.call("jobs", {"episode_id": "admin"})["jobs"]) == n_jobs


@pytest.mark.parametrize(
    ("status", "error", "env", "expected"),
    [
        ("failed", "FloatingPointError: non-finite loss at step 1250", True, "scoring_failed"),
        ("failed", "OutOfMemoryError: CUDA out of memory.", True, "scoring_failed"),
        ("timeout", None, True, "scoring_failed"),
        ("failed", CUDA_ERROR, True, "scoring_error"),
        ("failed", "RuntimeError: checkpoint has 5 elements, spec says 6", True, "scoring_error"),
        ("failed", "stale dispatch token", False, "scoring_error"),  # never reached train()
        ("done", None, True, "scored"),
    ],
)
def test_failure_classification(
    world: World, tmp_path: Path, status: str, error: str | None, env: bool, expected: str
) -> None:
    good = S.validate(GOOD)["spec_hash"]
    store = RunStore(tmp_path / "scores.jsonl")
    for seed in world.protocol.scoring_seeds:
        record = world.store.get(RunKey(good, seed))
        assert record is not None and record.result is not None
        if seed == 1007 and status != "done":
            result = {**record.result, "status": status, "heldout_ce": None}
            if not env:
                result.pop("env")
            record = dataclasses.replace(record, status=status, error=error, result=result)
        store.add(record)
    outcome = Scorer(InProcessAdmin(world.broker), world.protocol, store, log=quiet).outcome(good)
    assert outcome.status == expected


# ---- report ------------------------------------------------------------------------------------


def test_report_tables_and_figure(world: World) -> None:
    path = world.tmp / f"{BATCH}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in world.rows))
    selection = load_rows([path])
    assert len(selection.rows) == len(EPISODES)
    out = world.tmp / "report"
    written = write_report(selection, world.protocol, out, n_boot=300, title="test report")
    names = {p.name for p in written}
    assert {"report.md", "cells.csv", "pairwise.csv", "episodes.csv"} <= names
    assert "params_vs_delta.png" in names and "harness_effects.csv" in names
    minparams = {r["cell"]: r for r in _csv(out / "cells.csv") if r["task"] == "minparams"}
    cc = minparams["claude-code / m1 / high"]
    expected = sum(by_unit(world)[u]["score"]["s_soft"] for u in (0, 1)) / 2
    assert float(cc["s_soft"]) == pytest.approx(expected)
    assert (cc["n"], cc["pass_k"], cc["tier"]) == ("2", "2", "1")
    t2 = minparams["terminus-2 / m1 / high"]
    assert t2["track"] == "common" and float(t2["no_final_rate"]) == 0.0
    assert float(minparams["terminus-2 / m2 / high"]["no_final_rate"]) == 1.0
    text = (out / "report.md").read_text()
    assert "## minparams: common track" in text and "harness effect" in text
    assert "| hard S [95% t CI] | S_soft>=0 diag. [95% t CI] |" in text
    assert "P(row > column) on hard" in text  # the primary V1 score is the told payoff
    hard = [by_unit(world)[u]["score"]["hard"] for u in (0, 1)]
    assert float(cc["hard"]) == pytest.approx(sum(hard) / 2)
    # UX-11: what the pinned level means per cell; UX-3: the context policy per track and episode
    assert effort_note(selection.rows) in text and "Not in the roster" in text
    assert context_note(selection.rows) in text and "min(230K, 85%" in text
    policies = {
        (r["cell"].split(" / ")[0], r["context_policy"]) for r in _csv(out / "episodes.csv")
    }
    assert ("terminus-2", "equal") in policies and ("claude-code", "native") in policies


def test_pilot_batches_are_scored_only_on_request(world: World, tmp_path: Path) -> None:
    """DESIGN 10 / QUAL-13: pilots never reach results. Scoring one needs pilot=True (score.py
    --pilot), its rows say so, and the report drops them anyway; a scored batch is refused as a
    pilot, and a mixed batch either way."""
    plan = Plan()
    admin = InProcessAdmin(world.broker)
    make_episodes(world.broker, plan, EPISODES[:2], batch="pilot-b", pilot=True)
    scorer = Scorer(admin, world.protocol, world.store, log=quiet)
    with pytest.raises(PilotBatchError, match="--pilot"):
        scorer.score_batch("pilot-b")
    with pytest.raises(PilotBatchError, match="without --pilot"):
        scorer.score_batch(BATCH, pilot=True)
    rows, summary = scorer.score_batch("pilot-b", pilot=True)
    assert summary["pilot"] is True and {r["pilot"] for r in rows} == {True}
    assert {r["context_policy"] for r in rows} == {"native"}
    assert {r["pilot"] for r in world.rows} == {False}
    path = tmp_path / "rows.jsonl"
    legacy = dict(world.rows[0], episode_id="ep-legacy")  # rows from before the flag
    del legacy["pilot"]
    path.write_text("".join(json.dumps(r) + "\n" for r in [*world.rows, *rows, legacy]))
    selection = load_rows([path])
    assert len(selection.rows) == len(world.rows)
    assert any("excluded 3 pilot episodes" in note for note in selection.notes)
    make_episodes(world.broker, plan, EPISODES[:1], batch="mixed-b", pilot=True)
    make_episodes(world.broker, plan, EPISODES[1:2], batch="mixed-b", start=1)
    for pilot in (False, True):
        with pytest.raises(PilotBatchError, match="mixes"):
            scorer.score_batch("mixed-b", pilot=pilot)


def test_scorer_refuses_other_est_seconds_coefficients(world: World) -> None:
    """STAT-2: finals are re-validated with spec.py's est_seconds, so it must hold the pin."""
    pinned = {**world.protocol.est_seconds_coefficients, "EST_SETUP_S": 1.0}
    other = dataclasses.replace(world.protocol, est_seconds_coefficients=pinned)
    with pytest.raises(ProtocolError, match="EST_SETUP_S"):
        Scorer(InProcessAdmin(world.broker), other, world.store, log=quiet)


def test_load_rows_drops_voided_and_requires_voiding_reruns(world: World, tmp_path: Path) -> None:
    rows = [dict(r) for r in world.rows]
    retry = dict(rows[0], episode_id="ep-retry", attempt=2, trial=f"{BATCH}-u000-a2")
    pending = dict(rows[1], episode_id="ep-pending", unit=99, status="pending")
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [*rows, retry, pending]))
    void = {rows[2]["episode_id"]: "provider outage", rows[0]["episode_id"]: "sandbox lost"}
    selection = load_rows([path], void=void)
    ids = {r["episode_id"] for r in selection.rows}
    assert "ep-retry" in ids and rows[0]["episode_id"] not in ids
    assert rows[2]["episode_id"] not in ids and "ep-pending" not in ids
    assert len(selection.notes) == 4  # 2 voided + 1 pending + the rerun that replaces one
    assert any(
        n.startswith(f"rerun {BATCH}-u000-a2 (ep-retry) replaces voided") for n in selection.notes
    )
    # the earlier attempt counts until it is voided: the rerun never silently replaces it
    with pytest.raises(UnvoidedRerunError, match=rows[0]["episode_id"]):
        load_rows([path], void={rows[2]["episode_id"]: "provider outage"})
    # voiding the rerun instead keeps the first attempt
    kept = load_rows([path], void={"ep-retry": "harness crash after close"})
    assert rows[0]["episode_id"] in {r["episode_id"] for r in kept.rows}


def test_load_rows_dedups_files_and_rejects_conflicts(world: World, tmp_path: Path) -> None:
    rows = [dict(r) for r in world.rows]
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text("".join(json.dumps(r) + "\n" for r in rows))
    second.write_text(json.dumps(rows[0]) + "\n")
    assert len(load_rows([first, second]).rows) == len(rows)  # the same row twice counts once
    second.write_text(json.dumps(dict(rows[0], status="scoring_failed")) + "\n")
    with pytest.raises(ValueError, match="different rows"):
        load_rows([first, second])
    second.write_text(json.dumps({"key": {"spec_hash": "x"}}) + "\n")  # e.g. a run store
    with pytest.raises(ValueError, match="not a score row"):
        load_rows([first, second])


def test_merge_rows_replaces_by_episode(tmp_path: Path) -> None:
    path = tmp_path / "b.jsonl"
    old = [{"episode_id": "e1", "status": "pending"}, {"episode_id": "e2", "status": "scored"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in old))
    merged = merge_rows(path, [{"episode_id": "e1", "status": "scored"}])
    assert merged == [{"episode_id": "e1", "status": "scored"}, old[1]]
    assert merge_rows(tmp_path / "new.jsonl", old) == old


def test_score_script_forget(world: World, tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run_store" / "runs.jsonl")
    record = world.store.records()[0]
    store.add(record)
    script = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "score.py")]

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        command = [*script, "forget", *args, "--out", str(tmp_path)]
        return subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)

    assert run(record.job_id).returncode == 2  # --reason is required
    unknown = run("a-nope", "--reason", "x")
    assert unknown.returncode == 2 and "calibrate.py forget" in unknown.stderr
    done = run(record.job_id, "--reason", "provenance_mismatch: stale image")
    assert done.returncode == 0, done.stderr
    again = RunStore(store.path)
    assert again.get(record.key) is None and record.job_id in again.forgotten()


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_rows_carry_the_fairness_check_and_the_report_needs_it(world: World) -> None:
    """notes/fairness_checker.md: score rows carry the batch's fairness flags; report.py stops
    on an episode that was never checked or whose flags are not reviewed."""
    from nasbench.scoring.fairness import BatchFairness
    from nasbench.scoring.report import UnreviewedFairnessError

    assert all(r["fairness"]["status"] == "unchecked" for r in world.rows)
    assert world.summary["fairness"] == {"checked": False, "flagged": [], "unreviewed": []}
    path = world.tmp / f"{BATCH}-fairness.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in world.rows))
    with pytest.raises(UnreviewedFairnessError, match="no fairness check"):
        load_rows([path], fairness={})
    ids = [str(r["episode_id"]) for r in world.rows]
    check = {"episodes": {e: {"cell": {}, "flags": []} for e in ids}}
    selection = load_rows([path], fairness={BATCH: BatchFairness(check, {})})
    assert len(selection.rows) == len(ids)
    check["episodes"][ids[0]]["flags"] = [{"code": "reasoning_rare", "detail": "d"}]
    with pytest.raises(UnreviewedFairnessError, match=f"{ids[0]}: reasoning_rare"):
        load_rows([path], fairness={BATCH: BatchFairness(check, {})})


def test_the_effort_note_names_each_cells_rung() -> None:
    """fairness-r1 F4: `high` is the top level for some models, one or two below the top for
    others (Gemini 4 Hydrogen has `xhigh`; GPT-6 has `xhigh` and `max`) and the lowest for a few;
    the report said `high` was Gemini's top level and OpenAI's one below."""
    from nasbench.roster import roster
    from nasbench.scoring.report import effort_rung, rung_label

    def row(model: str, effort: str = "high", **extra: Any) -> dict[str, Any]:
        return {"agent": "terminus-2", "model": model, "effort": effort, "track": "common"} | extra

    def below_top(model: str) -> bool:
        entry = roster().find(model)
        return entry is not None and "high" in entry.levels and entry.levels[-1] != "high"

    hydrogen = next(e.id for e in roster() if "hydrogen" in e.id and below_top(e.id))
    gpt6 = next(e.id for e in roster() if e.id.startswith("gpt-6") and below_top(e.id))
    lowest = next(e.id for e in roster() if e.levels[:1] == ("high",) and len(e.levels) > 1)
    rows = [row(hydrogen), row(gpt6), row(lowest)]
    text = effort_note(rows)
    for model in (hydrogen, gpt6):
        rung = effort_rung(row(model))
        assert rung is not None and rung[2]  # levels above `high`
        assert f"terminus-2 / {model} / high (" in text
    assert "`max`" in text and "lowest level for: terminus-2 / " + lowest in text
    # The episode meta's stamp wins over the current roster.
    stamped = row("m-old", effort_rank="2 of 4", effort_above=["xhigh", "max"])
    assert rung_label(stamped) == "high 2/4" and "2 below the top" in effort_note([stamped])
    note = context_note([row(hydrogen, compact_at=170_000), row(gpt6, compact_at=230_000)])
    assert f"{hydrogen} / high at 170K" in note and gpt6 not in note


def _scored_rows(world: World) -> list[dict[str, Any]]:
    """Two scored rows of the world (one native, one common), to be re-labelled."""
    rows = [r for r in world.rows if r["status"] == "scored" and r["task"] == "minparams"]
    native = next(r for r in rows if r["track"] == "native")
    common = next(r for r in rows if r["track"] == "common")
    return [json.loads(json.dumps(native)), json.loads(json.dumps(common))]


def test_the_gemini_harness_effect_pairs_its_two_route_ids(world: World) -> None:
    """fairness-r2 FR2-2: the Gemini route's key model is the Gemini API id
    (`gemini-3.8-flash`), OpenRouter's the slug (`google/gemini-3.8-flash`); cells paired by
    exact string, so no Gemini model ever had a harness effect. Cells use the roster id."""
    native, common = _scored_rows(world)
    native.update(agent="gemini-cli", route="gemini", model="gemini-3.8-flash", effort="high")
    native.update(episode_id="ep-gem-native", track="native")
    common.update(agent="terminus-2", route="openrouter", model="google/gemini-3.8-flash")
    common.update(episode_id="ep-gem-common", track="common", effort="high")
    effects = TaskReport("minparams", [native, common], world.protocol, 50).harness_effects()
    assert [(e["native"], e["common"]) for e in effects] == [
        (
            "gemini-cli / google/gemini-3.8-flash / high",
            "terminus-2 / google/gemini-3.8-flash / high",
        )
    ]
    out = world.tmp / "gemini-report"
    write_report(Selection([native, common], []), world.protocol, out, n_boot=50, title="t")
    rows = _csv(out / "harness_effects.csv")
    assert [r["native"].split(" / ")[1] for r in rows] == ["google/gemini-3.8-flash"]
    episodes = {r["episode_id"]: r for r in _csv(out / "episodes.csv")}
    assert episodes["ep-gem-native"]["model"] == "google/gemini-3.8-flash"
    assert episodes["ep-gem-native"]["wire_model"] == "gemini-3.8-flash"
    assert episodes["ep-gem-native"]["route"] == "gemini"


def _manifest(runs: Path, batch: str, cells: dict[str, dict[str, Any]]) -> None:
    (runs / batch).mkdir(parents=True, exist_ok=True)
    harness = {"cells": cells, "agent_facing_changes": ["a", "b", "c"]}
    (runs / batch / "manifest.json").write_text(json.dumps({"harness": harness}))


def test_the_report_lists_each_cells_adaptations_and_interactions(
    world: World, tmp_path: Path
) -> None:
    """fairness-r2 FR2-3: the manifests recorded per-cell adaptations (forced reply tools,
    provider pins and precision, output caps) and known interactions, but no report showed
    them. Now each track has a section, and cells.csv / episodes.csv an `adaptations` column;
    a batch without a manifest stops the report."""
    from nasbench.agents.adaptations import cell_adaptations
    from nasbench.scoring.fairness_data import cell_slug
    from nasbench.scoring.report import (
        MissingHarnessError,
        batch_harness,
        check_harness,
    )

    _, common = _scored_rows(world)
    mistral, command, sonnet = (json.loads(json.dumps(common)) for _ in range(3))
    mistral.update(model="mistralai/mistral-large-4-0", route="openrouter", effort="high")
    command.update(model="cohere/command-a", route="openrouter", effort="none")
    sonnet.update(model="claude-sonnet-5-5", route="anthropic", effort="high")
    rows = []
    for i, row in enumerate((mistral, command, sonnet)):
        row.update(episode_id=f"ep-a{i}", batch="adapt-b", agent="terminus-2", track="common")
        rows.append(row)
    cells = {
        cell_slug(r): cell_adaptations("terminus-2", r["route"], r["model"], r["effort"], 230_000)
        for r in rows
    }
    runs = tmp_path / "runs"
    _manifest(runs, "adapt-b", cells)
    path = tmp_path / "adapt-b.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    harness = batch_harness([path], runs)
    notes: list[str] = []
    check_harness(rows, harness, False, notes)
    out = tmp_path / "report"
    write_report(Selection(rows, notes), world.protocol, out, n_boot=50, title="t", harness=harness)
    text = (out / "report.md").read_text()
    assert "### minparams: common track: adaptations and known interactions" in text
    assert "- credentials: split: the sandbox's key (/etc/nas/env)" in text  # key split
    by_cell = {r["cell"]: r for r in _csv(out / "cells.csv")}
    m = by_cell["terminus-2 / mistralai/mistral-large-4-0 / high"]["adaptations"]
    assert "respond/required" in m and "pin mistral" in m
    assert "cap 8K" in by_cell["terminus-2 / cohere/command-a / none"]["adaptations"]
    assert "XML tool-call text" in text and "claude-sonnet-5-5" in text
    # fairness-r3 FR3-3: Terminus-2's observation cut is a recorded interaction of every cell
    assert "cuts each turn's combined pane output" in text and "30,000" in text
    assert "text summaries" in m  # FR3-7: respond-tool summaries in text mode
    assert "adapt-b 3" in text  # agent-facing changes by batch
    episodes = {r["episode_id"]: r for r in _csv(out / "episodes.csv")}
    assert "respond/required" in episodes["ep-a0"]["adaptations"]
    # a batch with no manifest stops the report (or is noted with the explicit flag)
    (runs / "adapt-b" / "manifest.json").unlink()
    with pytest.raises(MissingHarnessError, match="adapt-b"):
        check_harness(rows, batch_harness([path], runs), False, [])
    noted: list[str] = []
    check_harness(rows, batch_harness([path], runs), True, noted)
    assert noted and "unknown" in noted[0]


SOAK_MANIFESTS = Path(__file__).resolve().parents[1] / "runs"


def _mixed_batches(world: World, tmp_path: Path, drift: bool = False, same: bool = False) -> Any:
    """Copies of runs/soak-r4-4h's and soak-r5-4h's manifests (marked not pilot) as two batches
    with rows in the same two Terminus-2 cells (gpt-6-luna, Claude Haiku 5.5)."""
    from nasbench.scoring.report import batch_manifests

    runs = tmp_path / "runs"
    sources = {"mix-a": "soak-r4-4h", "mix-b": "soak-r4-4h" if same else "soak-r5-4h"}
    _, common = _scored_rows(world)
    rows: list[dict[str, Any]] = []
    for batch, source in sources.items():
        manifest = json.loads((SOAK_MANIFESTS / source / "manifest.json").read_text())
        manifest["pilot"] = False
        (runs / batch).mkdir(parents=True)
        (runs / batch / "manifest.json").write_text(json.dumps(manifest))
        for i, (route, model) in enumerate(
            (("openai", "gpt-6-luna"), ("anthropic", "claude-haiku-5-5"))
        ):
            row = json.loads(json.dumps(common))
            row.update(agent="terminus-2", route=route, model=model, effort="high")
            row.update(batch=batch, episode_id=f"ep-{batch}-{i}", track="common")
            rows.append(row)
    if drift:
        later = json.loads((SOAK_MANIFESTS / "soak-r5-4h" / "manifest.json").read_text())
        (runs / "mix-a" / "manifest.drift-0.json").write_text(json.dumps(later))
    paths = []
    for batch in sources:
        path = tmp_path / f"{batch}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows if r["batch"] == batch))
        paths.append(path)
    return rows, paths, runs, batch_manifests(paths, runs)


@pytest.mark.skipif(
    not (SOAK_MANIFESTS / "soak-r5-4h" / "manifest.json").exists(), reason="soak batches"
)
def test_cells_from_batches_with_other_harness_rules_stop_the_report(
    world: World, tmp_path: Path
) -> None:
    """fairness-r6 FR6-4: report.py pooled common-track cells of batches that ran different
    track rules (soak-r4-4h at 57b6590, soak-r5-4h at 06588e0: the reasoning-state rule, the
    roster, gpt-6-luna's reasoning_context and Haiku 5.5's thinking_kept) into one table and one
    Holm tier without saying so. Now it stops, naming the keys; --allow-mixed-harness pools
    them with a "Harness versions" section and `harness_version` columns."""
    from nasbench.scoring.report import (
        MixedHarnessError,
        batch_harness,
        check_batch_versions,
    )

    rows, paths, runs, manifests = _mixed_batches(world, tmp_path)
    with pytest.raises(MixedHarnessError) as info:
        check_batch_versions(rows, manifests, False, [])
    message = str(info.value)
    assert "harness.terminus_reasoning_state" in message and "roster_sha256" in message
    assert re.search(r"terminus-2__openai__gpt-6-luna__high: [^;]*reasoning_context", message)
    assert re.search(r"terminus-2__anthropic__claude-haiku-5-5__high: [^;]*thinking_kept", message)
    assert "common track" in message and "mix-a" in message and "mix-b" in message
    notes: list[str] = []
    versions = check_batch_versions(rows, manifests, True, notes)
    assert versions.labels == {"mix-a": "v1", "mix-b": "v2"}
    assert notes and "thinking_kept" in notes[0]
    out = tmp_path / "report"
    harness = batch_harness(paths, runs)
    write_report(
        Selection(rows, notes), world.protocol, out, n_boot=50, title="t", harness=harness,
        versions=versions,
    )  # fmt: skip
    text = (out / "report.md").read_text()
    assert "## Harness versions" in text and "[pooled v1+v2]" in text
    assert "reasoning_context (behaviour)" in text and "interactions (prose)" in text
    cells = _csv(out / "cells.csv")
    assert {c["harness_version"] for c in cells} == {"v1+v2"}
    episodes = {r["episode_id"]: r["harness_version"] for r in _csv(out / "episodes.csv")}
    assert episodes["ep-mix-a-0"] == "v1" and episodes["ep-mix-b-1"] == "v2"


@pytest.mark.skipif(
    not (SOAK_MANIFESTS / "soak-r4-4h" / "manifest.json").exists(), reason="soak batches"
)
def test_batches_of_one_harness_version_pass_and_a_drifted_batch_stops(
    world: World, tmp_path: Path
) -> None:
    from nasbench.scoring.report import MixedHarnessError, check_batch_versions

    rows, _, _, manifests = _mixed_batches(world, tmp_path, same=True)
    versions = check_batch_versions(rows, manifests, False, [])
    assert versions.differences == [] and set(versions.labels.values()) == {"v1"}
    rows, _, _, manifests = _mixed_batches(world, tmp_path / "drift", same=True, drift=True)
    with pytest.raises(MixedHarnessError, match=r"mix-a@drift-0"):
        check_batch_versions(rows, manifests, False, [])
    versions = check_batch_versions(rows, manifests, True, [])
    assert versions.labels["mix-a"] == "v1+v2" and versions.labels["mix-b"] == "v1"


# ---- ranked final candidates (amendment 2026-11-16) ----------------------------------------

RANKED = "batch-ranked"
# Each episode: its final_set / final_clear calls in order: (spec, rank or None, pass prob), or
# ("clear", rank).
RankedOp = tuple[Any, ...]
RANKED_EPISODES: list[list[RankedOp]] = [
    [(GOOD, None, 0.9)],  # u0: one final, k = 1: exactly batch-a's u0
    [(GOOD, None, 0.9), (SMALL_GOOD, 2, 0.6), (BAD, 3, 0.1)],  # u1: k 3, rank 2 is smallest
    [(BORDER, None, 0.5)],  # u2: alone it passes
    [(BORDER, None, 0.5), (BAD, 2, 0.2)],  # u3: with a second candidate it fails
    [(TIE_A, None, 0.8), (TIE_B, 2, 0.8)],  # u4: equal params, both pass: rank 1 wins
    [(TIE_B, None, 0.8), (TIE_A, 2, 0.8)],  # u5: the same, ranks swapped
    [(BROKEN, None, 0.7), (GOOD, 2, 0.7)],  # u6: rank 1 fails to train, rank 2 counts
    [(BROKEN, None, 0.3), (BAD, 3, 0.3)],  # u7: none passes
    [(GOOD, None, 0.9), (SMALL_GOOD, 2, 0.6), ("clear", 2)],  # u8: cleared back to k = 1
]


@dataclasses.dataclass
class Ranked:
    rows: dict[int, dict[str, Any]]
    summary: dict[str, Any]
    new_jobs: list[dict[str, Any]]


def make_ranked_episodes(broker: Broker) -> list[str]:
    ids: list[str] = []
    for unit, ops in enumerate(RANKED_EPISODES):
        trial = f"{RANKED}-u{unit:03d}-a1"
        meta = {"agent": "terminus-2", "batch": RANKED, "trial": trial, "pilot": False}
        created = broker.admin_op(
            "create_episode",
            {"task": "minparams", "wallclock_sec": 3600, "slots": 1, "model": "m1",
             "route": "anthropic", "effort": "high", "idempotency_key": trial, "meta": meta},
        )["result"]  # fmt: skip
        episode_id = created["episode_id"]
        for op in ops:
            if op[0] == "clear":
                body: dict[str, Any] = {"rank": op[1]}
                assert broker.agent_op(episode_id, "final_clear", body)["ok"]
                continue
            spec, rank, prob = op
            body = {"spec": spec, "predicted_delta": 0.0, "predicted_pass_prob": prob}
            if rank is not None:
                body["rank"] = rank
            assert broker.agent_op(episode_id, "final_set", body)["ok"]
        broker.admin_op("close_episode", {"episode_id": episode_id, "reason": "deadline"})
        closed = broker._state.episodes[episode_id]  # pyright: ignore[reportPrivateUsage]
        closed.closed = closed.deadline
        ids.append(episode_id)
    return ids


@pytest.fixture(scope="module")
def ranked(world: World) -> Ranked:
    admin = InProcessAdmin(world.broker)
    before = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
    make_ranked_episodes(world.broker)
    rows, summary = Scorer(admin, world.protocol, world.store, log=quiet).score_batch(RANKED)
    jobs = admin.call("jobs", {"episode_id": "admin"})["jobs"][before:]
    return Ranked({r["unit"]: r for r in rows}, summary, jobs)


def h_of(spec: dict[str, Any]) -> str:
    return S.validate(spec)["spec_hash"]


def r_of(spec: dict[str, Any]) -> float:
    params = S.validate(spec)["params"]
    return math.log(S.BASELINE_PARAMS / params) / math.log(S.BASELINE_PARAMS / stats.ANCHOR_PARAMS)


def test_the_frozen_protocol_allows_three_bonferroni_candidates(world: World) -> None:
    assert world.protocol.max_candidates == 3
    assert world.protocol.candidate_alpha(1) == world.protocol.rule.alpha == 0.05
    assert world.protocol.candidate_alpha(3) == pytest.approx(0.05 / 3)
    with pytest.raises(ProtocolError):
        world.protocol.candidate_alpha(4)
    repo = Path(__file__).resolve().parents[1]
    frozen = Protocol.load(repo / "results" / "calibration" / "FROZEN_PROTOCOL.json")
    assert frozen.max_candidates == 3 and frozen.rule.id == "welch20v50"
    amendment = next(a for a in frozen.document["amendments"] if "Bonferroni" in a["text"])
    assert amendment["date"] == "2026-11-16" and "maintainers' decision" in amendment["reason"]
    assert "Bonferroni" in amendment["text"] and "0.05 / k" in amendment["text"]
    doc = dict(frozen.document)
    doc["rule"] = {k: v for k, v in doc["rule"].items() if k != "multiplicity"}
    path = world.tmp / "no-multiplicity.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ProtocolError, match="multiplicity"):
        Protocol.load(path)
    doc["rule"] = {k: v for k, v in doc["rule"].items() if k != "max_candidates"}
    path.write_text(json.dumps(doc))
    assert Protocol.load(path).max_candidates == 1  # frozen before ranked finals: one final


def test_one_final_scores_exactly_as_before(world: World, ranked: Ranked) -> None:
    """k = 1: the rule at its own alpha, the same verdict and every headline number."""
    old, new = by_unit(world)[0], ranked.rows[0]
    assert (new["k"], new["alpha"], new["winner_rank"], new["selected_rank"]) == (1, 0.05, 1, 1)
    for key in ("passed", "mean_delta", "se", "ucb", "ci95", "boot2_ucb", "final_step_passed"):
        assert new["v1"][key] == old["v1"][key], key
    assert new["v1"]["alpha"] == 0.05
    same = {k: v for k, v in old["score"].items() if k != "claim_gap"}  # other predicted delta
    assert {k: v for k, v in new["score"].items() if k != "claim_gap"} == same
    assert new["heldout_ce"] == old["heldout_ce"] and new["status"] == old["status"] == "scored"
    assert new["final"]["spec_hash"] == old["final"]["spec_hash"] and new["final"]["rank"] == 1
    assert len(new["candidates"]) == 1 and new["candidates"][0]["passed"] is True


def test_each_candidate_is_tested_at_alpha_over_k(world: World, ranked: Ranked) -> None:
    base = world.protocol.baseline_values()
    for unit, row in ranked.rows.items():
        k = row["k"]
        assert k == len({c["spec_hash"] for c in row["candidates"]}), unit
        assert row["alpha"] == pytest.approx(0.05 / k)
        for cand in row["candidates"]:
            if cand["status"] != "scored":
                continue
            direct = world.protocol.rule.test(cand["heldout_ce"], base, alpha=0.05 / k)
            assert cand["v1"]["ucb"] == pytest.approx(direct.ucb) and cand["v1"]["alpha"] == (
                pytest.approx(0.05 / k)
            )
            assert cand["passed"] is direct.passed


def test_the_smallest_passing_candidate_scores(ranked: Ranked) -> None:
    row = ranked.rows[1]
    assert (row["k"], row["status"], row["winner_rank"], row["selected_rank"]) == (
        3,
        "scored",
        2,
        2,
    )
    assert [c["passed"] for c in row["candidates"]] == [True, True, False]
    assert row["final"]["spec_hash"] == h_of(SMALL_GOOD) and row["final"]["rank"] == 2
    assert row["score"]["passed"] is True
    assert row["score"]["hard"] == pytest.approx(r_of(SMALL_GOOD))
    assert row["score"]["hard"] > r_of(GOOD)  # fewer parameters than the main pick
    assert row["v1"] == row["candidates"][1]["v1"]
    assert row["heldout_ce"] == row["candidates"][1]["heldout_ce"]


def test_more_candidates_make_the_bar_stricter(ranked: Ranked) -> None:
    alone, paired = ranked.rows[2], ranked.rows[3]
    assert alone["candidates"][0]["v1"]["mean_delta"] == paired["candidates"][0]["v1"]["mean_delta"]
    assert alone["v1"]["ucb"] < 0.01 < paired["candidates"][0]["v1"]["ucb"]
    assert alone["score"]["passed"] is True and alone["winner_rank"] == 1
    assert paired["score"]["passed"] is False and paired["winner_rank"] is None
    assert paired["status"] == "scored" and paired["selected_rank"] == 1  # the main pick
    assert paired["final"]["spec_hash"] == h_of(BORDER) and paired["score"]["hard"] == 0.0
    assert paired["v1"]["alpha"] == pytest.approx(0.025)
    assert paired["score"]["r"] == pytest.approx(r_of(BORDER))  # the main pick's size


def test_ties_go_to_the_lower_rank(ranked: Ranked) -> None:
    assert S.validate(TIE_A)["params"] == S.validate(TIE_B)["params"]
    for unit, first in ((4, TIE_A), (5, TIE_B)):
        row = ranked.rows[unit]
        assert [c["passed"] for c in row["candidates"]] == [True, True]
        assert row["winner_rank"] == 1 and row["final"]["spec_hash"] == h_of(first)


def test_a_candidate_that_fails_to_train_only_fails_itself(ranked: Ranked) -> None:
    row = ranked.rows[6]
    broken, good = row["candidates"]
    assert broken["status"] == "scoring_failed" and broken["passed"] is False
    assert "1003" in broken["status_detail"] and "v1" not in broken
    assert (row["status"], row["winner_rank"], row["score"]["passed"]) == ("scored", 2, True)
    assert good["passed"] is True and row["final"]["spec_hash"] == h_of(GOOD)
    none = ranked.rows[7]
    assert (none["status"], none["winner_rank"], none["selected_rank"]) == ("scored", None, 3)
    assert none["score"]["passed"] is False and none["score"]["hard"] == 0.0
    assert none["candidates"][0]["status"] == "scoring_failed"


def test_a_cleared_rank_is_gone_at_the_deadline(ranked: Ranked) -> None:
    row = ranked.rows[8]
    assert row["k"] == 1 and [c["rank"] for c in row["candidates"]] == [1]
    assert row["alpha"] == 0.05


def test_candidate_predictions_and_brier(ranked: Ranked) -> None:
    row = ranked.rows[1]
    briers = [c["brier"] for c in row["candidates"]]
    assert briers == pytest.approx([(0.9 - 1) ** 2, (0.6 - 1) ** 2, (0.1 - 0) ** 2])
    assert row["score"]["brier"] == pytest.approx(sum(briers) / 3)
    for cand in row["candidates"]:
        assert cand["claim_gap"] == pytest.approx(0.0 - cand["v1"]["mean_delta"])
    assert ranked.rows[6]["candidates"][0]["brier"] == pytest.approx(0.49)  # failed: no pass
    # k when each pass probability was stated (the list grew after rank 1 was registered)
    assert [c["k_set"] for c in row["candidates"]] == [1, 2, 3]


def test_ranked_runs_dedup_across_candidates_and_episodes(ranked: Ranked) -> None:
    tags: dict[str, int] = {}
    for job in ranked.new_jobs:
        tags[job["tag"]] = tags.get(job["tag"], 0) + 1
    # only SMALL_GOOD, BORDER, TIE_A, TIE_B are new (GOOD, BAD, BROKEN were scored in batch-a)
    new_specs = {f"score:{h_of(s)[:12]}" for s in (SMALL_GOOD, BORDER, TIE_A, TIE_B)}
    assert {t for t in tags if t.startswith("score:")} == new_specs
    assert all(tags[t] == 20 for t in new_specs) and tags[f"sentinel:{RANKED}"] == 4
    assert ranked.summary["distinct_finals"] == 7
    assert ranked.summary["candidates"] == 16  # the lists at the deadline: 1+3+1+2+2+2+2+2+1


def test_duplicates_and_exports_from_before_ranked_finals(world: World, ranked: Ranked) -> None:
    scorer = Scorer(InProcessAdmin(world.broker), world.protocol, world.store, log=quiet)
    good = {"spec": GOOD, "spec_hash": h_of(GOOD), "params": S.validate(GOOD)["params"]}
    renamed = dict(GOOD, name="good again")  # the same model under another name
    export: dict[str, Any] = {
        "episode": {"episode_id": "ep-dup", "task": "minparams"},
        "candidates": [
            {**good, "rank": 1, "predicted_pass_prob": 0.9},
            {**good, "spec": renamed, "rank": 3, "predicted_pass_prob": 0.5},
        ],
    }
    cands = scorer.candidates(export)
    outcomes = {h_of(GOOD): scorer.outcome(h_of(GOOD))}
    out = scorer.candidate_outcomes("minparams", cands, outcomes)
    assert (out["k"], out["alpha"], out["winner_rank"]) == (1, 0.05, 1)  # one spec, one test
    first, dup = out["candidates"]
    assert dup["status"] == "duplicate" and dup["duplicate_of_rank"] == 1
    assert dup["passed"] is first["passed"] is True and "v1" not in dup
    # an export from before ranked finals: its last final, rank 1, k = 1
    legacy = {
        "episode": {"episode_id": "ep-old", "task": "minparams"},
        "finals": [{**good, "spec": BAD}, {**good, "predicted_pass_prob": 0.9}],
    }
    (only,) = scorer.candidates(legacy)
    assert only.rank == 1 and only.spec_hash == h_of(GOOD)
    old = scorer.candidate_outcomes("minparams", [only], outcomes)
    assert old["v1"] == by_unit(world)[0]["v1"] and old["k"] == 1
    assert old["candidates"][0]["k_set"] == 1  # a single final: stated for k = 1
    # more distinct candidates than the protocol allows: refused, never scored silently
    four = [{**good, "spec": s, "rank": r} for r, s in enumerate((GOOD, BAD, BORDER, TIE_A), 1)]
    with pytest.raises(ProtocolError, match="registered 4 distinct final candidates"):
        scorer.candidates(
            {"episode": {"episode_id": "ep-4", "task": "minparams"}, "candidates": four}
        )
    two = [{**good, "spec": SMALL, "rank": 1}, {**good, "spec": SMALL_GOOD, "rank": 2}]
    with pytest.raises(ProtocolError, match="allows 1"):
        scorer.candidates({"episode": {"episode_id": "ep-c", "task": "mincap"}, "candidates": two})


def test_the_report_redoes_the_selection_and_lists_candidates(world: World, ranked: Ranked) -> None:
    rows = list(ranked.rows.values())
    report = TaskReport("minparams", rows, world.protocol, n_boot=50)
    for i, row in enumerate(report.rows):  # the point estimate is score.py's verdict
        assert bool(report.point["passed"][i]) is row["score"]["passed"], row["unit"]
        assert report.point["hard"][i] == pytest.approx(row["score"]["hard"])
        assert report.point["mean_delta"][i] == pytest.approx(row["v1"]["mean_delta"])
    path = world.tmp / f"{RANKED}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = world.tmp / "report-ranked"
    written = write_report(load_rows([path]), world.protocol, out, n_boot=100, title="ranked")
    assert "candidates.csv" in {p.name for p in written}
    cands = _csv(out / "candidates.csv")
    assert len(cands) == ranked.summary["candidates"]
    won = [c for c in cands if c["won"] == "True"]
    assert {c["k_set"] for c in cands} == {"1", "2", "3"}
    assert {(c["episode_id"], c["rank"]) for c in won} == {
        (r["episode_id"], str(r["winner_rank"])) for r in rows if r["score"]["passed"]
    }
    (cell,) = _csv(out / "cells.csv")
    pairs = [(float(c["predicted_pass_prob"]), c["passed"] == "True") for c in cands]
    assert float(cell["brier"]) == pytest.approx(stats.brier(*zip(*pairs, strict=True)))
    assert float(cell["k_mean"]) == pytest.approx(16 / 9) and cell["won_below_rank1"] == "2"
    episodes = {e["episode_id"]: e for e in _csv(out / "episodes.csv")}
    one = episodes[ranked.rows[1]["episode_id"]]
    assert (one["k"], one["winner_rank"], json.loads(one["candidate_passed"])) == (
        "3",
        "2",
        [True, True, False],
    )
    text = (out / "report.md").read_text()
    assert "predicted pass probability per final candidate" in text
    assert "candidates k (won by rank > 1)" in text and "Brier over candidates" in text


def test_score_rows_from_before_ranked_finals_report_the_same(world: World) -> None:
    """A k = 1 row without the ranked fields (scored before 2026-11-16) gives the same cell
    numbers as the same row with them."""
    new = [r for r in world.rows if r["task"] == "minparams"]
    keys = ("k", "alpha", "candidates", "winner_rank", "selected_rank")
    old = [{k: v for k, v in r.items() if k not in keys} for r in new]
    for row in old:
        if row.get("v1"):
            row["v1"] = {k: v for k, v in row["v1"].items() if k != "alpha"}
    a = TaskReport("minparams", new, world.protocol, n_boot=200)
    b = TaskReport("minparams", old, world.protocol, n_boot=200)
    for metric in ("passed", "hard", "s_soft", "mean_delta"):
        assert np.array_equal(a.point[metric], b.point[metric], equal_nan=True), metric
        for cell in a.cells:
            assert np.array_equal(
                a.joint_draws[metric][cell], b.joint_draws[metric][cell], equal_nan=True
            )
    assert [c["brier"] for c in a.cell_rows()] == [c["brier"] for c in b.cell_rows()]
    # and the same episode and candidate columns: an old row that passed was won by its final,
    # rank 1, tested at the rule's alpha with its probability stated for k = 1
    alpha = world.protocol.rule.alpha
    rows_new, rows_old = episode_records(new, rule_alpha=alpha), episode_records(
        old, rule_alpha=alpha
    )
    keys = ("k", "alpha", "winner_rank", "selected_rank", "candidate_ranks", "candidate_passed")
    assert [[e[k] for k in keys] for e in rows_new] == [[e[k] for k in keys] for e in rows_old]
    assert any(e["winner_rank"] == 1 for e in rows_old)
    assert {e["alpha"] for e in rows_old if e["k"]} == {alpha}  # every row with a final
    cand_new = candidate_records(new, rule_alpha=alpha)
    cand_old = candidate_records(old, rule_alpha=alpha)
    keys = ("k", "k_set", "rank", "alpha", "passed", "won", "brier")
    assert [[c[k] for k in keys] for c in cand_new] == [[c[k] for k in keys] for c in cand_old]
    assert any(c["won"] for c in cand_old) and {c["k_set"] for c in cand_old} == {1}


def test_an_episode_waits_while_a_candidate_that_could_change_it_waits(
    world: World, ranked: Ranked
) -> None:
    """A smaller candidate still pending (or in error) could change the score: the episode is
    not final, names the rank it waits on, and has no winner yet. (A larger one cannot, once a
    smaller candidate passes: tests/test_harden_r9.py, faults-r9 FR9-2.)"""
    from nasbench.scoring.score import SpecOutcome

    scorer = Scorer(InProcessAdmin(world.broker), world.protocol, world.store, log=quiet)
    listed = [
        {"spec": GOOD, "rank": 1, "predicted_pass_prob": 0.9},
        {"spec": SMALL_GOOD, "rank": 2, "predicted_pass_prob": 0.6},
    ]
    cands = scorer.candidates(
        {"episode": {"episode_id": "ep-w", "task": "minparams"}, "candidates": listed}
    )
    good = scorer.outcome(h_of(GOOD))
    for status, detail in (("pending", "seed 1004 not finished"), ("scoring_error", "seed 1")):
        outcomes = {h_of(GOOD): good, h_of(SMALL_GOOD): SpecOutcome(status, [], detail)}
        out = scorer.candidate_outcomes("minparams", cands, outcomes)
        assert (out["status"], out["winner_rank"], out["selected_rank"]) == (status, None, 1)
        assert out["status_detail"] == f"rank 2: {detail}" and "v1" not in out
        scores = scorer._outcome_scores  # pyright: ignore[reportPrivateUsage]
        assert scores(out | {"task": "minparams"}) == {}  # no score until it is final
    # every candidate failed to train: the episode's scoring failed (the baseline's score)
    failed = SpecOutcome("scoring_failed", good.records, "seed 1003: failed FloatingPointError")
    out = scorer.candidate_outcomes(
        "minparams", cands, {h_of(GOOD): failed, h_of(SMALL_GOOD): failed}
    )
    assert (out["status"], out["winner_rank"]) == ("scoring_failed", None)
    assert out["status_detail"].startswith("rank 1: seed 1003")
