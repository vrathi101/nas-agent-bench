"""mock_job's synthetic curves (anchored on repro/results) and simulated timing."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

import pytest

from nasbench.modal_support.mock import (
    BASELINE_RUN,
    SEED_SD,
    SMALL_RUN,
    MockTrainer,
    blend,
    load_anchor,
)
from nasbench.task.spec import baseline_spec, plain_spec, validate

RECORDED = Path(__file__).resolve().parents[1] / "repro" / "results"


class FakeTime:
    """A clock that only moves when the trainer sleeps."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture(scope="module")
def trainer_parts() -> tuple[Any, Any]:
    return load_anchor(RECORDED, BASELINE_RUN), load_anchor(RECORDED, SMALL_RUN)


def _payload(spec: dict[str, Any], seed: int = 0, **extra: Any) -> dict[str, Any]:
    report = validate(spec)
    return {
        "job_id": "j-1",
        "spec": spec,
        "spec_hash": report["spec_hash"],
        "params": report["params"],
        "est_seconds": report["est_seconds"],
        "seed": seed,
        "stop_at": 5000,
        "init_seed_offset": 0,
        "deadline_unix": None,
        "mock_factor": 1.0,
        **extra,
    }


def _run(parts: tuple[Any, Any], payload: dict[str, Any], timeout_unix: float = 1e12) -> Any:
    fake = FakeTime()
    trainer = MockTrainer(*parts, clock=fake.clock, sleep=fake.sleep)
    seen: list[Any] = []
    result = trainer(payload, lambda p: seen.append(dict(p)), timeout_unix)
    return result, seen, fake


def test_anchors_come_from_the_recorded_runs(trainer_parts: tuple[Any, Any]) -> None:
    base, small = trainer_parts
    assert (base.params, base.applications) == (27_144_960, 8)
    assert small.applications == 37 and small.params < base.params
    assert [p.step for p in base.points] == list(range(0, 5001, 250))
    assert base.points[0].dev == pytest.approx(10.4567, abs=1e-3)  # identical init in every rerun
    assert min(p.dev for p in base.points) == pytest.approx(3.4053, abs=2e-3)
    assert base.points[0].train is None and base.points[1].train is not None
    assert -0.08 < base.heldout_gap < -0.05


def test_blend_puts_the_anchors_at_their_ends(trainer_parts: tuple[Any, Any]) -> None:
    base, small = trainer_parts
    at_base = blend(base, small, base.params, base.applications)
    at_small = blend(base, small, small.params, small.applications)
    assert (at_base.weight, at_base.offset) == (0.0, 0.0)
    assert at_small.weight == 1.0 and at_small.offset == pytest.approx(0.0, abs=1e-12)
    d192 = validate(plain_spec(8, 192, 3, 768))
    assert blend(base, small, d192["params"], 8).offset == pytest.approx(0.05, abs=0.005)


def test_a_full_run_reports_every_evaluation_on_simulated_time(
    trainer_parts: tuple[Any, Any],
) -> None:
    payload = _payload(baseline_spec(), mock_factor=0.5)
    result, seen, fake = _run(trainer_parts, payload)
    assert result["status"] == "done" and result["steps_done"] == 5000
    assert [p["step"] for p in result["curve"]] == list(range(0, 5001, 250))
    assert seen == result["curve"]
    assert fake.now - 1000.0 == pytest.approx(0.5 * payload["est_seconds"])
    assert result["best_dev_ce"] == min(p["dev_ce"] for p in result["curve"])
    assert result["heldout_ce"] is None and result["env"]["gpu"] == "mock"
    assert result["answer_tokens_seen"] == 5595 * 5000


def test_runs_are_deterministic_per_seed_and_noisy_across_seeds(
    trainer_parts: tuple[Any, Any],
) -> None:
    spec = baseline_spec()
    first, _, _ = _run(trainer_parts, _payload(spec, seed=1))
    again, _, _ = _run(trainer_parts, _payload(spec, seed=1))
    assert first["curve"] == again["curve"]
    bests = [_run(trainer_parts, _payload(spec, seed=s))[0]["best_dev_ce"] for s in range(200)]
    assert statistics.stdev(bests) == pytest.approx(SEED_SD, rel=0.3)
    assert statistics.mean(bests) == pytest.approx(3.405, abs=0.01)


def test_truncated_runs_end_at_stop_at(trainer_parts: tuple[Any, Any]) -> None:
    result, _, _ = _run(trainer_parts, _payload(baseline_spec(), stop_at=1234))
    assert [p["step"] for p in result["curve"]][-3:] == [750, 1000, 1234]
    assert result["status"] == "done" and result["steps_done"] == 1234


@pytest.mark.parametrize("which", ["deadline", "timeout"])
def test_a_run_stops_at_the_deadline_or_time_limit(
    trainer_parts: tuple[Any, Any], which: str
) -> None:
    payload = _payload(baseline_spec())
    stop = 1000.0 + payload["est_seconds"] / 2
    if which == "deadline":
        result, _, fake = _run(trainer_parts, {**payload, "deadline_unix": stop})
    else:
        result, _, fake = _run(trainer_parts, payload, timeout_unix=stop)
    assert result["status"] == which and fake.now == pytest.approx(stop)
    assert 0 < result["curve"][-1]["step"] <= result["steps_done"] < 5000
    assert result["error"]


def test_eval_heldout_adds_the_recorded_gap(trainer_parts: tuple[Any, Any]) -> None:
    base, _ = trainer_parts
    result, _, _ = _run(trainer_parts, _payload(baseline_spec(), eval_heldout=True))
    assert result["heldout_ce"] == pytest.approx(result["best_dev_ce"] + base.heldout_gap)
    final = result["curve"][-1]["dev_ce"]
    assert result["heldout_ce_final_step"] == pytest.approx(final + base.heldout_gap)


def test_smaller_plain_models_come_out_worse(trainer_parts: tuple[Any, Any]) -> None:
    def mean_best(spec: dict[str, Any]) -> float:
        runs = [_run(trainer_parts, _payload(spec, seed=s))[0] for s in range(20)]
        return statistics.mean(r["best_dev_ce"] for r in runs)

    assert mean_best(plain_spec(8, 128, 2, 512)) > mean_best(plain_spec(8, 192, 3, 768))
    assert mean_best(plain_spec(8, 192, 3, 768)) > mean_best(baseline_spec()) + 0.03
