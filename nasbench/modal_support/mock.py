"""mock_job's synthetic runs: curves interpolated from recorded H100 runs, at simulated speed.

Two recorded anchors (`repro/results`, averaged over the replicate runs at seed 0): the
27,144,960-parameter baseline (8 layers) and a small deep model (candidate C). For a spec with P
parameters and A layer applications:

- curve shape: a blend of the two anchors with weight w = ln(P_base / P) / ln(P_base / P_small),
  clipped to [0, 1];
- level: after warmup the curve moves by SLOPE nats per e-fold of parameters below the baseline,
  minus a credit for extra applications sized so the small deep anchor gets no penalty (both
  anchors reach the same dev CE). A plain 8-layer d192 model (10.0M) lands about 0.05 worse;
- noise: a per-run offset N(0, SEED_SD) plus N(0, EVAL_SD) per evaluation, deterministic in
  (spec_hash, seed, init_seed_offset).

Time: est_seconds x factor, of which min(30 s, 30%) is setup and compile before step 0. Held-out
CE (eval_heldout) is the best dev CE plus the anchors' recorded held-out minus dev gap. These
numbers are for soak tests only; they say nothing about real architectures.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nasbench.modal_support.jobs import ProgressCallback, run_result

MAX_STEPS = 5000
EVAL_EVERY = 250
SLOPE = 0.05  # nats per e-fold of parameters below the baseline
SEED_SD = 0.015  # per-run level noise (the baseline's seed sd is 0.013-0.016)
EVAL_SD = 0.002  # per-evaluation jitter
RAMP_STEPS = 1000  # level offsets and noise fade in over the first steps
OFFSET_RANGE = (-0.1, 1.0)
OVERHEAD_FRAC, MAX_OVERHEAD_S = 0.3, 30.0
DEFAULT_EST_S = 120.0
TOKENS_PER_STEP = 5595  # supervised answer tokens per step (27,974,610 over 5,000 steps)
BASELINE_RUN, SMALL_RUN = "baseline", "candidate_c"
MOCK_ENV = {"torch": "mock", "cuda": None, "gpu": "mock", "driver": None, "task_code_hash": "mock"}


@dataclass(frozen=True)
class Point:
    step: int
    dev: float
    diag: float
    train: float | None  # mean training loss since the previous evaluation


@dataclass(frozen=True)
class Anchor:
    """One recorded architecture, averaged over its replicate runs."""

    params: int
    applications: int
    points: tuple[Point, ...]  # every EVAL_EVERY steps from 0 to MAX_STEPS
    heldout_gap: float  # held-out CE minus best dev CE

    def at(self, step: int) -> Point:
        """The curve at `step`, linear between recorded evaluations."""
        i = min(step // EVAL_EVERY, len(self.points) - 2)
        a, b = self.points[i], self.points[i + 1]
        t = (step - a.step) / (b.step - a.step)
        train = None if a.train is None or b.train is None else _lerp(a.train, b.train, t)
        return Point(step, _lerp(a.dev, b.dev, t), _lerp(a.diag, b.diag, t), train)


@dataclass(frozen=True)
class Blend:
    """Where a spec sits between the anchors: curve weight and post-warmup level offset."""

    weight: float
    offset: float


def load_anchor(root: Path, name: str) -> Anchor:
    """Average the recorded runs `root/*-<name>-s0` (train/log.jsonl, summary, config, held-out)."""
    runs = sorted(p for p in root.glob(f"*-{name}-s0") if (p / "train" / "log.jsonl").is_file())
    if not runs:
        raise FileNotFoundError(f"no recorded {name} runs under {root}")
    curves = [_read_curve(run / "train" / "log.jsonl") for run in runs]
    steps = [p.step for p in curves[0]]
    if any([p.step for p in c] != steps for c in curves) or steps[-1] != MAX_STEPS:
        raise ValueError(f"recorded {name} runs do not share the evaluation steps 0..{MAX_STEPS}")
    points = tuple(
        Point(
            step,
            _mean([c[i].dev for c in curves]),
            _mean([c[i].diag for c in curves]),
            _mean_or_none([c[i].train for c in curves]),
        )
        for i, step in enumerate(steps)
    )
    summary = json.loads((runs[0] / "train" / "summary.json").read_text())
    config = json.loads((runs[0] / "train" / "config.json").read_text())
    gaps = [_heldout_gap(run) for run in runs]
    return Anchor(int(summary["parameters"]), int(config["model"]["n_layers"]), points, _mean(gaps))


def blend(base: Anchor, small: Anchor, params: int, applications: int) -> Blend:
    shrink = math.log(base.params / max(params, 1))
    span = math.log(base.params / small.params)
    depth_span = math.log(small.applications / base.applications)
    # parameter e-folds that one e-fold of extra applications makes up for (small anchor: all)
    credit = span / depth_span if depth_span > 0 else 0.0
    depth = math.log(max(applications, 1) / base.applications)
    offset = SLOPE * (shrink - credit * depth)
    return Blend(_clip(shrink / span, 0.0, 1.0), _clip(offset, *OFFSET_RANGE))


def eval_steps(stop_at: int) -> list[int]:
    """Steps at which the trainer evaluates: 0, every 250, and the last step."""
    steps = list(range(0, stop_at, EVAL_EVERY))
    return steps + [stop_at]


def mock_points(
    base: Anchor, small: Anchor, mix: Blend, stop_at: int, rng: random.Random
) -> list[dict[str, Any]]:
    """The evaluations of a synthetic run (elapsed_s left at 0 for the caller)."""
    level = rng.gauss(0.0, SEED_SD)
    points: list[dict[str, Any]] = []
    for step in eval_steps(stop_at):
        b, s = base.at(step), small.at(step)
        ramp = min(1.0, step / RAMP_STEPS)
        shift = (mix.offset + level) * ramp
        dev = _lerp(b.dev, s.dev, mix.weight) + shift + rng.gauss(0.0, EVAL_SD) * ramp
        train = None
        if b.train is not None and s.train is not None:
            train = round(_lerp(b.train, s.train, mix.weight) + shift, 6)
        points.append(
            {
                "step": step,
                "dev_ce": round(dev, 6),
                "train_diag_ce": round(_lerp(b.diag, s.diag, mix.weight) + shift, 6),
                "train_loss": train,
                "elapsed_s": 0.0,
            }
        )
    return points


@dataclass(frozen=True)
class MockTrainer:
    """mock_job's body: sleeps through a synthetic run, reporting each evaluation on time."""

    base: Anchor
    small: Anchor
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep

    @classmethod
    def from_recorded(cls, root: Path) -> MockTrainer:
        return cls(load_anchor(root, BASELINE_RUN), load_anchor(root, SMALL_RUN))

    def __call__(
        self, payload: dict[str, Any], progress_cb: ProgressCallback, timeout_unix: float
    ) -> dict[str, Any]:
        start = self.clock()
        factor = float(payload.get("mock_factor", 1.0))
        est = float(payload.get("est_seconds") or DEFAULT_EST_S)
        overhead = min(MAX_OVERHEAD_S, OVERHEAD_FRAC * est)
        per_step = (est - overhead) / MAX_STEPS
        mix = blend(self.base, self.small, int(payload["params"]), _applications(payload["spec"]))
        key = f"{payload['spec_hash']}:{payload['seed']}:{payload.get('init_seed_offset', 0)}"
        points = mock_points(
            self.base, self.small, mix, int(payload["stop_at"]), random.Random(key)
        )
        stops = sorted(
            (at, status)
            for at, status in (
                (payload.get("deadline_unix"), "deadline"),
                (timeout_unix, "timeout"),
            )
            if at is not None
        )
        curve: list[dict[str, Any]] = []
        status, stopped_at = "done", None
        for point in points:
            due = start + factor * (overhead + per_step * point["step"])
            if stops and stops[0][0] <= due:
                stopped_at, status = stops[0]
                self._sleep_until(stopped_at)
                break
            self._sleep_until(due)
            timed = {**point, "elapsed_s": round(self.clock() - start, 3)}
            curve.append(timed)
            progress_cb(timed)
        steps_done = int(payload["stop_at"])
        if stopped_at is not None:
            reached = ((stopped_at - start) / factor - overhead) / per_step if per_step > 0 else 0
            steps_done = max(curve[-1]["step"] if curve else 0, min(steps_done, int(reached)))
        heldout: dict[str, float | None] = {"heldout_ce": None, "heldout_ce_final_step": None}
        if payload.get("eval_heldout") and status == "done" and curve:
            gap = _lerp(self.base.heldout_gap, self.small.heldout_gap, mix.weight)
            best = min(p["dev_ce"] for p in curve)
            heldout = {
                "heldout_ce": round(best + gap, 6),
                "heldout_ce_final_step": round(curve[-1]["dev_ce"] + gap, 6),
            }
        total = self.clock() - start
        setup = min(total, factor * overhead) / 2
        timings = {
            "setup_s": round(setup, 3),
            "compile_s": round(setup, 3),
            "train_s": round(total - 2 * setup, 3),
            "eval_s": 0.0,
            "total_s": round(total, 3),
        }
        return run_result(
            payload,
            curve,
            status=status,
            error={"deadline": "stopped at the episode deadline", "timeout": "job time limit"}.get(
                status
            ),
            steps_done=steps_done,
            answer_tokens_seen=TOKENS_PER_STEP * steps_done,
            timings=timings,
            env=MOCK_ENV,
            **heldout,
        )

    def _sleep_until(self, when: float) -> None:
        delay = when - self.clock()
        if delay > 0:
            self.sleep(delay)


def _read_curve(log_path: Path) -> list[Point]:
    """Evaluations of one recorded run, with the token-weighted training loss between them."""
    points: list[Point] = []
    window_loss = window_tokens = 0.0
    for line in log_path.read_text().splitlines():
        event: Mapping[str, Any] = json.loads(line)
        if event.get("event") == "training":
            tokens = float(event["train_loss_answer_tokens"])
            window_loss += float(event["train_loss"]) * tokens
            window_tokens += tokens
        elif event.get("event") == "evaluation":
            train = window_loss / window_tokens if window_tokens else None
            dev, diag = float(event["dev_loss"]), float(event["train_eval_loss"])
            points.append(Point(int(event["step"]), dev, diag, train))
            window_loss = window_tokens = 0.0
    return points


def _heldout_gap(run: Path) -> float:
    heldout = json.loads((run / "heldout.json").read_text())
    summary = json.loads((run / "train" / "summary.json").read_text())
    return float(heldout["loss"]) - float(summary["best_dev_loss"])


def _applications(spec: Mapping[str, Any]) -> int:
    return sum(int(layer.get("loop", 1)) for layer in spec["layers"])


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _mean_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return _mean(present) if present else None


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
