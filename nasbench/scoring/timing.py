"""Refit and pinning of the est_seconds coefficients in nasbench/task/spec.py (STAT-2).

spec.est_seconds = SETUP + COMPILE_BASE + COMPILE_PER_APPLICATION * applications
    + steps * (STEP_BASE + STEP_PER_APPLICATION * applications
               + STEP_PER_HEAD_APPLICATION * attention_applications * n_heads * slow
               + STEP_PER_MFLOP * MFLOPs/token),
where slow = EST_SLOW_ATTENTION_FACTOR if head_dim is not a multiple of 8 (kept fixed: too few
calibration specs have slow heads to fit it). Setup is the mean measured setup; compile and the
per-step terms are non-negative least squares on every finished run's RunResult timings.

The coefficients decide which specs the broker and `nas validate` accept (est_seconds <= 900), so
the freeze pins them in FROZEN_PROTOCOL.json (`est_seconds_coefficients`: the PINNED names) and
refuses unless spec.py already holds them; scoring and run_matrix check spec.py against the
protocol. Their values are masked from `task_code_hash`, so applying a refit does not invalidate
calibration runs. Applying one (DESIGN 7 step 6): `scripts/calibrate.py est-refit --write`
(rounds to 3 significant digits and rewrites spec.py's EST_* lines), `scripts/gen_spec_docs.py`,
redeploy, then freeze.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls

from nasbench.task import spec as S

COEFFICIENTS = (
    "EST_SETUP_S",
    "EST_COMPILE_BASE_S",
    "EST_COMPILE_PER_APPLICATION_S",
    "EST_STEP_BASE_S",
    "EST_STEP_PER_APPLICATION_S",
    "EST_STEP_PER_HEAD_APPLICATION_S",
    "EST_STEP_PER_MFLOP_S",
)


# Pinned by the freeze: the refit coefficients and the fixed slow-kernel factor.
PINNED = (*COEFFICIENTS, "EST_SLOW_ATTENTION_FACTOR")
SPEC_PATH = Path(S.__file__)
SIGNIFICANT_DIGITS = 3
_SPEC_LINE = re.compile(r"^(?P<name>EST_[A-Z_]+) = (?P<value>[-+0-9.eE_]+)$", re.MULTILINE)


@dataclass(frozen=True)
class Features:
    applications: int
    head_applications: float  # attention applications x heads, x the slow-kernel factor
    mflops: float

    @classmethod
    def of(cls, spec: dict[str, Any]) -> Features:
        arch = S.parse(spec)
        attention = sum(layer.loop for layer in arch.layers if layer.attn is not None)
        slow = arch.head_dim % S.FAST_HEAD_DIM_MULTIPLE != 0
        factor = S.EST_SLOW_ATTENTION_FACTOR if slow else 1.0
        return cls(
            applications=arch.applications,
            head_applications=attention * arch.n_heads * factor,
            mflops=S.flops_per_token(arch) / 1e6,
        )

    def step_row(self) -> list[float]:
        return [1.0, float(self.applications), self.head_applications, self.mflops]


def current() -> dict[str, float]:
    """The refit coefficients spec.py uses now."""
    return {name: float(getattr(S, name)) for name in COEFFICIENTS}


def pinned_now() -> dict[str, float]:
    """Every coefficient the freeze pins, as spec.py has it now."""
    return {name: float(getattr(S, name)) for name in PINNED}


def rounded(coefficients: Mapping[str, float]) -> dict[str, float]:
    """Coefficients rounded to SIGNIFICANT_DIGITS (what spec.py gets: exact float literals)."""
    return {name: float(f"{value:.{SIGNIFICANT_DIGITS}g}") for name, value in coefficients.items()}


def differences(
    pinned: Mapping[str, float], actual: Mapping[str, float] | None = None
) -> list[str]:
    """`name: actual != pinned` for each pinned coefficient spec.py (or `actual`) does not hold."""
    actual = pinned_now() if actual is None else actual
    out: list[str] = []
    for name in sorted(set(pinned) | set(actual)):
        want, have = pinned.get(name), actual.get(name)
        if want is None or have is None or not math.isclose(want, have, rel_tol=1e-9):
            out.append(f"{name}: spec.py {have!r} != protocol {want!r}")
    return out


def spec_text(coefficients: Mapping[str, float], text: str) -> str:
    """spec.py's source with the EST_* lines set to `coefficients` (others unchanged)."""
    missing = set(coefficients) - {m["name"] for m in _SPEC_LINE.finditer(text)}
    if missing:
        raise ValueError(f"spec.py has no line for {sorted(missing)}")

    def line(match: re.Match[str]) -> str:
        name = match["name"]
        return f"{name} = {coefficients[name]!r}" if name in coefficients else match[0]

    return _SPEC_LINE.sub(line, text)


def estimate(features: Features, coef: dict[str, float], steps: int = S.SCHEDULE_STEPS) -> float:
    fixed = (
        coef["EST_SETUP_S"]
        + coef["EST_COMPILE_BASE_S"]
        + coef["EST_COMPILE_PER_APPLICATION_S"] * features.applications
    )
    per_step = np.dot(
        features.step_row(),
        [
            coef["EST_STEP_BASE_S"],
            coef["EST_STEP_PER_APPLICATION_S"],
            coef["EST_STEP_PER_HEAD_APPLICATION_S"],
            coef["EST_STEP_PER_MFLOP_S"],
        ],
    )
    return float(fixed + steps * per_step)


@dataclass(frozen=True)
class Timing:
    """One finished full-length run: its spec's features and RunResult timings."""

    name: str
    features: Features
    setup_s: float
    compile_s: float
    total_s: float
    steps: int


def refit(timings: Sequence[Timing]) -> dict[str, float]:
    if len(timings) < 4:
        raise ValueError("need at least 4 timed runs")
    setup = float(np.mean([t.setup_s for t in timings]))
    compile_x = np.array([[1.0, t.features.applications] for t in timings])
    compile_y = np.array([t.compile_s for t in timings])
    (compile_base, compile_per_app), _ = nnls(compile_x, compile_y)
    step_x = np.array([t.features.step_row() for t in timings])
    step_y = np.array([(t.total_s - t.setup_s - t.compile_s) / t.steps for t in timings])
    step, _ = nnls(step_x, step_y)
    return dict(
        zip(
            COEFFICIENTS,
            [setup, float(compile_base), float(compile_per_app), *(float(x) for x in step)],
            strict=True,
        )
    )


def timing_report(timings: Sequence[Timing]) -> dict[str, Any]:
    """Fitted vs current coefficients and, per spec, measured vs estimated total seconds."""
    fitted = refit(timings)
    old = current()
    names = sorted({t.name for t in timings})
    rows: list[dict[str, Any]] = []
    for name in names:
        group = [t for t in timings if t.name == name]
        measured = float(np.mean([t.total_s for t in group]))
        est_old = estimate(group[0].features, old)
        est_new = estimate(group[0].features, fitted)
        rows.append(
            {
                "spec": name,
                "n": len(group),
                "measured_s": round(measured, 1),
                "est_current_s": round(est_old, 1),
                "est_refit_s": round(est_new, 1),
            }
        )

    def worst(key: str) -> float:
        return max(abs(r[key] / r["measured_s"] - 1) for r in rows)

    return {
        "fitted": fitted,
        "current": old,
        "specs": rows,
        "max_rel_err_current": round(worst("est_current_s"), 4),
        "max_rel_err_refit": round(worst("est_refit_s"), 4),
    }
