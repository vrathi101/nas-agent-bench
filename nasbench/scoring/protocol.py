"""FROZEN_PROTOCOL.json: everything scoring needs, fixed after calibration (DESIGN section 7.6).

Written once by `scripts/calibrate.py analyze --freeze` and read by scripts/score.py,
scripts/report.py and (TASK.md's numbers) scripts/run_matrix.py. It pins the pass rule, the
scoring seeds, the precomputed baseline and V2 cap reference held-out CEs (per-conversation
arrays stay in the calibration run store, whose sha256 is recorded), the S_soft constants, the S2
denominator, the accepted task-code hashes, GPU and torch/CUDA build, the sentinel check, the
primary (ranking) score per task, the est_seconds coefficients (STAT-2) and the agent-facing
numbers (`agent_text`, STAT-6).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nasbench import stats
from nasbench.stats import FloatArray, Rule, SoftScore

FORMAT = "nasbench.protocol.v1"
# DESIGN section 10: tiers, P(A>B) and harness effects use these per-episode scores. V1: the
# hard score (r if the final passes, else 0), the told payoff on a log scale; S_soft is a
# reported diagnostic. V2: nats gained over the cap reference.
PRIMARY_SCORES = {"minparams": "hard", "mincap": "gain"}
NUMERICS_ENV = ("torch", "cuda")  # RunResult env fields scored runs must share with references


class ProtocolError(ValueError):
    """FROZEN_PROTOCOL.json lacks something scoring needs (e.g. frozen by older code)."""


REFREEZE = (
    "re-freeze with this code: delete FROZEN_PROTOCOL.json and rerun `scripts/calibrate.py "
    "analyze --freeze ...` (calibration runs are kept; references are republished)"
)


@dataclass(frozen=True)
class ReferenceArm:
    """A reference spec's precomputed held-out CE per scoring seed."""

    name: str
    spec_hash: str
    params: int
    heldout_ce: dict[int, float]
    heldout_ce_final_step: dict[int, float]

    def values(self, seeds: tuple[int, ...], *, final_step: bool = False) -> FloatArray:
        table = self.heldout_ce_final_step if final_step else self.heldout_ce
        missing = [s for s in seeds if s not in table]
        if missing:
            raise KeyError(f"reference {self.name} has no held-out run on seeds {missing[:5]}")
        return np.array([table[s] for s in seeds], dtype=np.float64)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "spec_hash": self.spec_hash,
            "params": self.params,
            "heldout_ce": {str(k): v for k, v in sorted(self.heldout_ce.items())},
            "heldout_ce_final_step": {
                str(k): v for k, v in sorted(self.heldout_ce_final_step.items())
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ReferenceArm:
        return cls(
            name=str(data["name"]),
            spec_hash=str(data["spec_hash"]),
            params=int(data["params"]),
            heldout_ce={int(k): float(v) for k, v in data["heldout_ce"].items()},
            heldout_ce_final_step={
                int(k): float(v) for k, v in data["heldout_ce_final_step"].items()
            },
        )


@dataclass(frozen=True)
class Protocol:
    rule: Rule
    scoring_seeds: tuple[int, ...]  # every scored spec trains on these (eval_heldout)
    baseline_seeds: tuple[int, ...]  # the baseline runs the rule compares with
    baseline: ReferenceArm
    cap: ReferenceArm  # V2: the plain reference at the parameter cap
    s2_denominator: float  # mean(CE_cap - CE_baseline) over the scoring seeds
    soft: SoftScore
    accepted_task_code_hashes: tuple[str, ...]
    gpu: str
    sentinel_seeds: tuple[int, ...]
    sentinel_max_drift: float
    n_boot: int
    calibration_runs: str  # path of the calibration RunStore (per-conversation arrays)
    calibration_runs_sha256: str
    document: dict[str, Any]  # the full JSON (reference summaries, analysis, approvals)
    numerics: dict[str, str] = field(default_factory=lambda: {})  # NUMERICS_ENV of the refs
    primary: dict[str, str] = field(default_factory=lambda: dict(PRIMARY_SCORES))
    # spec.py's EST_* values scoring validates finals with (timing.PINNED; STAT-2)
    est_seconds_coefficients: dict[str, float] = field(default_factory=lambda: {})
    # Ranked final candidates (amendment 2026-11-16, broker/finals.py): at most this many per
    # minparams episode, each tested at alpha / k (Bonferroni). Protocols frozen before ranked
    # finals name neither: one final, tested at alpha.
    max_candidates: int = 1

    @property
    def cap_params(self) -> int:
        return self.cap.params

    def candidate_alpha(self, k: int) -> float:
        """The one-sided level each of an episode's k distinct candidates is tested at."""
        if not 1 <= k <= self.max_candidates:
            raise ProtocolError(
                f"{k} final candidates: the protocol allows 1 to {self.max_candidates}"
            )
        return stats.bonferroni_alpha(self.rule.alpha, k)

    def baseline_values(self, *, final_step: bool = False) -> FloatArray:
        return self.baseline.values(self.baseline_seeds, final_step=final_step)

    @classmethod
    def load(cls, path: Path) -> Protocol:
        data = json.loads(path.read_text())
        if data.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        for name in ("est_seconds_coefficients", "agent_text"):
            if not isinstance(data.get(name), dict):
                raise ProtocolError(f"{path} has no {name} (frozen before STAT-2/6): {REFREEZE}")
        rule = data["rule"]
        soft = data["soft_score"]
        max_candidates = int(rule.get("max_candidates", 1))
        if max_candidates > 1 and rule.get("multiplicity") != "bonferroni":
            raise ProtocolError(
                f"{path}: rule.max_candidates {max_candidates} needs rule.multiplicity "
                '"bonferroni" (the only adjustment scoring implements)'
            )
        return cls(
            rule=Rule.from_id(rule["id"], margin=rule["margin"], alpha=rule["alpha"]),
            scoring_seeds=tuple(data["scoring_seeds"]),
            baseline_seeds=tuple(data["baseline_seeds"]),
            baseline=ReferenceArm.from_json(data["baseline"]),
            cap=ReferenceArm.from_json(data["v2"]["cap"]),
            s2_denominator=float(data["v2"]["s2_denominator"]),
            soft=SoftScore(
                k1=soft["k1"],
                k2=soft["k2"],
                margin=rule["margin"],
                baseline_params=soft["baseline_params"],
                anchor_params=soft["anchor_params"],
            ),
            accepted_task_code_hashes=tuple(data["accepted_task_code_hashes"]),
            gpu=str(data["gpu"]),
            sentinel_seeds=tuple(data["sentinel"]["seeds"]),
            sentinel_max_drift=float(data["sentinel"]["max_abs_drift"]),
            n_boot=int(data["bootstrap"]["n_boot"]),
            calibration_runs=str(data["calibration_runs"]["path"]),
            calibration_runs_sha256=str(data["calibration_runs"]["sha256"]),
            document=data,
            numerics={str(k): str(v) for k, v in (data.get("numerics") or {}).items()},
            primary=dict(data.get("primary") or PRIMARY_SCORES),
            est_seconds_coefficients={
                str(k): float(v) for k, v in data["est_seconds_coefficients"].items()
            },
            max_candidates=max_candidates,
        )
