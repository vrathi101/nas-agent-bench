"""Calibration (DESIGN section 7): run the plan, publish the agent-visible references, and
freeze the scoring protocol once the maintainers approve. The analysis is in
calibration_analysis.py."""

from __future__ import annotations

from collections.abc import Callable, Collection
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np

from nasbench import stats
from nasbench.broker.finals import MAX_CANDIDATES
from nasbench.scoring.admin import AdminClient
from nasbench.scoring.plan import (
    AGENT_REFERENCE_SEEDS,
    BASELINE_REFERENCE_SETS,
    BASELINE_SCORING_SEEDS,
    CAP_REFERENCE_SEEDS,
    CAPS,
    ITEMS,
    PLAN,
    SCORING_SEEDS,
    V2_MIN_GAP,
    Item,
    Plan,
    cap_items,
)
from nasbench.scoring.protocol import FORMAT, NUMERICS_ENV, PRIMARY_SCORES, ReferenceArm
from nasbench.scoring.runs import RunRecord, RunStore, ensure_runs, strip_heldout
from nasbench.scoring.timing import PINNED, differences, pinned_now, rounded
from nasbench.stats import FloatArray, Rule, SoftScore

# Same-seed rerun jitter is ~0.0027 sd per run (trainer audit TRN-1: 15 compiled reruns of seed
# 0), so a same-seed difference has sd ~0.0038 and a 4-seed mean ~0.0019; 0.005 nats is ~2.6 sd
# (about 1% false DRIFT alarms; the earlier 2 seeds / 0.004 alarmed in ~11-18% of batches).
DEFAULT_SENTINEL_SEEDS = (1000, 1001, 1002, 1003)
DEFAULT_SENTINEL_DRIFT = 0.005
DEFAULT_N_BOOT = 2000
# TASK.md's rerun noise (best dev CE sd of reruns of one spec and seed). No calibration item
# measures it (STAT-11): the trainer audit's deployed seed-0 reruns gave 0.0026 (0.0027 held-out).
DEFAULT_RERUN_SD = 0.0026
RERUN_SD_SOURCE = "trainer audit TRN-1: best-dev sd of compiled reruns of seed 0 (STAT-11 open)"
EstSeconds = Literal["refit", "current"]

Log = Callable[[str], None]


class FreezeError(RuntimeError):
    """The calibration results cannot support a frozen protocol yet."""


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Calibration:
    """Read access to the calibration run store, organised by plan item."""

    def __init__(self, store: RunStore, plan: Plan | None = None) -> None:
        self.store = store
        self.plan = plan or Plan()

    def records(self, item: Item) -> dict[int, RunRecord]:
        found = ((key.seed, self.store.get(key)) for key in self.plan.keys(item))
        return {seed: record for seed, record in found if record is not None}

    def done(self, item: Item) -> list[RunRecord]:
        return [r for _, r in sorted(self.records(item).items()) if r.ok]

    def values(
        self, item: Item, seeds: tuple[int, ...], field: str = "heldout_ce"
    ) -> FloatArray | None:
        """`field` on every seed, or None unless all those runs are done with a value."""
        records = self.records(item)
        out: list[float] = []
        for seed in seeds:
            record = records.get(seed)
            value = record.value(field) if record is not None and record.ok else None
            if value is None:
                return None
            out.append(value)
        return np.array(out, dtype=np.float64)

    def sums(self, item: Item, seeds: tuple[int, ...]) -> tuple[FloatArray, FloatArray] | None:
        """(per-conversation sums [seed, conversation], counts), or None if any are missing."""
        records = self.records(item)
        rows: list[FloatArray] = []
        counts: FloatArray | None = None
        for seed in seeds:
            record = records.get(seed)
            per_conv = record.per_conv() if record is not None and record.ok else None
            if per_conv is None:
                return None
            rows.append(per_conv.sums)
            counts = per_conv.counts.astype(np.float64)
        if counts is None:
            return None
        return np.stack(rows), counts

    def arm(self, item: Item, name: str, seeds: tuple[int, ...]) -> ReferenceArm:
        """A frozen reference arm; FreezeError unless every seed has both held-out values."""
        heldout = self.values(item, seeds)
        final = self.values(item, seeds, "heldout_ce_final_step")
        if heldout is None or final is None:
            missing = len(seeds) - len(self.done(item))
            raise FreezeError(f"{item.key}: held-out runs missing (about {missing} seeds)")
        return ReferenceArm(
            name=name,
            spec_hash=self.plan.spec_hash(item.spec),
            params=int(self.plan.reports[item.spec]["params"]),
            heldout_ce=dict(zip(seeds, heldout.tolist(), strict=True)),
            heldout_ce_final_step=dict(zip(seeds, final.tolist(), strict=True)),
        )


# ---------------------------------------------------------------------------------------------
# Running the plan


def run_calibration(
    admin: AdminClient,
    store: RunStore,
    plan: Plan,
    *,
    only: Collection[str] | None = None,
    wait: bool = True,
    publish: bool = True,
    log: Log = print,
) -> None:
    """Submit missing runs in priority order and, when waiting, collect them, run plain d128 if
    the V2 cap needs it, and publish the agent-visible references (unless `publish` is False:
    once newer reference sets are published, scripts/references.py, these runs must not replace
    them)."""
    selected = [item for item in PLAN if only is None or item.key in only]
    unconditional = [item for item in selected if not item.conditional]
    ensure_runs(admin, store, plan.requests(unconditional), wait=wait, log=log, label="calibration")
    if not wait:
        return
    cal = Calibration(store, plan)
    cap = provisional_cap(cal)
    if cap == CAPS[1]:
        conditional = [item for item in selected if item.conditional]
        log(
            f"[calibration] {CAPS[0]} is < {V2_MIN_GAP} nats worse than the baseline: running {cap}"
        )
        ensure_runs(admin, store, plan.requests(conditional), log=log, label="calibration")
    if publish:
        publish_references(admin, cal, cap or CAPS[0], log=log)
    else:
        log("[refs] not published: newer reference sets are in force (scripts/references.py)")


def cap_gap(cal: Calibration, cap: str) -> dict[str, Any] | None:
    """Paired gap mean(CE_cap - CE_baseline) on the scoring seeds, or None if incomplete."""
    cap_ce = cal.values(cap_items(cap)[0], SCORING_SEEDS)
    base_ce = cal.values(ITEMS["baseline_scoring"], SCORING_SEEDS)
    if cap_ce is None or base_ce is None:
        return None
    mean, lo, hi = stats.mean_ci(cap_ce - base_ce)
    return {"n": len(SCORING_SEEDS), "gap": mean, "ci95": [lo, hi]}


def provisional_cap(cal: Calibration) -> str | None:
    """plain_d192 if it is at least V2_MIN_GAP worse than the baseline, else plain_d128."""
    gap = cap_gap(cal, CAPS[0])
    if gap is None:
        return None
    return CAPS[0] if gap["gap"] >= V2_MIN_GAP else CAPS[1]


def publish_references(admin: AdminClient, cal: Calibration, cap: str, *, log: Log = print) -> None:
    """Agent-visible reference sets (held-out fields stripped): the baseline on seeds 0-49 for
    both tasks, and the V2 cap's plain spec on seeds 0-9 for mincap (the other cap's set is
    removed)."""
    baseline_runs = cal.done(ITEMS["baseline_refs"])
    sets = [
        (task, name, baseline_runs, AGENT_REFERENCE_SEEDS) for task, name in BASELINE_REFERENCE_SETS
    ]
    sets.append(("mincap", cap, cal.done(cap_items(cap)[1]), CAP_REFERENCE_SEEDS))
    for task, name, runs, seeds in sets:
        if not runs:
            log(f"[refs] {task}/{name}: no finished runs yet, not published")
            continue
        payload = {
            "task": task,
            "name": name,
            "runs": [
                {"spec": r.spec, "seed": r.key.seed, "result": strip_heldout(r.result or {})}
                for r in runs
            ],
        }
        admin.call("set_references", payload)
        log(f"[refs] published {task}/{name}: {len(runs)} of {len(seeds)} runs")
    for other in CAPS:
        if other != cap:
            admin.call("set_references", {"task": "mincap", "name": other, "runs": []})


# ---------------------------------------------------------------------------------------------
# Freezing


def best_dev_summary(runs: list[RunRecord]) -> dict[str, Any]:
    """Seeds, mean and sd of the best dev CE of reference runs (the TASK.md noise facts)."""
    values = {r.key.seed: v for r in runs if (v := r.value("best_dev_ce")) is not None}
    if len(values) < 2:
        return {"n": len(values), "seeds": sorted(values), "mean": None, "sd": None}
    array = np.array(list(values.values()), dtype=np.float64)
    return {
        "n": len(values),
        "seeds": sorted(values),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)),
    }


def seed_range(seeds: tuple[int, ...]) -> str:
    """`0-49` for a contiguous seed range (how TASK.md names reference seeds)."""
    if list(seeds) != list(range(seeds[0], seeds[-1] + 1)):
        raise ValueError(f"not a contiguous seed range: {seeds}")
    return f"{seeds[0]}-{seeds[-1]}"


def plain_description(spec: dict[str, Any]) -> str:
    """TASK.md's description of a plain reference spec, e.g. `8 layers, d_model 192, 3 heads,
    GELU FFN 768`."""
    ((hidden, act),) = {(ffn["hidden"], ffn["act"]) for ffn in spec["ffns"].values()}
    return (
        f"{len(spec['layers'])} layers, d_model {spec['d_model']}, {spec['n_heads']} heads, "
        f"{str(act).upper().replace('_', ' ')} FFN {hidden}"
    )


def agent_text(
    cal: Calibration, analysis: dict[str, Any], rule: Rule, cap: str, rerun_sd: float
) -> dict[str, Any]:
    """TASK.md's numbers (nasbench.agents.batch.TaskText fields, formatted as the agents read
    them): run_matrix renders every scored batch from these (STAT-6 / QUAL-4)."""
    base = best_dev_summary(cal.done(ITEMS["baseline_refs"]))
    cap_refs = best_dev_summary(cal.done(cap_items(cap)[1]))
    pair = analysis.get("dev_pair_sd")
    if pair is None or base["mean"] is None or cap_refs["mean"] is None:
        raise FreezeError("TASK.md numbers incomplete: reference or pairing runs missing")
    return {
        "rule": rule.id,
        "n_scoring_seeds": len(SCORING_SEEDS),
        "ref_seeds": seed_range(AGENT_REFERENCE_SEEDS),
        "base_mean": f"{base['mean']:.4f}",
        "base_sd": f"{base['sd']:.4f}",
        "pair_sd": f"{pair['median']:.4f}",
        "pair_sd_lo": f"{pair['min']:.4f}",
        "pair_sd_hi": f"{pair['max']:.4f}",
        "rerun_sd": f"{rerun_sd:.4f}",
        "cap_params": f"{int(cal.plan.reports[cap]['params']):,}",
        "cap_name": cap,
        "cap_desc": plain_description(cal.plan.specs[cap]),
        "cap_ref_seeds": seed_range(CAP_REFERENCE_SEEDS),
        "cap_mean": f"{cap_refs['mean']:.4f}",
        "cap_sd": f"{cap_refs['sd']:.4f}",
    }


def est_seconds_pin(analysis: dict[str, Any], est_seconds: EstSeconds) -> dict[str, float]:
    """The coefficients the protocol pins (STAT-2): the analysis's refit rounded to 3
    significant digits, or spec.py's current ones. FreezeError unless spec.py holds them, so the
    broker, `nas validate` and scoring all use the pinned values."""
    if est_seconds == "current":
        return pinned_now()
    fitted = (analysis.get("timing") or {}).get("fitted")
    if not fitted:
        raise FreezeError(
            "no est_seconds refit in the analysis: finish the timing runs or pass "
            "--est-seconds current"
        )
    pinned = {**pinned_now(), **rounded(fitted)}
    problems = differences(pinned)
    if problems:
        lines = [f"{name} = {pinned[name]!r}" for name in PINNED]
        raise FreezeError(
            "spec.py's est_seconds coefficients are not the refit: run `scripts/calibrate.py "
            "est-refit --write` (or set " + "; ".join(lines) + "), `scripts/gen_spec_docs.py`, "
            "redeploy, then freeze again; or pass --est-seconds current to keep spec.py's. "
            "Differences: " + "; ".join(problems)
        )
    return pinned


def freeze(
    cal: Calibration,
    analysis: dict[str, Any],
    *,
    approved_by: str,
    rule_id: str | None = None,
    cap: str | None = None,
    k1: float = 3.0,
    k2: float = 100.0,
    accept_task_hashes: tuple[str, ...] = (),
    sentinel_seeds: tuple[int, ...] = DEFAULT_SENTINEL_SEEDS,
    sentinel_max_drift: float = DEFAULT_SENTINEL_DRIFT,
    n_boot: int = DEFAULT_N_BOOT,
    est_seconds: EstSeconds = "refit",
    rerun_sd: float = DEFAULT_RERUN_SD,
) -> dict[str, Any]:
    """The FROZEN_PROTOCOL.json document. Defaults: the analysis's recommended rule and cap.

    Requires the baseline and cap held-out runs the rule needs, a positive S2 denominator, and
    one task-code hash, one GPU type and one torch/CUDA build across those runs (runs of
    different code, hardware or numerics are never paired). `accept_task_hashes` adds hashes
    that scoring runs may also carry. The primary score per task (PRIMARY_SCORES) is frozen with
    the rule, the est_seconds coefficients (`est_seconds`: the refit, which spec.py must already
    hold, or spec.py's current values; STAT-2) and TASK.md's numbers (`agent_text`; STAT-6).
    """
    rule_id = rule_id or analysis.get("recommended_rule")
    cap = cap or analysis["v2"].get("recommended_cap")
    if rule_id is None or cap is None:
        raise FreezeError("no recommended rule / cap yet: pass --rule and --cap, or finish runs")
    rule = Rule.from_id(rule_id)
    if rule.n_candidate != len(SCORING_SEEDS):
        raise FreezeError(f"{rule_id}: scoring uses {len(SCORING_SEEDS)} candidate seeds")
    baseline_seeds = SCORING_SEEDS if rule.paired else BASELINE_SCORING_SEEDS[: rule.n_baseline]
    if len(baseline_seeds) != rule.n_baseline:
        raise FreezeError(f"{rule_id}: only {len(BASELINE_SCORING_SEEDS)} baseline seeds planned")
    base_item = ITEMS["baseline_scoring"]
    cap_scoring, cap_refs = cap_items(cap)
    all_base_seeds = tuple(sorted(set(baseline_seeds) | set(SCORING_SEEDS)))
    baseline = cal.arm(base_item, "baseline", all_base_seeds)
    cap_arm = cal.arm(cap_scoring, cap, SCORING_SEEDS)
    denominator = float(np.mean(cap_arm.values(SCORING_SEEDS) - baseline.values(SCORING_SEEDS)))
    if denominator <= 0:
        raise FreezeError(f"{cap} is not worse than the baseline (gap {denominator:+.4f})")
    paired_runs = [
        r
        for item, seeds in ((base_item, all_base_seeds), (cap_scoring, SCORING_SEEDS))
        for seed, r in cal.records(item).items()
        if seed in seeds
    ]
    hashes = sorted({r.task_code_hash for r in paired_runs})
    gpus = sorted({r.gpu for r in paired_runs})
    if len(hashes) != 1 or len(gpus) != 1:
        raise FreezeError(f"reference runs mix task-code hashes {hashes} or GPUs {gpus}")
    builds = sorted({tuple(r.env(name) for name in NUMERICS_ENV) for r in paired_runs})
    if len(builds) != 1:
        raise FreezeError(f"reference runs mix {'/'.join(NUMERICS_ENV)} builds {builds}")
    base_refs = best_dev_summary(cal.done(ITEMS["baseline_refs"]))
    cap_ref_summary = best_dev_summary(cal.done(cap_refs))
    if base_refs["n"] < len(AGENT_REFERENCE_SEEDS) or cap_ref_summary["n"] < len(
        CAP_REFERENCE_SEEDS
    ):
        raise FreezeError(
            f"agent-visible references incomplete: baseline {base_refs['n']}/"
            f"{len(AGENT_REFERENCE_SEEDS)}, {cap} {cap_ref_summary['n']}/{len(CAP_REFERENCE_SEEDS)}"
        )
    references = {"baseline": base_refs, cap: cap_ref_summary}
    soft = SoftScore(k1=k1, k2=k2, margin=rule.margin)
    timing = analysis.get("timing") or {}
    coefficients = est_seconds_pin(analysis, est_seconds)
    text = agent_text(cal, analysis, rule, cap, rerun_sd)
    return {
        "format": FORMAT,
        "frozen_utc": utc_now(),
        "approved_by": approved_by,
        "rule": {
            "id": rule.id,
            "kind": rule.kind,
            "margin": rule.margin,
            "alpha": rule.alpha,
            # ranked final candidates, each tested at alpha / k (amendment 2026-11-16)
            "max_candidates": MAX_CANDIDATES,
            "multiplicity": "bonferroni",
        },
        "scoring_seeds": list(SCORING_SEEDS),
        "baseline_seeds": list(baseline_seeds),
        "baseline": baseline.to_json(),
        "v2": {"cap": cap_arm.to_json(), "s2_denominator": denominator},
        "soft_score": {
            "k1": soft.k1,
            "k2": soft.k2,
            "baseline_params": soft.baseline_params,
            "anchor_params": soft.anchor_params,
        },
        "references": references,
        "accepted_task_code_hashes": [*hashes, *accept_task_hashes],
        "gpu": gpus[0],
        "numerics": dict(zip(NUMERICS_ENV, builds[0], strict=True)),
        "primary": dict(PRIMARY_SCORES),
        "est_seconds_refit": timing.get("fitted"),
        "est_seconds_coefficients": coefficients,
        "est_seconds_source": "refit" if est_seconds == "refit" else "spec.py (provisional)",
        "agent_text": text,
        "noise": {"rerun_sd": rerun_sd, "rerun_sd_source": RERUN_SD_SOURCE},
        "sentinel": {"seeds": list(sentinel_seeds), "max_abs_drift": sentinel_max_drift},
        "bootstrap": {"n_boot": n_boot, "seed": 0},
        "calibration_runs": {"path": str(cal.store.path), "sha256": cal.store.sha256()},
        "analysis": analysis,
    }
