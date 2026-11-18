"""The calibration analysis (DESIGN section 7): baseline noise, A/A pairing and null pass rates,
candidate verdicts under each rule, the V2 cap gap, S_soft's k1, the est_seconds refit and power
tables. `analyze` returns JSON-serializable data; `format_analysis` renders it for the terminal.
Works on partial results: sections whose runs are incomplete are None."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import numpy as np

from nasbench import stats
from nasbench.scoring.calibration import (
    DEFAULT_N_BOOT,
    Calibration,
    best_dev_summary,
    cap_gap,
    provisional_cap,
    utc_now,
)
from nasbench.scoring.plan import (
    BASELINE_SCORING_SEEDS,
    CAPS,
    ITEMS,
    PLAN,
    SCORING_SEEDS,
    V2_MIN_GAP,
    Item,
    cap_items,
)
from nasbench.scoring.runs import RunKey
from nasbench.scoring.timing import Features, Timing, timing_report
from nasbench.stats import FloatArray, Rule

CANDIDATE_RULES = ("paired_t20", "welch20v50")
PAIRED_MIN_RHO = 0.5  # DESIGN section 2: Welch if the pairing correlation is below this
POWER_DELTAS = (-0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.027)
NOMINAL_SDS = (0.011, 0.015, 0.021)  # the review's plausible range of the paired sd
ARCHITECTURES = {  # architecture -> its held-out item on the scoring seeds
    "cand_c": "cand_c",
    "frozen_winner": "frozen_winner",
    "plain_d192": "plain_d192_scoring",
    "plain_d128": "plain_d128_scoring",
    "deep_loop_d256": "deep_loop_d256",
    "deep_cycle_d320": "deep_cycle_d320",
}
VERDICT_SPECS = ("cand_c", "frozen_winner")
SWEEP_SPECS = ("plain_d128", "plain_d192", "plain_d256", "plain_d320", "baseline")


def analyze(cal: Calibration, n_boot: int = DEFAULT_N_BOOT) -> dict[str, Any]:
    base_item = ITEMS["baseline_scoring"]
    base20 = cal.values(base_item, SCORING_SEEDS)
    base50 = cal.values(base_item, BASELINE_SCORING_SEEDS)
    scoring = cal.done(base_item)
    out: dict[str, Any] = {
        "generated_utc": utc_now(),
        "items": item_counts(cal),
        "runs": run_totals(cal),
        "provenance": provenance(cal),
        "baseline": {
            "refs_best_dev": best_dev_summary(cal.done(ITEMS["baseline_refs"])),
            "scoring_heldout": _summary([r.heldout_ce for r in scoring]),
            "scoring_best_dev": _summary([r.value("best_dev_ce") for r in scoring]),
        },
        "cap_refs_best_dev": {cap: best_dev_summary(cal.done(cap_items(cap)[1])) for cap in CAPS},
    }

    aa = cal.values(ITEMS["aa_null"], SCORING_SEEDS)
    aa_pairing: stats.Pairing | None = None
    if aa is not None and base20 is not None:
        aa_pairing = stats.pairing(aa, base20)
        out["aa"] = {
            "pairing": asdict(aa_pairing),
            "verdicts": _verdicts(aa, base20, base50),
            "null_pass_rate": _null_pass_rates(aa, base20, base50, n_boot),
        }

    pairings: dict[str, stats.Pairing] = {}
    out["architectures"] = {}
    for name, key in ARCHITECTURES.items():
        values = cal.values(ITEMS[key], SCORING_SEEDS)
        if values is None or base20 is None:
            continue
        pairings[name] = stats.pairing(values, base20)
        entry: dict[str, Any] = {
            "params": int(cal.plan.reports[name]["params"]),
            "pairing": asdict(pairings[name]),
        }
        if name in VERDICT_SPECS:
            entry["verdicts"] = _verdicts(values, base20, base50)
            entry["two_way_bootstrap"] = _two_way(cal, ITEMS[key], n_boot)
        out["architectures"][name] = entry

    rho: float | None = None
    if pairings:
        rho, ci = stats.pooled_rho(list(pairings.values()))
        out["rule_basis"] = {
            "source": "cross-architecture",
            "rho": rho,
            "ci95": list(ci),
            "ci_note": "approximate and too narrow: the correlations share the baseline runs",
        }
    elif aa_pairing is not None:
        rho = aa_pairing.rho
        out["rule_basis"] = {"source": "A/A", "rho": rho, "ci95": list(aa_pairing.rho_ci95)}
    if rho is not None:
        out["recommended_rule"] = "paired_t20" if rho >= PAIRED_MIN_RHO else "welch20v50"

    out["v2"] = {
        "gaps": {cap: cap_gap(cal, cap) for cap in CAPS},
        "min_gap": V2_MIN_GAP,
        "recommended_cap": provisional_cap(cal),
    }
    out["dev_pair_sd"] = _dev_pair_sd(cal)
    out["k1"] = _k1(cal)
    out["timing"] = _timing(cal)
    out["power"] = _power(aa_pairing, pairings, base50)
    return out


def _summary(values: list[float | None]) -> dict[str, Any]:
    finite = np.array([v for v in values if v is not None], dtype=np.float64)
    if finite.size < 2:
        return {"n": int(finite.size), "mean": None, "sd": None}
    return {"n": int(finite.size), "mean": float(finite.mean()), "sd": float(finite.std(ddof=1))}


def item_counts(cal: Calibration) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for item in PLAN:
        records = cal.records(item).values()
        counts[item.key] = {
            "n": len(item.seeds),
            "done": sum(r.ok for r in records),
            "failed": sum(r.status in ("failed", "timeout") for r in records),
        }
    return counts


def run_totals(cal: Calibration) -> dict[str, int]:
    """Distinct runs (items share some, e.g. the d128 width-sweep seeds)."""
    planned = {k for item in PLAN if not item.conditional for k in cal.plan.keys(item)}
    conditional = {k for item in PLAN if item.conditional for k in cal.plan.keys(item)} - planned
    records = [r for k in planned | conditional if (r := cal.store.get(k)) is not None]
    return {
        "planned": len(planned),
        "conditional": len(conditional),
        "done": sum(r.ok for r in records),
        "failed": sum(r.status in ("failed", "timeout") for r in records),
    }


def provenance(cal: Calibration) -> dict[str, list[str]]:
    records = [r for r in cal.store.records() if r.ok]
    return {
        "task_code_hashes": sorted({r.task_code_hash for r in records}),
        "gpus": sorted({r.gpu for r in records}),
    }


def _verdicts(
    candidate: FloatArray, base20: FloatArray | None, base50: FloatArray | None
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rule_id in CANDIDATE_RULES:
        rule = Rule.from_id(rule_id)
        baseline = base20 if rule.paired else base50
        if baseline is None:
            out[rule_id] = None
            continue
        result = rule.test(candidate, baseline)
        out[rule_id] = {"mean_delta": result.mean_delta, "ucb": result.ucb, "passed": result.passed}
    return out


def _null_pass_rates(
    aa: FloatArray, base20: FloatArray | None, base50: FloatArray | None, n_boot: int
) -> dict[str, Any]:
    """P(pass) at true delta 0 and at the margin, resampling the A/A runs (DESIGN 7.2)."""
    out: dict[str, Any] = {}
    for rule_id in CANDIDATE_RULES:
        rule = Rule.from_id(rule_id)
        baseline = base20 if rule.paired else base50
        if baseline is None:
            continue
        out[rule_id] = {
            "at_0": stats.bootstrap_pass_rate(rule, aa, baseline, 0.0, n_boot),
            "at_margin": stats.bootstrap_pass_rate(rule, aa, baseline, rule.margin, n_boot),
        }
    return out


def _dev_pair_sd(cal: Calibration) -> dict[str, Any] | None:
    """TASK.md's pairing facts (pair_sd / pair_sd_lo / pair_sd_hi): the sd over seeds 1000-1019 of
    same-seed best-dev differences against the baseline, for the A/A null and every measured
    architecture; their median, min and max."""
    base = cal.values(ITEMS["baseline_scoring"], SCORING_SEEDS, "best_dev_ce")
    if base is None:
        return None
    sds: dict[str, float] = {}
    for name, key in {"aa_null": "aa_null", **ARCHITECTURES}.items():
        values = cal.values(ITEMS[key], SCORING_SEEDS, "best_dev_ce")
        if values is not None:
            sds[name] = float(np.std(values - base, ddof=1))
    if not sds:
        return None
    ordered = sorted(sds.values())
    return {
        "by_spec": sds,
        "median": float(np.median(ordered)),
        "min": ordered[0],
        "max": ordered[-1],
    }


def _two_way(cal: Calibration, item: Item, n_boot: int) -> dict[str, Any] | None:
    cand = cal.sums(item, SCORING_SEEDS)
    base = cal.sums(ITEMS["baseline_scoring"], SCORING_SEEDS)
    if cand is None or base is None:
        return None
    boot = stats.two_way_bootstrap(cand[0], base[0], cand[1], paired=True, n_boot=n_boot)
    return {"point": boot.point, "ci95": list(boot.ci95), "ucb": boot.ucb}


def _k1(cal: Calibration) -> dict[str, Any] | None:
    """S_soft's k1 from the held-out CE-vs-ln(params) slope of the plain width sweep."""
    params: list[float] = []
    ce: list[float] = []
    seen: set[RunKey] = set()  # plan items can share runs (width_d128 and plain_d128_scoring)
    for item in PLAN:
        if item.spec in SWEEP_SPECS and item.eval_heldout and not item.init_seed_offset:
            for record in cal.done(item):
                if record.heldout_ce is not None and record.key not in seen:
                    seen.add(record.key)
                    params.append(float(record.params))
                    ce.append(record.heldout_ce)
    if len(params) < 3 or len(set(params)) < 2:
        return None
    slope, se = stats.loglinear_slope(params, ce)
    return {
        "points": len(params),
        "slope_nats_per_efold": slope,
        "slope_se": se,
        "implied_k1": stats.implied_k1(slope) if slope > 0 else None,
    }


def _timing(cal: Calibration) -> dict[str, Any] | None:
    rows: list[Timing] = []
    seen: set[RunKey] = set()
    for item in PLAN:
        features = Features.of(cal.plan.specs[item.spec])
        for record in cal.done(item):
            t = (record.result or {}).get("timings") or {}
            if record.key in seen:
                continue
            seen.add(record.key)
            if record.value("steps_done") == record.key.stop_at and t.get("total_s"):
                rows.append(
                    Timing(
                        name=item.spec,
                        features=features,
                        setup_s=float(t["setup_s"]),
                        compile_s=float(t["compile_s"]),
                        total_s=float(t["total_s"]),
                        steps=record.key.stop_at,
                    )
                )
    if len({r.name for r in rows}) < 4:
        return None
    return timing_report(rows)


def _power(
    aa: stats.Pairing | None, pairings: dict[str, stats.Pairing], base50: FloatArray | None
) -> dict[str, Any]:
    """P(pass) by true delta: paired at each measured paired sd, Welch at each arm sd."""
    sds = {f"nominal {sd}": sd for sd in NOMINAL_SDS}
    if aa is not None:
        sds["A/A"] = aa.sd_diff
    sds.update({name: p.sd_diff for name, p in pairings.items()})
    out: dict[str, Any] = {"deltas": list(POWER_DELTAS)}
    out["paired_t20"] = stats.power_table(Rule.from_id("paired_t20"), POWER_DELTAS, sds)
    if base50 is not None:
        arms = {f"nominal {sd}": sd for sd in NOMINAL_SDS[:2]}
        arms.update({name: p.sd_candidate for name, p in pairings.items()})
        welch = Rule.from_id("welch20v50")
        out["welch20v50"] = stats.power_table(welch, POWER_DELTAS, arms, float(base50.std(ddof=1)))
    return out


# ---------------------------------------------------------------------------------------------
# Text rendering


def _f(x: Any, fmt: str = "+.4f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def _verdict_text(verdicts: dict[str, Any] | None) -> str:
    parts: list[str] = []
    for rule_id in CANDIDATE_RULES:
        v = (verdicts or {}).get(rule_id)
        if v is None:
            parts.append(f"{rule_id} n/a")
        else:
            word = "PASS" if v["passed"] else "FAIL"
            parts.append(f"{rule_id} {word} (mean {_f(v['mean_delta'])}, UCB {_f(v['ucb'])})")
    return " | ".join(parts)


def format_analysis(a: dict[str, Any]) -> str:
    lines = [f"== nasbench calibration analysis ({a['generated_utc']}) =="]
    t = a["runs"]
    lines.append(
        f"runs: {t['done']} done, {t['failed']} failed, of {t['planned']} distinct planned runs "
        f"(+ {t['conditional']} if the V2 cap moves to d128)"
    )
    counts = a["items"]
    incomplete = [
        f"{k} {c['done']}/{c['n']}"
        for k, c in counts.items()
        if c["done"] < c["n"] and not ITEMS[k].conditional
    ]
    if incomplete:
        lines.append("  incomplete: " + ", ".join(incomplete))
    prov = a["provenance"]
    lines.append(f"  task code {prov['task_code_hashes']}  gpus {prov['gpus']}")

    b = a["baseline"]
    refs, held, dev = b["refs_best_dev"], b["scoring_heldout"], b["scoring_best_dev"]
    lines.append("Baseline (27,144,960 params)")
    lines.append(
        f"  agent refs seeds 0-49:   n={refs['n']:2d} best dev mean {_f(refs['mean'], '.4f')} "
        f"sd {_f(refs['sd'], '.4f')}   (TASK.md base_mean / base_sd)"
    )
    lines.append(
        f"  scoring seeds 1000-1049: n={held['n']:2d} held-out mean {_f(held['mean'], '.4f')} "
        f"sd {_f(held['sd'], '.4f')}; best dev mean {_f(dev['mean'], '.4f')} "
        f"sd {_f(dev['sd'], '.4f')}"
    )
    for cap, ref in a["cap_refs_best_dev"].items():
        if ref["n"]:
            lines.append(
                f"  {cap} refs seeds 0-9: n={ref['n']} best dev mean {_f(ref['mean'], '.4f')} "
                f"sd {_f(ref['sd'], '.4f')}"
            )

    if "aa" in a:
        aa = a["aa"]
        p = aa["pairing"]
        lo, hi = p["rho_ci95"]
        lines.append(f"A/A null (baseline, init offset 5000, seeds 1000-1019, n={p['n']})")
        lines.append(
            f"  pairing rho {p['rho']:+.3f} [{lo:+.2f}, {hi:+.2f}]; sd(d) {p['sd_diff']:.4f}; "
            f"mean d {p['mean_diff']:+.4f}"
        )
        lines.append("  verdict: " + _verdict_text(aa["verdicts"]))
        for rule_id, rates in aa["null_pass_rate"].items():
            lines.append(
                f"  {rule_id}: resampled P(pass | delta=0) {rates['at_0']:.3f}, "
                f"P(pass | delta=+margin) {rates['at_margin']:.3f}"
            )
    else:
        lines.append("A/A null: incomplete")

    archs = a["architectures"]
    if archs:
        lines.append("Pairing with the baseline (held-out, seeds 1000-1019)")
        lines.append("  spec              params      rho     sd(d)   mean d")
        for name, entry in archs.items():
            p = entry["pairing"]
            lines.append(
                f"  {name:16s} {entry['params']:>11,} {p['rho']:+.3f}  {p['sd_diff']:.4f}  "
                f"{p['mean_diff']:+.4f}"
            )
    basis = a.get("rule_basis")
    if basis is not None:
        lines.append(
            f"  rho for the rule ({basis['source']}): {basis['rho']:+.3f} "
            f"[{basis['ci95'][0]:+.2f}, {basis['ci95'][1]:+.2f}"
            f"{', approx.' if basis.get('ci_note') else ''}] -> recommended "
            f"{a['recommended_rule']} (paired iff rho >= {PAIRED_MIN_RHO})"
        )
    for name in VERDICT_SPECS:
        entry = archs.get(name)
        if entry is None:
            lines.append(f"{name}: incomplete")
            continue
        lines.append(f"{name}: " + _verdict_text(entry["verdicts"]))
        boot = entry.get("two_way_bootstrap")
        if boot is not None:
            lines.append(
                f"  seed x conversation bootstrap: {boot['point']:+.4f} "
                f"[{boot['ci95'][0]:+.4f}, {boot['ci95'][1]:+.4f}], "
                f"one-sided UCB {boot['ucb']:+.4f}"
            )

    v2 = a["v2"]
    for cap, gap in v2["gaps"].items():
        if gap is not None:
            lines.append(
                f"V2 {cap} - baseline gap {gap['gap']:+.4f} [{gap['ci95'][0]:+.4f}, "
                f"{gap['ci95'][1]:+.4f}] (n={gap['n']}, paired)"
            )
    lines.append(f"  V2 cap: {v2['recommended_cap'] or 'n/a'} (needs gap >= {v2['min_gap']})")

    pair = a.get("dev_pair_sd")
    if pair is not None:
        lines.append(
            f"Same-seed best-dev difference sd vs baseline (seeds 1000-1019): median "
            f"{pair['median']:.4f}, min {pair['min']:.4f}, max {pair['max']:.4f} over "
            f"{', '.join(sorted(pair['by_spec']))}   (TASK.md pair_sd / pair_sd_lo / pair_sd_hi)"
        )

    k1 = a["k1"]
    if k1 is not None:
        lines.append(
            f"S_soft k1: plain-width slope {k1['slope_nats_per_efold']:.3f} +- "
            f"{k1['slope_se']:.3f} nats per e-fold of params ({k1['points']} runs) -> implied "
            f"k1 {_f(k1['implied_k1'], '.2f')} (design default 3)"
        )
    timing = a["timing"]
    if timing is not None:
        lines.append(
            f"est_seconds refit: max |error| {timing['max_rel_err_current']:.1%} with the current "
            f"coefficients, {timing['max_rel_err_refit']:.1%} refit"
        )
        for row in timing["specs"]:
            lines.append(
                f"  {row['spec']:16s} n={row['n']:2d} measured {row['measured_s']:7.1f}s  "
                f"current {row['est_current_s']:7.1f}s  refit {row['est_refit_s']:7.1f}s"
            )
        fitted = ", ".join(f"{k}={v:.4g}" for k, v in timing["fitted"].items())
        lines.append(f"  refit: {fitted}")

    power = a["power"]
    header = "  ".join(f"{d:+.3f}" for d in power["deltas"])
    for rule_id in ("paired_t20", "welch20v50"):
        if rule_id in power:
            lines.append(f"Power {rule_id}: P(pass) by true delta (margin 0.01)")
            lines.append(f"  {'sd':24s} {header}")
            for row in power[rule_id]:
                label = f"{row['label']} ({row['sd']:.4f})"
                probs = "  ".join(f"{p:6.3f}" for p in row["p_pass"])
                lines.append(f"  {label:24s} {probs}")
    return "\n".join(lines)
