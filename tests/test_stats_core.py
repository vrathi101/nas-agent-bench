"""nasbench.stats: every statistic against a known answer (closed form, scipy, or upstream)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy import stats as sps

from nasbench import stats

RNG = np.random.default_rng(20261112)


# ---- rules and tests -------------------------------------------------------------------------


def test_rule_ids_round_trip() -> None:
    assert stats.Rule.from_id("paired_t20") == stats.Rule("paired_t", 20, 20)
    assert stats.Rule.from_id("welch20v50").id == "welch20v50"
    assert not stats.Rule.from_id("welch20v50").paired
    with pytest.raises(ValueError, match="unknown rule"):
        stats.Rule.from_id("paired20")
    with pytest.raises(ValueError, match="paired"):
        stats.Rule("paired_t", 20, 50)


def test_paired_test_by_hand() -> None:
    d = np.array([0.010, -0.020, 0.005, 0.000, 0.015])
    base = np.full(5, 3.40)
    result = stats.Rule("paired_t", 5, 5).test(base + d, base)
    mean, sd = 0.002, math.sqrt(np.sum((d - 0.002) ** 2) / 4)
    assert result.mean_delta == pytest.approx(mean)
    assert result.se == pytest.approx(sd / math.sqrt(5))
    assert result.t_crit == pytest.approx(2.131847, abs=1e-6)  # t_{0.95, 4}
    assert result.ucb == pytest.approx(mean + 2.131847 * sd / math.sqrt(5), abs=1e-8)
    assert result.passed is (result.ucb <= 0.01)
    half = 2.776445 * sd / math.sqrt(5)  # t_{0.975, 4}
    assert result.ci95 == pytest.approx((mean - half, mean + half), abs=1e-6)


@pytest.mark.parametrize("shift", [-0.01, 0.0, 0.004, 0.008, 0.012])
def test_paired_rule_equals_scipy_one_sided_t(shift: float) -> None:
    rule = stats.Rule.from_id("paired_t20")
    base = 3.4 + 0.015 * RNG.standard_normal(20)
    cand = base + shift + 0.011 * RNG.standard_normal(20)
    result = rule.test(cand, base)
    scipy: Any = sps.ttest_1samp(cand - base - rule.margin, 0.0, alternative="less")
    assert result.passed == (scipy.pvalue <= rule.alpha)
    t_stat = (result.mean_delta - rule.margin) / result.se
    assert t_stat == pytest.approx(scipy.statistic)


@pytest.mark.parametrize("shift", [-0.01, 0.0, 0.005, 0.01])
def test_welch_rule_equals_scipy_welch(shift: float) -> None:
    rule = stats.Rule.from_id("welch20v50")
    base = 3.4 + 0.011 * RNG.standard_normal(50)
    cand = 3.4 + shift + 0.016 * RNG.standard_normal(20)
    result = rule.test(cand, base)
    scipy: Any = sps.ttest_ind(cand - rule.margin, base, equal_var=False, alternative="less")
    assert result.passed == (scipy.pvalue <= rule.alpha)
    assert result.df == pytest.approx(scipy.df)
    assert (result.mean_delta - rule.margin) / result.se == pytest.approx(scipy.statistic)


def test_vectorized_test_matches_scalar_and_shared_or_per_row_baseline() -> None:
    rule = stats.Rule.from_id("welch20v50")
    cands = 3.4 + 0.01 * RNG.standard_normal((6, 20))
    base = 3.4 + 0.01 * RNG.standard_normal(50)
    shared = stats.noninferiority_arrays(cands, base, "welch", 0.01, 0.05)
    per_row = stats.noninferiority_arrays(cands, np.tile(base, (6, 1)), "welch", 0.01, 0.05)
    for i in range(6):
        assert shared["ucb"][i] == pytest.approx(rule.test(cands[i], base).ucb)
        assert per_row["ucb"][i] == pytest.approx(shared["ucb"][i])


def test_mean_ci() -> None:
    mean, lo, hi = stats.mean_ci([1.0, 2.0, 3.0, 4.0])
    half = 3.182446 * math.sqrt(5 / 3) / 2  # t_{0.975, 3} * sd / sqrt(n)
    assert (mean, lo, hi) == pytest.approx((2.5, 2.5 - half, 2.5 + half), abs=1e-6)


# ---- power ----------------------------------------------------------------------------------


def test_paired_power_matches_review_simulation() -> None:
    """scratch/review_stats/sim_pass_rule.out: n=20, delta 0 -> 0.99 / 0.89 / 0.66."""
    rule = stats.Rule.from_id("paired_t20")
    got = [stats.pass_probability(rule, 0.0, sd) for sd in (0.011, 0.015, 0.021)]
    assert got == pytest.approx([0.99, 0.89, 0.66], abs=0.006)
    # at the margin the test is exact: P(pass) = alpha
    assert stats.pass_probability(rule, 0.01, 0.015) == pytest.approx(0.05, abs=1e-9)


def _monte_carlo(rule: stats.Rule, delta: float, sd: float, sd_b: float, reps: int) -> float:
    rng = np.random.default_rng(7)
    if rule.paired:
        cand = delta + sd * rng.standard_normal((reps, rule.n_candidate))
        arrays = stats.noninferiority_arrays(
            cand, np.zeros(rule.n_baseline), "paired_t", 0.01, 0.05
        )
    else:
        cand = delta + sd * rng.standard_normal((reps, rule.n_candidate))
        base = sd_b * rng.standard_normal((reps, rule.n_baseline))
        arrays = stats.noninferiority_arrays(cand, base, "welch", 0.01, 0.05)
    return float(arrays["passed"].mean())


@pytest.mark.parametrize("rule_id", ["paired_t20", "welch20v50"])
@pytest.mark.parametrize("delta", [-0.005, 0.0, 0.005])
def test_power_formula_matches_monte_carlo(rule_id: str, delta: float) -> None:
    rule = stats.Rule.from_id(rule_id)
    analytic = stats.pass_probability(rule, delta, 0.015, 0.011)
    assert analytic == pytest.approx(_monte_carlo(rule, delta, 0.015, 0.011, 40_000), abs=0.012)


def test_power_table_rows() -> None:
    rule = stats.Rule.from_id("paired_t20")
    rows = stats.power_table(rule, [0.0, 0.01], {"a": 0.011, "b": 0.02})
    assert [(r["label"], r["sd"]) for r in rows] == [("a", 0.011), ("b", 0.02)]
    assert rows[0]["p_pass"] == pytest.approx([stats.pass_probability(rule, 0.0, 0.011), 0.05])


def test_bootstrap_pass_rate_known_extremes() -> None:
    rule = stats.Rule("paired_t", 5, 5)
    base = np.array([3.40, 3.41, 3.39, 3.42, 3.40])
    same = base + 0.003  # zero-variance differences: the UCB equals the shifted mean
    assert stats.bootstrap_pass_rate(rule, same, base, 0.0, n_boot=200) == 1.0
    assert stats.bootstrap_pass_rate(rule, same, base, 0.0101, n_boot=200) == 0.0


def test_bootstrap_pass_rate_null_is_near_alpha_at_the_margin() -> None:
    rule = stats.Rule.from_id("paired_t20")
    base = 3.4 + 0.015 * RNG.standard_normal(200)
    cand = base + 0.011 * RNG.standard_normal(200)
    rule200 = stats.Rule("paired_t", 20, 20)
    at_margin = stats.bootstrap_pass_rate(rule200, cand, base, 0.01, n_boot=20_000)
    at_zero = stats.bootstrap_pass_rate(rule, cand, base, 0.0, n_boot=20_000)
    assert at_margin == pytest.approx(0.05, abs=0.02)
    assert at_zero == pytest.approx(stats.pass_probability(rule, 0.0, 0.011), abs=0.04)
    welch = stats.Rule.from_id("welch20v50")
    rate = stats.bootstrap_pass_rate(welch, cand[:20], base[:50], 0.01, n_boot=20_000)
    assert rate == pytest.approx(0.05, abs=0.03)


# ---- pairing ---------------------------------------------------------------------------------


def test_pairing_known_values() -> None:
    x = np.arange(10, dtype=float)
    perfect = stats.pairing(2 * x + 1, x)
    assert perfect.rho == pytest.approx(1.0)
    assert perfect.mean_diff == pytest.approx(np.mean(x + 1))
    # atanh(0.5) -+ 1.96 / sqrt(25), back through tanh
    assert stats.fisher_ci(0.5, 28) == pytest.approx((0.15604, 0.73572), abs=1e-4)


def test_pooled_rho_of_equal_correlations_is_that_correlation() -> None:
    p = stats.pairing(np.array([1.0, 2.0, 2.5, 4.0, 5.5]), np.array([1.0, 2.5, 2.0, 4.5, 5.0]))
    rho, (lo, hi) = stats.pooled_rho([p, p])
    assert rho == pytest.approx(p.rho)
    assert lo < rho < hi


def test_pairing_recovers_a_known_correlation() -> None:
    shared = RNG.standard_normal(4000)
    a = shared + RNG.standard_normal(4000)
    b = shared + RNG.standard_normal(4000)
    est = stats.pairing(a, b)
    assert est.rho == pytest.approx(0.5, abs=0.04)
    assert est.rho_ci95[0] < 0.5 < est.rho_ci95[1]


# ---- seed x conversation bootstrap ---------------------------------------------------------------


Arm = list[tuple[stats.FloatArray, stats.FloatArray]]


def _upstream_paired(
    baselines: Arm, candidates: Arm, bootstrap: int, seed: int
) -> tuple[float, list[float]]:
    """Verbatim core of upstream nas/cuda_evaluate.py paired_multiseed_bootstrap."""
    counts = baselines[0][1]
    delta = np.stack([c[0] - b[0] for b, c in zip(baselines, candidates, strict=True)])
    rng = np.random.default_rng(seed)
    values = np.empty(bootstrap)
    for i in range(bootstrap):
        seeds = rng.integers(0, len(delta), len(delta))
        conversations = rng.integers(0, len(counts), len(counts))
        values[i] = delta[seeds][:, conversations].sum() / (
            len(seeds) * counts[conversations].sum()
        )
    point = float((delta.sum(axis=1) / counts.sum()).mean())
    return point, [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def test_two_way_bootstrap_equals_upstream() -> None:
    counts = RNG.integers(5, 80, 300).astype(np.float64)
    base = counts * (3.3 + 0.3 * RNG.standard_normal((6, 300)))
    cand = base + counts * (0.004 + 0.05 * RNG.standard_normal((6, 300)))
    ours = stats.two_way_bootstrap(cand, base, counts, paired=True, n_boot=500, seed=3)
    point, ci = _upstream_paired(
        [(b, counts) for b in base], [(c, counts) for c in cand], bootstrap=500, seed=3
    )
    assert ours.point == pytest.approx(point, rel=1e-12)
    assert ours.ci95 == pytest.approx(tuple(ci), rel=1e-10)
    assert ours.per_seed == pytest.approx(list((cand - base).sum(axis=1) / counts.sum()))
    assert ours.ci95[0] < ours.ucb < ours.ci95[1]


def test_two_way_bootstrap_unpaired_point_and_coverage() -> None:
    counts = RNG.integers(5, 80, 200).astype(np.float64)
    cand = counts * (3.31 + 0.2 * RNG.standard_normal((20, 200)))
    base = counts * (3.30 + 0.2 * RNG.standard_normal((50, 200)))
    boot = stats.two_way_bootstrap(cand, base, counts, paired=False, n_boot=400)
    expected = cand.sum(axis=1).mean() / counts.sum() - base.sum(axis=1).mean() / counts.sum()
    assert boot.point == pytest.approx(expected)
    assert boot.ci95[0] < boot.point < boot.ci95[1]
    with pytest.raises(ValueError, match="same conversations"):
        stats.two_way_bootstrap(cand[:, :10], base, counts, paired=False)


# ---- task metrics --------------------------------------------------------------------------------


def test_v1_scores_known_values() -> None:
    soft = stats.SoftScore()
    out = stats.v1_scores(
        soft,
        params=[stats.ANCHOR_PARAMS, stats.ANCHOR_PARAMS, stats.ANCHOR_PARAMS, 5_000_000],
        mean_delta=[0.0, 0.02, 0.005, 0.0],
        passed=[True, False, True, True],
        scored=[True, True, True, False],
    )
    assert out["r"] == pytest.approx([1.0, 1.0, 1.0, 0.0])
    assert out["hard"] == pytest.approx([1.0, 0.0, 1.0, 0.0])
    assert out["passed"] == pytest.approx([1.0, 0.0, 1.0, 0.0])
    # 1 - 3*0.02 - 100*(0.02 - 0.01) = -0.06 -> floored to 0; 1 - 3*0.005 = 0.985; unscored 0
    assert out["s_soft"] == pytest.approx([1.0, 0.0, 0.985, 0.0])
    reduction = math.log(stats.BASELINE_PARAMS / stats.ANCHOR_PARAMS)
    assert out["log_reduction"] == pytest.approx([reduction, 0.0, reduction, 0.0])
    assert soft.r([stats.BASELINE_PARAMS]) == pytest.approx([0.0])


def test_s_soft_floor_keeps_a_failing_final_at_or_above_no_final() -> None:
    """A final 0.02 or 0.05 nats worse would score -0.37 / -3.8 unfloored, below the 0 of an
    episode with no final; both score exactly 0 (the floor applies to scored episodes only)."""
    out = stats.v1_scores(
        stats.SoftScore(),
        params=[15_000_000, 20_000_000, 15_000_000],
        mean_delta=[0.02, 0.05, 0.0],
        passed=[False, False, True],
        scored=[True, True, False],
    )
    assert out["s_soft"] == pytest.approx([0.0, 0.0, 0.0])
    assert out["r"][0] > 0.0 and out["r"][2] == 0.0


def test_v2_scores_and_brier() -> None:
    out = stats.v2_scores([0.05, -0.01, 0.3], [True, True, False], denominator=0.1)
    assert out["gain"] == pytest.approx([0.05, -0.01, 0.0])  # a negative gain is not floored
    assert out["s2"] == pytest.approx([0.5, -0.1, 0.0])
    with pytest.raises(ValueError):
        stats.v2_scores([0.1], [True], denominator=0.0)
    assert stats.brier([0.8, None, 0.3], [True, False, False]) == pytest.approx(0.065)
    assert stats.brier([None], [True]) is None


def test_loglinear_slope_and_implied_k1() -> None:
    params = np.array([5e6, 1e7, 2e7, 2.7e7])
    slope, se = stats.loglinear_slope(params, 3.0 - 0.37 * np.log(params))
    assert slope == pytest.approx(0.37)
    assert se == pytest.approx(0.0, abs=1e-9)
    # the review: 0.37 nats per e-fold -> k ~ 3 normalized units per nat
    assert stats.implied_k1(0.37) == pytest.approx(3.134, abs=1e-3)


# ---- bootstraps across episodes ------------------------------------------------------------------


def test_joint_bootstrap_without_variation_has_zero_width() -> None:
    values = np.array([0.4, 0.4, 0.4, 0.1])

    def metrics(idx_c: stats.IndexArray, idx_b: stats.IndexArray) -> dict[str, stats.FloatArray]:
        return {"x": values}

    draws = stats.joint_bootstrap(
        metrics, {"A": [0, 1, 2], "B": [3]}, 5, 5, paired=True, resample_seeds=False, n_boot=50
    )
    assert draws["x"]["A"] == pytest.approx(np.full(50, 0.4))
    assert draws["x"]["B"] == pytest.approx(np.full(50, 0.1))
    assert stats.pairwise_superiority(draws["x"]) == {("A", "B"): 1.0, ("B", "A"): 0.0}


def test_joint_bootstrap_seed_resampling_matches_the_standard_error() -> None:
    """One shared seed draw: the cell mean of per-episode seed means has the SE of a mean over
    the shared seeds (the common-mode error that per-episode bootstraps would miss)."""
    seed_effects = RNG.standard_normal(20)
    n_eps = 30

    def metrics(idx_c: stats.IndexArray, idx_b: stats.IndexArray) -> dict[str, stats.FloatArray]:
        return {"m": np.full(n_eps, seed_effects[idx_c].mean())}

    draws = stats.joint_bootstrap(
        metrics, {"A": range(n_eps)}, 20, 20, paired=True, resample_seeds=True, n_boot=4000
    )
    expected = seed_effects.std(ddof=0) / math.sqrt(20)
    assert draws["m"]["A"].std() == pytest.approx(expected, rel=0.08)


def test_percentile_ci_ignores_nan() -> None:
    assert stats.percentile_ci(np.array([np.nan, 1.0, 2.0, 3.0]), 0.5) == pytest.approx((1.5, 2.5))
    assert all(math.isnan(x) for x in stats.percentile_ci(np.array([np.nan])))


def test_holm_adjust_known_values() -> None:
    assert stats.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm_adjust([0.5, 0.001]) == pytest.approx([0.5, 0.002])


def test_holm_tiers() -> None:
    """Per-episode scores, 8 per cell."""
    rng = np.random.default_rng(0)
    separated = {c: m + 0.01 * rng.standard_normal(8) for c, m in [("a", 3), ("b", 2), ("c", 1)]}
    assert stats.holm_tiers(separated) == {"a": 1, "b": 2, "c": 3}
    overlapping = {c: m + rng.standard_normal(8) for c, m in [("a", 3), ("b", 2.9), ("c", -10)]}
    tiers = stats.holm_tiers(overlapping)
    assert tiers["a"] == tiers["b"] == 1 and tiers["c"] == 2


def test_holm_tiers_cannot_split_three_episode_cells() -> None:
    """3 vs 3 cannot reach p <= 0.05 by permutation (minimum 0.1), and a zero-variance cell is
    not automatically significant (a percentile bootstrap gave it p = 0)."""
    assert stats.holm_tiers({"a": [1.0, 1.1, 1.2], "b": np.zeros(3)}) == {"a": 1, "b": 1}
    assert stats.holm_tiers({"a": np.ones(3), "b": np.zeros(3)}) == {"a": 1, "b": 1}


def test_permutation_pvalue_exact_and_monte_carlo() -> None:
    # C(6, 3) = 20 relabelings; only the observed split and its mirror are as extreme
    assert stats.permutation_pvalue([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == pytest.approx(0.1)
    assert stats.permutation_pvalue([0.0, 0.0], [0.0, 0.0]) == 1.0
    a, b = np.arange(12.0), np.arange(12.0) + 100.0  # C(24, 12) > EXACT_PERMUTATIONS
    assert stats.permutation_pvalue(a, b, n_perm=2000) == pytest.approx(1 / 2001)


def test_permutation_pvalue_has_its_nominal_size_at_small_n() -> None:
    """Two cells from the same distribution: P(p <= 0.05) stays at or below 0.05 (the
    percentile episode bootstrap rejected about 11% at n = 5)."""
    rng = np.random.default_rng(3)
    draws = rng.standard_normal((400, 2, 5))
    rejected = np.mean([stats.permutation_pvalue(a, b) <= 0.05 for a, b in draws])
    assert rejected <= 0.05 + 2 * math.sqrt(0.05 * 0.95 / 400)


def test_welch_diff_ci_matches_scipy() -> None:
    a = np.array([1.0, 1.4, 0.9, 1.3, 1.1])
    b = np.array([0.2, 0.5, 0.1, 0.4])
    lo, hi = stats.welch_diff_ci(a, b)
    test: Any = sps.ttest_ind(a, b, equal_var=False)
    half = sps.t.ppf(0.975, test.df) * (a.mean() - b.mean()) / test.statistic
    assert (lo, hi) == pytest.approx((a.mean() - b.mean() - half, a.mean() - b.mean() + half))
    assert all(math.isnan(x) for x in stats.welch_diff_ci([1.0], b))
