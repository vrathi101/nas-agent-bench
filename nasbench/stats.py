"""Statistics for nasbench calibration, scoring and reporting (DESIGN sections 2, 7 and 10).

Conventions: a *delta* is candidate minus reference held-out CE in nats, so a negative delta is
an improvement. Non-inferiority PASSES when the one-sided (1 - alpha) upper confidence bound of
the mean delta is at most `margin`. CE arrays are aligned by training seed; per-conversation
arrays are `sums[seed, conversation]` (CE summed over answer tokens) with shared `counts`.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats as sps

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]
RuleKind = Literal["paired_t", "welch"]

BASELINE_PARAMS = 27_144_960
ANCHOR_PARAMS = 11_458_944  # r = 1 at this size: "C-size", not a verified result

_RULE_ID = re.compile(r"^(?:paired_t(?P<n>\d+)|welch(?P<nc>\d+)v(?P<nb>\d+))$")


def _floats(values: ArrayLike) -> FloatArray:
    return np.asarray(values, dtype=np.float64)


# ---------------------------------------------------------------------------------------------
# Non-inferiority tests


@dataclass(frozen=True)
class Rule:
    """A pre-registered pass rule. `id` matches harbor_tasks/_shared/rules/<id>.md."""

    kind: RuleKind
    n_candidate: int
    n_baseline: int
    margin: float = 0.01
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.n_candidate < 2 or self.n_baseline < 2:
            raise ValueError("a rule needs at least 2 seeds per arm")
        if self.kind == "paired_t" and self.n_candidate != self.n_baseline:
            raise ValueError("a paired rule has one baseline run per candidate seed")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")

    @property
    def id(self) -> str:
        if self.kind == "paired_t":
            return f"paired_t{self.n_candidate}"
        return f"welch{self.n_candidate}v{self.n_baseline}"

    @property
    def paired(self) -> bool:
        return self.kind == "paired_t"

    @classmethod
    def from_id(cls, rule_id: str, margin: float = 0.01, alpha: float = 0.05) -> Rule:
        match = _RULE_ID.match(rule_id)
        if match is None:
            raise ValueError(f"unknown rule id {rule_id!r} (paired_t<N> or welch<N>v<M>)")
        if match["n"] is not None:
            n = int(match["n"])
            return cls("paired_t", n, n, margin, alpha)
        return cls("welch", int(match["nc"]), int(match["nb"]), margin, alpha)

    def test(
        self, candidate: ArrayLike, baseline: ArrayLike, *, alpha: float | None = None
    ) -> NonInferiority:
        """Apply the rule to one candidate. Paired: arrays aligned by seed. `alpha` overrides
        the rule's one-sided level (a ranked candidate's Bonferroni share, `bonferroni_alpha`)."""
        level = self.alpha if alpha is None else alpha
        if not 0 < level < 1:
            raise ValueError("alpha must be in (0, 1)")
        cand, base = _floats(candidate), _floats(baseline)
        if cand.shape != (self.n_candidate,) or base.shape != (self.n_baseline,):
            raise ValueError(
                f"{self.id} needs {self.n_candidate} candidate and {self.n_baseline} baseline "
                f"values, got {cand.size} and {base.size}"
            )
        arrays = noninferiority_arrays(cand[None, :], base, self.kind, self.margin, level)
        mean, se, df = (float(arrays[k][0]) for k in ("mean_delta", "se", "df"))
        half = float(sps.t.ppf(0.975, df)) * se
        return NonInferiority(
            rule_id=self.id,
            mean_delta=mean,
            se=se,
            df=df,
            t_crit=float(arrays["t_crit"][0]),
            ucb=float(arrays["ucb"][0]),
            ci95=(mean - half, mean + half),
            margin=self.margin,
            passed=bool(arrays["passed"][0]),
            alpha=level,
        )


def bonferroni_alpha(alpha: float, k: int) -> float:
    """The one-sided level of each of k candidates tested together, so that the chance of
    passing any truly worse one stays at most `alpha` (Bonferroni: alpha / k). k = 1 is the
    rule's own level."""
    if k < 1:
        raise ValueError("need at least one candidate")
    return alpha / k


@dataclass(frozen=True)
class NonInferiority:
    rule_id: str
    mean_delta: float
    se: float
    df: float
    t_crit: float  # one-sided (1 - alpha) Student-t quantile
    ucb: float  # mean_delta + t_crit * se
    ci95: tuple[float, float]  # two-sided 95% t interval of the mean delta
    margin: float
    passed: bool
    alpha: float = 0.05  # the one-sided level tested (the rule's, or a candidate's share)


def mean_ci(values: ArrayLike, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lower, upper): the two-sided Student-t interval of a mean."""
    array = _floats(values)
    if array.size < 2:
        raise ValueError("need >= 2 values")
    mean = float(array.mean())
    half = float(sps.t.ppf(0.5 + level / 2, array.size - 1)) * float(array.std(ddof=1))
    half /= math.sqrt(array.size)
    return mean, mean - half, mean + half


def welch_df(var_a: ArrayLike, n_a: int, var_b: ArrayLike, n_b: int) -> FloatArray:
    """Welch-Satterthwaite degrees of freedom (n_a + n_b - 2 where both variances are 0)."""
    va, vb = _floats(var_a) / n_a, _floats(var_b) / n_b
    denominator = va**2 / (n_a - 1) + vb**2 / (n_b - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        df = (va + vb) ** 2 / denominator
    return np.where(denominator > 0, df, float(n_a + n_b - 2))


def noninferiority_arrays(
    candidate: FloatArray,
    baseline: FloatArray,
    kind: RuleKind,
    margin: float,
    alpha: float | ArrayLike,
) -> dict[str, FloatArray]:
    """The rule for many candidates at once: candidate [E, n_c] against a baseline [n_b] shared
    by all rows, or one baseline per row [E, n_b]. Paired rules need n_b == n_c, aligned by seed.
    `alpha` is one level for every row or one per row [E] (ranked candidates: alpha / k).

    Returns arrays of length E: mean_delta, se, df, t_crit, ucb, passed (0/1).
    """
    n_c, n_b = candidate.shape[1], baseline.shape[-1]
    if kind == "paired_t":
        if n_b != n_c:
            raise ValueError("paired: the baseline needs one value per candidate seed")
        delta = candidate - baseline
        mean = delta.mean(axis=1)
        se = delta.std(axis=1, ddof=1) / math.sqrt(n_c)
        df = np.full(mean.shape, float(n_c - 1))
    else:
        var_c = candidate.var(axis=1, ddof=1)
        var_b = baseline.var(axis=-1, ddof=1)
        mean = candidate.mean(axis=1) - baseline.mean(axis=-1)
        se = np.sqrt(var_c / n_c + var_b / n_b)
        df = welch_df(var_c, n_c, var_b, n_b)
    t_crit = _floats(sps.t.ppf(1 - _floats(alpha), df))
    ucb = mean + t_crit * se
    return {
        "mean_delta": mean,
        "se": se,
        "df": df,
        "t_crit": t_crit,
        "ucb": ucb,
        "passed": (ucb <= margin).astype(np.float64),
    }


def pass_probability(
    rule: Rule,
    delta: float,
    sd: float,
    sd_baseline: float | None = None,
    *,
    alpha: float | None = None,
) -> float:
    """P(pass | true mean delta) from the noncentral t, at the rule's level or `alpha` (a ranked
    candidate's Bonferroni share).

    Paired: `sd` is the sd of paired differences (exact for normal differences). Welch: `sd` and
    `sd_baseline` are the per-arm sds; df is Welch-Satterthwaite at the true sds (approximate).
    """
    if rule.paired:
        se = sd / math.sqrt(rule.n_candidate)
        df = float(rule.n_candidate - 1)
    else:
        if sd_baseline is None:
            raise ValueError("a Welch rule needs sd_baseline")
        se = math.sqrt(sd**2 / rule.n_candidate + sd_baseline**2 / rule.n_baseline)
        df = float(welch_df(_floats(sd**2), rule.n_candidate, sd_baseline**2, rule.n_baseline))
    t_crit = float(sps.t.ppf(1 - (rule.alpha if alpha is None else alpha), df))
    return float(sps.nct.cdf(-t_crit, df, (delta - rule.margin) / se))


def power_table(
    rule: Rule,
    deltas: Sequence[float],
    sds: Mapping[str, float],
    sd_baseline: float | None = None,
) -> list[dict[str, Any]]:
    """One row per labelled sd: {label, sd, sd_baseline, p_pass: [P(pass) per delta]}. For a
    Welch rule `sds` are candidate-arm sds and `sd_baseline` the baseline arm's."""
    return [
        {
            "label": label,
            "sd": sd,
            "sd_baseline": sd_baseline,
            "p_pass": [pass_probability(rule, d, sd, sd_baseline) for d in deltas],
        }
        for label, sd in sds.items()
    ]


def bootstrap_pass_rate(
    rule: Rule,
    candidate: ArrayLike,
    baseline: ArrayLike,
    true_delta: float,
    n_boot: int = 4000,
    seed: int = 0,
) -> float:
    """P(pass) if the true mean delta were `true_delta`, by resampling observed runs.

    Each arm is centred, the candidate arm is shifted by `true_delta`, and rule-sized samples
    are drawn with replacement (paired: the same seed indices for both arms). With an A/A pair
    this is the test's null behaviour at the measured noise.
    """
    cand, base = _floats(candidate), _floats(baseline)
    rng = np.random.default_rng(seed)
    if rule.paired:
        if cand.shape != base.shape:
            raise ValueError("paired: arrays must be aligned by seed")
        diffs = cand - base
        centred = diffs - diffs.mean() + true_delta
        draws_c = centred[rng.integers(0, diffs.size, (n_boot, rule.n_candidate))]
        draws_b = np.zeros(rule.n_baseline)
    else:
        centred_c = cand - cand.mean() + true_delta
        centred_b = base - base.mean()
        draws_c = centred_c[rng.integers(0, cand.size, (n_boot, rule.n_candidate))]
        draws_b = centred_b[rng.integers(0, base.size, (n_boot, rule.n_baseline))]
    arrays = noninferiority_arrays(draws_c, draws_b, rule.kind, rule.margin, rule.alpha)
    return float(arrays["passed"].mean())


# ---------------------------------------------------------------------------------------------
# Pairing correlation


@dataclass(frozen=True)
class Pairing:
    """How much same-seed pairing helps: Pearson correlation of two arms across seeds."""

    n: int
    rho: float
    rho_ci95: tuple[float, float]  # Fisher z interval
    sd_candidate: float
    sd_baseline: float
    sd_diff: float
    mean_diff: float


def pairing(candidate: ArrayLike, baseline: ArrayLike) -> Pairing:
    cand, base = _floats(candidate), _floats(baseline)
    if cand.shape != base.shape or cand.size < 4:
        raise ValueError("pairing needs >= 4 seed-aligned values per arm")
    rho = float(np.corrcoef(cand, base)[0, 1])
    return Pairing(
        n=cand.size,
        rho=rho,
        rho_ci95=fisher_ci(rho, cand.size),
        sd_candidate=float(cand.std(ddof=1)),
        sd_baseline=float(base.std(ddof=1)),
        sd_diff=float((cand - base).std(ddof=1)),
        mean_diff=float((cand - base).mean()),
    )


def fisher_ci(rho: float, n: int) -> tuple[float, float]:
    """95% interval of a Pearson correlation from n pairs (Fisher z)."""
    z = math.atanh(min(max(rho, -0.999999), 0.999999))
    half = 1.959964 / math.sqrt(n - 3)
    return math.tanh(z - half), math.tanh(z + half)


def pooled_rho(pairings: Sequence[Pairing]) -> tuple[float, tuple[float, float]]:
    """Fisher-z average of several correlations (weights n - 3), with its 95% interval. The
    interval assumes independent correlations; ones computed against the same baseline runs are
    not, so it is then too narrow (display only)."""
    if not pairings:
        raise ValueError("no correlations to pool")
    weights = np.array([p.n - 3 for p in pairings], dtype=np.float64)
    zs = np.arctanh(np.clip([p.rho for p in pairings], -0.999999, 0.999999))
    z = float((weights * zs).sum() / weights.sum())
    half = 1.959964 / math.sqrt(float(weights.sum()))
    return math.tanh(z), (math.tanh(z - half), math.tanh(z + half))


# ---------------------------------------------------------------------------------------------
# Seed x conversation bootstrap (upstream nas/cuda_evaluate.py paired_multiseed_bootstrap)


@dataclass(frozen=True)
class TwoWayBootstrap:
    point: float  # mean over seeds of the token-weighted CE difference
    ci95: tuple[float, float]
    ucb: float  # one-sided (1 - alpha) percentile bound
    per_seed: list[float]  # paired only: each seed's difference
    n_boot: int
    seed: int


def two_way_bootstrap(
    candidate_sums: FloatArray,
    baseline_sums: FloatArray,
    counts: ArrayLike,
    *,
    paired: bool,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> TwoWayBootstrap:
    """Resample training seeds and held-out conversations (both with replacement).

    Paired: rows of the two arrays are the same seeds, and each draw is upstream's
    `delta[seeds][:, conversations].sum() / (len(seeds) * counts[conversations].sum())` with the
    same random stream. Unpaired: the two arms' seeds are resampled independently and the
    conversations jointly (the held-out set is shared).
    """
    cnt = _floats(counts)
    n_conv = cnt.size
    if candidate_sums.shape[1] != n_conv or baseline_sums.shape[1] != n_conv:
        raise ValueError("all runs must score the same conversations")
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    if paired:
        if candidate_sums.shape != baseline_sums.shape:
            raise ValueError("paired: both arms need the same seeds")
        delta = candidate_sums - baseline_sums
        n_seed = delta.shape[0]
        per_seed = delta.sum(axis=1) / cnt.sum()
        point = float(per_seed.mean())
        for i in range(n_boot):
            ws = np.bincount(rng.integers(0, n_seed, n_seed), minlength=n_seed)
            wc = np.bincount(rng.integers(0, n_conv, n_conv), minlength=n_conv)
            values[i] = ws @ delta @ wc / (n_seed * (cnt @ wc))
    else:
        n_c, n_b = candidate_sums.shape[0], baseline_sums.shape[0]
        per_seed = np.empty(0)
        point = float(
            candidate_sums.sum(axis=1).mean() / cnt.sum()
            - baseline_sums.sum(axis=1).mean() / cnt.sum()
        )
        for i in range(n_boot):
            wsc = np.bincount(rng.integers(0, n_c, n_c), minlength=n_c)
            wsb = np.bincount(rng.integers(0, n_b, n_b), minlength=n_b)
            wc = np.bincount(rng.integers(0, n_conv, n_conv), minlength=n_conv)
            tokens = cnt @ wc
            values[i] = (wsc @ candidate_sums @ wc) / (n_c * tokens) - (
                wsb @ baseline_sums @ wc
            ) / (n_b * tokens)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return TwoWayBootstrap(
        point=point,
        ci95=(float(lo), float(hi)),
        ucb=float(np.percentile(values, 100 * (1 - alpha))),
        per_seed=[float(x) for x in per_seed],
        n_boot=n_boot,
        seed=seed,
    )


# ---------------------------------------------------------------------------------------------
# Task metrics


@dataclass(frozen=True)
class SoftScore:
    """V1 continuous diagnostic: S_soft = max(0, r - k1*max(0, d) - k2*max(0, d - margin));
    unscored episodes (no/invalid final, non-infra scoring failure) score 0, so a failing final
    never scores below submitting nothing. Reported only: it is not told to agents and does not
    drive the ranking (the primary V1 score is the hard score)."""

    k1: float = 3.0
    k2: float = 100.0
    margin: float = 0.01
    baseline_params: int = BASELINE_PARAMS
    anchor_params: int = ANCHOR_PARAMS

    def r(self, params: ArrayLike) -> FloatArray:
        """ln(P_base / P) / ln(P_base / P_anchor): 0 at the baseline size, 1 at the anchor."""
        log_reduction = np.log(self.baseline_params / _floats(params))
        return log_reduction / math.log(self.baseline_params / self.anchor_params)


def v1_scores(
    soft: SoftScore,
    params: ArrayLike,
    mean_delta: ArrayLike,
    passed: ArrayLike,
    scored: ArrayLike,
) -> dict[str, FloatArray]:
    """Per-episode V1 metrics (arrays). Unscored episodes (no valid final, or a non-infra
    scoring failure) get the baseline's score: 0 for every score and pass = 0."""
    ok = np.asarray(scored, dtype=bool)
    passes = ok & np.asarray(passed, dtype=bool)
    p = np.where(ok, _floats(params), soft.baseline_params)
    d = np.where(ok, _floats(mean_delta), 0.0)
    r = soft.r(p)
    log_reduction = np.log(soft.baseline_params / p)
    penalty = soft.k1 * np.maximum(0.0, d) + soft.k2 * np.maximum(0.0, d - soft.margin)
    s_soft = np.maximum(0.0, r - penalty)
    return {
        "passed": passes.astype(np.float64),
        "log_reduction": np.where(passes, log_reduction, 0.0),
        "r": np.where(ok, r, 0.0),
        "hard": np.where(passes, r, 0.0),
        "s_soft": np.where(ok, s_soft, 0.0),
    }


def smallest_passing(
    params: Sequence[float], ranks: Sequence[int], passed: Sequence[bool]
) -> int | None:
    """The index of the ranked candidate that scores: the passing one with the fewest
    parameters, ties broken by the lower rank number; None if none passes."""
    passing = [i for i, ok in enumerate(passed) if ok]
    if not passing:
        return None
    return min(passing, key=lambda i: (params[i], ranks[i]))


def v2_scores(gain: ArrayLike, scored: ArrayLike, denominator: float) -> dict[str, FloatArray]:
    """V2 per-episode metrics: nats gained over the plain cap reference (0 if unscored) and the
    display normalization S2 = gain / (CE_plain - CE_base27M), unbounded above. The gain is not
    floored: a scored final worse than the cap reference has a negative gain."""
    if denominator <= 0:
        raise ValueError("the S2 denominator must be positive")
    g = np.where(np.asarray(scored, dtype=bool), _floats(gain), 0.0)
    return {"gain": g, "s2": g / denominator}


def brier(probabilities: Sequence[float | None], outcomes: Sequence[bool]) -> float | None:
    """Mean squared error of predicted pass probabilities (None where no prediction was made)."""
    pairs = [(p, o) for p, o in zip(probabilities, outcomes, strict=True) if p is not None]
    if not pairs:
        return None
    return float(np.mean([(p - float(o)) ** 2 for p, o in pairs]))


def loglinear_slope(params: ArrayLike, ce: ArrayLike) -> tuple[float, float]:
    """OLS of CE on ln(params): (nats lost per e-fold of parameter reduction, its SE)."""
    x, y = np.log(_floats(params)), _floats(ce)
    if x.size < 3 or np.ptp(x) == 0:
        raise ValueError("need >= 3 runs at >= 2 sizes")
    xc = x - x.mean()
    slope = float(xc @ (y - y.mean()) / (xc @ xc))
    residuals = y - y.mean() - slope * xc
    stderr = math.sqrt(float(residuals @ residuals) / (x.size - 2) / float(xc @ xc))
    return -slope, stderr


def implied_k1(slope_nats_per_efold: float, soft: SoftScore = SoftScore()) -> float:
    """S_soft's k1 that prices a delta at the frontier's exchange rate: 1 nat of CE is worth
    1/slope e-folds of parameters, i.e. 1 / (slope * ln(P_base/P_anchor)) units of r."""
    return 1.0 / (slope_nats_per_efold * math.log(soft.baseline_params / soft.anchor_params))


# ---------------------------------------------------------------------------------------------
# Bootstraps across episodes (report tables)

MetricFn = Callable[[IndexArray, IndexArray], Mapping[str, FloatArray]]


def joint_bootstrap(
    metrics: MetricFn,
    groups: Mapping[str, Sequence[int]],
    n_candidate_seeds: int,
    n_baseline_seeds: int,
    *,
    paired: bool,
    resample_seeds: bool,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, FloatArray]]:
    """Bootstrap of per-cell means: {metric: {cell: [n_boot] draws}}.

    Each replicate (1) optionally draws ONE resample of the scoring seeds shared by every
    episode (the baseline runs are shared by all agents, so absolute claims must carry their
    noise jointly; paired rules use the same indices for both arms), (2) recomputes each
    episode's metrics with `metrics(candidate_idx, baseline_idx)` (arrays over all episodes,
    NaN = not applicable), and (3) resamples episodes within each cell. Without seed resampling
    this is the plain episode bootstrap. Draws share the replicate index across cells, so
    `pairwise_superiority` can compare them. Percentile intervals of these draws under-cover
    with few episodes per cell; the report uses them only for the joint (episode + seed) CIs.
    """
    rng = np.random.default_rng(seed)
    fixed = metrics(np.arange(n_candidate_seeds), np.arange(n_baseline_seeds))
    out: dict[str, dict[str, FloatArray]] = {}
    for i in range(n_boot):
        values = fixed
        if resample_seeds:
            idx_c = rng.integers(0, n_candidate_seeds, n_candidate_seeds)
            idx_b = idx_c if paired else rng.integers(0, n_baseline_seeds, n_baseline_seeds)
            values = metrics(idx_c, idx_b)
        for cell, members in groups.items():
            pick = np.asarray(members)[rng.integers(0, len(members), len(members))]
            for name, array in values.items():
                column = out.setdefault(name, {}).setdefault(cell, np.empty(n_boot))
                column[i] = _nanmean(array[pick])
    return out


def _nanmean(values: FloatArray) -> float:
    finite = values[~np.isnan(values)]
    return float(finite.mean()) if finite.size else math.nan


def percentile_ci(draws: FloatArray, level: float = 0.95) -> tuple[float, float]:
    finite = draws[~np.isnan(draws)]
    if finite.size == 0:
        return math.nan, math.nan
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(finite, [tail, 100 - tail])
    return float(lo), float(hi)


def pairwise_superiority(draws: Mapping[str, FloatArray]) -> dict[tuple[str, str], float]:
    """P(A > B) over aligned bootstrap replicates (ties count half), for every ordered pair.
    Descriptive only, not a test: percentile bootstraps reject too often at small n (tiers use
    `permutation_pvalue`)."""
    out: dict[tuple[str, str], float] = {}
    for a, da in draws.items():
        for b, db in draws.items():
            if a != b:
                out[(a, b)] = float(np.mean(da > db) + 0.5 * np.mean(da == db))
    return out


EXACT_PERMUTATIONS = 20_000  # enumerate every relabeling up to this many, else Monte Carlo


def permutation_pvalue(a: ArrayLike, b: ArrayLike, *, n_perm: int = 20_000, seed: int = 0) -> float:
    """Two-sided permutation p-value for a difference in means, |mean(a) - mean(b)|.

    Exact (every relabeling enumerated) when there are at most EXACT_PERMUTATIONS of them, else
    Monte Carlo with a fixed seed and the (1 + hits) / (1 + n_perm) correction. Valid at any n,
    but small cells cannot reach small p: 3 vs 3 never goes below p = 0.1.
    """
    x, y = _floats(a), _floats(b)
    if x.size == 0 or y.size == 0:
        raise ValueError("each side needs at least one value")
    pooled = np.concatenate([x, y])
    n_a, n = x.size, pooled.size
    total = float(pooled.sum())
    observed = abs(float(x.mean() - y.mean()))
    threshold = observed - 1e-12 * max(1.0, observed)  # relabelings tying the observed count
    if math.comb(n, n_a) <= EXACT_PERMUTATIONS:
        index = np.array(list(itertools.combinations(range(n), n_a)), dtype=np.intp)
        sum_a = pooled[index].sum(axis=1)
        diffs = np.abs(sum_a / n_a - (total - sum_a) / (n - n_a))
        return float(np.mean(diffs >= threshold))
    rng = np.random.default_rng(seed)
    sum_a = rng.permuted(np.tile(pooled, (n_perm, 1)), axis=1)[:, :n_a].sum(axis=1)
    diffs = np.abs(sum_a / n_a - (total - sum_a) / (n - n_a))
    return float((1 + np.sum(diffs >= threshold)) / (1 + n_perm))


def welch_diff_ci(a: ArrayLike, b: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """Welch t interval for mean(a) - mean(b); NaN if either side has fewer than 2 values."""
    x, y = _floats(a), _floats(b)
    if x.size < 2 or y.size < 2:
        return math.nan, math.nan
    var_a, var_b = float(x.var(ddof=1)), float(y.var(ddof=1))
    se = math.sqrt(var_a / x.size + var_b / y.size)
    df = float(welch_df(var_a, x.size, var_b, y.size))
    half = float(sps.t.ppf(0.5 + level / 2, df)) * se
    diff = float(x.mean() - y.mean())
    return diff - half, diff + half


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def holm_tiers(values: Mapping[str, ArrayLike], alpha: float = 0.05) -> dict[str, int]:
    """Tiers from Holm-adjusted pairwise permutation tests (`permutation_pvalue`) on the cells'
    per-episode scores.

    Cells are sorted by mean (best first); a cell joins the current tier unless it is
    significantly worse than the tier's leader, in which case it leads a new tier.
    """
    arrays = {c: _floats(v) for c, v in values.items()}
    means = {c: float(v.mean()) for c, v in arrays.items()}
    cells = sorted(means, key=lambda c: -means[c])
    pairs = [(a, b) for i, a in enumerate(cells) for b in cells[i + 1 :]]
    raw = [permutation_pvalue(arrays[a], arrays[b]) for a, b in pairs]
    significant = {pair for pair, p in zip(pairs, holm_adjust(raw), strict=True) if p <= alpha}
    tiers: dict[str, int] = {}
    tier, leader = 0, None
    for cell in cells:
        if leader is None or (leader, cell) in significant:
            tier, leader = tier + 1, cell
        tiers[cell] = tier
    return tiers
