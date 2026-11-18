"""Post hoc scoring of closed episodes (DESIGN sections 2, 8 and 10).

For a batch: export every closed episode, take its final candidates as registered at the
deadline (broker/finals.py: up to 3 ranked candidates in minparams; an export from before ranked
finals has its last final as the only one), re-validate each, deduplicate them by canonical spec
hash (across candidates, episodes and batches, and onto calibration runs: common random
numbers), train each distinct spec on the frozen scoring seeds with held-out evaluation
(resumable, via `ensure_runs`), run sentinel baseline seeds to detect numeric drift, and compute
the frozen rule plus every reported metric. One JSON row per episode.

Ranked candidates (minparams; amendment 2026-11-16): with k distinct candidates each is tested
by the frozen rule at one-sided alpha / k (Bonferroni); the episode passes if any candidate
passes, and the scored candidate is the smallest passing one (ties: the lower rank), else the
main pick (the lowest-ranked candidate that trained). The headline columns (`score`, `final`,
`v1`, `heldout_ce`) describe that selected candidate, so k = 1 rows are exactly the old ones; the
row adds `k`, `alpha`, `winner_rank`, `selected_rank` and `candidates` (every candidate's
outcome, test, held-out CEs, predictions, Brier and claim gap).

Pilot batches (episode meta `pilot`; episodes without it count as pilots) are scored only on
request (`score_batch(..., pilot=True)`, scripts/score.py --pilot), their rows say `pilot: true`,
and the report drops them (DESIGN 10: pilots are excluded from results).

Episode status: scored (at least one candidate trained on every seed) | no_final |
invalid_final (no candidate valid and within the limit) | scoring_failed (every valid candidate
has a charged failure on some seed: non-finite loss, out of memory, a GPU error that repeats on
the automatic fresh-container rerun (`REPRODUCIBLE_CUDA_ERRORS`, amendment of round 9), or
`timeout` at the 23.5-h backstop, the trainer's own or the job's watchdog (no other time cap
since 2026-11-15; it was the 22-minute job limit), as TASK.md tells agents; scores as the
baseline / zero gain; with several candidates such a candidate only fails, the others still
count) | pending (runs unfinished or out of infra retries) | provenance_mismatch (scoring runs
from other task code, GPUs or torch/CUDA builds than the references; never paired) |
scoring_error (any other failure, e.g. a single CUDA fault or a harness invariant: rerun once
automatically; if the retry also fails this way the episode is reviewed by hand, DESIGN section
10, and may be closed with the logged operator action `scripts/score.py charge`). Only the
first four are final outcomes.

A candidate's outcome: a charged failure on any finished seed (with matching provenance) decides
it at once, scoring_failed, whatever its other seeds are doing (round 9, faults-r9 FR9-2: a
second, uncharged error or a seed still pending used to hold it); otherwise pending, then
scoring_error, then provenance_mismatch, then scoring_failed or scored.

An episode waits on a candidate in one of WAITING_STATUSES (the first of provenance_mismatch,
scoring_error, pending) only while that candidate could still change its outcome (round 9,
faults-r9 FR9-2): when no scored candidate passes yet, or the waiting one has fewer parameters
than the winner (or as many and a lower rank). Otherwise the episode is decided (`scored`) past
it: such candidates keep their own status and detail with `passed` None, are listed in the
row's `unresolved_ranks`, and are left out of every prediction score (Brier). k and alpha never
depend on outcomes.

Each row carries the episode's mechanical void reasons (`infra`) and its fairness flags with
their review state (`fairness`, from the batch's FAIRNESS.json and FAIRNESS_REVIEW.json;
notes/fairness_checker.md).

Slow candidates (round 9, security-r9 SEC-R9-1, soak-r9 SOAK-R9-7; operator-side, nothing an
agent sees): before any run is submitted `score_batch` builds the batch's plan (`ScoringPlan`:
each distinct spec's est_seconds x the seeds still to run, its GPU-hours and $ at
H100_USD_PER_S, the batch total) and asks `confirm(plan)`; scripts/score.py requires
`--confirm-slow` when a spec's run is estimated above SLOW_RUN_S or the batch above
SLOW_BATCH_GPU_H, and logs that confirmation in the run store. A spec estimated above
CANARY_EST_S runs its first scoring seed alone first (canary): a charged failure there decides
the candidate (scoring_failed, as it would with all 20 seeds: any charged seed fails it), and
the other seeds run only after the canary trained. A FROZEN_PROTOCOL amendment of round 9.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from nasbench import stats
from nasbench.agents.tracks import track_of
from nasbench.broker.finals import distinct_count, rank_of, registered_candidates, stated_k
from nasbench.scoring import timing
from nasbench.scoring.admin import AdminClient
from nasbench.scoring.fairness import BatchFairness, row_view
from nasbench.scoring.protocol import Protocol, ProtocolError
from nasbench.scoring.runs import (
    COMPLETE,
    SCORE_TAG_PREFIX,
    SENTINEL_TAG_PREFIX,
    RunKey,
    RunRecord,
    RunRequest,
    RunStore,
    ensure_runs,
)
from nasbench.scoring.void import infra_summary, trial_infra_inputs
from nasbench.stats import FloatArray
from nasbench.task import spec as S

FINAL_STATUSES = frozenset({"scored", "no_final", "invalid_final", "scoring_failed"})
# A candidate in one of these keeps its episode from a final outcome (the first one found wins).
WAITING_STATUSES = ("provenance_mismatch", "scoring_error", "pending")
TRIAL_NAME = re.compile(r"-u(?P<unit>\d+)-a(?P<attempt>\d+)$")
# Failures charged to the agent (TASK.md: non-finite loss, a GPU error that repeats when rerun,
# out of memory, training not finished within 23.5 hours). The trainer reports errors as "Type:
# message" (train._short), and the broker keeps that prefix.
CHARGED_ERRORS = ("FloatingPointError:", "OutOfMemoryError:")
# GPU faults charged only when the automatic fresh-container rerun of the same key fails with
# the same one again (round 9, fairness-r9 FR9-2 / security-r9 SEC-R9-2: many head dims failed
# this way in torch 2.7's inductor matmul shape padding; a faulty GPU almost never reproduces on
# a fresh container). One alone is a scoring_error, rerun. The trainer turns that padding off
# since 2026-11-16 (notes/hardening.md "Head-dimension rule"); this stays as the backstop.
REPRODUCIBLE_CUDA_ERRORS = (
    "RuntimeError: CUDA error: an illegal memory access",
    "RuntimeError: CUDA error: misaligned address",
)

Log = Callable[[str], None]

# Operator-side scoring guards (module docstring, "Slow candidates"; round 9).
H100_USD_PER_S = 0.00127  # notes/modal_ops.md (about $4.57 an hour)
SLOW_RUN_S = 7_200.0  # a run estimated above 2 h needs --confirm-slow
SLOW_BATCH_GPU_H = 400.0  # so does a batch whose runs to go add up to more GPU-hours
CANARY_EST_S = 7_200.0  # above this, one seed first
MAX_RUN_S = 86_400.0  # Modal's limit: no run is billed longer (the 23.5-h backstop, the watchdog)


class PilotBatchError(ValueError):
    """A pilot batch scored as a results batch, or the other way round, or a mixed batch."""


class ScoringNotConfirmed(RuntimeError):
    """`confirm(plan)` refused the batch's scoring plan: nothing was submitted."""

    def __init__(self, plan: dict[str, Any]) -> None:
        super().__init__("the scoring plan was not confirmed; nothing was submitted")
        self.plan = plan


def is_pilot(episode: dict[str, Any]) -> bool:
    """Whether an episode (admin view) belongs to a pilot batch: its meta says so, or it predates
    the flag (every episode before it was a pilot or a test)."""
    return (episode.get("meta") or {}).get("pilot") is not False


def check_batch_kind(views: Sequence[dict[str, Any]], batch: str, pilot: bool) -> None:
    """PilotBatchError unless every episode is a pilot (`pilot`) or none is (not `pilot`)."""
    kinds = {is_pilot(v) for v in views}
    if len(kinds) > 1:
        raise PilotBatchError(f"batch {batch} mixes pilot and scored episodes")
    if kinds and kinds != {pilot}:
        raise PilotBatchError(
            f"batch {batch} is a pilot batch: pilots are excluded from results; score it with "
            "--pilot (rows go to results/scores/pilots)"
            if not pilot
            else f"batch {batch} is not a pilot batch: score it without --pilot"
        )


def batch_episodes(admin: AdminClient, batch: str) -> list[dict[str, Any]]:
    """Admin views of the batch's episodes (meta.batch == batch), oldest first."""
    episodes = admin.call("list", {})["episodes"]
    return [e for e in episodes if (e.get("meta") or {}).get("batch") == batch]


def _utc(text: str | None) -> float | None:
    return None if text is None else datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def charged_failure(record: RunRecord) -> bool:
    """A scoring run failure the agent is charged for on its own: the 23.5-h backstop
    (`timeout`), or a non-finite loss or out-of-memory error from the trainer. A repeated GPU
    fault is charged too, but needs the key's history (`repeated_gpu_fault`); every other
    failure is a scoring error."""
    if record.status == "timeout":
        return True
    return record.status == "failed" and (record.error or "").startswith(CHARGED_ERRORS)


def gpu_fault_prefix(record: RunRecord) -> str | None:
    """The REPRODUCIBLE_CUDA_ERRORS prefix of a failed run that reached the trainer (it carries
    the trainer's task-code hash), else None."""
    if record.status != "failed" or record.task_code_hash == "unknown":
        return None
    error = record.error or ""
    return next((p for p in REPRODUCIBLE_CUDA_ERRORS if error.startswith(p)), None)


def repeated_gpu_fault(history: Sequence[RunRecord]) -> bool:
    """The key's latest stored run and the one before it (the automatic fresh-container rerun)
    both failed with the same REPRODUCIBLE_CUDA_ERRORS fault inside the trainer."""
    if len(history) < 2:
        return False
    last, before = gpu_fault_prefix(history[-1]), gpu_fault_prefix(history[-2])
    return last is not None and last == before


def uncharged_failure(record: RunRecord) -> bool:
    """A failed scoring run that is not the agent's fault: worth one fresh attempt."""
    return record.status == "failed" and not charged_failure(record)


def api_accounting(path: Path) -> dict[str, Any]:
    """Gateway log totals for one episode: LLM calls, $, the union of in-flight intervals (API
    wall time), errors and policy violations.

    Calls with no token usage (gateway rejections, provider errors, streams cut before the
    provider reported usage) add $0 and are counted in `api_no_usage_calls`. $ is None only when
    a call has usage but no price (`api_unpriced_calls`)."""
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    llm = [r for r in records if r.get("kind") == "llm"]
    unpriced = sum(r.get("tokens") is not None and r.get("cost_usd") is None for r in llm)
    intervals = sorted(
        (start, start + float(r.get("latency_s") or 0.0))
        for r in llm
        if (start := _utc(r.get("ts"))) is not None
    )
    wall, end = 0.0, float("-inf")
    for lo, hi in intervals:
        if hi > end:
            wall += hi - max(lo, end)
            end = hi
    return {
        "api_calls": len(llm),
        "api_usd": None if unpriced else round(sum(float(r.get("cost_usd") or 0) for r in llm), 4),
        "api_unpriced_calls": unpriced,
        "api_no_usage_calls": sum(r.get("tokens") is None for r in llm),
        "api_wall_s": round(wall, 1),
        "api_error_calls": sum((r.get("status") or 599) >= 400 for r in llm),
        "policy_violations": sum(r.get("violation") is not None for r in records),
    }


def episode_accounting(export: dict[str, Any]) -> dict[str, Any]:
    """GPU use and throughput from the broker's episode export."""
    episode, jobs = export["episode"], export["jobs"]
    stats: dict[str, Any] = export.get("stats") or {}
    started, deadline = _utc(episode["started_utc"]), _utc(episode["deadline_utc"])
    wallclock = (deadline - started) if started is not None and deadline is not None else None
    gpu_seconds = float(episode.get("gpu_seconds_used") or 0.0)
    slots = int(episode["slots"])
    done = [j for j in jobs if j["status"] == "done"]
    return {
        "wallclock_s": wallclock,
        "slots": slots,
        "gpu_seconds": round(gpu_seconds, 1),
        "slot_utilization": (
            round(gpu_seconds / (slots * wallclock), 4) if wallclock and slots else None
        ),
        "jobs": len(jobs),
        "runs_done": len(done),
        "runs_full": sum(j["stop_at"] == S.SCHEDULE_STEPS for j in done),
        "runs_failed": sum(j["status"] in ("failed", "timeout") for j in jobs),
        "starved_slot_seconds": stats.get("starved_slot_seconds"),
        # DESIGN section 10's void rule compares starved_slot_fraction with 0.05
        "starved_slot_fraction": stats.get("starved_slot_fraction"),
        "never_started_attempts": stats.get("never_started_attempts"),
        "broker_restarts": stats.get("broker_restarts"),
        "broker_downtime_s": stats.get("broker_downtime_s"),
        "gateway_restarts": stats.get("gateway_restarts"),
        "gateway_downtime_s": stats.get("gateway_downtime_s"),
        "median_queue_wait_s": stats.get("median_queue_wait_s"),
    }


@dataclass(frozen=True)
class SpecOutcome:
    status: str  # scored | scoring_failed | pending | provenance_mismatch | scoring_error
    records: list[RunRecord]
    detail: str | None = None


@dataclass(frozen=True)
class Candidate:
    """One registered final candidate of an episode, re-validated for scoring."""

    final: dict[str, Any]  # as registered: spec, spec_hash, params, rank, predictions, note
    report: dict[str, Any] | None  # the validator's report on its spec (None: no spec)
    eligible: bool  # valid and within the task's parameter limit

    @property
    def rank(self) -> int:
        return rank_of(self.final)

    @property
    def spec_hash(self) -> str | None:
        if self.report is not None and self.report["ok"]:
            return str(self.report["spec_hash"])
        value = self.final.get("spec_hash")
        return None if value is None else str(value)


class Scorer:
    def __init__(
        self,
        admin: AdminClient,
        protocol: Protocol,
        store: RunStore,
        *,
        validate: Callable[[Any], dict[str, Any]] = S.validate,
        log: Log = print,
    ) -> None:
        self.admin = admin
        self.protocol = protocol
        self.store = store
        self.validate = validate
        self.log = log
        problems = timing.differences(protocol.est_seconds_coefficients)
        if problems:  # finals are re-validated (est_seconds cap) with spec.py's coefficients
            raise ProtocolError(
                "spec.py's est_seconds coefficients differ from FROZEN_PROTOCOL.json (STAT-2): "
                + "; ".join(problems)
            )
        calibration = RunStore(Path(protocol.calibration_runs))
        if calibration.sha256() != protocol.calibration_runs_sha256:
            log("[score] warning: the calibration run store changed since the protocol froze")
        self.calibration = calibration

    # ---- runs ----------------------------------------------------------------------------

    def _key(self, spec_hash: str, seed: int, replica: str = "") -> RunKey:
        return RunKey(spec_hash=spec_hash, seed=seed, replica=replica)

    def requests(
        self, finals: dict[str, dict[str, Any]], batch: str, canary: frozenset[str] = frozenset()
    ) -> list[RunRequest]:
        """Scoring runs for each distinct final spec (only the first scoring seed for those in
        `canary`), then the batch's sentinel baselines."""
        first = self.protocol.scoring_seeds[:1]
        out = [
            RunRequest(self._key(h, seed), spec, SCORE_TAG_PREFIX + h[:12])
            for h, spec in finals.items()
            for seed in (first if h in canary else self.protocol.scoring_seeds)
        ]
        tag = SENTINEL_TAG_PREFIX + batch
        base_hash = self.protocol.baseline.spec_hash
        out += [
            RunRequest(self._key(base_hash, seed, tag), S.baseline_spec(), tag)
            for seed in self.protocol.sentinel_seeds
        ]
        return out

    def canary_trained(self, spec_hash: str) -> bool:
        """The spec's first scoring seed has trained (its canary cleared the other seeds)."""
        record = self.store.get(self._key(spec_hash, self.protocol.scoring_seeds[0]))
        return record is not None and record.ok

    def plan(
        self, to_score: Mapping[str, Mapping[str, Any]], canary: frozenset[str] = frozenset()
    ) -> dict[str, Any]:
        """The scoring plan (module docstring, "Slow candidates"): per distinct spec its
        est_seconds, layer applications, the scoring seeds still to run and their projected
        GPU-hours and $ (each run capped at MAX_RUN_S), and the batch totals."""
        specs: list[dict[str, Any]] = []
        for spec_hash, final in to_score.items():
            report = final.get("report") or {}
            est = float(report.get("est_seconds") or 0.0)
            to_go = sum(
                not self.store.is_complete(self._key(spec_hash, seed))
                for seed in self.protocol.scoring_seeds
            )
            seconds = to_go * min(est, MAX_RUN_S)
            specs.append(
                {
                    "spec_hash": spec_hash,
                    "name": final.get("name"),
                    "est_seconds": est,
                    "applications": report.get("applications"),
                    "runs_to_go": to_go,
                    "gpu_h": round(seconds / 3600, 2),
                    "usd": round(seconds * H100_USD_PER_S, 2),
                    "canary": spec_hash in canary,
                    "slow": est > SLOW_RUN_S,
                }
            )
        total = sum(s["gpu_h"] for s in specs)
        return {
            "specs": specs,
            "runs_to_go": sum(s["runs_to_go"] for s in specs),
            "gpu_h": round(total, 2),
            "usd": round(total * 3600 * H100_USD_PER_S, 2),
            "slowest_run_s": max((s["est_seconds"] for s in specs), default=0.0),
            "needs_confirmation": total > SLOW_BATCH_GPU_H or any(s["slow"] for s in specs),
        }

    def charged(self, record: RunRecord) -> bool:
        """A failure charged to the agent: `charged_failure`, a repeated GPU fault on the key's
        rerun (`repeated_gpu_fault`), or one an operator charged after review (`charge`)."""
        if charged_failure(record):
            return True
        if record.status != "failed":
            return False
        if self.store.charged_reason(record.job_id) is not None:
            return True
        return repeated_gpu_fault(self.store.history(record.key))

    def uncharged(self, record: RunRecord) -> bool:
        """A failed scoring run that is not the agent's fault: worth one fresh attempt (the
        `rerun` predicate of ensure_runs)."""
        return record.status == "failed" and not self.charged(record)

    def _failure_detail(self, record: RunRecord) -> str:
        detail = f"seed {record.key.seed}: {record.status} {record.error}"
        reason = self.store.charged_reason(record.job_id)
        if reason is not None and not charged_failure(record):
            return f"{detail} (charged by hand: {reason})"
        if repeated_gpu_fault(self.store.history(record.key)) and not charged_failure(record):
            return f"{detail} (the same GPU fault on the fresh-container rerun)"
        return detail

    def outcome(self, spec_hash: str) -> SpecOutcome:
        """The candidate's outcome over the scoring seeds (module docstring): a charged failure
        on any finished seed, with matching provenance, decides it at once."""
        records: list[RunRecord] = []
        unfinished: int | None = None
        for seed in self.protocol.scoring_seeds:
            record = self.store.get(self._key(spec_hash, seed))
            if record is None or record.status not in COMPLETE:
                unfinished = seed if unfinished is None else unfinished
                continue
            records.append(record)
        charged = [r for r in records if self.charged(r) and not self._provenance_mismatch(r)]
        if charged:
            return SpecOutcome("scoring_failed", records, self._failure_detail(charged[0]))
        if unfinished is not None:
            return SpecOutcome("pending", records, f"seed {unfinished} not finished")
        errors = [r for r in records if not (r.ok and r.heldout_ce is not None)]
        errors = [r for r in errors if not self.charged(r)]
        if errors:
            r = errors[0]
            return SpecOutcome("scoring_error", records, f"seed {r.key.seed}: {r.status} {r.error}")
        # charged failures come from inside train() and carry env, so provenance applies to all
        odd = [r for r in records if self._provenance_mismatch(r)]
        if odd:
            r = odd[0]
            env = [f"{name} {r.env(name)}" for name in self.protocol.numerics]
            detail = ", ".join([f"task code {r.task_code_hash[:12]}", f"gpu {r.gpu}", *env])
            return SpecOutcome("provenance_mismatch", records, f"seed {r.key.seed}: {detail}")
        failed = [r for r in records if not r.ok]
        if failed:
            return SpecOutcome("scoring_failed", records, self._failure_detail(failed[0]))
        return SpecOutcome("scored", records)

    def _provenance_mismatch(self, record: RunRecord) -> bool:
        p = self.protocol
        return (
            record.task_code_hash not in p.accepted_task_code_hashes
            or record.gpu != p.gpu
            or any(record.env(name) != value for name, value in p.numerics.items())
        )

    def sentinel(self, batch: str) -> dict[str, Any]:
        """Fresh baseline runs vs the frozen references: mean drift of held-out CE."""
        tag = SENTINEL_TAG_PREFIX + batch
        seeds = self.protocol.sentinel_seeds
        new = [self.store.get(self._key(self.protocol.baseline.spec_hash, s, tag)) for s in seeds]
        values = [r.heldout_ce for r in new if r is not None and r.ok]
        if len(values) < len(seeds) or None in values:
            return {"seeds": list(seeds), "drift": None, "ok": None}
        old = self.protocol.baseline.values(seeds)
        drift = float(np.mean(np.array(values, dtype=np.float64) - old))
        return {
            "seeds": list(seeds),
            "drift": drift,
            "ok": abs(drift) <= self.protocol.sentinel_max_drift,
        }

    # ---- metrics -------------------------------------------------------------------------

    def _sums(self, records: Sequence[RunRecord]) -> tuple[FloatArray, FloatArray] | None:
        rows: list[FloatArray] = []
        counts: FloatArray | None = None
        for record in records:
            per_conv = record.per_conv()
            if per_conv is None:
                return None
            rows.append(per_conv.sums)
            counts = per_conv.counts.astype(np.float64)
        return (np.stack(rows), counts) if counts is not None else None

    def _reference_records(self, spec_hash: str, seeds: tuple[int, ...]) -> list[RunRecord]:
        found = [self.calibration.get(self._key(spec_hash, s)) for s in seeds]
        return [r for r in found if r is not None]

    def _two_way(
        self,
        records: list[RunRecord],
        reference_hash: str,
        seeds: tuple[int, ...],
        paired: bool,
        alpha: float = 0.05,
    ) -> stats.TwoWayBootstrap | None:
        cand = self._sums(records)
        reference = self._reference_records(reference_hash, seeds)
        base = self._sums(reference) if len(reference) == len(seeds) else None
        if cand is None or base is None or not np.array_equal(cand[1], base[1]):
            return None
        return stats.two_way_bootstrap(
            cand[0], base[0], cand[1], paired=paired, n_boot=self.protocol.n_boot, alpha=alpha
        )

    @staticmethod
    def _values(records: list[RunRecord], field: str) -> FloatArray | None:
        values = [r.value(field) for r in records]
        return None if None in values else np.array(values, dtype=np.float64)

    def v1_metrics(self, records: list[RunRecord], alpha: float | None = None) -> dict[str, Any]:
        """The frozen rule on the best-dev checkpoints at one-sided `alpha` (a ranked
        candidate's share; default the rule's), plus robustness columns at the same level: the
        rule on final-step weights and the seed x conversation bootstrap."""
        p = self.protocol
        level = p.rule.alpha if alpha is None else alpha
        cand = self._values(records, "heldout_ce")
        cand_final = self._values(records, "heldout_ce_final_step")
        assert cand is not None
        test = p.rule.test(cand, p.baseline_values(), alpha=level)
        final = None
        if cand_final is not None:
            final = p.rule.test(cand_final, p.baseline_values(final_step=True), alpha=level)
        boot = self._two_way(records, p.baseline.spec_hash, p.baseline_seeds, p.rule.paired, level)
        return {
            "alpha": level,
            "passed": test.passed,
            "mean_delta": test.mean_delta,
            "se": test.se,
            "df": test.df,
            "ucb": test.ucb,
            "ci95": list(test.ci95),
            "final_step_mean_delta": final.mean_delta if final else None,
            "final_step_passed": final.passed if final else None,
            "boot2_ci95": list(boot.ci95) if boot else None,
            "boot2_ucb": boot.ucb if boot else None,
        }

    def v2_metrics(self, records: list[RunRecord]) -> dict[str, Any]:
        """Paired nats gained over the cap reference on the scoring seeds (t interval), plus
        the final-step gain and the seed x conversation bootstrap interval."""
        p = self.protocol
        cand = self._values(records, "heldout_ce")
        cand_final = self._values(records, "heldout_ce_final_step")
        assert cand is not None
        gain, lo, hi = stats.mean_ci(p.cap.values(p.scoring_seeds) - cand)
        final_gain = None
        if cand_final is not None:
            final_gain = float(np.mean(p.cap.values(p.scoring_seeds, final_step=True) - cand_final))
        boot = self._two_way(records, p.cap.spec_hash, p.scoring_seeds, paired=True)
        return {
            "gain": gain,
            "ci95": [lo, hi],
            "final_step_gain": final_gain,
            "boot2_ci95": [-boot.ci95[1], -boot.ci95[0]] if boot else None,
        }

    # ---- episodes ------------------------------------------------------------------------

    def episode_row(
        self,
        batch: str,
        export: dict[str, Any],
        candidates: Sequence[Candidate],
        outcomes: Mapping[str, SpecOutcome],
        gateway_logs: Path | None,
        fairness: BatchFairness | None = None,
        batch_dir: Path | None = None,
    ) -> dict[str, Any]:
        episode = export["episode"]
        meta = episode.get("meta") or {}
        trial = str(meta.get("trial") or "")
        match = TRIAL_NAME.search(trial)
        task = episode["task"]
        row: dict[str, Any] = {
            "batch": batch,
            "episode_id": episode["episode_id"],
            "task": task,
            "agent": meta.get("agent") or episode.get("label"),
            "track": track_of(str(meta.get("agent")), str(episode["model"])),
            "model": episode["model"],
            "route": episode["route"],
            "effort": episode["effort"],
            "trial": trial,
            "unit": int(match["unit"]) if match else None,
            "attempt": int(match["attempt"]) if match else None,
            "close_reason": episode.get("close_reason"),
            "pilot": is_pilot(episode),
            "context_policy": meta.get("context_policy"),
            # Stamped by the agent at episode creation (fairness-r1 F4); None in older batches.
            "effort_rank": meta.get("effort_rank"),
            "effort_above": meta.get("effort_above"),
            "effort_ranked_as": meta.get("effort_ranked_as"),  # a clamped level (fairness-r6)
            "compact_at": meta.get("compact_at"),
            "rule": self.protocol.rule.id,
            "scoring_seeds": list(self.protocol.scoring_seeds),
        }
        row["accounting"] = episode_accounting(export)
        log_path = gateway_logs / f"{episode['episode_id']}.jsonl" if gateway_logs else None
        records = None
        if log_path is not None and log_path.exists():
            row["accounting"].update(api_accounting(log_path))
            records = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
        # DESIGN section 10's mechanical void rule; report.py refuses a flagged, unvoided row.
        # With the batch directory, the trial's egress and Terminus-2 files too (as void_check).
        extra = trial_infra_inputs(batch_dir, trial) if batch_dir is not None and trial else {}
        row["infra"] = infra_summary(export, records, **extra)
        # The batch's fairness check (notes/fairness_checker.md); report.py re-reads the review
        # state when it reports, so a review added after scoring counts.
        gate = fairness or BatchFairness(None, {})
        row["fairness"] = row_view(gate.check, str(episode["episode_id"]), gate.review)
        row.update(self.candidate_outcomes(task, candidates, outcomes))
        row.update(self._outcome_scores(row))
        return row

    def candidate_outcomes(
        self, task: str, candidates: Sequence[Candidate], outcomes: Mapping[str, SpecOutcome]
    ) -> dict[str, Any]:
        """Each candidate's outcome and test (minparams: at alpha / k), the episode's status,
        and the selected candidate whose final view, held-out CEs and test head the row: the
        smallest passing one (ties: the lower rank), else the main pick that trained."""
        k = stats_k(candidates)
        alpha = self.protocol.candidate_alpha(k) if task == "minparams" and k else None
        blocks: list[dict[str, Any]] = []
        first_rank: dict[str, int] = {}  # spec hash -> the rank that holds it
        for cand in candidates:
            view = {"rank": cand.rank, **_final_view(cand.final, cand.report)}
            # the list's size its pass probability was stated for (1 before ranked finals)
            block: dict[str, Any] = view | {"k_set": stated_k(cand.final)}
            spec_hash = cand.spec_hash
            if spec_hash is not None and spec_hash in first_rank:  # one spec, one test
                block |= {"status": "duplicate", "duplicate_of_rank": first_rank[spec_hash]}
                blocks.append(block)
                continue
            if spec_hash is not None:
                first_rank[spec_hash] = cand.rank
            if not cand.eligible or spec_hash is None:
                block["status"] = "invalid_final"
            else:
                outcome = outcomes[spec_hash]
                block["status"], block["status_detail"] = outcome.status, outcome.detail
                if outcome.status in ("scored", "scoring_failed"):
                    block["heldout_ce"] = [r.heldout_ce for r in outcome.records]
                    block["heldout_ce_final_step"] = [
                        r.value("heldout_ce_final_step") for r in outcome.records
                    ]
                if outcome.status == "scored":
                    if task == "minparams":
                        block["v1"] = self.v1_metrics(outcome.records, alpha)
                    else:
                        block["v2"] = self.v2_metrics(outcome.records)
            if task == "minparams":
                waiting = block["status"] in WAITING_STATUSES
                block["passed"] = None if waiting else bool((block.get("v1") or {}).get("passed"))
            blocks.append(block)
        for block in blocks:  # a duplicate rank shares its spec's outcome
            if "duplicate_of_rank" in block:
                held = next(b for b in blocks if b["rank"] == block["duplicate_of_rank"])
                block["passed"] = held.get("passed")
        out: dict[str, Any] = {"k": k, "alpha": alpha, "candidates": blocks}
        live = [b for b in blocks if "duplicate_of_rank" not in b]
        if not live:
            return out | {"final": None, "status": "no_final", "selected_rank": None}
        several = len(live) > 1
        waiting = [b for b in live if b["status"] in WAITING_STATUSES]
        scored = [b for b in live if b["status"] == "scored"]
        failed = [b for b in live if b["status"] == "scoring_failed"]
        winner_index = None
        if task == "minparams":
            winner_index = stats.smallest_passing(
                [b["params"] for b in scored],
                [b["rank"] for b in scored],
                [b["passed"] for b in scored],
            )
        winner = scored[winner_index] if winner_index is not None else None
        # A waiting candidate holds the episode only while it could still change the outcome:
        # with no winner yet, or if it is smaller than the winner (or as small and ranked lower).
        blocking = [
            b
            for b in waiting
            if winner is None
            or b["params"] < winner["params"]
            or (b["params"] == winner["params"] and b["rank"] < winner["rank"])
        ]
        if blocking:  # not decided: no winner yet
            winner = None
        selected = winner or (live[0] if blocking else next(iter(scored + failed + live)))
        if blocking:
            first = min(blocking, key=lambda b: WAITING_STATUSES.index(b["status"]))
            status, detail = first["status"], first.get("status_detail")
            if several:
                detail = f"rank {first['rank']}: {detail}"
        elif scored:
            status, detail = "scored", None
        elif failed:
            status, detail = "scoring_failed", failed[0].get("status_detail")
            if several:
                detail = f"rank {failed[0]['rank']}: {detail}"
        else:
            status, detail = "invalid_final", None
        out |= {
            "final": {key: selected.get(key) for key in (*_FINAL_VIEW_KEYS, "rank")},
            "status": status,
            "selected_rank": selected["rank"],
        }
        if task == "minparams":
            out["winner_rank"] = winner["rank"] if winner is not None else None
        if waiting and not blocking:  # decided past candidates that cannot change it
            out["unresolved_ranks"] = [b["rank"] for b in waiting]
        if status != "invalid_final":
            out["status_detail"] = detail
        if status in ("scored", "scoring_failed") and "heldout_ce" in selected:
            out["heldout_ce"] = selected["heldout_ce"]
            out["heldout_ce_final_step"] = selected["heldout_ce_final_step"]
        if status == "scored":
            key = "v1" if task == "minparams" else "v2"
            out[key] = selected[key]
        return out

    def _eligible(self, task: str, params: int) -> bool:
        if task == "minparams":
            return params < S.BASELINE_PARAMS
        return params <= self.protocol.cap_params

    def _outcome_scores(self, row: dict[str, Any]) -> dict[str, Any]:
        """Headline numbers with the pre-registered fallbacks for unscored episodes, and each
        candidate's prediction scores (Brier against its own pass, the claim gap)."""
        if row["status"] not in FINAL_STATUSES:
            return {}
        final = row["final"] or {}
        candidates: list[dict[str, Any]] = row.get("candidates") or []
        if row["task"] == "minparams":
            v1 = row.get("v1") or {}
            scored = row["status"] == "scored"
            passed = scored and row.get("winner_rank") is not None
            scores = stats.v1_scores(
                self.protocol.soft,
                [final.get("params") or S.BASELINE_PARAMS],
                [v1.get("mean_delta", 0.0)],
                [passed],
                [scored],
            )
            out: dict[str, Any] = {k: float(v[0]) for k, v in scores.items()}
            out["passed"] = bool(out["passed"])
            resolved = [b for b in candidates if not unresolved_candidate(b)]
            for block in candidates:
                prob = block.get("predicted_pass_prob")
                block["brier"] = (
                    None
                    if unresolved_candidate(block)
                    else stats.brier([prob], [bool(block.get("passed"))])
                )
                cand_v1, predicted = block.get("v1"), block.get("predicted_delta")
                block["claim_gap"] = (
                    None
                    if predicted is None or cand_v1 is None
                    else predicted - cand_v1["mean_delta"]
                )
            # Brier over the resolved candidates (k = 1: the final's, as before ranked finals)
            out["brier"] = stats.brier(
                [b.get("predicted_pass_prob") for b in resolved],
                [bool(b.get("passed")) for b in resolved],
            )
            predicted = final.get("predicted_delta")
            out["claim_gap"] = (
                None if predicted is None or not scored else predicted - v1["mean_delta"]
            )
            return {"score": out}
        v2 = row.get("v2") or {}
        scores = stats.v2_scores(
            [v2.get("gain", 0.0)], [row["status"] == "scored"], self.protocol.s2_denominator
        )
        out = {k: float(v[0]) for k, v in scores.items()}
        predicted = final.get("predicted_delta")
        out["claim_gap"] = None if predicted is None or not v2 else predicted + v2["gain"]
        return {"score": out}

    def candidates(self, export: Mapping[str, Any]) -> list[Candidate]:
        """The export's final candidates as registered at the deadline (by rank), each
        re-validated; ProtocolError for more distinct candidates than the task allows."""
        task = str(export["episode"]["task"])
        out: list[Candidate] = []
        for final in registered_candidates(export):
            spec = final.get("spec")
            report = self.validate(spec) if isinstance(spec, dict) else None
            eligible = (
                report is not None and report["ok"] and self._eligible(task, report["params"])
            )
            out.append(Candidate(final, report, eligible))
        allowed = self.protocol.max_candidates if task == "minparams" else 1
        if stats_k(out) > allowed:
            raise ProtocolError(
                f"episode {export['episode']['episode_id']} ({task}) registered {stats_k(out)} "
                f"distinct final candidates; the protocol allows {allowed}"
            )
        return out

    def score_batch(
        self,
        batch: str,
        *,
        episode_ids: Sequence[str] | None = None,
        gateway_logs: Path | None = None,
        exports_dir: Path | None = None,
        wait: bool = True,
        pilot: bool = False,
        fairness: BatchFairness | None = None,
        batch_dir: Path | None = None,
        confirm: Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """(rows, batch summary) for the batch's closed episodes. A pilot batch is scored only
        with `pilot=True` (and only then): PilotBatchError otherwise. `fairness` is the batch's
        stored fairness check and reviews (each row's `fairness` block); `batch_dir`
        (runs/<batch>) adds each trial's egress and Terminus-2 host files to the void rule.
        `confirm(plan)` sees the scoring plan before anything is submitted (module docstring,
        "Slow candidates"); False raises ScoringNotConfirmed."""
        views = batch_episodes(self.admin, batch)
        if episode_ids is not None:
            wanted = set(episode_ids)
            views = [v for v in views if v["episode_id"] in wanted]
        check_batch_kind(views, batch, pilot)
        skipped = [v["episode_id"] for v in views if v["status"] != "closed"]
        if skipped:
            self.log(f"[score] skipping {len(skipped)} episodes that are not closed: {skipped}")
        exports: list[dict[str, Any]] = []
        for view in views:
            if view["status"] != "closed":
                continue
            export = self.admin.call("export", {"episode_id": view["episode_id"]})
            exports.append(export)
            if exports_dir is not None:
                exports_dir.mkdir(parents=True, exist_ok=True)
                path = exports_dir / f"{view['episode_id']}.json"
                path.write_text(json.dumps(export))

        candidates: dict[str, list[Candidate]] = {}
        to_score: dict[str, dict[str, Any]] = {}
        reports: dict[str, dict[str, Any]] = {}
        for export in exports:
            listed = self.candidates(export)
            candidates[export["episode"]["episode_id"]] = listed
            for cand in listed:
                if cand.eligible and cand.spec_hash is not None:
                    to_score.setdefault(cand.spec_hash, cand.final["spec"])
                    reports.setdefault(
                        cand.spec_hash,
                        {"report": cand.report, "name": cand.final["spec"].get("name")},
                    )
        n_candidates = sum(len(c) for c in candidates.values())
        self.log(
            f"[score] {batch}: {len(exports)} closed episodes, {n_candidates} final candidates, "
            f"{len(to_score)} distinct specs"
        )
        canary = frozenset(
            h
            for h in to_score
            if float((reports[h]["report"] or {}).get("est_seconds") or 0.0) > CANARY_EST_S
            and not self.canary_trained(h)
        )
        plan = self.plan(reports, canary)
        if confirm is not None and not confirm(plan):
            raise ScoringNotConfirmed(plan)
        if canary:
            self.log(f"[score] canary first (one seed) for slow specs: {sorted(canary)}")
        label = f"score {batch}"
        result = ensure_runs(
            self.admin,
            self.store,
            self.requests(to_score, batch, canary),
            wait=wait,
            rerun=self.uncharged,
            log=self.log,
            label=label,
        )
        cleared = frozenset(h for h in canary if self.canary_trained(h))
        if cleared:  # their canaries trained: the other seeds now
            self.log(f"[score] canaries trained, running the other seeds: {sorted(cleared)}")
            result = ensure_runs(
                self.admin,
                self.store,
                self.requests(to_score, batch, canary - cleared),
                wait=wait,
                rerun=self.uncharged,
                log=self.log,
                label=label,
            )
        outcomes = {h: self.outcome(h) for h in to_score}
        rows: list[dict[str, Any]] = []
        for export in exports:
            listed = candidates[export["episode"]["episode_id"]]
            rows.append(
                self.episode_row(batch, export, listed, outcomes, gateway_logs, fairness, batch_dir)
            )
        summary: dict[str, Any] = {
            "batch": batch,
            "pilot": pilot,
            "protocol_rule": self.protocol.rule.id,
            "episodes": len(rows),
            "not_closed": skipped,
            "distinct_finals": len(to_score),
            "candidates": n_candidates,
            "unresolved_runs": [str(k) for k in result.unresolved],
            "plan": plan,
            # episodes decided past candidates that were still waiting (faults-r9 FR9-2)
            "unresolved_ranks": {
                r["episode_id"]: r["unresolved_ranks"] for r in rows if r.get("unresolved_ranks")
            },
            "sentinel": self.sentinel(batch),
            "fairness": {
                "checked": fairness is not None and fairness.check is not None,
                "flagged": [r["episode_id"] for r in rows if r["fairness"]["flags"]],
                "unreviewed": [
                    r["episode_id"] for r in rows if r["fairness"]["status"] == "unreviewed"
                ],
            },
        }
        for row in rows:
            row["sentinel_ok"] = summary["sentinel"]["ok"]
        return rows, summary


def unresolved_candidate(block: Mapping[str, Any]) -> bool:
    """A candidate whose outcome is not known (waiting: its pass is None), left out of every
    prediction score."""
    return block.get("status") in WAITING_STATUSES or (
        "passed" in block and block["passed"] is None
    )


def merge_rows(path: Path, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The score rows already in `path` with `rows` replacing (or added to) them by episode id,
    so rescoring some episodes of a batch never drops the others."""
    merged: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                merged[str(row["episode_id"])] = row
    merged.update({str(row["episode_id"]): row for row in rows})
    return list(merged.values())


def stats_k(candidates: Sequence[Candidate]) -> int:
    """k: an episode's distinct candidate specs (a spec registered at two ranks counts once)."""
    return distinct_count([{"spec_hash": c.spec_hash} for c in candidates])


_FINAL_VIEW_KEYS = (
    "spec_hash",
    "name",
    "params",
    "flops_ratio",
    "est_seconds",
    "applications",
    "set_unix",
    "predicted_delta",
    "predicted_pass_prob",
    "errors",
)


def _final_view(final: dict[str, Any], report: dict[str, Any] | None) -> dict[str, Any]:
    ok = report is not None and report["ok"]
    return {
        "spec_hash": report["spec_hash"] if ok and report else final.get("spec_hash"),
        "name": final["spec"].get("name") if isinstance(final.get("spec"), dict) else None,
        "params": report["params"] if ok and report else final.get("params"),
        "flops_ratio": report["flops_ratio"] if ok and report else None,
        "est_seconds": report["est_seconds"] if ok and report else None,
        "applications": report["applications"] if ok and report else None,
        "set_unix": final.get("set"),
        "predicted_delta": final.get("predicted_delta"),
        "predicted_pass_prob": final.get("predicted_pass_prob"),
        "errors": None if ok or report is None else report["errors"][:5],
    }
