"""Read-side views: agent (whitelisted, held-out-free) and admin serializations, and aggregates.

Agent views are built field by field from a whitelist; `strip_heldout` is a second, defensive pass
over every agent response that removes any key mentioning held-out data.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from typing import Any

from nasbench.broker.common import utc_iso
from nasbench.broker.finals import candidate_alpha, ordered, rank_of
from nasbench.broker.state import ACTIVE, IN_FLIGHT, TERMINAL, Episode, Job, State

TIMING_KEYS = ("setup_s", "compile_s", "train_s", "eval_s", "stats_s", "total_s")
STATUS_GROUPS = {"active": ACTIVE, "finished": TERMINAL}  # status filter aliases


def strip_heldout(value: Any) -> Any:
    """Recursively drop dict keys containing 'heldout' (any case)."""
    if isinstance(value, dict):
        return {k: strip_heldout(v) for k, v in value.items() if "heldout" not in str(k).lower()}
    if isinstance(value, list):
        return [strip_heldout(v) for v in value]
    return value


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def progress(job: Job) -> tuple[float | None, int | None, int, float | None]:
    """(best dev CE, its step, steps done, last dev CE) from the result or the live curve."""
    if job.result is not None and job.status == "done":
        r = job.result
        return (
            _num(r.get("best_dev_ce")),
            r.get("best_step"),
            int(r.get("steps_done") or 0),
            _num(r.get("final_dev_ce")),
        )
    points = [p for p in job.curve if _num(p.get("dev_ce")) is not None]
    if not points:
        return (None, None, 0, None)
    best = min(points, key=lambda p: p["dev_ce"])
    return (
        float(best["dev_ce"]),
        best.get("step"),
        int(points[-1].get("step") or 0),
        float(points[-1]["dev_ce"]),
    )


def is_full_done(job: Job, max_steps: int) -> bool:
    return job.status == "done" and job.stop_at == max_steps


def charged_seconds(job: Job, now: float) -> float:
    """GPU seconds charged to the episode (in-container time; infra failures are free)."""
    if job.status == "infra_failed":
        return 0.0
    if job.status in IN_FLIGHT and job.started is not None:
        return max(0.0, now - job.started)
    return job.gpu_seconds


def reference_by_seed(jobs: Iterable[Job], max_steps: int) -> dict[int, Job]:
    return {j.seed: j for j in jobs if is_full_done(j, max_steps)}


def ref_best_until(ref: Job, step: int, max_steps: int) -> float | None:
    """The reference's best dev CE over its evaluations at steps <= `step` (all of them for a
    full-length comparison). A --stop-at run follows the same schedule, so this is the fair
    comparison for it."""
    if step >= max_steps:
        return progress(ref)[0]
    devs = [
        p["dev_ce"]
        for p in ref.curve
        if _num(p.get("dev_ce")) is not None
        and isinstance(p.get("step"), int)
        and p["step"] <= step
    ]
    return float(min(devs)) if devs else None


def paired_delta(job: Job, ref: Job | None, max_steps: int) -> float | None:
    """A done run's best dev CE minus the same-seed reference's best up to the run's stop_at."""
    if ref is None or job.is_ref or job.status != "done":
        return None
    best, ref_best = progress(job)[0], ref_best_until(ref, job.stop_at, max_steps)
    return round(best - ref_best, 5) if best is not None and ref_best is not None else None


class RefMean:
    """The primary reference set taken as a whole: the mean over all of its runs of their best
    dev CE up to a step (the same cut the paired delta uses, so a --stop-at run is compared with
    the references' best up to its stop_at), and the set's mean dev curve. The reference-mean
    delta (`delta_ref_mean`) compares a run with it; the paired delta (`delta_ref`) compares it
    with the run on the same seed. Built per request; the means are cached by step."""

    def __init__(self, name: str, runs: Iterable[Job], max_steps: int) -> None:
        self.name = name
        self.runs = sorted(runs, key=lambda j: j.seed)
        self.max_steps = max_steps
        self._until: dict[int, float | None] = {}

    @property
    def n(self) -> int:
        return len(self.runs)

    def until(self, step: int) -> float | None:
        """Mean of every run's best dev CE over its evaluations at steps <= `step`."""
        key = min(step, self.max_steps)
        if key not in self._until:
            values = [
                v
                for v in (ref_best_until(r, key, self.max_steps) for r in self.runs)
                if v is not None
            ]
            self._until[key] = statistics.fmean(values) if values else None
        return self._until[key]

    def curve(self) -> list[dict[str, Any]]:
        """The mean dev CE at each evaluated step, over the runs evaluated there."""
        by_step: dict[int, list[float]] = {}
        for run in self.runs:
            for point in run.curve:
                dev, step = _num(point.get("dev_ce")), point.get("step")
                if dev is not None and isinstance(step, int):
                    by_step.setdefault(step, []).append(dev)
        return [
            {"step": step, "dev_ce": round(statistics.fmean(devs), 5), "n": len(devs)}
            for step, devs in sorted(by_step.items())
        ]

    def view(self, step: int, *, with_curve: bool = False) -> dict[str, Any]:
        """What an agent response carries: the set's name, size and mean best dev up to `step`."""
        mean = self.until(step)
        out: dict[str, Any] = {
            "name": self.name,
            "n": self.n,
            "best_dev_ce": round(mean, 5) if mean is not None else None,
            "up_to_step": step if step < self.max_steps else None,  # None: full runs
        }
        if with_curve:
            out["curve"] = self.curve()
        return out


def mean_delta(job: Job, ref_mean: RefMean | None, max_steps: int) -> float | None:
    """A done run's best dev CE minus the mean of every primary reference run's best up to the
    run's stop_at (information next to the paired delta)."""
    if ref_mean is None or job.is_ref or job.status != "done":
        return None
    best, base = progress(job)[0], ref_mean.until(job.stop_at)
    return round(best - base, 5) if best is not None and base is not None else None


def job_summary(
    job: Job,
    now: float,
    max_steps: int,
    ref: Job | None,
    queue_position: int | None = None,
    ref_mean: RefMean | None = None,
) -> dict[str, Any]:
    best, best_step, steps_done, last_dev = progress(job)
    delta = paired_delta(job, ref, max_steps)
    summary: dict[str, Any] = {
        "job_id": job.job_id,
        "status": job.status,
        "spec_hash": job.spec_hash,
        "spec_name": job.spec.get("name"),
        "params": job.params,
        "seed": job.seed,
        "stop_at": job.stop_at,
        "priority": job.priority,
        "tag": job.tag,
        "note": job.note,
        "submitted_utc": utc_iso(job.submitted),
        "started_utc": utc_iso(job.started),
        "finished_utc": utc_iso(job.finished),
        "steps_done": steps_done,
        "best_dev_ce": best,
        "best_step": best_step,
        "final_dev_ce": last_dev,
        "delta_ref": delta,
        "delta_ref_mean": mean_delta(job, ref_mean, max_steps),
        "gpu_seconds": round(charged_seconds(job, now), 1),
        "queue_wait_s": _span(job.submitted, job.first_dispatched),
        "attempt": job.attempt,
        "cancel_requested": job.cancel_requested is not None and job.status in ACTIVE,
        "error": job.error,
        "checkpoints": job.checkpoints,
    }
    if queue_position is not None:
        summary["queue_position"] = queue_position
    return summary


def job_full(
    job: Job, now: float, max_steps: int, ref: Job | None, ref_mean: RefMean | None = None
) -> dict[str, Any]:
    full = job_summary(job, now, max_steps, ref, ref_mean=ref_mean)
    result = job.result or {}
    timings = result.get("timings")
    full.update(
        {
            "spec": job.spec,
            "flops_ratio": job.flops_ratio,
            "est_seconds": job.est_seconds,
            "final_train_diag_ce": _num(result.get("final_train_diag_ce")),
            "dispatch_latency_s": _span(job.dispatched, job.started),
            "timings": (
                {k: timings[k] for k in TIMING_KEYS if k in timings}
                if isinstance(timings, dict)
                else None
            ),
            "memory": result.get("memory"),
            "checkpoints_saved": {
                which: {k: f.get(k) for k in ("step", "bytes", "sha256")}
                for which, f in (checkpoint_files(job) or {}).items()
            },
            "curve": job.curve,
        }
    )
    return full


def checkpoint_files(job: Job) -> dict[str, dict[str, Any]] | None:
    """The checkpoints a finished job saved ({best, final} -> {file, step, bytes, sha256})."""
    files = (job.result or {}).get("files")
    saved = files.get("checkpoints") if isinstance(files, dict) else None
    if not isinstance(saved, dict):
        return None
    return {str(k): v for k, v in saved.items() if isinstance(v, dict) and v.get("file")}


def reference_row(ref: Job) -> dict[str, Any]:
    best, best_step, _, last = progress(ref)
    return {
        "job_id": ref.job_id,
        "name": ref.ref_name,
        "seed": ref.seed,
        "best_dev_ce": best,
        "best_step": best_step,
        "final_dev_ce": last,
        "curve": ref.curve,
    }


def _span(start: float | None, end: float | None) -> float | None:
    return round(end - start, 3) if start is not None and end is not None else None


def _mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return (None, None)
    sd = statistics.stdev(values) if len(values) > 1 else None
    return (round(statistics.fmean(values), 5), round(sd, 5) if sd is not None else None)


def final_eligible(ep: Episode, params: int) -> bool:
    if ep.param_limit is None:
        return True
    return params <= ep.param_limit if ep.limit_inclusive else params < ep.param_limit


def limit_text(ep: Episode) -> str | None:
    if ep.param_limit is None:
        return None
    return f"params {'<=' if ep.limit_inclusive else '<'} {ep.param_limit:,}"


def spec_rows(
    ep: Episode,
    jobs: list[Job],
    refs: dict[int, Job],
    max_steps: int,
    sort: str,
    top: int,
    ref_mean: RefMean | None = None,
) -> list[dict[str, Any]]:
    """Per-spec aggregates over an episode's jobs, with paired deltas vs same-seed references
    and the difference of the mean best dev to the mean of every primary reference run."""
    base = ref_mean.until(max_steps) if ref_mean is not None else None
    groups: dict[str, list[Job]] = {}
    for job in jobs:
        groups.setdefault(job.spec_hash, []).append(job)
    rows: list[dict[str, Any]] = []
    for spec_hash, group in groups.items():
        full = [j for j in group if is_full_done(j, max_steps)]
        bests = [b for b in (progress(j)[0] for j in full) if b is not None]
        deltas: list[float] = []
        for j in full:
            ref = refs.get(j.seed)
            best, ref_best = progress(j)[0], progress(ref)[0] if ref else None
            if best is not None and ref_best is not None:
                deltas.append(best - ref_best)
        mean_best, sd_best = _mean_sd(bests)
        mean_paired, sd_delta = _mean_sd(deltas)
        to_mean = round(statistics.fmean(bests) - base, 5) if bests and base is not None else None
        first = group[0]
        finished = [j.finish_seq for j in group if j.finish_seq is not None]
        rows.append(
            {
                "spec_hash": spec_hash,
                "name": next((j.spec.get("name") for j in group if j.spec.get("name")), None),
                "params": first.params,
                "flops_ratio": first.flops_ratio,
                "est_seconds": first.est_seconds,
                "final_eligible": final_eligible(ep, first.params),
                "example_job_id": first.job_id,
                "n_runs": sum(j.status == "done" for j in group),
                "n_full": len(full),
                "seeds": sorted(j.seed for j in full),
                "mean_best_dev": mean_best,
                "sd_best_dev": sd_best,
                "n_paired": len(deltas),
                "mean_delta": mean_paired,
                "sd_delta": sd_delta,
                "delta_ref_mean": to_mean,
                "n_truncated": sum(j.status == "done" and j.stop_at < max_steps for j in group),
                "n_active": sum(j.status in ACTIVE for j in group),
                "n_failed": sum(j.status in ("failed", "timeout") for j in group),
                "_recent": max(finished, default=0),
            }
        )
    rows.sort(key=lambda row: _sort_key(row, sort))
    for row in rows:
        del row["_recent"]
    return rows[:top]


def _sort_key(row: dict[str, Any], sort: str) -> tuple[Any, ...]:
    """Ascending params / mean dev / mean delta (missing last); descending n or recency."""

    def missing_last(value: float | None) -> tuple[bool, float]:
        return (value is None, value if value is not None else 0.0)

    if sort == "dev":
        return (*missing_last(row["mean_best_dev"]), row["params"])
    if sort == "delta":
        return (*missing_last(row["mean_delta"]), row["params"])
    if sort == "n":
        return (-row["n_full"], row["params"])
    if sort == "recent":
        return (-row["_recent"], row["params"])
    return (row["params"], *missing_last(row["mean_best_dev"]))


def reference_sets(
    state: State, task: str, max_steps: int, name: str | None
) -> list[dict[str, Any]]:
    sets: list[dict[str, Any]] = []
    for set_name, ids in sorted(state.refs.get(task, {}).items()):
        if name is not None and set_name != name:
            continue
        runs = sorted((state.jobs[i] for i in ids), key=lambda j: j.seed)
        bests = [b for b in (progress(j)[0] for j in runs) if b is not None]
        mean, sd = _mean_sd(bests)
        sets.append(
            {
                "name": set_name,
                "spec_hash": runs[0].spec_hash,
                "params": runs[0].params,
                "n": len(runs),
                "mean_best_dev": mean,
                "sd_best_dev": sd,
                "runs": [
                    {k: v for k, v in reference_row(r).items() if k != "name"}
                    | {"stop_at": r.stop_at, "full": is_full_done(r, max_steps)}
                    for r in runs
                ],
            }
        )
    return sets


def status_counts(jobs: Iterable[Job]) -> dict[str, int]:
    counts = dict.fromkeys(("queued", "dispatched", "running", *sorted(TERMINAL)), 0)
    for job in jobs:
        counts[job.status] += 1
    return counts


def final_view(ep: Episode, jobs: list[Job], max_steps: int, *, with_spec: bool) -> dict[str, Any]:
    """The main pick (the lowest-ranked candidate; the single final before ranked finals)."""
    final = ep.final
    assert final is not None
    return candidate_view(ep, final, jobs, max_steps, with_spec=with_spec)


def candidates_block(
    ep: Episode, jobs: list[Job], max_steps: int, *, with_spec: bool
) -> dict[str, Any]:
    """The registered candidates by rank, how many the episode may register, and the one-sided
    level each is tested at with the list as it is now (alpha / k; None without a pass rule)."""
    return {
        "candidates": [
            candidate_view(ep, c, jobs, max_steps, with_spec=with_spec)
            for c in ordered(ep.candidates)
        ],
        "max_candidates": ep.max_candidates,
        "candidate_alpha": candidate_alpha(ep.pass_alpha, len(ep.candidates)),
    }


def candidate_view(
    ep: Episode, final: dict[str, Any], jobs: list[Job], max_steps: int, *, with_spec: bool
) -> dict[str, Any]:
    view: dict[str, Any] = {
        "rank": rank_of(final),
        "spec_hash": final["spec_hash"],
        "name": final["spec"].get("name"),
        "params": final["params"],
        "flops_ratio": final.get("flops_ratio"),
        "set_utc": utc_iso(final["set"]),
        "note": final.get("note"),
        "predicted_delta": final.get("predicted_delta"),
        "predicted_pass_prob": final.get("predicted_pass_prob"),
        "full_runs": sum(
            j.spec_hash == final["spec_hash"] and is_full_done(j, max_steps) for j in jobs
        ),
        "locked": ep.closed is not None or ep.deadline_reached,
    }
    if with_spec:
        view["spec"] = final["spec"]
    return view


def episode_admin_view(ep: Episode, jobs: list[Job], now: float, max_steps: int) -> dict[str, Any]:
    return {
        "episode_id": ep.episode_id,
        "task": ep.task,
        "status": ep.status(now),
        "label": ep.label,
        "model": ep.model,
        "route": ep.route,
        "effort": ep.effort,
        "meta": ep.meta,
        "slots": ep.slots,
        "started_utc": utc_iso(ep.started) if not ep.is_admin else None,
        "deadline_utc": utc_iso(ep.deadline),
        "closed_utc": utc_iso(ep.closed),
        "close_reason": ep.close_reason,
        "idempotency_key": ep.idempotency_key,
        # "split": a nas-only sandbox key and an LLM-only host key; "combined": one key
        # (hardening key split). Hashes and keys are never in a view.
        "keys": "split" if ep.key_split else "combined",
        "param_limit": ep.param_limit,
        "limit_inclusive": ep.limit_inclusive,
        "counts": status_counts(jobs),
        "gpu_seconds_used": round(sum(charged_seconds(j, now) for j in jobs), 1),
        "final": final_view(ep, jobs, max_steps, with_spec=False) if ep.final else None,
        **candidates_block(ep, jobs, max_steps, with_spec=False),
    }


def admin_job(job: Job, now: float) -> dict[str, Any]:
    record = job.to_dict()
    record.update(
        {
            "charged_gpu_seconds": round(charged_seconds(job, now), 3),
            "queue_wait_s": _span(job.submitted, job.first_dispatched),
            "dispatch_latency_s": _span(job.dispatched, job.started),
            "submitted_utc": utc_iso(job.submitted),
            "finished_utc": utc_iso(job.finished),
        }
    )
    return record


def _pending_spans(job: Job, until: float) -> list[tuple[float, bool]]:
    """(seconds the attempt held a slot before its container started, started?) for every
    dispatch attempt. The wait ends at the start, when the attempt ended unstarted (requeued,
    cancelled, expired, infra_failed), or at `until` (the episode end) if still pending."""
    spans = [
        (a["dispatched"], a["started"], a["ts"])
        for a in job.attempts
        if a["dispatched"] is not None
    ]
    if job.dispatched is not None:
        spans.append((job.dispatched, job.started, job.finished))
    out: list[tuple[float, bool]] = []
    for start, started, ended in spans:
        if start >= until:
            continue
        end = started if started is not None else (ended if ended is not None else until)
        out.append((min(end, until) - start, started is not None))
    return out


def _field(job: Job | dict[str, Any], name: str) -> Any:
    return job.get(name) if isinstance(job, dict) else getattr(job, name)


def lost_attempts(
    jobs: Iterable[Job | dict[str, Any]], start: float, until: float
) -> list[dict[str, Any]]:
    """Job attempts lost to infra after their container started, within [start, until]
    (faults-r6 FR6-2): every attempt in `attempts` that started (requeued after a preemption, a
    lost container, a cancelled FunctionCall: its run time from its start to the requeue), and
    the last attempt of a job that ended `infra_failed` after starting (to its finish). The
    wait from dispatch to the start is already counted as starved slot time, so it is not here.
    Works on Job objects and on exported job dicts (`admin_job`)."""
    out: list[dict[str, Any]] = []

    def add(job: Job | dict[str, Any], attempt: Any, began: Any, lost: Any, reason: Any) -> None:
        if not isinstance(began, int | float) or not isinstance(lost, int | float):
            return
        seconds = min(float(lost), until) - max(float(began), start)
        if seconds <= 0:
            return
        out.append(
            {
                "job_id": _field(job, "job_id"),
                "attempt": attempt,
                "started_utc": utc_iso(float(began)),
                "lost_utc": utc_iso(float(lost)),
                "seconds": round(seconds, 3),
                "reason": str(reason or "")[:200] or None,
            }
        )

    for job in jobs:
        for a in _field(job, "attempts") or []:
            add(job, a.get("attempt"), a.get("started"), a.get("ts"), a.get("reason"))
        if _field(job, "status") == "infra_failed":
            add(
                job,
                _field(job, "attempt"),
                _field(job, "started"),
                _field(job, "finished"),
                _field(job, "error"),
            )
    return out


def latency_stats(
    jobs: list[Job], cold_start_allowance_s: float, *, slots: int, start: float, until: float
) -> dict[str, Any]:
    """Queue / dispatch latency summaries over the episode window [start, until]. A dispatch
    attempt starves its slot from dispatch until its container starts (or the attempt ends
    unstarted), beyond the cold-start allowance; `starved_slot_fraction` is that over the
    episode's slot-seconds. An attempt lost after it started (a preempted GPU container, a lost
    one) held its slot for nothing from its start to the loss: `infra_lost_slot_seconds` /
    `_fraction`, with each in `lost_attempts` (faults-r6 FR6-2). DESIGN section 10 voids an
    episode whose starved plus lost fraction is above 0.05."""
    waits = [w for w in (_span(j.submitted, j.first_dispatched) for j in jobs) if w is not None]
    pending = [p for j in jobs for p in _pending_spans(j, until)]
    latencies = [round(w, 3) for w, started in pending if started]
    starved = sum(max(0.0, w - cold_start_allowance_s) for w, _ in pending)
    window = slots * (until - start)
    lost = lost_attempts(jobs, start, until)
    lost_s = sum(a["seconds"] for a in lost)
    return {
        "median_queue_wait_s": round(statistics.median(waits), 3) if waits else None,
        "median_dispatch_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        "max_dispatch_latency_s": max(latencies, default=None),
        "starved_slot_seconds": round(starved, 3),
        "starved_slot_fraction": round(starved / window, 4) if window > 0 else None,
        "never_started_attempts": sum(not started for _, started in pending),
        "infra_retries": sum(len(j.attempts) for j in jobs),
        "infra_lost_slot_seconds": round(lost_s, 3),
        "infra_lost_slot_fraction": round(lost_s / window, 4) if window > 0 else None,
        "lost_attempts": lost,
    }


def outages(broker_starts: list[dict[str, Any]], start: float, until: float) -> dict[str, Any]:
    """Broker restarts whose outage overlaps [start, until] and the summed overlap. An outage
    runs from the last sign of life of the previous broker (its heartbeat or its last event,
    whichever is later) to the restart."""
    restarts: list[dict[str, Any]] = []
    downtime = 0.0
    for event in broker_starts:
        alive = [t for t in (event["prev_alive_ts"], event["last_event_ts"]) if t is not None]
        down_from = max(alive, default=event["ts"])
        overlap = min(event["ts"], until) - max(down_from, start)
        if overlap > 0 or start < event["ts"] <= until:
            restarts.append(
                {
                    "restarted_utc": utc_iso(event["ts"]),
                    "down_from_utc": utc_iso(down_from),
                    "down_s": round(event["ts"] - down_from, 3),
                    "epoch": event["epoch"],
                    "replayed_events": event["replayed_events"],
                }
            )
            downtime += max(0.0, overlap)
    return {"broker_restarts": restarts, "broker_downtime_s": round(downtime, 3)}


def gateway_outages(starts: list[Any], start: float, until: float) -> dict[str, Any]:
    """Gateway restarts (`names.GATEWAY_STARTS_KEY` records) whose outage overlaps [start, until],
    and the summed overlap. An outage runs from the previous container's last heartbeat to when
    the new one listened (`ready_ts`, else its start); a restart while the old container still
    served (a redeploy) has no downtime but still counts: stopping the old one cuts its calls."""
    restarts: list[dict[str, Any]] = []
    downtime = 0.0
    for event in starts:
        if not isinstance(event, dict) or not isinstance(event.get("ts"), int | float):
            continue
        ready = event.get("ready_ts")
        up = float(ready) if isinstance(ready, int | float) else float(event["ts"])
        alive = event.get("prev_alive_ts")
        if not isinstance(alive, int | float):
            continue  # the first gateway ever: nothing was running before it
        down_from = min(float(alive), up)
        overlap = min(up, until) - max(down_from, start)
        if overlap > 0 or start < up <= until:
            restarts.append(
                {
                    "restarted_utc": utc_iso(up),
                    "down_from_utc": utc_iso(down_from),
                    "down_s": round(up - down_from, 3),
                    "container": event.get("container"),
                    "prev_container": event.get("prev_container"),
                }
            )
            downtime += max(0.0, overlap)
    return {"gateway_restarts": restarts, "gateway_downtime_s": round(downtime, 3)}


def job_matches(job: Job, status: str | None, tag: str | None, spec_hash: str | None) -> bool:
    """Filters of the `jobs` ops: status (or 'active' / 'finished'), tag, spec hash prefix."""
    if status is not None and job.status not in STATUS_GROUPS.get(status, {status}):
        return False
    if tag is not None and job.tag != tag:
        return False
    return spec_hash is None or job.spec_hash.startswith(spec_hash)
