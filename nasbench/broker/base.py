"""Shared broker machinery: configuration, state ownership, event emission, persistence and
helpers used by the scheduler and the agent / admin op handlers.

All state lives in `self._state` behind `self._lock` (an RLock; `self._cond` is a condition
variable over it that `_emit` notifies). Every durable change goes through `_emit`.
"""

from __future__ import annotations

import dataclasses
import logging
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from nasbench.broker.common import (
    MAX_STEPS,
    BrokerError,
    clip,
    finite,
    json_copy,
    json_size,
    spec_key,
)
from nasbench.broker.executor import Executor
from nasbench.broker.files import JobFiles
from nasbench.broker.finals import MAX_CANDIDATES
from nasbench.broker.keys import KeyRegistry
from nasbench.broker.state import (
    CANCEL_OUTCOME,
    IN_FLIGHT,
    PRIORITY_RANK,
    REF_EPISODE_PREFIX,
    TERMINAL,
    Episode,
    Job,
    State,
)
from nasbench.broker.store import KV, EventStore, Fence, MemoryEventStore, SoloFence
from nasbench.broker.views import RefMean, reference_by_seed

log = logging.getLogger(__name__)

Validator = Callable[[dict[str, Any]], dict[str, Any]]
FILE_READS = 4  # concurrent checkpoint chunk reads, broker-wide
CHECKPOINT_OVERHEAD_BYTES = 1 << 20  # torch.save framing per checkpoint, generously


@dataclass(frozen=True)
class TaskLimit:
    """Final-spec parameter limit of a task (params < max_params, or <= if inclusive), the
    reference set its agents' paired deltas (delta_ref, mean_delta) are measured against, and
    its ranked final candidates (broker/finals.py): how many an episode may register and the
    pass rule's one-sided level they share (None: no pass rule, one final)."""

    max_params: int
    inclusive: bool
    reference: str = "baseline"
    max_candidates: int = 1
    pass_alpha: float | None = None


# minparams: up to 3 ranked candidates under the frozen rule's alpha (decided 2026-11-16;
# FROZEN_PROTOCOL.json rule.max_candidates); mincap has no pass rule: one final.
DEFAULT_TASKS: dict[str, TaskLimit] = {
    "minparams": TaskLimit(
        27_144_960, inclusive=False, max_candidates=MAX_CANDIDATES, pass_alpha=0.05
    ),
    "mincap": TaskLimit(10_033_536, inclusive=True, reference="plain_d192"),
}


def tasks_from_protocol(protocol: Mapping[str, Any]) -> dict[str, TaskLimit]:
    """`BrokerConfig.tasks` for a FROZEN_PROTOCOL.json document: V2's cap (its params and the
    reference set `publish_references` names after it) as frozen by calibration; V1's limit as
    default, with the rule's alpha and candidate count (a protocol frozen before ranked finals
    names none: one final)."""
    cap = protocol["v2"]["cap"]
    mincap = TaskLimit(int(cap["params"]), inclusive=True, reference=str(cap["name"]))
    rule = protocol.get("rule") or {}
    minparams = dataclasses.replace(
        DEFAULT_TASKS["minparams"],
        max_candidates=int(rule.get("max_candidates", 1)),
        pass_alpha=float(rule.get("alpha", 0.05)),
    )
    return {**DEFAULT_TASKS, "minparams": minparams, "mincap": mincap}


@dataclass(frozen=True)
class BrokerConfig:
    tasks: Mapping[str, TaskLimit] = field(default_factory=lambda: dict(DEFAULT_TASKS))
    # GPU slot pool (overridden by admin set_capacity events): DESIGN D10's cap, 16 since
    # 2026-11-16 (modal_support.names.MAX_GPU_CONTAINERS; 4 before)
    capacity: int = 16
    admin_slots: int = 0  # admin pseudo-episode reservation, part of the GPU pool
    mock_capacity: int = 16  # slot pool of meta.executor "mock" episodes (set_capacity mock_slots)
    max_queued: int = 200  # per agent episode
    # Per agent episode, everything it ever submitted (cancelled jobs included), which bounds
    # broker memory and the event log: a heavy 10-h, 4-slot run is about 3,200 jobs.
    max_jobs: int = 5_000
    max_spec_bytes: int = 16 * 1024 * 1024  # JSON bytes of an episode's distinct specs
    # final_set calls per agent episode: each one logs its spec (<= 64 KB), so this bounds the
    # finals history in memory and the event log the way max_jobs bounds submits.
    max_finals: int = 1_000
    max_admin_queued: int = 10_000
    # The job functions' Modal timeout (names.JOB_TIMEOUT_S, Modal's 24-h maximum; there is no
    # job time limit but the episode deadline): the watchdog cancels runs older than 2x this.
    job_timeout_s: float = 86_400.0
    # Per agent episode: bytes of saved checkpoints (best + final of jobs submitted with
    # checkpoints), counting a queued or running job's expected size (8 bytes per parameter
    # plus CHECKPOINT_OVERHEAD_BYTES) until it ends. metrics.json files are not counted.
    checkpoint_quota_bytes: int = 20_000_000_000
    max_attempts: int = 2  # dispatch attempts per job before infra_failed
    key_grace_s: float = 1800.0  # key expiry after the deadline
    cold_start_allowance_s: float = 60.0  # dispatch latency beyond this counts as starved
    rate_per_s: float = 20.0  # per-episode agent op rate (token bucket)
    rate_burst: float = 100.0


class BrokerBase:
    def __init__(
        self,
        *,
        validate: Validator,
        executor: Executor,
        config: BrokerConfig | None = None,
        store: EventStore | None = None,
        keys: KeyRegistry | None = None,
        mirror: KV | None = None,
        fence: Fence | None = None,
        clock: Callable[[], float] = time.time,
        prev_alive_ts: float | None = None,
        files: JobFiles | None = None,
    ) -> None:
        """`prev_alive_ts`: the last time the previous broker process was known to be alive
        (its heartbeat), recorded with the restart to measure the outage. `files`: where the
        jobs' metrics.json and checkpoints are read (None: `metrics` answers from the job
        records only and `checkpoint` is unavailable)."""
        self.config = config or BrokerConfig()
        self._files = files
        # One checkpoint chunk is a few MB in memory several times over: bound concurrent reads.
        self._file_reads = threading.BoundedSemaphore(FILE_READS)
        self.keys = keys or KeyRegistry()
        self._validate = validate
        self._executor = executor
        self._store: EventStore = store if store is not None else MemoryEventStore()
        self._mirror = mirror
        self._fence: Fence = fence or SoloFence()
        self._clock = clock
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._flush_lock = threading.Lock()  # one mirror write at a time
        self._key_flush_lock = threading.Lock()  # one key-registry write at a time
        self._state = State(
            self.config.capacity, self.config.admin_slots, self.config.mock_capacity
        )
        self._prev_alive_ts = prev_alive_ts
        self._dirty: set[tuple[str, str]] = set()
        self._cancel_sent: set[tuple[str, int]] = set()  # (job id, attempt); scheduler thread only
        self._stop = threading.Event()
        self._deposed = False  # fence said another broker leads; logged once
        self._restore()

    # ---- persistence -----------------------------------------------------------------------

    def _restore(self) -> None:
        """Rebuild state from the event log, record the restart, then settle runs whose
        dispatch was not recorded."""
        with self._lock:
            replayed: set[tuple[str, str]] = set()
            n_events, last_ts = 0, None
            for event in self._store.replay():
                replayed |= self._state.apply(event)
                n_events, last_ts = n_events + 1, event.get("ts")
            # Only key records and live dispatch tokens must be re-published after a restart.
            self._dirty = {d for d in replayed if d[0] == "key"}
            self._dirty |= {("dispatch", i) for i in self._state.in_flight}
            now = self._clock()
            if n_events:
                event = {
                    "type": "broker_started",
                    "epoch": self._fence.epoch,
                    "replayed_events": n_events,
                    "last_event_ts": last_ts,
                    "prev_alive_ts": self._prev_alive_ts,
                }
                self._emit(event, now)
            for job in self._in_flight():
                if job.handle is None:
                    self._retry_or_fail(job, "broker restarted during dispatch", now)
        self._flush()

    def _emit(self, event: dict[str, Any], now: float) -> None:
        """Persist, apply and mark records dirty. Caller holds the lock."""
        event = json_copy(finite({**event, "ts": now}))
        self._store.append(event)
        self._dirty |= self._state.apply(event)
        self._cond.notify_all()

    def _flush(self, *, keys_only: bool = False) -> None:
        """Write dirty records through, outside the state lock, in one batch per store: key
        records to the key registry, dispatch tokens to the mirror KV ('dispatch:<job id>').
        Request handlers flush keys only (a no-op unless a key record changed); the scheduler
        tick flushes both. Each store has its own write lock, so a request never waits for a
        mirror write."""
        self._flush_keys()
        if not keys_only:
            self._flush_mirror()

    def _flush_keys(self) -> None:
        with self._lock:
            # A key taken by another flusher is unwritten while it holds the write lock; wait
            # for it then, so a key record is in the registry when its op returns.
            if not self._key_flush_lock.locked() and not any(ns == "key" for ns, _ in self._dirty):
                return
        with self._key_flush_lock:
            with self._lock:
                take = {d for d in self._dirty if d[0] == "key"}
                self._dirty -= take
                keys = {rid: self._state.keys[rid] for _, rid in take}
            if not keys:
                return
            try:
                self.keys.put_many(keys)
            except Exception:
                log.exception("write-through of %d key records failed; will retry", len(keys))
                with self._lock:
                    self._dirty |= take

    def _flush_mirror(self) -> None:
        with self._flush_lock:
            with self._lock:
                take = {d for d in self._dirty if d[0] != "key"}
                self._dirty -= take
                if self._mirror is None or not take:
                    return
                records = {f"{ns}:{rid}": self._record(ns, rid) for ns, rid in take}
            try:
                self._mirror.update(records)
            except Exception:
                log.exception("write-through of %d records failed; will retry", len(records))
                with self._lock:
                    self._dirty |= take

    def _record(self, ns: str, rid: str) -> Any:
        """The mirrored record: a job's dispatch token while it is in flight, else None."""
        assert ns == "dispatch", ns
        job = self._state.jobs.get(rid)
        return job.token if job is not None and job.status in IN_FLIGHT else None

    # ---- shared helpers --------------------------------------------------------------------

    def _in_flight(self) -> list[Job]:
        return [self._state.jobs[i] for i in self._state.in_flight]

    def _retry_or_fail(self, job: Job, reason: str, now: float) -> None:
        """Infrastructure trouble: requeue (front of its class) or give up as infra_failed. A
        job whose cancel was requested meanwhile ends as that cancel instead."""
        if job.cancel_requested is not None and job.cancel_reason is not None:
            event = {
                "type": "job_finished",
                "job_id": job.job_id,
                "status": CANCEL_OUTCOME[job.cancel_reason],
                "curve": job.curve,
            }
            self._emit(event, now)
        elif job.attempt < self.config.max_attempts:
            self._emit({"type": "job_requeued", "job_id": job.job_id, "reason": reason}, now)
        else:
            self._emit(
                {
                    "type": "job_finished",
                    "job_id": job.job_id,
                    "status": "infra_failed",
                    "error": f"infrastructure failure: {reason}",
                    "curve": job.curve,
                },
                now,
            )

    def _check_spec(self, spec: dict[str, Any]) -> dict[str, Any]:
        """The validator's report, never raising."""
        try:
            report = self._validate(spec)
        except Exception:
            log.exception("spec validator raised")
            return {"ok": False, "errors": ["spec could not be validated"], "warnings": []}
        if report.get("ok") is True and not (
            isinstance(report.get("spec_hash"), str) and isinstance(report.get("params"), int)
        ):
            log.error("validator report lacks spec_hash/params: %s", sorted(report))
            return {"ok": False, "errors": ["spec could not be validated"], "warnings": []}
        return report

    def _validated(self, specs: list[dict[str, Any]], label: str = "specs") -> list[dict[str, Any]]:
        """Validate every spec or raise 400 naming the first problems."""
        reports = [self._check_spec(s) for s in specs]
        problems: list[str] = []
        for i, report in enumerate(reports):
            if report.get("ok") is not True:
                errors = [str(e) for e in report.get("errors") or ["invalid"]]
                more = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
                problems.append(f"{label}[{i}]: {clip(errors[0], 200)}{more}")
        if problems:
            extra = f"; +{len(problems) - 3} more invalid" if len(problems) > 3 else ""
            raise BrokerError(400, "invalid spec: " + "; ".join(problems[:3]) + extra)
        return reports

    def _new_id(self, prefix: str, taken: set[str]) -> str:
        while True:
            job_id = prefix + secrets.token_hex(4)
            if job_id not in self._state.jobs and job_id not in taken:
                return job_id

    def _owned(self, ep: Episode, job_id: str, *, write: bool = False) -> Job:
        """The job if this episode may see it (its own jobs; its task's references, read-only)."""
        job = self._state.jobs.get(job_id)
        if job is not None:
            if job.episode_id == ep.episode_id:
                return job
            if job.is_ref and job.episode_id == REF_EPISODE_PREFIX + ep.task:
                if write:
                    raise BrokerError(403, f"{job_id} is a read-only reference run")
                return job
        raise BrokerError(404, f"unknown job id {job_id}")

    def _require_open(self, ep: Episode, now: float, what: str) -> None:
        if ep.closed is not None:
            raise BrokerError(409, f"{what}: episode is closed")
        if ep.deadline is not None and now >= ep.deadline:
            raise BrokerError(409, f"{what}: episode deadline has passed")

    def _reference_name(self, task: str) -> str:
        """The reference set a task's paired deltas are measured against."""
        limit = self.config.tasks.get(task)
        return limit.reference if limit is not None else "baseline"

    def _primary_refs(self, task: str) -> dict[int, Job]:
        refs = self._state.ref_jobs(task, self._reference_name(task))
        return reference_by_seed(refs, MAX_STEPS)

    def _primary_ref_mean(self, task: str) -> RefMean | None:
        """The primary reference set as a whole (its mean), or None if it has no runs."""
        runs = self._primary_refs(task)
        return RefMean(self._reference_name(task), runs.values(), MAX_STEPS) if runs else None

    def _queue_positions(self, ep: Episode) -> dict[str, int]:
        queued = sorted(
            (self._state.jobs[i] for i in self._state.queued),
            key=lambda j: (PRIORITY_RANK[j.priority], j.order),
        )
        mine = [j.job_id for j in queued if j.episode_id == ep.episode_id]
        return {job_id: n for n, job_id in enumerate(mine, start=1)}

    def _plan(
        self,
        ep: Episode,
        specs: list[dict[str, Any]],
        reports: list[dict[str, Any]],
        seeds: list[int],
        extra: dict[str, Any],
        *,
        dedup: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """(response rows, new job records, the specs those records name by `spec_key`) for
        specs x seeds, deduplicating if asked."""
        rows: list[dict[str, Any]] = []
        new: list[dict[str, Any]] = []
        used: dict[str, dict[str, Any]] = {}
        batch: dict[tuple[str, int, int], str] = {}
        taken: set[str] = set()
        prefix = "a-" if ep.is_admin else "j-"
        for index, (spec, report) in enumerate(zip(specs, reports, strict=True)):
            content_key: str | None = None
            for seed in seeds:
                key = (str(report["spec_hash"]), seed, int(extra["stop_at"]))
                row: dict[str, Any] = {
                    "spec_index": index,
                    "spec_hash": key[0],
                    "seed": seed,
                    "stop_at": key[2],
                }
                target = self._dedup_target(ep, key) if dedup else None
                if target is not None and extra.get("checkpoints") and not target.checkpoints:
                    target = None  # it keeps no weights: run the job again, with checkpoints
                if target is not None:
                    rows.append(
                        row
                        | {
                            "job_id": target.job_id,
                            "status": target.status,
                            "dedup_of": target.job_id,
                        }
                    )
                    continue
                if dedup and key in batch:
                    rows.append(
                        row | {"job_id": batch[key], "status": "queued", "dedup_of": batch[key]}
                    )
                    continue
                job_id = self._new_id(prefix, taken)
                taken.add(job_id)
                batch[key] = job_id
                if content_key is None:
                    content_key = spec_key(spec)
                    used[content_key] = spec
                new.append(
                    {
                        "job_id": job_id,
                        "spec_key": content_key,
                        "spec_hash": key[0],
                        "params": report["params"],
                        "flops_ratio": report.get("flops_ratio"),
                        "est_seconds": report.get("est_seconds"),
                        "seed": seed,
                        **extra,
                    }
                )
                rows.append(row | {"job_id": job_id, "status": "queued"})
        return rows, new, used

    def _submitted_event(
        self, ep: Episode, new: list[dict[str, Any]], used: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        """The jobs_submitted event for `_plan`'s new records: it carries only the specs this
        episode has not stored yet, so each distinct spec is logged once per episode."""
        fresh = {k: s for k, s in used.items() if not self._state.has_spec(ep.episode_id, k)}
        return {"type": "jobs_submitted", "episode_id": ep.episode_id, "specs": fresh, "jobs": new}

    def _check_job_budget(
        self, ep: Episode, new: list[dict[str, Any]], used: dict[str, dict[str, Any]]
    ) -> None:
        """409 if `new` would take the episode past its queue, total-job or spec-bytes limit.
        Cancelled jobs count towards max_jobs; deduplicated rows create no job. 409, not 429: the
        refusal lasts until jobs finish, so clients must not retry it as a transient overload."""
        config, state = self.config, self._state
        queued = sum(state.jobs[i].episode_id == ep.episode_id for i in state.queued)
        if queued + len(new) > config.max_queued:
            raise BrokerError(
                409, f"queue limit: {queued} queued + {len(new)} new > {config.max_queued}"
            )
        total = len(ep.job_ids)
        if total + len(new) > config.max_jobs:
            raise BrokerError(
                409,
                f"job limit: {total} jobs in this episode (cancelled included) + {len(new)} new "
                f"> {config.max_jobs}",
            )
        stored = state.spec_bytes.get(ep.episode_id, 0)
        added = sum(json_size(s) for k, s in used.items() if not state.has_spec(ep.episode_id, k))
        if stored + added > config.max_spec_bytes:
            raise BrokerError(
                409,
                f"spec storage limit: this episode's distinct specs take {stored:,} bytes + "
                f"{added:,} new > {config.max_spec_bytes:,}",
            )

    def _dedup_target(self, ep: Episode, key: tuple[str, int, int]) -> Job | None:
        own = self._state.dedup_target(ep.episode_id, key)
        return own or self._state.dedup_target(REF_EPISODE_PREFIX + ep.task, key)

    def _wait_for(
        self, job_ids: list[str], wait_all: bool, timeout: float, render: Callable[[Job], Any]
    ) -> dict[str, Any]:
        """Block (lock released) until one / all of `job_ids` are terminal or `timeout` passes."""
        end = time.monotonic() + timeout

        def finished() -> list[str]:
            return [
                i for i in job_ids if (j := self._state.jobs.get(i)) is None or j.status in TERMINAL
            ]

        with self._cond:
            while True:
                done = finished()
                complete = len(done) == len(job_ids) if wait_all else bool(done) or not job_ids
                remaining = end - time.monotonic()
                if complete or remaining <= 0:
                    break
                self._cond.wait(remaining)
            done_set = set(done)
            return {
                "finished": [render(self._state.jobs[i]) for i in done if i in self._state.jobs],
                "pending": [i for i in job_ids if i not in done_set],
                "timed_out": not complete,
            }

    def _request_cancel(
        self, targets: list[str], reason: str, skipped: list[dict[str, Any]], stopping: list[str]
    ) -> dict[str, Any]:
        """{cancelled: accepted ids, stopping: the accepted ids whose run is still being stopped
        (their slot frees when the run is gone), skipped: [{job_id, status}] already finished}."""
        if targets:
            event = {"type": "cancel_requested", "job_ids": targets, "reason": reason}
            self._emit(event, self._clock())
        jobs = self._state.jobs
        stopping = stopping + [i for i in targets if jobs[i].status not in TERMINAL]
        return {
            "cancelled": stopping + [i for i in targets if jobs[i].status in TERMINAL],
            "stopping": stopping,
            "skipped": skipped,
        }
