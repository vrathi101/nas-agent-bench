"""Broker state (episodes, jobs, references, keys) and the event reducer.

Every durable change is an event applied by `State.apply`. Handlers read only the event (its own
`ts`, never a clock), so replaying the event log rebuilds exactly the live state. The one
deliberate exception is the live progress curve of a running job, which is ephemeral (refreshed
by the next poll) and set with `set_live_curve`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from nasbench.broker.common import clip, finite, json_size, spec_key
from nasbench.broker.finals import apply_registration

ADMIN_EPISODE = "admin"
REF_EPISODE_PREFIX = "ref:"

ACTIVE = frozenset({"queued", "dispatched", "running"})
IN_FLIGHT = frozenset({"dispatched", "running"})
TERMINAL = frozenset({"done", "failed", "timeout", "cancelled", "expired", "infra_failed"})
DEDUP_TARGETS = frozenset({"queued", "dispatched", "running", "done"})
PRIORITY_RANK = {"high": 0, "normal": 1}
CURVE_KEYS = ("step", "dev_ce", "train_diag_ce", "train_loss", "elapsed_s")

# RunResult.status -> job status
RESULT_STATUS = {"done": "done", "failed": "failed", "timeout": "timeout", "deadline": "expired"}
# who asked for a cancel -> terminal status once the run is gone
CANCEL_OUTCOME = {
    "agent": "cancelled",
    "admin": "cancelled",
    "close": "cancelled",
    "deadline": "expired",
    "watchdog": "infra_failed",
}

Dirty = set[tuple[str, str]]  # ("key", key hash) / ("dispatch", job id) records to write through
Pool = Literal["gpu", "mock"]  # which slot pool an episode's jobs use


@dataclass
class Episode:
    episode_id: str
    task: str
    slots: int
    started: float
    deadline: float | None  # None: the admin pseudo-episode, which never expires
    param_limit: int | None
    limit_inclusive: bool
    label: str = ""
    model: str = ""
    route: str = ""
    effort: str = ""
    meta: dict[str, Any] = field(default_factory=dict[str, Any])
    idempotency_key: str | None = None
    key_hash: str | None = None  # the agent key's (scope "nas" if key_split, else "all")
    key_split: bool = False  # two keys (hardening key split): also an LLM-only host key
    llm_key_hash: str | None = None  # the host key's (scope "llm"), if key_split
    max_inflight: int = 8
    closed: float | None = None
    close_reason: str | None = None
    deadline_reached: bool = False
    # Ranked final candidates (broker/finals.py): how many the episode may register (its task's
    # at creation; 1 for tasks without a pass rule and for episodes created before ranked
    # finals) and the pass rule's one-sided level they share (None without a pass rule).
    max_candidates: int = 1
    pass_alpha: float | None = None
    candidates: dict[int, dict[str, Any]] = field(default_factory=dict[int, dict[str, Any]])
    finals: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])  # every final_set
    final_clears: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    job_ids: list[str] = field(default_factory=list[str])

    @property
    def final(self) -> dict[str, Any] | None:
        """The main pick: the registered candidate with the lowest rank (None without one)."""
        return self.candidates[min(self.candidates)] if self.candidates else None

    @property
    def is_admin(self) -> bool:
        return self.episode_id == ADMIN_EPISODE

    @property
    def executor(self) -> Pool:
        """The slot pool its jobs use: 'mock' iff meta.executor is "mock" (the rule the Modal
        router uses to pick mock_job); admin and reference jobs are always GPU jobs."""
        return "mock" if self.meta.get("executor") == "mock" else "gpu"

    def is_open(self, now: float) -> bool:
        """Accepts submits / finals and holds a slot reservation."""
        return self.closed is None and (self.deadline is None or now < self.deadline)

    def status(self, now: float) -> str:
        if self.closed is not None:
            return "closed"
        return "active" if self.is_open(now) else "expired"


@dataclass
class Job:
    job_id: str
    episode_id: str  # ADMIN_EPISODE for admin jobs, 'ref:<task>' for reference runs
    spec: dict[str, Any]
    spec_hash: str
    params: int
    flops_ratio: float | None
    est_seconds: float | None
    seed: int
    stop_at: int
    priority: str = "normal"
    tag: str | None = None
    note: str | None = None
    eval_heldout: bool = False
    init_seed_offset: int = 0
    checkpoints: bool = False  # keep the best and final weights (`nas checkpoint`)
    ref_name: str | None = None
    order: int = 0  # global submission order (dispatch FIFO); never shown to agents
    seq: int = 0  # per-episode submission number (agent-visible cursor)
    submitted: float = 0.0
    status: str = "queued"
    attempt: int = 0
    token: str | None = None
    handle: str | None = None
    first_dispatched: float | None = None
    dispatched: float | None = None
    started: float | None = None
    ended: float | None = None
    finished: float | None = None
    finish_seq: int | None = None  # per-episode finish number (ledger cursor)
    cancel_requested: float | None = None
    cancel_reason: str | None = None
    gpu_seconds: float = 0.0
    error: str | None = None
    result: dict[str, Any] | None = None
    curve: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    attempts: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    @property
    def key(self) -> tuple[str, int, int]:
        """Dedup key."""
        return (self.spec_hash, self.seed, self.stop_at)

    @property
    def is_ref(self) -> bool:
        return self.ref_name is not None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def clean_curve(points: Any) -> list[dict[str, Any]]:
    """Keep only the agent-visible numeric fields of each curve point."""
    if not isinstance(points, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for point in points:
        if isinstance(point, dict):
            cleaned.append({k: finite(point[k]) for k in CURVE_KEYS if k in point})
    return cleaned


class State:
    def __init__(self, capacity: int, admin_slots: int, mock_capacity: int) -> None:
        self.capacity = capacity  # GPU slots: admin reservation + GPU episodes
        self.mock_capacity = mock_capacity  # slots of episodes with meta.executor "mock"
        self.episodes: dict[str, Episode] = {
            ADMIN_EPISODE: Episode(
                episode_id=ADMIN_EPISODE,
                task=ADMIN_EPISODE,
                slots=admin_slots,
                started=0.0,
                deadline=None,
                param_limit=None,
                limit_inclusive=True,
            )
        }
        self.jobs: dict[str, Job] = {}
        self.refs: dict[str, dict[str, list[str]]] = {}  # task -> set name -> ref job ids
        self.keys: dict[str, dict[str, Any]] = {}  # key hash -> key record
        self.idempotency: dict[str, str] = {}  # idempotency key -> episode id
        self.audit: list[dict[str, Any]] = []
        self.broker_starts: list[dict[str, Any]] = []  # restarts (replays of a non-empty log)
        # Each distinct spec is stored once (in memory and in the event log): content key ->
        # spec, shared by every job that runs it. Per episode, the keys it stored and their
        # JSON bytes (the agent's spec budget).
        self.specs: dict[str, dict[str, Any]] = {}
        self.spec_bytes: dict[str, int] = {}
        self._episode_specs: dict[str, set[str]] = {}
        self.queued: set[str] = set()
        self.in_flight: set[str] = set()
        self.n_events = 0
        self._dedup: dict[tuple[str, str, int, int], str] = {}
        self._next_order = 1
        self._seqs: dict[str, int] = {}  # episode id -> last submission number
        self._finish_seqs: dict[str, int] = {}  # episode id -> last finish number
        self._handlers: dict[str, Callable[[dict[str, Any]], Dirty]] = {
            "capacity": self._on_capacity,
            "episode_created": self._on_episode_created,
            "key_rotated": self._on_key_rotated,
            "episode_closed": self._on_episode_closed,
            "deadline_reached": self._on_deadline_reached,
            "jobs_submitted": self._on_jobs_submitted,
            "job_dispatched": self._on_job_dispatched,
            "job_handle": self._on_job_handle,
            "job_started": self._on_job_started,
            "cancel_requested": self._on_cancel_requested,
            "job_finished": self._on_job_finished,
            "job_requeued": self._on_job_requeued,
            "final_set": self._on_final_set,
            "final_clear": self._on_final_clear,
            "references_set": self._on_references_set,
            "admin_call": self._on_admin_call,
            "broker_started": self._on_broker_started,
        }

    # ---- queries --------------------------------------------------------------------------

    @property
    def admin(self) -> Episode:
        return self.episodes[ADMIN_EPISODE]

    def episode_jobs(self, episode_id: str) -> Iterator[Job]:
        for job_id in self.episodes[episode_id].job_ids:
            yield self.jobs[job_id]

    def ref_jobs(self, task: str, name: str | None = None) -> Iterator[Job]:
        for set_name, ids in self.refs.get(task, {}).items():
            if name is None or name == set_name:
                yield from (self.jobs[i] for i in ids)

    def dedup_target(self, episode_id: str, key: tuple[str, int, int]) -> Job | None:
        """A queued/dispatched/running/done job of this episode with the same key."""
        job_id = self._dedup.get((episode_id, *key))
        job = self.jobs.get(job_id) if job_id else None
        return job if job is not None and job.status in DEDUP_TARGETS else None

    def pool_capacity(self, pool: Pool) -> int:
        return self.mock_capacity if pool == "mock" else self.capacity

    def reserved_slots(self, now: float, pool: Pool = "gpu") -> int:
        """Slots held in `pool` by open episodes (plus the admin reservation for 'gpu')."""
        return sum(
            ep.slots
            for ep in self.episodes.values()
            if ep.executor == pool and (ep.is_admin or ep.is_open(now))
        )

    def has_spec(self, episode_id: str, key: str) -> bool:
        """Whether the episode already stored the spec with this content key."""
        return key in self._episode_specs.get(episode_id, ())

    def set_live_curve(self, job_id: str, curve: list[dict[str, Any]]) -> None:
        self.jobs[job_id].curve = clean_curve(curve)

    # ---- reducer --------------------------------------------------------------------------

    def apply(self, event: dict[str, Any]) -> Dirty:
        handler = self._handlers.get(event["type"])
        if handler is None:
            raise ValueError(f"unknown event type {event['type']!r}")
        self.n_events += 1
        return handler(event)

    def _on_capacity(self, ev: dict[str, Any]) -> Dirty:
        self.capacity = ev["gpus"]
        self.admin.slots = ev["admin_slots"]
        self.mock_capacity = ev.get("mock_slots", self.mock_capacity)  # absent in older logs
        return set()

    def _on_episode_created(self, ev: dict[str, Any]) -> Dirty:
        ep = Episode(**ev["episode"])
        self.episodes[ep.episode_id] = ep
        if ep.idempotency_key is not None:
            self.idempotency[ep.idempotency_key] = ep.episode_id
        return self._add_keys(ev)

    def _add_keys(self, ev: dict[str, Any]) -> Dirty:
        """The event's key record, and its host key's if the episode's keys are split (events
        written before the key split carry only `key_hash` / `key_record`)."""
        self.keys[ev["key_hash"]] = ev["key_record"]
        dirty: Dirty = {("key", ev["key_hash"])}
        if ev.get("llm_key_hash") is not None:
            self.keys[ev["llm_key_hash"]] = ev["llm_key_record"]
            dirty.add(("key", ev["llm_key_hash"]))
        return dirty

    def _revoke_keys(self, ep: Episode) -> Dirty:
        """Revoke every key the episode holds (both keys when they are split)."""
        dirty: Dirty = set()
        for key_hash in (ep.key_hash, ep.llm_key_hash):
            if key_hash is not None and key_hash in self.keys:
                self.keys[key_hash]["revoked"] = True
                dirty.add(("key", key_hash))
        return dirty

    def _on_key_rotated(self, ev: dict[str, Any]) -> Dirty:
        ep = self.episodes[ev["episode_id"]]
        dirty = self._revoke_keys(ep)
        ep.key_hash = ev["key_hash"]
        ep.llm_key_hash = ev.get("llm_key_hash")
        return dirty | self._add_keys(ev)

    def _on_episode_closed(self, ev: dict[str, Any]) -> Dirty:
        ep = self.episodes[ev["episode_id"]]
        ep.closed = ev["ts"]
        ep.close_reason = ev["reason"]
        dirty = self._revoke_keys(ep)
        return dirty | self._cancel(
            [j.job_id for j in self.episode_jobs(ep.episode_id)], "close", ev
        )

    def _on_deadline_reached(self, ev: dict[str, Any]) -> Dirty:
        ep = self.episodes[ev["episode_id"]]
        ep.deadline_reached = True
        job_ids = [j.job_id for j in self.episode_jobs(ep.episode_id)]
        return self._cancel(job_ids, "deadline", ev)

    def _on_jobs_submitted(self, ev: dict[str, Any]) -> Dirty:
        """`specs` maps content key -> spec for the specs this episode had not stored yet; each
        job record names its spec by `spec_key`. Events written before specs were stored once
        carry the spec inline in every job record instead."""
        ep = self.episodes[ev["episode_id"]]
        for key, spec in (ev.get("specs") or {}).items():
            self._store_spec(ep.episode_id, key, spec)
        for record in ev["jobs"]:
            fields = dict(record)
            if "spec_key" in fields:
                spec = self.specs[fields.pop("spec_key")]
            else:
                inline = fields.pop("spec")
                spec = self._store_spec(ep.episode_id, spec_key(inline), inline)
            seq = self._seqs[ep.episode_id] = self._seqs.get(ep.episode_id, 0) + 1
            job = Job(
                **fields,
                spec=spec,
                episode_id=ep.episode_id,
                order=self._next_order,
                seq=seq,
                submitted=ev["ts"],
            )
            self._next_order += 1
            self.jobs[job.job_id] = job
            ep.job_ids.append(job.job_id)
            self.queued.add(job.job_id)
            self._dedup[(ep.episode_id, *job.key)] = job.job_id
        return set()

    def _store_spec(self, episode_id: str, key: str, spec: dict[str, Any]) -> dict[str, Any]:
        """The pooled copy of `spec` (interned by content key), charged once per episode."""
        stored = self._episode_specs.setdefault(episode_id, set())
        if key not in stored:
            stored.add(key)
            self.spec_bytes[episode_id] = self.spec_bytes.get(episode_id, 0) + json_size(spec)
        return self.specs.setdefault(key, spec)

    def _on_job_dispatched(self, ev: dict[str, Any]) -> Dirty:
        job = self.jobs[ev["job_id"]]
        job.status = "dispatched"
        job.attempt = ev["attempt"]
        job.token = ev["token"]
        job.handle = None
        job.dispatched = ev["ts"]
        if job.first_dispatched is None:
            job.first_dispatched = ev["ts"]
        self.queued.discard(job.job_id)
        self.in_flight.add(job.job_id)
        return {("dispatch", job.job_id)}

    def _on_job_handle(self, ev: dict[str, Any]) -> Dirty:
        job = self.jobs[ev["job_id"]]
        if job.attempt == ev["attempt"] and job.status in IN_FLIGHT:
            job.handle = ev["handle"]
        return set()

    def _on_job_started(self, ev: dict[str, Any]) -> Dirty:
        job = self.jobs[ev["job_id"]]
        if job.status == "dispatched":
            job.status = "running"
            job.started = ev["started"]
        return set()

    def _on_cancel_requested(self, ev: dict[str, Any]) -> Dirty:
        return self._cancel(ev["job_ids"], ev["reason"], ev)

    def _on_job_finished(self, ev: dict[str, Any]) -> Dirty:
        job = self.jobs[ev["job_id"]]
        if job.started is None and ev.get("started") is not None:
            job.started = ev["started"]
        return self._finish(job, ev["status"], ev["ts"], ev)

    def _on_job_requeued(self, ev: dict[str, Any]) -> Dirty:
        job = self.jobs[ev["job_id"]]
        job.attempts.append(
            {
                "attempt": job.attempt,
                "handle": job.handle,
                "dispatched": job.dispatched,
                "started": job.started,
                "reason": ev["reason"],
                "ts": ev["ts"],
            }
        )
        job.status = "queued"
        job.token = job.handle = job.dispatched = job.started = None
        job.curve = []
        self.in_flight.discard(job.job_id)
        self.queued.add(job.job_id)
        return {("dispatch", job.job_id)}

    def _on_final_set(self, ev: dict[str, Any]) -> Dirty:
        ep = self.episodes[ev["episode_id"]]
        ep.candidates = apply_registration(ep.candidates, ev["final"])
        ep.finals.append(ev["final"])
        return set()

    def _on_final_clear(self, ev: dict[str, Any]) -> Dirty:
        ep = self.episodes[ev["episode_id"]]
        ep.candidates.pop(ev["rank"], None)
        ep.final_clears.append({"rank": ev["rank"], "cleared": ev["ts"]})
        return set()

    def _on_references_set(self, ev: dict[str, Any]) -> Dirty:
        task, name = ev["task"], ev["name"]
        ref_episode = REF_EPISODE_PREFIX + task
        sets = self.refs.setdefault(task, {})
        for old_id in sets.pop(name, []):
            old = self.jobs.pop(old_id)
            self._dedup.pop((ref_episode, *old.key), None)
        ids: list[str] = []
        for spec in ev["runs"]:
            job = Job(**spec, episode_id=ref_episode, ref_name=name, submitted=ev["ts"])
            job.status = "done"
            job.finished = ev["ts"]
            job.curve = clean_curve((job.result or {}).get("curve"))
            self.jobs[job.job_id] = job
            self._dedup[(ref_episode, *job.key)] = job.job_id
            ids.append(job.job_id)
        if ids:
            sets[name] = ids
        return set()

    def _on_admin_call(self, ev: dict[str, Any]) -> Dirty:
        self.audit.append({k: v for k, v in ev.items() if k != "type"})
        return set()

    def _on_broker_started(self, ev: dict[str, Any]) -> Dirty:
        keys = ("ts", "epoch", "replayed_events", "last_event_ts", "prev_alive_ts")
        self.broker_starts.append({k: ev.get(k) for k in keys})
        return set()

    # ---- transitions ----------------------------------------------------------------------

    def _cancel(self, job_ids: list[str], reason: str, ev: dict[str, Any]) -> Dirty:
        """Queued jobs end now; in-flight jobs get a cancel request and end when the run is gone."""
        dirty: Dirty = set()
        for job_id in job_ids:
            job = self.jobs[job_id]
            if job.status == "queued":
                dirty |= self._finish(job, CANCEL_OUTCOME[reason], ev["ts"], {})
            elif job.status in IN_FLIGHT and job.cancel_requested is None:
                job.cancel_requested = ev["ts"]
                job.cancel_reason = reason
        return dirty

    def _finish(self, job: Job, status: str, ts: float, ev: dict[str, Any]) -> Dirty:
        """Make the job terminal. Its dispatch token is withdrawn (an orphaned run of it, e.g.
        one whose spawn raised after all, stops at its next token check)."""
        job.status = status
        job.finished = ts
        seq = self._finish_seqs[job.episode_id] = self._finish_seqs.get(job.episode_id, 0) + 1
        job.finish_seq = seq
        self.queued.discard(job.job_id)
        self.in_flight.discard(job.job_id)
        result = ev.get("result")
        if isinstance(result, dict):
            job.result = result
            job.curve = clean_curve(result.get("curve"))
        elif "curve" in ev:
            job.curve = clean_curve(ev["curve"])
        if job.started is not None:
            ended = float(ev.get("ended") or ts)
            job.ended = ended
            job.gpu_seconds = max(0.0, ended - job.started)
        error = ev.get("error") or (result.get("error") if isinstance(result, dict) else None)
        job.error = clip(str(error)) if error else None
        return {("dispatch", job.job_id)} if job.token is not None else set()
