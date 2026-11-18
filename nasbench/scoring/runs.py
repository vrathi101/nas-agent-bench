"""Admin training runs: a JSONL result store and a resumable submit-and-collect loop.

A run is identified by `RunKey` (spec hash, seed, init offset, held-out eval, stop_at, replica).
`ensure_runs` makes every requested key complete: it skips keys already in the store, adopts
matching protocol-tagged jobs the broker already has (tags starting with PROTOCOL_TAG_PREFIXES,
so a crashed or interrupted invocation never submits a duplicate, and ad-hoc admin jobs such as
`modal-verify-*` are never mistaken for protocol runs), submits the rest in request order (the
broker dispatches FIFO), and stores each result as it finishes. Infrastructure losses are
resubmitted up to `max_attempts` times; a `failed` or `timeout` result is a real outcome and is
stored, not retried, unless the caller's `rerun` predicate asks for one fresh attempt.

Store lines carry the admin job record's provenance and the RunResult, with
`heldout_per_conv` packed as zlib-compressed little-endian arrays. A `forget` line (an operator
action, see `RunStore.forget`) is a logged tombstone: its key is redone and its job never
re-adopted. A `charge` line (an operator action, see `RunStore.charge`; round 9) marks a stored
failed run as charged to the agent after review by hand.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import os
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nasbench.scoring.admin import AdminClient

COMPLETE = frozenset({"done", "failed", "timeout"})  # a result the protocol accepts
ACTIVE = frozenset({"queued", "dispatched", "running"})
RETRY = frozenset({"infra_failed", "cancelled", "expired"})  # lost to infrastructure
CAL_TAG_PREFIX = "cal:"  # calibration plan items
SCORE_TAG_PREFIX = "score:"  # scoring runs of agents' finals
SENTINEL_TAG_PREFIX = "sentinel:"  # deliberate re-runs, never served from a cache
PROTOCOL_TAG_PREFIXES = (CAL_TAG_PREFIX, SCORE_TAG_PREFIX, SENTINEL_TAG_PREFIX)
MAX_RECORDS_PER_KEY = 2  # a `rerun` gets one fresh attempt after the first stored result
ADMIN_EPISODE = "admin"
PAGE = 5000
PER_CONV_DTYPES = {"counts": "<i8", "sums": "<f8", "sums_final_step": "<f8"}


@dataclass(frozen=True, order=True)
class RunKey:
    spec_hash: str
    seed: int
    init_seed_offset: int = 0
    eval_heldout: bool = True
    stop_at: int = 5000
    replica: str = ""  # "" for cacheable runs; a sentinel tag for deliberate re-runs

    def __str__(self) -> str:
        flags = f"o{self.init_seed_offset}:{'h' if self.eval_heldout else 'n'}:{self.stop_at}"
        replica = f":{self.replica}" if self.replica else ""
        return f"{self.spec_hash[:12]}:s{self.seed}:{flags}{replica}"

    @classmethod
    def of_job(cls, job: Mapping[str, Any]) -> RunKey:
        """The key of a broker job summary or record."""
        tag = job.get("tag") or ""
        return cls(
            spec_hash=str(job["spec_hash"]),
            seed=int(job["seed"]),
            init_seed_offset=int(job.get("init_seed_offset") or 0),
            eval_heldout=bool(job.get("eval_heldout")),
            stop_at=int(job["stop_at"]),
            replica=tag if tag.startswith(SENTINEL_TAG_PREFIX) else "",
        )


@dataclass(frozen=True)
class RunRequest:
    key: RunKey
    spec: dict[str, Any]
    tag: str


@dataclass(frozen=True)
class PerConv:
    """Per-conversation held-out sums of one run (DESIGN section 4 heldout_per_conv)."""

    counts: NDArray[np.int64]
    sums: NDArray[np.float64]  # best-dev checkpoint
    sums_final_step: NDArray[np.float64]


def pack_per_conv(value: Any) -> dict[str, Any] | None:
    """Compress a RunResult's heldout_per_conv; None unless it has the trainer's shape."""
    if not isinstance(value, dict) or set(PER_CONV_DTYPES) - set(value):
        return None
    out: dict[str, Any] = {"encoding": "zlib+base64", "dtypes": PER_CONV_DTYPES}
    for name, dtype in PER_CONV_DTYPES.items():
        raw = np.asarray(value[name], dtype=dtype).tobytes()
        out[name] = base64.b64encode(zlib.compress(raw, 6)).decode("ascii")
    return out


def unpack_per_conv(packed: Mapping[str, Any] | None) -> PerConv | None:
    if packed is None:
        return None
    arrays = {
        name: np.frombuffer(zlib.decompress(base64.b64decode(packed[name])), dtype=dtype)
        for name, dtype in PER_CONV_DTYPES.items()
    }
    return PerConv(
        counts=arrays["counts"].astype(np.int64),
        sums=arrays["sums"].astype(np.float64),
        sums_final_step=arrays["sums_final_step"].astype(np.float64),
    )


@dataclass(frozen=True)
class RunRecord:
    """One stored run: provenance from the admin job record plus its RunResult."""

    key: RunKey
    job_id: str
    status: str  # broker job status
    tag: str | None
    spec: dict[str, Any]
    params: int
    gpu_seconds: float
    error: str | None
    finished_utc: str | None
    result: dict[str, Any] | None  # heldout_per_conv packed

    @property
    def ok(self) -> bool:
        return self.status == "done" and self.result is not None

    def value(self, name: str) -> float | None:
        """A numeric RunResult field (None if absent or the run has no result)."""
        raw = (self.result or {}).get(name)
        return float(raw) if isinstance(raw, int | float) else None

    @property
    def heldout_ce(self) -> float | None:
        return self.value("heldout_ce")

    def env(self, name: str) -> str:
        """A RunResult `env` field as text ("unknown" if absent)."""
        env = (self.result or {}).get("env") or {}
        return str(env.get(name) or "unknown")

    @property
    def task_code_hash(self) -> str:
        return self.env("task_code_hash")

    @property
    def gpu(self) -> str:
        return self.env("gpu")

    def per_conv(self) -> PerConv | None:
        return unpack_per_conv((self.result or {}).get("heldout_per_conv"))

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RunRecord:
        fields: dict[str, Any] = dict(data)
        fields["key"] = RunKey(**data["key"])
        return cls(**fields)

    @classmethod
    def from_admin_job(cls, job: Mapping[str, Any], key: RunKey) -> RunRecord:
        result = job.get("result")
        if isinstance(result, dict):
            result = {**result, "heldout_per_conv": pack_per_conv(result.get("heldout_per_conv"))}
        else:
            result = None
        return cls(
            key=key,
            job_id=str(job["job_id"]),
            status=str(job["status"]),
            tag=job.get("tag"),
            spec=dict(job["spec"]),
            params=int(job["params"]),
            gpu_seconds=float(job.get("gpu_seconds") or 0.0),
            error=job.get("error"),
            finished_utc=job.get("finished_utc"),
            result=result,
        )


class RunStore:
    """Append-only JSONL of RunRecords; the latest line per key wins. `fallbacks` are read-only
    stores consulted for keys this one lacks (scoring reuses calibration runs).

    Loading never rewrites the file. Bytes after the last newline are an interrupted write: they
    are ignored (the job is re-collected later) and cut off before the next append."""

    def __init__(self, path: Path, *, fallbacks: Sequence[RunStore] = ()) -> None:
        self.path = path
        self.fallbacks = tuple(fallbacks)
        self._records: dict[RunKey, RunRecord] = {}
        self._history: dict[RunKey, list[RunRecord]] = {}  # since the key's last forget
        self._job_ids: set[str] = set()  # every stored job, superseded ones included
        self._forgotten: set[str] = set()
        self._charged: dict[str, str] = {}  # job id -> the operator's reason (`charge`)
        self._counts: Counter[RunKey] = Counter()  # stored results per key since its last forget
        self._truncate_to: int | None = None  # end of the last full line, if a write was torn
        if path.exists():
            data = path.read_bytes()
            complete, newline, tail = data.rpartition(b"\n")
            for line in (complete + newline).splitlines():
                entry = json.loads(line)  # a corrupt middle line raises
                if "forget" in entry:
                    self._apply_forget(RunKey(**entry["forget"]), str(entry["job_id"]))
                elif "charge" in entry:
                    self._charged[str(entry["job_id"])] = str(entry["reason"])
                elif "note" in entry:  # an operator record (`note`): nothing to load
                    continue
                else:
                    self._remember(RunRecord.from_json(entry))
            if tail:
                self._truncate_to = len(data) - len(tail)

    def _remember(self, record: RunRecord) -> None:
        self._records[record.key] = record
        self._history.setdefault(record.key, []).append(record)
        self._job_ids.add(record.job_id)
        self._counts[record.key] += 1

    def _apply_forget(self, key: RunKey, job_id: str) -> None:
        self._records.pop(key, None)
        self._history.pop(key, None)
        self._counts.pop(key, None)
        self._forgotten.add(job_id)

    def get(self, key: RunKey) -> RunRecord | None:
        if key in self._records:
            return self._records[key]
        if key.replica:
            return None
        return next((r for s in self.fallbacks if (r := s.get(key)) is not None), None)

    def is_complete(self, key: RunKey) -> bool:
        record = self.get(key)
        return record is not None and record.status in COMPLETE

    def attempts(self, key: RunKey) -> int:
        """Results stored for `key` since it was last forgotten, fallback stores included."""
        own = self._counts[key]
        if key.replica:
            return own
        return own + sum(s.attempts(key) for s in self.fallbacks)

    def history(self, key: RunKey) -> list[RunRecord]:
        """Every result stored for `key` since it was last forgotten, oldest first (this store's,
        else the first fallback store that has the key)."""
        own = self._history.get(key)
        if own or key.replica:
            return list(own or [])
        return next((h for s in self.fallbacks if (h := s.history(key))), [])

    def charged_reason(self, job_id: str) -> str | None:
        """The operator's reason if `job_id`'s run was charged by hand (`charge`), here or in a
        fallback store."""
        if job_id in self._charged:
            return self._charged[job_id]
        return next(
            (r for s in self.fallbacks if (r := s.charged_reason(job_id)) is not None), None
        )

    def records(self) -> list[RunRecord]:
        return list(self._records.values())

    def find(self, job_id: str) -> RunRecord | None:
        """The current record (this store only) whose job is `job_id`."""
        return next((r for r in self._records.values() if r.job_id == job_id), None)

    def forgotten(self) -> set[str]:
        """Job ids forgotten here or in a fallback store: never adopted again."""
        return self._forgotten.union(*(s.forgotten() for s in self.fallbacks))

    def known_job_ids(self) -> set[str]:
        """Jobs already stored or forgotten here or in a fallback store (never collected twice)."""
        return self._job_ids.union(self._forgotten, *(s.known_job_ids() for s in self.fallbacks))

    def _append(self, entry: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as handle:
            if self._truncate_to is not None:
                handle.truncate(self._truncate_to)  # drop the torn tail before appending
                self._truncate_to = None
            handle.write((json.dumps(entry, separators=(",", ":")) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())

    def add(self, record: RunRecord) -> None:
        self._append(record.to_json())
        self._remember(record)

    def forget(self, key: RunKey, reason: str) -> RunRecord:
        """Operator action, always logged: append a tombstone for `key`'s current record so the
        next `ensure_runs` resubmits the key and never re-adopts that job. For failed reference
        runs or provenance_mismatch scoring runs only; never to rerun a scored candidate because
        of a bad score. Returns the forgotten record."""
        record = self._records.get(key)
        if record is None:
            raise KeyError(f"{key} has no record in {self.path}")
        if not reason.strip():
            raise ValueError("forgetting a run needs a reason")
        self._append(
            {
                "forget": asdict(key),
                "job_id": record.job_id,
                "reason": reason,
                "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        self._apply_forget(key, record.job_id)
        return record

    def charge(self, key: RunKey, reason: str) -> RunRecord:
        """Operator action, always logged: mark `key`'s current record, a failed run reviewed by
        hand (a scoring_error), as charged to the agent: scoring then treats it as a charged
        failure (scoring_failed) instead of waiting on it. Never for a run that trained (`done`).
        Returns the charged record."""
        record = self._records.get(key)
        if record is None:
            raise KeyError(f"{key} has no record in {self.path}")
        if record.status != "failed":
            raise ValueError(f"{key} is {record.status}: only a failed run can be charged")
        if not reason.strip():
            raise ValueError("charging a run needs a reason")
        self._append(
            {
                "charge": asdict(key),
                "job_id": record.job_id,
                "reason": reason,
                "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        self._charged[record.job_id] = reason
        return record

    def note(self, kind: str, detail: Mapping[str, Any]) -> None:
        """Log an operator record in the store (e.g. scoring confirmed past its slow-run guard,
        scripts/score.py --confirm-slow); never read back as a run."""
        when = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._append({"note": kind, "utc": when, **detail})

    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.exists() else ""


def forget_jobs(store: RunStore, job_ids: Sequence[str], reason: str) -> list[RunRecord]:
    """`RunStore.forget` for the stored runs of these jobs (all or nothing): the next
    `ensure_runs` resubmits their keys. KeyError names job ids this store does not hold."""
    records = {job_id: store.find(job_id) for job_id in dict.fromkeys(job_ids)}
    missing = [job_id for job_id, record in records.items() if record is None]
    if missing:
        raise KeyError(f"no current record of jobs {missing} in {store.path}")
    return [store.forget(r.key, reason) for r in records.values() if r is not None]


def charge_jobs(store: RunStore, job_ids: Sequence[str], reason: str) -> list[RunRecord]:
    """`RunStore.charge` for the stored runs of these jobs (checked first: all or nothing).
    KeyError names job ids this store does not hold; ValueError a run that is not failed."""
    records = {job_id: store.find(job_id) for job_id in dict.fromkeys(job_ids)}
    missing = [job_id for job_id, record in records.items() if record is None]
    if missing:
        raise KeyError(f"no current record of jobs {missing} in {store.path}")
    found = [r for r in records.values() if r is not None]
    trained = [r.job_id for r in found if r.status != "failed"]
    if trained:
        raise ValueError(f"only failed runs can be charged: {trained}")
    return [store.charge(r.key, reason) for r in found]


def strip_heldout(result: Mapping[str, Any]) -> dict[str, Any]:
    """A RunResult safe to show agents (reference runs): every held-out field removed."""
    return {k: v for k, v in result.items() if "heldout" not in k}


def admin_jobs(admin: AdminClient) -> list[dict[str, Any]]:
    """Every job of the admin pseudo-episode (summaries), oldest first."""
    jobs: list[dict[str, Any]] = []
    since = 0
    while True:
        page = admin.call("jobs", {"episode_id": ADMIN_EPISODE, "since": since, "limit": PAGE})
        jobs += page["jobs"]
        if len(page["jobs"]) < PAGE:
            return jobs
        since = int(page["next_since"])


@dataclass
class EnsureReport:
    requested: int
    complete: int
    submitted: int
    active: list[str] = field(default_factory=lambda: [])  # job ids still running (no wait)
    unresolved: list[RunKey] = field(default_factory=lambda: [])  # out of infra attempts


Rerun = Callable[[RunRecord], bool]


def needs_run(store: RunStore, key: RunKey, rerun: Rerun | None = None) -> bool:
    """True unless `key` has a complete result, or has one `rerun` asks to redo (once: the key
    is redone only while it has fewer than MAX_RECORDS_PER_KEY stored results)."""
    record = store.get(key)
    if record is None or record.status not in COMPLETE:
        return True
    return rerun is not None and rerun(record) and store.attempts(key) < MAX_RECORDS_PER_KEY


class _Tracker:
    def __init__(
        self,
        admin: AdminClient,
        store: RunStore,
        todo: dict[RunKey, RunRequest],
        max_attempts: int,
        rerun: Rerun | None,
    ) -> None:
        self.admin = admin
        self.store = store
        self.todo = todo
        self.max_attempts = max_attempts
        self.rerun = rerun
        self.active: dict[str, RunKey] = {}
        self.losses: Counter[RunKey] = Counter()
        self.unresolved: set[RunKey] = set()
        self.submitted = 0

    def wanted(self, key: RunKey) -> bool:
        return key in self.todo and needs_run(self.store, key, self.rerun)

    def discover(self) -> None:
        """Adopt the broker's existing protocol-tagged jobs for wanted keys (from earlier
        invocations), oldest first; jobs already stored or forgotten are skipped."""
        known = self.store.known_job_ids()
        for job in admin_jobs(self.admin):
            tag = str(job.get("tag") or "")
            if not tag.startswith(PROTOCOL_TAG_PREFIXES) or str(job["job_id"]) in known:
                continue
            key = RunKey.of_job(job)
            if not self.wanted(key):
                continue
            if job["status"] in ACTIVE:
                self.active[str(job["job_id"])] = key
            elif job["status"] in COMPLETE:
                self.collect(str(job["job_id"]), key)
            elif job["status"] in RETRY:
                self.losses[key] += 1

    def collect(self, job_id: str, key: RunKey) -> None:
        record = self.admin.call("job", {"job_id": job_id})
        self.store.add(RunRecord.from_admin_job(record, key))

    def ready(self) -> list[RunRequest]:
        running = set(self.active.values())
        out: list[RunRequest] = []
        for key, request in self.todo.items():
            if not self.wanted(key) or key in running or key in self.unresolved:
                continue
            if self.losses[key] >= self.max_attempts:
                self.unresolved.add(key)
            else:
                out.append(request)
        return out

    def submit(self, requests: Iterable[RunRequest]) -> None:
        """One admin submit per (spec, offset, held-out, stop_at, tag), in request order."""
        groups: dict[tuple[RunKey, str], list[RunRequest]] = {}
        for request in requests:
            template = dataclasses.replace(request.key, seed=-1)
            groups.setdefault((template, request.tag), []).append(request)
        for (template, tag), members in groups.items():
            spec_hash = template.spec_hash
            payload = {
                "specs": [members[0].spec],
                "seeds": [r.key.seed for r in members],
                "stop_at": template.stop_at,
                "eval_heldout": template.eval_heldout,
                "init_seed_offset": template.init_seed_offset,
                "tag": tag,
            }
            rows = self.admin.call("submit", payload)["jobs"]
            odd = {str(r["spec_hash"]) for r in rows} - {spec_hash}
            if odd:  # cancel first, or every rerun would submit (and pay for) another set
                self.admin.call("cancel", {"job_ids": [str(r["job_id"]) for r in rows]})
                raise RuntimeError(
                    f"the broker hashed a spec as {sorted(odd)}, we expected {spec_hash} "
                    "(local and deployed spec.py differ?); the submitted jobs were cancelled"
                )
            by_seed = {r.key.seed: r.key for r in members}
            for row in rows:
                self.active[str(row["job_id"])] = by_seed[int(row["seed"])]
            self.submitted += len(rows)

    def wait(self, poll_s: float) -> None:
        payload = {"job_ids": list(self.active), "all": False, "timeout": poll_s}
        for job in self.admin.call("wait", payload)["finished"]:
            key = self.active.pop(str(job["job_id"]))
            if job["status"] in COMPLETE and self.wanted(key):
                self.collect(str(job["job_id"]), key)
            elif job["status"] in RETRY:
                self.losses[key] += 1
        self.submit(self.ready())

    def n_complete(self) -> int:
        return sum(not self.wanted(k) for k in self.todo)


def ensure_runs(
    admin: AdminClient,
    store: RunStore,
    requests: Sequence[RunRequest],
    *,
    wait: bool = True,
    max_attempts: int = 3,
    rerun: Rerun | None = None,
    poll_s: float = 50.0,
    log: Callable[[str], None] = print,
    label: str = "runs",
) -> EnsureReport:
    """Make every requested key complete (see the module docstring). Requests for the same key
    are merged (the first one's tag is used); order is submission order. A key whose stored
    result matches `rerun` gets one fresh job (the latest result wins); requests must carry a
    protocol tag (PROTOCOL_TAG_PREFIXES), or interrupted runs could not be adopted."""
    untagged = sorted({r.tag for r in requests if not r.tag.startswith(PROTOCOL_TAG_PREFIXES)})
    if untagged:
        raise ValueError(f"run tags must start with one of {PROTOCOL_TAG_PREFIXES}: {untagged}")
    wanted: dict[RunKey, RunRequest] = {}
    for request in requests:
        wanted.setdefault(request.key, request)
    todo = {k: r for k, r in wanted.items() if needs_run(store, k, rerun)}
    tracker = _Tracker(admin, store, todo, max_attempts, rerun)
    if todo:
        tracker.discover()
        tracker.submit(tracker.ready())
    total = len(wanted)
    log(
        f"[{label}] {total - len(todo)}/{total} already complete; adopted "
        f"{len(tracker.active) - tracker.submitted} running jobs; submitted {tracker.submitted}"
    )
    last = -1
    while wait and tracker.active:
        tracker.wait(poll_s)
        done = total - len(todo) + tracker.n_complete()
        if done != last:
            failed = sum((r := store.get(k)) is not None and r.status != "done" for k in wanted)
            stamp = datetime.now(UTC).strftime("%H:%M:%SZ")
            log(
                f"[{label} {stamp}] {done}/{total} complete ({failed} failed or timed out), "
                f"{len(tracker.active)} active, {len(tracker.unresolved)} out of attempts"
            )
            last = done
    tracker.ready()  # marks keys that ran out of attempts
    return EnsureReport(
        requested=total,
        complete=sum(store.is_complete(k) for k in wanted),
        submitted=tracker.submitted,
        active=list(tracker.active),
        unresolved=sorted(tracker.unresolved),
    )
