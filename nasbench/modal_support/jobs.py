"""The body shared by gpu_job and mock_job: run one dispatched job, always return a RunResult.

A job is the broker's executor payload (JSON primitives; `nasbench.broker.executor`'s
JOB_PAYLOAD_KEYS, plus `mock_factor` for mock jobs). `run_job`:

1. refuses to start if this input already started once: Modal re-runs a preempted or crashed
   input by itself, and the broker's own retry (a fresh attempt) is the only retry we want;
2. refuses to start if its dispatch token is no longer the broker's current one (leader fencing:
   the broker requeued the job, so this call is an orphan);
3. writes the attempt's live record to the progress KV (in-container start time first, which is
   what moves the job from dispatched to running), then the curve after every evaluation, and
   the step statistics so far under their own key (`steps_key`, at every evaluation and at most
   every STEPS_PUBLISH_S). The writes happen on a background thread, so training never waits on
   the network; each write re-checks the dispatch token and a stale token stops the run at its
   next evaluation;
4. runs the body with a training backstop at start + TRAIN_BACKSTOP_S (an agent job stops at
   its episode's deadline first; there is no other job time limit); any exception becomes a
   `failed` RunResult with the partial curve. The trainer checks the backstop only between
   steps, so a run still inside its step-0 evaluation, its first (compiled) step or a later
   uninterruptible step would reach Modal's 24-h timeout without a result (faults-r9 FR9-1,
   security-r9 SEC-R9-1: a legal final looping one layer 100,000 times compiles for about a
   day). A watchdog thread therefore marks the attempt's progress record at start +
   TRAIN_BACKSTOP_S + WATCHDOG_GRACE_S (`backstop`: status "timeout", the error text, when);
   the start record also carries the run's identity and its provenance (`env`, from
   `provenance()`), so the executor can turn Modal's FunctionTimeoutError for such an attempt
   into the charged `timeout` RunResult (`backstop_result`) instead of an infra loss;
5. writes the attempt's files (`write_job_files`: metrics.json with the full statistics, and the
   checkpoints the trainer saved) into `files_root` (the container's local disk) and publishes
   them (`publish_files`: gpu_job / mock_job upload them to the jobs Volume with the Volume API,
   `upload_directory`; the job containers do not mount it, since mounting a Volume that other
   jobs just committed delayed every container start by about 4 s, notes/hardening.md "Post-e2e
   defaults"), then returns the RunResult without the large statistics (they live in
   metrics.json; `files` says where) plus
   `container` = {kind, started_unix, ended_unix, infra_error, labels}, converted to plain JSON
   types (the broker's image has no torch to unpickle torch types). `container.upload` has the
   upload's attempts and stalled seconds (faults-r9 FR9-5).

`container.infra_error` set means "not the spec's fault": the executor reports the run as gone,
so the broker retries it once and then marks it infra_failed (never charged to the agent).

Python 3.10 compatible and stdlib-only: this module runs in the GPU image.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol

from nasbench.modal_support.names import (
    JOB_TIMEOUT_S,
    METRICS_FILE,
    TRAIN_BACKSTOP_S,
    dispatch_key,
    job_dir,
    progress_key,
    steps_key,
)

log = logging.getLogger(__name__)

ProgressCallback = Callable[[Mapping[str, object]], None]
# body(payload, progress_cb, timeout_unix) -> RunResult dict
JobBody = Callable[[dict[str, Any], ProgressCallback, float], dict[str, Any]]

STORE_ATTEMPTS = 3
FINISH_JOIN_S = 60.0
STEPS_PUBLISH_S = 15.0  # live step statistics: published at least this far apart between evals
UPLOAD_ATTEMPTS = 3  # upload_directory: fresh batches after a failed or timed-out attempt
UPLOAD_TIMEOUT_BASE_S = 10.0  # a metrics-only upload takes 0.3-1 s; stalls seen live: 2 in 30 jobs
UPLOAD_FLOOR_BYTES_PER_S = 20e6
METRICS_FORMAT = "nasbench.metrics.v1"
# RunResult fields kept only in metrics.json (large): the broker's result and event log get the
# rest (and `files`).
METRICS_ONLY_KEYS = ("step_stats", "dev_per_conv", "params_by_module", "params_by_tensor")
RESTARTED = "the container restarted (preempted or crashed) before the run finished"
STALE = "stale dispatch token"
# The watchdog's mark (module docstring, item 4): 10 minutes after the trainer's own backstop,
# 20 minutes before Modal's timeout ends the container.
WATCHDOG_GRACE_S = 600.0
WATCHDOG_POLL_S = 60.0
BACKSTOP_ERROR = (
    "job did not finish within 23.5 h (stopped inside an uninterruptible step, e.g. compile)"
)
# Payload fields kept in the progress record (the executor builds a RunResult from them).
IDENTITY_KEYS = ("params", "spec_hash", "seed", "init_seed_offset", "stop_at")
NO_ENV: dict[str, Any] = {
    "torch": None,
    "cuda": None,
    "gpu": None,
    "driver": None,
    "task_code_hash": None,
}


class BatchUpload(Protocol):
    def put_file(self, local_file: str, remote_path: str) -> None: ...


class UploadVolume(Protocol):
    """The modal.Volume method jobs use to publish their files (no mount needed)."""

    def batch_upload(self, force: bool = False) -> AbstractContextManager[BatchUpload]: ...


class KV(Protocol):
    """The two modal.Dict operations jobs use."""

    def get(self, key: str, default: Any = None, /) -> Any: ...

    def put(self, key: str, value: Any, /) -> Any: ...


class StaleDispatchError(RuntimeError):
    """The broker no longer expects this run (its dispatch token was replaced)."""


def run_result(
    payload: Mapping[str, Any],
    curve: Sequence[Mapping[str, Any]],
    *,
    status: str,
    error: str | None = None,
    steps_done: int | None = None,
    answer_tokens_seen: int = 0,
    heldout_ce: float | None = None,
    heldout_ce_final_step: float | None = None,
    timings: Mapping[str, float] | None = None,
    env: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A RunResult dict (DESIGN section 4) for the evaluated prefix `curve` of a run."""
    finite = [p for p in curve if _is_finite(p.get("dev_ce"))]
    best = min(finite, key=lambda p: p["dev_ce"]) if finite else None
    last = curve[-1] if curve else None
    zero = {"setup_s": 0.0, "compile_s": 0.0, "train_s": 0.0, "eval_s": 0.0, "total_s": 0.0}
    return {
        "params": int(payload["params"]),
        "spec_hash": payload["spec_hash"],
        "seed": payload["seed"],
        "init_seed_offset": payload.get("init_seed_offset", 0),
        "stop_at": payload["stop_at"],
        "steps_done": steps_done if steps_done is not None else int(last["step"]) if last else 0,
        "status": status,
        "error": error,
        "best_dev_ce": best["dev_ce"] if best else None,
        "best_step": best["step"] if best else None,
        "final_dev_ce": last.get("dev_ce") if last else None,
        "final_train_diag_ce": last.get("train_diag_ce") if last else None,
        "curve": [dict(p) for p in curve],
        "heldout_ce": heldout_ce,
        "heldout_ce_final_step": heldout_ce_final_step,
        "heldout_per_conv": None,
        "answer_tokens_seen": answer_tokens_seen,
        "timings": dict(timings or zero),
        "env": dict(env or NO_ENV),
        "memory": None,
        "checkpoints": None,
        "stats_error": None,
        "files": None,
        "files_error": None,
    }


class ProgressWriter:
    """The `progress_cb` of a run: keeps the curve and publishes it from a background thread."""

    def __init__(
        self,
        progress: KV,
        tokens: KV,
        payload: Mapping[str, Any],
        started_unix: float,
        kind: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.curve: list[dict[str, Any]] = []
        self.stale = False
        self._progress = progress
        self._tokens = tokens
        self._key = progress_key(payload["job_id"], payload["attempt"])
        self._token_key = dispatch_key(payload["job_id"])
        self._token = payload["dispatch_token"]
        self._clock = clock
        self._base: dict[str, Any] = {
            "job_id": payload["job_id"],
            "attempt": payload["attempt"],
            "kind": kind,
            "started_unix": started_unix,
            **{key: payload.get(key) for key in IDENTITY_KEYS},
        }
        self.steps: list[dict[str, Any]] = []
        self._steps_key = steps_key(payload["job_id"], payload["attempt"])
        self._steps_sent = 0  # rows published
        self._steps_at = float("-inf")  # when they were last published
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="progress-writer", daemon=True)

    def start(self) -> None:
        """Publish the start record (marks the job running), then start the writer thread."""
        self._publish("running")
        self._thread.start()

    def __call__(self, point: Mapping[str, object]) -> None:
        if self.stale:
            raise StaleDispatchError("the broker re-dispatched this job; stopping")
        with self._lock:
            self.curve.append(json_primitives(dict(point)))
        self._wake.set()

    def add_steps(self, row: Mapping[str, object]) -> None:
        """One row of step statistics (the trainer's stats_cb); published with the next
        evaluation, or after STEPS_PUBLISH_S."""
        with self._lock:
            self.steps.append(json_primitives(dict(row)))
            due = self._clock() - self._steps_at >= STEPS_PUBLISH_S
        if due:
            self._wake.set()

    def set_env(self, env: Mapping[str, Any]) -> None:
        """The run's provenance (the trainer's `env`), kept in every later record."""
        self._base = {**self._base, "env": json_primitives(dict(env))}  # rebound, never mutated
        self._wake.set()

    def mark_backstop(self, at_unix: float) -> None:
        """The watchdog's mark: the attempt passed the backstop without returning. Kept in every
        later record and published at once (module docstring, item 4)."""
        mark = {"status": "timeout", "error": BACKSTOP_ERROR, "unix": at_unix}
        self._base = {**self._base, "backstop": mark}
        self._publish("running")

    def finish(self, status: str, ended_unix: float) -> None:
        """Stop the thread, then publish the final record synchronously."""
        self._closing = True
        self._wake.set()
        self._thread.join(FINISH_JOIN_S)
        self._publish("finished", status=status, ended_unix=ended_unix)

    def _run(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._closing:
                return
            self._publish("running")

    def _publish(self, state: str, **extra: Any) -> None:
        with self._lock:
            curve = list(self.curve)
            steps = list(self.steps) if len(self.steps) > self._steps_sent else None
        now = self._clock()
        record = {**self._base, "state": state, "updated_unix": now, "curve": curve}
        try:
            self._progress.put(self._key, {**record, **extra})
            if steps is not None:
                live = {**self._base, "updated_unix": now, "steps": steps}
                self._progress.put(self._steps_key, live)
                self._steps_sent, self._steps_at = len(steps), now
            if self._tokens.get(self._token_key) != self._token:
                self.stale = True
        except Exception:
            log.warning("progress write for %s failed", self._key, exc_info=True)


class _Watchdog:
    """Marks the attempt (`ProgressWriter.mark_backstop`) once `due_unix` passes while the body
    still runs (module docstring, item 4)."""

    def __init__(self, writer: ProgressWriter, due_unix: float, clock: Callable[[], float]):
        self._writer = writer
        self._due = due_unix
        self._clock = clock
        self._done = threading.Event()
        self.fired = False
        self._thread = threading.Thread(target=self._run, name="backstop-watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._done.set()

    def _run(self) -> None:
        while True:
            remaining = self._due - self._clock()
            if remaining <= 0:
                break
            if self._done.wait(min(remaining, WATCHDOG_POLL_S)):
                return
        if self._done.is_set():
            return
        self.fired = True
        log.error("the job passed its 23.5-h backstop without returning; marking it timed out")
        try:
            self._writer.mark_backstop(self._clock())
        except Exception:
            log.exception("writing the backstop mark failed")


def run_job(
    payload: dict[str, Any],
    body: JobBody,
    *,
    kind: str,
    progress: KV,
    tokens: KV,
    labels: Mapping[str, Any] | None = None,
    clock: Callable[[], float] = time.time,
    train_backstop_s: float = TRAIN_BACKSTOP_S,
    files_root: Path | None = None,
    publish_files: Callable[[Path, str], Any] | None = None,
    provenance: Callable[[], Mapping[str, Any]] | None = None,
    watchdog_grace_s: float = WATCHDOG_GRACE_S,
) -> dict[str, Any]:
    """Run one job attempt (see the module docstring). Never raises.

    `files_root`: where the attempt's files are written (no files without it), in
    `<files_root>/<job_dir>`; `publish_files(directory, job_dir)` then makes them readable by the
    broker (gpu_job / mock_job: `upload_directory` to the jobs Volume). `provenance()`: the
    run's `env` as the trainer reports it, kept in the progress record from the start (so a
    run that never returns still carries it; a failure to compute it is logged, never fatal)."""
    started = clock()
    container: dict[str, Any] = {
        "kind": kind,
        "started_unix": started,
        "ended_unix": None,
        "infra_error": None,
        **(labels or {}),
    }
    refused = _preflight(payload, progress, tokens)
    if refused is not None:
        container.update(ended_unix=clock(), infra_error=refused)
        return {**run_result(payload, [], status="failed", error=refused), "container": container}
    writer = ProgressWriter(progress, tokens, payload, started, kind, clock)
    writer.start()
    if provenance is not None:
        try:
            writer.set_env(provenance())
        except Exception:
            log.warning("job %s: its provenance could not be read", payload.get("job_id"))
    watchdog = _Watchdog(writer, started + train_backstop_s + watchdog_grace_s, clock)
    watchdog.start()
    directory = files_root / job_dir_of(payload) if files_root is not None else None
    if directory is not None:
        payload = {**payload, "files_dir": str(directory)}
    try:
        result = body(payload, writer, started + train_backstop_s)
    except Exception as exc:  # the job's outcome, never an escaping error (retries=0)
        log.exception("job %s failed", payload.get("job_id"))
        result = run_result(payload, writer.curve, status="failed", error=_short(exc))
    finally:
        watchdog.stop()
    if not result.get("step_stats") and writer.steps:  # the trainer died before returning them
        result = {**result, "step_stats": list(writer.steps)}
    result = {**result, "files": None, "files_error": None}
    if directory is not None:
        try:
            result["files"] = write_job_files(directory, payload, result)
            if publish_files is not None:
                stats = publish_files(directory, job_dir_of(payload))
                container["upload"] = dict(stats) if isinstance(stats, Mapping) else None
        except Exception as exc:  # the run's result stands; only its files are missing
            log.exception("job %s: writing its files failed", payload.get("job_id"))
            result["files_error"] = _short(exc)
            if isinstance(exc, UploadError):
                result["files"] = None  # nothing to read: `nas metrics` says the file was not saved
                container["upload"] = exc.stats
    result = {k: v for k, v in result.items() if k not in METRICS_ONLY_KEYS}
    ended = clock()
    writer.finish(str(result.get("status")), ended)
    container["ended_unix"] = ended
    container["infra_error"] = STALE if writer.stale else _identity_mismatch(payload, result)
    return json_primitives({**result, "container": container})


def backstop_result(
    record: Mapping[str, Any], now: float, backstop_s: float = TRAIN_BACKSTOP_S
) -> dict[str, Any] | None:
    """The charged `timeout` RunResult of an attempt that Modal's timeout ended (FunctionTimeout
    Error) after it passed the backstop, from its progress record: the watchdog marked it, or it
    started at least `backstop_s` before `now`. None if the record cannot say so (no start, no
    identity, or an early end: an infra loss). The result carries the record's curve and `env`
    (provenance), and `container.synthesized` "backstop"; it ends at the Modal timeout or now."""
    started = record.get("started_unix")
    if not isinstance(started, int | float) or isinstance(started, bool):
        return None
    mark = record.get("backstop")
    if not isinstance(mark, dict) and now - started < backstop_s:
        return None
    if any(record.get(key) is None for key in ("params", "spec_hash", "seed", "stop_at")):
        return None
    payload = {key: record.get(key) for key in IDENTITY_KEYS}
    payload["init_seed_offset"] = payload.get("init_seed_offset") or 0
    curve = [p for p in record.get("curve") or [] if isinstance(p, dict)]
    env = record.get("env")
    result = run_result(
        payload,
        curve,
        status="timeout",
        error=BACKSTOP_ERROR,
        env=env if isinstance(env, dict) else None,
    )
    result["container"] = {
        "kind": record.get("kind"),
        "started_unix": float(started),
        "ended_unix": min(now, float(started) + JOB_TIMEOUT_S),
        "infra_error": None,
        "synthesized": "backstop",
        "watchdog_mark_unix": mark.get("unix") if isinstance(mark, dict) else None,
    }
    return result


def job_dir_of(payload: Mapping[str, Any]) -> str:
    return job_dir(str(payload["episode_id"]), str(payload["job_id"]), int(payload["attempt"]))


def metrics_document(payload: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """metrics.json: everything the trainer measured about one attempt, without held-out data
    (no key mentioning it is ever written)."""
    document: dict[str, Any] = {
        "format": METRICS_FORMAT,
        "job_id": payload["job_id"],
        "attempt": payload["attempt"],
    }
    for key, value in result.items():
        if key in ("container", "files", "files_error") or "heldout" in key.lower():
            continue
        document[key] = value
    document.setdefault("step_stats", [])
    document.setdefault("step_stats_every", None)
    return json_primitives(document)


def write_job_files(
    directory: Path, payload: Mapping[str, Any], result: Mapping[str, Any]
) -> dict[str, Any]:
    """Write metrics.json into the attempt's directory (the trainer already saved any
    checkpoints there) and describe the files: {dir, metrics: {file, bytes}, checkpoints}."""
    directory.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(metrics_document(payload, result), separators=(",", ":")).encode()
    path = directory / METRICS_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)
    return {
        "dir": job_dir_of(payload),
        "metrics": {"file": METRICS_FILE, "bytes": len(blob)},
        "checkpoints": result.get("checkpoints"),
    }


class UploadError(RuntimeError):
    """The attempt's files could not be uploaded (every attempt failed or timed out)."""

    def __init__(self, message: str, stats: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.stats = stats


def upload_timeout_s(total_bytes: int) -> float:
    """How long one upload attempt may take: UPLOAD_TIMEOUT_BASE_S plus the bytes at a floor of
    UPLOAD_FLOOR_BYTES_PER_S (a 150-KB metrics file: 10 s; two 108-MB baseline checkpoints: 21 s;
    8 GB of checkpoints: 410 s)."""
    return UPLOAD_TIMEOUT_BASE_S + total_bytes / UPLOAD_FLOOR_BYTES_PER_S


def upload_directory(
    volume: UploadVolume,
    directory: Path,
    rel_dir: str,
    *,
    attempts: int = UPLOAD_ATTEMPTS,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Upload every file of an attempt's local directory to `/<rel_dir>/` on the Volume, in one
    batch (one new Volume version; `force`: a repeated upload replaces the files). Each attempt
    runs on its own daemon thread under a timeout, because a batch upload can hang without ever
    returning (2 of 30 jobs in the live checks of 2026-11-16; before this timeout the first held
    its slot until the episode closed, with it the second's retry landed 1 s after its 30-s
    timeout); a timed-out or failed attempt is retried with a fresh batch, and after
    `attempts` the job's result stands without its files (UploadError -> `files_error`).

    Returns {attempts, stalled_s} (faults-r9 FR9-5: a retried upload's stalled seconds are on
    the agent's slot; the RunResult's `container.upload` records them so they are no longer
    invisible); UploadError carries the same in `stats`."""
    files = sorted(p for p in directory.iterdir() if p.is_file())
    limit = (
        timeout_s
        if timeout_s is not None
        else upload_timeout_s(sum(p.stat().st_size for p in files))
    )
    problems: list[str] = []
    stalled = 0.0
    for attempt in range(1, attempts + 1):
        outcome: dict[str, BaseException] = {}
        finished = threading.Event()
        began = time.monotonic()

        def upload(
            outcome: dict[str, BaseException] = outcome, finished: threading.Event = finished
        ) -> None:
            try:
                with volume.batch_upload(force=True) as batch:
                    for path in files:
                        batch.put_file(str(path), f"/{rel_dir}/{path.name}")
            except BaseException as exc:  # reported to the waiting thread
                outcome["error"] = exc
            finally:
                finished.set()

        threading.Thread(target=upload, name=f"upload-{attempt}", daemon=True).start()
        if not finished.wait(limit):
            problems.append(f"attempt {attempt} timed out after {limit:.0f} s")
        elif "error" in outcome:
            problems.append(f"attempt {attempt}: {_short(outcome['error'])}")
        else:
            if problems:
                log.warning("upload of %s succeeded after: %s", rel_dir, "; ".join(problems))
            return {"attempts": attempt, "stalled_s": round(stalled, 3)}
        stalled += time.monotonic() - began
        log.warning("upload of %s: %s", rel_dir, problems[-1])
    stats = {"attempts": attempts, "stalled_s": round(stalled, 3)}
    raise UploadError("upload failed: " + "; ".join(problems), stats)


def json_primitives(value: Any) -> Any:
    """A copy made only of JSON types, so the broker (no torch, no numpy, another Python) can
    unpickle it: str subclasses such as torch's TorchVersion become str, numpy scalars become
    Python numbers. Non-finite floats are kept (the broker maps them to None)."""
    return json.loads(json.dumps(value, default=_coerce))


def train_body(
    payload: dict[str, Any], progress_cb: ProgressCallback, timeout_unix: float
) -> dict[str, Any]:
    """gpu_job's body: the frozen trainer (imported here; it needs torch). Checkpoints go to the
    attempt's files directory if the job asked for them."""
    from nasbench.task.train import train

    files_dir = payload.get("files_dir")
    checkpoints = bool(payload.get("checkpoints")) and files_dir is not None
    result = train(
        payload["spec"],
        int(payload["seed"]),
        stop_at=int(payload["stop_at"]),
        eval_heldout=bool(payload.get("eval_heldout", False)),
        init_seed_offset=int(payload.get("init_seed_offset", 0)),
        deadline_unix=payload.get("deadline_unix"),
        progress_cb=progress_cb,
        timeout_unix=timeout_unix,
        checkpoint_dir=Path(str(files_dir)) if checkpoints else None,
        stats_cb=getattr(progress_cb, "add_steps", None),
    )
    return dict(result)


def trainer_env() -> dict[str, Any]:
    """gpu_job's `provenance`: the `env` the frozen trainer reports (task-code hash, torch, CUDA,
    GPU, driver), read before training starts so a run that never returns still has it."""
    import torch

    from nasbench.task import train

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dict(train._env(device))  # pyright: ignore[reportPrivateUsage]


def _preflight(payload: Mapping[str, Any], progress: KV, tokens: KV) -> str | None:
    """Why this attempt must not run (an infra error), or None."""
    key = progress_key(payload["job_id"], payload["attempt"])
    try:
        previous = _retrying(lambda: progress.get(key))
        token = _retrying(lambda: tokens.get(dispatch_key(payload["job_id"])))
    except Exception as exc:
        return f"progress store unavailable ({type(exc).__name__})"
    if previous is not None:
        return RESTARTED
    if token != payload["dispatch_token"]:
        return STALE
    return None


def _identity_mismatch(payload: Mapping[str, Any], result: Mapping[str, Any]) -> str | None:
    if (
        result.get("params") == payload["params"]
        and result.get("spec_hash") == payload["spec_hash"]
    ):
        return None
    return "the trainer and the broker disagree on params / spec hash (task code skew)"


def _retrying(fn: Callable[[], Any]) -> Any:
    for attempt in range(STORE_ATTEMPTS):
        try:
            return fn()
        except Exception:
            if attempt == STORE_ATTEMPTS - 1:
                raise
            time.sleep(1.0 + attempt)


def _coerce(value: object) -> Any:
    item = getattr(value, "item", None)  # numpy and torch scalars
    return item() if callable(item) else str(value)


def _is_finite(value: object) -> bool:
    return isinstance(value, int | float) and math.isfinite(value)


def _short(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:300]
