"""How the broker runs jobs: the Executor protocol and a deterministic FakeExecutor.

The broker calls `dispatch(payload) -> handle` (payload and handle are JSON primitives, see
JOB_PAYLOAD_KEYS), then `poll(handle)` every tick until the poll is `finished` or `gone`, and
`cancel(handle)` to stop a run (the run is still busy until a later poll says finished/gone).
The Modal layer implements the same protocol over gpu_job / mock_job FunctionCalls.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from nasbench.broker.common import MAX_STEPS, json_copy
from nasbench.broker.files import MemoryJobFiles
from nasbench.broker.store import KV

PollState = Literal["pending", "running", "finished", "gone"]

JOB_PAYLOAD_KEYS = (
    "job_id",
    "attempt",
    "dispatch_token",  # gpu_job exits unless KV['dispatch:<job_id>'] still equals this
    "episode_id",
    "spec",
    "spec_hash",
    "params",
    "est_seconds",
    "seed",
    "stop_at",
    "eval_heldout",
    "init_seed_offset",
    "deadline_unix",  # None for admin jobs; the job stops itself here (status 'deadline')
    "checkpoints",  # save the best and final weights with the job's files
)

EVAL_EVERY = 250
BASELINE_PARAMS = 27_144_960
# answer tokens of 8 synthetic held-out conversations (the real set is fixed by the task core)
SYNTHETIC_HELDOUT_COUNTS = (1210, 860, 1490, 730, 1120, 1330, 940, 1275)


@dataclass(frozen=True)
class Poll:
    """One observation of a dispatched run.

    pending: accepted but not started. running: started (in-container `started_unix`) with the
    curve so far. finished: `result` is a RunResult dict (DESIGN section 4). gone: the run ended
    without a result (cancelled, container lost); `error` says why.
    """

    state: PollState
    started_unix: float | None = None
    ended_unix: float | None = None
    curve: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    result: dict[str, Any] | None = None
    error: str | None = None


class Executor(Protocol):
    def dispatch(self, payload: dict[str, Any]) -> str: ...

    def poll(self, handle: str) -> Poll: ...

    def cancel(self, handle: str) -> None: ...


def eval_steps(stop_at: int) -> list[int]:
    """Steps at which the trainer evaluates: 0, every 250, and the last step."""
    steps = list(range(0, stop_at, EVAL_EVERY))
    return steps + [stop_at] if stop_at not in steps else steps


def synthetic_curve(
    spec_hash: str, params: int, seed: int, stop_at: int, init_seed_offset: int = 0
) -> list[dict[str, Any]]:
    """A plausible deterministic dev-CE curve: smaller models plateau higher, with seed noise.

    `elapsed_s` is filled in by the caller (it depends on the simulated duration).
    """
    rng = random.Random(f"{spec_hash}:{seed}:{init_seed_offset}")
    floor = 3.42 + 0.05 * math.log(BASELINE_PARAMS / max(params, 1)) + rng.gauss(0.0, 0.015)
    points: list[dict[str, Any]] = []
    for step in eval_steps(stop_at):
        progress = step / MAX_STEPS
        dev = floor + (10.4 - floor) * math.exp(-step / 300) + 0.03 * progress**2
        dev += rng.gauss(0.0, 0.002)
        diag = dev - 1.1 * progress
        points.append(
            {
                "step": step,
                "dev_ce": round(dev, 5),
                "train_diag_ce": round(diag, 5),
                "train_loss": round(diag + 0.05, 5),
                "elapsed_s": 0.0,
            }
        )
    return points


def synthetic_per_conv(heldout_ce: float, final_step_ce: float, key: str) -> dict[str, Any]:
    """A HeldoutPerConv (nasbench/task/train.py) for synthetic runs: per-conversation CE sums
    that vary by conversation but whose token-weighted means are exactly `heldout_ce` and
    `final_step_ce`, so scoring's seed x conversation bootstrap has real arrays to resample."""
    rng = random.Random(key)
    counts = list(SYNTHETIC_HELDOUT_COUNTS)
    weights = [c * max(0.5, 1.0 + 0.2 * rng.gauss(0.0, 1.0)) for c in counts]
    unit = [w / sum(weights) * sum(counts) for w in weights]  # sums to sum(counts)
    return {
        "counts": counts,
        "sums": [u * heldout_ce for u in unit],
        "sums_final_step": [u * final_step_ce for u in unit],
    }


def synthetic_result(
    payload: dict[str, Any],
    curve: list[dict[str, Any]],
    *,
    status: str,
    error: str | None = None,
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """A RunResult dict for `curve` (the evaluated prefix of the run)."""
    best = min(curve, key=lambda p: p["dev_ce"]) if curve else None
    last = curve[-1] if curve else None
    heldout = bool(payload.get("eval_heldout")) and best is not None
    heldout_ce = round(best["dev_ce"] + 0.01, 5) if heldout and best else None
    final_step_ce = round(last["dev_ce"] + 0.01, 5) if heldout and last else None
    per_conv = None
    if heldout_ce is not None and final_step_ce is not None:
        key = f"{payload['spec_hash']}:{payload['seed']}:{payload.get('init_seed_offset', 0)}"
        per_conv = synthetic_per_conv(heldout_ce, final_step_ce, key)
    return {
        "params": payload["params"],
        "spec_hash": payload["spec_hash"],
        "seed": payload["seed"],
        "init_seed_offset": payload.get("init_seed_offset", 0),
        "stop_at": payload["stop_at"],
        "steps_done": last["step"] if last else 0,
        "status": status,
        "error": error,
        "best_dev_ce": best["dev_ce"] if best else None,
        "best_step": best["step"] if best else None,
        "final_dev_ce": last["dev_ce"] if last else None,
        "final_train_diag_ce": last["train_diag_ce"] if last else None,
        "curve": curve,
        "heldout_ce": heldout_ce,
        "heldout_ce_final_step": final_step_ce,
        "heldout_per_conv": per_conv,
        "answer_tokens_seen": 5595 * (last["step"] if last else 0),
        "timings": {
            "setup_s": 6.0,
            "compile_s": 20.0,
            "train_s": max(0.0, duration_s - 26.0),
            "eval_s": 0.0,
            "total_s": duration_s,
        },
        "env": {"torch": "fake", "cuda": "fake", "gpu": "fake", "driver": "fake"},
    }


def synthetic_step_stats(payload: dict[str, Any], steps_done: int) -> list[dict[str, Any]]:
    """Plausible step statistics rows (one per 10 steps, the last possibly shorter) for
    synthetic runs, shaped like nasbench.task.train.StepStats."""
    rows: list[dict[str, Any]] = []
    ends = list(range(10, steps_done + 1, 10))
    if steps_done % 10:
        ends.append(steps_done)
    previous = 0
    for end in ends:
        n = end - previous
        warm = min(1.0, end / 100)
        lr = 1e-3 * warm if end <= 100 else 1e-4 + 9e-4 * 0.5 * (1 + math.cos(math.pi * end / 5000))
        rows.append(
            {
                "step": end,
                "train_loss": round(3.0 + 7.4 * math.exp(-end / 300), 5),
                "grad_norm": round(0.4 + 0.8 * math.exp(-end / 400), 5),
                "grad_norm_max": round(0.5 + 0.9 * math.exp(-end / 400), 5),
                "clipped": n if end <= 50 else 0,
                "lr": lr,
                "step_time_s": 0.019,
                "tokens_per_s": 431157.9,
                "answer_tokens": 5595 * n,
                "elapsed_s": round(30.0 + 0.019 * end, 3),
            }
        )
        previous = end
    return rows


def write_synthetic_files(
    files: MemoryJobFiles, payload: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """Store a synthetic run's metrics.json (and checkpoints, if asked) like
    nasbench.modal_support.jobs.write_job_files, and return its `files` record."""
    rel_dir = f"{payload['episode_id']}/{payload['job_id']}/a{payload['attempt']}"
    checkpoints: dict[str, Any] | None = None
    if payload.get("checkpoints") and result.get("curve"):
        checkpoints = {}
        for which, step in (("best", result["best_step"]), ("final", result["steps_done"])):
            seed = f"{payload['job_id']}:{which}".encode()
            size = min(4 * int(payload["params"]), 5 * 2**20 + 123)
            blob = (hashlib.sha256(seed).digest() * (size // 32 + 1))[:size]
            files.put(rel_dir, f"{which}.pt", blob)
            checkpoints[which] = {
                "file": f"{which}.pt",
                "step": step,
                "bytes": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
            }
    document = {
        "format": "nasbench.metrics.v1",
        "job_id": payload["job_id"],
        "attempt": payload["attempt"],
        **{k: v for k, v in result.items() if "heldout" not in k},
        "step_stats_every": 10,
        "step_stats": synthetic_step_stats(payload, int(result.get("steps_done") or 0)),
        "dev_per_conv": None,
        "checkpoints": checkpoints,
    }
    blob = json.dumps(document).encode()
    files.put(rel_dir, "metrics.json", blob)
    return {
        "dir": rel_dir,
        "metrics": {"file": "metrics.json", "bytes": len(blob)},
        "checkpoints": checkpoints,
    }


FaultKind = Literal["failed", "timeout", "gone", "hang", "dispatch_error"]
FAULT_AT = {"failed": 0.4, "timeout": 0.7, "gone": 0.5}
_END_ERRORS = {"deadline": "stopped at the episode deadline", "timeout": "job time limit reached"}


@dataclass
class _FakeRun:
    payload: dict[str, Any]
    start: float  # executor-clock time the container starts (after cold start)
    overhead_s: float  # simulated seconds before step 0 (setup + compile)
    train_s: float  # simulated seconds for stop_at steps
    speed: float
    fault: FaultKind | None
    cancelled: bool = False
    stale: bool | None = None  # dispatch-token check result, made once at start

    def time_at(self, sim_seconds: float) -> float:
        return self.start + sim_seconds / self.speed

    def end(self) -> tuple[float, str] | None:
        """(simulated seconds after start, end reason) for a run left alone; None: never ends."""
        natural: tuple[float, str] | None = (self.overhead_s + self.train_s, "done")
        if self.fault == "hang":
            natural = None
        elif self.fault in FAULT_AT:
            natural = (self.overhead_s + self.train_s * FAULT_AT[self.fault], self.fault)
        deadline = self.payload.get("deadline_unix")
        if deadline is not None:
            at_deadline = max(0.0, (deadline - self.start) * self.speed)
            if natural is None or at_deadline < natural[0]:
                return (at_deadline, "deadline")
        return natural

    def visible_curve(self, sim_elapsed: float) -> list[dict[str, Any]]:
        p = self.payload
        points = synthetic_curve(
            p["spec_hash"], p["params"], p["seed"], p["stop_at"], p.get("init_seed_offset", 0)
        )
        visible: list[dict[str, Any]] = []
        for point in points:
            at = self.overhead_s + self.train_s * point["step"] / max(p["stop_at"], 1)
            if at > sim_elapsed + 1e-9:
                break
            visible.append({**point, "elapsed_s": round(at, 3)})
        return visible


class FakeExecutor:
    """Deterministic simulated GPU runs for tests and the dev server.

    A run takes `cold_start_s` (pending), then `overhead_s` + est_seconds * stop_at / 5000
    simulated seconds; `speed` simulated seconds pass per clock second. `fault(payload)` may
    return a FaultKind to inject a failure. If `token_kv` is given, a run checks its dispatch
    token at start like gpu_job does, and exits without training if it is stale.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        speed: float = 1.0,
        cold_start_s: float = 20.0,
        overhead_s: float = 30.0,
        fault: Callable[[dict[str, Any]], FaultKind | None] | None = None,
        token_kv: KV | None = None,
        files: MemoryJobFiles | None = None,
    ) -> None:
        """`files`: store each finished run's metrics.json (and checkpoints) there, and the
        live step statistics of running ones, as gpu_job does on its Volume."""
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.files = files
        self._clock = clock
        self._speed = speed
        self._cold_start_s = cold_start_s
        self._overhead_s = overhead_s
        self._fault = fault
        self._token_kv = token_kv
        self._lock = threading.Lock()
        self.runs: dict[str, _FakeRun] = {}

    def dispatch(self, payload: dict[str, Any]) -> str:
        fault = self._fault(payload) if self._fault else None
        if fault == "dispatch_error":
            raise RuntimeError("injected dispatch failure")
        train_s = float(payload["est_seconds"]) * payload["stop_at"] / MAX_STEPS
        with self._lock:
            handle = f"fake-{len(self.runs) + 1}"
            self.runs[handle] = _FakeRun(
                payload=json_copy(payload),
                start=self._clock() + self._cold_start_s / self._speed,
                overhead_s=self._overhead_s,
                train_s=train_s,
                speed=self._speed,
                fault=fault,
            )
        return handle

    def cancel(self, handle: str) -> None:
        with self._lock:
            if handle in self.runs:
                self.runs[handle].cancelled = True

    def poll(self, handle: str) -> Poll:
        now = self._clock()
        with self._lock:
            run = self.runs.get(handle)
            if run is None:
                return Poll("gone", error="unknown handle")
            if run.cancelled:
                return Poll("gone", started_unix=_started(run, now), error="cancelled")
            if now < run.start:
                return Poll("pending")
            if run.stale is None:
                run.stale = self._token_is_stale(run.payload)
        if run.stale:
            result = synthetic_result(
                run.payload, [], status="failed", error="stale dispatch token"
            )
            return Poll("finished", started_unix=run.start, ended_unix=run.start, result=result)
        return self._observe(run, now)

    def busy_handles(self) -> list[str]:
        """Runs that are not over yet (cancelled or finished runs excluded)."""
        now = self._clock()
        with self._lock:
            runs = list(self.runs.items())
        return [
            handle
            for handle, run in runs
            if not run.cancelled and self._observe(run, now).state in ("pending", "running")
        ]

    def _observe(self, run: _FakeRun, now: float) -> Poll:
        if now < run.start:
            return Poll("pending")
        elapsed = (now - run.start) * run.speed
        end = run.end()
        if end is None or elapsed < end[0]:
            curve = run.visible_curve(elapsed)
            if self.files is not None:
                done = int(
                    run.payload["stop_at"]
                    * max(0.0, elapsed - run.overhead_s)
                    / max(run.train_s, 1e-9)
                )
                steps = synthetic_step_stats(run.payload, min(done, run.payload["stop_at"]))
                self.files.set_live_steps(run.payload["job_id"], run.payload["attempt"], steps)
            return Poll("running", started_unix=run.start, curve=curve)
        stop, reason = end
        if reason == "gone":
            return Poll("gone", started_unix=run.start, error="container lost")
        curve = run.visible_curve(stop)
        status, error = reason, _END_ERRORS.get(reason)
        if reason == "failed":
            error = f"non-finite loss at step {curve[-1]['step'] if curve else 0}"
        result = synthetic_result(run.payload, curve, status=status, error=error, duration_s=stop)
        if self.files is not None:
            result["files"] = write_synthetic_files(self.files, run.payload, result)
        return Poll(
            "finished",
            started_unix=run.start,
            ended_unix=run.time_at(stop),
            curve=curve,
            result=result,
        )

    def _token_is_stale(self, payload: dict[str, Any]) -> bool:
        if self._token_kv is None:
            return False
        return self._token_kv.get(f"dispatch:{payload['job_id']}") != payload["dispatch_token"]


def _started(run: _FakeRun, now: float) -> float | None:
    return run.start if now >= run.start else None
