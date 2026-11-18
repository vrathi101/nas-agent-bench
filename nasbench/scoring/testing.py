"""Test doubles for calibration and scoring (CPU only, no Modal).

`ScriptedExecutor` is the broker's FakeExecutor with trainer-shaped held-out results: a chosen
held-out CE per run and matching per-conversation arrays ({counts, sums, sums_final_step}), and
injected training failures reported like the trainer does ("Type: message"). `live_broker` runs
a real Broker (real spec validator) over it on a fast scheduler thread.
"""

from __future__ import annotations

import dataclasses
import math
import random
import zlib
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Any

import numpy as np

from nasbench.broker.base import DEFAULT_TASKS, TaskLimit
from nasbench.broker.core import Broker, BrokerConfig
from nasbench.broker.executor import FakeExecutor, Poll
from nasbench.task import spec as S

N_CONVERSATIONS = 64
COUNTS = list(range(1, N_CONVERSATIONS + 1))
TASK_CODE_HASH = "test-task-code"
GPU = "test-gpu"
FINAL_STEP_PENALTY = 0.004  # final-step CE = best-dev CE + this

HeldoutFn = Callable[[Mapping[str, Any]], float]  # job payload -> held-out CE
FailureFn = Callable[[Mapping[str, Any]], str]  # job payload -> the trainer's error text


def nonfinite_failure(payload: Mapping[str, Any]) -> str:
    """What train() reports for a non-finite loss (train._short format)."""
    return "FloatingPointError: non-finite loss or gradient at step 2000"


def synthetic_heldout_ce(payload: Mapping[str, Any]) -> float:
    """Smaller models are worse; a data-order effect shared by every spec at a seed (so pairing
    helps) plus run-specific noise from init and dropout."""
    order = random.Random(f"order:{payload['seed']}").gauss(0.0, 0.010)
    run_key = f"{payload['spec_hash']}:{payload['seed']}:{payload.get('init_seed_offset', 0)}"
    run = random.Random(run_key).gauss(0.0, 0.008)
    return 3.34 + 0.05 * math.log(S.BASELINE_PARAMS / payload["params"]) + order + run


def per_conversation(ce: float, final_ce: float, key: str) -> dict[str, Any]:
    """Per-conversation sums whose token-weighted means are exactly `ce` and `final_ce`."""
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    counts = np.array(COUNTS, dtype=np.float64)
    shape = counts * (1.0 + 0.2 * rng.standard_normal(N_CONVERSATIONS))
    unit = shape / shape.sum() * counts.sum()
    return {
        "counts": COUNTS,
        "sums": (unit * ce).tolist(),
        "sums_final_step": (unit * final_ce).tolist(),
    }


class ScriptedExecutor(FakeExecutor):
    """FakeExecutor whose finished runs carry `heldout(payload)` as the held-out CE (when the
    job asked for held-out eval) and a fixed task-code hash and GPU in `env`. A run injected
    with the "failed" fault reports `failure(payload)` as its error."""

    def __init__(
        self,
        heldout: HeldoutFn = synthetic_heldout_ce,
        *,
        failure: FailureFn = nonfinite_failure,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.heldout = heldout
        self.failure = failure

    def poll(self, handle: str) -> Poll:
        poll = super().poll(handle)
        if poll.state != "finished" or poll.result is None:
            return poll
        run = self.runs[handle]
        payload = run.payload
        result = dict(poll.result)
        result["env"] = {**result["env"], "task_code_hash": TASK_CODE_HASH, "gpu": GPU}
        if run.fault == "failed" and result["status"] == "failed":
            result["error"] = self.failure(payload)
        if payload.get("eval_heldout") and result["status"] == "done":
            ce = self.heldout(payload)
            final = ce + FINAL_STEP_PENALTY
            key = f"{payload['spec_hash']}:{payload['seed']}:{payload.get('init_seed_offset')}"
            result["heldout_ce"] = ce
            result["heldout_ce_final_step"] = final
            result["heldout_per_conv"] = per_conversation(ce, final, key)
        return dataclasses.replace(poll, result=result)


@contextmanager
def live_broker(
    executor: FakeExecutor,
    *,
    capacity: int = 16,
    admin_slots: int = 8,
    tasks: Mapping[str, TaskLimit] = DEFAULT_TASKS,
) -> Generator[Broker, None, None]:
    """A Broker with the real validator and a 2 ms scheduler tick (stopped on exit)."""
    config = BrokerConfig(tasks=dict(tasks), capacity=capacity, admin_slots=admin_slots)
    broker = Broker(validate=S.validate, executor=executor, config=config)
    broker.start_scheduler(0.002)
    try:
        yield broker
    finally:
        broker.stop_scheduler()


def fast_executor(heldout: HeldoutFn = synthetic_heldout_ce, **kwargs: Any) -> ScriptedExecutor:
    """Runs finish in milliseconds of real time."""
    return ScriptedExecutor(heldout, speed=1e6, cold_start_s=0.0, overhead_s=0.0, **kwargs)
