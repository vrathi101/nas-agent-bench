"""Unit tests for broker infrastructure: event stores, KV mirror, leader fence, FakeExecutor."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from nasbench.broker.executor import (
    JOB_PAYLOAD_KEYS,
    FakeExecutor,
    Poll,
    synthetic_curve,
    synthetic_result,
)
from nasbench.broker.store import JsonlEventStore, KVLeaderFence, MemoryEventStore, MemoryKV
from nasbench.broker.testing import Harness, ManualClock, toy_spec, toy_validate
from nasbench.scoring.runs import pack_per_conv, unpack_per_conv

TINY = toy_spec(d_model=128, n_layers=4, hidden=512, name="tiny")


def payload(**overrides: Any) -> dict[str, Any]:
    report = toy_validate(TINY)
    base = {
        "job_id": "j-1",
        "attempt": 1,
        "dispatch_token": "e0-x",
        "episode_id": "ep-1",
        "spec": TINY,
        "spec_hash": report["spec_hash"],
        "params": report["params"],
        "est_seconds": 100.0,
        "seed": 3,
        "stop_at": 5000,
        "eval_heldout": False,
        "init_seed_offset": 0,
        "deadline_unix": None,
    }
    return base | overrides


def test_jsonl_store_round_trip_and_corruption(tmp_path: Path) -> None:
    path = tmp_path / "log" / "events.jsonl"
    store = JsonlEventStore(path)
    store.append({"type": "a", "n": 1})
    store.append({"type": "b", "nested": {"x": [1, 2]}})
    assert list(JsonlEventStore(path).replay()) == [
        {"type": "a", "n": 1},
        {"type": "b", "nested": {"x": [1, 2]}},
    ]
    with pytest.raises(ValueError):
        store.append({"type": "c", "bad": float("nan")})
    path.write_text('{"type": "a"}\nnot json\n{"type": "b"}\n')
    with pytest.raises(ValueError, match="events.jsonl:2"):
        list(JsonlEventStore(path).replay())


def test_memory_store_rejects_non_json() -> None:
    store = MemoryEventStore()
    with pytest.raises(TypeError):
        store.append({"type": "a", "obj": object()})
    assert len(store) == 0


def test_leader_fence_epochs() -> None:
    kv = MemoryKV()
    first = KVLeaderFence(kv, "c1")
    assert (first.epoch, first.is_leader()) == (1, True)
    second = KVLeaderFence(kv, "c2")
    assert (second.epoch, second.is_leader(), first.is_leader()) == (2, True, False)


class CountingKV(MemoryKV):
    def __init__(self) -> None:
        super().__init__()
        self.batches: list[int] = []

    def update(self, items: Mapping[str, Any], /) -> None:
        self.batches.append(len(items))
        super().update(items)


def test_mirror_holds_live_dispatch_tokens_only_and_is_off_the_request_path() -> None:
    mirror = CountingKV()
    h = Harness(mirror=mirror)
    ep, _ = h.episode(slots=2)
    mirror.batches.clear()
    specs = [toy_spec(d_model=64 * (i + 1)) for i in range(8)]
    jobs = h.agent(ep, "submit", specs=specs, seeds=list(range(8)))["jobs"]
    assert mirror.batches == []  # a 64-job submit does no mirror writes itself
    h.broker.tick()
    assert mirror.batches == [2]  # the two dispatched jobs' tokens, in one batch
    first, second = jobs[0]["job_id"], jobs[1]["job_id"]
    token = h.admin("job", job_id=first)["token"]
    assert token.startswith("e0-") and mirror.get(f"dispatch:{first}") == token
    assert sorted(mirror.keys()) == sorted([f"dispatch:{first}", f"dispatch:{second}"])
    h.agent(ep, "cancel", job_ids=[first])
    h.run(10)
    # a finished job's token is withdrawn, so no orphaned run of it can keep training
    assert h.admin("job", job_id=first)["status"] == "cancelled"
    assert mirror.get(f"dispatch:{first}") is None


class BlockingKV(MemoryKV):
    """A mirror whose writes hang until released (a slow or retrying modal.Dict call)."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def update(self, items: Mapping[str, Any], /) -> None:
        self.entered.set()
        assert self.release.wait(10)
        super().update(items)


def test_requests_do_not_wait_for_a_slow_mirror_write() -> None:
    mirror = BlockingKV()
    h = Harness(mirror=mirror)
    ep, _ = h.episode(slots=1)
    h.agent(ep, "submit", specs=[TINY], seeds=[0])
    tick = threading.Thread(target=h.broker.tick)
    tick.start()
    try:
        assert mirror.entered.wait(5)  # the tick is stuck writing the dispatch token
        start = time.monotonic()
        h.agent(ep, "info")
        h.agent(ep, "submit", specs=[TINY], seeds=[1])
        b, key_b = h.episode(key="b")  # key records still reach the registry before returning
        assert h.broker.keys.resolve(key_b, h.clock()) is not None
        assert h.broker.resolve_key(key_b) == b
        assert time.monotonic() - start < 2
    finally:
        mirror.release.set()
        tick.join()


def test_fake_executor_is_deterministic_and_scales_with_speed() -> None:
    clock = ManualClock()
    fast = FakeExecutor(clock=clock, speed=10.0, cold_start_s=20.0, overhead_s=30.0)
    handle = fast.dispatch(payload())
    assert fast.poll(handle).state == "pending"
    clock.advance(2.0 + 3.0)  # cold start, then overhead (simulated 20 s + 30 s)
    running = fast.poll(handle)
    assert running.state == "running" and [p["step"] for p in running.curve] == [0]
    clock.advance(10.0)  # 100 s simulated training
    done = fast.poll(handle)
    assert done.state == "finished" and done.result is not None
    assert done.result["status"] == "done" and done.result["steps_done"] == 5000
    assert done.started_unix is not None
    assert done.ended_unix == pytest.approx(done.started_unix + 13.0)
    report = toy_validate(TINY)
    expected = synthetic_curve(report["spec_hash"], report["params"], 3, 5000)
    assert [p["dev_ce"] for p in done.result["curve"]] == [p["dev_ce"] for p in expected]


def test_fake_executor_deadline_cancel_and_unknown_handle() -> None:
    clock = ManualClock()
    executor = FakeExecutor(clock=clock, cold_start_s=0.0, overhead_s=0.0)
    late = executor.dispatch(payload(deadline_unix=clock() + 50.0))
    cancelled = executor.dispatch(payload(job_id="j-2"))
    executor.cancel(cancelled)
    clock.advance(60.0)
    poll = executor.poll(late)
    assert poll.result is not None and poll.result["status"] == "deadline"
    assert 0 < poll.result["steps_done"] < 5000
    assert executor.poll(cancelled).state == "gone"
    assert executor.poll("fake-999").error == "unknown handle"
    assert executor.busy_handles() == []


def test_fake_executor_stale_token_exits_without_training() -> None:
    clock = ManualClock()
    kv = MemoryKV()
    kv.put("dispatch:j-1", "e2-new")
    executor = FakeExecutor(clock=clock, cold_start_s=0.0, token_kv=kv)
    handle = executor.dispatch(payload(dispatch_token="e1-old"))
    poll = executor.poll(handle)
    assert poll.state == "finished" and poll.result is not None
    assert poll.result["error"] == "stale dispatch token" and poll.result["steps_done"] == 0


def test_synthetic_heldout_per_conv_has_the_trainer_shape() -> None:
    """QUAL-10: FakeExecutor held-out arrays are what scoring's bootstrap reads."""
    report = toy_validate(TINY)
    curve = synthetic_curve(report["spec_hash"], report["params"], 3, 5000)
    result = synthetic_result(payload(eval_heldout=True), curve, status="done")
    per_conv = result["heldout_per_conv"]
    assert set(per_conv) == {"counts", "sums", "sums_final_step"} and len(per_conv["counts"]) == 8
    tokens = sum(per_conv["counts"])
    assert sum(per_conv["sums"]) / tokens == pytest.approx(result["heldout_ce"], abs=1e-9)
    final = sum(per_conv["sums_final_step"]) / tokens
    assert final == pytest.approx(result["heldout_ce_final_step"], abs=1e-9)
    means = [s / c for s, c in zip(per_conv["sums"], per_conv["counts"], strict=True)]
    assert max(means) - min(means) > 0.1  # conversations differ, so resampling them matters
    unpacked = unpack_per_conv(pack_per_conv(per_conv))
    assert unpacked is not None and unpacked.counts.tolist() == per_conv["counts"]
    assert synthetic_result(payload(), curve, status="done")["heldout_per_conv"] is None


def test_a_job_submitted_during_the_reap_is_not_dispatched_before_it_was_submitted() -> None:
    """INFRA-10: tick() reads the clock before reaping; queue_wait_s must still be >= 0."""
    holder: dict[str, Any] = {}

    class SubmittingExecutor(FakeExecutor):
        def poll(self, handle: str) -> Poll:
            if "job_id" not in holder:  # an agent submits while the scheduler polls
                holder["h"].clock.advance(1.0)
                rows = holder["h"].agent(holder["ep"], "submit", specs=[TINY], seeds=[1])["jobs"]
                holder["job_id"] = rows[0]["job_id"]
            return super().poll(handle)

    clock = ManualClock()
    h = Harness(executor=SubmittingExecutor(clock=clock), clock=clock)
    ep, _ = h.episode(slots=2)
    holder.update(h=h, ep=ep)
    h.agent(ep, "submit", specs=[TINY], seeds=[0])
    h.broker.tick()  # dispatches seed 0
    h.broker.tick()  # polls seed 0 (seed 1 is submitted meanwhile), dispatches seed 1
    job = h.agent(ep, "job", job_id=holder["job_id"])
    assert job["status"] == "dispatched" and job["queue_wait_s"] == 0


def test_dispatch_payload_matches_the_documented_contract() -> None:
    h = Harness()
    ep, _ = h.episode()
    h.agent(ep, "submit", specs=[TINY], seeds=[0])
    h.broker.tick()
    (run,) = h.executor.runs.values()
    assert tuple(run.payload) == JOB_PAYLOAD_KEYS
