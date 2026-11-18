"""The run store (compressed per-conversation arrays, torn lines, fallbacks) and the resumable
submit-and-collect loop against a live in-process broker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nasbench.broker.executor import FaultKind
from nasbench.scoring.admin import AdminClient, AdminError, InProcessAdmin
from nasbench.scoring.runs import (
    RunKey,
    RunRecord,
    RunRequest,
    RunStore,
    ensure_runs,
    forget_jobs,
    pack_per_conv,
    strip_heldout,
    unpack_per_conv,
)
from nasbench.scoring.testing import (
    TASK_CODE_HASH,
    ScriptedExecutor,
    fast_executor,
    live_broker,
)
from nasbench.task import spec as S

SPEC = S.plain_spec(8, 128, 2, 512, name="tiny")
HASH = S.validate(SPEC)["spec_hash"]


def record(seed: int, status: str = "done", heldout: float | None = 3.4) -> RunRecord:
    result: dict[str, Any] = {
        "status": status,
        "heldout_ce": heldout,
        "heldout_per_conv": pack_per_conv(
            {"counts": [3, 4], "sums": [10.2, 13.6], "sums_final_step": [10.3, 13.7]}
        ),
        "env": {"task_code_hash": "h", "gpu": "g"},
    }
    return RunRecord(
        key=RunKey(HASH, seed),
        job_id=f"a-{seed}",
        status=status,
        tag="t",
        spec=SPEC,
        params=5_902_592,
        gpu_seconds=1.0,
        error=None,
        finished_utc=None,
        result=result,
    )


def test_per_conv_round_trip_is_exact() -> None:
    sums = np.random.default_rng(0).random(2599) * 200
    packed = pack_per_conv({"counts": list(range(2599)), "sums": sums, "sums_final_step": sums})
    assert packed is not None and set(packed) >= {"counts", "sums", "sums_final_step"}
    out = unpack_per_conv(packed)
    assert out is not None
    assert np.array_equal(out.sums, sums) and out.counts[-1] == 2598
    assert pack_per_conv([3.4, 3.4]) is None  # not the trainer's shape


def test_store_round_trip_latest_wins_and_torn_line(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    store = RunStore(path)
    store.add(record(1, status="failed", heldout=None))
    store.add(record(1))
    store.add(record(2))
    with path.open("a") as handle:
        handle.write('{"key": {"spec_hash"')  # interrupted write
    again = RunStore(path)
    first = again.get(RunKey(HASH, 1))
    assert first is not None and first.ok and first.heldout_ce == 3.4
    assert first.task_code_hash == "h" and first.gpu == "g"
    per_conv = first.per_conv()
    assert per_conv is not None and per_conv.sums.tolist() == [10.2, 13.6]
    assert again.is_complete(RunKey(HASH, 2)) and not again.is_complete(RunKey(HASH, 3))


def test_appends_after_a_torn_line_stay_loadable(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    RunStore(path).add(record(1))
    with path.open("a") as handle:
        handle.write('{"key": {"spec_hash"')  # interrupted write
    before = path.read_bytes()
    store = RunStore(path)
    assert path.read_bytes() == before  # loading never rewrites the file
    store.add(record(2))
    store.add(record(3))
    again = RunStore(path)
    assert all(again.is_complete(RunKey(HASH, s)) for s in (1, 2, 3))


def test_forget_tombstone_survives_reload_and_reaches_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "cal.jsonl"
    store = RunStore(path)
    store.add(record(1, status="failed", heldout=None))
    store.add(record(2))
    with pytest.raises(ValueError, match="reason"):
        store.forget(RunKey(HASH, 1), " ")
    forgotten = forget_jobs(store, ["a-1"], "CUDA ECC error on the host")
    assert [r.job_id for r in forgotten] == ["a-1"]
    with pytest.raises(KeyError, match="a-9"):
        forget_jobs(store, ["a-2", "a-9"], "unknown job")  # all or nothing
    assert store.get(RunKey(HASH, 2)) is not None
    again = RunStore(path)
    assert again.get(RunKey(HASH, 1)) is None and again.is_complete(RunKey(HASH, 2))
    assert again.forgotten() == {"a-1"} and again.attempts(RunKey(HASH, 1)) == 0
    tombstone = json.loads(path.read_text().splitlines()[-1])
    assert tombstone["job_id"] == "a-1" and tombstone["reason"] == "CUDA ECC error on the host"
    scoring = RunStore(tmp_path / "score.jsonl", fallbacks=[again])
    assert "a-1" in scoring.forgotten() and {"a-1", "a-2"} <= scoring.known_job_ids()
    again.add(record(1))  # the redo counts from zero
    assert RunStore(path).attempts(RunKey(HASH, 1)) == 1


def test_corrupt_middle_line_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    RunStore(path).add(record(1))
    path.write_text("garbage\n" + path.read_text())
    with pytest.raises(ValueError):
        RunStore(path)


def test_fallback_store_serves_cacheable_keys_only(tmp_path: Path) -> None:
    calibration = RunStore(tmp_path / "cal.jsonl")
    calibration.add(record(1))
    store = RunStore(tmp_path / "score.jsonl", fallbacks=[calibration])
    assert store.is_complete(RunKey(HASH, 1))
    assert not store.is_complete(RunKey(HASH, 1, replica="sentinel:b"))


def test_strip_heldout_and_key_of_job() -> None:
    result = {"best_dev_ce": 3.4, "heldout_ce": 3.3, "heldout_per_conv": {}, "x_heldout_y": 1}
    assert strip_heldout(result) == {"best_dev_ce": 3.4}
    job = {"spec_hash": "ab", "seed": 3, "stop_at": 5000, "tag": "sentinel:b1"}
    assert RunKey.of_job(job) == RunKey("ab", 3, 0, False, 5000, "sentinel:b1")
    assert RunKey.of_job({**job, "tag": "cal:x", "eval_heldout": True}).replica == ""


def requests(seeds: range, tag: str = "cal:test") -> list[RunRequest]:
    return [RunRequest(RunKey(HASH, s), SPEC, tag) for s in seeds]


def quiet(_: str) -> None:
    pass


def test_ensure_runs_collects_and_reruns_submit_nothing(tmp_path: Path) -> None:
    with live_broker(fast_executor()) as broker:
        admin = InProcessAdmin(broker)
        store = RunStore(tmp_path / "runs.jsonl")
        report = ensure_runs(admin, store, requests(range(6)), poll_s=5, log=quiet)
        assert (report.requested, report.complete, report.submitted) == (6, 6, 6)
        rec = store.get(RunKey(HASH, 3))
        assert rec is not None and rec.ok and rec.task_code_hash == TASK_CODE_HASH
        assert rec.per_conv() is not None and rec.tag == "cal:test"
        again = ensure_runs(admin, RunStore(store.path), requests(range(6)), log=quiet)
        assert again.submitted == 0 and again.complete == 6
        assert len(broker.admin_op("jobs", {"episode_id": "admin"})["result"]["jobs"]) == 6


def test_interrupted_invocation_adopts_broker_jobs(tmp_path: Path) -> None:
    """A run that crashed after submitting: the rerun adopts the broker's jobs (by key) and
    stores their results without submitting duplicates."""
    with live_broker(fast_executor()) as broker:
        admin = InProcessAdmin(broker)
        first = ensure_runs(admin, RunStore(tmp_path / "lost.jsonl"), requests(range(4)),
                            wait=False, log=quiet)  # fmt: skip
        assert first.submitted == 4 and len(first.active) == 4
        store = RunStore(tmp_path / "runs.jsonl")
        report = ensure_runs(admin, store, requests(range(4)), poll_s=5, log=quiet)
        assert report.submitted == 0 and report.complete == 4
        assert len(broker.admin_op("jobs", {"episode_id": "admin"})["result"]["jobs"]) == 4


def test_infra_losses_are_retried_then_reported(tmp_path: Path) -> None:
    def fault(payload: dict[str, Any]) -> FaultKind | None:
        return "gone" if payload["seed"] == 1 else None

    with live_broker(fast_executor(fault=fault)) as broker:
        admin = InProcessAdmin(broker)
        store = RunStore(tmp_path / "runs.jsonl")
        report = ensure_runs(admin, store, requests(range(3)), max_attempts=2, poll_s=5, log=quiet)
        assert report.complete == 2 and report.unresolved == [RunKey(HASH, 1)]
        jobs = broker.admin_op("jobs", {"episode_id": "admin"})["result"]["jobs"]
        assert sum(j["seed"] == 1 for j in jobs) == 2  # submitted, lost, resubmitted, lost


def test_training_failures_are_outcomes_not_retried(tmp_path: Path) -> None:
    def fault(payload: dict[str, Any]) -> FaultKind | None:
        return "failed" if payload["seed"] == 0 else None

    with live_broker(fast_executor(fault=fault)) as broker:
        admin = InProcessAdmin(broker)
        store = RunStore(tmp_path / "runs.jsonl")
        report = ensure_runs(admin, store, requests(range(2)), poll_s=5, log=quiet)
        assert report.complete == 2 and report.submitted == 2
        failed = store.get(RunKey(HASH, 0))
        assert failed is not None and failed.status == "failed" and not failed.ok


def admin_jobs_now(broker: Any) -> list[dict[str, Any]]:
    return broker.admin_op("jobs", {"episode_id": "admin"})["result"]["jobs"]


def test_unprotocol_admin_jobs_are_never_adopted(tmp_path: Path) -> None:
    """A finished verification job (tag modal-verify-x) on a planned key is ignored: the key
    is submitted under its own cal: tag."""
    with live_broker(fast_executor()) as broker:
        admin = InProcessAdmin(broker)
        payload = {"specs": [SPEC], "seeds": [0, 1], "stop_at": 5000, "eval_heldout": True,
                   "init_seed_offset": 0, "tag": "modal-verify-x"}  # fmt: skip
        verify = [str(r["job_id"]) for r in admin.call("submit", payload)["jobs"]]
        admin.call("wait", {"job_ids": verify, "all": True, "timeout": 5})
        store = RunStore(tmp_path / "runs.jsonl")
        report = ensure_runs(admin, store, requests(range(2)), poll_s=5, log=quiet)
        assert report.submitted == 2 and report.complete == 2
        for seed in (0, 1):
            rec = store.get(RunKey(HASH, seed))
            assert rec is not None and rec.tag == "cal:test" and rec.job_id not in verify
        with pytest.raises(ValueError, match="run tags"):
            ensure_runs(admin, store, requests(range(2), tag="modal-verify-y"), log=quiet)


def test_forgotten_failure_is_resubmitted_not_readopted(tmp_path: Path) -> None:
    dispatched: list[int] = []

    def fault(payload: dict[str, Any]) -> FaultKind | None:
        dispatched.append(payload["seed"])
        return "failed" if dispatched.count(0) == 1 and payload["seed"] == 0 else None

    with live_broker(fast_executor(fault=fault)) as broker:
        admin = InProcessAdmin(broker)
        store = RunStore(tmp_path / "runs.jsonl")
        ensure_runs(admin, store, requests(range(2)), poll_s=5, log=quiet)
        old = store.get(RunKey(HASH, 0))
        assert old is not None and old.status == "failed"
        forget_jobs(store, [old.job_id], "illegal memory access (host fault)")
        report = ensure_runs(admin, RunStore(store.path), requests(range(2)), poll_s=5, log=quiet)
        assert report.submitted == 1 and report.complete == 2
        new = RunStore(store.path).get(RunKey(HASH, 0))
        assert new is not None and new.ok and new.job_id != old.job_id
        final = ensure_runs(admin, RunStore(store.path), requests(range(2)), log=quiet)
        assert final.submitted == 0
        assert sum(j["seed"] == 0 for j in admin_jobs_now(broker)) == 2


def test_rerun_predicate_gets_one_fresh_attempt(tmp_path: Path) -> None:
    def fault(payload: dict[str, Any]) -> FaultKind | None:
        return "failed" if payload["seed"] == 0 else None

    with live_broker(fast_executor(fault=fault)) as broker:
        admin = InProcessAdmin(broker)
        store = RunStore(tmp_path / "runs.jsonl")

        def rerun(r: RunRecord) -> bool:
            return r.status == "failed"

        report = ensure_runs(admin, store, requests(range(2)), rerun=rerun, poll_s=5, log=quiet)
        assert report.submitted == 3 and store.attempts(RunKey(HASH, 0)) == 2
        again = ensure_runs(admin, RunStore(store.path), requests(range(2)), rerun=rerun,
                            poll_s=5, log=quiet)  # fmt: skip
        assert again.submitted == 0
        assert sum(j["seed"] == 0 for j in admin_jobs_now(broker)) == 2


class HashSkew:
    """The deployed broker hashes specs differently from local spec.py."""

    def __init__(self, inner: AdminClient) -> None:
        self.inner = inner

    def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = self.inner.call(op, payload)
        if op == "submit":
            result = {"jobs": [{**row, "spec_hash": "0" * 64} for row in result["jobs"]]}
        return result


def test_spec_hash_mismatch_cancels_what_it_submitted(tmp_path: Path) -> None:
    """Raising after the submit would leave paid GPU jobs that no rerun can adopt."""
    slow = ScriptedExecutor(speed=1e6, cold_start_s=1e9, overhead_s=0.0)  # never starts
    with live_broker(slow) as broker:
        admin = InProcessAdmin(broker)
        with pytest.raises(RuntimeError, match="cancelled"):
            ensure_runs(HashSkew(admin), RunStore(tmp_path / "runs.jsonl"), requests(range(2)),
                        log=quiet)  # fmt: skip
        ids = [j["job_id"] for j in admin_jobs_now(broker)]
        finished = admin.call("wait", {"job_ids": ids, "all": True, "timeout": 5})["finished"]
        assert len(ids) == 2 and {j["status"] for j in finished} == {"cancelled"}


def test_admin_errors_surface(tmp_path: Path) -> None:
    with live_broker(fast_executor()) as broker:
        admin = InProcessAdmin(broker)
        with pytest.raises(AdminError, match="404"):
            admin.call("job", {"job_id": "a-nope"})
