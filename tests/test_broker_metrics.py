"""The broker's `metrics` and `checkpoint` ops, checkpoint opt-in and storage accounting
(upstream alignment, 2026-11-15; notes/hardening.md "Upstream alignment")."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import pytest

from nasbench.broker.agent_ops import expected_checkpoint_bytes, thin_rows
from nasbench.broker.base import BrokerConfig
from nasbench.broker.files import MemoryJobFiles, VolumeJobFiles, read_json
from nasbench.broker.models import CHECKPOINT_CHUNK_BYTES
from nasbench.broker.testing import Harness, toy_spec, toy_validate

from .test_broker_core import FULL_RUN_S, reference_runs

BASE = toy_spec(name="baseline")
SMALL = toy_spec(d_model=256, name="small")


@pytest.fixture
def h() -> Harness:
    return Harness()


def _download(h: Harness, ep: str, job_id: str, which: str = "best") -> tuple[bytes, Any]:
    blob, offset, meta = b"", 0, None
    while True:
        meta = h.agent(ep, "checkpoint", job_id=job_id, which=which, offset=offset)
        data = base64.b64decode(meta["data"])
        blob += data
        offset += len(data)
        if meta["eof"]:
            return blob, meta


def test_metrics_of_a_finished_job_are_its_metrics_file(h: Harness) -> None:
    ep, _ = h.episode(slots=1)
    job_id = h.agent(ep, "submit", specs=[SMALL], seeds=[0])["jobs"][0]["job_id"]
    queued = h.agent(ep, "metrics", job_id=job_id)
    assert queued["source"] == "queued" and queued["job_status"] == "queued"
    h.run(FULL_RUN_S)
    m = h.agent(ep, "metrics", job_id=job_id)
    assert m["source"] == "final" and m["job_status"] == "done" and m["note"] is None
    assert m["job_id"] == job_id and m["params"] == toy_validate(SMALL)["params"]
    assert m["step_stats_every"] == 10 and len(m["step_stats"]) == 500
    assert [r["step"] for r in m["step_stats"][:2]] == [10, 20]
    assert m["curve"][-1]["step"] == 5000 and m["best_dev_ce"] is not None
    assert not any("heldout" in key for key in m)
    thinned = h.agent(ep, "metrics", job_id=job_id, every=250)
    assert [r["step"] for r in thinned["step_stats"]][:3] == [250, 500, 750]
    assert len(thinned["step_stats"]) == 20
    status, error = h.agent_error(ep, "metrics", job_id=job_id, every=25)
    assert status == 400 and "multiple of 10" in error


def test_metrics_of_running_and_cancelled_jobs_are_live(h: Harness) -> None:
    ep, _ = h.episode(slots=1)
    job_id = h.agent(ep, "submit", specs=[BASE], seeds=[3])["jobs"][0]["job_id"]
    h.run(100)  # cold start 20 s + overhead 30 s: about 50 s of a 120-s training
    live = h.agent(ep, "metrics", job_id=job_id)
    assert live["source"] == "live" and live["job_status"] == "running"
    assert live["step_stats"] and live["step_stats"][-1]["step"] < 5000 and live["curve"]
    assert live["steps_done"] == live["step_stats"][-1]["step"] and live["best_dev_ce"] is not None
    assert live["best_dev_ce"] == min(p["dev_ce"] for p in live["curve"])
    assert "still running" in live["note"]
    h.agent(ep, "cancel", job_ids=[job_id])
    h.run(10)
    gone = h.agent(ep, "metrics", job_id=job_id)
    assert gone["job_status"] == "cancelled" and gone["source"] == "partial"
    assert gone["step_stats"] and "without returning its result" in gone["note"]


def test_metrics_of_reference_runs_say_what_exists(h: Harness) -> None:
    h.admin(
        "set_references", task="minparams", name="baseline", runs=reference_runs(BASE, range(2))
    )
    ep, _ = h.episode()
    ref = h.agent(ep, "baseline")["references"][0]["runs"][0]["job_id"]
    m = h.agent(ep, "metrics", job_id=ref)
    assert m["source"] == "reference" and m["step_stats"] == [] and m["curve"]
    assert "before per-step statistics were recorded" in m["note"]
    status, error = h.agent_error(ep, "checkpoint", job_id=ref)
    assert status == 404 and "reference run" in error


def test_metrics_never_cross_episodes(h: Harness) -> None:
    ep, _ = h.episode(slots=1, key="a")
    other, _ = h.episode(slots=1, key="b")
    job_id = h.agent(ep, "submit", specs=[SMALL], seeds=[0], checkpoints=True)["jobs"][0]["job_id"]
    h.run(FULL_RUN_S)
    for op in ("metrics", "checkpoint"):
        status, error = h.agent_error(other, op, job_id=job_id)
        assert status == 404 and "unknown job id" in error


def test_checkpoints_download_in_chunks_with_their_sha256(h: Harness) -> None:
    ep, _ = h.episode(slots=1)
    plain = h.agent(ep, "submit", specs=[BASE], seeds=[0])["jobs"][0]["job_id"]
    kept = h.agent(ep, "submit", specs=[BASE], seeds=[0], checkpoints=True)["jobs"][0]
    assert kept["job_id"] != plain and "dedup_of" not in kept  # trained again, with weights
    again = h.agent(ep, "submit", specs=[BASE], seeds=[0])["jobs"][0]
    assert again["dedup_of"] == kept["job_id"]  # later plain submits reuse the kept job
    status, error = h.agent_error(ep, "checkpoint", job_id=kept["job_id"])
    assert status == 409 and "saved when it ends" in error
    h.run(2 * FULL_RUN_S)
    status, error = h.agent_error(ep, "checkpoint", job_id=plain)
    assert status == 404 and "submit with --checkpoints" in error
    for which in ("best", "final"):
        blob, meta = _download(h, ep, kept["job_id"], which)
        assert len(blob) == meta["bytes"] > CHECKPOINT_CHUNK_BYTES  # more than one chunk
        assert hashlib.sha256(blob).hexdigest() == meta["sha256"] and meta["which"] == which
    job = h.agent(ep, "job", job_id=kept["job_id"])
    assert job["checkpoints"] is True and set(job["checkpoints_saved"]) == {"best", "final"}
    m = h.agent(ep, "metrics", job_id=kept["job_id"])
    assert m["checkpoints_requested"] and set(m["checkpoints"]) == {"best", "final"}
    status, _ = h.agent_error(ep, "checkpoint", job_id=kept["job_id"], length=10**9)
    assert status == 400


def test_checkpoint_storage_is_reserved_counted_and_capped() -> None:
    params = toy_validate(BASE)["params"]
    quota = 3 * expected_checkpoint_bytes(params) - 1
    h = Harness(config=BrokerConfig(checkpoint_quota_bytes=quota))
    ep, _ = h.episode(slots=1)
    first = h.agent(ep, "submit", specs=[BASE], seeds=[0, 1], checkpoints=True)["jobs"]
    storage = h.agent(ep, "info")["storage"]
    assert storage["checkpoint_bytes"] == storage["checkpoint_reserved_bytes"]
    assert storage["checkpoint_bytes"] == 2 * expected_checkpoint_bytes(params)
    assert storage["checkpoint_quota_bytes"] == quota
    status, error = h.agent_error(ep, "submit", specs=[BASE], seeds=[2], checkpoints=True)
    assert status == 409 and "checkpoint storage limit" in error
    h.agent(ep, "submit", specs=[BASE], seeds=[2])  # without checkpoints: no storage
    h.run(3 * FULL_RUN_S)
    storage = h.agent(ep, "info")["storage"]
    assert storage["checkpoint_reserved_bytes"] == 0 and storage["jobs_with_checkpoints"] == 2
    saved = [h.agent(ep, "job", job_id=j["job_id"])["checkpoints_saved"] for j in first]
    assert storage["checkpoint_bytes"] == sum(f["bytes"] for s in saved for f in s.values())
    assert storage["metrics_bytes"] > 0
    h.agent(ep, "submit", specs=[BASE], seeds=[3], checkpoints=True)  # the real size is smaller


def test_thin_rows_keeps_the_last_row() -> None:
    rows = [{"step": s} for s in (10, 20, 30, 40, 45)]
    assert thin_rows(rows, 20) == [{"step": 20}, {"step": 40}, {"step": 45}]
    assert thin_rows(rows, None) == rows and thin_rows([], 20) == []


def test_volume_job_files_reload_on_a_miss(tmp_path: Any) -> None:
    reloads: list[int] = []
    progress = {"j-1#1:steps": {"steps": [{"step": 10}]}}
    files = VolumeJobFiles(
        tmp_path, lambda: reloads.append(1), progress, lambda j, a: f"{j}#{a}:steps"
    )
    with pytest.raises(FileNotFoundError):
        files.read("ep/j-1/a1", "metrics.json")
    assert reloads == [1]
    (tmp_path / "ep/j-1/a1").mkdir(parents=True)
    (tmp_path / "ep/j-1/a1/metrics.json").write_text(json.dumps({"x": 1}))
    assert read_json(files, "ep/j-1/a1", "metrics.json") == {"x": 1}
    assert files.read("ep/j-1/a1", "metrics.json", 2, 3) == b'x":'
    assert files.size("ep/j-1/a1", "metrics.json") == 8
    assert files.live_steps("j-1", 1) == [{"step": 10}] and files.live_steps("j-1", 2) is None
    with pytest.raises(FileNotFoundError):  # never outside the Volume
        files.read("..", "secret")


def test_memory_job_files() -> None:
    files = MemoryJobFiles()
    files.put("d", "f", b"abcdef")
    assert files.read("d", "f", 1, 2) == b"bc" and files.size("d", "f") == 6
    assert read_json(files, "d", "missing") is None and read_json(files, "d", "f") is None


def test_metrics_of_jobs_without_a_metrics_file(h: Harness) -> None:
    ep, _ = h.episode(slots=1)
    job_id = h.agent(ep, "submit", specs=[SMALL], seeds=[0])["jobs"][0]["job_id"]
    h.run(FULL_RUN_S)
    job = h.broker._state.jobs[job_id]  # pyright: ignore[reportPrivateUsage]
    assert job.result is not None
    job.result.pop("files")  # a job finished before this change
    m = h.agent(ep, "metrics", job_id=job_id)
    assert m["source"] == "result" and "before training statistics were recorded" in m["note"]
    assert m["best_dev_ce"] is not None and m["curve"]
    job.result["files_error"] = "OSError: volume unavailable"
    m = h.agent(ep, "metrics", job_id=job_id)
    assert "was not saved (OSError: volume unavailable)" in m["note"]
