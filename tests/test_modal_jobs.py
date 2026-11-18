"""run_job, the body shared by gpu_job and mock_job: fencing, progress records, failures."""

from __future__ import annotations

import ast
import contextlib
import json
import pickle
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from nasbench.broker.store import MemoryKV
from nasbench.modal_support import jobs, names
from nasbench.modal_support.jobs import (
    NO_ENV,
    RESTARTED,
    STALE,
    ProgressCallback,
    StaleDispatchError,
    run_job,
    run_result,
    train_body,
)
from nasbench.modal_support.names import dispatch_key, progress_key

REPO = Path(__file__).resolve().parents[1]


def _payload(**extra: Any) -> dict[str, Any]:
    return {
        "job_id": "j-1",
        "attempt": 1,
        "dispatch_token": "e1-abc",
        "episode_id": "ep-1",
        "spec": {"layers": [{"attn": "A0", "ffn": "F0"}]},
        "spec_hash": "h" * 64,
        "params": 1000,
        "est_seconds": 100.0,
        "seed": 3,
        "stop_at": 500,
        "eval_heldout": False,
        "init_seed_offset": 0,
        "deadline_unix": None,
        **extra,
    }


def _stores(token: str | None = "e1-abc") -> tuple[MemoryKV, MemoryKV]:
    progress, tokens = MemoryKV(), MemoryKV()
    if token is not None:
        tokens.put(dispatch_key("j-1"), token)
    return progress, tokens


def _point(step: int, dev: float) -> dict[str, Any]:
    return {"step": step, "dev_ce": dev, "train_diag_ce": dev - 1, "train_loss": None}


def _body(points: list[dict[str, Any]]) -> jobs.JobBody:
    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        for point in points:
            cb(point)
        return run_result(payload, points, status="done")

    return body


def test_successful_run_publishes_progress_and_container_times() -> None:
    progress, tokens = _stores()
    points = [_point(0, 10.0), _point(250, 4.0), _point(500, 4.5)]
    result = run_job(_payload(), _body(points), kind="gpu", progress=progress, tokens=tokens)
    assert result["status"] == "done"
    assert (result["best_dev_ce"], result["best_step"], result["final_dev_ce"]) == (4.0, 250, 4.5)
    container = result["container"]
    assert container["kind"] == "gpu" and container["infra_error"] is None
    assert container["ended_unix"] >= container["started_unix"]
    record = progress.get(progress_key("j-1", 1))
    assert record["state"] == "finished" and record["status"] == "done"
    assert record["started_unix"] == container["started_unix"]
    assert [p["step"] for p in record["curve"]] == [0, 250, 500]


def test_progress_record_is_written_before_training_starts() -> None:
    progress, tokens = _stores()
    seen: list[Any] = []

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        seen.append(progress.get(progress_key("j-1", 1)))
        return run_result(payload, [], status="done")

    run_job(_payload(), body, kind="gpu", progress=progress, tokens=tokens)
    assert seen[0]["state"] == "running" and seen[0]["curve"] == []


def test_a_restarted_input_refuses_to_train() -> None:
    progress, tokens = _stores()
    progress.put(progress_key("j-1", 1), {"state": "running", "started_unix": 1.0})
    called: list[bool] = []

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        called.append(True)
        return run_result(payload, [], status="done")

    result = run_job(_payload(), body, kind="gpu", progress=progress, tokens=tokens)
    assert not called
    assert result["status"] == "failed" and result["container"]["infra_error"] == RESTARTED


@pytest.mark.parametrize("token", ["e2-new", None])
def test_a_stale_dispatch_token_refuses_to_train(token: str | None) -> None:
    progress, tokens = _stores(token)
    result = run_job(_payload(), _body([]), kind="gpu", progress=progress, tokens=tokens)
    assert result["container"]["infra_error"] == STALE
    assert progress.get(progress_key("j-1", 1)) is None  # an orphan leaves no live record


def test_a_token_replaced_mid_run_stops_training_at_the_next_evaluation() -> None:
    progress, tokens = _stores()

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        cb(_point(0, 10.0))
        tokens.put(dispatch_key("j-1"), "e2-requeued")
        for step in range(250, 5001, 250):  # the writer thread notices within a few writes
            cb(_point(step, 4.0))
            time.sleep(0.02)
        raise AssertionError("training was not stopped")

    result = run_job(_payload(), body, kind="gpu", progress=progress, tokens=tokens)
    assert result["status"] == "failed" and "StaleDispatchError" in result["error"]
    assert result["container"]["infra_error"] == STALE


def test_exceptions_become_failed_results_with_the_partial_curve() -> None:
    progress, tokens = _stores()

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        cb(_point(0, 10.0))
        cb(_point(250, 5.0))
        raise RuntimeError("CUDA out of memory")

    result = run_job(_payload(), body, kind="gpu", progress=progress, tokens=tokens)
    assert result["status"] == "failed" and result["error"] == "RuntimeError: CUDA out of memory"
    assert [p["step"] for p in result["curve"]] == [0, 250] and result["best_dev_ce"] == 5.0
    assert result["container"]["infra_error"] is None  # the spec's failure, charged
    assert set(result) - {"container"} == set(run_result(_payload(), [], status="done"))


class VersionString(str):
    """Like torch's TorchVersion: a str subclass that only unpickles where its module exists."""


def test_results_are_plain_json_types_for_the_broker() -> None:
    progress, tokens = _stores()

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        cb({"step": 0, "dev_ce": np.float32(10.5), "train_diag_ce": 9.0, "train_loss": None})
        env = {**NO_ENV, "torch": VersionString("2.7.0+cu128")}
        result = run_result(payload, [_point(0, 10.5)], status="done", env=env)
        return {**result, "best_dev_ce": np.float64(10.5), "answer_tokens_seen": np.int64(7)}

    result = run_job(_payload(), body, kind="gpu", progress=progress, tokens=tokens)
    assert type(result["env"]["torch"]) is str and result["env"]["torch"] == "2.7.0+cu128"
    assert type(result["best_dev_ce"]) is float and type(result["answer_tokens_seen"]) is int
    assert pickle.loads(pickle.dumps(result)) == result
    record = progress.get(progress_key("j-1", 1))
    assert type(record["curve"][0]["dev_ce"]) is float


def test_a_trainer_that_disagrees_with_the_broker_is_an_infra_error() -> None:
    progress, tokens = _stores()

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        return run_result({**payload, "params": 999}, [], status="done")

    result = run_job(_payload(), body, kind="gpu", progress=progress, tokens=tokens)
    assert "task code skew" in result["container"]["infra_error"]


def test_the_training_backstop_is_relative_to_the_job_start() -> None:
    progress, tokens = _stores()
    limits: list[float] = []

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        limits.append(timeout_unix)
        return run_result(payload, [], status="done")

    result = run_job(
        _payload(), body, kind="gpu", progress=progress, tokens=tokens, train_backstop_s=60.0
    )
    assert limits == [pytest.approx(result["container"]["started_unix"] + 60.0)]


def test_no_job_time_limit_but_the_modal_maximum() -> None:
    """Upstream alignment: no job time limit but the deadline; the Modal timeout is Modal's
    24-hour maximum and the trainer's backstop leaves room for held-out scoring and the return.
    """
    assert names.JOB_TIMEOUT_S == 86_400
    assert names.JOB_TIMEOUT_S - 3_600 < names.TRAIN_BACKSTOP_S < names.JOB_TIMEOUT_S
    progress, tokens = _stores()
    limits: list[float] = []

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        limits.append(timeout_unix)
        return run_result(payload, [], status="done")

    result = run_job(_payload(), body, kind="gpu", progress=progress, tokens=tokens)
    started = result["container"]["started_unix"]
    assert limits == [pytest.approx(started + names.TRAIN_BACKSTOP_S)]


def test_writer_rejects_points_after_staleness() -> None:
    progress, tokens = _stores()
    writer = jobs.ProgressWriter(progress, tokens, _payload(), 0.0, "gpu")
    writer.stale = True
    with pytest.raises(StaleDispatchError):
        writer(_point(0, 10.0))


def test_train_body_maps_the_payload_onto_train(monkeypatch: pytest.MonkeyPatch) -> None:
    import nasbench.task.train as train_module

    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_train(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append((args, kwargs))
        return {"status": "done"}

    monkeypatch.setattr(train_module, "train", fake_train)
    payload = _payload(eval_heldout=True, init_seed_offset=5000, deadline_unix=123.0)
    assert train_body(payload, print, 456.0) == {"status": "done"}
    args, kwargs = calls[0]
    assert args == (payload["spec"], 3)
    assert kwargs == {
        "stop_at": 500,
        "eval_heldout": True,
        "init_seed_offset": 5000,
        "deadline_unix": 123.0,
        "progress_cb": print,
        "timeout_unix": 456.0,
        "checkpoint_dir": None,  # not asked for
        "stats_cb": None,  # print has no add_steps
    }


@pytest.mark.parametrize(
    "path",
    ["nasbench/modal_app.py", *(f"nasbench/modal_support/{m}.py" for m in ("names", "jobs"))],
)
def test_gpu_image_modules_parse_as_python_310(path: str) -> None:
    ast.parse((REPO / path).read_text(), feature_version=(3, 10))


def test_modal_app_imports_nothing_beyond_modal_and_names_at_import_time() -> None:
    code = (
        "import sys, nasbench.modal_app; "
        "print(*sorted(m for m in sys.modules if m.startswith('nasbench')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO
    )
    assert set(out.stdout.split()) == {
        "nasbench",
        "nasbench.modal_app",
        "nasbench.modal_support",
        "nasbench.modal_support.names",
    }


def _stats_body(checkpoint_bytes: bytes | None = None) -> jobs.JobBody:
    """A body shaped like train_body: step rows through add_steps, the large statistics in the
    result, held-out fields too (never written to metrics.json), optional checkpoints."""

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        add_steps = cast(jobs.ProgressWriter, cb).add_steps
        rows = [{"step": s, "train_loss": 5.0} for s in (10, 20)]
        for row in rows:
            add_steps(row)
        cb(_point(0, 10.0))
        cb(_point(20, 6.0))
        result = run_result(payload, [_point(0, 10.0), _point(20, 6.0)], status="done")
        result.update(
            heldout_ce=3.3,
            step_stats=rows,
            step_stats_every=10,
            dev_per_conv={"step": 20, "counts": [3, 4], "sums": [9.0, 12.0]},
            params_by_module={"tok": 900, "pos": 100},
            params_by_tensor=[{"name": "tok.weight", "shape": [9, 100], "numel": 900}],
            memory={"peak_allocated_bytes": 123},
        )
        if checkpoint_bytes is not None:
            directory = Path(payload["files_dir"])
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "best.pt").write_bytes(checkpoint_bytes)
            result["checkpoints"] = {"best": {"file": "best.pt", "step": 20, "bytes": 3}}
        return result

    return body


def test_run_job_writes_the_metrics_file_and_strips_large_statistics(tmp_path: Path) -> None:
    progress, tokens = _stores()
    published: list[tuple[Path, str]] = []

    def publish(directory: Path, rel_dir: str) -> None:
        published.append((directory, rel_dir))

    result = run_job(
        _payload(checkpoints=True),
        _stats_body(b"abc"),
        kind="gpu",
        progress=progress,
        tokens=tokens,
        files_root=tmp_path,
        publish_files=publish,
    )
    assert published == [(tmp_path / "ep-1/j-1/a1", "ep-1/j-1/a1")]
    assert result["files_error"] is None
    files = result["files"]
    assert files["dir"] == names.job_dir("ep-1", "j-1", 1) == "ep-1/j-1/a1"
    assert files["checkpoints"]["best"]["file"] == "best.pt"
    directory = tmp_path / files["dir"]
    document = json.loads((directory / names.METRICS_FILE).read_text())
    assert files["metrics"]["bytes"] == (directory / names.METRICS_FILE).stat().st_size
    assert document["format"] == jobs.METRICS_FORMAT and document["job_id"] == "j-1"
    assert document["step_stats"] == [{"step": s, "train_loss": 5.0} for s in (10, 20)]
    assert document["dev_per_conv"]["sums"] == [9.0, 12.0] and document["memory"]
    assert not [k for k in document if "heldout" in k]  # never held-out data in the file
    assert (directory / "best.pt").read_bytes() == b"abc"
    for key in jobs.METRICS_ONLY_KEYS:  # the broker's result stays small
        assert key not in result
    assert result["heldout_ce"] == 3.3 and result["memory"] == {"peak_allocated_bytes": 123}
    live = progress.get(names.steps_key("j-1", 1))
    assert live["steps"] == document["step_stats"] and live["job_id"] == "j-1"


def test_run_job_without_a_files_root_writes_nothing() -> None:
    progress, tokens = _stores()
    result = run_job(_payload(), _stats_body(), kind="gpu", progress=progress, tokens=tokens)
    assert result["files"] is None and result["files_error"] is None
    assert "step_stats" not in result


def test_a_failed_file_write_keeps_the_result(tmp_path: Path) -> None:
    progress, tokens = _stores()

    def broken_commit(directory: Path, rel_dir: str) -> None:
        raise OSError("volume unavailable")

    result = run_job(
        _payload(),
        _stats_body(),
        kind="gpu",
        progress=progress,
        tokens=tokens,
        files_root=tmp_path,
        publish_files=broken_commit,
    )
    assert result["status"] == "done" and result["container"]["infra_error"] is None
    assert result["files_error"] == "OSError: volume unavailable"


def test_a_crashed_body_keeps_the_published_step_statistics(tmp_path: Path) -> None:
    progress, tokens = _stores()

    def body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
        cast(jobs.ProgressWriter, cb).add_steps({"step": 10, "train_loss": 7.0})
        cb(_point(0, 10.0))
        raise RuntimeError("boom")

    result = run_job(
        _payload(), body, kind="gpu", progress=progress, tokens=tokens, files_root=tmp_path
    )
    assert result["status"] == "failed" and result["error"] == "RuntimeError: boom"
    document = json.loads((tmp_path / result["files"]["dir"] / names.METRICS_FILE).read_text())
    assert document["step_stats"] == [{"step": 10, "train_loss": 7.0}]


def test_train_body_asks_for_checkpoints_only_when_the_job_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import nasbench.task.train as train_module

    calls: list[dict[str, Any]] = []

    def fake_train(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"status": "done"}

    monkeypatch.setattr(train_module, "train", fake_train)
    writer = jobs.ProgressWriter(MemoryKV(), MemoryKV(), _payload(), 0.0, "gpu")
    train_body(_payload(checkpoints=True, files_dir=str(tmp_path)), writer, 1.0)
    train_body(_payload(checkpoints=False, files_dir=str(tmp_path)), writer, 1.0)
    train_body(_payload(checkpoints=True), writer, 1.0)  # no files directory: no checkpoints
    assert [c["checkpoint_dir"] for c in calls] == [tmp_path, None, None]
    assert all(c["stats_cb"] == writer.add_steps for c in calls)


def test_live_steps_are_published_at_most_every_interval() -> None:
    progress, tokens = _stores()
    now = [100.0]
    writer = jobs.ProgressWriter(progress, tokens, _payload(), 0.0, "gpu", clock=lambda: now[0])
    writer.start()
    writer.add_steps({"step": 10})
    writer.finish("done", 101.0)
    assert progress.get(names.steps_key("j-1", 1))["steps"] == [{"step": 10}]
    # the writer thread wakes for steps only STEPS_PUBLISH_S after the last publish
    writer2 = jobs.ProgressWriter(progress, tokens, _payload(), 0.0, "gpu", clock=lambda: now[0])
    writer2._steps_at = now[0]  # pyright: ignore[reportPrivateUsage]
    writer2.add_steps({"step": 10})
    assert not writer2._wake.is_set()  # pyright: ignore[reportPrivateUsage]
    now[0] += jobs.STEPS_PUBLISH_S
    writer2.add_steps({"step": 20})
    assert writer2._wake.is_set()  # pyright: ignore[reportPrivateUsage]


def test_upload_directory_puts_every_file_of_the_attempt_in_one_batch(tmp_path: Path) -> None:
    """Post-e2e defaults: job containers do not mount the jobs Volume; they upload the attempt's
    files with the Volume API (one batch, force: a re-upload replaces)."""
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "best.pt").write_bytes(b"w")
    (tmp_path / "sub").mkdir()
    calls: list[Any] = []

    class Batch:
        def put_file(self, local_file: str, remote_path: str) -> None:
            calls.append((Path(local_file).name, remote_path))

    class Volume:
        @contextlib.contextmanager
        def batch_upload(self, force: bool = False) -> Generator[Batch]:
            calls.append(("open", force))
            yield Batch()
            calls.append(("close", force))

    jobs.upload_directory(Volume(), tmp_path, "ep-1/j-1/a2")
    assert calls == [
        ("open", True),
        ("best.pt", "/ep-1/j-1/a2/best.pt"),
        ("metrics.json", "/ep-1/j-1/a2/metrics.json"),
        ("close", True),
    ]


def test_job_functions_do_not_mount_the_jobs_volume() -> None:
    """A Volume mount in a job container made every dispatch into a just-freed slot about 4 s
    slower (notes/hardening.md "Post-e2e defaults"); the broker alone mounts it."""
    source = (Path(__file__).resolve().parents[1] / "nasbench" / "modal_app.py").read_text()
    for name in ("gpu_job", "mock_job"):
        decorator = source.split(f"def {name}(")[0].rsplit("@app.function(", 1)[1]
        assert "volumes=" not in decorator, name
    assert source.count("publish_files=_publish_job_files") == 2
    assert "job_files=VolumeJobFiles(JOBS_DIR, jobs_volume.reload" in source


def test_upload_directory_retries_a_hung_or_failed_batch(tmp_path: Path) -> None:
    """A batch upload that never returns (seen live, 2026-11-16) must not hold the slot: each
    attempt has a timeout, a fresh batch is tried, and the files land on the second try."""
    (tmp_path / "metrics.json").write_text("{}")
    release = threading.Event()
    calls: list[str] = []

    class Batch:
        def put_file(self, local_file: str, remote_path: str) -> None:
            calls.append(remote_path)

    class Volume:
        n = 0

        @contextlib.contextmanager
        def batch_upload(self, force: bool = False) -> Generator[Batch]:
            Volume.n += 1
            first = Volume.n == 1
            yield Batch()
            if first:
                release.wait(30)  # the hung commit of attempt 1

    start = time.monotonic()
    jobs.upload_directory(Volume(), tmp_path, "ep/j/a1", timeout_s=0.3)
    release.set()
    assert time.monotonic() - start < 5 and Volume.n == 2
    assert calls == ["/ep/j/a1/metrics.json", "/ep/j/a1/metrics.json"]

    class Broken:
        @contextlib.contextmanager
        def batch_upload(self, force: bool = False) -> Generator[Batch]:
            raise ConnectionError("blob store down")
            yield Batch()  # pragma: no cover

    with pytest.raises(jobs.UploadError, match="attempt 3: ConnectionError: blob store down"):
        jobs.upload_directory(Broken(), tmp_path, "ep/j/a1", timeout_s=1)
    assert jobs.upload_timeout_s(150_000) == pytest.approx(10.0075)
    assert jobs.upload_timeout_s(2 * 108_000_000) == pytest.approx(20.8)


def test_a_failed_upload_leaves_no_files_record(tmp_path: Path) -> None:
    """After every upload attempt failed, the result has no `files` (nothing to read) and says
    why in `files_error`, so `nas metrics` reports the file as not saved."""
    progress, tokens = _stores()

    def publish(directory: Path, rel_dir: str) -> None:
        raise jobs.UploadError("upload failed: attempt 1 timed out after 30 s")

    result = run_job(
        _payload(),
        _stats_body(),
        kind="gpu",
        progress=progress,
        tokens=tokens,
        files_root=tmp_path,
        publish_files=publish,
    )
    assert result["status"] == "done" and result["files"] is None
    assert result["files_error"].startswith("UploadError: upload failed: attempt 1 timed out")
