"""Trainer: recorded step-0 dev CE, optimizer equivalence, schedule, and train() on CPU."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from nasbench.task import data, evaluate
from nasbench.task import spec as S
from nasbench.task import train as T

from .test_task_spec import composite

# Step-0 dev CE of the recorded H100 baseline runs, seeds 0-3 (BF16).
STEP0_DEV_CE = {
    0: 10.456703308245137,
    1: 10.448017515824363,
    2: 10.48076009013006,
    3: 10.475090528921582,
}
TINY = S.plain_spec(1, 32, 4, 64)
_real_load_examples = data.load_examples


def assert_json_primitives(value: object, path: str = "result") -> None:
    """Exact JSON types only: a str or float subclass (torch's TorchVersion, numpy scalars)
    would make unpickling a RunResult need that library."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert type(key) is str, path
            assert_json_primitives(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            assert_json_primitives(item, f"{path}[{i}]")
    else:
        assert value is None or type(value) in (str, int, float, bool), (path, type(value))


def test_step0_dev_ce_matches_recorded_runs() -> None:
    arch = S.parse(S.baseline_spec())
    dev = data.pack(data.load_examples(data.DEFAULT_DATA_DIR, "dev"), None)
    for seed, recorded in STEP0_DEV_CE.items():
        ce = evaluate.evaluate(T.build_model(arch, seed), dev, 8, "bf16")
        assert abs(ce - recorded) < 3e-4, seed


def test_optimizer_equals_direct_uncorrected_adamw() -> None:
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(7, 5)), torch.nn.Parameter(torch.randn(3))]
    ref = [p.detach().clone().double() for p in params]
    m = [torch.zeros_like(p) for p in ref]
    v = [torch.zeros_like(p) for p in ref]
    opt = T.AdamWNoBiasCorrection(params, lr=T.lr_at(0))
    for step in range(6):
        lr = T.lr_at(step)
        grads = [torch.randn_like(p) for p in params]
        for p, g in zip(params, grads, strict=True):
            p.grad = g.clone()
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        for i, g in enumerate(grads):  # p *= 1 - lr wd; m, v without bias correction
            g = g.double()
            ref[i] = ref[i] * (1 - lr * 0.1)
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.95 * v[i] + 0.05 * g * g
            ref[i] = ref[i] - lr * m[i] / (v[i].sqrt() + 1e-8)
    for p, r in zip(params, ref, strict=True):
        torch.testing.assert_close(p.detach().double(), r, atol=1e-6, rtol=0)
    assert opt.param_groups[0]["lr"] == T.lr_at(5)  # recipe values restored after each step
    assert opt.param_groups[0]["weight_decay"] == 0.1


def test_lr_schedule() -> None:
    assert T.lr_at(0) == pytest.approx(1e-5)
    assert T.lr_at(99) == pytest.approx(1e-3)
    assert T.lr_at(100) == pytest.approx(1e-3)
    assert T.lr_at(2550) == pytest.approx(0.55e-3)
    assert T.lr_at(5000) == pytest.approx(1e-4)


def test_smoke_train_20_steps() -> None:
    points: list[T.CurvePoint] = []
    result = T.train(TINY, seed=0, stop_at=20, progress_cb=points.append, compile_model=False)
    assert result["status"] == "done" and result["error"] is None
    assert result["steps_done"] == 20
    assert [p["step"] for p in result["curve"]] == [0, 20] and points == result["curve"]
    assert result["curve"][0]["train_loss"] is None
    assert result["curve"][1]["dev_ce"] < result["curve"][0]["dev_ce"]
    assert result["params"] == S.validate(TINY)["params"]
    assert result["spec_hash"] == S.validate(TINY)["spec_hash"]
    blocks = data.training_blocks(data.load_examples(data.DEFAULT_DATA_DIR, "train"), 0, 8)
    assert result["answer_tokens_seen"] == sum(int(next(blocks)[4].sum()) for _ in range(20))
    assert result["best_step"] == 20 and result["best_dev_ce"] == result["final_dev_ce"]
    assert result["heldout_ce"] is None and result["heldout_per_conv"] is None
    assert result["env"]["task_code_hash"] == T.task_code_hash()
    timing_keys = {"setup_s", "compile_s", "train_s", "eval_s", "stats_s", "total_s"}
    assert set(result["timings"]) == timing_keys
    # Training statistics (upstream alignment, 2026-11-15)
    assert result["step_stats_every"] == T.STATS_EVERY == 10
    assert [r["step"] for r in result["step_stats"]] == [10, 20]
    assert result["step_stats"][0]["step_time_s"] is not None  # step 0 (the compile) excluded
    assert sum(r["answer_tokens"] for r in result["step_stats"]) == result["answer_tokens_seen"]
    assert sum(result["params_by_module"].values()) == result["params"]
    assert set(result["params_by_module"]) == {"tok", "pos", "attns.A0", "ffns.F0", "ln_f"}
    assert sum(t["numel"] for t in result["params_by_tensor"]) == result["params"]
    dev = result["dev_per_conv"]
    assert dev is not None and dev["step"] == 20 and len(dev["counts"]) == data.DEV_SIZE
    assert sum(dev["sums"]) / sum(dev["counts"]) == pytest.approx(result["best_dev_ce"], rel=1e-5)
    assert result["memory"] == {
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "device_total_bytes": None,
    }
    assert result["checkpoints"] is None and result["stats_error"] is None
    assert_json_primitives(result)


@pytest.mark.usefixtures("small_eval_sets")
def test_step_stats_are_the_runs_own_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each row summarizes exactly its window's training steps: the answer-token mean of the
    loss the step used, the norm the clip computed (before clipping), the step's lr."""
    losses: list[tuple[float, int]] = []
    norms: list[float] = []
    answer_loss, clip = T.answer_loss, torch.nn.utils.clip_grad_norm_

    def recording_loss(model: Any, batch: Any, precision: Any, hidden_fn: Any = None) -> Any:
        value = answer_loss(model, batch, precision, hidden_fn)
        if hidden_fn is not None:
            losses.append((float(value), batch.n_targets))
        return value

    def recording_clip(*args: Any, **kwargs: Any) -> torch.Tensor:
        norm = clip(*args, **kwargs)
        norms.append(float(norm))
        return norm

    monkeypatch.setattr(T, "answer_loss", recording_loss)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)
    rows: list[T.StepStats] = []
    result = T.train(TINY, seed=0, stop_at=25, compile_model=False, stats_cb=rows.append)
    assert rows == result["step_stats"] and [r["step"] for r in rows] == [10, 20, 25]
    for row, (lo, hi) in zip(rows, [(0, 10), (10, 20), (20, 25)], strict=True):
        window = losses[lo:hi]
        mean = sum(v for v, _ in window) / sum(n for _, n in window)
        assert row["train_loss"] == pytest.approx(mean, rel=1e-6)
        assert row["answer_tokens"] == sum(n for _, n in window)
        assert row["grad_norm"] == pytest.approx(sum(norms[lo:hi]) / (hi - lo), rel=1e-6)
        assert row["grad_norm_max"] == pytest.approx(max(norms[lo:hi]), rel=1e-6)
        assert row["clipped"] == sum(x > 1.0 for x in norms[lo:hi])
        assert row["lr"] == T.lr_at(hi - 1)
        assert row["tokens_per_s"] is not None and row["tokens_per_s"] > 0
    assert rows[1]["elapsed_s"] >= rows[0]["elapsed_s"]


def untimed(rows: Any) -> list[dict[str, Any]]:
    """Curve or step-statistics rows without their wall-clock fields."""
    timed = ("elapsed_s", "step_time_s", "tokens_per_s")
    return [{k: v for k, v in row.items() if k not in timed} for row in rows]


@pytest.mark.usefixtures("small_eval_sets")
def test_statistics_and_checkpoints_do_not_change_the_run(tmp_path: Path) -> None:
    """Saving checkpoints and the after-training passes leave every training number as is."""
    plain = T.train(TINY, seed=1, stop_at=12, compile_model=False)
    saved = T.train(
        TINY, seed=1, stop_at=12, compile_model=False, checkpoint_dir=tmp_path, stats_cb=print
    )
    for key in ("best_dev_ce", "best_step", "final_dev_ce", "answer_tokens_seen", "steps_done"):
        assert plain[key] == saved[key], key
    assert untimed(plain["curve"]) == untimed(saved["curve"])
    assert untimed(plain["step_stats"]) == untimed(saved["step_stats"])
    checkpoints = saved["checkpoints"]
    assert checkpoints is not None and set(checkpoints) == {"best", "final"}
    model = T.build_model(S.parse(TINY), 1)
    dev = data.pack(data.load_examples(data.DEFAULT_DATA_DIR, "dev"), None)
    for which, info in checkpoints.items():
        path = tmp_path / info["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert info["bytes"] == path.stat().st_size and info["sha256"] == digest
        state = torch.load(path, weights_only=True)
        assert list(state) == list(model.state_dict()) and all(
            v.device.type == "cpu" for v in state.values()
        )
        model.load_state_dict(state)
        step = saved["best_step"] if which == "best" else saved["steps_done"]
        assert info["step"] == step
        expected = next(p["dev_ce"] for p in saved["curve"] if p["step"] == step)
        assert evaluate.evaluate(model, dev, 8, "bf16") == expected


@pytest.mark.usefixtures("small_eval_sets")
def test_dev_per_conv_is_in_dev_order() -> None:
    result = T.train(TINY, seed=0, stop_at=3, compile_model=False)
    dev = result["dev_per_conv"]
    assert dev is not None and dev["step"] == result["best_step"]
    examples = data.load_examples(data.DEFAULT_DATA_DIR, "dev")
    assert dev["counts"] == [int(sup[1:].sum()) for _, sup in examples]
    model = T.build_model(S.parse(TINY), 0)  # unpacked per-conversation scorer, same weights
    if result["best_step"] == 0:
        sums, counts = evaluate.per_conversation(model, examples, "bf16")
        assert counts.tolist() == dev["counts"]
        assert dev["sums"] == pytest.approx(sums.tolist(), rel=2e-3)


@pytest.mark.usefixtures("small_eval_sets")
def test_out_of_memory_is_a_failed_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A model that cannot be built, or training that runs out of memory, ends as a failed
    RunResult whose error starts with "OutOfMemoryError:" (charged, like the trainer's own)."""

    def too_big(arch: Any, device: Any) -> None:
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(T, "check_memory", too_big)
    result = T.train(TINY, seed=0, stop_at=5, compile_model=False)
    assert result["status"] == "failed" and result["error"] is not None
    assert result["error"].startswith("OutOfMemoryError: CUDA out of memory")
    assert (result["steps_done"], result["curve"], result["step_stats"]) == (0, [], [])
    assert result["params"] == S.validate(TINY)["params"]
    assert_json_primitives(result)

    def enough_memory(arch: S.Arch, device: torch.device) -> None:
        pass

    monkeypatch.setattr(T, "check_memory", enough_memory)
    train_step = T._Run.train_step  # pyright: ignore[reportPrivateUsage]

    def oom_at_3(self: Any) -> None:
        if self.steps_done == 3:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 9.00 GiB")
        train_step(self)

    monkeypatch.setattr(T._Run, "train_step", oom_at_3)  # pyright: ignore[reportPrivateUsage]
    result = T.train(TINY, seed=0, stop_at=20, compile_model=False, checkpoint_dir=tmp_path)
    assert result["status"] == "failed" and str(result["error"]).startswith("OutOfMemoryError:")
    assert result["steps_done"] == 3 and [r["step"] for r in result["step_stats"]] == [3]
    assert result["checkpoints"] is not None and result["dev_per_conv"] is None


def test_check_memory_refuses_a_model_bigger_than_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def properties(device: torch.device) -> SimpleNamespace:
        return SimpleNamespace(total_memory=80 * 10**9)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    cuda = torch.device("cuda")
    T.check_memory(S.parse(S.baseline_spec()), cuda)  # 27M params: 0.4 GB of state
    huge = S.parse(S.plain_spec(1, 200_000, 1, 1))  # 6.8e9 params: 109 GB of state
    with pytest.raises(torch.cuda.OutOfMemoryError, match="more than the GPU's 80.0 GB"):
        T.check_memory(huge, cuda)
    T.check_memory(huge, torch.device("cpu"))  # only GPUs are checked


def test_task_code_hash_masks_only_est_values(tmp_path: Path) -> None:
    """Applying the calibration refit of the EST_* numbers keeps the hash (FROZEN_PROTOCOL.json
    pins them); every other edit of the task code changes it."""
    package = tmp_path / "task"
    shutil.copytree(Path(T.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    original = T.task_code_hash(package)
    assert original == T.task_code_hash()
    spec_py = package / "spec.py"
    source = spec_py.read_text()

    def hash_with(name: str, value: str) -> str:
        assignment = re.compile(rf"^{name} = .*$", re.MULTILINE)
        assert len(assignment.findall(source)) == 1, name
        spec_py.write_text(assignment.sub(f"{name} = {value}", source))
        return T.task_code_hash(package)

    est_names = [name for name in vars(S) if name.startswith("EST_")]
    assert {"EST_SETUP_S", "EST_SLOW_ATTENTION_FACTOR"} <= set(est_names)
    for name in est_names:
        for value in ("21.5", "-3.75E-04", "1_000", "2"):
            assert hash_with(name, value) == original, (name, value)
    assert hash_with("EST_SETUP_S", "S.MAX_JSON_INT") != original  # not a number
    assert hash_with("EST_SETUP_S", "20.0  # fitted") != original
    assert hash_with("MAX_JSON_INT", "2**53") != original
    assert hash_with("FAST_HEAD_DIM_MULTIPLE", "16") != original
    formula = "fixed = EST_SETUP_S + "
    assert source.count(formula) == 1
    spec_py.write_text(source.replace(formula, "fixed = 2 * EST_SETUP_S + "))
    assert T.task_code_hash(package) != original
    spec_py.write_text(source)
    (package / "model.py").write_text((package / "model.py").read_text() + "\n")
    assert T.task_code_hash(package) != original


@pytest.fixture
def small_eval_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink dev and held-out to 40 conversations so the mechanics tests run fast."""

    def load(data_dir: Path, split: data.Split) -> list[data.Example]:
        examples = _real_load_examples(data_dir, split)
        return examples if split == "train" else examples[:40]

    monkeypatch.setattr(data, "load_examples", load)


@pytest.mark.usefixtures("small_eval_sets")
def test_init_seed_offset_changes_init_not_data() -> None:
    a = T.train(TINY, seed=3, stop_at=2, compile_model=False)
    b = T.train(TINY, seed=3, stop_at=2, init_seed_offset=5000, compile_model=False)
    assert a["answer_tokens_seen"] == b["answer_tokens_seen"]
    assert a["curve"][0]["dev_ce"] != b["curve"][0]["dev_ce"]
    dev = data.pack(data.load_examples(data.DEFAULT_DATA_DIR, "dev"), None)
    direct = evaluate.evaluate(T.build_model(S.parse(TINY), 5003), dev, 8, "bf16")
    assert b["curve"][0]["dev_ce"] == direct
    assert b["init_seed_offset"] == 5000 and b["seed"] == 3


@pytest.mark.usefixtures("small_eval_sets")
def test_deadline_and_timeout_return_partial_curves(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = itertools.count()  # train() reads time.time() once per loop iteration
    fake_time = SimpleNamespace(time=lambda: float(next(clock)), perf_counter=time.perf_counter)
    monkeypatch.setattr(T, "time", fake_time)
    result = T.train(TINY, seed=0, stop_at=10, timeout_unix=3, compile_model=False)
    assert (result["status"], result["steps_done"]) == ("timeout", 3)
    assert [p["step"] for p in result["curve"]] == [0]
    result = T.train(TINY, seed=0, deadline_unix=0, compile_model=False)
    assert (result["status"], result["steps_done"], result["curve"]) == ("deadline", 0, [])
    assert result["best_dev_ce"] is None and result["final_dev_ce"] is None


@pytest.mark.usefixtures("small_eval_sets")
def test_nonfinite_loss_fails_with_partial_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    def nan_after_first(step: int, *args: Any) -> float:
        return 1e-3 if step == 0 else math.nan

    monkeypatch.setattr(T, "lr_at", nan_after_first)
    result = T.train(TINY, seed=0, stop_at=5, compile_model=False)
    assert result["status"] == "failed"
    assert result["error"] == "FloatingPointError: non-finite loss or gradient at step 2"
    assert result["steps_done"] == 2 and [p["step"] for p in result["curve"]] == [0]


@pytest.mark.usefixtures("small_eval_sets")
def test_heldout_scoring() -> None:
    result = T.train(TINY, seed=0, stop_at=3, eval_heldout=True, compile_model=False)
    per_conv = result["heldout_per_conv"]
    assert result["status"] == "done" and per_conv is not None
    assert len(per_conv["sums"]) == len(per_conv["counts"]) == 40
    total = sum(per_conv["counts"])
    assert result["heldout_ce"] == pytest.approx(sum(per_conv["sums"]) / total)
    final = result["heldout_ce_final_step"]
    assert final == pytest.approx(sum(per_conv["sums_final_step"]) / total)
    at_end = result["best_step"] == result["steps_done"]
    assert (per_conv["sums"] == per_conv["sums_final_step"]) == at_end
    assert_json_primitives(result)


@pytest.mark.usefixtures("small_eval_sets")
@pytest.mark.skipif(shutil.which("cc") is None, reason="torch.compile on CPU needs a C compiler")
def test_compiled_training_matches_eager() -> None:
    """The GPU path compiles the training forward; it must trace the whole spec language."""
    spec = composite()
    compiled = T.train(spec, seed=0, stop_at=2)
    eager = T.train(spec, seed=0, stop_at=2, compile_model=False)
    assert compiled["status"] == "done", compiled["error"]
    assert compiled["curve"][0] == {
        **eager["curve"][0],
        "elapsed_s": compiled["curve"][0]["elapsed_s"],
    }
    assert compiled["final_dev_ce"] == pytest.approx(eager["final_dev_ce"], abs=1e-3)


@pytest.mark.usefixtures("small_eval_sets")
def test_training_compiles_with_shape_padding_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The training forward compiles in default mode with inductor's matmul shape padding off
    (2026-11-16, notes/hardening.md "Head-dimension rule": torch 2.7's padded attention-score
    kernel breaks for many head dims). torch.compile takes `options` or `mode`, not both."""
    calls: list[dict[str, Any]] = []

    def recording_compile(fn: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return fn

    monkeypatch.setattr(T.torch, "compile", recording_compile)
    result = T.train(TINY, seed=0, stop_at=1)
    assert result["status"] == "done", result["error"]
    assert calls == [{"dynamic": False, "options": {"shape_padding": False}}]
    calls.clear()
    T.train(TINY, seed=0, stop_at=1, compile_model=False)
    assert calls == []


def test_rejects_bad_arguments() -> None:
    with pytest.raises(S.SpecError):
        T.train({**TINY, "n_heads": 5}, seed=0, compile_model=False)
    with pytest.raises(ValueError, match="stop_at"):
        T.train(TINY, seed=0, stop_at=5001, compile_model=False)


def test_the_frozen_protocol_accepts_this_task_code() -> None:
    """Any change to nasbench/task changes task_code_hash; scoring pairs only runs whose hash the
    protocol accepts, so a change must come with evidence that training's numbers are unchanged
    (repro/parity.py) recorded with the hash (upstream alignment, 2026-11-15)."""
    import json

    repo = Path(__file__).resolve().parents[1]
    protocol = json.loads((repo / "results/calibration/FROZEN_PROTOCOL.json").read_text())
    current = T.task_code_hash()
    assert current in protocol["accepted_task_code_hashes"]
    calibrated = protocol["analysis"]["provenance"]["task_code_hashes"]
    if current not in calibrated:
        evidence = [
            a["evidence"]
            for a in protocol["amendments"]
            if a.get("accepted_task_code_hash") == current
        ]
        assert evidence and (repo / evidence[0]).exists()
        parity = json.loads((repo / evidence[0]).read_text())
        assert parity["local_task_code_hash"] == current
        for report in parity["reports"]:
            if report["mode"] == "prod":
                continue
            checks = report["checks"]
            assert checks["curve_up_old_new"] and checks["step_losses_old_new"]
            assert (
                checks["best_weights_up_old"]["bitwise"]
                and checks["best_weights_old_new"]["bitwise"]
            )
            assert checks["final_weights_old_new"]["bitwise"] and checks["heldout_old_new"]
            pads = report.get("pad_mm")  # logged since the head-dimension fix (2026-11-16)
            if pads is not None and report["mode"] == "comp_det":
                # these specs need no matmul padding, so the pass being off changes nothing
                old_pads, new_pads = pads["old"], pads["new"]
                assert old_pads["checked"] > 0 and old_pads["shape_padding_seen"] == [True]
                assert old_pads["misaligned"] == old_pads["padded"] == 0
                assert new_pads["shape_padding_seen"] == [False]
                assert new_pads["benchmarked"] == new_pads["padded"] == 0
