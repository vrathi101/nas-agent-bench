"""The frozen training recipe and train(spec, seed, ...) -> RunResult.

Recipe (identical for every spec): 5,000 steps of 8 packed rows x 1,024 positions; MLX-style
AdamW without bias correction (lr 1e-3, betas 0.9/0.95, eps 1e-8, weight decay 0.1 on every
parameter); linear warmup over 100 steps then cosine to 10%; global grad-norm clip 1.0; BF16
autocast with FP32 weights; torch.compile (default mode, inductor's matmul shape padding off)
of the training forward; dev and train-diagnostic evaluation at step 0, every 250 steps and at
the last step; the best-dev checkpoint (strict improvement) is the scored one.

Training statistics (amended 2026-11-15, notes/hardening.md "Upstream alignment"): every
STATS_EVERY steps a row of training loss, pre-clip gradient norm, learning rate, step time and
tokens per second (`step_stats`); per run the peak GPU memory, the parameters per module and
tensor, the best checkpoint's per-conversation dev losses and, if asked, the best and final
state_dicts. They are read from what training computes anyway (the clip's norm, the loss
already summed for the curve) into separate accumulators, after or beside the frozen steps: the
numbers training produces are bitwise those of the recipe without them (repro/parity.py).
"""

from __future__ import annotations

import hashlib
import math
import re
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict, TypeVar

import torch
import torch.version

from . import data
from .evaluate import (
    HiddenFn,
    Precision,
    answer_loss,
    evaluate,
    per_conversation,
    per_conversation_packed,
    prepare_batch,
)
from .model import SpecGPT, count_parameters
from .spec import SCHEDULE_STEPS, Arch, count_params, parse, spec_hash

Status = Literal["done", "failed", "timeout", "deadline"]
T = TypeVar("T")


@dataclass(frozen=True)
class Recipe:
    steps: int = SCHEDULE_STEPS
    batch_rows: int = 8
    lr: float = 1e-3
    warmup: int = 100
    min_lr_frac: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    clip: float = 1.0
    eval_every: int = 250
    precision: Precision = "bf16"


RECIPE = Recipe()
STATS_EVERY = 10  # training steps per `step_stats` row
TOKENS_PER_STEP = RECIPE.batch_rows * data.SEQ_LEN  # input positions per step, padding included
# fp32 weights, their gradients and AdamW's two moments: what training must hold on the GPU at
# least, so a model whose parameters need more than the GPU's memory fails at once (OOM).
STATE_BYTES_PER_PARAM = 16
CHECKPOINT_FILES = {"best": "best.pt", "final": "final.pt"}


class CurvePoint(TypedDict):
    step: int
    dev_ce: float
    train_diag_ce: float
    train_loss: float | None  # answer-token mean since the previous evaluation (dropout on)
    elapsed_s: float  # since train() was called


class StepStats(TypedDict):
    """One row per STATS_EVERY training steps (the last row may cover fewer)."""

    step: int  # steps done at the end of the window
    train_loss: float  # answer-token mean over the window's steps (dropout on)
    grad_norm: float  # mean global gradient norm before clipping over the window's steps
    grad_norm_max: float
    clipped: int  # steps of the window whose norm exceeded the clip (and were scaled down)
    lr: float  # learning rate of the window's last step
    step_time_s: float | None  # mean wall time per step (step 0, the compile, excluded)
    tokens_per_s: float | None  # input positions (TOKENS_PER_STEP per step) per second
    answer_tokens: int  # supervised tokens in the window
    elapsed_s: float  # since train() was called


class DevPerConv(TypedDict):
    step: int  # the best-dev checkpoint's step
    counts: list[int]  # answer tokens per dev conversation (dev split order)
    sums: list[float]  # CE sums at the best-dev checkpoint


class Memory(TypedDict):
    peak_allocated_bytes: int | None  # torch.cuda.max_memory_allocated over the run
    peak_reserved_bytes: int | None  # max_memory_reserved (the caching allocator's pool)
    device_total_bytes: int | None


class ParamTensor(TypedDict):
    name: str  # state_dict key
    shape: list[int]
    numel: int


class CheckpointFile(TypedDict):
    file: str  # name in checkpoint_dir
    step: int
    bytes: int
    sha256: str


class HeldoutPerConv(TypedDict):
    counts: list[int]  # answer tokens per held-out conversation (same for every run)
    sums: list[float]  # CE sums, best-dev checkpoint
    sums_final_step: list[float]  # CE sums, final-step weights


class Timings(TypedDict):
    setup_s: float  # spec, model, data, optimizer
    compile_s: float  # the first training step, dominated by torch.compile
    train_s: float  # the other training steps
    eval_s: float  # dev, train-diagnostic and held-out evaluation
    stats_s: float  # after training: checkpoints and the per-conversation dev pass
    total_s: float


class Env(TypedDict):
    torch: str
    cuda: str | None
    gpu: str | None
    driver: str | None
    task_code_hash: str


class RunResult(TypedDict):
    params: int
    spec_hash: str
    seed: int
    init_seed_offset: int
    stop_at: int
    steps_done: int
    status: Status
    error: str | None
    best_dev_ce: float | None
    best_step: int | None
    final_dev_ce: float | None  # at the last evaluation
    final_train_diag_ce: float | None
    curve: list[CurvePoint]
    heldout_ce: float | None  # best-dev checkpoint; only with eval_heldout
    heldout_ce_final_step: float | None
    heldout_per_conv: HeldoutPerConv | None
    answer_tokens_seen: int
    timings: Timings
    env: Env
    step_stats_every: int  # training steps per step_stats row
    step_stats: list[StepStats]
    dev_per_conv: DevPerConv | None
    params_by_module: dict[str, int]  # tok, pos, ln_f, attns.<ID>, ffns.<ID>, branch_scales.<key>
    params_by_tensor: list[ParamTensor]
    memory: Memory
    checkpoints: dict[str, CheckpointFile] | None  # with checkpoint_dir
    stats_error: str | None  # a failed statistic or checkpoint (never changes the status)


class AdamWNoBiasCorrection(torch.optim.AdamW):
    """MLX AdamW's uncorrected update, using PyTorch's (fused on CUDA) implementation.

    At step t, let b1 = 1 - beta1**t and s2 = sqrt(1 - beta2**t). Passing lr*b1/s2, eps/s2 and
    weight_decay*s2/b1 into corrected AdamW cancels both bias corrections and keeps exactly the
    original decoupled decay: p <- p(1 - lr*wd); m <- b1 m + (1-b1) g; v <- b2 v + (1-b2) g^2;
    p <- p - lr m / (sqrt(v) + eps). Hyperparameters are restored after each call. All
    parameters in a group must receive gradients together so their step counts agree.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        fused: bool = False,
    ):
        super().__init__(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fused=fused
        )
        for group in self.param_groups:
            group["uncorrected_step"] = 0

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if closure is not None:
            raise ValueError("AdamWNoBiasCorrection does not support closures")
        original: list[tuple[float, float, float]] = []
        for group in self.param_groups:
            if any(p.grad is None for p in group["params"]):
                raise ValueError("uncorrected AdamW requires a gradient for every parameter")
            original.append((group["lr"], group["eps"], group["weight_decay"]))
        try:
            for group, (lr, eps, wd) in zip(self.param_groups, original, strict=True):
                step = group["uncorrected_step"] + 1
                beta1, beta2 = group["betas"]
                b1, s2 = 1 - beta1**step, math.sqrt(1 - beta2**step)
                group["lr"], group["eps"], group["weight_decay"] = (
                    lr * b1 / s2,
                    eps / s2,
                    wd * s2 / b1,
                )
            result = super().step()
            for group in self.param_groups:
                group["uncorrected_step"] += 1
            return result
        finally:
            for group, (lr, eps, wd) in zip(self.param_groups, original, strict=True):
                group["lr"], group["eps"], group["weight_decay"] = lr, eps, wd


def lr_at(
    step: int,
    steps: int = RECIPE.steps,
    lr: float = RECIPE.lr,
    warmup: int = RECIPE.warmup,
    min_lr_frac: float = RECIPE.min_lr_frac,
) -> float:
    """Linear warmup lr*(step+1)/warmup, then cosine from lr down to lr*min_lr_frac."""
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def build_model(arch: Arch, init_seed: int) -> SpecGPT:
    """Seed torch's global RNG (init, then dropout) and build the model on CPU."""
    torch.manual_seed(init_seed)
    model = SpecGPT(arch)
    expected = count_params(arch).total
    if count_parameters(model) != expected:
        raise RuntimeError(f"model has {count_parameters(model)} parameters, spec says {expected}")
    return model


# A numeric literal assigned to one of spec.py's EST_* job-time coefficients.
_EST_VALUE = re.compile(rb"^(EST_[A-Z_]+ = )[-+0-9.eE_]+$", re.MULTILINE)


def task_code_hash(package_dir: Path = Path(__file__).parent) -> str:
    """sha256 over this package's source files (provenance of the frozen task code).

    The numbers assigned to spec.py's EST_* coefficients are masked: they are refit after
    calibration, do not affect training, and FROZEN_PROTOCOL.json pins them instead. Any other
    edit, including to MAX_EST_SECONDS or to the est_seconds formula, changes the hash.
    """
    digest = hashlib.sha256()
    for path in sorted(package_dir.glob("*.py")):
        source = path.read_bytes()
        if path.name == "spec.py":
            source = _EST_VALUE.sub(rb"\1<est>", source)
        digest.update(path.name.encode() + b"\0" + source + b"\0")
    return digest.hexdigest()


def _driver_version() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None


def _env(device: torch.device) -> Env:
    cuda = device.type == "cuda"
    return {
        "torch": str(torch.__version__),  # a str subclass that needs torch to unpickle
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "driver": _driver_version() if cuda else None,
        "task_code_hash": task_code_hash(),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _short(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:300]


class _Collector:
    """Runs the after-training statistics: times them and keeps their errors (a failed
    statistic never changes the run's status)."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self.errors: list[str] = []

    def run(self, what: str, fn: Callable[[], T]) -> T | None:
        start = time.perf_counter()
        try:
            return fn()
        except Exception as exc:
            self.errors.append(f"{what}: {_short(exc)}")
            return None
        finally:
            self.seconds += time.perf_counter() - start


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parameter_tables(model: torch.nn.Module) -> tuple[dict[str, int], list[ParamTensor]]:
    """Parameters per module (tok, pos, ln_f, attns.<ID>, ffns.<ID>, branch_scales.<key>) and
    per tensor (state_dict key, shape, numel), in the model's parameter order."""
    by_module: dict[str, int] = {}
    by_tensor: list[ParamTensor] = []
    for name, param in model.named_parameters():
        parts = name.split(".")
        module = ".".join(parts[:2]) if parts[0] in ("attns", "ffns", "branch_scales") else parts[0]
        by_module[module] = by_module.get(module, 0) + param.numel()
        by_tensor.append({"name": name, "shape": list(param.shape), "numel": param.numel()})
    return by_module, by_tensor


def _memory(device: torch.device) -> Memory:
    if device.type != "cuda":
        return {
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
            "device_total_bytes": None,
        }
    return {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "device_total_bytes": int(torch.cuda.get_device_properties(device).total_memory),
    }


def check_memory(arch: Arch, device: torch.device) -> None:
    """Raise torch.cuda.OutOfMemoryError if the parameters, their gradients and AdamW's moments
    alone exceed the GPU's memory: training could never run, and building such a model on the
    CPU first could exhaust the host instead of failing cleanly."""
    if device.type != "cuda":
        return
    total = int(torch.cuda.get_device_properties(device).total_memory)
    params = count_params(arch).total
    need = STATE_BYTES_PER_PARAM * params
    if need > total:
        raise torch.cuda.OutOfMemoryError(
            f"{params:,} parameters need {need / 1e9:,.1f} GB for fp32 weights, gradients and "
            f"AdamW state ({STATE_BYTES_PER_PARAM} bytes each), more than the GPU's "
            f"{total / 1e9:.1f} GB"
        )


class _Run:
    """Mutable state of one training run; train() drives it."""

    def __init__(
        self,
        arch: Arch,
        seed: int,
        init_seed_offset: int,
        device: torch.device,
        data_dir: Path,
        compile_model: bool,
        started: float,
        stats_cb: Callable[[StepStats], None] | None = None,
    ):
        self.started = started
        self.stats_cb = stats_cb
        self.device = device
        self.model = build_model(arch, seed + init_seed_offset).to(device)
        self.params = count_params(arch).total
        self.train_examples = data.load_examples(data_dir, "train")
        self.dev_packed = data.pack(data.load_examples(data_dir, "dev"), rng=None)
        self.diag_packed = data.train_diag_subset(self.train_examples)
        self.blocks = data.training_blocks(self.train_examples, seed, RECIPE.batch_rows)
        self.opt = AdamWNoBiasCorrection(
            self.model.parameters(),
            lr=lr_at(0),
            betas=RECIPE.betas,
            eps=RECIPE.eps,
            weight_decay=RECIPE.weight_decay,
            fused=device.type == "cuda",
        )
        self.hidden_fn: HiddenFn = self.model.hidden_states
        if compile_model:
            # Default mode with inductor's matmul shape padding (the pad_mm pass) off: in torch
            # 2.7 it pads the attention-score product q.k^T up to a multiple of 8 in the head
            # dimension when that benchmarks faster, and the padded kernel breaks for many head
            # dims (non-finite gradients or an illegal memory access, depending on the head dim,
            # the head count and even the container; notes/hardening.md "Head-dimension rule").
            # Shapes that need no padding, such as the baseline's, compile as before. torch.compile
            # takes `mode` or `options`, not both; mode "default" sets no options.
            self.hidden_fn = torch.compile(
                self.model.hidden_states, dynamic=False, options={"shape_padding": False}
            )
        self.best_state: dict[str, torch.Tensor] = {}  # best-dev checkpoint, kept in memory
        self.best_dev: float | None = None
        self.best_step: int | None = None
        self.curve: list[CurvePoint] = []
        self.steps_done = 0
        self.answer_tokens_seen = 0
        self.window_loss = torch.zeros((), device=device)
        self.window_count = 0
        self.compile_s = self.train_s = self.eval_s = 0.0
        # Step statistics: separate accumulators, read every STATS_EVERY steps.
        self.step_stats: list[StepStats] = []
        self.stats_loss = torch.zeros((), device=device)
        self.stats_norms = torch.zeros(STATS_EVERY, device=device)
        self.stats_steps = self.stats_count = self.stats_timed = 0
        self.stats_time = 0.0
        self.stats_lr = 0.0
        self.holds_best = False  # the model holds best_state (loaded after training)

    def evaluate(self, progress_cb: Callable[[CurvePoint], None] | None) -> None:
        _sync(self.device)
        start = time.perf_counter()
        dev_ce = evaluate(self.model, self.dev_packed, RECIPE.batch_rows, RECIPE.precision)
        diag_ce = evaluate(self.model, self.diag_packed, RECIPE.batch_rows, RECIPE.precision)
        train_loss = None
        if self.window_count:
            train_loss = float((self.window_loss / self.window_count).cpu())
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"non-finite training loss before step {self.steps_done}")
            self.window_loss.zero_()
            self.window_count = 0
        if self.best_dev is None or dev_ce < self.best_dev:
            self.best_dev, self.best_step = dev_ce, self.steps_done
            self.best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            numel = sum(v.numel() for v in self.best_state.values())
            if numel != self.params:
                raise RuntimeError(f"checkpoint has {numel} elements, spec says {self.params}")
        point: CurvePoint = {
            "step": self.steps_done,
            "dev_ce": dev_ce,
            "train_diag_ce": diag_ce,
            "train_loss": train_loss,
            "elapsed_s": round(time.perf_counter() - self.started, 3),
        }
        self.curve.append(point)
        self.eval_s += time.perf_counter() - start
        if progress_cb is not None:
            progress_cb(point)

    def train_step(self) -> None:
        start = time.perf_counter()
        packed = next(self.blocks)
        batch = prepare_batch(packed, 0, RECIPE.batch_rows, self.device)
        for group in self.opt.param_groups:
            group["lr"] = lr_at(self.steps_done)
        self.opt.zero_grad(set_to_none=True)
        loss_sum = answer_loss(self.model, batch, RECIPE.precision, self.hidden_fn)
        (loss_sum / batch.n_targets).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), RECIPE.clip)
        if not torch.isfinite(grad_norm):  # synchronizes, like the reference's error_if_nonfinite
            raise FloatingPointError(f"non-finite loss or gradient at step {self.steps_done}")
        self.opt.step()
        self.window_loss += loss_sum.detach()
        self.window_count += batch.n_targets
        self.answer_tokens_seen += batch.n_targets
        self.stats_norms[self.stats_steps] = grad_norm.detach()
        self.stats_loss += loss_sum.detach()
        self.stats_count += batch.n_targets
        self.stats_lr = lr_at(self.steps_done)
        self.stats_steps += 1
        if self.steps_done == 0:
            _sync(self.device)
            self.compile_s = time.perf_counter() - start
        else:
            seconds = time.perf_counter() - start
            self.train_s += seconds
            self.stats_time += seconds
            self.stats_timed += 1
        self.steps_done += 1
        if self.stats_steps == STATS_EVERY:
            self.flush_stats()

    def flush_stats(self) -> None:
        """Append the open window's StepStats row (if it has steps) and reset it."""
        n = self.stats_steps
        if not n:
            return
        norms = self.stats_norms[:n].tolist()
        timed, seconds = self.stats_timed, self.stats_time
        self.step_stats.append(
            {
                "step": self.steps_done,
                "train_loss": float((self.stats_loss / self.stats_count).cpu()),
                "grad_norm": sum(norms) / n,
                "grad_norm_max": max(norms),
                "clipped": sum(x > RECIPE.clip for x in norms),
                "lr": self.stats_lr,
                "step_time_s": round(seconds / timed, 6) if timed else None,
                "tokens_per_s": round(TOKENS_PER_STEP * timed / seconds, 1) if seconds else None,
                "answer_tokens": self.stats_count,
                "elapsed_s": round(time.perf_counter() - self.started, 3),
            }
        )
        self.stats_loss.zero_()
        self.stats_steps = self.stats_count = self.stats_timed = 0
        self.stats_time = 0.0
        if self.stats_cb is not None:
            self.stats_cb(self.step_stats[-1])

    def load_best(self) -> None:
        """Put the best-dev checkpoint into the model (after training)."""
        if not self.holds_best and self.best_step != self.steps_done:
            self.model.load_state_dict(self.best_state)
        self.holds_best = True

    def heldout(self, data_dir: Path) -> tuple[HeldoutPerConv, float, float]:
        """Per-conversation held-out sums, and the CE of the best-dev and final-step weights."""
        examples = data.load_examples(data_dir, "validation")
        final_sums, counts = per_conversation(self.model, examples, RECIPE.precision)
        best_sums = final_sums
        if self.best_step != self.steps_done:
            self.load_best()
            best_sums, _ = per_conversation(self.model, examples, RECIPE.precision)
        per_conv: HeldoutPerConv = {
            "counts": counts.tolist(),
            "sums": best_sums.tolist(),
            "sums_final_step": final_sums.tolist(),
        }
        n = counts.sum()
        return per_conv, float(best_sums.sum() / n), float(final_sums.sum() / n)

    def dev_per_conv(self) -> DevPerConv:
        """Per-conversation dev CE sums at the best-dev checkpoint (dev split order)."""
        assert self.best_step is not None
        self.load_best()
        sums, counts = per_conversation_packed(
            self.model, self.dev_packed, RECIPE.batch_rows, RECIPE.precision
        )
        return {"step": self.best_step, "counts": counts.tolist(), "sums": sums.tolist()}

    def save_checkpoints(self, directory: Path) -> dict[str, CheckpointFile]:
        """The best-dev and the current (final) weights as CPU state_dicts (torch.save)."""
        directory.mkdir(parents=True, exist_ok=True)
        final_state = self.model.state_dict()
        states = {"best": (self.best_state, self.best_step), "final": (final_state, None)}
        out: dict[str, CheckpointFile] = {}
        for which, (state, step) in states.items():
            path = directory / CHECKPOINT_FILES[which]
            torch.save({k: v.detach().to("cpu") for k, v in state.items()}, path)
            out[which] = {
                "file": path.name,
                "step": self.steps_done if step is None else step,
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
        return out


def train(
    spec: dict[str, object],
    seed: int,
    stop_at: int = RECIPE.steps,
    eval_heldout: bool = False,
    init_seed_offset: int = 0,
    deadline_unix: float | None = None,
    progress_cb: Callable[[CurvePoint], None] | None = None,
    *,
    data_dir: Path = data.DEFAULT_DATA_DIR,
    device: str | None = None,
    compile_model: bool = True,
    timeout_unix: float | None = None,
    checkpoint_dir: Path | None = None,
    stats_cb: Callable[[StepStats], None] | None = None,
) -> RunResult:
    """Train one spec with the frozen recipe and return its RunResult (JSON primitives only).

    - seed sets the data order (and, plus init_seed_offset, the init and dropout RNG);
      init_seed_offset is for A/A tests and changes nothing else.
    - stop_at truncates the same 5,000-step schedule (the LR curve does not change).
    - eval_heldout scores the best-dev checkpoint and the final weights on validation.json with
      the per-conversation scorer; it is the only path that reads validation.json.
    - deadline_unix / timeout_unix: stop before the next step once time.time() passes them,
      returning status "deadline" / "timeout" with the partial curve (no extra evaluation).
    - progress_cb(point) runs after each evaluation, stats_cb(row) after each step_stats row.
    - checkpoint_dir: save the best-dev and final weights there (`CHECKPOINT_FILES`) once
      training ends, if any evaluation ran (also for a failed run).
    - Non-finite loss, out of memory (also while building the model, or a model whose
      parameters, gradients and AdamW state alone exceed the GPU) or any other error during
      training returns status "failed" with the partial curve; an invalid spec or bad arguments
      raise. A failed statistic or checkpoint is reported in `stats_error` and never changes the
      status.
    """
    started = time.perf_counter()
    arch = parse(spec)
    if not 1 <= stop_at <= RECIPE.steps:
        raise ValueError(f"stop_at must be in [1, {RECIPE.steps}], got {stop_at}")
    if seed < 0 or seed + init_seed_offset < 0:
        raise ValueError("seed and seed + init_seed_offset must be non-negative")
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if torch_device.type == "cuda":
        # BF16 autocast uses tensor cores; FP32 matmuls (e.g. the optimizer) stay IEEE.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(torch_device)
    try:
        check_memory(arch, torch_device)
        run = _Run(
            arch, seed, init_seed_offset, torch_device, data_dir, compile_model, started, stats_cb
        )
    except Exception as exc:  # out of memory while building: the run's outcome
        return _unbuilt(arch, seed, init_seed_offset, stop_at, _short(exc), started, torch_device)
    setup_s = time.perf_counter() - started
    status: Status = "done"
    error: str | None = None
    heldout: HeldoutPerConv | None = None
    heldout_ce = heldout_ce_final_step = None
    run.model.train()
    try:
        while True:
            now = time.time()
            if deadline_unix is not None and now >= deadline_unix:
                status = "deadline"
                break
            if timeout_unix is not None and now >= timeout_unix:
                status = "timeout"
                break
            if run.steps_done % RECIPE.eval_every == 0 or run.steps_done == stop_at:
                run.evaluate(progress_cb)
            if run.steps_done == stop_at:
                break
            run.train_step()
    except Exception as exc:  # the run's outcome, reported with its partial curve
        status, error = "failed", _short(exc)
    stats = _Collector()
    stats.run("step_stats", run.flush_stats)
    checkpoints: dict[str, CheckpointFile] | None = None
    if checkpoint_dir is not None and run.curve:
        checkpoints = stats.run("checkpoints", lambda: run.save_checkpoints(checkpoint_dir))
    if eval_heldout and status == "done":
        start = time.perf_counter()
        try:
            heldout, heldout_ce, heldout_ce_final_step = run.heldout(data_dir)
        except Exception as exc:
            status, error = "failed", _short(exc)
        run.eval_s += time.perf_counter() - start
    dev_per_conv: DevPerConv | None = None
    if status != "failed" and run.best_step is not None:
        dev_per_conv = stats.run("dev_per_conv", run.dev_per_conv)
    by_module, by_tensor = parameter_tables(run.model)
    last = run.curve[-1] if run.curve else None
    return {
        "params": run.params,
        "spec_hash": spec_hash(arch),
        "seed": seed,
        "init_seed_offset": init_seed_offset,
        "stop_at": stop_at,
        "steps_done": run.steps_done,
        "status": status,
        "error": error,
        "best_dev_ce": run.best_dev,
        "best_step": run.best_step,
        "final_dev_ce": last["dev_ce"] if last else None,
        "final_train_diag_ce": last["train_diag_ce"] if last else None,
        "curve": run.curve,
        "heldout_ce": heldout_ce,
        "heldout_ce_final_step": heldout_ce_final_step,
        "heldout_per_conv": heldout,
        "answer_tokens_seen": run.answer_tokens_seen,
        "timings": {
            "setup_s": round(setup_s, 3),
            "compile_s": round(run.compile_s, 3),
            "train_s": round(run.train_s, 3),
            "eval_s": round(run.eval_s, 3),
            "stats_s": round(stats.seconds, 3),
            "total_s": round(time.perf_counter() - started, 3),
        },
        "env": _env(torch_device),
        "step_stats_every": STATS_EVERY,
        "step_stats": run.step_stats,
        "dev_per_conv": dev_per_conv,
        "params_by_module": by_module,
        "params_by_tensor": by_tensor,
        "memory": _memory(torch_device),
        "checkpoints": checkpoints,
        "stats_error": "; ".join(stats.errors)[:600] if stats.errors else None,
    }


def _unbuilt(
    arch: Arch,
    seed: int,
    init_seed_offset: int,
    stop_at: int,
    error: str,
    started: float,
    device: torch.device,
) -> RunResult:
    """The failed RunResult of a run whose model could not be built (e.g. out of memory)."""
    total_s = round(time.perf_counter() - started, 3)
    return {
        "params": count_params(arch).total,
        "spec_hash": spec_hash(arch),
        "seed": seed,
        "init_seed_offset": init_seed_offset,
        "stop_at": stop_at,
        "steps_done": 0,
        "status": "failed",
        "error": error,
        "best_dev_ce": None,
        "best_step": None,
        "final_dev_ce": None,
        "final_train_diag_ce": None,
        "curve": [],
        "heldout_ce": None,
        "heldout_ce_final_step": None,
        "heldout_per_conv": None,
        "answer_tokens_seen": 0,
        "timings": {
            "setup_s": total_s,
            "compile_s": 0.0,
            "train_s": 0.0,
            "eval_s": 0.0,
            "stats_s": 0.0,
            "total_s": total_s,
        },
        "env": _env(device),
        "step_stats_every": STATS_EVERY,
        "step_stats": [],
        "dev_per_conv": None,
        "params_by_module": {},
        "params_by_tensor": [],
        "memory": _memory(device),
        "checkpoints": None,
        "stats_error": None,
    }
