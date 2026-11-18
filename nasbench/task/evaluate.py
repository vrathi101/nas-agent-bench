"""Answer-token cross-entropy: the training loss, packed dev evaluation and held-out scoring.

The loss projects only supervised (answer) positions onto the tied vocabulary, under BF16
autocast, and computes CE in FP32 with reduction "sum". Evaluation CE is the answer-token
weighted mean over a whole split, accumulated in float64.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from .data import Example, Packed, pack
from .model import SpecGPT

Precision = Literal["bf16", "fp32"]
HiddenFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class Batch:
    inp: torch.Tensor
    seg: torch.Tensor
    pos: torch.Tensor
    answer_indices: torch.Tensor  # flat indices of supervised positions in [rows * seq_len]
    answer_targets: torch.Tensor
    n_targets: int


def autocast_context(device: torch.device, precision: Precision) -> AbstractContextManager[Any]:
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def prepare_batch(packed: Packed, start: int, batch_rows: int, device: torch.device) -> Batch:
    """Select supervised locations on CPU, avoiding CUDA nonzero synchronization."""
    rows = slice(start, start + batch_rows)
    inp, tgt, seg, pos, wt = (a[rows] for a in packed)
    idx = np.flatnonzero(wt.reshape(-1))
    if not len(idx):
        raise ValueError("batch contains no supervised answer tokens")
    if not np.all(wt.reshape(-1)[idx] == 1):
        raise ValueError("the fixed data pipeline must produce binary answer weights")

    def tensor(a: NDArray[Any]) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.long)

    return Batch(
        inp=tensor(inp),
        seg=tensor(seg),
        pos=tensor(pos),
        answer_indices=tensor(idx),
        answer_targets=tensor(tgt.reshape(-1)[idx]),
        n_targets=len(idx),
    )


def answer_loss(
    model: SpecGPT, batch: Batch, precision: Precision, hidden_fn: HiddenFn | None = None
) -> torch.Tensor:
    """Sum of answer-token CE; equal to masked CE over all positions."""
    fn = hidden_fn if hidden_fn is not None else model.hidden_states
    with autocast_context(batch.inp.device, precision):
        hidden = fn(batch.inp, batch.pos, batch.seg)
        selected = hidden.reshape(-1, hidden.shape[-1]).index_select(0, batch.answer_indices)
        logits = F.linear(selected, model.tok.weight)
        return F.cross_entropy(logits.float(), batch.answer_targets, reduction="sum")


@torch.inference_mode()
def evaluate(model: SpecGPT, packed: Packed, batch_rows: int, precision: Precision) -> float:
    """Answer-token-weighted mean CE over packed rows, dropout off."""
    previous_mode = model.training
    model.eval()
    device = next(model.parameters()).device
    total = torch.zeros((), device=device, dtype=torch.float64)
    count = 0
    try:
        for start in range(0, len(packed[0]), batch_rows):
            batch = prepare_batch(packed, start, batch_rows, device)
            total += answer_loss(model, batch, precision).double()
            count += batch.n_targets
        result = float((total / count).cpu())
        if not np.isfinite(result):
            raise FloatingPointError("non-finite evaluation loss")
        return result
    finally:
        model.train(previous_mode)


@torch.inference_mode()
def per_conversation(
    model: SpecGPT, examples: Sequence[Example], precision: Precision
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Per-conversation CE sums and answer-token counts, one unpacked conversation at a time.

    The held-out score is sums.sum() / counts.sum() (token-weighted; never average example
    means). Keeping the per-conversation terms allows a conversation-level bootstrap.
    """
    previous_mode = model.training
    model.eval()
    device = next(model.parameters()).device
    sums: list[float] = []
    counts: list[int] = []
    try:
        for example in examples:
            packed = pack([example], None, seq_len=len(example[0]) - 1)
            batch = prepare_batch(packed, 0, 1, device)
            value = float(answer_loss(model, batch, precision).cpu())
            if not np.isfinite(value):
                raise FloatingPointError("non-finite evaluation loss")
            sums.append(value)
            counts.append(batch.n_targets)
    finally:
        model.train(previous_mode)
    return np.asarray(sums, dtype=np.float64), np.asarray(counts, dtype=np.int64)


@torch.inference_mode()
def per_conversation_packed(
    model: SpecGPT, packed: Packed, batch_rows: int, precision: Precision
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Per-conversation answer-token CE sums and counts from packed rows, dropout off.

    Conversations are numbered in the order `pack` placed them, which for `pack(examples,
    rng=None)` is the order of `examples` (the dev split's order). The forward pass is the packed
    evaluation's (same rows, masks and positions); only the reduction differs (per token, summed
    per conversation in float64), so sums.sum() / counts.sum() agrees with `evaluate` up to
    summation order.
    """
    inp, _, seg, _, wt = packed
    members = seg.max(axis=1).astype(np.int64) + 1  # conversations per row (padding is -1)
    offsets = np.concatenate([np.zeros(1, np.int64), np.cumsum(members)[:-1]])
    conversation = np.where(seg >= 0, seg + offsets[:, None], -1)
    n_conversations = int(members.sum())
    previous_mode = model.training
    model.eval()
    device = next(model.parameters()).device
    sums = torch.zeros(n_conversations, dtype=torch.float64, device=device)
    counts = np.zeros(n_conversations, np.int64)
    try:
        for start in range(0, len(inp), batch_rows):
            batch = prepare_batch(packed, start, batch_rows, device)
            rows = slice(start, start + batch_rows)
            idx = np.flatnonzero(wt[rows].reshape(-1))  # prepare_batch's answer positions
            ids = conversation[rows].reshape(-1)[idx]
            with autocast_context(device, precision):
                hidden = model.hidden_states(batch.inp, batch.pos, batch.seg)
                selected = hidden.reshape(-1, hidden.shape[-1]).index_select(
                    0, batch.answer_indices
                )
                logits = F.linear(selected, model.tok.weight)
                losses = F.cross_entropy(logits.float(), batch.answer_targets, reduction="none")
            sums.index_add_(0, torch.as_tensor(ids, device=device), losses.double())
            np.add.at(counts, ids, 1)
        result = sums.cpu().numpy()
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("non-finite evaluation loss")
        return result, counts
    finally:
        model.train(previous_mode)
