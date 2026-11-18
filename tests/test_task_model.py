"""SpecGPT: parameter counts, FLOPs, bit-identity with the upstream model, masking, packing."""

from __future__ import annotations

import copy
import importlib.util
import sys
from types import ModuleType
from typing import Any

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from nasbench.task import data, evaluate
from nasbench.task import spec as S
from nasbench.task.model import SharedFFN, SpecGPT, count_parameters
from nasbench.task.train import build_model

from .test_task_spec import UPSTREAM, candidate_c, composite, needs_upstream


def upstream_model_module() -> ModuleType:
    """Upstream's cuda_model.py, loaded by path (it imports only torch)."""
    path = UPSTREAM / "nas" / "cuda_model.py"
    module_spec = importlib.util.spec_from_file_location("upstream_cuda_model", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module  # dataclasses look their module up here
    module_spec.loader.exec_module(module)
    return module


def to_upstream(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(frame, spec) in upstream's expanded format for one of our specs."""
    applications = sum(layer.get("loop", 1) for layer in spec["layers"])
    frame = {"vocab_size": 32768, "max_len": 1024, "n_layers": applications, "dropout": 0.1}
    frame.update(d_model=spec["d_model"], n_heads=spec["n_heads"], d_ff=1)
    upstream_spec = {"search_space": "expanded", **copy.deepcopy(spec)}
    for key in ("format", "d_model", "n_heads"):
        del upstream_spec[key]
    return frame, upstream_spec


def specs() -> list[dict[str, Any]]:
    out = [S.baseline_spec(), composite()]
    return [*out, candidate_c()] if UPSTREAM.exists() else out


def packed_rows(t: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two rows of three conversations each, the second ending in padding."""
    gen = torch.Generator().manual_seed(3)
    inputs = torch.randint(6, S.VOCAB_SIZE, (2, t), generator=gen)
    lengths = [t // 3, t // 2, t - t // 3 - t // 2]
    pos = torch.cat([torch.arange(n) for n in lengths]).repeat(2, 1)
    seg = torch.cat([torch.full((n,), s) for s, n in enumerate(lengths)]).repeat(2, 1)
    seg[1, -5:] = -1
    return inputs, pos, seg


@pytest.mark.parametrize("spec", specs(), ids=lambda s: s.get("name", f"d{s['d_model']}"))
def test_parameter_count_equals_numel(spec: dict[str, Any]) -> None:
    arch = S.parse(spec)
    with torch.device("meta"):
        model = SpecGPT(arch)
    expected = S.count_params(arch).total
    assert count_parameters(model) == expected
    assert sum(t.numel() for t in model.state_dict().values()) == expected  # no persistent buffers
    assert all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters())


@needs_upstream
@pytest.mark.parametrize("spec", specs(), ids=lambda s: s.get("name", f"d{s['d_model']}"))
def test_bit_identical_to_upstream(spec: dict[str, Any]) -> None:
    upstream = upstream_model_module()
    frame, upstream_spec = to_upstream(spec)
    torch.manual_seed(1701)
    theirs = upstream.SpecGPT(upstream_spec, upstream.Config(**frame)).eval()
    ours = build_model(S.parse(spec), 1701).eval()
    their_state, our_state = theirs.state_dict(), ours.state_dict()
    # Order too: the fused optimizer and the grad-norm clip reduce in parameter order.
    assert list(their_state) == list(our_state)
    assert [n for n, _ in theirs.named_parameters()] == [n for n, _ in ours.named_parameters()]
    for key, value in their_state.items():
        torch.testing.assert_close(value, our_state[key], atol=0, rtol=0, msg=key)
    inputs, pos, seg = packed_rows(48)
    with torch.no_grad():
        torch.testing.assert_close(theirs(inputs, pos, seg), ours(inputs, pos, seg), atol=0, rtol=0)
    theirs.train()
    ours.train()
    torch.manual_seed(5)
    expected = theirs(inputs, pos, seg)
    torch.manual_seed(5)
    torch.testing.assert_close(ours(inputs, pos, seg), expected, atol=0, rtol=0)  # same dropout


@pytest.mark.parametrize("spec", specs(), ids=lambda s: s.get("name", f"d{s['d_model']}"))
def test_flops_formula_matches_flop_counter(spec: dict[str, Any]) -> None:
    arch = S.parse(spec)
    model = SpecGPT(arch).eval()
    t = S.N_POSITIONS
    inputs = torch.randint(6, S.VOCAB_SIZE, (1, t))
    pos, seg = torch.arange(t)[None], torch.zeros(1, t, dtype=torch.long)
    # The math backend decomposes attention into matmuls the counter sees on CPU.
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        model(inputs, pos, seg)
    assert counter.get_total_flops() == S.flops_per_token(arch) * t


def test_no_cross_conversation_or_future_leakage() -> None:
    model = build_model(S.parse(composite()), 0).eval()
    inputs, pos, seg = packed_rows(12)  # conversations at [0, 4), [4, 10), [10, 12)
    with torch.no_grad():
        reference = model(inputs, pos, seg)
        changed = inputs.clone()
        changed[:, :4] = 7  # another conversation
        torch.testing.assert_close(
            model(changed, pos, seg)[:, 4:], reference[:, 4:], atol=0, rtol=0
        )
        changed = inputs.clone()
        changed[:, 6:10] = 7  # the future of position 5
        torch.testing.assert_close(
            model(changed, pos, seg)[:, :6], reference[:, :6], atol=0, rtol=0
        )
        assert not torch.equal(model(changed, pos, seg)[:, 6:10], reference[:, 6:10])


def test_transpose_tie() -> None:
    model = build_model(S.parse(composite()), 0)
    ffn = model.ffns["F1"]
    assert isinstance(ffn, SharedFFN)
    assert "down.weight" not in dict(ffn.named_parameters())
    x = torch.randn(2, 3, 32)
    expected = torch.nn.functional.gelu(ffn.up(ffn.ln(x)), approximate="tanh") @ ffn.up.weight
    torch.testing.assert_close(ffn(x), expected)


def test_packed_equals_unpacked_eval() -> None:
    """The packed dev path and the per-conversation held-out scorer agree (FP32)."""
    examples = data.load_examples(data.DEFAULT_DATA_DIR, "dev")[:40]
    model = build_model(S.parse(composite()), 0)
    packed = evaluate.evaluate(model, data.pack(examples, None), 8, "fp32")
    sums, counts = evaluate.per_conversation(model, examples, "fp32")
    assert counts.sum() == sum(int(sup[1:].sum()) for _, sup in examples)
    assert packed == pytest.approx(sums.sum() / counts.sum(), abs=1e-5)
    assert model.training  # evaluation restores the mode
