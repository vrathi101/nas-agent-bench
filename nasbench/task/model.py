"""SpecGPT: the pre-LayerNorm decoder a spec describes.

Semantics, parameter names and order, module construction order and initialization are those
of the reference implementation, so a seed gives bit-identical initial weights, dropout masks and
optimizer reductions:

- Embedding: x = dropout(tok[inputs] + pos[positions]); the output head is tok (tied).
- Each present sublayer of a layer entry, in the entry's `order`:
  x = x + scale * dropout(sublayer(LN(x))), where the LayerNorm belongs to the sublayer, so a
  shared ID shares its LayerNorm too. Fixed scale 1.0 skips the multiply.
- An entry with loop k runs k times; with inject, every repeat after the first runs on
  x + entry_input instead of x. Scalars belong to the entry and are reused across its repeats.
- Final LayerNorm, then logits = h @ tok.weight^T.
- Attention is causal and restricted to equal segment IDs (packed conversations never see each
  other); no attention dropout.
- Init (after construction, in first-appearance order): tok, pos, qkv and FFN up ~ N(0, 0.02);
  attention out and FFN down ~ N(0, 0.02 / sqrt(2 * applications)); LayerNorm weight 1, bias 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .spec import DROPOUT, INIT_STD, KINDS, LAYERNORM_EPS, N_POSITIONS, VOCAB_SIZE, Arch, Layer

ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "gelu": partial(F.gelu, approximate="none"),
    "gelu_tanh": partial(F.gelu, approximate="tanh"),
    "relu": F.relu,
    "relu2": lambda x: F.relu(x).square(),
    "silu": F.silu,
}


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x_btd: torch.Tensor, mask_b1tt: torch.Tensor) -> torch.Tensor:
        b, t, d = x_btd.shape
        q, k, v = (
            z.reshape(b, t, self.n_heads, -1).transpose(1, 2) for z in self.qkv(x_btd).chunk(3, -1)
        )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_b1tt, dropout_p=0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class SharedAttention(nn.Module):
    """Pre-LN attention sublayer; the LayerNorm is part of (and shared with) the sublayer."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model, eps=LAYERNORM_EPS)
        self.attn = Attention(d_model, n_heads)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.attn(self.ln(x), mask)


class SharedFFN(nn.Module):
    """Pre-LN FFN sublayer: down(act(up(LN(x)))), or act(up(LN(x))) @ up.weight if tied."""

    def __init__(self, d_model: int, hidden: int, act: str, transpose_tie: bool):
        super().__init__()
        self.ln = nn.LayerNorm(d_model, eps=LAYERNORM_EPS)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = None if transpose_tie else nn.Linear(hidden, d_model, bias=False)
        self.act = ACTIVATIONS[act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.up(self.ln(x)))
        return h @ self.up.weight if self.down is None else self.down(h)


class SpecGPT(nn.Module):
    def __init__(self, arch: Arch):
        super().__init__()
        self.arch = arch
        d = arch.d_model
        self.tok = nn.Embedding(VOCAB_SIZE, d)
        self.pos = nn.Embedding(N_POSITIONS, d)
        self.attns = nn.ModuleDict()
        self.ffns = nn.ModuleDict()
        # First-appearance order; module construction consumes RNG, so it matters.
        for layer in arch.layers:
            if layer.attn is not None and layer.attn not in self.attns:
                self.attns[layer.attn] = SharedAttention(d, arch.n_heads)
            if layer.ffn is not None and layer.ffn not in self.ffns:
                f = arch.ffns[layer.ffn]
                self.ffns[layer.ffn] = SharedFFN(d, f.hidden, f.act, f.transpose_tie)
        self.ln_f = nn.LayerNorm(d, eps=LAYERNORM_EPS)
        self.drop = nn.Dropout(DROPOUT)
        self.branch_scales = nn.ParameterDict()
        for i, layer in enumerate(arch.layers):
            # (attn, ffn) order whatever the execution order, as in the reference: parameter
            # order sets the fused optimizer's and the grad-norm clip's reduction order.
            for kind, _, scale in sorted(layer.branches(), key=lambda b: KINDS.index(b[0])):
                key = f"L{i}_{kind}"
                if scale.learned:
                    self.branch_scales[key] = nn.Parameter(torch.tensor(scale.init))
                elif scale.init != 1.0:
                    # A 0-d FP32 tensor rather than a Python float, so fixed and learned scales
                    # round alike under BF16 autocast. Derived from the spec: not checkpointed.
                    self.register_buffer(
                        f"_fixed_scale_{key}", torch.tensor(scale.init), persistent=False
                    )
        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = INIT_STD / math.sqrt(2 * self.arch.applications)
        nn.init.normal_(self.tok.weight, std=INIT_STD)
        nn.init.normal_(self.pos.weight, std=INIT_STD)
        done: set[tuple[str, str]] = set()
        for layer in self.arch.layers:
            if layer.attn is not None and ("attn", layer.attn) not in done:
                done.add(("attn", layer.attn))
                attn = self._attn(layer.attn).attn
                nn.init.normal_(attn.qkv.weight, std=INIT_STD)
                nn.init.normal_(attn.out.weight, std=residual_std)
            if layer.ffn is not None and ("ffn", layer.ffn) not in done:
                done.add(("ffn", layer.ffn))
                ffn = self._ffn(layer.ffn)
                nn.init.normal_(ffn.up.weight, std=INIT_STD)
                if ffn.down is not None:
                    nn.init.normal_(ffn.down.weight, std=residual_std)

    def _attn(self, key: str) -> SharedAttention:
        module = self.attns[key]
        assert isinstance(module, SharedAttention)
        return module

    def _ffn(self, key: str) -> SharedFFN:
        module = self.ffns[key]
        assert isinstance(module, SharedFFN)
        return module

    def _scale(self, key: str) -> torch.Tensor | None:
        """The branch scalar, or None for a fixed 1.0 (no multiply)."""
        if key in self.branch_scales:
            return self.branch_scales[key]
        return getattr(self, f"_fixed_scale_{key}", None)

    def _entry(self, i: int, layer: Layer, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for kind, sublayer_id, _ in layer.branches():
            if kind == "attn":
                branch = self._attn(sublayer_id)(x, mask)
            else:
                branch = self._ffn(sublayer_id)(x)
            branch = self.drop(branch)
            scale = self._scale(f"L{i}_{kind}")
            x = x + (branch if scale is None else branch * scale)
        return x

    def hidden_states(
        self, inputs_bt: torch.Tensor, positions_bt: torch.Tensor, segments_bt: torch.Tensor
    ) -> torch.Tensor:
        """Final-LayerNorm states, before the tied vocabulary projection.

        A trainer can select answer positions here before F.linear(states, tok.weight), avoiding
        unused prompt-token logits while keeping their gradients through the network.
        """
        shape = inputs_bt.shape
        if len(shape) != 2 or positions_bt.shape != shape or segments_bt.shape != shape:
            raise ValueError(
                "inputs, positions and segments must have equal [batch, length] shapes"
            )
        t = shape[1]
        if t > N_POSITIONS:
            raise ValueError(f"sequence length {t} exceeds {N_POSITIONS}")
        causal_tt = torch.ones(t, t, dtype=torch.bool, device=inputs_bt.device).tril()
        same_segment_btt = segments_bt[:, :, None] == segments_bt[:, None, :]
        mask_b1tt = (same_segment_btt & causal_tt)[:, None, :, :]
        x = self.drop(self.tok(inputs_bt) + self.pos(positions_bt))
        for i, layer in enumerate(self.arch.layers):
            entry_input = x
            x = self._entry(i, layer, x, mask_b1tt)
            for _ in range(layer.loop - 1):
                x = self._entry(i, layer, x + entry_input if layer.inject else x, mask_b1tt)
        return self.ln_f(x)

    def forward(
        self, inputs_bt: torch.Tensor, positions_bt: torch.Tensor, segments_bt: torch.Tensor
    ) -> torch.Tensor:
        return F.linear(self.hidden_states(inputs_bt, positions_bt, segments_bt), self.tok.weight)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
