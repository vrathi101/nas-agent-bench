"""Architecture specs (`nas-bench.arch.v1`): strict validation, parameters, FLOPs, time, hash.

The architecture rules are the upstream task's (amended 2026-11-15, notes/hardening.md "Upstream
alignment"): its 12 approved edits, which is exactly what the format can express, and
n_heads dividing d_model; the final-spec parameter limit is the broker's (per task). The
validator checks only the format (format key, ID syntax, no unknown keys, every declared FFN
used, values of the right type, positive integers where a size is required). FLOPs and
est_seconds are information, never a limit.

Stdlib only and Python 3.10 compatible. The same file is the harness validator, the source of
truth the trainer builds models from, and the `nasbench_spec` module shipped to agents.

A spec describes a pre-LayerNorm decoder. Everything not in the spec is pinned: tokenizer and
vocabulary (32,768), 1,024 learned absolute positions, input embedding tied to the output head,
bias-free linears, LayerNorm with weight and bias, a final LayerNorm, dropout 0.1, the init rule
and the training recipe.

    {"format": "nas-bench.arch.v1", "name": "optional", "description": "optional",
     "d_model": 384, "n_heads": 6,
     "layers": [{"attn": "A0", "ffn": "F0", "order": "attn_ffn", "loop": 1, "inject": false,
                 "attn_scale": 1.0, "ffn_scale": {"init": 1.0, "learned": false}}],
     "ffns": {"F0": {"hidden": 1536, "act": "gelu", "transpose_tie": false}}}

CLI: python -m nasbench.task.spec validate FILE... [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

FORMAT = "nas-bench.arch.v1"

# Pinned model frame (not expressible in a spec).
VOCAB_SIZE = 32_768
N_POSITIONS = 1_024
DROPOUT = 0.1
LAYERNORM_EPS = 1e-5
INIT_STD = 0.02
SCHEDULE_STEPS = 5_000

ACTIVATIONS = ("gelu", "gelu_tanh", "relu", "relu2", "silu")
ORDERS = ("attn_ffn", "ffn_attn")
ATTN_ID_PATTERN = "A[A-Za-z0-9_]{0,31}"
FFN_ID_PATTERN = "F[A-Za-z0-9_]{0,31}"

# Format rules (none of them limits the architecture). Sizes are positive JSON integers: at most
# 2**53 - 1, the largest integer a JSON number carries exactly (RFC 7493), which also keeps every
# derived count (parameters, FLOPs, est_seconds) finite.
MAX_JSON_INT = 2**53 - 1
MAX_TEXT_CHARS = 200
MAX_REPORTED_ERRORS = 20

# The reference model: 8 layers, d_model 384, 6 heads, FFN 1,536, GELU.
BASELINE_PARAMS = 27_144_960
BASELINE_FLOPS_PER_TOKEN = 66_060_288

# Job-time model for a 5,000-step job on one H100 (information only, never a limit; refit during
# calibration):
#   est = SETUP + COMPILE_BASE + COMPILE_PER_APPLICATION * applications + steps * per_step
#   per_step = STEP_BASE + STEP_PER_APPLICATION * applications
#              + STEP_PER_HEAD_APPLICATION * attention_applications * n_heads * k
#              + STEP_PER_MFLOP * flops_per_token / 1e6
# with k = SLOW_ATTENTION_FACTOR when head_dim is not a multiple of FAST_HEAD_DIM_MULTIPLE (the
# fused attention kernel needs that alignment; otherwise PyTorch falls back to a slower one).
# Apply a refit by changing only the numbers below: task_code_hash (train.py) masks them.
EST_SETUP_S = 3.09
EST_COMPILE_BASE_S = 2.93
EST_COMPILE_PER_APPLICATION_S = 1.08
EST_STEP_BASE_S = 0.00396
EST_STEP_PER_APPLICATION_S = 0.000452
EST_STEP_PER_HEAD_APPLICATION_S = 7.86e-05
EST_STEP_PER_MFLOP_S = 8.13e-05
EST_SLOW_ATTENTION_FACTOR = 1.9
FAST_HEAD_DIM_MULTIPLE = 8

Kind = Literal["attn", "ffn"]
KINDS: tuple[Kind, Kind] = ("attn", "ffn")
ID_PATTERNS: dict[Kind, re.Pattern[str]] = {
    "attn": re.compile(ATTN_ID_PATTERN),
    "ffn": re.compile(FFN_ID_PATTERN),
}
ROOT_REQUIRED = ("format", "d_model", "n_heads", "layers", "ffns")
ROOT_KEYS = (*ROOT_REQUIRED, "name", "description")
LAYER_REQUIRED = ("attn", "ffn")
LAYER_KEYS = (*LAYER_REQUIRED, "order", "loop", "inject", "attn_scale", "ffn_scale")
FFN_REQUIRED = ("hidden", "act")
FFN_KEYS = (*FFN_REQUIRED, "transpose_tie")
SCALE_KEYS = ("init", "learned")


class SpecError(ValueError):
    """The spec is malformed or outside the limits; `errors` lists every problem found."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class Scale:
    """Residual branch scalar: x = x + scale * dropout(sublayer(LN(x)))."""

    init: float
    learned: bool


@dataclass(frozen=True)
class Layer:
    attn: str | None
    ffn: str | None
    order: str
    loop: int
    inject: bool
    attn_scale: Scale
    ffn_scale: Scale

    def branches(self) -> list[tuple[Kind, str, Scale]]:
        """Present sublayers in execution order: (kind, ID, scale)."""
        slots = {"attn": (self.attn, self.attn_scale), "ffn": (self.ffn, self.ffn_scale)}
        kinds: tuple[Kind, Kind] = ("ffn", "attn") if self.order == "ffn_attn" else KINDS
        out: list[tuple[Kind, str, Scale]] = []
        for kind in kinds:
            sublayer_id, scale = slots[kind]
            if sublayer_id is not None:
                out.append((kind, sublayer_id, scale))
        return out


@dataclass(frozen=True)
class FFN:
    hidden: int
    act: str
    transpose_tie: bool


@dataclass(frozen=True)
class Arch:
    """A parsed, structurally valid spec (name and description dropped)."""

    d_model: int
    n_heads: int
    layers: tuple[Layer, ...]
    ffns: dict[str, FFN]

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def applications(self) -> int:
        """Layer applications: the sum of `loop` over entries."""
        return sum(layer.loop for layer in self.layers)

    def unique_ids(self, kind: Kind) -> list[str]:
        """Sublayer IDs in first-appearance order (module construction and init order)."""
        ids = (layer.attn if kind == "attn" else layer.ffn for layer in self.layers)
        return list(dict.fromkeys(i for i in ids if i is not None))


@dataclass(frozen=True)
class ParamBreakdown:
    tok_emb: int  # tied with the output head, counted once
    pos_emb: int
    attn: int  # unique attention modules: qkv (3 d^2) + out (d^2)
    ffn: int  # unique FFN modules: up (d * hidden) + down (hidden * d) unless transpose-tied
    layernorm: int  # weight + bias per unique sublayer, plus the final LayerNorm
    scalars: int  # learned residual scalars

    @property
    def total(self) -> int:
        return self.tok_emb + self.pos_emb + self.attn + self.ffn + self.layernorm + self.scalars


# ---------------------------------------------------------------------------------------------
# Parsing


def _show(value: object) -> str:
    try:
        text = json.dumps(value, allow_nan=True)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value: object) -> float | None:
    """The value as a finite float, or None (not a number, NaN, infinite, or an integer too
    large for a float)."""
    if not _is_number(value):
        return None
    try:
        number = float(cast(float, value))
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


class _Parser:
    """Collects every error with its JSON path instead of stopping at the first."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def error(self, path: str, message: str) -> None:
        self.errors.append(f"{path}: {message}")

    def object(
        self, value: object, path: str, allowed: tuple[str, ...], required: tuple[str, ...]
    ) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            self.error(path, f"must be a JSON object, got {_show(value)}")
            return None
        obj = cast(dict[str, Any], value)
        for key in obj:
            if key not in allowed:
                self.error(path, f"unknown key {_show(key)}; allowed keys: {', '.join(allowed)}")
        for key in required:
            if key not in obj:
                self.error(path, f"missing required key {_show(key)}")
        return obj

    def positive(self, value: object, path: str) -> int | None:
        """A positive JSON integer (at most MAX_JSON_INT)."""
        if not _is_int(value) or cast(int, value) < 1:
            self.error(path, f"must be a positive integer, got {_show(value)}")
            return None
        if cast(int, value) > MAX_JSON_INT:
            self.error(
                path,
                f"must be at most 2**53 - 1 (the largest integer a JSON number carries exactly), "
                f"got {_show(value)}",
            )
            return None
        return cast(int, value)

    def boolean(self, value: object, path: str) -> bool | None:
        if not isinstance(value, bool):
            self.error(path, f"must be true or false, got {_show(value)}")
            return None
        return value

    def scale(self, value: object, path: str) -> Scale | None:
        if isinstance(value, dict):
            obj = self.object(value, path, SCALE_KEYS, SCALE_KEYS)
            assert obj is not None
            init = self.scale_value(obj["init"], f"{path}.init") if "init" in obj else None
            learned = self.boolean(obj["learned"], f"{path}.learned") if "learned" in obj else None
            return None if init is None or learned is None else Scale(init, learned)
        if not _is_number(value):
            self.error(
                path, f'must be a number or {{"init": number, "learned": bool}}, got {_show(value)}'
            )
            return None
        init = self.scale_value(value, path)
        return None if init is None else Scale(init, False)

    def scale_value(self, value: object, path: str) -> float | None:
        number = _finite(value)
        if number is None:
            self.error(path, f"must be a finite number, got {_show(value)}")
            return None
        return number + 0.0  # + 0.0 maps -0.0 to 0.0

    def sublayer_id(self, value: object, path: str, kind: Kind) -> str | None:
        """The ID, or None for a deleted (or invalid) sublayer."""
        if value is None:
            return None
        pattern = ID_PATTERNS[kind]
        if not isinstance(value, str):
            self.error(path, f"must be an ID string or null, got {_show(value)}")
        elif not pattern.fullmatch(value):
            self.error(path, f"ID {_show(value)} must match {pattern.pattern}")
        else:
            return value
        return None

    def layer(self, raw: object, i: int) -> Layer | None:
        path = f"layers[{i}]"
        obj = self.object(raw, path, LAYER_KEYS, ())
        if obj is None:
            return None
        n_errors = len(self.errors)
        for kind in KINDS:
            if kind not in obj:
                name = "attention" if kind == "attn" else "FFN"
                self.error(
                    path, f'missing required key "{kind}" (an ID, or null to delete the {name})'
                )
            elif obj[kind] is None and f"{kind}_scale" in obj:
                self.error(f"{path}.{kind}_scale", f"not allowed when {kind} is null")
        ids = {kind: self.sublayer_id(obj.get(kind), f"{path}.{kind}", kind) for kind in KINDS}
        if "attn" in obj and "ffn" in obj and obj["attn"] is None and obj["ffn"] is None:
            self.error(path, "attn and ffn cannot both be null")
        order = obj.get("order", "attn_ffn")
        if order not in ORDERS:
            options = ", ".join(_show(o) for o in ORDERS)
            self.error(f"{path}.order", f"must be one of {options}, got {_show(order)}")
        loop = self.positive(obj.get("loop", 1), f"{path}.loop")
        inject = self.boolean(obj.get("inject", False), f"{path}.inject")
        if inject and loop == 1:
            self.error(f"{path}.inject", "requires loop > 1")
        scales = {k: self.scale(obj.get(f"{k}_scale", 1.0), f"{path}.{k}_scale") for k in KINDS}
        if len(self.errors) > n_errors:
            return None
        return Layer(
            attn=ids["attn"],
            ffn=ids["ffn"],
            order=cast(str, order),
            loop=cast(int, loop),
            inject=cast(bool, inject),
            attn_scale=cast(Scale, scales["attn"]),
            ffn_scale=cast(Scale, scales["ffn"]),
        )

    def ffn(self, raw: object, path: str) -> FFN | None:
        obj = self.object(raw, path, FFN_KEYS, FFN_REQUIRED)
        if obj is None:
            return None
        n_errors = len(self.errors)
        hidden = act = None
        if "hidden" in obj:
            hidden = self.positive(obj["hidden"], f"{path}.hidden")
        if "act" in obj:
            act = obj["act"]
            if act not in ACTIVATIONS:
                options = ", ".join(_show(a) for a in ACTIVATIONS)
                self.error(f"{path}.act", f"must be one of {options}, got {_show(act)}")
        tie = self.boolean(obj.get("transpose_tie", False), f"{path}.transpose_tie")
        if len(self.errors) > n_errors:
            return None
        return FFN(hidden=cast(int, hidden), act=cast(str, act), transpose_tie=cast(bool, tie))

    def text(self, obj: dict[str, Any], key: str) -> None:
        if key in obj and (not isinstance(obj[key], str) or len(obj[key]) > MAX_TEXT_CHARS):
            self.error(key, f"must be a string of at most {MAX_TEXT_CHARS} characters")

    def frame(self, obj: dict[str, Any]) -> tuple[int | None, int | None]:
        if "format" in obj and obj["format"] != FORMAT:
            self.error("format", f"must be {_show(FORMAT)}, got {_show(obj['format'])}")
        for key in ("name", "description"):
            self.text(obj, key)
        d_model = n_heads = None
        if "d_model" in obj:
            d_model = self.positive(obj["d_model"], "d_model")
        if "n_heads" in obj:
            n_heads = self.positive(obj["n_heads"], "n_heads")
        if d_model is not None and n_heads is not None and d_model % n_heads:
            self.error("n_heads", f"{n_heads} does not divide d_model {d_model}")
            n_heads = None
        return d_model, n_heads

    def spec(self, raw: object) -> Arch | None:
        obj = self.object(raw, "spec", ROOT_KEYS, ROOT_REQUIRED)
        if obj is None:
            return None
        d_model, n_heads = self.frame(obj)
        raw_layers = self.layer_list(obj)
        layers = [self.layer(entry, i) for i, entry in enumerate(raw_layers or [])]
        ffns = self.ffn_table(obj)
        if raw_layers is not None and ffns is not None:
            self.check_ffn_references(raw_layers, ffns)
        if self.errors:
            return None
        return Arch(
            d_model=cast(int, d_model),
            n_heads=cast(int, n_heads),
            layers=tuple(cast(list[Layer], layers)),
            ffns=cast(dict[str, FFN], ffns),
        )

    def layer_list(self, obj: dict[str, Any]) -> list[object] | None:
        if "layers" not in obj:
            return None
        raw = obj["layers"]
        if not isinstance(raw, list) or not raw:
            self.error("layers", f"must be a non-empty list, got {_show(raw)}")
            return None
        return cast(list[object], raw)

    def ffn_table(self, obj: dict[str, Any]) -> dict[str, FFN | None] | None:
        if "ffns" not in obj:
            return None
        raw = obj["ffns"]
        if not isinstance(raw, dict):
            self.error(
                "ffns", f"must be a JSON object mapping FFN IDs to definitions, got {_show(raw)}"
            )
            return None
        table = cast(dict[str, object], raw)
        ffns: dict[str, FFN | None] = {}
        for fid, value in table.items():
            if ID_PATTERNS["ffn"].fullmatch(fid):
                ffns[fid] = self.ffn(value, f"ffns.{fid}")
            else:
                self.error("ffns", f"ID {_show(fid)} must match {FFN_ID_PATTERN}")
        return ffns

    def check_ffn_references(self, raw_layers: list[object], ffns: dict[str, FFN | None]) -> None:
        """Used FFN IDs must be defined and defined ones used. Judged on the raw entries, so it
        also runs when other fields of an entry are invalid."""
        used: set[str] = set()
        for i, entry in enumerate(raw_layers):
            fid = cast(dict[str, object], entry).get("ffn") if isinstance(entry, dict) else None
            if isinstance(fid, str) and ID_PATTERNS["ffn"].fullmatch(fid):
                used.add(fid)
                if fid not in ffns:
                    self.error(f"layers[{i}].ffn", f"FFN ID {_show(fid)} is not defined in ffns")
        if all(isinstance(entry, dict) for entry in raw_layers):
            for fid in ffns:
                if fid not in used:
                    self.error(f"ffns.{fid}", "defined but not used by any layer")


def _parse_structure(spec: object) -> tuple[Arch | None, list[str]]:
    parser = _Parser()
    arch = parser.spec(spec)
    return arch, parser.errors


# ---------------------------------------------------------------------------------------------
# Metrics


def count_params(arch: Arch) -> ParamBreakdown:
    """Unique trainable elements; equals the instantiated model's numel."""
    d = arch.d_model
    attn_ids, ffn_ids = arch.unique_ids("attn"), arch.unique_ids("ffn")
    ffn = sum(d * arch.ffns[f].hidden * (1 if arch.ffns[f].transpose_tie else 2) for f in ffn_ids)
    scalars = sum(scale.learned for layer in arch.layers for _, _, scale in layer.branches())
    return ParamBreakdown(
        tok_emb=VOCAB_SIZE * d,
        pos_emb=N_POSITIONS * d,
        attn=len(attn_ids) * 4 * d * d,
        ffn=ffn,
        layernorm=(len(attn_ids) + len(ffn_ids) + 1) * 2 * d,
        scalars=scalars,
    )


def flops_per_token(arch: Arch) -> int:
    """Dense forward FLOPs per token (2 per multiply-accumulate), at sequence length 1,024.

    Counts every layer application: attention projections 8 d^2, attention scores and values
    4 d * 1024 (dense masked attention, as executed), FFN 4 d * hidden (also when transpose-tied),
    and the tied output head 2 * 32,768 * d. Norms, activations and softmax are ignored.
    """
    d = arch.d_model
    total = 2 * VOCAB_SIZE * d
    for layer in arch.layers:
        if layer.attn is not None:
            total += layer.loop * (8 * d * d + 4 * d * N_POSITIONS)
        if layer.ffn is not None:
            total += layer.loop * 4 * d * arch.ffns[layer.ffn].hidden
    return total


def est_seconds(arch: Arch, steps: int = SCHEDULE_STEPS) -> float:
    """Estimate of one job's wall time on an H100 (see the EST_* constants); information only."""
    applications = arch.applications
    attention_applications = sum(layer.loop for layer in arch.layers if layer.attn is not None)
    head_cost = attention_applications * arch.n_heads * EST_STEP_PER_HEAD_APPLICATION_S
    if arch.head_dim % FAST_HEAD_DIM_MULTIPLE:
        head_cost *= EST_SLOW_ATTENTION_FACTOR
    per_step = (
        EST_STEP_BASE_S
        + EST_STEP_PER_APPLICATION_S * applications
        + head_cost
        + EST_STEP_PER_MFLOP_S * flops_per_token(arch) / 1e6
    )
    fixed = EST_SETUP_S + EST_COMPILE_BASE_S + EST_COMPILE_PER_APPLICATION_S * applications
    return round(fixed + steps * per_step, 1)


def canonical(arch: Arch) -> dict[str, object]:
    """Semantic form: IDs renamed by first appearance, defaults explicit, and order and scales
    dropped where they cannot matter (a single present branch)."""
    rename = {
        kind: {old: f"{kind[0].upper()}{n}" for n, old in enumerate(arch.unique_ids(kind))}
        for kind in KINDS
    }
    layers: list[dict[str, object]] = []
    for layer in arch.layers:
        entry: dict[str, object] = {"loop": layer.loop, "inject": layer.inject}
        for kind, sublayer_id, scale in layer.branches():
            entry[kind] = rename[kind][sublayer_id]
            entry[f"{kind}_scale"] = asdict(scale)
        entry.setdefault("attn", None)
        entry.setdefault("ffn", None)
        both = layer.attn is not None and layer.ffn is not None
        entry["order"] = layer.order if both else "attn_ffn"
        layers.append(entry)
    ffns = {rename["ffn"][f]: asdict(arch.ffns[f]) for f in arch.unique_ids("ffn")}
    return {
        "format": FORMAT,
        "d_model": arch.d_model,
        "n_heads": arch.n_heads,
        "layers": layers,
        "ffns": ffns,
    }


def spec_hash(arch: Arch) -> str:
    """sha256 of the canonical form; name and description never affect it."""
    blob = json.dumps(canonical(arch), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _warnings(arch: Arch) -> list[str]:
    warnings: list[str] = []
    if arch.head_dim % FAST_HEAD_DIM_MULTIPLE:
        warnings.append(
            f"n_heads: head dim {arch.head_dim} is not a multiple of {FAST_HEAD_DIM_MULTIPLE}, "
            "so attention runs on a slower kernel (est_seconds counts its attention cost "
            f"{EST_SLOW_ATTENTION_FACTOR:g}x)"
        )
    for i, layer in enumerate(arch.layers):
        for kind, _, scale in layer.branches():
            if scale.init == 0.0 and not scale.learned:
                warnings.append(
                    f"layers[{i}].{kind}_scale: fixed 0 disables this branch, but its parameters "
                    "still count"
                )
    return warnings


def parse(spec: object) -> Arch:
    """Return the Arch of a valid spec; raise SpecError listing every format error otherwise."""
    arch, errors = _parse_structure(spec)
    if arch is None:
        raise SpecError(errors)
    return arch


def _report(errors: list[str]) -> dict[str, Any]:
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": [],
        "params": None,
        "param_breakdown": None,
        "applications": None,
        "flops_per_token": None,
        "flops_ratio": None,
        "est_seconds": None,
        "spec_hash": None,
    }


def validate(spec: object) -> dict[str, Any]:
    """Validation report: {ok, errors, warnings, params, param_breakdown, applications,
    flops_per_token, flops_ratio, est_seconds, spec_hash}. Metrics are None when the spec is
    invalid. flops_per_token, flops_ratio and est_seconds are information, never a limit."""
    arch, errors = _parse_structure(spec)
    if arch is None:
        result = _report(errors)
    else:
        breakdown = count_params(arch)
        flops = flops_per_token(arch)
        seconds = est_seconds(arch)
        result = _report([])
        result.update(
            warnings=_warnings(arch),
            params=breakdown.total,
            param_breakdown=asdict(breakdown),
            applications=arch.applications,
            flops_per_token=flops,
            flops_ratio=round(flops / BASELINE_FLOPS_PER_TOKEN, 4),
            est_seconds=seconds,
            spec_hash=spec_hash(arch),
        )
    if len(result["errors"]) > MAX_REPORTED_ERRORS:
        extra = len(result["errors"]) - MAX_REPORTED_ERRORS
        result["errors"] = [*result["errors"][:MAX_REPORTED_ERRORS], f"... and {extra} more errors"]
    return result


# ---------------------------------------------------------------------------------------------
# Reference specs and JSON helpers


def plain_spec(
    n_layers: int,
    d_model: int,
    n_heads: int,
    hidden: int,
    act: str = "gelu",
    name: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """A standard decoder: n_layers unshared attention + FFN layers."""
    spec: dict[str, Any] = {"format": FORMAT}
    spec.update({k: v for k, v in (("name", name), ("description", description)) if v is not None})
    spec.update(
        d_model=d_model,
        n_heads=n_heads,
        layers=[{"attn": f"A{i}", "ffn": f"F{i}"} for i in range(n_layers)],
        ffns={f"F{i}": {"hidden": hidden, "act": act} for i in range(n_layers)},
    )
    return spec


def baseline_spec() -> dict[str, Any]:
    """The 27,144,960-parameter reference model."""
    return plain_spec(
        8,
        384,
        6,
        1536,
        name="baseline",
        description="8 layers, d_model 384, 6 heads, FFN 1536, GELU",
    )


def loads(text: str) -> object:
    """Parse JSON, rejecting duplicate object keys (which json.loads would silently merge)."""

    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in items:
            if key in out:
                raise ValueError(f"duplicate key {_show(key)}")
            out[key] = value
        return out

    return json.loads(text, object_pairs_hook=pairs)


def _format_report(path: str, result: dict[str, Any]) -> list[str]:
    status = "OK" if result["ok"] else f"INVALID ({len(result['errors'])} errors)"
    lines = [f"{path}: {status}"]
    lines += [f"  error: {e}" for e in result["errors"]]
    lines += [f"  warning: {w}" for w in result["warnings"]]
    if result["params"] is not None:
        parts = ", ".join(f"{k} {v:,}" for k, v in result["param_breakdown"].items())
        lines += [
            f"  params        {result['params']:,} ({parts})",
            f"  applications  {result['applications']}",
            f"  flops/token   {result['flops_per_token']:,} "
            f"({result['flops_ratio']:.2f}x baseline)",
            f"  est_seconds   {result['est_seconds']:g}",
            f"  spec_hash     {result['spec_hash']}",
        ]
    return lines


def _validate_file(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            spec = loads(handle.read())
    except (OSError, ValueError) as error:  # JSONDecodeError is a ValueError
        return _report([f"file: cannot read JSON: {error}"])
    return validate(spec)


def main(argv: list[str] | None = None) -> int:
    prog = f"python -m {__spec__.name}" if __spec__ is not None else None
    parser = argparse.ArgumentParser(prog=prog, description=f"Validate {FORMAT} specs.")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate", help="validate spec files (exit 1 if any is invalid)")
    check.add_argument("files", nargs="+", metavar="FILE")
    check.add_argument("--json", action="store_true", help="print only JSON")
    args = parser.parse_args(argv)
    results = [{"file": path, **_validate_file(path)} for path in args.files]
    if args.json:
        print(json.dumps(results[0] if len(results) == 1 else results, indent=1))
    else:
        for result in results:
            print("\n".join(_format_report(result["file"], result)))
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
