"""Spec validation, parameter/FLOP counts, hashing, the CLI, and agreement with upstream specs.

The upstream converter and every reference to the upstream study live here (tests are never
shipped to agents); nasbench/task must not mention them.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from nasbench.task import data
from nasbench.task import spec as S

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "upstream" / "nas-alpaca"
needs_upstream = pytest.mark.skipif(not UPSTREAM.exists(), reason="upstream checkout not present")
CANDIDATE_C_PARAMS = 11_458_944


def from_upstream(frame: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Convert an upstream (frame, spec) pair to nas-bench.arch.v1.

    Upstream pins vocab/max_len/dropout in its controller, requires frame.n_layers == the sum
    of loops, and fills missing FFN fields from the frame (hidden = d_ff, act = gelu).
    """
    assert (frame["vocab_size"], frame["max_len"], frame["dropout"]) == (32768, 1024, 0.1)
    assert frame["n_layers"] == sum(layer.get("loop", 1) for layer in spec["layers"])
    layers = [{"attn": None, "ffn": None, **layer} for layer in spec["layers"]]
    used = {layer["ffn"] for layer in layers} - {None}
    given = spec.get("ffns", {})
    ffns = {fid: {"hidden": frame["d_ff"], "act": "gelu", **given.get(fid, {})} for fid in used}
    out: dict[str, Any] = {"format": S.FORMAT, "d_model": frame["d_model"]}
    out.update(n_heads=frame["n_heads"], layers=layers, ffns=ffns)
    return out


def candidate_c() -> dict[str, Any]:
    directory = UPSTREAM / "experiments" / "cuda" / "candidate-c"
    frame = json.loads((directory / "metadata.json").read_text())["model"]
    return from_upstream(frame, json.loads((directory / "spec.json").read_text()))


def upstream_proposals() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    paths = sorted((UPSTREAM / "experiments" / "cuda").glob("*proposals*/*.json"))
    raws = [(p.name, json.loads(p.read_text())) for p in paths]
    return [(name, raw["frame"], raw["spec"]) for name, raw in raws]


def composite() -> dict[str, Any]:
    """Every whitelisted primitive at once, at a tiny width."""
    return {
        "format": S.FORMAT,
        "d_model": 32,
        "n_heads": 4,
        "layers": [
            {
                "attn": "A0",
                "ffn": "F0",
                "loop": 2,
                "inject": True,
                "order": "ffn_attn",
                "attn_scale": {"init": 0.5, "learned": True},
                "ffn_scale": {"init": 0.75, "learned": True},
            },
            {"attn": None, "ffn": "F1", "ffn_scale": {"init": 0.7, "learned": True}},
            {"attn": None, "ffn": "F1"},
            {"attn": "A0", "ffn": "F0", "order": "ffn_attn", "attn_scale": -1.25, "ffn_scale": 0.5},
            {"attn": "A1", "ffn": None},
        ],
        "ffns": {
            "F0": {"act": "relu2", "hidden": 48},
            "F1": {"act": "gelu_tanh", "hidden": 24, "transpose_tie": True},
        },
    }


# ---------------------------------------------------------------------------------------------
# Counts


def test_baseline_counts_and_constants() -> None:
    report = S.validate(S.baseline_spec())
    assert report["ok"] and report["warnings"] == []
    assert report["params"] == S.BASELINE_PARAMS == 27_144_960
    assert report["param_breakdown"] == {
        "tok_emb": 12_582_912,
        "pos_emb": 393_216,
        "attn": 4_718_592,
        "ffn": 9_437_184,
        "layernorm": 13_056,
        "scalars": 0,
    }
    assert report["flops_per_token"] == S.BASELINE_FLOPS_PER_TOKEN
    assert report["flops_ratio"] == 1.0
    assert report["applications"] == 8
    assert 95 <= report["est_seconds"] <= 125


@pytest.mark.parametrize(
    ("n_layers", "d_model", "n_heads", "hidden", "params"),
    [(8, 192, 3, 768, 10_033_536), (8, 128, 2, 512, 5_902_592)],
)
def test_plain_reference_counts(
    n_layers: int, d_model: int, n_heads: int, hidden: int, params: int
) -> None:
    assert S.validate(S.plain_spec(n_layers, d_model, n_heads, hidden))["params"] == params


def test_composite_counts() -> None:
    report = S.validate(composite())
    assert report["ok"], report["errors"]
    d = 32
    expected = (
        (S.VOCAB_SIZE + S.N_POSITIONS) * d
        + 2 * (4 * d * d)  # A0, A1
        + 2 * d * 48  # F0
        + d * 24  # F1, transpose-tied
        + (2 + 2 + 1) * 2 * d  # LayerNorms: 2 attention, 2 FFN, final
        + 3  # learned scalars: entry 0 attn + ffn, entry 1 ffn
    )
    assert report["params"] == expected
    assert report["param_breakdown"]["scalars"] == 3
    assert report["applications"] == 6


@needs_upstream
def test_candidate_c_converted_from_upstream() -> None:
    report = S.validate(candidate_c())
    assert report["ok"], report["errors"]
    assert report["params"] == CANDIDATE_C_PARAMS
    assert report["applications"] == 37
    assert report["flops_ratio"] == pytest.approx(1.25, abs=0.01)


@needs_upstream
def test_all_upstream_proposals_agree_with_upstream_counter() -> None:
    sys.path.insert(0, str(UPSTREAM))
    try:
        from nas.cuda_model import Config, spec_parameter_count  # pyright: ignore
    finally:
        sys.path.remove(str(UPSTREAM))
    proposals = upstream_proposals()
    assert len(proposals) >= 140
    for name, frame, spec in proposals:
        report = S.validate(from_upstream(frame, spec))
        assert report["params"] == spec_parameter_count(spec, Config(**frame)), name


# ---------------------------------------------------------------------------------------------
# Validation rules


def _edit(path: tuple[Any, ...], value: Any, delete: bool = False) -> dict[str, Any]:
    spec = copy.deepcopy(composite())
    target: Any = spec
    for key in path[:-1]:
        target = target[key]
    if delete:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return spec


REJECT: list[tuple[tuple[Any, ...], Any, str]] = [
    (("format",), "nas-bench.arch.v0", r"^format: must be"),
    (("vocab_size",), 16384, r'^spec: unknown key "vocab_size"'),
    (("d_model",), 32.0, r"^d_model: must be a positive integer, got 32.0"),
    (("d_model",), True, r"^d_model: must be a positive integer"),
    (("d_model",), 0, r"^d_model: must be a positive integer"),
    (("d_model",), 2**53, r"^d_model: must be at most 2\*\*53 - 1"),
    (("n_heads",), 5, r"^n_heads: 5 does not divide d_model 32"),
    (("n_heads",), 0, r"^n_heads: must be a positive integer"),
    (("n_heads",), 64, r"^n_heads: 64 does not divide d_model 32"),
    (("name",), "x" * 201, r"^name: must be a string of at most 200"),
    (("description",), 3, r"^description: must be a string"),
    (("layers",), [], r"^layers: must be a non-empty list"),
    (("layers", 0, "norm"), "rms", r'^layers\[0\]: unknown key "norm"'),
    (
        ("layers", 4, "attn"),
        "a1",
        r'^layers\[4\]\.attn: ID "a1" must match A\[A-Za-z0-9_\]\{0,31\}',
    ),
    (("layers", 4, "attn"), "F0", r'^layers\[4\]\.attn: ID "F0" must match'),
    (("layers", 4, "attn"), "A" * 33, r"^layers\[4\]\.attn: ID"),
    (("layers", 4, "attn"), 3, r"^layers\[4\]\.attn: must be an ID string or null"),
    (("layers", 1, "ffn"), "f2", r'^layers\[1\]\.ffn: ID "f2" must match F'),
    (("layers", 1, "ffn"), "F9", r'^layers\[1\]\.ffn: FFN ID "F9" is not defined'),
    (("layers", 4, "attn"), None, r"^layers\[4\]: attn and ffn cannot both be null"),
    (("layers", 0, "loop"), 0, r"^layers\[0\]\.loop: must be a positive integer, got 0"),
    (("layers", 0, "loop"), -3, r"^layers\[0\]\.loop: must be a positive integer"),
    (("layers", 0, "loop"), True, r"^layers\[0\]\.loop"),
    (("layers", 0, "loop"), 1, r"^layers\[0\]\.inject: requires loop > 1"),
    (("layers", 0, "inject"), 1, r"^layers\[0\]\.inject: must be true or false"),
    (("layers", 0, "order"), "parallel", r"^layers\[0\]\.order: must be one of"),
    (("layers", 0, "attn_scale"), float("nan"), r"^layers\[0\]\.attn_scale: must be a finite"),
    (("layers", 0, "attn_scale"), float("inf"), r"^layers\[0\]\.attn_scale: must be a finite"),
    (("layers", 0, "attn_scale"), 10**400, r"^layers\[0\]\.attn_scale: must be a finite"),
    (("layers", 0, "attn_scale"), True, r"^layers\[0\]\.attn_scale: must be a number or"),
    (("layers", 0, "attn_scale"), {"init": 1.0}, r'attn_scale: missing required key "learned"'),
    (("layers", 0, "attn_scale"), {"init": 1, "learned": 1}, r"\.learned: must be true or false"),
    (("layers", 0, "attn_scale"), {"init": 1, "learned": True, "x": 1}, r'unknown key "x"'),
    (("layers", 1, "attn_scale"), 0.5, r"^layers\[1\]\.attn_scale: not allowed when attn is null"),
    (("ffns", "F0", "act"), "swiglu", r"^ffns\.F0\.act: must be one of"),
    (("ffns", "F0", "bias"), True, r'^ffns\.F0: unknown key "bias"'),
    (("ffns", "F0", "hidden"), 0, r"^ffns\.F0\.hidden: must be a positive integer, got 0"),
    (("ffns", "F0", "hidden"), 1.5, r"^ffns\.F0\.hidden"),
    (("ffns", "F1", "transpose_tie"), 1, r"^ffns\.F1\.transpose_tie: must be true or false"),
    (("ffns", "F9"), {"hidden": 8, "act": "relu"}, r"^ffns\.F9: defined but not used"),
    (("ffns", "f9"), {"hidden": 8, "act": "relu"}, r'^ffns: ID "f9" must match'),
]


@pytest.mark.parametrize(("path", "value", "message"), REJECT)
def test_rejects(path: tuple[Any, ...], value: Any, message: str) -> None:
    report = S.validate(_edit(path, value))
    assert not report["ok"]
    assert any(re.search(message, error) for error in report["errors"]), report["errors"]
    assert report["params"] is None
    with pytest.raises(S.SpecError):
        S.parse(_edit(path, value))


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (("format",), r'^spec: missing required key "format"'),
        (("ffns",), r'^spec: missing required key "ffns"'),
        (("layers", 0, "attn"), r'^layers\[0\]: missing required key "attn" \(an ID, or null'),
        (("ffns", "F0", "act"), r'^ffns\.F0: missing required key "act"'),
    ],
)
def test_rejects_missing_keys(path: tuple[Any, ...], message: str) -> None:
    report = S.validate(_edit(path, None, delete=True))
    assert any(re.search(message, error) for error in report["errors"]), report["errors"]


def test_rejects_non_objects_and_reports_all_errors() -> None:
    assert S.validate([1, 2])["errors"] == ["spec: must be a JSON object, got [1, 2]"]
    spec = _edit(("n_heads",), 5)
    spec["layers"][0]["loop"] = 0
    spec["ffns"]["F0"]["act"] = "swiglu"
    assert len(S.validate(spec)["errors"]) == 3
    many = copy.deepcopy(composite())
    for layer in many["layers"]:
        layer["order"] = "x"
    many["layers"] *= 6  # 30 entries, 30 errors
    errors = S.validate(many)["errors"]
    assert len(errors) == S.MAX_REPORTED_ERRORS + 1 and errors[-1].startswith("... and")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("d_model",), 16),  # was d_model 32..1,024
        (("d_model",), 4096),
        (("n_heads",), 8),  # head dim 4 (was >= 8)
        (("n_heads",), 32),  # head dim 1
        (("layers", 0, "loop"), 65),  # was loop <= 64
        (("layers", 0, "loop"), 10_000),
        (("ffns", "F0", "hidden"), 16_385),  # was hidden <= 16,384
        (("layers", 0, "attn_scale"), 10.5),  # was |x| <= 10
        (("layers", 0, "attn_scale"), -1e6),
    ],
)
def test_no_architecture_caps(path: tuple[Any, ...], value: Any) -> None:
    """Upstream alignment (2026-11-15): only format checks; every cap the harness had added is
    gone, and FLOPs and est_seconds are information."""
    report = S.validate(_edit(path, value))
    assert report["ok"], report["errors"]
    assert report["params"] is not None and report["est_seconds"] is not None
    S.parse(_edit(path, value))


def test_huge_specs_are_valid_with_metrics() -> None:
    heavy = S.plain_spec(16, 512, 8, 2048)  # over the old 2x FLOPs cap
    report = S.validate(heavy)
    assert report["ok"] and report["errors"] == [] and report["flops_ratio"] > 2.0
    deep = {**S.plain_spec(1, 384, 6, 1536), "layers": [{"attn": "A0", "ffn": "F0", "loop": 300}]}
    report = S.validate(deep)
    assert report["ok"] and report["applications"] == 300 and report["params"] < S.BASELINE_PARAMS
    assert report["est_seconds"] > 900 and report["flops_ratio"] > 2.0  # both were caps
    many = {
        **S.plain_spec(1, 32, 4, 32),
        "layers": [{"attn": f"A{i}", "ffn": "F0"} for i in range(200)],
    }
    assert S.validate(many)["ok"]  # more than the old 128 entries
    wide = {**S.plain_spec(1, S.MAX_JSON_INT, 1, S.MAX_JSON_INT)}
    report = S.validate(wide)  # absurd, still well defined: every count stays finite
    assert report["ok"] and report["params"] > 10**30 and report["flops_ratio"] > 0
    assert not any("cap" in w for w in report["warnings"])


def test_est_seconds_reference_points() -> None:
    """Calibrated coefficients land near the measured H100 timings (end to end, seconds).

    Calibration (2026-11-13): baseline 97 s, candidate-C-like 37 applications at d192 218 s,
    frozen-winner-like d208/h8 415 s.
    """
    assert 95 <= S.validate(S.baseline_spec())["est_seconds"] <= 125
    deep = {**S.plain_spec(1, 192, 3, 1024), "layers": [{"attn": "A0", "ffn": "F0", "loop": 37}]}
    assert 150 <= S.validate(deep)["est_seconds"] <= 260
    misaligned = {**deep, "d_model": 208, "n_heads": 8}  # head dim 26: slow attention kernel
    report = S.validate(misaligned)
    assert 360 <= report["est_seconds"] <= 450
    assert report["warnings"][0].startswith("n_heads: head dim 26 is not a multiple of 8")


def test_warnings() -> None:
    spec = _edit(("layers", 4, "attn_scale"), 0)
    assert S.validate(spec)["warnings"] == [
        "layers[4].attn_scale: fixed 0 disables this branch, but its parameters still count"
    ]


# ---------------------------------------------------------------------------------------------
# Hash


def test_hash_ignores_naming_and_defaults() -> None:
    base = composite()
    reference = S.validate(base)["spec_hash"]
    renamed = json.loads(json.dumps(base).replace('"A0"', '"Afoo"').replace('"F1"', '"Fbar"'))
    renamed.update(name="x", description="y")
    assert S.validate(renamed)["spec_hash"] == reference
    explicit = copy.deepcopy(base)
    explicit["layers"][4].update(order="ffn_attn", loop=1, inject=False, attn_scale=1)
    explicit["layers"][3]["ffn_scale"] = {"init": 0.5, "learned": False}
    explicit["ffns"]["F0"]["transpose_tie"] = False
    assert S.validate(explicit)["spec_hash"] == reference
    assert len(reference) == 64


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("layers", 0, "order"), "attn_ffn"),
        (("layers", 3, "ffn_scale"), 0.25),
        (("layers", 0, "attn_scale"), {"init": 0.5, "learned": False}),
        (("ffns", "F0", "act"), "relu"),
        (("n_heads",), 2),
    ],
)
def test_hash_sees_semantic_changes(path: tuple[Any, ...], value: Any) -> None:
    assert S.validate(_edit(path, value))["spec_hash"] != S.validate(composite())["spec_hash"]


# ---------------------------------------------------------------------------------------------
# JSON helpers and CLI


def test_loads_rejects_duplicate_keys() -> None:
    assert S.loads('{"a": 1}') == {"a": 1}
    with pytest.raises(ValueError, match='duplicate key "a"'):
        S.loads('{"a": 1, "a": 2}')


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "nasbench.task.spec", *args],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )


def test_cli(tmp_path: Path) -> None:
    good, bad, broken = tmp_path / "good.json", tmp_path / "bad.json", tmp_path / "broken.json"
    good.write_text(json.dumps(S.baseline_spec()))
    bad.write_text(json.dumps(_edit(("n_heads",), 5)))
    broken.write_text("{")
    out = _cli("validate", str(good))
    assert out.returncode == 0 and "OK" in out.stdout and "27,144,960" in out.stdout
    out = _cli("validate", str(good), "--json")
    assert json.loads(out.stdout)["params"] == 27_144_960
    out = _cli("validate", str(good), str(bad), str(broken), "--json")
    results = json.loads(out.stdout)
    assert out.returncode == 1 and [r["ok"] for r in results] == [True, False, False]
    assert results[2]["errors"][0].startswith("file: cannot read JSON")
    out = _cli("validate", str(bad))
    assert out.returncode == 1 and "error: n_heads: 5 does not divide d_model 32" in out.stdout


def test_spec_module_runs_standalone(tmp_path: Path) -> None:
    """Agents get spec.py alone as `nasbench_spec`."""
    (tmp_path / "nasbench_spec.py").write_bytes(
        (REPO / "nasbench" / "task" / "spec.py").read_bytes()
    )
    (tmp_path / "spec.json").write_text(json.dumps(S.baseline_spec()))
    out = subprocess.run(
        [sys.executable, "-I", "nasbench_spec.py", "validate", "spec.json", "--json"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["params"] == S.BASELINE_PARAMS


def test_spec_module_is_stdlib_only() -> None:
    source = (REPO / "nasbench" / "task" / "spec.py").read_text()
    imports = set(re.findall(r"^(?:from|import) (\w+)", source, flags=re.M))
    stdlib = {
        "__future__",
        "argparse",
        "dataclasses",
        "hashlib",
        "json",
        "math",
        "re",
        "sys",
        "typing",
    }
    assert imports <= stdlib


def test_task_code_has_no_upstream_answers() -> None:
    """nasbench/task is copied into agent sandboxes: no upstream study identifiers or results."""
    allowed_hex = {*data.SHA256.values(), data.ALPACA_SHA256, data.ALPACA_URL}
    for path in sorted((REPO / "nasbench" / "task").glob("*.py")):
        text = path.read_text()
        lowered = text.lower()
        for needle in ("11458944", "11,458,944", "11_458_944", "c1bd3493", "nas-alpaca"):
            assert needle not in lowered, (path.name, needle)
        assert "lakkapragada" not in lowered, path.name
        for token in re.findall(r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{8,}\b", lowered):
            assert any(token in h for h in allowed_hex), (path.name, token)
