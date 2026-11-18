"""Task rendering and the build-time leak scan."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import tomllib
from harbor.models.task.config import NetworkMode, TaskConfig

from nasbench.agents import leak
from nasbench.agents import render as render_task
from nasbench.agents.batch import BatchConfig, resolve_text
from nasbench.agents.episode import DEADLINE_TOKEN
from nasbench.scoring import plan
from nasbench.task import spec

# Calibrated noise facts of TASK.md (TaskText requires them).
NOISE = {"pair_sd": "0.0110", "pair_sd_lo": "0.0040", "pair_sd_hi": "0.0190", "rerun_sd": "0.0026"}

REPO = Path(__file__).resolve().parent.parent
UPSTREAM = REPO / "upstream" / "nas-alpaca"

needs_upstream = pytest.mark.skipif(not UPSTREAM.exists(), reason="upstream checkout missing")
GW = "https://gw.example.modal.run"


def _config(task: str = "minparams", **text: Any) -> BatchConfig:
    """A pilot batch with placeholder numbers (scored batches read the frozen protocol)."""
    return BatchConfig.model_validate(
        {
            "batch": "unit-test",
            "task": task,
            "pilot": True,
            "wallclock_sec": 4 * 3600 + 1800,
            "slots": 4,
            "gateway_url": GW,
            "text": {
                "placeholder": True,
                "rule": "paired_t20",
                "base_mean": "3.4231",
                "base_sd": "0.0151",
                **NOISE,
                **text,
            },
            "cells": [{"agent": "claude-code", "route": "anthropic", "model": "claude-opus-5-5"}],
        }
    )


def _render(config: BatchConfig, out: Path, sources: render_task.Sources) -> dict[str, Any]:
    assert config.text is not None
    return render_task.render(config, out, config.text, sources)


D128 = {
    "cap_params": "5,902,592",
    "cap_name": "plain_d128",
    "cap_desc": "8 layers, d_model 128, 2 heads, GELU FFN 512",
    "cap_ref_seeds": "0-9",
    "cap_mean": "3.7000",
    "cap_sd": "0.0130",
}


@pytest.fixture
def sources(tmp_path: Path) -> render_task.Sources:
    """A copy of the repo parts rendering reads, with tiny data files."""
    repo = tmp_path / "repo"
    shutil.copytree(REPO / "harbor_tasks", repo / "harbor_tasks")
    for package in ("cli", "task"):
        shutil.copytree(
            REPO / "nasbench" / package,
            repo / "nasbench" / package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    cli_doc = repo / "harbor_tasks" / "_shared" / "docs" / "CLI.md"
    if not cli_doc.exists():  # written by the cli builder
        cli_doc.write_text("# nas\n")
    data = tmp_path / "data"
    data.mkdir()
    for name in ("train.json", "tokenizer.json", "validation.json"):
        (data / name).write_text("[]")
    return render_task.Sources(repo=repo, data_dir=data, upstream=UPSTREAM)


def test_format_duration() -> None:
    assert render_task.format_duration(36000) == "10 hours"
    assert render_task.format_duration(3600) == "1 hour"
    assert render_task.format_duration(16200) == "4.5 hours"
    assert render_task.format_duration(2700) == "45 minutes"


@needs_upstream
def test_render_minparams(sources: render_task.Sources, tmp_path: Path) -> None:
    summary = _render(_config(), tmp_path / "out", sources)
    task_dir = Path(summary["task_dir"])
    instruction = (task_dir / "instruction.md").read_text()
    assert DEADLINE_TOKEN in instruction and "{{" not in instruction
    assert "4.5 hours" in instruction and "4 H100 GPU slots" in instruction
    assert "1.729" in instruction
    # Upstream alignment (2026-11-15): no noise section or noise number, no compute cap and no
    # job limit; the pass rule in plain words; the free compute statement with hours and slots.
    for gone in ("Noise", "3.4231", "0.0151", "0.0110", "0.0026", "sd about", "minute job", "cap"):
        assert gone not in instruction.replace("parameter cap", ""), gone
    assert "50 baseline" not in instruction and "Baseline runs on seeds 0-49" in instruction
    assert (
        "Within your 4.5 hours and 4 GPU slots there are no compute limits other than the "
        "deadline and the GPU's 80 GB memory" in instruction
    )
    assert (
        "In plain words, roughly: your final's average held-out loss over 20 fresh trainings "
        "must not be more than 0.01 worse than the baseline's average on the same 20 seeds, "
        "with a 95% confidence margin." in instruction
    )
    assert (
        "`nas metrics JOB [--out FILE] [--every N]`" in instruction
        and "--checkpoints" in instruction
    )
    assert '"loop": k (any positive integer)' in instruction and "1-64" not in instruction
    # QUAL-11: references are not in the ledger.
    assert (
        "already in your ledger" not in instruction and "`nas baseline` lists them" in instruction
    )
    assert "Keep your scripts, logs and notes under /work." in instruction

    config = TaskConfig.model_validate_toml((task_dir / "task.toml").read_text())
    assert config.environment.network_mode == NetworkMode.ALLOWLIST
    # SEC-1: no host in task.toml; run_matrix adds each episode's egress host at sandbox creation.
    assert config.environment.allowed_hosts == []
    assert "modal.run" not in (task_dir / "task.toml").read_text()
    assert config.agent.user == "agent"
    assert config.agent.timeout_sec == 4 * 3600 + 1800 + 900
    assert (config.environment.cpus, config.environment.memory_mb) == (4, 16384)
    # no batch name (key freeze): batches of the same settings render the same task.toml
    assert "batch" not in tomllib.loads((task_dir / "task.toml").read_text())["metadata"]

    work = task_dir / "environment" / "work"
    assert sorted(p.name for p in (work / "data").iterdir()) == ["tokenizer.json", "train.json"]
    assert sorted(p.name for p in (work / "docs" / "examples").iterdir()) == [
        "baseline.json",
        "cli_session.md",
        "spec_examples.md",
        "syntax_tour.json",
    ]
    assert (work / "reference" / "spec.py").exists()
    assert not (work / "reference" / "__init__.py").exists()
    # UX-7: minparams agents get no hint of the plain d192 model.
    spec_doc = (work / "docs" / "SPEC.md").read_text()
    assert "baseline.json" in spec_doc and "syntax_tour.json" in spec_doc
    assert "plain_d1" not in spec_doc and "d_model 192" not in spec_doc
    env_dir = task_dir / "environment"
    assert {"Dockerfile", "nas.py", "nasbench_spec.py", "nasbench_client.py"} <= {
        p.name for p in env_dir.iterdir()
    }
    assert len(summary["build_context_sha256"]) == 64


@needs_upstream
def test_render_mincap(sources: render_task.Sources, tmp_path: Path) -> None:
    config = _config(
        "mincap",
        cap_params="10,033,536",
        cap_name="plain_d192",
        cap_desc="8 layers, d_model 192, 3 heads, GELU FFN 768",
        cap_ref_seeds="0-9",
        cap_mean="3.61",
        cap_sd="0.012",
    )
    summary = _render(config, tmp_path / "out", sources)
    instruction = (Path(summary["task_dir"]) / "instruction.md").read_text()
    assert "at most 10,033,536 parameters" in instruction and "plain_d192" in instruction
    examples = Path(summary["task_dir"]) / "environment" / "work" / "docs" / "examples"
    assert (examples / "plain_d192.json").exists()
    assert "| `plain_d192.json` | 10,033,536 |" in (examples.parent / "SPEC.md").read_text()
    assert "Noise" not in instruction and "3.61" not in instruction and "0.012" not in instruction
    assert "no compute limits other than the deadline and the GPU's 80 GB memory" in instruction
    # ranked finals are for tasks with a pass rule: mincap says it scores one final
    assert "This task scores exactly one final" in instruction and "1 - 0.05/k" not in instruction


@needs_upstream
def test_ranked_final_candidates_are_explained(
    sources: render_task.Sources, tmp_path: Path
) -> None:
    """Ranked finals (2026-11-16): minparams TASK.md explains the ranked list, the
    stricter bar for each candidate when there are several, and that the smallest passing one
    counts; each rule text gives the per-candidate level."""
    for rule, quantile in (("paired_t20", "2.294 for three"), ("welch20v50", "(1 - 0.05/k)")):
        summary = _render(_config(rule=rule), tmp_path / rule, sources)
        text = (Path(summary["task_dir"]) / "instruction.md").read_text()
        flat = " ".join(text.split())
        for phrase in (
            "You may instead register up to 3 ranked final candidates: rank 1 is your main pick",
            "Without `--rank`, `nas final` replaces your whole list with that one spec; with "
            "`--rank N` it replaces only rank N; `nas final --clear-rank N` removes rank N",
            "the list registered at the deadline counts",
            "trains each of your candidates on the same 20 fresh seeds",
            "3. Pass rule, for each candidate:",
            "More candidates make the bar stricter for each of them: with k candidates "
            "registered at the deadline, every one is tested at confidence 1 - 0.05/k instead "
            "of 95% (97.5% for two candidates, about 98.3% for three; in the rule of item 3, ",
            "A candidate that would pass on its own can therefore fail when you register others "
            "with it.",
            "A single final is tested exactly as in 3.",
            "Your score is the parameter count of the SMALLEST candidate that passes",
            "the lower rank number counts",
            "does not pass; your other candidates still count",
            "Every candidate you register needs your predictions",
            "`nas final SPEC.json [--rank 1|2|3] --predicted-delta X --pass-prob P [--note ...]` "
            "| `nas final --show` | `nas final --clear-rank N`",
            quantile,
        ):
            assert phrase in flat, phrase
        for line in text.splitlines():
            assert "register one final spec" not in line


@needs_upstream
def test_render_mincap_with_the_plain_d128_fallback(
    sources: render_task.Sources, tmp_path: Path
) -> None:
    """QUAL-3: if calibration moves the V2 cap to plain d128, TASK.md, the example file, SPEC.md
    and the render checks all follow it."""
    summary = _render(_config("mincap", **D128), tmp_path / "out", sources)
    task_dir = Path(summary["task_dir"])
    instruction = (task_dir / "instruction.md").read_text()
    assert "at most 5,902,592 parameters" in instruction
    assert "`plain_d128` (8 layers, d_model 128, 2 heads, GELU FFN 512" in instruction
    assert "/work/docs/examples/plain_d128.json" in instruction and "plain_d192" not in instruction
    examples = task_dir / "environment" / "work" / "docs" / "examples"
    assert sorted(p.name for p in examples.iterdir()) == [
        "baseline.json",
        "cli_session.md",
        "plain_d128.json",
        "spec_examples.md",
        "syntax_tour.json",
    ]
    spec_doc = (examples.parent / "SPEC.md").read_text()
    assert "| `plain_d128.json` | 5,902,592 |" in spec_doc and "plain_d192" not in spec_doc
    assert "is a plain 8-layer model at\nd_model 128." in spec_doc
    shipped = json.loads((examples / "plain_d128.json").read_text())
    assert (
        spec.validate(shipped)["spec_hash"]
        == spec.validate(plan.calibration_specs()["plain_d128"])["spec_hash"]
    )


def test_render_checks_the_cap_example(sources: render_task.Sources, tmp_path: Path) -> None:
    with pytest.raises(render_task.RenderError, match="TASK.md cap 10,033,537"):
        _render(_config("mincap", **{**D128, "cap_name": "plain_d192", "cap_params": "10,033,537"}),
                tmp_path / "out", sources)  # fmt: skip
    with pytest.raises(render_task.RenderError, match="no example for the V2 cap"):
        _render(_config("mincap", **{**D128, "cap_name": "plain_d999"}), tmp_path / "o", sources)
    example = sources.shared / "docs" / "examples" / "plain_d128.json"
    other = spec.plain_spec(4, 256, 4, 256)  # another spec, not the calibrated plain d128
    assert spec.validate(other)["params"] != 5_902_592
    example.write_text(json.dumps(other))
    with pytest.raises(render_task.RenderError, match="TASK.md cap 5,902,592"):
        _render(_config("mincap", **D128), tmp_path / "x", sources)


def test_gen_spec_docs_is_current() -> None:
    """The committed SPEC.md and examples (incl. plain_d128.json) match scripts/gen_spec_docs.py."""
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "gen_spec_docs.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout


@needs_upstream
def test_render_from_the_frozen_protocol(sources: render_task.Sources, tmp_path: Path) -> None:
    """STAT-6: a scored batch's TASK.md numbers are the protocol's agent_text."""
    config = BatchConfig.model_validate(
        {**_config().model_dump(exclude={"text"}), "batch": "full-a", "pilot": False}
    )
    doc = {
        "agent_text": {
            "rule": "welch20v50",
            "n_scoring_seeds": 20,
            "ref_seeds": "0-49",
            "base_mean": "3.4199",
            "base_sd": "0.0148",
            "pair_sd": "0.0123",
            "pair_sd_lo": "0.0051",
            "pair_sd_hi": "0.0201",
            "rerun_sd": "0.0026",
            **D128,
        },
        "est_seconds_coefficients": {},
    }
    path = tmp_path / "FROZEN_PROTOCOL.json"
    path.write_text(json.dumps(doc))
    text = resolve_text(config, path)
    summary = render_task.render(config, tmp_path / "out", text.text, sources)
    instruction = (Path(summary["task_dir"]) / "instruction.md").read_text()
    for gone in ("3.4199", "0.0148", "0.0123", "0.0051", "0.0201", "0.0026"):
        assert gone not in instruction, gone  # retired noise numbers (2026-11-15)
    assert "50 baseline runs" in instruction
    assert (
        "your final's average held-out loss over 20 fresh trainings must not be more than "
        "0.01 worse than the baseline's average over 50, with a 95% confidence margin"
        in instruction
    )
    assert "plain_d128" not in instruction and "5,902,592" not in instruction


def test_task_spec_doc_drops_examples_a_task_does_not_ship() -> None:
    text = (
        "| file | params |\n|---|---:|\n| `baseline.json` | 1 |\n| `plain_d192.json` | 2 |\n\n"
        "`baseline.json` is the reference. `plain_d192.json` (given for some tasks) is a plain\n"
        "8-layer model at d_model 192.\nNext paragraph.\n"
    )
    kept = render_task.task_spec_doc(text, ["baseline.json"])
    assert kept == (
        "| file | params |\n|---|---:|\n| `baseline.json` | 1 |\n\n"
        "`baseline.json` is the reference.\nNext paragraph.\n"
    )
    assert render_task.task_spec_doc(text, ["baseline.json", "plain_d192.json"]) == text


@needs_upstream
def test_minparams_leak_scan_flags_the_plain_d192_model(
    sources: render_task.Sources, tmp_path: Path
) -> None:
    cli_doc = sources.repo / "harbor_tasks" / "_shared" / "docs" / "CLI.md"
    cli_doc.write_text(cli_doc.read_text() + "\nTry plain_d192.json first.\n")
    with pytest.raises(render_task.LeakError, match="plain_d1"):
        _render(_config(), tmp_path / "out", sources)


@needs_upstream
def test_welch_rule_names_the_baseline_scoring_seeds(
    sources: render_task.Sources, tmp_path: Path
) -> None:
    """STAT-10: the 50 Welch baseline runs are on 1000-1049, which include the scoring seeds."""
    summary = _render(_config(rule="welch20v50"), tmp_path / "out", sources)
    instruction = (Path(summary["task_dir"]) / "instruction.md").read_text()
    assert "50 baseline runs on reserved seeds (1000-1049)" in instruction
    assert "other reserved seeds" not in instruction
    seeds = plan.BASELINE_SCORING_SEEDS
    assert (len(seeds), seeds[0], seeds[-1]) == (50, 1000, 1049)
    assert set(plan.SCORING_SEEDS) <= set(seeds)


@needs_upstream
def test_render_fails_on_a_leak(sources: render_task.Sources, tmp_path: Path) -> None:
    spec_doc = sources.repo / "harbor_tasks" / "_shared" / "docs" / "SPEC.md"
    spec_doc.write_text(spec_doc.read_text() + "\nA famous model had 11,458,944 parameters.\n")
    with pytest.raises(render_task.LeakError, match="11,458,944"):
        _render(_config(), tmp_path / "out", sources)


def test_scan_text_patterns() -> None:
    patterns = leak.Patterns(
        literals=("nas-alpaca", "11458944"), hash_prefixes=frozenset({"c1bd3493ebc6"})
    )
    path = Path("x.txt")
    assert leak.scan_text("clean text with deadbeef00112233", path, patterns, False) == []
    hits = leak.scan_text(
        "see NAS-Alpaca; id 00c1bd3493ebc695ab; Codex wrote it", path, patterns, False
    )
    assert sorted(h.pattern for h in hits) == ["nas-alpaca", "upstream hash"]
    instruction_hits = leak.scan_text("Codex wrote it", path, patterns, instruction=True)
    assert [h.pattern for h in instruction_hits] == [r"\bcodex\b"]


def test_scan_spec_shape() -> None:
    c_like = {"d_model": 192, "layers": [{"attn": "A0", "ffn": "F0", "loop": 37}]}
    assert leak.scan_spec_shape(c_like, Path("s.json"))
    assert not leak.scan_spec_shape({**c_like, "d_model": 256}, Path("s.json"))
    assert not leak.scan_spec_shape({"layers": "nope"}, Path("s.json"))


@needs_upstream
def test_upstream_patterns_cover_candidate_c() -> None:
    patterns = leak.upstream_patterns(UPSTREAM)
    assert "c1bd3493ebc6" in patterns.hash_prefixes
    assert "g1-2a2d83d-order-31" in patterns.literals
    assert len(patterns.hash_prefixes) > 100
