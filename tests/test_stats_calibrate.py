"""Calibration: the plan's specs, the est_seconds refit, a full in-process calibration with
references, analysis and freeze, and a dry run of scripts/calibrate.py against the broker
devserver (FakeExecutor) over HTTP."""

from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents.batch import text_from_protocol
from nasbench.scoring.admin import HttpAdmin, InProcessAdmin
from nasbench.scoring.calibration import Calibration, FreezeError, freeze, run_calibration
from nasbench.scoring.calibration_analysis import analyze, format_analysis
from nasbench.scoring.plan import ITEMS, PLAN, Plan
from nasbench.scoring.protocol import Protocol, ProtocolError
from nasbench.scoring.runs import RunStore
from nasbench.scoring.testing import GPU, TASK_CODE_HASH, fast_executor, live_broker
from nasbench.scoring.timing import (
    COEFFICIENTS,
    SPEC_PATH,
    Features,
    Timing,
    current,
    differences,
    estimate,
    pinned_now,
    refit,
    rounded,
    spec_text,
)
from nasbench.task import spec as S
from nasbench.task.train import task_code_hash

from .test_task_spec import UPSTREAM, candidate_c, from_upstream, needs_upstream

REPO = Path(__file__).resolve().parents[1]
WINNER = (
    "minparams-20261111-agent-proposals-round13/04-r13-d208-h8x26-n37-attn3ffn7-mid768-ends1024"
)


def quiet(_: str) -> None:
    pass


@pytest.fixture(scope="module")
def plan() -> Plan:
    return Plan()


def test_plan_specs_are_valid(plan: Plan) -> None:
    for name, report in plan.reports.items():
        assert report["ok"], name
        assert report["flops_ratio"] <= 2.0 and report["est_seconds"] <= 900  # as calibrated
    params = {name: plan.reports[name]["params"] for name in plan.specs}
    assert params["baseline"] == S.BASELINE_PARAMS
    assert params["cand_c"] == 11_458_944
    assert params["frozen_winner"] == 10_988_640
    assert params["plain_d192"] == 10_033_536 and params["plain_d128"] == 5_902_592
    assert {item.spec for item in PLAN} == set(plan.specs)
    assert len({item.key for item in PLAN}) == len(PLAN)


@needs_upstream
def test_rebuilt_upstream_specs_have_the_upstream_architecture(plan: Plan) -> None:
    assert plan.spec_hash("cand_c") == S.validate(candidate_c())["spec_hash"]
    raw = json.loads((UPSTREAM / "experiments" / "cuda" / f"{WINNER}.json").read_text())
    converted = from_upstream(raw["frame"], raw["spec"])
    assert plan.spec_hash("frozen_winner") == S.validate(converted)["spec_hash"]


def test_reference_specs_match_the_agent_examples(plan: Plan) -> None:
    examples = REPO / "harbor_tasks" / "_shared" / "docs" / "examples"
    pairs = (
        ("baseline", "baseline.json"),
        ("plain_d192", "plain_d192.json"),
        ("plain_d128", "plain_d128.json"),  # QUAL-3: the V2 cap fallback
    )
    for name, file in pairs:
        example = S.loads((examples / file).read_text())
        assert plan.specs[name] == example


def test_estimate_reproduces_spec_est_seconds(plan: Plan) -> None:
    for spec in plan.specs.values():
        expected = S.est_seconds(S.parse(spec))
        assert estimate(Features.of(spec), current()) == pytest.approx(expected, abs=0.06)


def test_refit_recovers_known_coefficients(plan: Plan) -> None:
    values = [15.0, 9.0, 1.2, 5e-3, 3e-4, 4e-5, 9e-5]
    truth: dict[str, float] = dict(zip(COEFFICIENTS, values, strict=True))
    timings: list[Timing] = []
    for name, spec in plan.specs.items():
        f = Features.of(spec)
        compile_s = (
            truth["EST_COMPILE_BASE_S"] + truth["EST_COMPILE_PER_APPLICATION_S"] * f.applications
        )
        total = estimate(f, truth)
        timings.append(Timing(name, f, truth["EST_SETUP_S"], compile_s, total, 5000))
    fitted = refit(timings)
    for name in COEFFICIENTS:
        assert fitted[name] == pytest.approx(truth[name], rel=1e-6, abs=1e-12), name


def test_est_refit_lines_keep_the_task_code_hash(tmp_path: Path) -> None:
    """STAT-2: est-refit --write changes only the EST_* numbers, which task_code_hash masks (so
    calibration runs stay valid), and the written literals read back as exactly the pin."""
    source = SPEC_PATH.read_text()
    pinned = {**pinned_now(), **rounded({k: v * 1.37 for k, v in current().items()})}
    rewritten = spec_text(pinned, source)
    assert rewritten != source and rewritten.count("\n") == source.count("\n")
    package = tmp_path / "task"
    shutil.copytree(SPEC_PATH.parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    (package / "spec.py").write_text(rewritten)
    assert task_code_hash(package) == task_code_hash()
    values = dict(re.findall(r"^(EST_[A-Z_]+) = (\S+)$", rewritten, re.MULTILINE))
    assert differences(pinned, {k: float(v) for k, v in values.items()}) == []
    assert differences(pinned)  # spec.py itself still has the old numbers
    assert differences(pinned_now()) == []
    assert rounded({"x": 0.000123456})["x"] == 0.000123 and rounded({"x": 21.349})["x"] == 21.3
    with pytest.raises(ValueError, match="no line"):
        spec_text({"EST_NOT_A_COEFFICIENT": 1.0}, source)


def test_full_calibration_in_process(
    tmp_path: Path, plan: Plan, monkeypatch: pytest.MonkeyPatch
) -> None:
    with live_broker(fast_executor()) as broker:
        admin = InProcessAdmin(broker)
        store = RunStore(tmp_path / "runs.jsonl")
        run_calibration(admin, store, plan, log=quiet)
        n_jobs = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
        run_calibration(admin, RunStore(store.path), plan, log=quiet)  # resumes: no new jobs
        assert len(admin.call("jobs", {"episode_id": "admin"})["jobs"]) == n_jobs

        cal = Calibration(store, plan)
        analysis = analyze(cal, n_boot=300)
        cap = analysis["v2"]["recommended_cap"]
        assert cap in ("plain_d192", "plain_d128")
        unconditional = {k for item in PLAN if not item.conditional for k in plan.keys(item)}
        assert all(store.is_complete(k) for k in unconditional)
        assert analysis["recommended_rule"] in ("paired_t20", "welch20v50")
        assert analysis["aa"]["pairing"]["n"] == 20
        assert analysis["architectures"]["cand_c"]["two_way_bootstrap"] is not None
        assert analysis["k1"]["slope_nats_per_efold"] == pytest.approx(0.05, abs=0.02)
        assert analysis["timing"] is not None and analysis["power"]["paired_t20"]
        assert analysis["provenance"] == {"task_code_hashes": [TASK_CODE_HASH], "gpus": [GPU]}
        text = format_analysis(analysis)
        assert "A/A null" in text and "Power paired_t20" in text
        # UX-4: the TASK.md pairing facts come from best-dev differences on the scoring seeds
        pair = analysis["dev_pair_sd"]
        assert {"aa_null", "cand_c", "plain_d192"} <= set(pair["by_spec"])
        assert 0 < pair["min"] <= pair["median"] <= pair["max"]
        assert "(TASK.md pair_sd / pair_sd_lo / pair_sd_hi)" in text

        # agent-visible references: baseline 0-49 on both tasks, the cap on 0-9, no held-out
        episode = admin.call(
            "create_episode",
            {"task": "mincap", "wallclock_sec": 600, "slots": 1, "model": "m",
             "route": "anthropic", "effort": "high", "idempotency_key": "refs"},
        )  # fmt: skip
        view = broker.agent_op(episode["episode_id"], "baseline", {})["result"]
        sets = {r["name"]: r["n"] for r in view["references"]}
        assert sets == {"baseline": 50, cap: 10}
        assert "heldout" not in json.dumps(view)

        # STAT-2: the refit is pinned only once spec.py holds it
        monkeypatch.setattr(S, "EST_SETUP_S", 99.0)
        with pytest.raises(FreezeError, match="est-refit --write"):
            freeze(cal, analysis, approved_by="test", n_boot=300)
        pinned = {**pinned_now(), **rounded(analysis["timing"]["fitted"])}
        for name, value in pinned.items():  # what est-refit --write puts into spec.py
            monkeypatch.setattr(S, name, value)
        document = freeze(cal, analysis, approved_by="test", n_boot=300)
        assert document["est_seconds_coefficients"] == pinned == pinned_now()
        assert document["est_seconds_source"] == "refit"
        path = tmp_path / "FROZEN_PROTOCOL.json"
        path.write_text(json.dumps(document))
        protocol = Protocol.load(path)
        assert protocol.est_seconds_coefficients == pinned
        # STAT-6: TASK.md's numbers, formatted as agents read them
        text = document["agent_text"]
        refs = document["references"]
        assert text["rule"] == protocol.rule.id and text["ref_seeds"] == "0-49"
        assert text["base_mean"] == f"{refs['baseline']['mean']:.4f}"
        assert text["base_sd"] == f"{refs['baseline']['sd']:.4f}"
        assert text["pair_sd"] == f"{pair['median']:.4f}"
        assert (text["pair_sd_lo"], text["pair_sd_hi"]) == (
            f"{pair['min']:.4f}",
            f"{pair['max']:.4f}",
        )
        assert text["rerun_sd"] == "0.0026" and document["noise"]["rerun_sd"] == 0.0026
        assert text["cap_name"] == cap and text["cap_ref_seeds"] == "0-9"
        assert text["cap_params"] == f"{protocol.cap_params:,}"
        assert text["cap_mean"] == f"{refs[cap]['mean']:.4f}"
        d_model = plan.specs[cap]["d_model"]
        heads, hidden = {192: (3, 768), 128: (2, 512)}[d_model]
        assert text["cap_desc"] == f"8 layers, d_model {d_model}, {heads} heads, GELU FFN {hidden}"
        assert text_from_protocol(document, "mincap").cap_name == cap
        assert text_from_protocol(document, "minparams").cap_name is None
        # protocols frozen by older code lack the pins: loading says how to re-freeze
        for key in ("agent_text", "est_seconds_coefficients"):
            old = {k: v for k, v in document.items() if k != key}
            path.write_text(json.dumps(old))
            with pytest.raises(ProtocolError, match="re-freeze"):
                Protocol.load(path)
        path.write_text(json.dumps(document))
        assert protocol.rule.id == analysis["recommended_rule"]
        assert protocol.cap.name == cap and protocol.s2_denominator > 0
        assert len(protocol.baseline_values()) == protocol.rule.n_baseline
        assert protocol.accepted_task_code_hashes == (TASK_CODE_HASH,)
        assert protocol.calibration_runs_sha256 == store.sha256()
        ref = document["references"]["baseline"]
        assert ref["n"] == 50 and ref["mean"] == pytest.approx(
            analysis["baseline"]["refs_best_dev"]["mean"]
        )
        forced = freeze(cal, analysis, approved_by="t", rule_id="paired_t20", cap="plain_d192")
        assert forced["baseline_seeds"] == list(range(1000, 1020))
        assert forced["agent_text"]["cap_params"] == "10,033,536"
        monkeypatch.setattr(S, "EST_SETUP_S", 99.0)  # keep spec.py's own, whatever they are
        kept = freeze(cal, analysis, approved_by="t", est_seconds="current", rerun_sd=0.003)
        assert kept["est_seconds_coefficients"]["EST_SETUP_S"] == 99.0
        assert kept["est_seconds_source"] == "spec.py (provisional)"
        assert kept["agent_text"]["rerun_sd"] == "0.0030"


def test_freeze_refuses_incomplete_results(tmp_path: Path, plan: Plan) -> None:
    cal = Calibration(RunStore(tmp_path / "empty.jsonl"), plan)
    analysis = analyze(cal)
    assert "aa" not in analysis and analysis["v2"]["recommended_cap"] is None
    assert "incomplete" in format_analysis(analysis)
    with pytest.raises(FreezeError):
        freeze(cal, analysis, approved_by="t")
    with pytest.raises(FreezeError, match="baseline_scoring"):
        freeze(cal, analysis, approved_by="t", rule_id="paired_t20", cap="plain_d192")


def test_only_selected_items_run(tmp_path: Path, plan: Plan) -> None:
    with live_broker(fast_executor()) as broker:
        store = RunStore(tmp_path / "runs.jsonl")
        run_calibration(InProcessAdmin(broker), store, plan, only={"cand_c"}, log=quiet)
        assert len(store.records()) == len(ITEMS["cand_c"].seeds)


# ---- dry run of the script against the broker devserver ------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def devserver() -> Iterator[str]:
    port = free_port()
    args = ["--port", str(port), "--speed", "100000", "--cold-start", "0", "--tick", "0.01"]
    args += ["--capacity", "8", "--admin-slots", "4", "--reference-seeds", "0"]
    proc = subprocess.Popen(
        [sys.executable, "-m", "nasbench.broker.devserver", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(f"{base}/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.05)
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "calibrate.py"), *args],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_calibrate_script_dry_run_against_devserver(tmp_path: Path, devserver: str) -> None:
    out = str(tmp_path / "cal")
    plan_text = run_script("plan").stdout
    assert "baseline_scoring" in plan_text and "GPU-h" in plan_text

    first = run_script("--out", out, "run", "--admin", devserver)
    assert first.returncode == 0, first.stderr[-2000:]
    assert "== nasbench calibration analysis" in first.stdout
    lines = (tmp_path / "cal" / "runs.jsonl").read_text().splitlines()
    assert len(lines) in (239, 266)  # 266 when the V2 cap fell back to plain d128

    rerun = run_script("--out", out, "run", "--admin", devserver)
    assert rerun.returncode == 0 and "submitted 0" in rerun.stdout

    no_admin = run_script("--out", out, "analyze", "--freeze", "--approved-by", "test")
    assert no_admin.returncode == 2
    freeze_args = ["--out", out, "analyze", "--freeze", "--approved-by", "test"]
    no_est = run_script(*freeze_args, "--admin", devserver)
    assert no_est.returncode == 2 and "--est-seconds" in no_est.stderr
    refit_text = run_script("--out", out, "est-refit")  # prints the lines; never writes here
    assert refit_text.returncode == 0 and "EST_SETUP_S = " in refit_text.stdout
    frozen = run_script(*freeze_args, "--admin", devserver, "--est-seconds", "current")
    assert frozen.returncode == 0, frozen.stderr[-2000:]
    protocol = Protocol.load(tmp_path / "cal" / "FROZEN_PROTOCOL.json")
    assert protocol.document["approved_by"] == "test"
    assert protocol.est_seconds_coefficients == pinned_now()
    again = run_script(
        "--out", out, "analyze", "--freeze", "--approved-by", "x", "--admin", devserver,
        "--est-seconds", "current",
    )  # fmt: skip
    assert again.returncode == 1 and "frozen" in again.stderr

    # the HTTP admin client also works directly
    status: dict[str, Any] = HttpAdmin(devserver).call("status", {})
    assert status["admin_slots"] == 4

    # forget: a logged tombstone, and the next run resubmits exactly that key
    job_id = json.loads(lines[0])["job_id"]
    forget = run_script("--out", out, "forget", job_id, "--reason", "host ECC error")
    assert forget.returncode == 0 and job_id in forget.stdout and "frozen" in forget.stdout
    assert run_script("--out", out, "forget", "a-nope", "--reason", "x").returncode == 2
    redo = run_script("--out", out, "run", "--admin", devserver)
    assert redo.returncode == 0 and "submitted 1" in redo.stdout, redo.stdout[-2000:]

    # with no admin slots reserved, run stops at once instead of queueing forever
    HttpAdmin(devserver).call("set_capacity", {"gpus": 8, "admin_slots": 0})
    blocked = run_script("--out", out, "run", "--admin", devserver)
    assert blocked.returncode == 2 and "--admin-slots" in blocked.stdout
