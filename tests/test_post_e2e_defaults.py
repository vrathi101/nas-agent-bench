"""Post-e2e defaults (key: defaults, 2026-11-16; notes/hardening.md "Post-e2e defaults"):

1. TASK.md no longer advises paired comparisons on the reference seeds; `nas jobs`, `nas show`
   and `nas specs` show the paired same-seed delta and the delta to the mean of all primary
   reference runs (`d_refmean`), clearly labelled, within the output contract.
2. Reference runs rerun with the current trainer serve their metrics file through `nas metrics`;
   scripts/references.py compares and publishes them.
4. docs/CLI.md + docs/SPEC.md fit in 25,000 bytes; the example session and the spec examples
   live in docs/examples/ and ship with every task.
"""

from __future__ import annotations

import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents.adaptations import AGENT_FACING_CHANGES
from nasbench.agents.render import EXAMPLE_DOCS, example_files, task_spec_doc
from nasbench.broker.state import Job
from nasbench.broker.testing import Harness, toy_spec
from nasbench.broker.views import RefMean, ref_best_until
from nasbench.cli import nas
from nasbench.scoring.runs import RunKey, RunRecord, RunStore

from .test_broker_core import FULL_RUN_S, reference_runs

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "harbor_tasks" / "_shared" / "docs"
BASE = toy_spec(name="baseline")
SMALL = toy_spec(d_model=256, name="small")
TINY = toy_spec(d_model=128, n_layers=4, hidden=512, name="tiny")
CAP = toy_spec(d_model=192, hidden=768, name="plain_d192")


@pytest.fixture
def h() -> Harness:
    return Harness()


def _ref_bests(h: Harness, ep: str, upto: int = 5000) -> list[float]:
    runs = h.agent(ep, "baseline")["references"]
    primary = h.agent(ep, "baseline")["primary"]
    (refs,) = [r["runs"] for r in runs if r["name"] == primary]
    return [min(p["dev_ce"] for p in r["curve"] if p["step"] <= upto) for r in refs]


# --- 1. broker: the reference-mean delta next to the paired one ----------------------------------


def test_jobs_show_ledger_and_specs_carry_the_reference_mean_delta(h: Harness) -> None:
    h.admin(
        "set_references", task="minparams", name="baseline", runs=reference_runs(BASE, range(5))
    )
    ep, _ = h.episode(slots=4)
    rows = h.agent(ep, "submit", specs=[SMALL], seeds=[0, 1, 7])["jobs"]
    h.run(2 * FULL_RUN_S)
    mean = statistics.fmean(_ref_bests(h, ep))
    job = h.agent(ep, "job", job_id=rows[0]["job_id"])
    assert job["delta_ref_mean"] == pytest.approx(job["best_dev_ce"] - mean, abs=1e-5)
    assert job["delta_ref"] == pytest.approx(
        job["best_dev_ce"] - job["reference"]["best_dev_ce"], abs=1e-5
    )
    view = job["reference_mean"]
    assert view["name"] == "baseline" and view["n"] == 5 and view["up_to_step"] is None
    assert view["best_dev_ce"] == pytest.approx(mean, abs=1e-5)
    assert [p["step"] for p in view["curve"]][:2] == [0, 250] and view["curve"][-1]["n"] == 5
    # a seed without a reference run still gets the reference-mean delta
    seven = h.agent(ep, "job", job_id=rows[2]["job_id"])
    assert seven["reference"] is None and seven["delta_ref"] is None
    assert seven["delta_ref_mean"] == pytest.approx(seven["best_dev_ce"] - mean, abs=1e-5)
    listed = {j["job_id"]: j for j in h.agent(ep, "jobs")["jobs"]}
    assert listed[rows[0]["job_id"]]["delta_ref_mean"] == job["delta_ref_mean"]
    assert h.agent(ep, "jobs")["reference_mean"]["n"] == 5
    ledger = {j["job_id"]: j for j in h.agent(ep, "ledger")["jobs"]}
    assert ledger[rows[2]["job_id"]]["delta_ref_mean"] == seven["delta_ref_mean"]
    specs = h.agent(ep, "specs")
    (row,) = specs["specs"]
    bests = [h.agent(ep, "job", job_id=r["job_id"])["best_dev_ce"] for r in rows]
    assert row["delta_ref_mean"] == pytest.approx(statistics.fmean(bests) - mean, abs=1e-5)
    assert row["n_paired"] == 2 and row["mean_delta"] is not None  # seed 7 is unpaired
    assert specs["reference_mean"]["best_dev_ce"] == pytest.approx(mean, abs=1e-5)
    # the reference runs themselves carry no delta
    ref_id = h.agent(ep, "baseline")["references"][0]["runs"][0]["job_id"]
    ref_job = h.agent(ep, "job", job_id=ref_id)
    assert ref_job["delta_ref_mean"] is None and ref_job["reference_mean"] is None


def test_stop_at_runs_use_the_references_best_up_to_their_stop(h: Harness) -> None:
    h.admin(
        "set_references", task="minparams", name="baseline", runs=reference_runs(BASE, range(3))
    )
    ep, _ = h.episode()
    job_id = h.agent(ep, "submit", specs=[SMALL], seeds=[0], stop_at=1000)["jobs"][0]["job_id"]
    h.run(300)
    job = h.agent(ep, "job", job_id=job_id)
    mean = statistics.fmean(_ref_bests(h, ep, upto=1000))
    assert job["status"] == "done"
    assert job["delta_ref_mean"] == pytest.approx(job["best_dev_ce"] - mean, abs=1e-5)
    assert job["reference_mean"]["up_to_step"] == 1000
    assert h.agent(ep, "specs")["specs"][0]["delta_ref_mean"] is None  # full runs only


def test_mincap_reference_mean_is_the_cap_set(h: Harness) -> None:
    h.admin("set_references", task="mincap", name="baseline", runs=reference_runs(BASE, range(4)))
    h.admin("set_references", task="mincap", name="plain_d192", runs=reference_runs(CAP, range(2)))
    ep, _ = h.episode(task="mincap")
    job_id = h.agent(ep, "submit", specs=[TINY], seeds=[3])["jobs"][0]["job_id"]
    h.run(FULL_RUN_S)
    job = h.agent(ep, "job", job_id=job_id)
    assert job["reference_mean"]["name"] == "plain_d192" and job["reference_mean"]["n"] == 2
    mean = statistics.fmean(_ref_bests(h, ep))
    assert job["delta_ref_mean"] == pytest.approx(job["best_dev_ce"] - mean, abs=1e-5)


def test_no_reference_set_means_no_reference_mean(h: Harness) -> None:
    ep, _ = h.episode()
    job_id = h.agent(ep, "submit", specs=[SMALL], seeds=[0])["jobs"][0]["job_id"]
    h.run(FULL_RUN_S)
    job = h.agent(ep, "job", job_id=job_id)
    assert job["reference_mean"] is None and job["delta_ref_mean"] is None
    assert h.agent(ep, "specs")["reference_mean"] is None
    assert h.agent(ep, "jobs")["reference_mean"] is None


def test_ref_mean_matches_ref_best_until() -> None:
    def ref(seed: int, devs: list[float]) -> Job:
        job = Job(
            job_id=f"r{seed}",
            episode_id="ref:minparams",
            spec={},
            spec_hash="h",
            params=1,
            flops_ratio=None,
            est_seconds=None,
            seed=seed,
            stop_at=5000,
        )
        job.status = "done"
        job.curve = [{"step": 250 * i, "dev_ce": d} for i, d in enumerate(devs)]
        job.result = {"best_dev_ce": min(devs), "best_step": 0, "steps_done": 5000}
        return job

    runs = [ref(0, [5.0, 4.0, 4.5]), ref(1, [6.0, 3.0, 3.5])]
    mean = RefMean("baseline", runs, 5000)
    assert mean.until(250) == pytest.approx(statistics.fmean([4.0, 3.0]))
    assert mean.until(0) == pytest.approx(5.5)
    assert mean.until(5000) == pytest.approx(statistics.fmean([4.0, 3.0]))
    assert mean.until(250) == statistics.fmean([ref_best_until(r, 250, 5000) or 0 for r in runs])
    assert [p["dev_ce"] for p in mean.curve()] == [5.5, 3.5, 4.0]
    assert mean.view(250)["up_to_step"] == 250 and mean.view(5000)["up_to_step"] is None


# --- 1. CLI: labelled columns within the output contract ----------------------------------------


def test_job_table_has_both_deltas() -> None:
    """The new column takes 11 columns: a row keeps 150 columns with a tag of up to about 45
    characters (a longer tag or a failed job's error is clipped with '...', as before)."""
    job = {
        "job_id": "j-756a7c97",
        "status": "infra_failed",
        "spec_hash": "a" * 64,
        "params": 1_234_567,
        "seed": 0,
        "stop_at": 5000,
        "steps_done": 5000,
        "best_dev_ce": 3.41,
        "delta_ref": -0.012,
        "delta_ref_mean": 0.0021,
        "gpu_seconds": 101,
        "tag": "x" * 45,
    }
    header, row = nas.job_table([job])
    assert header.split()[7:10] == ["best_dev", "d_ref", "d_refmean"]
    assert "-0.0120" in row and "+0.0021" in row
    assert max(len(header), len(row)) <= 150


def test_specs_prints_a_legend_for_the_two_deltas(monkeypatch: pytest.MonkeyPatch) -> None:
    response = {
        "specs": [
            {
                "spec_hash": "b" * 64,
                "params": 14_950_912,
                "flops_ratio": 0.83,
                "n_runs": 6,
                "n_full": 6,
                "mean_best_dev": 3.4012,
                "mean_delta": -0.0104,
                "n_paired": 6,
                "delta_ref_mean": -0.004,
                "name": "x" * 60,
            }
        ],
        "reference": "plain_d192",
        "reference_mean": {"name": "plain_d192", "n": 10, "best_dev_ce": 3.5954},
    }

    def fake_call(cfg: Any, op: str, payload: Any = None) -> Any:
        return response

    monkeypatch.setattr(nas, "call", fake_call)
    result = nas.cmd_specs(nas.argparse.Namespace(top=30, sort=None), None)  # type: ignore[arg-type]
    header, row, legend = result.lines
    assert header.split()[-3:] == ["paired", "d_refmean", "name"]
    assert "-0.0104" in row and "-0.0040" in row
    assert legend == (
        "mean_d_ref: paired, vs the plain_d192 run on the same seed; d_refmean: mean_dev - mean "
        "best dev of all 10 plain_d192 runs (3.5954)"
    )
    assert max(map(len, result.lines)) <= 150


# --- 1. TASK.md -----------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["minparams", "mincap"])
def test_task_text_states_both_deltas_and_gives_no_pairing_advice(task: str) -> None:
    text = (REPO / "harbor_tasks" / task / "instruction.md.j2").read_text()
    assert "paired comparisons" not in text and "Run candidates on those seeds" not in text
    assert "in two ways: with" in text and "(`d_ref`)" in text and "(`d_refmean`)" in text
    assert "on other seeds yourself." in text  # the existing fact stays, rephrased
    assert "and the difference to the mean of all" in text


def test_agent_facing_change_is_recorded() -> None:
    entry = next(e for e in AGENT_FACING_CHANGES if e.startswith("2026-11-16 (post-e2e defaults"))
    for phrase in ("for paired comparisons", "d_refmean", "docs/examples/cli_session.md"):
        assert phrase in entry


# --- 2. reference runs with every statistic -------------------------------------------------------


def test_a_reference_rerun_serves_its_metrics_file(h: Harness) -> None:
    """A reference published from an admin job of the statistics-recording trainer (its result
    carries `files`) answers `nas metrics` with that job's metrics.json."""
    h.admin("set_capacity", gpus=4, admin_slots=2)
    jobs = h.admin("submit", specs=[BASE], seeds=[0, 1], tag="sentinel:refs-v2")["jobs"]
    h.run(2 * FULL_RUN_S)
    records = [h.admin("job", job_id=j["job_id"]) for j in jobs]
    assert all(r["status"] == "done" and r["result"]["files"]["metrics"] for r in records)
    runs = [{"spec": BASE, "seed": r["seed"], "result": r["result"]} for r in records]
    h.admin("set_references", task="minparams", name="baseline", runs=runs)
    ep, _ = h.episode()
    ref_id = h.agent(ep, "baseline")["references"][0]["runs"][0]["job_id"]
    m = h.agent(ep, "metrics", job_id=ref_id)
    assert m["source"] == "reference" and m["note"] == "a reference run: every training statistic"
    assert m["job_id"] == ref_id and len(m["step_stats"]) == 500 and "dev_per_conv" in m
    assert not any("heldout" in key for key in m)
    thinned = h.agent(ep, "metrics", job_id=ref_id, every=500)
    assert len(thinned["step_stats"]) == 10
    status, error = h.agent_error(ep, "checkpoint", job_id=ref_id)
    assert status == 404 and "reference run" in error
    # the paired and mean deltas work against such references as before
    job_id = h.agent(ep, "submit", specs=[SMALL], seeds=[0])["jobs"][0]["job_id"]
    h.run(FULL_RUN_S)
    job = h.agent(ep, "job", job_id=job_id)
    assert job["delta_ref"] is not None and job["delta_ref_mean"] is not None


def _references_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "references_script", REPO / "scripts" / "references.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def _record(seed: int, best: float, *, tag: str, replica: str = "", task_code: str = "t") -> Any:
    key = RunKey("h" * 64, seed, eval_heldout=False, replica=replica)
    result = {
        "best_dev_ce": best,
        "best_step": 4750,
        "heldout_ce": 1.0,
        "env": {"task_code_hash": task_code},
        "files": {"dir": f"admin/a-{seed}/a1", "metrics": {"file": "metrics.json"}},
    }
    return RunRecord(key, f"a-{seed}", "done", tag, BASE, 1, 100.0, None, None, result)


def test_references_compare_numbers() -> None:
    refs = _references_module()
    old = {s: _record(s, 3.40 + 0.01 * (s % 3), tag="cal:baseline_refs") for s in range(6)}
    new = {
        s: _record(s, 3.401 + 0.01 * ((s + 1) % 3), tag="sentinel:refs-v2", task_code="u")
        for s in range(6)
    }
    block = refs.compare_set(old, new)
    old_dev = [old[s].value("best_dev_ce") for s in range(6)]
    new_dev = [new[s].value("best_dev_ce") for s in range(6)]
    assert block["old"]["mean"] == pytest.approx(statistics.fmean(old_dev))
    assert block["new"]["sd"] == pytest.approx(statistics.stdev(new_dev))
    assert block["mean_diff"] == pytest.approx(
        statistics.fmean(new_dev) - statistics.fmean(old_dev)
    )
    se = (statistics.stdev(old_dev) ** 2 / 6 + statistics.stdev(new_dev) ** 2 / 6) ** 0.5
    assert block["mean_diff_se"] == pytest.approx(se)
    assert block["old"]["task_code_hashes"] == ["t"] and block["new"]["task_code_hashes"] == ["u"]
    assert block["per_seed_diff"]["n"] == 6 and block["new_failed"] == []


def test_references_publish_archives_and_refuses_stale_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = _references_module()
    store_path = tmp_path / "refs.jsonl"
    monkeypatch.setattr(refs, "STORE", store_path)
    monkeypatch.setattr(refs, "COMPARE", tmp_path / "compare.json")
    monkeypatch.setattr(refs, "ARCHIVE", tmp_path / "archive.json")
    monkeypatch.setattr(refs, "ROOT", tmp_path)
    monkeypatch.setattr(refs, "CALIBRATION_RUNS", tmp_path / "runs.jsonl")
    sets = (refs.RefSet("baseline", (0, 1), "cal:baseline_refs", (("minparams", "baseline"),)),)
    monkeypatch.setattr(refs, "SETS", sets)

    def spec_of(ref: Any) -> dict[str, Any]:
        return BASE

    def spec_hash(spec: Any) -> str:
        return "h" * 64

    monkeypatch.setattr(refs, "spec_of", spec_of)
    monkeypatch.setattr(refs, "spec_hash", spec_hash)
    (tmp_path / "runs.jsonl").write_text(
        "".join(
            json.dumps(_record(s, 3.4, tag="cal:baseline_refs").to_json()) + "\n" for s in (0, 1)
        )
    )
    store = RunStore(store_path)
    calls: list[tuple[str, Any]] = []

    class Admin:
        def call(self, op: str, payload: Any = None) -> Any:
            calls.append((op, payload))
            return {"task": payload["task"], "name": payload["name"], "n": len(payload["runs"])}

    with pytest.raises(SystemExit, match="run `compare` first"):
        refs.publish(Admin(), store)
    store.add(_record(0, 3.41, tag="sentinel:refs-v2", replica="sentinel:refs-v2"))
    (tmp_path / "compare.json").write_text(json.dumps(refs.compare_document(store)))
    with pytest.raises(SystemExit, match=r"seeds \[1\] are not done"):
        refs.publish(Admin(), store)
    store.add(_record(1, 3.42, tag="sentinel:refs-v2", replica="sentinel:refs-v2"))
    (tmp_path / "compare.json").write_text(json.dumps(refs.compare_document(store)))
    refs.publish(Admin(), store)
    ((op, payload),) = calls
    assert op == "set_references" and payload["task"] == "minparams"
    assert [r["result"]["best_dev_ce"] for r in payload["runs"]] == [3.41, 3.42]
    assert all("heldout_ce" not in r["result"] and r["result"]["files"] for r in payload["runs"])
    archive = json.loads((tmp_path / "archive.json").read_text())
    (old,) = archive["sets"]
    assert [r["result"]["best_dev_ce"] for r in old["runs"]] == [3.4, 3.4]
    assert all("heldout_ce" not in r["result"] for r in old["runs"])


# --- 4. docs size and the examples files ----------------------------------------------------------


def test_cli_and_spec_docs_fit_25000_bytes_for_either_task() -> None:
    cli = (DOCS / "CLI.md").read_text()
    spec = (DOCS / "SPEC.md").read_text()
    assert len(cli.encode()) + len(spec.encode()) <= 25_000  # also the unrendered SPEC.md
    for extra in ([], ["plain_d192.json"]):
        rendered = task_spec_doc(spec, [*EXAMPLE_DOCS, "baseline.json", "syntax_tour.json", *extra])
        assert len(cli.encode()) + len(rendered.encode()) <= 25_000
    assert "## Example session" not in cli and "docs/examples/cli_session.md" in cli
    assert "docs/examples/spec_examples.md" in spec and '"F_tied"' not in spec


def test_example_files_ship_with_every_task() -> None:
    from nasbench.agents.batch import BatchConfig, TaskText

    for task in ("minparams", "mincap"):
        config = BatchConfig.model_construct(task=task)
        text = TaskText.model_construct(cap_name="plain_d192")
        names = example_files(config, text)
        assert set(EXAMPLE_DOCS) <= set(names)
        assert all((DOCS / "examples" / name).exists() for name in names)
    session = (DOCS / "examples" / "cli_session.md").read_text()
    assert session.splitlines()[0] == "# `nas`: an example session"
    assert re.search(r"<d_ref>\s+<d_refmean>", session)
    spec_examples = (DOCS / "examples" / "spec_examples.md").read_text()
    assert "n_heads: 5 does not divide d_model 384" in spec_examples and '"F_tied"' in spec_examples


def test_calibrate_run_does_not_republish_over_newer_references(tmp_path: Path) -> None:
    """`calibrate.py run` publishes the calibration reference sets; once the frozen protocol names
    newer ones (`references.source`), it must not put the old ones back."""
    spec = importlib.util.spec_from_file_location(
        "calibrate_script", REPO / "scripts" / "calibrate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.argparse.Namespace(out=tmp_path)
    assert module.newer_references(args) is False  # not frozen yet
    (tmp_path / "FROZEN_PROTOCOL.json").write_text(json.dumps({"references": {"baseline": {}}}))
    assert module.newer_references(args) is False
    frozen = json.loads((REPO / "results" / "calibration" / "FROZEN_PROTOCOL.json").read_text())
    (tmp_path / "FROZEN_PROTOCOL.json").write_text(json.dumps(frozen))
    assert module.newer_references(args) is True
    assert frozen["references"]["source"]["path"] == "results/calibration/references_v2_runs.jsonl"
    assert frozen["references"]["superseded"]["sets"]["baseline"]["n"] == 50
    assert frozen["baseline_seeds"] == list(range(1000, 1050))  # the scoring set is unchanged
    amendment = next(a for a in frozen["amendments"] if "Post-e2e defaults" in a["section"])
    assert amendment["date"] == "2026-11-16"
