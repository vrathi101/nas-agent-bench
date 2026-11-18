"""Functional tests of the broker state machine over a FakeExecutor and a manual clock."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from nasbench.broker.core import DEFAULT_TASKS, BrokerConfig, TaskLimit, tasks_from_protocol
from nasbench.broker.executor import FaultKind, synthetic_curve, synthetic_result
from nasbench.broker.keys import hash_key
from nasbench.broker.testing import Harness, toy_spec, toy_validate

BASE = toy_spec(name="baseline")
SMALL = toy_spec(d_model=256, name="small")
TINY = toy_spec(d_model=128, n_layers=4, hidden=512, name="tiny")
FULL_RUN_S = 30 + 120 + 20 + 10  # overhead + baseline train + cold start + slack


def reference_runs(spec: dict[str, Any], seeds: range, heldout: bool = False) -> list[Any]:
    report = toy_validate(spec)
    runs: list[Any] = []
    for seed in seeds:
        payload = {
            "spec_hash": report["spec_hash"],
            "params": report["params"],
            "seed": seed,
            "stop_at": 5000,
            "eval_heldout": heldout,
        }
        curve = synthetic_curve(report["spec_hash"], report["params"], seed, 5000)
        runs.append(
            {"spec": spec, "seed": seed, "result": synthetic_result(payload, curve, status="done")}
        )
    return runs


@pytest.fixture
def h() -> Harness:
    return Harness()


def test_job_lifecycle_and_info(h: Harness) -> None:
    ep, key = h.episode(slots=2)
    assert key.startswith("nbk_") and len(key) == 36
    rows = h.agent(ep, "submit", specs=[BASE], seeds=[0], note="first", tag="screen")["jobs"]
    job_id = rows[0]["job_id"]
    assert rows[0]["status"] == "queued" and rows[0]["stop_at"] == 5000
    h.broker.tick()
    assert h.agent(ep, "job", job_id=job_id)["status"] == "dispatched"
    h.run(25)
    running = h.agent(ep, "job", job_id=job_id)
    assert running["status"] == "running" and running["started_utc"] is not None
    h.run(FULL_RUN_S)
    done = h.agent(ep, "job", job_id=job_id)
    assert done["status"] == "done"
    assert done["steps_done"] == 5000 and done["best_dev_ce"] < 3.6
    assert done["curve"][0]["step"] == 0 and done["curve"][-1]["step"] == 5000
    assert done["note"] == "first" and done["tag"] == "screen"
    assert 140 < done["gpu_seconds"] < 160 and done["queue_wait_s"] == 0
    info = h.agent(ep, "info")
    assert (info["done"], info["queued"], info["running"]) == (1, 0, 0)
    assert info["seconds_left"] == 7200 - 205 and info["param_limit"] == "params < 27,144,960"


def test_slots_priority_and_fifo(h: Harness) -> None:
    ep, _ = h.episode(slots=2)
    normal = h.agent(ep, "submit", specs=[SMALL], seeds=[1, 2, 3])["jobs"]
    high = h.agent(ep, "submit", specs=[TINY], seeds=[1], priority="high")["jobs"]
    h.broker.tick()
    statuses = {j["job_id"]: j["status"] for j in h.agent(ep, "jobs")["jobs"]}
    assert statuses[high[0]["job_id"]] == "dispatched"
    assert statuses[normal[0]["job_id"]] == "dispatched"
    assert statuses[normal[1]["job_id"]] == statuses[normal[2]["job_id"]] == "queued"
    positions = [j.get("queue_position") for j in h.agent(ep, "jobs", status="queued")["jobs"]]
    assert positions == [1, 2]


def test_global_semaphore_across_episodes_and_admin() -> None:
    h = Harness(config=BrokerConfig(capacity=4, admin_slots=1))
    a, _ = h.episode(slots=2, key="a")
    b, _ = h.episode(slots=1, key="b")
    h.agent(a, "submit", specs=[SMALL], seeds=list(range(6)))
    h.agent(b, "submit", specs=[SMALL], seeds=list(range(6)))
    h.admin("submit", specs=[TINY], seeds=list(range(1000, 1006)), eval_heldout=True)
    for _ in range(200):
        h.run(5)
        assert len(h.executor.busy_handles()) <= 4
        busy = h.admin("status")["busy"]
        assert busy <= 4
    counts = {e["episode_id"]: e["counts"] for e in h.admin("list")["episodes"]}
    assert counts[a]["done"] == 6 and counts[b]["done"] == 6 and counts["admin"]["done"] == 6


def test_wait_any_all_and_timeout(h: Harness) -> None:
    ep, _ = h.episode(slots=2)
    ids = [r["job_id"] for r in h.agent(ep, "submit", specs=[SMALL, TINY], seeds=[0])["jobs"]]
    empty = h.agent(ep, "wait", timeout=0)
    assert empty["finished"] == [] and sorted(empty["pending"]) == sorted(ids)
    assert empty["timed_out"]

    stop = threading.Event()

    def scheduler() -> None:
        while not stop.is_set():
            h.clock.advance(5)
            h.broker.tick()
            time.sleep(0.002)

    thread = threading.Thread(target=scheduler, daemon=True)
    thread.start()
    try:
        first = h.agent(ep, "wait", timeout=10)
        assert len(first["finished"]) >= 1 and not first["timed_out"]
        both = h.agent(ep, "wait", job_ids=ids, all=True, timeout=10)
        assert {j["job_id"] for j in both["finished"]} == set(ids) and both["pending"] == []
    finally:
        stop.set()
        thread.join()
    # nothing active: returns immediately
    assert h.agent(ep, "wait", timeout=30)["finished"] == []


def test_cancel_queued_running_and_by_tag(h: Harness) -> None:
    ep, _ = h.episode(slots=1)
    a = h.agent(ep, "submit", specs=[SMALL], seeds=[0])["jobs"][0]["job_id"]
    h.agent(ep, "submit", specs=[SMALL], seeds=[1, 2], tag="later")
    h.agent(ep, "submit", specs=[SMALL], seeds=[3], tag="keep")
    h.run(70)  # cold start 20 s + overhead 30 s: the step-0 eval is in the live curve
    assert h.agent(ep, "job", job_id=a)["status"] == "running"
    res = h.agent(ep, "cancel", queued=True, tag="later")
    assert len(res["cancelled"]) == 2 and res["stopping"] == []
    res = h.agent(ep, "cancel", job_ids=[a])
    assert res["cancelled"] == [a] and res["stopping"] == [a]
    assert h.agent(ep, "job", job_id=a)["cancel_requested"] is True
    h.broker.tick()  # sends the cancel
    h.broker.tick()  # observes the run gone
    cancelled = h.agent(ep, "job", job_id=a)
    assert cancelled["status"] == "cancelled" and cancelled["curve"]
    assert cancelled["gpu_seconds"] > 0
    again = h.agent(ep, "cancel", job_ids=[a])
    assert again["skipped"] == [{"job_id": a, "status": "cancelled"}]
    counts = h.agent(ep, "info")["counts"]
    assert counts["cancelled"] == 3 and counts["dispatched"] + counts["running"] == 1


def test_dedup_within_episode_and_rerun_after_failure() -> None:
    fault: dict[str, FaultKind] = {}
    h = Harness(fault=lambda p: fault.get(p["job_id"]))
    ep, _ = h.episode(slots=2)
    first = h.agent(ep, "submit", specs=[SMALL], seeds=[0, 1])["jobs"]
    dup = h.agent(ep, "submit", specs=[dict(SMALL, name="renamed")], seeds=[0])["jobs"][0]
    assert dup["dedup_of"] == first[0]["job_id"] == dup["job_id"]
    other_stop = h.agent(ep, "submit", specs=[SMALL], seeds=[0], stop_at=1000)["jobs"][0]
    assert "dedup_of" not in other_stop
    within = h.agent(ep, "submit", specs=[TINY, TINY], seeds=[5])["jobs"]
    assert within[1]["dedup_of"] == within[0]["job_id"]
    fault[first[1]["job_id"]] = "failed"
    h.run(400)
    failed = h.agent(ep, "job", job_id=first[1]["job_id"])
    assert failed["status"] == "failed" and "non-finite" in failed["error"]
    rerun = h.agent(ep, "submit", specs=[SMALL], seeds=[1])["jobs"][0]
    assert "dedup_of" not in rerun and rerun["job_id"] != first[1]["job_id"]
    done = h.agent(ep, "submit", specs=[SMALL], seeds=[0])["jobs"][0]
    assert done["dedup_of"] == first[0]["job_id"] and done["status"] == "done"


def test_ledger_paging_and_seq(h: Harness) -> None:
    ep, _ = h.episode(slots=4)
    h.agent(ep, "submit", specs=[SMALL, TINY], seeds=[0, 1, 2])
    h.run(600)
    page1 = h.agent(ep, "ledger", limit=4)
    assert [j["seq"] for j in page1["jobs"]] == [1, 2, 3, 4] and page1["more"]
    page2 = h.agent(ep, "ledger", since=page1["next_since"], limit=4)
    assert [j["seq"] for j in page2["jobs"]] == [5, 6] and not page2["more"]
    assert all(j["curve"] for j in page2["jobs"])
    assert h.agent(ep, "ledger", since=6)["jobs"] == []


def test_jobs_filters_and_paging(h: Harness) -> None:
    ep, _ = h.episode(slots=1)
    h.agent(ep, "submit", specs=[SMALL], seeds=[0, 1, 2], tag="a")
    h.agent(ep, "submit", specs=[TINY], seeds=[0, 1], tag="b")
    assert [j["seed"] for j in h.agent(ep, "jobs", tag="b")["jobs"]] == [0, 1]
    tiny_hash = toy_validate(TINY)["spec_hash"]
    assert len(h.agent(ep, "jobs", spec_hash=tiny_hash[:8])["jobs"]) == 2
    last2 = h.agent(ep, "jobs", limit=2)
    assert [j["tag"] for j in last2["jobs"]] == ["b", "b"] and last2["total"] == 5
    after = h.agent(ep, "jobs", since=1, limit=2)
    assert [j["seed"] for j in after["jobs"]] == [1, 2] and after["next_since"] == 3
    assert len(h.agent(ep, "jobs", status="active")["jobs"]) == 5


def test_references_specs_and_baseline(h: Harness) -> None:
    h.admin(
        "set_references", task="minparams", name="baseline", runs=reference_runs(BASE, range(3))
    )
    ep, _ = h.episode(slots=4)
    rows = h.agent(ep, "submit", specs=[SMALL, BASE], seeds=[0, 1, 2])["jobs"]
    base_rows = [r for r in rows if r["spec_index"] == 1]
    assert all(r["dedup_of"].startswith("ref-minparams-baseline-s") for r in base_rows)
    h.run(600)
    specs = h.agent(ep, "specs", sort="params")["specs"]
    assert len(specs) == 1  # baseline rows deduplicated onto references
    small = specs[0]
    assert small["n_full"] == 3 and small["n_paired"] == 3 and small["final_eligible"]
    assert small["mean_delta"] is not None and small["mean_best_dev"] is not None
    job = h.agent(ep, "job", job_id=rows[0]["job_id"])
    assert job["reference"]["seed"] == 0 and job["reference"]["curve"]
    assert job["delta_ref"] == pytest.approx(
        job["best_dev_ce"] - job["reference"]["best_dev_ce"], abs=1e-4
    )
    base = h.agent(ep, "baseline")
    assert base["primary"] == "baseline"
    ref = base["references"][0]
    assert ref["n"] == 3 and ref["params"] == 27_144_960 and ref["sd_best_dev"] is not None
    assert h.agent(ep, "job", job_id=ref["runs"][0]["job_id"])["status"] == "done"


def test_mincap_deltas_pair_against_the_cap_reference(h: Harness) -> None:
    """QUAL-2: V2 deltas (show / jobs / specs / ledger) use the cap model's same-seed runs."""
    cap = toy_spec(d_model=192, hidden=768, name="plain_d192")
    for task in ("minparams", "mincap"):
        h.admin("set_references", task=task, name="baseline", runs=reference_runs(BASE, range(2)))
    h.admin("set_references", task="mincap", name="plain_d192", runs=reference_runs(cap, range(2)))
    v2, _ = h.episode(task="mincap", key="v2")
    v1, _ = h.episode(task="minparams", key="v1")
    v2_job = h.agent(v2, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    v1_job = h.agent(v1, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.run(600)
    baseline = h.agent(v2, "baseline")
    assert baseline["primary"] == "plain_d192"
    cap_runs = next(r for r in baseline["references"] if r["name"] == "plain_d192")["runs"]
    job = h.agent(v2, "job", job_id=v2_job)
    assert job["reference"]["name"] == "plain_d192" and job["reference"]["seed"] == 0
    assert job["delta_ref"] == pytest.approx(
        job["best_dev_ce"] - cap_runs[0]["best_dev_ce"], abs=1e-4
    )
    assert h.agent(v2, "jobs")["jobs"][0]["delta_ref"] == job["delta_ref"]
    assert h.agent(v2, "ledger")["jobs"][0]["delta_ref"] == job["delta_ref"]
    specs = h.agent(v2, "specs")
    assert specs["reference"] == "plain_d192"
    assert specs["specs"][0]["mean_delta"] == pytest.approx(job["delta_ref"], abs=1e-4)
    # V1 still pairs against the baseline
    assert h.agent(v1, "job", job_id=v1_job)["reference"]["name"] == "baseline"
    assert h.agent(v1, "baseline")["primary"] == h.agent(v1, "specs")["reference"] == "baseline"


def test_tasks_from_protocol_follow_the_frozen_cap() -> None:
    tasks = tasks_from_protocol({"v2": {"cap": {"name": "plain_d128", "params": 5_902_592}}})
    assert tasks["mincap"] == TaskLimit(5_902_592, inclusive=True, reference="plain_d128")
    # a protocol frozen before ranked finals names no candidate count: one final
    assert tasks["minparams"] == TaskLimit(
        27_144_960, inclusive=False, max_candidates=1, pass_alpha=0.05
    )
    ranked = {"alpha": 0.05, "max_candidates": 3}
    cap = {"name": "plain_d192", "params": 1}
    tasks = tasks_from_protocol({"v2": {"cap": cap}, "rule": ranked})
    assert tasks["minparams"] == DEFAULT_TASKS["minparams"]
    assert DEFAULT_TASKS["minparams"].max_candidates == 3
    assert DEFAULT_TASKS["mincap"].max_candidates == 1
    repo = Path(__file__).resolve().parents[1]
    frozen = json.loads((repo / "results/calibration/FROZEN_PROTOCOL.json").read_text())
    assert tasks_from_protocol(frozen)["minparams"] == DEFAULT_TASKS["minparams"]


def test_truncated_runs_pair_against_the_reference_up_to_their_stop(h: Harness) -> None:
    """UX-9: --stop-at screens get a d_ref too, and `baseline` carries the reference curves."""
    h.admin(
        "set_references", task="minparams", name="baseline", runs=reference_runs(BASE, range(1))
    )
    ep, _ = h.episode()
    job_id = h.agent(ep, "submit", specs=[SMALL], seeds=[0], stop_at=1000)["jobs"][0]["job_id"]
    h.run(300)
    job = h.agent(ep, "job", job_id=job_id)
    (ref,) = h.agent(ep, "baseline")["references"][0]["runs"]
    assert ref["curve"] == job["reference"]["curve"] and ref["curve"][-1]["step"] == 5000
    ref_best = min(p["dev_ce"] for p in ref["curve"] if p["step"] <= 1000)
    assert job["status"] == "done" and job["delta_ref"] is not None
    assert job["delta_ref"] == pytest.approx(job["best_dev_ce"] - ref_best, abs=1e-4)
    assert h.agent(ep, "specs")["specs"][0]["n_paired"] == 0  # spec means stay full-run only


def test_final_set_limits_and_predictions(h: Harness) -> None:
    v1, _ = h.episode(task="minparams", key="v1")
    status, error = h.agent_error(v1, "final_set", spec=BASE)
    assert status == 400 and "params < 27,144,960" in error
    res = h.agent(
        v1,
        "final_set",
        spec=SMALL,
        note="best so far",
        predicted_delta=-0.004,
        predicted_pass_prob=0.7,
    )
    assert res["final"]["params"] == toy_validate(SMALL)["params"]
    assert res["final"]["predicted_pass_prob"] == 0.7 and res["final"]["full_runs"] == 0
    assert any("0 completed" in w for w in res["warnings"])
    assert h.agent(v1, "final_get")["final"]["spec"] == SMALL
    assert h.agent(v1, "info")["final"]["spec_hash"] == toy_validate(SMALL)["spec_hash"]

    v2, _ = h.episode(task="mincap", key="v2")
    cap_ok = toy_spec(d_model=192, hidden=768, name="plain_d192")
    assert toy_validate(cap_ok)["params"] == 10_033_536
    h.agent(v2, "final_set", spec=cap_ok, predicted_delta=-0.01)  # mincap: no pass probability
    status, error = h.agent_error(v2, "final_set", spec=SMALL, predicted_delta=0.0)
    assert status == 400 and "params <= 10,033,536" in error
    assert h.agent(v2, "validate", spec=SMALL)["final_eligible"] is False
    finals = h.admin("export", episode_id=v1)["finals"]
    assert len(finals) == 1 and finals[0]["predicted_delta"] == -0.004


def test_failure_injection_paths() -> None:
    kinds: tuple[FaultKind, ...] = ("failed", "timeout", "gone", "dispatch_error")
    h = Harness(fault=lambda p: next((k for k in kinds if k == p["spec"].get("name")), None))
    ep, _ = h.episode(slots=4)
    specs: dict[str, str] = {}
    for n, kind in enumerate(kinds):
        spec = toy_spec(d_model=128 + 64 * n, name=kind)
        specs[kind] = h.agent(ep, "submit", specs=[spec], seeds=[0])["jobs"][0]["job_id"]
    h.run(600)
    status = {k: h.agent(ep, "job", job_id=v) for k, v in specs.items()}
    assert status["failed"]["status"] == "failed"
    assert status["timeout"]["status"] == "timeout"
    assert status["gone"]["status"] == "infra_failed" and status["gone"]["attempt"] == 2
    assert status["gone"]["gpu_seconds"] == 0  # infra failures are not charged
    assert status["dispatch_error"]["status"] == "infra_failed"
    assert "dispatch failed" in status["dispatch_error"]["error"]


def test_watchdog_marks_hung_runs_infra_failed() -> None:
    h = Harness(config=BrokerConfig(job_timeout_s=100), fault=lambda p: "hang")
    ep, _ = h.episode(slots=1)
    job_id = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.run(250)
    job = h.agent(ep, "job", job_id=job_id)
    assert job["status"] == "infra_failed" and job["gpu_seconds"] == 0


def test_close_episode_cancels_revokes_and_locks(h: Harness) -> None:
    ep, key = h.episode(slots=1)
    h.agent(ep, "submit", specs=[SMALL], seeds=[0, 1])
    h.run(40)
    assert h.broker.resolve_key(key) == ep
    view = h.admin("close_episode", episode_id=ep, reason="harbor exited")
    assert view["status"] == "closed"
    assert h.broker.resolve_key(key) is None
    record = h.broker.keys.get(hash_key(key))
    assert record is not None and record["revoked"] is True
    status, _ = h.agent_error(ep, "submit", specs=[TINY], seeds=[0])
    assert status == 409
    status, error = h.agent_error(
        ep, "final_set", spec=SMALL, predicted_delta=0.0, predicted_pass_prob=0.5
    )
    assert status == 409 and "closed" in error
    h.run(10)
    counts = h.admin("export", episode_id=ep)["episode"]["counts"]
    assert counts["cancelled"] == 2
    again = h.admin("close_episode", episode_id=ep)
    assert again["close_reason"] == "harbor exited"


def test_idempotent_create_and_key_rotation(h: Harness) -> None:
    params: dict[str, Any] = dict(
        task="minparams",
        wallclock_sec=3600,
        slots=2,
        model="m",
        route="openai",
        effort="high",
        idempotency_key="trial-7",
    )
    first = h.admin("create_episode", **params)
    second = h.admin("create_episode", **params)
    assert second["episode_id"] == first["episode_id"] and second["agent_key"] is None
    assert second["existing"] and second["deadline_utc"] == first["deadline_utc"]
    rotated = h.admin("create_episode", **params, rotate_key=True)
    assert rotated["agent_key"] not in (None, first["agent_key"])
    assert h.broker.resolve_key(first["agent_key"]) is None
    assert h.broker.resolve_key(rotated["agent_key"]) == first["episode_id"]
    envelope = h.broker.admin_op("create_episode", params | {"slots": 3})
    assert envelope["status"] == 409 and "different parameters" in envelope["error"]


def test_key_record_shape(h: Harness) -> None:
    ep, key = h.episode()
    record = h.broker.keys.resolve(key, h.clock())
    assert record is not None
    assert set(record) == {
        "episode_id",
        "route",
        "model",
        "effort",
        "max_inflight",
        "scope",
        "revoked",
        "expires_utc",
    }
    assert record["episode_id"] == ep and record["max_inflight"] == 8 and not record["revoked"]
    assert record["scope"] == "all"  # one combined key unless key_split is asked for


def test_admin_jobs_with_heldout_and_export(h: Harness) -> None:
    h.admin("set_capacity", gpus=4, admin_slots=2)
    rows = h.admin(
        "submit",
        specs=[TINY],
        seeds=[1000, 1001],
        eval_heldout=True,
        init_seed_offset=5000,
        tag="aa",
    )["jobs"]
    assert all(r["job_id"].startswith("a-") for r in rows)
    done = h.admin("wait", job_ids=[r["job_id"] for r in rows], all=True, timeout=0)
    assert done["timed_out"]
    h.run(400)
    jobs = h.admin("jobs", episode_id="admin", tag="aa")["jobs"]
    assert all(j["heldout_ce"] is not None and j["init_seed_offset"] == 5000 for j in jobs)
    export = h.admin("export", episode_id="admin")
    assert export["jobs"][0]["result"]["heldout_per_conv"]
    assert export["stats"]["median_queue_wait_s"] == 5.0  # first tick after the submit
    full = h.admin("job", job_id=rows[0]["job_id"])
    assert full["eval_heldout"] and full["result"]["heldout_ce"] is not None


def test_export_logs_admin_actions(h: Harness) -> None:
    ep, _ = h.episode()
    h.admin("close_episode", episode_id=ep)
    export = h.admin("export", episode_id=ep)
    ops = [a["op"] for a in export["admin_actions"]]
    assert ops[:2] == ["create_episode", "close_episode"]
    assert "agent_key" not in str(export["admin_actions"])


def test_finals_need_a_prediction_and_replays_keep_it(h: Harness) -> None:
    """notes/pilot_gpu.md 5.3 and 9.2: a new final needs the task's prediction (minparams: delta
    and pass probability; mincap: delta), and registering the current final's spec again without
    one keeps it (and the note): Luna's replayed `nas final` erased its prediction."""
    ep, _ = h.episode(task="minparams", key="pred")
    status, error = h.agent_error(ep, "final_set", spec=SMALL)
    assert status == 400 and "--predicted-delta X --pass-prob P" in error
    assert "predicted_delta, predicted_pass_prob missing" in error
    status, error = h.agent_error(ep, "final_set", spec=SMALL, predicted_delta=-0.01)
    assert status == 400 and "(predicted_pass_prob missing)" in error
    h.agent(ep, "final_set", spec=SMALL, note="n1", predicted_delta=-0.01, predicted_pass_prob=0.6)
    replay = h.agent(ep, "final_set", spec=SMALL)["final"]
    assert (replay["predicted_delta"], replay["predicted_pass_prob"], replay["note"]) == (
        -0.01,
        0.6,
        "n1",
    )
    updated = h.agent(ep, "final_set", spec=SMALL, predicted_pass_prob=0.4)["final"]
    assert (updated["predicted_delta"], updated["predicted_pass_prob"]) == (-0.01, 0.4)
    status, _ = h.agent_error(ep, "final_set", spec=TINY)  # another spec: a new final
    assert status == 400
    assert h.agent(ep, "final_get")["final"]["spec"] == SMALL
    cap, _ = h.episode(task="mincap", key="pred-cap")
    cap_ok = toy_spec(d_model=192, hidden=768, name="plain_d192")
    status, error = h.agent_error(cap, "final_set", spec=cap_ok)
    assert status == 400 and "nas final SPEC.json --predicted-delta X (" in error
    assert h.agent(cap, "final_set", spec=cap_ok, predicted_delta=-0.02)["final"]["params"]
