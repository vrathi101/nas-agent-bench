"""Adversarial broker tests, one group per broker finding of the security review: ownership,
dedup scope, schema strictness, held-out isolation, limits, deadlines, admission, cancel races,
restart replay and leader fencing."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from nasbench.broker.core import BrokerConfig
from nasbench.broker.executor import FakeExecutor, Poll
from nasbench.broker.keys import KeyRegistry, hash_key
from nasbench.broker.models import Empty
from nasbench.broker.store import JsonlEventStore, KVLeaderFence, MemoryEventStore, MemoryKV
from nasbench.broker.testing import Harness, ManualClock, toy_spec, toy_validate

SMALL = toy_spec(d_model=256, name="small")
TINY = toy_spec(d_model=128, n_layers=4, hidden=512, name="tiny")
BASE = toy_spec(name="baseline")
SENTINEL = 9.87654  # planted held-out value that must never reach an agent


def ref_runs(seeds: range) -> list[dict[str, Any]]:
    report = toy_validate(BASE)
    result = {
        "spec_hash": report["spec_hash"],
        "status": "done",
        "stop_at": 5000,
        "best_dev_ce": 3.42,
        "best_step": 4750,
        "final_dev_ce": 3.43,
        "heldout_ce": SENTINEL,
        "heldout_ce_final_step": SENTINEL,
        "heldout_per_conv": [SENTINEL],
        "curve": [{"step": 0, "dev_ce": 10.4, "heldout_ce": SENTINEL}],
    }
    return [{"spec": BASE, "seed": s, "result": dict(result, seed=s)} for s in seeds]


def all_agent_views(h: Harness, ep: str, job_ids: list[str]) -> list[Any]:
    views: list[Any] = [
        h.agent(ep, op) for op in ("info", "jobs", "ledger", "specs", "baseline", "final_get")
    ]
    views += [h.agent(ep, "job", job_id=j) for j in job_ids]
    views.append(h.agent(ep, "wait", job_ids=job_ids, timeout=0))
    return views


# ---- ownership ----------------------------------------------------------------------------


def test_job_ids_are_scoped_to_the_episode() -> None:
    h = Harness()
    a, _ = h.episode(key="a")
    b, _ = h.episode(key="b")
    a_job = h.agent(a, "submit", specs=[SMALL], seeds=[0])["jobs"][0]["job_id"]
    admin_job = h.admin("submit", specs=[TINY], seeds=[1000])["jobs"][0]["job_id"]
    h.run(30)
    for job_id in (a_job, admin_job, "j-00000000"):
        for op, payload in (
            ("job", {"job_id": job_id}),
            ("wait", {"job_ids": [job_id], "timeout": 0}),
            ("cancel", {"job_ids": [job_id]}),
        ):
            status, error = h.agent_error(b, op, **payload)
            assert (status, error) == (404, f"unknown job id {job_id}")
    assert h.agent(b, "jobs")["jobs"] == [] and h.agent(b, "ledger")["jobs"] == []
    assert h.agent(b, "specs")["specs"] == []
    assert h.agent(a, "job", job_id=a_job)["status"] in ("dispatched", "running")
    for fake in ("admin", "ref:minparams", "ep-unknown"):
        assert h.broker.agent_op(fake, "info") == {
            "ok": False,
            "status": 404,
            "error": "unknown episode",
        }


def test_wait_without_ids_only_watches_own_jobs() -> None:
    h = Harness()
    a, _ = h.episode(key="a")
    b, _ = h.episode(key="b")
    h.agent(a, "submit", specs=[SMALL], seeds=[0, 1])
    res = h.agent(b, "wait", timeout=0)
    assert res == {"finished": [], "pending": [], "timed_out": False}


# ---- dedup scope --------------------------------------------------------------------------


def test_dedup_never_crosses_episodes_but_reuses_task_references() -> None:
    h = Harness()
    h.admin("set_references", task="minparams", name="baseline", runs=ref_runs(range(2)))
    a, _ = h.episode(task="minparams", slots=1, key="a")
    b, _ = h.episode(task="minparams", slots=1, key="b")
    c, _ = h.episode(task="mincap", slots=1, key="c")
    first = h.agent(a, "submit", specs=[SMALL], seeds=[0], note="A's secret plan")["jobs"][0]
    h.run(300)
    other = h.agent(b, "submit", specs=[SMALL], seeds=[0])["jobs"][0]
    assert "dedup_of" not in other and other["job_id"] != first["job_id"]
    assert "A's secret plan" not in json.dumps(h.agent(b, "job", job_id=other["job_id"]))
    ref = h.agent(b, "submit", specs=[BASE], seeds=[1])["jobs"][0]
    assert ref["dedup_of"] == "ref-minparams-baseline-s1" and ref["status"] == "done"
    status, error = h.agent_error(b, "cancel", job_ids=[ref["job_id"]])
    assert status == 403 and "read-only" in error
    # references of another task are invisible
    assert "dedup_of" not in h.agent(c, "submit", specs=[BASE], seeds=[1])["jobs"][0]
    assert h.agent_error(c, "job", job_id="ref-minparams-baseline-s1")[0] == 404


def test_no_dedup_onto_cancelled_or_expired_jobs() -> None:
    h = Harness()
    ep, _ = h.episode(slots=1)
    h.agent(ep, "submit", specs=[SMALL], seeds=[0])
    queued = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.agent(ep, "cancel", job_ids=[queued])
    again = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]
    assert "dedup_of" not in again and again["job_id"] != queued


# ---- schema strictness --------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"specs": [SMALL], "seeds": [0], "eval_heldout": True},
        {"specs": [SMALL], "seeds": [0], "init_seed_offset": 5000},
        {"specs": [SMALL], "seeds": [0], "slots": 8},
        {"specs": [SMALL], "seeds": [0], "episode_id": "ep-other"},
        {"specs": [SMALL], "seeds": ["1"]},
        {"specs": [SMALL], "seeds": [1.0]},
        {"specs": [SMALL], "seeds": [True]},
        {"specs": [SMALL], "seeds": [0], "stop_at": "5000"},
        {"specs": [SMALL], "seeds": [0], "priority": "urgent"},
        {"specs": [SMALL], "seeds": [-1]},
        {"specs": [SMALL], "seeds": [1000]},
        {"specs": [SMALL], "seeds": [3, 3]},
        {"specs": [SMALL], "seeds": [0], "stop_at": 0},
        {"specs": [SMALL], "seeds": [0], "stop_at": 5001},
        {"specs": [], "seeds": [0]},
        {"specs": SMALL, "seeds": [0]},
    ],
)
def test_submit_rejects_extra_and_loosely_typed_fields(payload: dict[str, Any]) -> None:
    h = Harness()
    ep, _ = h.episode()
    envelope = h.broker.agent_op(ep, "submit", payload)
    assert envelope["ok"] is False and envelope["status"] == 400
    assert h.agent(ep, "info")["counts"]["queued"] == 0


@pytest.mark.parametrize(
    ("op", "payload"),
    [
        ("info", {"verbose": True}),
        ("wait", {"timeout": 56}),
        ("wait", {"timeout": float("nan")}),
        ("wait", {"job_ids": ["j-1; rm -rf /"]}),
        ("job", {"job_id": "x" * 65}),
        ("cancel", {}),
        ("cancel", {"job_ids": ["j-1"], "queued": True}),
        ("cancel", {"job_ids": ["j-1"], "tag": "t"}),
        ("final_set", {"spec": SMALL, "predicted_pass_prob": 1.5}),
        ("final_set", {"spec": SMALL, "predicted_delta": float("inf")}),
        ("ledger", {"limit": 10_000}),
        ("jobs", {"status": "everything"}),
        ("specs", {"sort": "random"}),
    ],
)
def test_agent_ops_reject_bad_payloads(op: str, payload: dict[str, Any]) -> None:
    h = Harness()
    ep, _ = h.episode()
    envelope = h.broker.agent_op(ep, op, payload)
    assert envelope["ok"] is False and envelope["status"] == 400, envelope
    assert len(envelope["error"]) < 400 and "Traceback" not in envelope["error"]


def test_non_object_payload_and_unknown_op() -> None:
    h = Harness()
    ep, _ = h.episode()
    assert h.broker.agent_op(ep, "submit", [SMALL])["status"] == 400
    assert h.broker.agent_op(ep, "admin_submit", {})["status"] == 404
    assert h.broker.agent_op(ep, "create_episode", {})["status"] == 404


def test_admin_payloads_are_strict_too() -> None:
    h = Harness()
    base: dict[str, Any] = dict(
        task="minparams", wallclock_sec=3600, slots=1, model="m", route="openai", effort="high"
    )
    for extra in ({"slots": "2"}, {"capacity": 9}, {"route": "evil"}, {"wallclock_sec": 10}):
        envelope = h.broker.admin_op("create_episode", base | {"idempotency_key": "k"} | extra)
        assert envelope["status"] == 400, extra
    assert h.broker.admin_op("set_capacity", {"gpus": 4, "extra": 1})["status"] == 400


# ---- held-out isolation -------------------------------------------------------------------


class LeakyExecutor(FakeExecutor):
    """A buggy executor that returns held-out numbers for every run (curve points included)."""

    def poll(self, handle: str) -> Poll:
        poll = super().poll(handle)
        curve = [p | {"heldout_ce": SENTINEL} for p in poll.curve]
        result = None
        if poll.result is not None:
            result = poll.result | {
                "heldout_ce": SENTINEL,
                "heldout_per_conv": [SENTINEL],
                "curve": [p | {"heldout_ce": SENTINEL} for p in poll.result["curve"]],
                "nested": {"HeldOut_CE": SENTINEL},
            }
        return Poll(poll.state, poll.started_unix, poll.ended_unix, curve, result, poll.error)


def test_heldout_fields_never_reach_agents() -> None:
    h = Harness()
    h = Harness(executor=LeakyExecutor(clock=h.clock), clock=h.clock)
    h.admin("set_references", task="minparams", name="baseline", runs=ref_runs(range(3)))
    ep, _ = h.episode(slots=2)
    ids = [r["job_id"] for r in h.agent(ep, "submit", specs=[SMALL, TINY], seeds=[0])["jobs"]]
    ids.append("ref-minparams-baseline-s0")
    h.run(70)  # mid-run: live curves
    mid = all_agent_views(h, ep, ids)
    h.run(400)
    h.agent(ep, "final_set", spec=SMALL, predicted_delta=0.0, predicted_pass_prob=0.5)
    done = all_agent_views(h, ep, ids)
    for view in mid + done:
        text = json.dumps(view)
        assert "heldout" not in text.lower() and str(SENTINEL) not in text
    # admins still see them
    export = h.admin("export", episode_id=ep)
    assert any(j["result"] and j["result"].get("heldout_ce") == SENTINEL for j in export["jobs"])


# ---- size and abuse limits ----------------------------------------------------------------


def test_size_limits() -> None:
    h = Harness()
    ep, _ = h.episode()
    big = dict(SMALL, description="x" * (64 * 1024))
    status, error = h.agent_error(ep, "submit", specs=[big], seeds=[0])
    assert status == 400 and "64 KB" in error
    assert h.agent_error(ep, "validate", spec=big)[0] == 400
    status, error = h.agent_error(ep, "submit", specs=[SMALL], seeds=[0], note="n" * 2049)
    assert status == 400 and "2048 bytes" in error
    assert h.agent_error(ep, "submit", specs=[SMALL], seeds=[0], note="é" * 1025)[0] == 400
    assert h.agent_error(ep, "submit", specs=[SMALL], seeds=[0], tag="t" * 65)[0] == 400
    assert h.agent_error(ep, "submit", specs=[SMALL], seeds=[0], tag="a\nb")[0] == 400
    status, error = h.agent_error(ep, "submit", specs=[SMALL, TINY], seeds=list(range(33)))
    assert status == 400 and "64 jobs per submit" in error


def test_queue_limit() -> None:
    h = Harness()
    ep, _ = h.episode(slots=1)
    specs = [toy_spec(d_model=64 + 32 * i) for i in range(4)]
    for start in range(0, 200, 50):
        h.agent(ep, "submit", specs=[specs[start // 50]], seeds=list(range(50)))
    status, error = h.agent_error(ep, "submit", specs=[TINY], seeds=[0])
    assert status == 409 and "queue limit" in error
    # deduplicated resubmits do not count against the limit
    assert h.agent(ep, "submit", specs=[specs[0]], seeds=[0])["jobs"][0]["dedup_of"]


def test_final_set_calls_are_capped_per_episode() -> None:
    """Every final_set logs its spec, so a final_set loop is bounded like a submit loop; a
    final_clear is logged too and counts against the same limit (ranked finals)."""
    h = Harness(config=BrokerConfig(max_finals=3))
    ep, _ = h.episode(slots=1)
    for spec in (SMALL, TINY, SMALL):
        h.agent(ep, "final_set", spec=spec, predicted_delta=0.0, predicted_pass_prob=0.5)
    status, error = h.agent_error(
        ep, "final_set", spec=TINY, predicted_delta=0.0, predicted_pass_prob=0.5
    )
    assert status == 409 and error.startswith("final limit: 3 final_set and final_clear calls")
    assert h.agent(ep, "final_get")["final"]["spec"] == SMALL  # the registered final stays
    assert len(h.admin("export", episode_id=ep)["finals"]) == 3

    ranked, _ = h.episode(slots=1, key="ranked-limit")
    body: dict[str, Any] = {"predicted_delta": 0.0, "predicted_pass_prob": 0.5}
    h.agent(ranked, "final_set", spec=SMALL, **body)
    h.agent(ranked, "final_set", spec=TINY, rank=2, **body)
    h.agent(ranked, "final_clear", rank=2)
    assert h.agent_error(ranked, "final_set", spec=TINY, rank=2, **body)[0] == 409
    assert h.agent_error(ranked, "final_clear", rank=1)[0] == 409  # also the last candidate
    export = h.admin("export", episode_id=ranked)
    assert (len(export["finals"]), len(export["final_clears"])) == (2, 1)
    assert [c["rank"] for c in export["candidates"]] == [1]


def test_total_job_limit_counts_cancelled_jobs() -> None:
    """SEC-3: a submit / cancel loop (cancelled jobs are no dedup targets) cannot grow an
    episode's jobs, and so broker memory and the event log, without bound."""
    h = Harness(config=BrokerConfig(max_jobs=100))
    ep, _ = h.episode(slots=1)
    assert h.agent(ep, "info")["max_jobs"] == 100
    h.agent(ep, "submit", specs=[SMALL], seeds=list(range(64)))
    assert len(h.agent(ep, "cancel", queued=True)["cancelled"]) == 64
    status, error = h.agent_error(ep, "submit", specs=[SMALL], seeds=list(range(64)))
    assert status == 409
    assert error == "job limit: 64 jobs in this episode (cancelled included) + 64 new > 100"
    h.agent(ep, "submit", specs=[SMALL], seeds=list(range(36)))  # exactly up to the limit
    assert h.agent_error(ep, "submit", specs=[TINY], seeds=[0])[0] == 409
    # deduplicated rows create no job, so they still work at the limit
    assert h.agent(ep, "submit", specs=[SMALL], seeds=[0])["jobs"][0]["dedup_of"]
    other, _ = h.episode(slots=1, key="other")  # the limit is per episode
    h.agent(other, "submit", specs=[SMALL], seeds=[0])


def test_each_distinct_spec_is_stored_once() -> None:
    store = MemoryEventStore()
    h = Harness(store=store)
    ep, _ = h.episode()
    fat = dict(SMALL, description="d" * 30_000)
    rows = h.agent(ep, "submit", specs=[fat], seeds=list(range(64)))["jobs"]
    state = h.broker._state  # pyright: ignore[reportPrivateUsage]
    jobs = [state.jobs[r["job_id"]] for r in rows]
    assert jobs[0].spec == fat and all(j.spec is jobs[0].spec for j in jobs)
    submitted = [e for e in store.replay() if e["type"] == "jobs_submitted"]
    assert json.dumps(submitted).count("d" * 30_000) == 1
    assert len(json.dumps(submitted)) < 60_000  # was 64 copies, about 2 MB
    # a later submit of a stored spec logs no copy; neither does a run of it on another seed
    h.agent(ep, "submit", specs=[fat, TINY], seeds=[64])
    last = [e for e in store.replay() if e["type"] == "jobs_submitted"][-1]
    assert [s["name"] for s in last["specs"].values()] == ["tiny"]
    assert state.jobs[h.agent(ep, "jobs")["jobs"][-2]["job_id"]].spec is jobs[0].spec
    # the agent still sees its spec, names included
    assert h.agent(ep, "job", job_id=rows[5]["job_id"])["spec"] == fat
    assert h.agent(ep, "ledger")["jobs"] == []


def test_legacy_inline_spec_events_still_replay(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    h = Harness(store=JsonlEventStore(path))
    ep, _ = h.episode()
    rows = h.agent(ep, "submit", specs=[SMALL, TINY], seeds=[0, 1])["jobs"]
    events = [json.loads(line) for line in path.read_text().splitlines()]
    for event in events:  # the format before specs were stored once: inline in every record
        if event["type"] == "jobs_submitted":
            specs = event.pop("specs")
            for record in event["jobs"]:
                record["spec"] = specs[record.pop("spec_key")]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))

    restarted = Harness(store=JsonlEventStore(path), clock=h.clock)
    assert restarted.agent(ep, "job", job_id=rows[0]["job_id"])["spec"] == SMALL
    assert restarted.agent(ep, "job", job_id=rows[3]["job_id"])["spec"] == TINY
    restarted.agent(ep, "submit", specs=[SMALL], seeds=[2])  # already stored: no copy logged
    last = list(JsonlEventStore(path).replay())[-1]
    assert last["type"] == "jobs_submitted" and last["specs"] == {}


def test_distinct_spec_bytes_are_budgeted_per_episode() -> None:
    h = Harness(config=BrokerConfig(max_spec_bytes=100_000))
    ep, _ = h.episode()
    fat = [toy_spec(d_model=64 * (i + 1), name=str(i) * 30_000) for i in range(4)]
    h.agent(ep, "submit", specs=fat[:3], seeds=[0])
    status, error = h.agent_error(ep, "submit", specs=[fat[3]], seeds=[0])
    assert status == 409 and error.startswith("spec storage limit: this episode's distinct")
    h.agent(ep, "cancel", queued=True)
    assert h.agent_error(ep, "submit", specs=[fat[3]], seeds=[0])[0] == 409  # cancels free none
    h.agent(ep, "submit", specs=fat[:3], seeds=[1, 2])  # stored specs cost nothing more
    other, _ = h.episode(key="other")
    h.agent(other, "submit", specs=[fat[3]], seeds=[0])


def test_rate_limit() -> None:
    h = Harness(config=BrokerConfig(rate_per_s=0.001, rate_burst=5))
    ep, _ = h.episode()
    for _ in range(5):
        h.agent(ep, "info")
    status, error = h.agent_error(ep, "info")
    assert status == 429 and "nas wait" in error


def test_invalid_requests_cost_a_rate_token_too() -> None:
    """security-r2 SEC-R2-6: the broker validated a request before its rate limiter, so a
    flood of malformed bodies never ran out of tokens."""
    h = Harness(config=BrokerConfig(rate_per_s=0.001, rate_burst=5))
    ep, _ = h.episode()
    for _ in range(5):
        status, _ = h.agent_error(ep, "wait", timeout="not a number")
        assert status == 400
    status, error = h.agent_error(ep, "wait", timeout="not a number")
    assert status == 429 and "nas wait" in error


def test_invalid_spec_messages_are_short() -> None:
    h = Harness()
    ep, _ = h.episode()
    bad = [dict(SMALL, d_model=7, bogus=1) for _ in range(5)]
    status, error = h.agent_error(ep, "submit", specs=bad, seeds=[0])
    assert status == 400 and error.startswith("invalid spec: specs[0]: bogus: unknown key")
    assert "+2 more invalid" in error and len(error) < 1000


def test_validator_crash_and_handler_bug_do_not_leak_tracebacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_: Any) -> Any:
        raise RuntimeError("secret internal path /root/x.py")

    h = Harness()
    ep, _ = h.episode()
    monkeypatch.setattr(h.broker, "_validate", boom)
    status, error = h.agent_error(ep, "submit", specs=[SMALL], seeds=[0])
    assert status == 400 and error == "invalid spec: specs[0]: spec could not be validated"
    ops = h.broker._agent_ops  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setitem(ops, "info", (Empty, lambda ep, req: boom(req)))
    assert h.broker.agent_op(ep, "info") == {"ok": False, "status": 500, "error": "internal error"}


def test_nan_results_do_not_break_the_log() -> None:
    class NanExecutor(FakeExecutor):
        def poll(self, handle: str) -> Poll:
            poll = super().poll(handle)
            if poll.result is None:
                return poll
            curve: list[dict[str, Any]] = poll.result["curve"]
            result = poll.result | {
                "status": "failed",
                "best_dev_ce": float("nan"),
                "curve": [p | {"dev_ce": float("nan")} for p in curve],
            }
            return Poll(poll.state, poll.started_unix, poll.ended_unix, [], result, None)

    h = Harness()
    h = Harness(executor=NanExecutor(clock=h.clock), clock=h.clock)
    ep, _ = h.episode()
    job_id = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.run(300)
    job = h.agent(ep, "job", job_id=job_id)
    assert job["status"] == "failed" and job["best_dev_ce"] is None
    json.dumps(job, allow_nan=False)


# ---- keys ---------------------------------------------------------------------------------


def test_keys_are_hashed_revoked_and_expire() -> None:
    store = MemoryEventStore()
    h = Harness(store=store, config=BrokerConfig(key_grace_s=600))
    ep, key = h.episode(wallclock_sec=3600)
    log_text = "".join(json.dumps(e) for e in store.replay())
    mirror_text = json.dumps({k: h.mirror.get(k) for k in h.mirror.keys()})
    assert key not in log_text and key not in mirror_text and hash_key(key) in log_text
    registry = h.broker.keys
    assert registry.resolve(key, h.clock()) is not None
    assert registry.resolve(key.upper(), h.clock()) is None
    assert registry.resolve(key + "0", h.clock()) is None
    assert registry.resolve(key, h.clock() + 3600 + 599) is not None
    assert registry.resolve(key, h.clock() + 3600 + 600) is None
    h.admin("close_episode", episode_id=ep)
    assert registry.resolve(key, h.clock()) is None


# ---- deadlines ----------------------------------------------------------------------------


def test_deadline_expires_jobs_and_locks_final() -> None:
    h = Harness()
    ep, _ = h.episode(slots=1, wallclock_sec=100)
    ids = [r["job_id"] for r in h.agent(ep, "submit", specs=[SMALL], seeds=[0, 1])["jobs"]]
    h.agent(ep, "final_set", spec=TINY, predicted_delta=0.0, predicted_pass_prob=0.5)
    h.run(100)
    h.run(10)
    jobs = {j["job_id"]: j for j in h.agent(ep, "jobs")["jobs"]}
    assert jobs[ids[0]]["status"] == "expired" and jobs[ids[0]]["gpu_seconds"] > 0
    assert jobs[ids[1]]["status"] == "expired" and jobs[ids[1]]["gpu_seconds"] == 0
    assert h.agent_error(ep, "submit", specs=[TINY], seeds=[3])[0] == 409
    status, error = h.agent_error(
        ep, "final_set", spec=SMALL, predicted_delta=0.0, predicted_pass_prob=0.5
    )
    assert status == 409 and "deadline" in error
    info = h.agent(ep, "info")
    assert info["seconds_left"] == 0 and info["final"]["locked"] is True
    assert info["final"]["params"] == toy_validate(TINY)["params"]


def test_run_carries_deadline_and_stops_itself() -> None:
    h = Harness()
    ep, _ = h.episode(slots=1, wallclock_sec=120)
    h.agent(ep, "submit", specs=[SMALL], seeds=[0])
    h.run(5)
    payload = next(iter(h.executor.runs.values())).payload
    assert payload["deadline_unix"] == pytest.approx(h.clock() - 5 + 120)
    assert payload["eval_heldout"] is False and payload["init_seed_offset"] == 0


def test_result_that_ended_before_the_deadline_counts_even_if_reaped_late() -> None:
    h = Harness()
    ep, _ = h.episode(slots=1, wallclock_sec=200)
    job_id = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.run(30)
    h.clock.advance(400)  # the run ends ~t=150 but the scheduler stalls until t=430
    h.broker.tick()
    assert h.agent(ep, "job", job_id=job_id)["status"] == "done"


# ---- admission control --------------------------------------------------------------------


def test_admission_control_and_capacity_changes() -> None:
    h = Harness(config=BrokerConfig(capacity=4, admin_slots=1))
    a, _ = h.episode(slots=2, key="a")
    envelope = h.broker.admin_op(
        "create_episode",
        dict(
            task="minparams",
            wallclock_sec=600,
            slots=2,
            model="m",
            route="openai",
            effort="high",
            idempotency_key="b",
        ),
    )
    assert envelope["status"] == 409 and "admission refused" in envelope["error"]
    assert "1 free" in envelope["error"]
    h.episode(slots=1, key="c")
    assert h.broker.admin_op("set_capacity", {"gpus": 3})["status"] == 409
    assert h.broker.admin_op("set_capacity", {"gpus": 4, "admin_slots": 2})["status"] == 409
    h.admin("close_episode", episode_id=a)
    status = h.admin("set_capacity", gpus=4, admin_slots=3)
    assert status["capacity"] == 4 and status["admin_slots"] == 3
    assert status["reserved_slots"] == 4


def test_mock_episodes_have_their_own_slot_pool() -> None:
    """INFRA-4: mock soaks neither take GPU slots nor need the GPU capacity raised."""
    h = Harness(config=BrokerConfig(capacity=2, admin_slots=1, mock_capacity=6))
    mock = {"executor": "mock"}
    gpu, _ = h.episode(slots=1, key="gpu")
    m1, _ = h.episode(slots=3, key="m1", meta=mock)
    m2, _ = h.episode(slots=3, key="m2", meta=mock)
    for key, meta in (("gpu2", {}), ("m3", mock)):
        envelope = h.broker.admin_op(
            "create_episode",
            dict(
                task="minparams",
                wallclock_sec=600,
                slots=1,
                model="m",
                route="openai",
                effort="high",
                meta=meta,
                idempotency_key=key,
            ),
        )
        pool = "mock" if meta else "gpu"
        assert envelope["status"] == 409
        assert envelope["error"].startswith(f"admission refused: 1 {pool} slots requested, 0 free")
    for ep in (gpu, m1, m2):
        h.agent(ep, "submit", specs=[TINY], seeds=list(range(5)))
    h.admin("submit", specs=[TINY], seeds=list(range(5)))
    h.broker.tick()
    busy = {e: h.admin("export", episode_id=e)["episode"]["counts"] for e in (gpu, m1, m2, "admin")}
    assert [busy[e]["dispatched"] for e in (gpu, "admin", m1, m2)] == [1, 1, 3, 3]
    status = h.admin("status")
    assert (status["capacity"], status["reserved_slots"], status["busy"]) == (2, 2, 8)
    assert (status["mock_capacity"], status["reserved_mock_slots"]) == (6, 6)
    envelope = h.broker.admin_op("set_capacity", {"gpus": 2, "mock_slots": 5})
    assert envelope["status"] == 409 and "mock_slots 5" in envelope["error"]
    assert h.admin("set_capacity", gpus=2, mock_slots=8)["mock_capacity"] == 8


def test_capacity_events_without_mock_slots_still_replay(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"type": "capacity", "gpus": 3, "admin_slots": 1, "ts": 1.0}) + "\n")
    h = Harness(store=JsonlEventStore(path), config=BrokerConfig(mock_capacity=7))
    status = h.admin("status")
    assert (status["capacity"], status["admin_slots"], status["mock_capacity"]) == (3, 1, 7)


def test_expired_episodes_release_their_reservation() -> None:
    h = Harness(config=BrokerConfig(capacity=2))
    h.episode(slots=2, wallclock_sec=60, key="a")
    h.run(60)
    h.episode(slots=2, key="b")


# ---- cancel races -------------------------------------------------------------------------


def test_cancel_during_dispatch_window() -> None:
    """A cancel that lands between the dispatch event and the executor handle is honoured."""
    holder: dict[str, Any] = {}

    class RacingExecutor(FakeExecutor):
        def dispatch(self, payload: dict[str, Any]) -> str:
            res = holder["h"].broker.agent_op(
                holder["ep"], "cancel", {"job_ids": [payload["job_id"]]}
            )
            holder["res"] = res
            return super().dispatch(payload)

    h = Harness()
    h = Harness(executor=RacingExecutor(clock=h.clock), clock=h.clock)
    ep, _ = h.episode(slots=1)
    holder.update(h=h, ep=ep)
    job_id = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.broker.tick()
    assert holder["res"]["result"]["stopping"] == [job_id]
    h.run(10)
    assert h.agent(ep, "job", job_id=job_id)["status"] == "cancelled"
    assert all(run.cancelled for run in h.executor.runs.values())
    assert h.executor.busy_handles() == []


def test_cancel_during_a_failing_dispatch_ends_the_job() -> None:
    """INFRA-11: a cancel that lands while the spawn fails is honoured, not dispatched again."""
    holder: dict[str, Any] = {"calls": 0}

    class FailingExecutor(FakeExecutor):
        def dispatch(self, payload: dict[str, Any]) -> str:
            holder["calls"] += 1
            holder["h"].broker.agent_op(holder["ep"], "cancel", {"job_ids": [payload["job_id"]]})
            raise RuntimeError("spawn failed")

    h = Harness()
    h = Harness(executor=FailingExecutor(clock=h.clock), clock=h.clock, mirror=h.mirror)
    ep, _ = h.episode(slots=1)
    holder.update(h=h, ep=ep)
    job_id = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.broker.tick()
    job = h.admin("job", job_id=job_id)
    assert (job["status"], job["attempt"], job["attempts"]) == ("cancelled", 1, [])
    assert h.mirror.get(f"dispatch:{job_id}") is None  # a run that did spawn would stop
    h.run(30)
    assert holder["calls"] == 1 and h.admin("job", job_id=job_id)["status"] == "cancelled"


def test_concurrent_cancels_and_scheduler_are_consistent() -> None:
    h = Harness()
    ep, _ = h.episode(slots=4)
    specs = [toy_spec(d_model=64 * (i + 1)) for i in range(8)]
    ids = [r["job_id"] for r in h.agent(ep, "submit", specs=specs, seeds=[0, 1, 2])["jobs"]]
    errors: list[Any] = []
    stop = threading.Event()

    def scheduler() -> None:
        while not stop.is_set():
            h.clock.advance(3)
            h.broker.tick()

    def canceller(offset: int) -> None:
        for job_id in ids[offset::3]:
            for _ in range(2):
                envelope = h.broker.agent_op(ep, "cancel", {"job_ids": [job_id]})
                if not envelope["ok"]:
                    errors.append(envelope)

    threads = [threading.Thread(target=scheduler)] + [
        threading.Thread(target=canceller, args=(i,)) for i in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads[1:]:
        t.join()
    h.run(60)
    stop.set()
    threads[0].join()
    assert errors == []
    finished = h.agent(ep, "ledger", limit=200)["jobs"]
    assert sorted(j["seq"] for j in finished) == list(range(1, len(ids) + 1))
    assert {j["status"] for j in finished} <= {"cancelled", "done"}
    assert h.executor.busy_handles() == []


# ---- restart replay -----------------------------------------------------------------------


def comparable(export: dict[str, Any]) -> dict[str, Any]:
    """An export without fields that legitimately differ across a restart."""
    out = json.loads(json.dumps(export))
    out.pop("exported_utc")
    out["stats"].pop("broker_restarts")
    out["stats"].pop("broker_downtime_s")
    out["admin_actions"] = [a for a in out["admin_actions"] if a["op"] != "export"]
    for job in out["jobs"]:
        if job["status"] in ("dispatched", "running"):
            job["curve"] = []  # live curves are ephemeral
    return out


def test_restart_rebuilds_identical_state_and_continues(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    h = Harness(store=JsonlEventStore(path))
    h.admin("set_references", task="minparams", name="baseline", runs=ref_runs(range(2)))
    a, key_a = h.episode(slots=2, key="a")
    b, _ = h.episode(slots=1, key="b", wallclock_sec=400)
    h.agent(a, "submit", specs=[SMALL, TINY], seeds=[0, 1, 2], tag="t")
    h.agent(b, "submit", specs=[TINY], seeds=[5, 6])
    h.run(200)
    h.agent(a, "final_set", spec=TINY, predicted_delta=0.001, predicted_pass_prob=0.5)
    h.agent(a, "cancel", queued=True)
    h.run(10)
    before = {e: comparable(h.admin("export", episode_id=e)) for e in (a, b, "admin")}

    restarted = Harness(
        store=JsonlEventStore(path),
        executor=h.executor,
        mirror=h.mirror,
        clock=h.clock,
        keys=KeyRegistry(),  # e.g. a fresh devserver process: keys come back from the log
    )
    exports = {e: restarted.admin("export", episode_id=e) for e in (a, b, "admin")}
    assert {e: comparable(x) for e, x in exports.items()} == before
    for export in exports.values():  # the restart is recorded with every open episode
        (restart,) = export["stats"]["broker_restarts"]
        assert restart["replayed_events"] > 0 and restart["down_s"] == 0
    assert restarted.broker.resolve_key(key_a) == a
    restarted.run(600)
    counts = restarted.admin("export", episode_id=b)["episode"]["counts"]
    assert counts["done"] + counts["expired"] == 2
    assert all(
        j["status"] not in ("queued", "dispatched", "running")
        for j in restarted.admin("jobs")["jobs"]
    )


def test_restart_outage_is_recorded_in_the_export(tmp_path: Path) -> None:
    """INFRA-3: a broker outage shows in the export of every episode it overlapped."""
    path = tmp_path / "events.jsonl"
    h = Harness(store=JsonlEventStore(path))
    ep, _ = h.episode(wallclock_sec=3600)
    h.run(100)
    alive = h.clock()  # the old broker's last heartbeat; it then dies
    h.clock.advance(200)
    restarted = Harness(store=JsonlEventStore(path), clock=h.clock, prev_alive_ts=alive)
    stats = restarted.admin("export", episode_id=ep)["stats"]
    (restart,) = stats["broker_restarts"]
    assert restart["down_s"] == 200 and stats["broker_downtime_s"] == 200
    restarted.clock.advance(1)
    later, _ = restarted.episode(key="later")  # started after the outage
    assert restarted.admin("export", episode_id=later)["stats"]["broker_restarts"] == []
    # without a heartbeat the outage runs from the last logged event; events replay again
    restarted.clock.advance(50)
    third = Harness(store=JsonlEventStore(path), clock=h.clock)
    stats = third.admin("export", episode_id=ep)["stats"]
    assert [r["down_s"] for r in stats["broker_restarts"]] == [200, 50]
    assert stats["broker_downtime_s"] == 250


def test_slots_that_never_get_a_gpu_count_as_starved() -> None:
    """INFRA-3: attempts whose container never starts (no H100 scheduled) count as starved."""
    clock = ManualClock()
    executor = FakeExecutor(clock=clock, cold_start_s=1e9)  # containers never start
    h = Harness(executor=executor, clock=clock, config=BrokerConfig(job_timeout_s=600))
    ep, _ = h.episode(slots=2, wallclock_sec=3600)
    h.agent(ep, "submit", specs=[TINY], seeds=list(range(6)))
    h.run(3700, step=30)
    export = h.admin("export", episode_id=ep)
    stats = export["stats"]
    assert {j["status"] for j in export["jobs"]} == {"infra_failed", "expired"}
    assert stats["median_dispatch_latency_s"] is None
    assert stats["never_started_attempts"] == 6
    # 2 slots x (3,600 s less the first 30-s tick), less a 60-s cold-start allowance per attempt
    assert stats["starved_slot_seconds"] == 2 * 3570 - 6 * 60
    assert stats["starved_slot_fraction"] == round((2 * 3570 - 6 * 60) / 7200, 4)


def test_torn_final_line_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    h = Harness(store=JsonlEventStore(path))
    ep, _ = h.episode()
    h.agent(ep, "submit", specs=[TINY], seeds=[0])
    with path.open("a") as f:
        f.write('{"type": "jobs_submitted", "episode_id": "')
    restarted = Harness(store=JsonlEventStore(path), clock=h.clock)
    assert restarted.agent(ep, "info")["queued"] == 1
    restarted.agent(ep, "submit", specs=[SMALL], seeds=[0])
    assert len(list(JsonlEventStore(path).replay())) == len(list(restarted.store.replay()))


def test_crash_between_spawn_and_handle_requeues_and_fences_the_orphan(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    h = Harness(store=JsonlEventStore(path))
    ep, _ = h.episode(slots=1)
    job_id = h.agent(ep, "submit", specs=[TINY], seeds=[0])["jobs"][0]["job_id"]
    h.broker.tick()  # dispatched: the executor holds the run, the log holds its handle
    crashed = tmp_path / "crashed.jsonl"
    lines = path.read_text().splitlines()
    shutil.copy(path, crashed)
    crashed.write_text("\n".join(x for x in lines if '"job_handle"' not in x) + "\n")

    restarted = Harness(
        store=JsonlEventStore(crashed), executor=h.executor, mirror=h.mirror, clock=h.clock
    )
    job = restarted.admin("job", job_id=job_id)
    assert job["status"] == "queued" and job["attempts"][0]["reason"].startswith("broker restart")
    restarted.run(400)
    assert restarted.agent(ep, "job", job_id=job_id)["status"] == "done"
    assert len(h.executor.runs) == 2
    orphan = h.executor.poll("fake-1")  # the run whose handle the restarted broker never saw
    assert orphan.result is not None and orphan.result["error"] == "stale dispatch token"
    assert orphan.result["steps_done"] == 0  # it exited without training
    retry = h.executor.runs["fake-2"]
    assert retry.stale is False and retry.payload["attempt"] == 2


# ---- leader fencing -----------------------------------------------------------------------


def test_deposed_broker_stops_dispatching() -> None:
    kv = MemoryKV()
    old = Harness(mirror=kv, fence=KVLeaderFence(kv, "container-1"))
    ep, _ = old.episode(slots=2)
    old.agent(ep, "submit", specs=[TINY], seeds=[0])
    old.broker.tick()
    assert old.agent(ep, "info")["dispatched"] == 1
    new_fence = KVLeaderFence(kv, "container-2")
    assert new_fence.epoch == 2
    old.agent(ep, "submit", specs=[TINY], seeds=[1])
    old.run(10)
    assert old.agent(ep, "info")["queued"] == 1
    assert old.admin("status")["leader"] == {"epoch": 1, "is_leader": False}
    token = kv.get(f"dispatch:{old.agent(ep, 'jobs')['jobs'][0]['job_id']}")
    assert isinstance(token, str) and token.startswith("e1-")


def test_an_attempt_lost_after_it_started_is_slot_time_lost_to_infra() -> None:
    """faults-r6 FR6-2: a mock job's container was lost (or preempted) after it had run for a
    while; it was retried once and charged once, and the export showed only `infra_retries`.
    The lost attempt's run time is now `infra_lost_slot_seconds`, listed per attempt."""
    clock = ManualClock()
    lost_once: set[str] = set()

    def gone_first(payload: dict[str, Any]) -> Any:
        if payload["job_id"] in lost_once:
            return None
        lost_once.add(payload["job_id"])
        return "gone"

    executor = FakeExecutor(clock=clock, cold_start_s=10, overhead_s=30, fault=gone_first)
    h = Harness(executor=executor, clock=clock)
    ep, _ = h.episode(slots=1, wallclock_sec=3600)
    h.agent(ep, "submit", specs=[TINY], seeds=[0])
    h.run(3700, step=5)
    export = h.admin("export", episode_id=ep)
    (job,) = export["jobs"]
    assert job["status"] == "done" and len(job["attempts"]) == 1
    stats = export["stats"]
    (lost,) = stats["lost_attempts"]
    first = job["attempts"][0]
    assert lost["job_id"] == job["job_id"] and lost["attempt"] == 1
    assert lost["seconds"] == pytest.approx(first["ts"] - first["started"], abs=0.01)
    assert lost["seconds"] > 30 and "container lost" in str(lost["reason"])
    assert stats["infra_lost_slot_seconds"] == lost["seconds"]
    assert stats["infra_lost_slot_fraction"] == round(lost["seconds"] / 3600, 4)


def test_an_attempt_lost_before_it_started_counts_only_as_starved() -> None:
    """The wait from dispatch to the start is starved slot time already (INFRA-3): an attempt
    that never started adds nothing to the lost attempts."""
    clock = ManualClock()
    executor = FakeExecutor(clock=clock, cold_start_s=1e9)  # containers never start
    h = Harness(executor=executor, clock=clock, config=BrokerConfig(job_timeout_s=600))
    ep, _ = h.episode(slots=1, wallclock_sec=3600)
    h.agent(ep, "submit", specs=[TINY], seeds=[0])
    h.run(3700, step=30)
    stats = h.admin("export", episode_id=ep)["stats"]
    assert stats["never_started_attempts"] >= 1 and stats["starved_slot_seconds"] > 0
    assert stats["lost_attempts"] == [] and stats["infra_lost_slot_seconds"] == 0
