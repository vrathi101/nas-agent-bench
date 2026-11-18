"""BrokerService end to end without Modal: the core broker, ModalExecutor, run_job and mock
runs on threads (ThreadBackend), fencing across a restart, commits and admin extras."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from nasbench.broker.core import DEFAULT_TASKS, BrokerConfig, TaskLimit
from nasbench.broker.store import MemoryKV
from nasbench.modal_support.jobs import JobBody, ProgressCallback, run_result
from nasbench.modal_support.mock import MockTrainer
from nasbench.modal_support.names import JOB_TIMEOUT_S, V2_CAP_ENV, V2_CAP_NAME_ENV, JobKind
from nasbench.modal_support.provenance import code_hashes
from nasbench.modal_support.service import (
    ALIVE_KEY,
    BrokerService,
    GatewayLogReader,
    require_production_app,
    task_limits,
)
from nasbench.modal_support.testing import ThreadBackend
from nasbench.scoring.score import Scorer
from nasbench.task.spec import baseline_spec, plain_spec

RECORDED = Path(__file__).resolve().parents[1] / "repro" / "results"


def gpu_body(payload: dict[str, Any], cb: ProgressCallback, timeout_unix: float) -> dict[str, Any]:
    """A stand-in for the trainer: two evaluations, then done."""
    points = [{"step": 0, "dev_ce": 10.4}, {"step": payload["stop_at"], "dev_ce": 3.5}]
    for point in points:
        cb(point)
    heldout = 3.44 if payload.get("eval_heldout") else None
    return run_result(payload, points, status="done", heldout_ce=heldout)


@dataclass
class Stack:
    tmp: Path
    state: MemoryKV = field(default_factory=MemoryKV)
    keys: MemoryKV = field(default_factory=MemoryKV)
    progress: MemoryKV = field(default_factory=MemoryKV)
    commits: list[float] = field(default_factory=list[float])
    backend: ThreadBackend | None = None
    fail_commits: bool = False

    def commit(self) -> None:
        if self.fail_commits:
            raise OSError("volume unavailable")
        self.commits.append(time.time())

    def __post_init__(self) -> None:
        bodies: dict[JobKind, JobBody] = {
            "gpu": gpu_body,
            "mock": MockTrainer.from_recorded(RECORDED),
        }
        self.backend = ThreadBackend(bodies, progress=self.progress, tokens=self.state)

    def service(
        self,
        owner: str = "c1",
        *,
        config: BrokerConfig | None = None,
        on_deposed: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> BrokerService:
        assert self.backend is not None
        return BrokerService.build(
            backend=self.backend,
            state_kv=self.state,
            keys_kv=self.keys,
            progress_kv=self.progress,
            state_dir=self.tmp / "state",
            owner=owner,
            commit=self.commit,
            gateway_logs=GatewayLogReader(self.tmp / "gateway", reload=lambda: None),
            config=config,
            on_deposed=on_deposed,
            commit_s=0.0,
            clock=clock,
        )


def ok(envelope: dict[str, Any]) -> dict[str, Any]:
    assert envelope["ok"], envelope
    return envelope["result"]


def run_until(service: BrokerService, done: Callable[[], bool], timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not done():
        assert time.monotonic() < deadline, "timed out"
        assert service.step()
        time.sleep(0.01)


def mock_episode(
    service: BrokerService, factor: float = 0.001, slots: int = 2, task: str = "minparams"
) -> str:
    request = {
        "task": task,
        "wallclock_sec": 3600,
        "slots": slots,
        "model": "claude-haiku-5-5",
        "route": "anthropic",
        "effort": "high",
        "idempotency_key": f"mock-{time.time_ns()}",
        "meta": {"executor": "mock", "mock_factor": factor},
    }
    return ok(service.admin_op("create_episode", request))["episode_id"]


def statuses(service: BrokerService, episode_id: str) -> list[str]:
    return [j["status"] for j in ok(service.agent_op(episode_id, "jobs", {}))["jobs"]]


@pytest.fixture
def stack(tmp_path: Path) -> Stack:
    return Stack(tmp_path)


def test_a_mock_episode_runs_end_to_end(stack: Stack) -> None:
    service = stack.service()
    episode = mock_episode(service)
    spec = plain_spec(8, 192, 3, 768)
    submitted = ok(service.agent_op(episode, "submit", {"specs": [spec], "seeds": [0, 1, 2]}))
    assert [row["status"] for row in submitted["jobs"]] == ["queued"] * 3
    run_until(service, lambda: statuses(service, episode) == ["done"] * 3)
    assert stack.backend is not None
    assert [kind for _, kind, _ in stack.backend.spawned] == ["mock"] * 3
    job = ok(service.agent_op(episode, "job", {"job_id": submitted["jobs"][0]["job_id"]}))
    assert len(job["curve"]) == 21 and job["gpu_seconds"] > 0 and job["attempt"] == 1
    assert "heldout" not in json.dumps(job)
    status = ok(service.admin_op("status", {}))
    assert status["service"]["ticks"] > 0 and status["service"]["deposed"] is False
    assert stack.commits  # events were committed


def test_admin_jobs_run_on_gpus_with_held_out_scores(stack: Stack) -> None:
    service = stack.service()
    ok(service.admin_op("set_capacity", {"gpus": 4, "admin_slots": 1}))
    rows = ok(
        service.admin_op(
            "submit", {"specs": [baseline_spec()], "seeds": [1000], "eval_heldout": True}
        )
    )["jobs"]
    job_id = rows[0]["job_id"]
    run_until(service, lambda: ok(service.admin_op("job", {"job_id": job_id}))["status"] == "done")
    assert stack.backend is not None and stack.backend.spawned[0][1] == "gpu"
    record = ok(service.admin_op("job", {"job_id": job_id}))
    assert record["result"]["heldout_ce"] == 3.44 and record["result"]["container"]["kind"] == "gpu"


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({"executor": "tpu"}, "meta.executor"),
        ({"executor": "mock", "mock_factor": 0}, "mock_factor"),
        ({"executor": "mock", "mock_factor": "fast"}, "mock_factor"),
    ],
)
def test_create_episode_checks_the_executor_meta(
    stack: Stack, meta: dict[str, Any], message: str
) -> None:
    service = stack.service()
    request = {
        "task": "minparams",
        "wallclock_sec": 600,
        "slots": 1,
        "model": "m",
        "route": "anthropic",
        "effort": "high",
        "idempotency_key": "k",
        "meta": meta,
    }
    envelope = service.admin_op("create_episode", request)
    assert envelope["ok"] is False and envelope["status"] == 400 and message in envelope["error"]


def test_capacity_cannot_exceed_the_deployed_max_containers(stack: Stack) -> None:
    """INFRA-4: slots beyond gpu_job's / mock_job's max_containers would queue inside Modal."""
    service = stack.service()
    for payload in ({"gpus": 17}, {"gpus": 4, "mock_slots": 65}):
        envelope = service.admin_op("set_capacity", payload)
        assert envelope["status"] == 400 and "max_containers" in envelope["error"]
    ok(service.admin_op("set_capacity", {"gpus": 4, "mock_slots": 64}))
    status = ok(service.admin_op("status", {}))
    assert (status["capacity"], status["mock_capacity"]) == (4, 64)
    # DESIGN D10 since 2026-11-16: 16 H100s at once (gpu_job max_containers 16)
    ok(service.admin_op("set_capacity", {"gpus": 16}))
    assert ok(service.admin_op("status", {}))["capacity"] == 16


def test_cancel_stops_a_running_mock_job(stack: Stack) -> None:
    service = stack.service()
    episode = mock_episode(service, factor=0.2)
    job_id = ok(service.agent_op(episode, "submit", {"specs": [baseline_spec()], "seeds": [0]}))[
        "jobs"
    ][0]["job_id"]
    run_until(service, lambda: statuses(service, episode) == ["running"])
    ok(service.agent_op(episode, "cancel", {"job_ids": [job_id]}))
    run_until(service, lambda: statuses(service, episode) == ["cancelled"])
    assert stack.backend is not None and stack.backend.cancelled


def test_a_restarted_broker_takes_over_running_jobs(stack: Stack) -> None:
    old = stack.service("old")
    episode = mock_episode(old, factor=0.01)  # about 1 s per baseline run
    ok(old.agent_op(episode, "submit", {"specs": [baseline_spec()], "seeds": [0, 1]}))
    run_until(old, lambda: statuses(old, episode) == ["running", "running"])

    new = stack.service("new")
    assert new.fence.epoch == old.fence.epoch + 1
    assert old.step() is False and old.store.deposed  # the old container stops on its next tick
    refused = old.agent_op(episode, "submit", {"specs": [baseline_spec()], "seeds": [7]})
    assert refused["ok"] is False and refused["status"] == 503  # retryable: the CLI retries
    assert statuses(new, episode) == ["running", "running"]
    run_until(new, lambda: statuses(new, episode) == ["done", "done"])
    jobs = ok(new.agent_op(episode, "jobs", {}))["jobs"]
    assert [j["attempt"] for j in jobs] == [1, 1]  # reattached, not re-run
    assert stack.backend is not None and len(stack.backend.spawned) == 2


def test_a_restart_measures_the_outage_from_the_old_leaders_heartbeat(stack: Stack) -> None:
    """INFRA-3: the export's broker_downtime_s runs from the old broker's last heartbeat, not from
    its last event (which can be long before a crash in a quiet episode)."""
    now = [1_000.0]
    old = stack.service("old", clock=lambda: now[0])
    episode = mock_episode(old)  # the last event: episode created at t=1000
    for t in (1_100.0, 1_105.0, 1_112.0):  # quiet: ticks, heartbeats at 1100 and 1112
        now[0] = t
        assert old.step()
    assert stack.state.get(ALIVE_KEY) == {"epoch": old.fence.epoch, "unix": 1_112.0}
    now[0] = 1_130.0  # the old container died at about 1112; the new one starts at 1130
    new = stack.service("new", clock=lambda: now[0])
    stats = ok(new.admin_op("export", {"episode_id": episode}))["stats"]
    (restart,) = stats["broker_restarts"]
    assert restart["down_s"] == 18.0 and stats["broker_downtime_s"] == 18.0


def test_an_expired_leader_key_cannot_roll_the_epoch_back(stack: Stack) -> None:
    first = stack.service("first")
    episode = mock_episode(first)
    first.stop()
    stack.state.put("leader", None)  # Dict entries expire after 7 idle days
    second = stack.service("second")
    assert second.fence.epoch == first.fence.epoch + 1
    assert ok(second.agent_op(episode, "info", {}))["episode_id"] == episode


def test_export_includes_the_gateway_summary(stack: Stack) -> None:
    service = stack.service()
    episode = mock_episode(service)
    logs = stack.tmp / "gateway"
    logs.mkdir()
    records = [
        {"kind": "llm", "model": "m", "status": 200, "cost_usd": 0.25, "tokens": {"input": 10}},
        {"kind": "nas", "status": 200},
    ]
    (logs / f"{episode}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    gateway = ok(service.admin_op("export", {"episode_id": episode}))["gateway"]
    assert gateway["records"] == 2 and gateway["llm_calls"] == 1 and gateway["nas_calls"] == 1
    assert gateway["cost_usd"] == 0.25 and gateway["tokens"]["input"] == 10


def test_status_reports_spend_of_open_episodes_and_export_peak(stack: Stack) -> None:
    """SEC-9: admin status shows each open episode's running $ / tokens and recent rates from the
    gateway log; the export adds the peak rates; notes are durable admin actions."""
    service = stack.service()
    episode = mock_episode(service)
    logs = stack.tmp / "gateway"
    logs.mkdir()
    now = time.time()
    ts = datetime.fromtimestamp(now - 30, UTC).isoformat(timespec="milliseconds")
    record = {"kind": "llm", "episode": episode, "ts": ts, "latency_s": 1.0, "status": 200}
    record |= {"cost_usd": 0.5, "tokens": {"input": 6000, "output": 600}}
    (logs / f"{episode}.jsonl").write_text(json.dumps(record) + "\n")
    spend = ok(service.admin_op("status", {}))["spend"]
    assert set(spend) == {episode}
    assert spend[episode]["cost_usd"] == 0.5 and spend[episode]["llm_calls"] == 1
    assert spend[episode]["usd_per_hour"] == 3.0 and spend[episode]["tokens_per_min"] == 660.0
    gateway = ok(service.admin_op("export", {"episode_id": episode}))["gateway"]
    assert gateway["peak"]["usd_per_hour"] == 3.0
    commits = len(stack.commits)
    note = {"episode_id": episode, "kind": "spend_alert", "message": "3 $/h"}
    assert ok(service.admin_op("note", note))["noted"] is True
    assert len(stack.commits) > commits  # durable before it answers
    ok(service.admin_op("close_episode", {"episode_id": episode}))
    assert ok(service.admin_op("status", {}))["spend"] == {}


def test_a_deposed_broker_answers_retryable_503_and_drains_once(stack: Stack) -> None:
    """INFRA-5: a deposed container must not answer 500 (not retried by the CLI) forever; it
    answers 503 and asks Modal to replace it (on_deposed: stop fetching inputs)."""
    drained: list[int] = []
    old = stack.service("old", on_deposed=lambda: drained.append(1))
    episode = mock_episode(old)
    stack.service("new")
    assert old.step() is False and old.step() is False
    assert drained == [1]  # once, however often the loop is stepped afterwards
    for envelope in (
        old.agent_op(episode, "info", {}),
        old.agent_op(episode, "submit", {"specs": [baseline_spec()], "seeds": [0]}),
        old.admin_op("status", {}),
        old.admin_op("close_episode", {"episode_id": episode, "reason": "error"}),
    ):
        assert envelope == {"ok": False, "status": 503, "error": "broker is being replaced; retry"}


def test_a_failing_drain_callback_still_deposes(stack: Stack) -> None:
    def broken() -> None:
        raise RuntimeError("not in a Modal container")

    old = stack.service("old", on_deposed=broken)
    stack.service("new")
    assert old.step() is False and old.status.deposed


def test_only_the_deployed_app_may_lead() -> None:
    require_production_app("ap-prod", "ap-prod")
    for running, deployed in (("ap-ephemeral", "ap-prod"), (None, "ap-prod"), ("ap-x", None)):
        with pytest.raises(RuntimeError, match="refuses to start"):
            require_production_app(running, deployed)


def test_task_limits_follow_the_deploy_time_protocol_cap() -> None:
    assert task_limits({}) == DEFAULT_TASKS
    limits = task_limits({V2_CAP_ENV: "5902592", V2_CAP_NAME_ENV: "plain_d128"})
    # mincap deltas must keep pairing against the cap's reference set, not the baseline (QUAL-2)
    assert limits["mincap"] == TaskLimit(5_902_592, inclusive=True, reference="plain_d128")
    assert limits["minparams"] == DEFAULT_TASKS["minparams"]
    for bad in ("0", "-5", "5.9e6"):
        with pytest.raises(ValueError):
            task_limits({V2_CAP_ENV: bad, V2_CAP_NAME_ENV: "plain_d128"})
    with pytest.raises(ValueError, match=V2_CAP_NAME_ENV):
        task_limits({V2_CAP_ENV: "5902592"})


def test_the_broker_enforces_the_protocol_cap_like_scoring(stack: Stack) -> None:
    """QUAL-3: with the d128 cap frozen, the broker's final check and score.py agree at the
    boundary (plain d128 exactly at the cap is eligible; plain d192 is not), and status says so."""
    cap = 5_902_592
    env = {V2_CAP_ENV: str(cap), V2_CAP_NAME_ENV: "plain_d128"}
    config = BrokerConfig(tasks=task_limits(env), job_timeout_s=JOB_TIMEOUT_S)
    service = stack.service(config=config)
    episode = mock_episode(service, task="mincap")
    scorer = cast(Scorer, SimpleNamespace(protocol=SimpleNamespace(cap_params=cap)))
    scorer_eligible = Scorer._eligible  # pyright: ignore[reportPrivateUsage]
    for spec, eligible in ((plain_spec(8, 128, 2, 512), True), (plain_spec(8, 192, 3, 768), False)):
        report = ok(service.agent_op(episode, "validate", {"spec": spec}))
        assert report["param_limit"] == "params <= 5,902,592"
        assert report["final_eligible"] is eligible
        assert scorer_eligible(scorer, "mincap", report["params"]) is eligible
    tasks = ok(service.admin_op("status", {}))["tasks"]
    assert tasks["mincap"] == {"max_params": cap, "inclusive": True, "reference": "plain_d128"}
    assert tasks["minparams"] == {
        "max_params": 27_144_960,
        "inclusive": False,
        "reference": "baseline",
    }


def test_status_reports_the_running_code_and_a_stalled_scheduler(stack: Stack) -> None:
    now = [1_000.0]
    service = stack.service(clock=lambda: now[0])
    described = ok(service.admin_op("status", {}))["service"]
    assert described["code"] == code_hashes() and described["scheduler_stale"] is False
    assert service.step()
    now[0] += 5
    assert ok(service.admin_op("status", {}))["service"]["tick_age_s"] == 5.0
    now[0] += 6  # no tick for 11 s: the loop thread is stuck or dead
    assert ok(service.admin_op("status", {}))["service"]["scheduler_stale"] is True
    assert service.step()
    assert ok(service.admin_op("status", {}))["service"]["scheduler_stale"] is False


def test_state_changes_are_committed_before_the_op_answers(stack: Stack) -> None:
    """INFRA-2: a submit (or new episode) is on the Volume before the caller hears it succeeded;
    reads do not wait for commits, and a failed commit answers a retryable 503."""
    service = stack.service()

    def all_committed() -> bool:
        return service.store.appends == service._committed  # pyright: ignore[reportPrivateUsage]

    episode = mock_episode(service)
    assert stack.commits and all_committed()
    n = len(stack.commits)
    ok(service.agent_op(episode, "info", {}))
    assert len(stack.commits) == n  # read-only: no commit
    ok(service.agent_op(episode, "submit", {"specs": [baseline_spec()], "seeds": [0]}))
    assert len(stack.commits) == n + 1 and all_committed()

    stack.fail_commits = True
    envelope = service.agent_op(episode, "submit", {"specs": [baseline_spec()], "seeds": [1]})
    assert (envelope["ok"], envelope["status"]) == (False, 503)
    stack.fail_commits = False
    retried = ok(service.agent_op(episode, "submit", {"specs": [baseline_spec()], "seeds": [1]}))
    assert retried["jobs"][0]["status"] in ("queued", "dispatched", "running", "done")
    assert all_committed()


def test_a_gateway_restart_shows_in_the_export_the_void_rule_and_the_checker(stack: Stack) -> None:
    """faults-r1 F3: a gateway killed and restarted mid-episode left no trace anywhere. Its start
    record and heartbeat in the state Dict now give the export a restart with its downtime."""
    from nasbench.modal_support.gateway_server import GatewayHeartbeat
    from nasbench.scoring.fairness import EpisodeInputs, Thresholds, check_episode
    from nasbench.scoring.void import infra_summary

    now = [1_000.0]
    service = stack.service(clock=lambda: now[0])
    first = GatewayHeartbeat(stack.state, "gw-1", clock=lambda: now[0], interval_s=3600)
    now[0] = 990.0
    first.record_start()
    first.mark_ready()  # before the episode: not one of its restarts
    now[0] = 1_000.0
    episode = mock_episode(service)  # wall time 3600 s: void limit 180 s
    for t in (1_010.0, 1_020.0, 1_030.0):  # heartbeats; then SIGKILL at about 1035
        now[0] = t
        first.beat()
    first.stop()
    now[0] = 1_090.0
    second = GatewayHeartbeat(stack.state, "gw-2", clock=lambda: now[0], interval_s=3600)
    second.record_start()
    now[0] = 1_094.0
    second.mark_ready()
    second.stop()
    now[0] = 1_200.0
    export = ok(service.admin_op("export", {"episode_id": episode}))
    (restart,) = export["stats"]["gateway_restarts"]
    assert restart["down_s"] == 64.0 and restart["prev_container"] == "gw-1"
    assert export["stats"]["gateway_downtime_s"] == 64.0
    infra = infra_summary(export, [])
    assert infra["gateway_restarts"] == 1 and infra["gateway_downtime_s"] == 64.0
    assert infra["void_reasons"] == []  # 64 s < 180 s
    long = {**export, "stats": {**export["stats"], "gateway_downtime_s": 200.0}}
    assert infra_summary(long, [])["void_reasons"] == [
        "broker down 0 s + gateway down 200 s > 180 s"
    ]
    cell = {"agent": "claude-code", "route": "anthropic", "model": "claude-haiku-5-5"}
    inputs = EpisodeInputs("b", "b-u000-a1", episode, cell | {"effort": "high"}, export, [])
    flags = check_episode(inputs, Thresholds())["flags"]
    assert any(f["code"] == "gateway_restart" and "64 s down" in f["detail"] for f in flags)


def test_a_redeploy_with_overlap_is_a_restart_without_downtime() -> None:
    from nasbench.broker.views import gateway_outages

    starts = [
        {"ts": 100.0, "ready_ts": 104.0, "container": "a", "prev_alive_ts": None},
        {"ts": 500.0, "ready_ts": 520.0, "container": "b", "prev_alive_ts": 530.0},  # overlap
    ]
    out = gateway_outages(starts, 200.0, 1000.0)
    assert out["gateway_downtime_s"] == 0.0 and len(out["gateway_restarts"]) == 1
    assert gateway_outages(starts, 600.0, 1000.0)["gateway_restarts"] == []
