"""SEC-9 spend monitoring without caps: running totals and windowed rates from the gateway log
(`nasbench.gateway.spend`), the broker's admin `note` op and status `spend`, and the alerts of
scripts/watch.py (`nasbench.agents.watch`)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents.watch import Delivery, NoSpendError, SpendWatch, Thresholds, poll_once
from nasbench.broker.core import Broker
from nasbench.broker.executor import FakeExecutor
from nasbench.gateway.spend import (
    SpendMonitor,
    SpendTracker,
    export_summary,
    peak_rates,
    read_records,
)
from nasbench.scoring.admin import AdminError, InProcessAdmin
from nasbench.task.spec import validate

T0 = 1_800_000_000.0  # a fixed "now" for the log timestamps


def llm(end: float, cost: float, tokens_in: int, tokens_out: int, **extra: Any) -> dict[str, Any]:
    """A gateway LLM call record that ends at `end` (ts = start, latency 2 s)."""
    start = datetime.fromtimestamp(end - 2.0, UTC).isoformat(timespec="milliseconds")
    return {
        "ts": start,
        "episode": "ep-1",
        "kind": "llm",
        "status": 200,
        "latency_s": 2.0,
        "cost_usd": cost,
        "tokens": {"input": tokens_in, "cached_read": 0, "output": tokens_out},
        **extra,
    }


def write(path: Path, records: list[dict[str, Any]], tail: str = "") -> None:
    with path.open("a") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in records) + tail)


# --- gateway side: running totals ---------------------------------------------------------------


async def test_tracker_totals_and_restart_seed() -> None:
    tracker = SpendTracker()
    assert await tracker.observe({"kind": "nas", "episode": "ep-1"}) is None
    assert await tracker.observe({"kind": "llm", "episode": None}) is None
    first = await tracker.observe(llm(T0, 0.5, 1000, 10))
    second = await tracker.observe(llm(T0 + 1, 0.25, 500, 5))
    assert first is not None and first["llm_calls"] == 1 and first["cost_usd"] == 0.5
    assert second is not None and second["llm_calls"] == 2 and second["cost_usd"] == 0.75
    assert second["tokens"]["input"] == 1500 and second["tokens"]["output"] == 15

    calls: list[str] = []

    def history(episode: str) -> list[dict[str, Any]]:
        calls.append(episode)
        return [llm(T0, 0.5, 1000, 10), {"kind": "nas", "episode": "ep-1"}]

    restarted = SpendTracker(history)
    running = await restarted.observe(llm(T0 + 5, 0.25, 500, 5))
    await restarted.observe(llm(T0 + 6, 0.25, 500, 5))
    assert running is not None and running["llm_calls"] == 2 and running["cost_usd"] == 0.75
    assert calls == ["ep-1"]  # seeded once per episode
    assert restarted.totals("ep-1") == {**running, "llm_calls": 3, "cost_usd": 1.0} | {
        "tokens": {**running["tokens"], "input": 2000, "output": 20}
    }


# --- reader side: incremental totals and rates ---------------------------------------------------


def test_monitor_rates_over_the_last_window(tmp_path: Path) -> None:
    monitor = SpendMonitor(tmp_path, window_s=600)
    assert monitor.view("ep-1", T0)["llm_calls"] == 0  # no log yet
    path = tmp_path / "ep-1.jsonl"
    # an old expensive call (outside the window) and two recent ones
    write(path, [llm(T0 - 3000, 9.0, 10_000, 100), llm(T0 - 300, 1.0, 600_000, 6_000)])
    write(path, [{"kind": "nas", "episode": "ep-1", "ts": "x"}, llm(T0 - 60, 0.5, 300_000, 3_000)])
    view = monitor.view("ep-1", T0)
    assert view["llm_calls"] == 3 and view["cost_usd"] == 10.5
    assert view["usd_per_hour"] == pytest.approx(1.5 * 6)  # $1.50 in 10 min
    assert view["tokens_per_min"] == pytest.approx((909_000) / 10)
    assert view["output_tokens_per_min"] == pytest.approx(900.0)
    assert view["calls_per_min"] == pytest.approx(0.2)
    assert view["usd_per_hour_avg"] == pytest.approx(10.5 * 3600 / 3000)
    assert view["last_call_utc"] is not None and view["window_s"] == 600
    # later: the recent calls age out of the window, the totals stay
    later = monitor.view("ep-1", T0 + 1200)
    assert later["usd_per_hour"] == 0 and later["llm_calls"] == 3


def test_monitor_reads_incrementally_and_waits_for_whole_lines(tmp_path: Path) -> None:
    monitor = SpendMonitor(tmp_path)
    path = tmp_path / "ep-1.jsonl"
    partial = json.dumps(llm(T0 - 5, 2.0, 10, 1))
    write(path, [llm(T0 - 10, 1.0, 10, 1)], tail=partial[:20])
    assert monitor.view("ep-1", T0)["llm_calls"] == 1  # the half-written line is not read
    with path.open("a") as handle:
        handle.write(partial[20:] + "\n")
    assert monitor.view("ep-1", T0)["cost_usd"] == 3.0
    path.write_text(json.dumps(llm(T0 - 1, 0.5, 10, 1)) + "\n")  # replaced by a shorter file
    assert monitor.view("ep-1", T0)["cost_usd"] == 0.5


def test_peak_rates_and_export_summary(tmp_path: Path) -> None:
    records = [
        llm(T0, 1.0, 100_000, 1_000),
        llm(T0 + 100, 1.0, 100_000, 1_000),  # $2 within 10 min: 12 $/h
        llm(T0 + 2000, 0.5, 1_000, 10),
        {"kind": "nas", "episode": "ep-1"},
    ]
    peak = peak_rates(records, window_s=600)
    assert peak["usd_per_hour"] == pytest.approx(12.0)
    assert peak["tokens_per_min"] == pytest.approx(202_000 / 10)
    assert peak["peak_usd_window_end_utc"] is not None
    assert peak_rates([])["usd_per_hour"] == 0.0
    write(tmp_path / "ep-1.jsonl", records)
    summary = export_summary(read_records(tmp_path, "ep-1"))
    assert summary["records"] == 4 and summary["llm_calls"] == 3 and summary["nas_calls"] == 1
    assert summary["cost_usd"] == 2.5 and summary["peak"]["usd_per_hour"] == pytest.approx(12.0)


# --- broker: admin note (the episode's record of an alert) ---------------------------------------


def broker_with_episode() -> tuple[Broker, str]:
    broker = Broker(validate=validate, executor=FakeExecutor())
    envelope = broker.admin_op(
        "create_episode",
        {
            "task": "minparams",
            "wallclock_sec": 3600,
            "slots": 1,
            "model": "claude-haiku-5-5",
            "route": "anthropic",
            "effort": "high",
            "idempotency_key": "watch-test",
        },
    )
    assert envelope["ok"], envelope
    return broker, envelope["result"]["episode_id"]


def test_note_is_recorded_in_the_export() -> None:
    broker, episode = broker_with_episode()
    payload = {"episode_id": episode, "kind": "spend_alert", "message": "hot", "data": {"x": 1}}
    assert broker.admin_op("note", payload)["ok"]
    export = broker.admin_op("export", {"episode_id": episode})["result"]
    (note,) = [a for a in export["admin_actions"] if a["op"] == "note"]
    assert note["episode_id"] == episode
    assert note["summary"] == {"episode_id": episode, "kind": "spend_alert", "message": "hot"} | {
        "data": {"x": 1}
    }
    assert broker.admin_op("note", {**payload, "episode_id": "ep-000000000000"})["status"] == 404
    assert broker.admin_op("note", {**payload, "episode_id": "admin"})["status"] == 400
    assert broker.admin_op("note", {**payload, "kind": "Bad Kind"})["status"] == 400
    big = {**payload, "data": {"x": "y" * 5000}}
    assert broker.admin_op("note", big)["status"] == 400
    # an agent key cannot reach it
    assert broker.agent_op(episode, "note", payload)["status"] == 404


# --- watcher -------------------------------------------------------------------------------------


def status_with(spend: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {"open_episodes": sorted(spend), "spend": spend}


def view(usd_per_hour: float, tokens_per_min: float) -> dict[str, Any]:
    return {
        "llm_calls": 40,
        "cost_usd": 3.2,
        "tokens": {"input": 1, "output": 1},
        "window_s": 600.0,
        "usd_per_hour": usd_per_hour,
        "tokens_per_min": tokens_per_min,
    }


def test_watch_alerts_repeats_and_clears() -> None:
    watch = SpendWatch(Thresholds(usd_per_hour=10, tokens_per_min=1e6, repeat_s=1800))
    assert watch.check(status_with({"ep-a": view(5, 1e5)}), T0) == []
    events = watch.check(status_with({"ep-a": view(12, 2e6), "ep-b": view(1, 1)}), T0 + 60)
    assert [(e.kind, e.episode_id, e.metric) for e in events] == [
        ("spend_alert", "ep-a", "usd_per_hour"),
        ("spend_alert", "ep-a", "tokens_per_min"),
    ]
    assert "12 $/h over the last 10 min, above the alert threshold 10 $/h" in events[0].message()
    assert watch.check(status_with({"ep-a": view(12, 2e6)}), T0 + 120) == []  # no repeat yet
    again = watch.check(status_with({"ep-a": view(12, 5e5)}), T0 + 60 + 1800)
    assert [(e.kind, e.metric) for e in again] == [
        ("spend_alert", "usd_per_hour"),
        ("spend_cleared", "tokens_per_min"),
    ]
    assert watch.check(status_with({}), T0 + 4000) == []  # closed: state dropped
    with pytest.raises(NoSpendError):
        watch.check({"open_episodes": []}, T0)


def test_watch_notes_the_episode_and_logs_locally(tmp_path: Path) -> None:
    broker, episode = broker_with_episode()

    class Admin(InProcessAdmin):
        def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().call(op, payload)
            if op == "status":  # what the deployed service adds from the gateway log
                result["spend"] = {episode: view(40, 10)}
            return result

    admin = Admin(broker)
    out: list[str] = []
    log = tmp_path / "alerts.jsonl"
    delivery = Delivery(admin, log, out=out.append)
    _, events = poll_once(admin, SpendWatch(Thresholds(usd_per_hour=25)), delivery, now=time.time())
    assert [e.metric for e in events] == ["usd_per_hour"]
    assert out and "ALERT" in out[0] and episode in out[0]
    (record,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert record["noted"] is True and record["kind"] == "spend_alert"
    assert record["data"]["value"] == 40 and record["data"]["threshold"] == 25
    actions = broker.admin_op("export", {"episode_id": episode})["result"]["admin_actions"]
    assert [a["summary"]["kind"] for a in actions if a["op"] == "note"] == ["spend_alert"]


def test_watch_without_note_op_still_prints_and_logs(tmp_path: Path) -> None:
    """Before the next deploy the broker has no `note` op: alerts still go out, once warned."""

    class OldBroker:
        def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
            raise AdminError(op, 404, "unknown admin op 'note'")

    out: list[str] = []
    delivery = Delivery(OldBroker(), tmp_path / "a.jsonl", out=out.append)
    watch = SpendWatch(Thresholds(usd_per_hour=1, repeat_s=0))
    for event in watch.check(status_with({"ep-a": view(5, 1)}), T0) * 2:
        assert delivery.send(event, T0) is False
    assert sum("no `note` op" in line for line in out) == 1
    assert len((tmp_path / "a.jsonl").read_text().splitlines()) == 2


def test_watch_alerts_on_answered_calls_without_a_usage() -> None:
    """security-r5 SEC-R5-1: calls without a usage (estimated or $0) never moved the spend rates,
    so no alert could fire; each growth of the episode's `usage_unknown_calls` now alerts."""
    watch = SpendWatch(Thresholds(usd_per_hour=1e9, tokens_per_min=1e12))
    view = {"usd_per_hour": 0.1, "tokens_per_min": 10, "cost_usd": 0.1, "llm_calls": 5}
    assert watch.check(status_with({"ep-1": view | {"usage_unknown_calls": 0}}), 0) == []
    (event,) = watch.check(status_with({"ep-1": view | {"usage_unknown_calls": 2}}), 10)
    assert event.kind == "spend_alert" and event.metric == "usage_unknown_calls"
    assert "2 answered model calls without a usage" in event.message()
    assert watch.check(status_with({"ep-1": view | {"usage_unknown_calls": 2}}), 20) == []
    (again,) = watch.check(status_with({"ep-1": view | {"usage_unknown_calls": 3}}), 30)
    assert again.value == 3 and again.threshold == 2


def test_tracker_counts_answered_calls_without_a_usage() -> None:
    from nasbench.gateway.spend import Totals

    totals = Totals()
    base = {"kind": "llm", "episode": "ep-1", "status": 200, "path": "/openai/v1/responses"}
    totals.add(base | {"tokens": {"input": 10, "output": 1}})
    totals.add(base | {"tokens": None, "path": "/openai/v1/responses/compact"})
    totals.add(base | {"tokens": None, "path": "/anthropic/v1/messages/count_tokens"})
    totals.add(base | {"tokens": {"input": 900, "output": 0}, "usage_missing": True})
    totals.add(base | {"tokens": {"input": 0, "output": 0}})  # OpenRouter's all-zero: unbilled
    totals.add(base | {"tokens": None, "error": "Provider returned error"})  # a failure
    assert totals.to_json()["usage_unknown_calls"] == 2


def test_watch_alerts_on_calls_that_used_a_server_tool() -> None:
    """security-r6 SEC-R6-1: each rise of an episode's `server_tool_calls` alerts."""
    from nasbench.gateway.spend import Totals

    totals = Totals()
    base = {"kind": "llm", "episode": "ep-1", "status": 200, "path": "/anthropic/v1/messages"}
    totals.add(base | {"tokens": {"input": 10, "output": 1}})
    totals.add(base | {"tokens": {"input": 10, "output": 1}, "server_tools": {"requests": 1}})
    totals.add(base | {"tokens": {"input": 10, "output": 1}, "server_tools": {"blocks": 0}})
    assert totals.to_json()["server_tool_calls"] == 1
    watch = SpendWatch(Thresholds(usd_per_hour=1e9, tokens_per_min=1e12))
    view = {"usd_per_hour": 0.1, "tokens_per_min": 10, "cost_usd": 0.1, "llm_calls": 5}
    assert watch.check(status_with({"ep-1": view | {"server_tool_calls": 0}}), 0) == []
    (event,) = watch.check(status_with({"ep-1": view | {"server_tool_calls": 1}}), 10)
    assert event.metric == "server_tool_calls" and "server-side tool" in event.message()
    assert watch.check(status_with({"ep-1": view | {"server_tool_calls": 1}}), 20) == []
