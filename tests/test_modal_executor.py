"""ModalExecutor: handles, poll mapping, routing, cancel; ModalCallBackend's exception mapping."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import modal
import modal.exception
import pytest

from nasbench.broker.store import MemoryKV
from nasbench.modal_support.executor import (
    CallOutcome,
    Handle,
    ModalCallBackend,
    ModalExecutor,
)
from nasbench.modal_support.names import JobKind, progress_key


class ScriptedBackend:
    """Outcomes set by the test."""

    def __init__(self) -> None:
        self.outcomes: dict[str, CallOutcome] = {}
        self.spawned: list[tuple[JobKind, dict[str, Any]]] = []
        self.cancelled: list[str] = []

    def spawn(self, kind: JobKind, payload: dict[str, Any]) -> str:
        self.spawned.append((kind, payload))
        call_id = f"fc-{len(self.spawned)}"
        self.outcomes[call_id] = CallOutcome("pending")
        return call_id

    def outcome(self, call_id: str) -> CallOutcome:
        return self.outcomes[call_id]

    def cancel(self, call_id: str) -> None:
        self.cancelled.append(call_id)


def _route(payload: dict[str, Any]) -> tuple[JobKind, dict[str, Any]]:
    if payload["episode_id"] == "ep-mock":
        return "mock", {"mock_factor": 0.5}
    return "gpu", {}


def _payload(episode_id: str = "ep-1", attempt: int = 1) -> dict[str, Any]:
    return {"job_id": "j-abc", "attempt": attempt, "episode_id": episode_id, "dispatch_token": "t"}


def _setup() -> tuple[ModalExecutor, ScriptedBackend, MemoryKV]:
    backend, progress = ScriptedBackend(), MemoryKV()
    return ModalExecutor(backend, progress, _route), backend, progress


def test_dispatch_routes_and_encodes_a_restart_safe_handle() -> None:
    executor, backend, _ = _setup()
    handle = executor.dispatch(_payload("ep-mock", attempt=2))
    assert handle == "fc-1|j-abc|2" and Handle.decode(handle) == Handle("fc-1", "j-abc", 2)
    kind, sent = backend.spawned[0]
    assert kind == "mock" and sent["mock_factor"] == 0.5 and sent["job_id"] == "j-abc"
    executor.dispatch(_payload())
    assert backend.spawned[1][0] == "gpu" and "mock_factor" not in backend.spawned[1][1]


def test_poll_follows_a_run_from_pending_to_finished() -> None:
    executor, backend, progress = _setup()
    handle = executor.dispatch(_payload())
    assert executor.poll(handle).state == "pending"
    curve = [{"step": 0, "dev_ce": 10.4}]
    progress.put(progress_key("j-abc", 1), {"started_unix": 100.0, "curve": curve})
    running = executor.poll(handle)
    assert (running.state, running.started_unix, running.curve) == ("running", 100.0, curve)
    result = {
        "status": "done",
        "curve": curve,
        "container": {"started_unix": 100.0, "ended_unix": 250.0, "infra_error": None},
    }
    backend.outcomes["fc-1"] = CallOutcome("finished", value=result)
    finished = executor.poll(handle)
    assert finished.state == "finished" and finished.result == result
    assert (finished.started_unix, finished.ended_unix) == (100.0, 250.0)


def test_progress_of_another_attempt_is_ignored() -> None:
    executor, _, progress = _setup()
    handle = executor.dispatch(_payload(attempt=2))
    progress.put(progress_key("j-abc", 1), {"started_unix": 1.0, "curve": []})
    assert executor.poll(handle).state == "pending"


def test_infra_errors_and_lost_calls_are_gone() -> None:
    executor, backend, progress = _setup()
    handle = executor.dispatch(_payload())
    container = {"started_unix": 5.0, "ended_unix": 6.0, "infra_error": "stale dispatch token"}
    backend.outcomes["fc-1"] = CallOutcome("finished", {"status": "failed", "container": container})
    gone = executor.poll(handle)
    assert (gone.state, gone.error, gone.started_unix) == ("gone", "stale dispatch token", 5.0)

    progress.put(progress_key("j-abc", 1), {"started_unix": 7.0, "curve": []})
    backend.outcomes["fc-1"] = CallOutcome("failed", error="InputCancellation: cancelled")
    lost = executor.poll(handle)
    assert (lost.state, lost.started_unix, lost.error) == (
        "gone",
        7.0,
        "InputCancellation: cancelled",
    )

    backend.outcomes["fc-1"] = CallOutcome("finished", value=["not", "a", "result"])
    assert executor.poll(handle).state == "gone"


def test_cancel_targets_the_call() -> None:
    executor, backend, _ = _setup()
    executor.cancel(executor.dispatch(_payload()))
    assert backend.cancelled == ["fc-1"]


class FakeCall:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.cancel_args: list[bool] = []

    def get(self, timeout: float | None = None) -> Any:
        assert timeout == 0
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def cancel(self, terminate_containers: bool = False) -> None:
        self.cancel_args.append(terminate_containers)


def _from_id(call: FakeCall) -> Callable[[str], FakeCall]:
    return lambda call_id: call


@pytest.mark.parametrize(
    ("raised", "state"),
    [
        (TimeoutError(), "pending"),
        (modal.exception.FunctionTimeoutError("limit"), "failed"),
        (modal.exception.OutputExpiredError("old"), "failed"),
        (modal.exception.InputCancellation("cancelled"), "failed"),
        (modal.exception.RemoteError("crashed"), "failed"),
        (ValueError("user code"), "failed"),
        # A container killed outright (SIGKILL, OOM): every get raises this, so the run is lost.
        (modal.exception.InternalFailure("Server has lost track of input"), "failed"),
    ],
)
def test_call_backend_maps_call_outcomes(
    monkeypatch: pytest.MonkeyPatch, raised: BaseException, state: str
) -> None:
    monkeypatch.setattr(modal.FunctionCall, "from_id", _from_id(FakeCall(raised)))
    outcome = ModalCallBackend({}).outcome("fc-1")
    assert outcome.state == state
    if state == "failed":
        assert outcome.error and type(raised).__name__ in outcome.error


@pytest.mark.parametrize(
    "raised",
    [
        modal.exception.ConnectionError("api down"),
        modal.exception.ServiceError("api"),
        modal.exception.TimeoutError("rpc"),
    ],
)
def test_transient_api_errors_propagate(monkeypatch: pytest.MonkeyPatch, raised: Exception) -> None:
    monkeypatch.setattr(modal.FunctionCall, "from_id", _from_id(FakeCall(raised)))
    with pytest.raises(type(raised)):
        ModalCallBackend({}).outcome("fc-1")


def test_call_backend_returns_values_and_terminates_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = FakeCall({"status": "done"})
    monkeypatch.setattr(modal.FunctionCall, "from_id", _from_id(call))
    backend = ModalCallBackend({})
    assert backend.outcome("fc-1") == CallOutcome("finished", value={"status": "done"})
    backend.cancel("fc-1")
    assert call.cancel_args == [True]


def test_a_killed_container_is_a_lost_run_not_a_transient_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INFRA-1: a SIGKILLed / OOM-killed job makes every FunctionCall.get raise InternalFailure.
    The poll must report the run gone (the broker retries once, then infra_failed), never raise
    (which the broker would retry forever, holding the slot and charging GPU time)."""
    lost = FakeCall(modal.exception.InternalFailure("Server has lost track of input"))
    monkeypatch.setattr(modal.FunctionCall, "from_id", _from_id(lost))
    progress = MemoryKV()
    progress.put(progress_key("j-abc", 1), {"started_unix": 7.0, "curve": []})
    executor = ModalExecutor(ModalCallBackend({}), progress, _route)
    for _ in range(3):  # stays gone on every later poll
        poll = executor.poll(Handle("fc-1", "j-abc", 1).encode())
        assert (poll.state, poll.started_unix) == ("gone", 7.0)
        assert poll.error == "InternalFailure: Server has lost track of input"
