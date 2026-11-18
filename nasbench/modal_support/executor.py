"""ModalExecutor: the broker's Executor protocol over gpu_job / mock_job FunctionCalls.

- `dispatch(payload)` routes the job (gpu or mock, by episode) and spawns it. The handle is
  "<FunctionCall id>|<job id>|<attempt>", a plain string that survives broker restarts.
- `poll(handle)` asks the FunctionCall first. A finished call yields its RunResult (with
  in-container start and end times); a call that ended without a result (cancelled, timed out at
  the Modal level, container lost) is `gone`. Unfinished calls are `running` once the job's live
  record in the progress KV has a start time, otherwise `pending`.
- A finished call whose `container.infra_error` is set is reported as `gone` (a retryable
  infrastructure loss, never charged), not as the spec's result.
- A call that Modal's timeout ended (FunctionTimeoutError) after its attempt passed the 23.5-h
  backstop (the job's watchdog marked it, or it started that long ago) is `finished` with the
  charged `timeout` RunResult built from its progress record (`jobs.backstop_result`; faults-r9
  FR9-1, security-r9 SEC-R9-1: it was `gone`, retried up to 6 times per scoring seed and never
  charged). A FunctionTimeoutError of an attempt that never started, or ended well before the
  backstop, stays `gone`.
- `cancel(handle)` cancels the call and terminates its container.

Transient Modal API errors (connection and service errors, RPC timeouts) propagate from poll: the
broker logs them and polls again next tick. They must never look like a lost run, which would
requeue a job that is still running. `InternalFailure` is not one of them: Modal raises it for a
stored INTERNAL_FAILURE result (a container killed outright, e.g. SIGKILL or the kernel OOM
killer), and every later get raises it again, so the run is reported as gone.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import modal
import modal.exception

from nasbench.broker.executor import Poll
from nasbench.modal_support.jobs import backstop_result
from nasbench.modal_support.names import JobKind, progress_key

TIMED_OUT = "FunctionTimeoutError"  # `_describe` of Modal's timeout

# payload -> (job function, extra payload fields)
Route = Callable[[dict[str, Any]], tuple[JobKind, dict[str, Any]]]


@dataclass(frozen=True)
class CallOutcome:
    """What a FunctionCall says about itself."""

    state: Literal["pending", "finished", "failed"]
    value: Any = None  # the return value when finished
    error: str | None = None  # why it ended without one when failed


class CallBackend(Protocol):
    def spawn(self, kind: JobKind, payload: dict[str, Any]) -> str: ...

    def outcome(self, call_id: str) -> CallOutcome: ...

    def cancel(self, call_id: str) -> None: ...


class ProgressKV(Protocol):
    def get(self, key: str, default: Any = None, /) -> Any: ...


@dataclass(frozen=True)
class Handle:
    call_id: str
    job_id: str
    attempt: int

    def encode(self) -> str:
        return f"{self.call_id}|{self.job_id}|{self.attempt}"

    @classmethod
    def decode(cls, handle: str) -> Handle:
        call_id, job_id, attempt = handle.split("|")
        return cls(call_id, job_id, int(attempt))


class ModalExecutor:
    def __init__(
        self,
        backend: CallBackend,
        progress: ProgressKV,
        route: Route,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._backend = backend
        self._progress = progress
        self._route = route
        self._clock = clock

    def dispatch(self, payload: dict[str, Any]) -> str:
        kind, extra = self._route(payload)
        call_id = self._backend.spawn(kind, {**payload, **extra})
        return Handle(call_id, payload["job_id"], int(payload["attempt"])).encode()

    def poll(self, handle: str) -> Poll:
        h = Handle.decode(handle)
        outcome = self._backend.outcome(h.call_id)
        if outcome.state == "finished":
            return _finished(outcome.value)
        record = self._progress.get(progress_key(h.job_id, h.attempt))
        started = record.get("started_unix") if isinstance(record, dict) else None
        if outcome.state == "failed":
            timed_out = (outcome.error or "").startswith(TIMED_OUT)
            result = (
                backstop_result(record, self._clock())
                if timed_out and isinstance(record, dict)
                else None
            )
            if result is not None:  # the charged 23.5-h backstop, not an infra loss
                container = result["container"]
                return Poll(
                    "finished",
                    started_unix=container["started_unix"],
                    ended_unix=container["ended_unix"],
                    curve=list(result["curve"]),
                    result=result,
                )
            return Poll("gone", started_unix=started, error=outcome.error)
        if started is None:
            return Poll("pending")
        curve = record.get("curve") if isinstance(record, dict) else None
        return Poll("running", started_unix=started, curve=list(curve or []))

    def cancel(self, handle: str) -> None:
        self._backend.cancel(Handle.decode(handle).call_id)


def _finished(value: Any) -> Poll:
    if not isinstance(value, dict) or not isinstance(value.get("status"), str):
        return Poll("gone", error="the job returned a malformed result")
    result: dict[str, Any] = value
    container = result.get("container")
    container = container if isinstance(container, dict) else {}
    started, ended = container.get("started_unix"), container.get("ended_unix")
    if container.get("infra_error"):
        return Poll("gone", started_unix=started, error=str(container["infra_error"]))
    curve = result.get("curve")
    return Poll(
        "finished",
        started_unix=started,
        ended_unix=ended,
        curve=list(curve) if isinstance(curve, list) else [],
        result=result,
    )


# Client-side API trouble: the call's fate is unknown, so the poll must be retried. (Modal's
# FunctionTimeoutError and OutputExpiredError subclass its TimeoutError but are real outcomes.)
# InternalFailure is deliberately absent: Modal raises it only for a stored INTERNAL_FAILURE result
# ("Server has lost track of input" after the container was SIGKILLed or OOM-killed, measured
# live), and every later get raises it again. Retrying it would keep the job running forever.
_TRANSIENT = (
    modal.exception.ConnectionError,
    modal.exception.ServiceError,
)
_ENDED = (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError)


class ModalCallBackend:
    """CallBackend over deployed Modal Functions (gpu_job / mock_job)."""

    def __init__(self, functions: Mapping[JobKind, modal.Function[..., Any, Any]]) -> None:
        self._functions = dict(functions)

    def spawn(self, kind: JobKind, payload: dict[str, Any]) -> str:
        return self._functions[kind].spawn(payload).object_id

    def outcome(self, call_id: str) -> CallOutcome:
        call = modal.FunctionCall.from_id(call_id)
        try:
            value = call.get(timeout=0)
        except TimeoutError:  # the builtin: not finished yet
            return CallOutcome("pending")
        except _ENDED as exc:
            return CallOutcome("failed", error=_describe(exc))
        except _TRANSIENT + (modal.exception.TimeoutError,):
            raise
        except (Exception, modal.exception.InputCancellation) as exc:
            return CallOutcome("failed", error=_describe(exc))
        return CallOutcome("finished", value=value)

    def cancel(self, call_id: str) -> None:
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]
