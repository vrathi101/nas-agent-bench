"""Synchronous access to the broker's admin ops (DESIGN section 5, nasbench/broker/README.md).

`connect(target)` returns a client for the deployed Modal broker ("modal"), the broker devserver
(an http(s) URL; its /admin routes accept loopback clients only) or, in tests, an in-process
`Broker`. Every client returns the op's result and raises `AdminError` for a failed op.
Read-only ops are retried on transport errors; `submit` is never retried (the run stores
discover submitted jobs from the broker instead, so a rerun never duplicates them).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from nasbench.broker.core import Broker
from nasbench.modal_support.names import APP_NAME

# The deployed broker of this checkout's app: a dev copy that renames APP_NAME must reach its own
# broker, never production's (faults-r1, 2026-11-14: a hard-coded "nasbench" sent a dev copy's
# exports, scoring and calibration submits to production).
MODAL_APP = APP_NAME
MODAL_CLASS = "Broker"
RETRYABLE_OPS = frozenset({"status", "list", "export", "jobs", "job", "wait"})
HTTP_TIMEOUT_S = 120.0  # above the broker's 55 s long-poll limit


class AdminError(RuntimeError):
    def __init__(self, op: str, status: int, message: str) -> None:
        super().__init__(f"admin {op} failed ({status}): {message}")
        self.op = op
        self.status = status


class TransientError(RuntimeError):
    """A transport-level failure; the op may not have reached the broker."""


class AdminClient(Protocol):
    def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]: ...


def unwrap(op: str, envelope: dict[str, Any]) -> dict[str, Any]:
    """The broker's {ok, result} | {ok: false, status, error} envelope -> result or AdminError."""
    if envelope.get("ok"):
        return dict(envelope["result"])
    raise AdminError(op, int(envelope.get("status", 500)), str(envelope.get("error")))


class InProcessAdmin:
    """Admin ops of a Broker object in this process (tests and offline dry runs)."""

    def __init__(self, broker: Broker) -> None:
        self.broker = broker

    def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        return unwrap(op, self.broker.admin_op(op, payload))


class HttpAdmin:
    """The broker devserver: POST {base_url}/admin/<op>."""

    def __init__(self, base_url: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=HTTP_TIMEOUT_S, transport=transport
        )

    def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.post(f"/admin/{op}", json=payload)
        except httpx.TransportError as exc:
            raise TransientError(f"admin {op}: {exc}") from exc
        if response.status_code in (502, 503, 504):
            raise TransientError(f"admin {op}: HTTP {response.status_code}")
        body = response.json()
        if response.status_code >= 400:
            message = body.get("error") if isinstance(body, dict) else response.text[:300]
            raise AdminError(op, response.status_code, str(message))
        return dict(body)


class ModalAdmin:
    """The deployed broker: `Broker().admin_op.remote(op, payload)` on this checkout's Modal app
    (`names.APP_NAME`, "nasbench" in production)."""

    def __init__(self, app_name: str = MODAL_APP, class_name: str = MODAL_CLASS) -> None:
        import modal

        self._broker = modal.Cls.from_name(app_name, class_name)()
        self._transient = (
            modal.exception.ConnectionError,
            modal.exception.InternalFailure,
            modal.exception.ServiceError,
            modal.exception.TimeoutError,
        )

    def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            envelope = self._broker.admin_op.remote(op, payload)
        except self._transient as exc:
            raise TransientError(f"admin {op}: {exc}") from exc
        if not envelope.get("ok") and envelope.get("status") == 503:
            # a broker being replaced, or a state commit that failed: retry (read-only ops)
            raise TransientError(f"admin {op}: 503 {envelope.get('error')}")
        return unwrap(op, envelope)


class Retrying:
    """Retries read-only ops after TransientError (exponential backoff)."""

    def __init__(self, inner: AdminClient, attempts: int = 5, backoff_s: float = 2.0) -> None:
        self.inner = inner
        self.attempts = attempts
        self.backoff_s = backoff_s

    def call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.attempts):
            try:
                return self.inner.call(op, payload)
            except TransientError:
                if op not in RETRYABLE_OPS or attempt == self.attempts - 1:
                    raise
                time.sleep(self.backoff_s * 2**attempt)
        raise AssertionError("unreachable")


def admin_slots_ready(
    admin: AdminClient, slots: int | None, log: Callable[[str], None] = print
) -> bool:
    """Reserve `slots` GPUs for admin jobs if given; False (with a message) if none are
    reserved, since admin jobs would then queue forever."""
    if slots is not None:
        capacity = admin.call("status", {})["capacity"]
        admin.call("set_capacity", {"gpus": capacity, "admin_slots": slots})
        log(f"admin slots set to {slots} (capacity {capacity})")
    if int(admin.call("status", {})["admin_slots"]) > 0:
        return True
    log("the broker reserves 0 admin slots, so admin runs would never start: pass --admin-slots N")
    return False


def restore_admin_slots(admin: AdminClient, slots: int, log: Callable[[str], None] = print) -> None:
    """Set the admin reservation back to `slots` (normally 0) at the deployed capacity, so a
    scoring command leaves the GPU pool as it found it (fairness-r9 FR9-1: score.py reserved
    slots and never released them, which shrank the next GPU batch's episodes at once)."""
    try:
        capacity = admin.call("status", {})["capacity"]
        admin.call("set_capacity", {"gpus": capacity, "admin_slots": slots})
    except Exception as exc:  # the command's result stands; say what to run instead
        log(f"could not set admin slots back to {slots} ({type(exc).__name__}: {exc}); run "
            f"set_capacity {{gpus: <capacity>, admin_slots: {slots}}} by hand")  # fmt: skip
        return
    log(f"admin slots set back to {slots} (capacity {capacity})")


def connect(target: str) -> AdminClient:
    """`"modal"` (deployed app) or the devserver's base URL."""
    if target == "modal":
        return Retrying(ModalAdmin())
    if target.startswith(("http://", "https://")):
        return Retrying(HttpAdmin(target))
    raise ValueError(f"unknown admin target {target!r}: use 'modal' or an http(s) URL")
