"""ThreadBackend: a CallBackend that runs job functions on local threads instead of Modal.

It gives the deployed stack's exact job path (run_job, progress records, dispatch tokens,
ModalExecutor polling) without Modal, for tests and local soak runs. A cancelled call reports
`failed` at once, like `FunctionCall.cancel(terminate_containers=True)`; its thread is left to
finish in the background (threads cannot be killed), with its result discarded.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Mapping
from typing import Any

from nasbench.modal_support.executor import CallOutcome
from nasbench.modal_support.jobs import KV, JobBody, run_job
from nasbench.modal_support.names import JobKind


class ThreadBackend:
    def __init__(
        self,
        bodies: Mapping[JobKind, JobBody],
        *,
        progress: KV,
        tokens: KV,
    ) -> None:
        self.bodies = dict(bodies)
        self.progress = progress
        self.tokens = tokens
        self.spawned: list[tuple[str, JobKind, dict[str, Any]]] = []
        self.cancelled: set[str] = set()
        self._results: dict[str, dict[str, Any]] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def spawn(self, kind: JobKind, payload: dict[str, Any]) -> str:
        call_id = f"fc-test{next(self._ids)}"
        thread = threading.Thread(target=self._run, args=(call_id, kind, payload), daemon=True)
        with self._lock:
            self.spawned.append((call_id, kind, payload))
            self._threads[call_id] = thread
        thread.start()
        return call_id

    def outcome(self, call_id: str) -> CallOutcome:
        with self._lock:
            if call_id in self.cancelled:
                return CallOutcome("failed", error="InputCancellation: cancelled")
            if call_id in self._results:
                return CallOutcome("finished", value=self._results[call_id])
            if call_id not in self._threads:
                return CallOutcome("failed", error="NotFoundError: unknown call")
        return CallOutcome("pending")

    def cancel(self, call_id: str) -> None:
        with self._lock:
            self.cancelled.add(call_id)

    def join(self, timeout_s: float = 30.0) -> None:
        for thread in list(self._threads.values()):
            thread.join(timeout_s)

    def _run(self, call_id: str, kind: JobKind, payload: dict[str, Any]) -> None:
        result = run_job(
            payload,
            self.bodies[kind],
            kind=kind,
            progress=self.progress,
            tokens=self.tokens,
            labels={"call_id": call_id},
        )
        with self._lock:
            self._results[call_id] = result
