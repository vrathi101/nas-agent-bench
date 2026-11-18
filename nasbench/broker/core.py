"""The broker state machine (DESIGN section 5), independent of Modal.

Thread model: agent and admin ops may run concurrently on many threads; all state sits behind one
lock (`wait` blocks on a condition variable over it). `tick()` is called periodically from ONE
scheduler thread (see `start_scheduler`). Executor calls, fence checks and KV writes happen
outside the lock.

RPC surface: `agent_op(episode_id, op, payload)` and `admin_op(op, payload)` return an envelope
{"ok": true, "result": {...}} or {"ok": false, "status": <http code>, "error": "<short message>"}.
The episode id of an agent op comes from the caller's key (gateway / devserver), never from the
payload. The handlers live in agent_ops.py / admin_ops.py, the scheduler in scheduler.py.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from nasbench.broker.admin_ops import AdminOpsMixin
from nasbench.broker.agent_ops import AgentOpsMixin
from nasbench.broker.base import (
    DEFAULT_TASKS,
    BrokerConfig,
    TaskLimit,
    Validator,
    tasks_from_protocol,
)
from nasbench.broker.common import BrokerError, clip
from nasbench.broker.executor import Executor
from nasbench.broker.files import JobFiles
from nasbench.broker.keys import KeyRegistry, record_scope, scope_allows
from nasbench.broker.models import (
    AdminCancelIn,
    AdminJobsIn,
    AdminSubmitIn,
    AdminWaitIn,
    BaselineIn,
    CancelIn,
    CheckpointIn,
    CloseEpisodeIn,
    CreateEpisodeIn,
    Empty,
    EpisodeIn,
    FinalClearIn,
    FinalSetIn,
    JobIn,
    JobsIn,
    LedgerIn,
    ListIn,
    MetricsIn,
    NoteIn,
    SetCapacityIn,
    SetReferencesIn,
    SpecsIn,
    SubmitIn,
    ValidateIn,
    WaitIn,
    describe_validation_error,
)
from nasbench.broker.scheduler import SchedulerMixin
from nasbench.broker.state import Episode
from nasbench.broker.store import KV, EventStore, Fence
from nasbench.broker.views import strip_heldout

log = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_TASKS",
    "Broker",
    "BrokerConfig",
    "TaskLimit",
    "Validator",
    "tasks_from_protocol",
]

Envelope = dict[str, Any]
AUDITED_ADMIN_OPS = frozenset(
    {
        "create_episode",
        "close_episode",
        "export",
        "submit",
        "set_references",
        "set_capacity",
        "cancel",
        "note",
    }
)


@dataclass
class _Bucket:
    tokens: float
    updated: float


class Broker(SchedulerMixin, AgentOpsMixin, AdminOpsMixin):
    def __init__(
        self,
        *,
        validate: Validator,
        executor: Executor,
        config: BrokerConfig | None = None,
        store: EventStore | None = None,
        keys: KeyRegistry | None = None,
        mirror: KV | None = None,
        fence: Fence | None = None,
        clock: Callable[[], float] = time.time,
        prev_alive_ts: float | None = None,
        files: JobFiles | None = None,
    ) -> None:
        super().__init__(
            validate=validate,
            executor=executor,
            config=config,
            store=store,
            keys=keys,
            mirror=mirror,
            fence=fence,
            clock=clock,
            prev_alive_ts=prev_alive_ts,
            files=files,
        )
        self._rate_lock = threading.Lock()
        self._buckets: dict[str, _Bucket] = {}
        self._agent_ops: dict[str, tuple[type[BaseModel], Callable[[Episode, Any], Any]]] = {
            "info": (Empty, self._info),
            "validate": (ValidateIn, self._validate_op),
            "submit": (SubmitIn, self._submit),
            "jobs": (JobsIn, self._jobs),
            "job": (JobIn, self._job),
            "wait": (WaitIn, self._wait),
            "cancel": (CancelIn, self._cancel),
            "ledger": (LedgerIn, self._ledger),
            "specs": (SpecsIn, self._specs),
            "baseline": (BaselineIn, self._baseline),
            "final_set": (FinalSetIn, self._final_set),
            "final_clear": (FinalClearIn, self._final_clear),
            "final_get": (Empty, self._final_get),
            "metrics": (MetricsIn, self._metrics),
            "checkpoint": (CheckpointIn, self._checkpoint),
        }
        self._admin_ops: dict[str, tuple[type[BaseModel], Callable[[Any], Any]]] = {
            "create_episode": (CreateEpisodeIn, self._create_episode),
            "close_episode": (CloseEpisodeIn, self._close_episode),
            "export": (EpisodeIn, self._export),
            "list": (ListIn, self._list),
            "submit": (AdminSubmitIn, self._admin_submit),
            "set_references": (SetReferencesIn, self._set_references),
            "set_capacity": (SetCapacityIn, self._set_capacity),
            "status": (Empty, self._status),
            "jobs": (AdminJobsIn, self._admin_jobs),
            "job": (JobIn, self._admin_job),
            "wait": (AdminWaitIn, self._admin_wait),
            "cancel": (AdminCancelIn, self._admin_cancel),
            "note": (NoteIn, self._note),
        }

    def agent_op(self, episode_id: str, op: str, payload: Any = None) -> Envelope:
        """Run an agent op for the episode bound to the caller's key."""

        def run() -> Any:
            entry = self._agent_ops.get(op)
            if entry is None:
                raise BrokerError(404, f"unknown op {clip(op, 40)!r}")
            model, handler = entry
            ep = self._agent_episode(episode_id)
            # The rate limit comes before validation, so invalid requests cost a token too
            # (security-r2 SEC-R2-6: a flood of malformed bodies was validated for free).
            self._check_rate(episode_id)
            request = model.model_validate({} if payload is None else payload)
            return strip_heldout(handler(ep, request))

        return self._envelope(run, f"agent op {op!r}")

    def admin_op(self, op: str, payload: Any = None) -> Envelope:
        """Run an admin op (operator only; never reachable from agents)."""

        def run() -> Any:
            entry = self._admin_ops.get(op)
            if entry is None:
                raise BrokerError(404, f"unknown admin op {clip(op, 40)!r}")
            model, handler = entry
            request = model.model_validate({} if payload is None else payload)
            result = handler(request)
            if op in AUDITED_ADMIN_OPS:
                self._audit(op, request, result)
            return result

        return self._envelope(run, f"admin op {op!r}")

    def resolve_key(self, agent_key: str) -> str | None:
        """Episode id for a live key accepted on the nas routes (scope "all" or "nas"; a split
        episode's LLM-only host key is not; the gateway does this itself in production)."""
        record = self.keys.resolve(agent_key, self._clock())
        if record is None or not scope_allows(record_scope(record), "nas"):
            return None
        return str(record["episode_id"])

    def _envelope(self, run: Callable[[], Any], what: str) -> Envelope:
        try:
            return {"ok": True, "result": run()}
        except BrokerError as exc:
            return {"ok": False, "status": exc.status, "error": exc.message}
        except ValidationError as exc:
            return {"ok": False, "status": 400, "error": describe_validation_error(exc)}
        except Exception:
            log.exception("broker %s failed", what)
            return {"ok": False, "status": 500, "error": "internal error"}
        finally:
            self._flush(keys_only=True)

    def _audit(self, op: str, request: BaseModel, result: Any) -> None:
        summary = request.model_dump(exclude={"specs", "runs", "meta", "job_ids", "seeds"})
        for name in ("specs", "runs", "job_ids", "seeds"):
            value = getattr(request, name, None)
            if isinstance(value, list):
                summary[f"n_{name}"] = len(value)
        episode_id = summary.get("episode_id")
        if episode_id is None and isinstance(result, dict):
            episode_id = result.get("episode_id")
        with self._lock:
            event = {"type": "admin_call", "op": op, "episode_id": episode_id, "summary": summary}
            self._emit(event, self._clock())

    def _agent_episode(self, episode_id: str) -> Episode:
        with self._lock:
            ep = self._state.episodes.get(episode_id)
        if ep is None or ep.is_admin:
            raise BrokerError(404, "unknown episode")
        return ep

    def _check_rate(self, episode_id: str) -> None:
        now = time.monotonic()
        rate, burst = self.config.rate_per_s, self.config.rate_burst
        with self._rate_lock:
            bucket = self._buckets.setdefault(episode_id, _Bucket(burst, now))
            bucket.tokens = min(burst, bucket.tokens + (now - bucket.updated) * rate)
            bucket.updated = now
            if bucket.tokens < 1:
                raise BrokerError(429, "rate limit exceeded; use `nas wait` instead of polling")
            bucket.tokens -= 1
