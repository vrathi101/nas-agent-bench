"""The scheduler pass: reap runs, enforce deadlines and the watchdog, send cancels, dispatch."""

from __future__ import annotations

import logging
import secrets
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any

from nasbench.broker.base import BrokerBase
from nasbench.broker.executor import Poll
from nasbench.broker.state import CANCEL_OUTCOME, PRIORITY_RANK, RESULT_STATUS, TERMINAL, Job

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Dispatch:
    job_id: str
    attempt: int
    payload: dict[str, Any]


class SchedulerMixin(BrokerBase):
    def tick(self, now: float | None = None) -> None:
        """One scheduler pass: reap runs, enforce deadlines and the watchdog, send cancels,
        dispatch queued jobs under the slot limits, write records through. Single caller only."""
        now = self._clock() if now is None else now
        self._reap(now)
        with self._lock:
            self._enforce_deadlines(now)
            self._watchdog(now)
            cancels = [
                (j.job_id, j.attempt, j.handle)
                for j in self._in_flight()
                if j.cancel_requested is not None
                and j.handle is not None
                and (j.job_id, j.attempt) not in self._cancel_sent
            ]
        for job_id, attempt, handle in cancels:
            try:
                self._executor.cancel(handle)
                self._cancel_sent.add((job_id, attempt))
            except Exception:
                log.exception("cancel of %s failed; retrying next tick", job_id)
        self._dispatch(now)
        self._flush()

    def start_scheduler(self, interval_s: float = 1.0) -> threading.Thread:
        """Run `tick()` every `interval_s` on a daemon thread until `stop_scheduler()`."""

        def loop() -> None:
            while not self._stop.wait(interval_s):
                try:
                    self.tick()
                except Exception:
                    log.exception("scheduler tick failed")

        thread = threading.Thread(target=loop, name="broker-scheduler", daemon=True)
        thread.start()
        return thread

    def stop_scheduler(self) -> None:
        self._stop.set()

    def _reap(self, now: float) -> None:
        with self._lock:
            targets = [(j.job_id, j.attempt, j.handle) for j in self._in_flight() if j.handle]
        polls: list[tuple[str, int, str, Poll]] = []
        for job_id, attempt, handle in targets:
            assert handle is not None
            try:
                polls.append((job_id, attempt, handle, self._executor.poll(handle)))
            except Exception:
                log.exception("poll of %s failed; retrying next tick", job_id)
        with self._lock:
            for job_id, attempt, handle, poll in polls:
                job = self._state.jobs[job_id]
                if job.attempt == attempt and job.handle == handle and job.status not in TERMINAL:
                    self._observe(job, poll, now)

    def _observe(self, job: Job, poll: Poll, now: float) -> None:
        if poll.state == "pending":
            return
        if poll.state == "running":
            if job.status == "dispatched":
                started = poll.started_unix if poll.started_unix is not None else now
                self._emit({"type": "job_started", "job_id": job.job_id, "started": started}, now)
            if poll.curve:
                self._state.set_live_curve(job.job_id, poll.curve)
            return
        cancelled = job.cancel_requested is not None and job.cancel_reason is not None
        if poll.state == "finished" and poll.result is not None:
            status = RESULT_STATUS.get(str(poll.result.get("status")), "failed")
            ended_before_cancel = (
                poll.ended_unix is not None
                and job.cancel_requested is not None
                and poll.ended_unix <= job.cancel_requested
            )
            if cancelled and not ended_before_cancel:
                assert job.cancel_reason is not None
                status = CANCEL_OUTCOME[job.cancel_reason]
            self._emit(
                {
                    "type": "job_finished",
                    "job_id": job.job_id,
                    "status": status,
                    "result": poll.result,
                    "started": poll.started_unix,
                    "ended": poll.ended_unix,
                },
                now,
            )
        elif cancelled:
            assert job.cancel_reason is not None
            self._emit(
                {
                    "type": "job_finished",
                    "job_id": job.job_id,
                    "status": CANCEL_OUTCOME[job.cancel_reason],
                    "curve": job.curve,
                    "started": poll.started_unix,
                    "ended": now,
                },
                now,
            )
        else:
            self._retry_or_fail(job, poll.error or "run lost", now)

    def _enforce_deadlines(self, now: float) -> None:
        for ep in list(self._state.episodes.values()):
            if ep.deadline is not None and not ep.deadline_reached and now >= ep.deadline:
                self._emit({"type": "deadline_reached", "episode_id": ep.episode_id}, now)

    def _watchdog(self, now: float) -> None:
        limit = 2 * self.config.job_timeout_s
        stuck = [
            j.job_id
            for j in self._in_flight()
            if j.cancel_requested is None
            and j.dispatched is not None
            and now - j.dispatched > limit
        ]
        if stuck:
            self._emit({"type": "cancel_requested", "job_ids": stuck, "reason": "watchdog"}, now)

    def _dispatch(self, now: float) -> None:
        if not self._fence.is_leader():
            if not self._deposed:
                log.warning("leadership lost (epoch %d); dispatching stops", self._fence.epoch)
            self._deposed = True
            return
        self._deposed = False
        with self._lock:
            batch: list[_Dispatch] = []
            for job in self._select(now):
                token = f"e{self._fence.epoch}-{secrets.token_hex(8)}"
                event = {
                    "type": "job_dispatched",
                    "job_id": job.job_id,
                    "attempt": job.attempt + 1,
                    "token": token,
                }
                # `now` was taken before the reap; a job submitted since must not look
                # dispatched before it was submitted (negative queue_wait_s).
                self._emit(event, max(self._clock(), job.submitted))
                batch.append(_Dispatch(job.job_id, job.attempt, self._payload(job)))
        if not batch:
            return
        self._flush()  # dispatch tokens must be readable before any run checks them
        for item in batch:
            try:
                handle = self._executor.dispatch(item.payload)
            except Exception as exc:
                log.exception("dispatch of %s failed", item.job_id)
                with self._lock:
                    job = self._state.jobs[item.job_id]
                    if job.attempt == item.attempt and job.handle is None:
                        self._retry_or_fail(job, f"dispatch failed ({type(exc).__name__})", now)
                continue
            with self._lock:
                event = {
                    "type": "job_handle",
                    "job_id": item.job_id,
                    "attempt": item.attempt,
                    "handle": handle,
                }
                self._emit(event, now)

    def _select(self, now: float) -> list[Job]:
        """Queued jobs to dispatch now: high before normal, FIFO within, under the per-episode
        slots and the semaphore of the episode's pool (GPU, or mock for meta.executor "mock"
        episodes); a slot is busy until its job is terminal."""
        episodes = self._state.episodes
        busy = Counter(j.episode_id for j in self._in_flight())
        free = {pool: self._state.pool_capacity(pool) for pool in ("gpu", "mock")}
        for episode_id, n in busy.items():
            free[episodes[episode_id].executor] -= n
        chosen: list[Job] = []
        queued = sorted(
            (self._state.jobs[i] for i in self._state.queued),
            key=lambda j: (PRIORITY_RANK[j.priority], j.order),
        )
        for job in queued:
            if max(free.values()) <= 0:
                break
            ep = episodes[job.episode_id]
            if free[ep.executor] <= 0 or not ep.is_open(now) or busy[ep.episode_id] >= ep.slots:
                continue
            chosen.append(job)
            busy[ep.episode_id] += 1
            free[ep.executor] -= 1
        return chosen

    def _payload(self, job: Job) -> dict[str, Any]:
        return {
            "job_id": job.job_id,
            "attempt": job.attempt,
            "dispatch_token": job.token,
            "episode_id": job.episode_id,
            "spec": job.spec,
            "spec_hash": job.spec_hash,
            "params": job.params,
            "est_seconds": job.est_seconds,
            "seed": job.seed,
            "stop_at": job.stop_at,
            "eval_heldout": job.eval_heldout,
            "init_seed_offset": job.init_seed_offset,
            "deadline_unix": self._state.episodes[job.episode_id].deadline,
            "checkpoints": job.checkpoints,
        }
