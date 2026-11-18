"""Admin op handlers (operator only): episodes, admission control, admin jobs, references,
capacity and exports. Never reachable with an agent key."""

from __future__ import annotations

import secrets
from typing import Any

from nasbench.broker.base import BrokerBase
from nasbench.broker.common import MAX_STEPS, BrokerError, utc_iso
from nasbench.broker.finals import ordered
from nasbench.broker.keys import KeyScope, hash_key, new_agent_key
from nasbench.broker.models import (
    AdminCancelIn,
    AdminJobsIn,
    AdminSubmitIn,
    AdminWaitIn,
    CloseEpisodeIn,
    CreateEpisodeIn,
    Empty,
    EpisodeIn,
    JobIn,
    ListIn,
    NoteIn,
    SetCapacityIn,
    SetReferencesIn,
)
from nasbench.broker.state import ADMIN_EPISODE, TERMINAL, Episode, Job, Pool
from nasbench.broker.views import (
    admin_job,
    episode_admin_view,
    job_matches,
    job_summary,
    latency_stats,
    outages,
)


class AdminOpsMixin(BrokerBase):
    def _episode_for_admin(self, episode_id: str) -> Episode:
        ep = self._state.episodes.get(episode_id)
        if ep is None:
            raise BrokerError(404, f"unknown episode {episode_id}")
        return ep

    def _create_episode(self, request: CreateEpisodeIn) -> dict[str, Any]:
        task = self.config.tasks.get(request.task)
        if task is None:
            raise BrokerError(400, f"unknown task {request.task!r}")
        with self._lock:
            now = self._clock()
            existing = self._state.idempotency.get(request.idempotency_key)
            if existing is not None:
                return self._existing_episode(self._state.episodes[existing], request, now)
            pool: Pool = "mock" if request.meta.get("executor") == "mock" else "gpu"
            reserved = self._state.reserved_slots(now, pool)
            capacity = self._state.pool_capacity(pool)
            if reserved + request.slots > capacity:
                raise BrokerError(
                    409,
                    f"admission refused: {request.slots} {pool} slots requested, "
                    f"{max(0, capacity - reserved)} free "
                    f"({pool} capacity {capacity}, reserved {reserved})",
                )
            episode_id = "ep-" + secrets.token_hex(6)
            while episode_id in self._state.episodes:
                episode_id = "ep-" + secrets.token_hex(6)
            deadline = now + request.wallclock_sec
            keys, key_fields = self._new_keys(episode_id, request, deadline)
            episode: dict[str, Any] = {
                "episode_id": episode_id,
                "task": request.task,
                "slots": request.slots,
                "started": now,
                "deadline": deadline,
                "param_limit": task.max_params,
                "limit_inclusive": task.inclusive,
                "max_candidates": task.max_candidates,
                "pass_alpha": task.pass_alpha,
                "label": request.label,
                "model": request.model,
                "route": request.route,
                "effort": request.effort,
                "meta": request.meta,
                "idempotency_key": request.idempotency_key,
                "max_inflight": request.max_inflight,
                "key_split": request.key_split,
                "key_hash": key_fields["key_hash"],
                "llm_key_hash": key_fields.get("llm_key_hash"),
            }
            event = {"type": "episode_created", "episode": episode, **key_fields}
            self._emit(event, now)
            return {
                "episode_id": episode_id,
                **keys,
                "started_utc": utc_iso(now),
                "deadline_utc": utc_iso(deadline),
                "existing": False,
            }

    def _new_keys(
        self, episode_id: str, request: CreateEpisodeIn, deadline: float
    ) -> tuple[dict[str, str | None], dict[str, Any]]:
        """Fresh keys for an episode: ({agent_key, llm_key} for the caller, shown once; the
        event fields: key hashes and records, never a key itself). One combined key (scope
        "all"), or with `key_split` a sandbox key (scope "nas", returned as `agent_key`) and a
        host key (scope "llm", `llm_key`) bound to the same episode (hardening key split)."""
        agent_key = new_agent_key()
        scope: KeyScope = "nas" if request.key_split else "all"
        keys: dict[str, str | None] = {"agent_key": agent_key, "llm_key": None}
        fields: dict[str, Any] = {
            "key_hash": hash_key(agent_key),
            "key_record": self._key_record(episode_id, request, deadline, scope),
        }
        if request.key_split:
            llm_key = new_agent_key()
            keys["llm_key"] = llm_key
            fields["llm_key_hash"] = hash_key(llm_key)
            fields["llm_key_record"] = self._key_record(episode_id, request, deadline, "llm")
        return keys, fields

    def _existing_episode(
        self, ep: Episode, request: CreateEpisodeIn, now: float
    ) -> dict[str, Any]:
        same = (ep.task, ep.slots, ep.model, ep.route, ep.effort, ep.key_split) == (
            request.task,
            request.slots,
            request.model,
            request.route,
            request.effort,
            request.key_split,
        )
        if not same:
            raise BrokerError(409, "idempotency_key was used with different parameters")
        keys: dict[str, str | None] = {"agent_key": None, "llm_key": None}
        if request.rotate_key:
            if ep.closed is not None:
                raise BrokerError(409, "cannot rotate the key of a closed episode")
            assert ep.deadline is not None
            # Both keys of a split episode are replaced (and the old ones revoked) together.
            keys, key_fields = self._new_keys(ep.episode_id, request, ep.deadline)
            event = {"type": "key_rotated", "episode_id": ep.episode_id, **key_fields}
            self._emit(event, now)
        return {
            "episode_id": ep.episode_id,
            **keys,
            "started_utc": utc_iso(ep.started),
            "deadline_utc": utc_iso(ep.deadline),
            "existing": True,
        }

    def _key_record(
        self, episode_id: str, request: CreateEpisodeIn, deadline: float, scope: KeyScope
    ) -> dict[str, Any]:
        """The stored record of one key (keyed by its sha256; the key itself is never stored).
        Every scope carries the episode's route, model and effort: the gateway's policy reads
        them from the key that makes the model call."""
        return {
            "episode_id": episode_id,
            "route": request.route,
            "model": request.model,
            "effort": request.effort,
            "max_inflight": request.max_inflight,
            "scope": scope,
            "revoked": False,
            "expires_utc": utc_iso(deadline + self.config.key_grace_s),
        }

    def _close_episode(self, request: CloseEpisodeIn) -> dict[str, Any]:
        with self._lock:
            ep = self._episode_for_admin(request.episode_id)
            if ep.is_admin:
                raise BrokerError(400, "the admin pseudo-episode cannot be closed")
            now = self._clock()
            if ep.closed is None:
                event = {
                    "type": "episode_closed",
                    "episode_id": ep.episode_id,
                    "reason": request.reason,
                }
                self._emit(event, now)
            jobs = list(self._state.episode_jobs(ep.episode_id))
            return episode_admin_view(ep, jobs, now, MAX_STEPS)

    def _export(self, request: EpisodeIn) -> dict[str, Any]:
        with self._lock:
            ep = self._episode_for_admin(request.episode_id)
            now = self._clock()
            jobs = list(self._state.episode_jobs(ep.episode_id))
            end = ep.closed if ep.closed is not None else now
            until = min(t for t in (ep.deadline, ep.closed, now) if t is not None)
            stats = latency_stats(
                jobs,
                self.config.cold_start_allowance_s,
                slots=0 if ep.is_admin else ep.slots,
                start=ep.started,
                until=until,
            )
            actions = [
                a
                for a in self._state.audit
                if a.get("episode_id") == ep.episode_id
                or (a.get("episode_id") is None and ep.started <= a["ts"] <= end)
            ]
            return {
                "exported_utc": utc_iso(now),
                "episode": episode_admin_view(ep, jobs, now, MAX_STEPS),
                "jobs": [admin_job(j, now) for j in jobs],
                # every final_set (each with its rank and scope), every rank cleared, and the
                # ranked candidates registered now (at close: at the deadline; broker/finals.py)
                "finals": ep.finals,
                "final_clears": ep.final_clears,
                "candidates": ordered(ep.candidates),
                "admin_actions": actions,
                "stats": stats | outages(self._state.broker_starts, ep.started, until),
            }

    def _note(self, request: NoteIn) -> dict[str, Any]:
        """Record a note on an episode (the audit event written for this op is the record)."""
        with self._lock:
            ep = self._episode_for_admin(request.episode_id)
            if ep.is_admin:
                raise BrokerError(400, "notes go on agent episodes")
        return {"episode_id": request.episode_id, "kind": request.kind, "noted": True}

    def _list(self, request: ListIn) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            views = [
                episode_admin_view(
                    ep, list(self._state.episode_jobs(ep.episode_id)), now, MAX_STEPS
                )
                for ep in self._state.episodes.values()
                if not request.active_only or ep.is_admin or ep.is_open(now)
            ]
            return {"episodes": views}

    def _admin_submit(self, request: AdminSubmitIn) -> dict[str, Any]:
        reports = self._validated(request.specs)
        extra = {
            "stop_at": request.stop_at,
            "priority": request.priority,
            "tag": request.tag,
            "note": request.note,
            "eval_heldout": request.eval_heldout,
            "init_seed_offset": request.init_seed_offset,
        }
        with self._lock:
            admin = self._state.admin
            plan = self._plan(admin, request.specs, reports, request.seeds, extra, dedup=False)
            rows, new, used = plan
            queued = sum(
                self._state.jobs[i].episode_id == ADMIN_EPISODE for i in self._state.queued
            )
            if queued + len(new) > self.config.max_admin_queued:
                raise BrokerError(429, f"admin queue limit {self.config.max_admin_queued}")
            self._emit(self._submitted_event(admin, new, used), self._clock())
            return {"jobs": rows, "admin_slots": admin.slots}

    def _set_references(self, request: SetReferencesIn) -> dict[str, Any]:
        if request.task not in self.config.tasks:
            raise BrokerError(400, f"unknown task {request.task!r}")
        seeds = [r.seed for r in request.runs]
        if len(set(seeds)) != len(seeds):
            raise BrokerError(400, "reference runs must have distinct seeds")
        reports = self._validated([r.spec for r in request.runs], label="runs")
        runs: list[dict[str, Any]] = []
        for i, (run, report) in enumerate(zip(request.runs, reports, strict=True)):
            result = run.result
            if result.get("spec_hash", report["spec_hash"]) != report["spec_hash"]:
                raise BrokerError(400, f"runs[{i}]: result spec_hash does not match the spec")
            if result.get("seed", run.seed) != run.seed:
                raise BrokerError(400, f"runs[{i}]: result seed does not match")
            if result.get("status", "done") != "done":
                raise BrokerError(400, f"runs[{i}]: reference runs must have status done")
            stop_at = result.get("stop_at", MAX_STEPS)
            best = result.get("best_dev_ce")
            if not isinstance(stop_at, int) or not isinstance(best, int | float):
                raise BrokerError(400, f"runs[{i}]: result needs int stop_at and best_dev_ce")
            runs.append(
                {
                    "job_id": f"ref-{request.task}-{request.name}-s{run.seed}",
                    "spec": run.spec,
                    "spec_hash": report["spec_hash"],
                    "params": report["params"],
                    "flops_ratio": report.get("flops_ratio"),
                    "est_seconds": report.get("est_seconds"),
                    "seed": run.seed,
                    "stop_at": stop_at,
                    "result": result,
                }
            )
        with self._lock:
            event = {
                "type": "references_set",
                "task": request.task,
                "name": request.name,
                "runs": runs,
            }
            self._emit(event, self._clock())
        return {"task": request.task, "name": request.name, "n": len(runs)}

    def _set_capacity(self, request: SetCapacityIn) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            state = self._state
            admin_slots = (
                request.admin_slots if request.admin_slots is not None else state.admin.slots
            )
            mock_slots = (
                request.mock_slots if request.mock_slots is not None else state.mock_capacity
            )
            episodes = state.reserved_slots(now, "gpu") - state.admin.slots
            if episodes + admin_slots > request.gpus:
                raise BrokerError(
                    409,
                    f"capacity {request.gpus} is below reserved GPU slots "
                    f"({episodes} by episodes + {admin_slots} admin)",
                )
            mock_reserved = state.reserved_slots(now, "mock")
            if mock_reserved > mock_slots:
                raise BrokerError(
                    409,
                    f"mock_slots {mock_slots} is below the {mock_reserved} reserved by open "
                    "mock episodes",
                )
            event = {
                "type": "capacity",
                "gpus": request.gpus,
                "admin_slots": admin_slots,
                "mock_slots": mock_slots,
            }
            self._emit(event, now)
        return self._status(Empty())

    def _status(self, _: Empty) -> dict[str, Any]:
        is_leader = self._fence.is_leader()
        with self._lock:
            now = self._clock()
            state = self._state
            return {
                "now_utc": utc_iso(now),
                "now_unix": round(now, 3),  # the host clock check (soak-r3 SOAK-R3-7)
                "capacity": state.capacity,
                "admin_slots": state.admin.slots,
                "reserved_slots": state.reserved_slots(now, "gpu"),
                "mock_capacity": state.mock_capacity,
                "reserved_mock_slots": state.reserved_slots(now, "mock"),
                "busy": len(state.in_flight),
                "queued": len(state.queued),
                "leader": {"epoch": self._fence.epoch, "is_leader": is_leader},
                "n_events": state.n_events,
                "open_episodes": [
                    ep.episode_id
                    for ep in state.episodes.values()
                    if not ep.is_admin and ep.is_open(now)
                ],
            }

    def _admin_summary(self, job: Job) -> dict[str, Any]:
        summary = job_summary(job, self._clock(), MAX_STEPS, None)
        result = job.result or {}
        return summary | {
            "episode_id": job.episode_id,
            "eval_heldout": job.eval_heldout,
            "init_seed_offset": job.init_seed_offset,
            "heldout_ce": result.get("heldout_ce"),
        }

    def _admin_jobs(self, request: AdminJobsIn) -> dict[str, Any]:
        with self._lock:
            if request.episode_id is not None:
                pool = list(
                    self._state.episode_jobs(self._episode_for_admin(request.episode_id).episode_id)
                )
            else:
                pool = sorted(self._state.jobs.values(), key=lambda j: j.order)
            jobs = [j for j in pool if job_matches(j, request.status, request.tag, None)]
            if request.since is not None:
                page = [j for j in jobs if j.order > request.since][: request.limit]
            else:
                page = jobs[-request.limit :]
            return {
                "jobs": [self._admin_summary(j) for j in page],
                "total": len(jobs),
                "next_since": page[-1].order if page else (request.since or 0),
            }

    def _admin_job(self, request: JobIn) -> dict[str, Any]:
        with self._lock:
            job = self._state.jobs.get(request.job_id)
            if job is None:
                raise BrokerError(404, f"unknown job id {request.job_id}")
            return admin_job(job, self._clock())

    def _admin_wait(self, request: AdminWaitIn) -> dict[str, Any]:
        with self._lock:
            ids = list(dict.fromkeys(request.job_ids))
            missing = [i for i in ids if i not in self._state.jobs]
            if missing:
                raise BrokerError(404, f"unknown job id {missing[0]}")
        return self._wait_for(ids, request.all, request.timeout, self._admin_summary)

    def _admin_cancel(self, request: AdminCancelIn) -> dict[str, Any]:
        with self._lock:
            skipped: list[dict[str, Any]] = []
            cancelling: list[str] = []
            targets: list[str] = []
            for job_id in dict.fromkeys(request.job_ids):
                job = self._state.jobs.get(job_id)
                if job is None or job.is_ref:
                    raise BrokerError(404, f"unknown or reference job id {job_id}")
                if job.status in TERMINAL:
                    skipped.append({"job_id": job_id, "status": job.status})
                elif job.cancel_requested is not None:
                    cancelling.append(job_id)
                else:
                    targets.append(job_id)
            return self._request_cancel(targets, "admin", skipped, cancelling)
