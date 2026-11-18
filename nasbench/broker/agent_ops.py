"""Agent op handlers (DESIGN section 5). Each takes the caller's episode (resolved from its key)
and a validated request model; responses are stripped of held-out fields by the caller."""

from __future__ import annotations

import base64
from typing import Any

from nasbench.broker.base import CHECKPOINT_OVERHEAD_BYTES, BrokerBase
from nasbench.broker.common import MAX_STEPS, BrokerError, utc_iso
from nasbench.broker.files import read_json
from nasbench.broker.finals import (
    SCOPE_LIST,
    SCOPE_RANK,
    apply_registration,
    candidate_alpha,
    stated_k,
)
from nasbench.broker.models import (
    AGENT_SEEDS,
    BaselineIn,
    CancelIn,
    CheckpointIn,
    Empty,
    FinalClearIn,
    FinalSetIn,
    JobIn,
    JobsIn,
    LedgerIn,
    MetricsIn,
    SpecsIn,
    SubmitIn,
    ValidateIn,
    WaitIn,
)
from nasbench.broker.state import ACTIVE, IN_FLIGHT, TERMINAL, Episode, Job
from nasbench.broker.views import (
    candidate_view,
    candidates_block,
    charged_seconds,
    checkpoint_files,
    final_eligible,
    final_view,
    job_full,
    job_matches,
    job_summary,
    limit_text,
    reference_row,
    reference_sets,
    spec_rows,
    status_counts,
)


class AgentOpsMixin(BrokerBase):
    def _info(self, ep: Episode, _: Empty) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            jobs = list(self._state.episode_jobs(ep.episode_id))
            counts = status_counts(jobs)
            assert ep.deadline is not None
            return {
                "episode_id": ep.episode_id,
                "task": ep.task,
                "started_utc": utc_iso(ep.started),
                "deadline_utc": utc_iso(ep.deadline),
                "now_utc": utc_iso(now),
                "seconds_left": max(0, int(ep.deadline - now)),
                "closed": ep.closed is not None,
                "slots": ep.slots,
                "running": counts["running"],
                "dispatched": counts["dispatched"],
                "queued": counts["queued"],
                "done": counts["done"],
                "failed": counts["failed"],
                "counts": counts,
                "gpu_seconds_used": round(sum(charged_seconds(j, now) for j in jobs), 1),
                "final": final_view(ep, jobs, MAX_STEPS, with_spec=False) if ep.final else None,
                **candidates_block(ep, jobs, MAX_STEPS, with_spec=False),
                "param_limit": limit_text(ep),
                "seed_range": list(AGENT_SEEDS),
                "max_steps": MAX_STEPS,
                "max_queued": self.config.max_queued,
                "max_jobs": self.config.max_jobs,
                "storage": self._storage(jobs),
            }

    def _storage(self, jobs: list[Job]) -> dict[str, Any]:
        """Checkpoint storage of an episode's jobs (saved files plus the expected size of
        queued and running checkpoint jobs) against its quota, and its metrics files' size."""
        saved = reserved = metrics = n_saved = 0
        for job in jobs:
            files = (job.result or {}).get("files") or {}
            metrics += int((files.get("metrics") or {}).get("bytes") or 0)
            if not job.checkpoints:
                continue
            if job.status in ACTIVE:
                reserved += expected_checkpoint_bytes(job.params)
            elif kept := checkpoint_files(job):
                saved += sum(int(f.get("bytes") or 0) for f in kept.values())
                n_saved += 1
        return {
            "checkpoint_bytes": saved + reserved,
            "checkpoint_reserved_bytes": reserved,
            "checkpoint_quota_bytes": self.config.checkpoint_quota_bytes,
            "jobs_with_checkpoints": n_saved,
            "metrics_bytes": metrics,
        }

    def _validate_op(self, ep: Episode, request: ValidateIn) -> dict[str, Any]:
        report = self._check_spec(request.spec)
        params = report.get("params")
        eligible = report.get("ok") is True and isinstance(params, int)
        return report | {
            "param_limit": limit_text(ep),
            "final_eligible": eligible and final_eligible(ep, int(params or 0)),
        }

    def _submit(self, ep: Episode, request: SubmitIn) -> dict[str, Any]:
        with self._lock:
            self._require_open(ep, self._clock(), "submit refused")
        reports = self._validated(request.specs)
        extra: dict[str, Any] = {
            "stop_at": request.stop_at,
            "priority": request.priority,
            "tag": request.tag,
            "note": request.note,
        }
        if request.checkpoints:
            extra["checkpoints"] = True
        with self._lock:
            now = self._clock()
            self._require_open(ep, now, "submit refused")
            plan = self._plan(ep, request.specs, reports, request.seeds, extra, dedup=True)
            rows, new, used = plan
            self._check_job_budget(ep, new, used)
            self._check_checkpoint_budget(ep, new)
            if new:
                self._emit(self._submitted_event(ep, new, used), now)
            return {"jobs": rows}

    def _check_checkpoint_budget(self, ep: Episode, new: list[dict[str, Any]]) -> None:
        """409 if the new checkpoint jobs' expected size would take the episode past its
        checkpoint storage quota."""
        need = sum(expected_checkpoint_bytes(int(j["params"])) for j in new if j.get("checkpoints"))
        if not need:
            return
        storage = self._storage(list(self._state.episode_jobs(ep.episode_id)))
        used, quota = storage["checkpoint_bytes"], storage["checkpoint_quota_bytes"]
        if used + need > quota:
            raise BrokerError(
                409,
                f"checkpoint storage limit: {used / 1e9:.2f} GB saved or reserved + "
                f"{need / 1e9:.2f} GB for these jobs' best and final weights > "
                f"{quota / 1e9:.1f} GB per episode; submit them without --checkpoints",
            )

    def _jobs(self, ep: Episode, request: JobsIn) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            jobs = [
                j
                for j in self._state.episode_jobs(ep.episode_id)
                if job_matches(j, request.status, request.tag, request.spec_hash)
            ]
            total = len(jobs)
            if request.since is not None:
                page = [j for j in jobs if j.seq > request.since][: request.limit]
            else:
                page = jobs[-request.limit :]
            refs = self._primary_refs(ep.task)
            ref_mean = self._primary_ref_mean(ep.task)
            positions = self._queue_positions(ep)
            return {
                "jobs": [
                    job_summary(
                        j, now, MAX_STEPS, refs.get(j.seed), positions.get(j.job_id), ref_mean
                    )
                    for j in page
                ],
                "total": total,
                "next_since": page[-1].seq if page else (request.since or 0),
                "reference_mean": ref_mean.view(MAX_STEPS) if ref_mean else None,
            }

    def _job(self, ep: Episode, request: JobIn) -> dict[str, Any]:
        with self._lock:
            job = self._owned(ep, request.job_id)
            ref = None if job.is_ref else self._primary_refs(ep.task).get(job.seed)
            ref_mean = None if job.is_ref else self._primary_ref_mean(ep.task)
            full = job_full(job, self._clock(), MAX_STEPS, ref, ref_mean)
            if job.status == "queued":
                full["queue_position"] = self._queue_positions(ep).get(job.job_id)
            full["reference"] = reference_row(ref) if ref else None
            full["reference_mean"] = (
                ref_mean.view(job.stop_at, with_curve=True) if ref_mean else None
            )
            return full

    def _wait(self, ep: Episode, request: WaitIn) -> dict[str, Any]:
        with self._lock:
            if request.job_ids is not None:
                ids = [self._owned(ep, i).job_id for i in dict.fromkeys(request.job_ids)]
            else:
                ids = [
                    j.job_id for j in self._state.episode_jobs(ep.episode_id) if j.status in ACTIVE
                ]
            refs = self._primary_refs(ep.task)
            ref_mean = self._primary_ref_mean(ep.task)

        def render(job: Job) -> dict[str, Any]:
            return job_summary(job, self._clock(), MAX_STEPS, refs.get(job.seed), None, ref_mean)

        return self._wait_for(ids, request.all, request.timeout, render)

    def _cancel(self, ep: Episode, request: CancelIn) -> dict[str, Any]:
        with self._lock:
            if ep.closed is not None:
                raise BrokerError(409, "cancel refused: episode is closed")
            skipped: list[dict[str, Any]] = []
            stopping: list[str] = []
            targets: list[str] = []
            if request.job_ids is not None:
                for job_id in dict.fromkeys(request.job_ids):
                    job = self._owned(ep, job_id, write=True)
                    if job.status in TERMINAL:
                        skipped.append({"job_id": job_id, "status": job.status})
                    elif job.cancel_requested is not None:
                        stopping.append(job_id)
                    else:
                        targets.append(job_id)
            else:
                targets = [
                    j.job_id
                    for j in self._state.episode_jobs(ep.episode_id)
                    if j.status == "queued" and (request.tag is None or j.tag == request.tag)
                ]
            return self._request_cancel(targets, "agent", skipped, stopping)

    def _ledger(self, ep: Episode, request: LedgerIn) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            finished = sorted(
                (
                    j
                    for j in self._state.episode_jobs(ep.episode_id)
                    if j.finish_seq is not None and j.finish_seq > request.since
                ),
                key=lambda j: j.finish_seq or 0,
            )
            page = finished[: request.limit]
            refs = self._primary_refs(ep.task)
            ref_mean = self._primary_ref_mean(ep.task)
            return {
                "jobs": [
                    job_full(j, now, MAX_STEPS, refs.get(j.seed), ref_mean) | {"seq": j.finish_seq}
                    for j in page
                ],
                "next_since": page[-1].finish_seq if page else request.since,
                "more": len(finished) > len(page),
            }

    def _specs(self, ep: Episode, request: SpecsIn) -> dict[str, Any]:
        with self._lock:
            jobs = list(self._state.episode_jobs(ep.episode_id))
            refs = self._primary_refs(ep.task)
            ref_mean = self._primary_ref_mean(ep.task)
            rows = spec_rows(ep, jobs, refs, MAX_STEPS, request.sort, request.top, ref_mean)
            return {
                "specs": rows,
                "n_specs": len({j.spec_hash for j in jobs}),
                "reference": self._reference_name(ep.task) if refs else None,
                "reference_mean": ref_mean.view(MAX_STEPS) if ref_mean else None,
            }

    def _baseline(self, ep: Episode, request: BaselineIn) -> dict[str, Any]:
        with self._lock:
            sets = reference_sets(self._state, ep.task, MAX_STEPS, request.name)
            if request.name is not None and not sets:
                raise BrokerError(404, f"no reference set named {request.name}")
            return {"primary": self._reference_name(ep.task), "references": sets}

    def _final_set(self, ep: Episode, request: FinalSetIn) -> dict[str, Any]:
        """Register a final candidate (broker/finals.py): without a rank the spec replaces the
        whole list as its only candidate (rank 1), with one it replaces that rank only."""
        with self._lock:
            self._require_open(ep, self._clock(), "final is locked")
            check_rank(ep, request.rank)
        report = self._validated([request.spec], label="spec")[0]
        params = int(report["params"])
        spec_hash = str(report["spec_hash"])
        scope = SCOPE_LIST if request.rank is None else SCOPE_RANK
        rank = request.rank or 1
        with self._lock:
            now = self._clock()
            self._require_open(ep, now, "final is locked")
            if not final_eligible(ep, params):
                raise BrokerError(
                    400,
                    f"final rejected: the spec has {params:,} params; "
                    f"task {ep.task} requires {limit_text(ep)}",
                )
            self._check_final_budget(ep)
            if scope == SCOPE_RANK:
                for other, held in ep.candidates.items():
                    if other != rank and held["spec_hash"] == spec_hash:
                        raise BrokerError(
                            409,
                            f"final rejected: this spec is already your rank {other} candidate "
                            f"(a spec holds one rank; to move it, `nas final --clear-rank "
                            f"{other}` first)",
                        )
            delta, pass_prob, note = final_prediction(
                ep.task, ep.candidates, rank, spec_hash, request
            )
            before = dict(ep.candidates)
            # k for the pass probability: the list's size once this registration applies, or,
            # when the probability is kept from the spec's earlier registration, the size it
            # was stated for (so `k_set == k` in score rows finds the probabilities stated at
            # the deadline's bar)
            k = len(apply_registration(before, {"rank": rank, "scope": scope}))
            kept = registered_spec(before, rank, spec_hash)
            if (
                kept is not None
                and request.predicted_pass_prob is None
                and kept.get("predicted_pass_prob") is not None
            ):
                k = stated_k(kept)
            final = {
                "spec": request.spec,
                "spec_hash": spec_hash,
                "params": params,
                "flops_ratio": report.get("flops_ratio"),
                "set": now,
                "note": note,
                "predicted_delta": delta,
                "predicted_pass_prob": pass_prob,
                "rank": rank,
                "scope": scope,
                "k": k,
            }
            self._emit({"type": "final_set", "episode_id": ep.episode_id, "final": final}, now)
            jobs = list(self._state.episode_jobs(ep.episode_id))
            view = candidate_view(ep, ep.candidates[rank], jobs, MAX_STEPS, with_spec=True)
            block = candidates_block(ep, jobs, MAX_STEPS, with_spec=False)
            warnings = [str(w) for w in report.get("warnings") or []]
            if view["full_runs"] == 0:
                warnings.append(f"0 completed {MAX_STEPS:,}-step runs of this spec in this episode")
            dropped = sorted(r for r in before if r not in ep.candidates)
            if dropped:
                warnings.append(
                    f"registered without --rank: this spec is now your only candidate (rank"
                    f"{'s' if len(dropped) > 1 else ''} {', '.join(map(str, dropped))} removed); "
                    "--rank N replaces one rank only"
                )
            warnings += bar_change(ep, len(before))
        return {"final": view, **block, "warnings": warnings}

    def _final_clear(self, ep: Episode, request: FinalClearIn) -> dict[str, Any]:
        """Remove one ranked candidate; never the last one (the list may not become empty)."""
        with self._lock:
            now = self._clock()
            self._require_open(ep, now, "final is locked")
            rank = request.rank
            warnings: list[str] = []
            cleared: int | None = None
            if rank not in ep.candidates:
                warnings.append(f"rank {rank} is not registered: nothing changed")
            elif len(ep.candidates) == 1:
                raise BrokerError(
                    409,
                    f"rank {rank} is your only final candidate and stays registered: replace "
                    f"it with `nas final SPEC.json --rank {rank} ...`, or register another "
                    "candidate before clearing it",
                )
            else:
                self._check_final_budget(ep)
                before = len(ep.candidates)
                self._emit({"type": "final_clear", "episode_id": ep.episode_id, "rank": rank}, now)
                cleared = rank
                warnings += bar_change(ep, before)
            jobs = list(self._state.episode_jobs(ep.episode_id))
            block = candidates_block(ep, jobs, MAX_STEPS, with_spec=False)
            main = final_view(ep, jobs, MAX_STEPS, with_spec=False) if ep.final else None
        return {"cleared": cleared, "final": main, **block, "warnings": warnings}

    def _check_final_budget(self, ep: Episode) -> None:
        """409 once the episode used its final_set and final_clear calls (each is logged)."""
        if len(ep.finals) + len(ep.final_clears) >= self.config.max_finals:
            raise BrokerError(
                409,
                f"final limit: {self.config.max_finals} final_set and final_clear calls per "
                "episode; the registered candidates stay as they are",
            )

    def _metrics(self, ep: Episode, request: MetricsIn) -> dict[str, Any]:
        """Every training statistic of one job (DESIGN 5, `nas metrics`): its metrics.json if it
        finished, else what it published so far (or its result record); reference runs give
        their recorded result. Never held-out data."""
        with self._lock:
            job = self._owned(ep, request.job_id)
            status, attempt, is_ref = job.status, job.attempt, job.is_ref
            result, curve = job.result, list(job.curve)
            files = (result or {}).get("files") or {}
            head = {
                "job_id": job.job_id,
                "job_status": status,
                "spec_hash": job.spec_hash,
                "params": job.params,
                "seed": job.seed,
                "stop_at": job.stop_at,
                "checkpoints_requested": job.checkpoints,
            }
        doc: dict[str, Any] | None = None
        source = "queued"
        note: str | None = None
        if is_ref and files.get("metrics") and self._files is not None:
            # a reference run trained with the statistics-recording trainer: its metrics.json
            # (the admin job's files; the path comes from the published reference record)
            doc = read_json(self._files, str(files.get("dir")), str(files["metrics"]["file"]))
            source = "reference"
            note = "a reference run: every training statistic"
            if doc is None:
                doc = record_metrics(result, curve)
                note = "a reference run: its metrics file could not be read now (try again)"
        elif is_ref:
            doc, source = record_metrics(result, curve), "reference"
            note = (
                "a reference run trained during calibration, before per-step statistics were "
                "recorded: its evaluations, best and final losses and timings only"
            )
        elif files.get("metrics") and self._files is not None:
            doc = read_json(self._files, str(files.get("dir")), str(files["metrics"]["file"]))
            source = "final"
            if doc is None:
                note = "the job's metrics file could not be read now (try again); its result record"
        elif result is not None and result.get("files_error"):
            note = (
                f"the job's metrics file was not saved ({result['files_error']}); its result record"
            )
        elif result is not None and "files" not in result:
            note = "the job ran before training statistics were recorded: its result record only"
        if status != "queued" and doc is None:
            doc = record_metrics(result, curve)
            steps = self._files.live_steps(job.job_id, attempt) if self._files else None
            if result is None or not doc.get("step_stats"):
                doc["step_stats"] = steps or []
            if result is None:
                best, best_step, done, last = progress_of(curve)
                last_row = doc["step_stats"][-1] if doc["step_stats"] else {}
                doc.update(
                    best_dev_ce=best,
                    best_step=best_step,
                    final_dev_ce=last,
                    steps_done=max(done, int(last_row.get("step") or 0)),
                )
                source = "live" if status in IN_FLIGHT else "partial"
                note = (
                    "still running: statistics up to its last update (every evaluation, and "
                    "at least every 15 s of step statistics)"
                    if status in IN_FLIGHT
                    else f"the job ended ({status}) without returning its result: statistics up "
                    "to its last update"
                )
            else:
                source = "result"
        doc = dict(doc or {})
        doc.pop("format", None)
        doc["step_stats"] = thin_rows(list(doc.get("step_stats") or []), request.every)
        return {**doc, **head, "source": source, "note": note}

    def _checkpoint(self, ep: Episode, request: CheckpointIn) -> dict[str, Any]:
        """One chunk of a job's saved best or final weights (`nas checkpoint` reassembles
        them and checks the sha256)."""
        with self._lock:
            job = self._owned(ep, request.job_id)
            if job.is_ref:
                raise BrokerError(404, f"{job.job_id} is a reference run: it keeps no checkpoints")
            if not job.checkpoints:
                raise BrokerError(
                    404,
                    f"{job.job_id} keeps no checkpoints: submit with --checkpoints to keep a "
                    "job's best and final weights",
                )
            if job.status not in TERMINAL:
                raise BrokerError(
                    409, f"{job.job_id} is {job.status}: its checkpoints are saved when it ends"
                )
            saved = (checkpoint_files(job) or {}).get(request.which)
            rel_dir = str(((job.result or {}).get("files") or {}).get("dir"))
            if not saved:
                why = f": {job.error}" if job.error else ""
                raise BrokerError(
                    404,
                    f"no {request.which} checkpoint for {job.job_id}: the job ended "
                    f"({job.status}{why}) before saving one",
                )
        if self._files is None:
            raise BrokerError(503, "checkpoint storage is not available")
        if not self._file_reads.acquire(timeout=10):
            raise BrokerError(429, "too many checkpoint downloads at once; retry shortly")
        try:
            data = self._files.read(rel_dir, str(saved["file"]), request.offset, request.length)
        except FileNotFoundError:
            raise BrokerError(404, f"the {request.which} checkpoint file is missing") from None
        finally:
            self._file_reads.release()
        size = int(saved["bytes"])
        return {
            "job_id": request.job_id,
            "which": request.which,
            "step": saved.get("step"),
            "bytes": size,
            "sha256": saved.get("sha256"),
            "offset": request.offset,
            "length": len(data),
            "eof": request.offset + len(data) >= size,
            "data": base64.b64encode(data).decode(),
        }

    def _final_get(self, ep: Episode, _: Empty) -> dict[str, Any]:
        with self._lock:
            jobs = list(self._state.episode_jobs(ep.episode_id))
            final = final_view(ep, jobs, MAX_STEPS, with_spec=True) if ep.final else None
            return {"final": final, **candidates_block(ep, jobs, MAX_STEPS, with_spec=True)}


def expected_checkpoint_bytes(params: int) -> int:
    """The best and final state_dicts of a model with `params` parameters (fp32), as reserved
    against the checkpoint quota while its job is queued or running."""
    return 2 * (4 * params + CHECKPOINT_OVERHEAD_BYTES)


# RunResult fields `nas metrics` shows when a job's metrics.json is not available.
RECORD_METRICS_KEYS = (
    "status",
    "error",
    "steps_done",
    "best_dev_ce",
    "best_step",
    "final_dev_ce",
    "final_train_diag_ce",
    "answer_tokens_seen",
    "timings",
    "memory",
    "env",
    "step_stats_every",
    "checkpoints",
    "stats_error",
)


def thin_rows(rows: list[Any], every: int | None) -> list[Any]:
    """One step-statistics row per `every` steps (rows at multiples of it), plus the last row."""
    if every is None or not rows:
        return rows
    keep = [r for r in rows if isinstance(r, dict) and int(r.get("step") or 0) % every == 0]
    return keep if keep and keep[-1] is rows[-1] else [*keep, rows[-1]]


def progress_of(curve: list[dict[str, Any]]) -> tuple[float | None, int | None, int, float | None]:
    """(best dev CE, its step, last evaluated step, last dev CE) of a live curve."""
    points = [p for p in curve if isinstance(p.get("dev_ce"), int | float)]
    if not points:
        return (None, None, 0, None)
    best = min(points, key=lambda p: p["dev_ce"])
    return (
        best["dev_ce"],
        best.get("step"),
        int(points[-1].get("step") or 0),
        points[-1]["dev_ce"],
    )


def record_metrics(result: dict[str, Any] | None, curve: list[dict[str, Any]]) -> dict[str, Any]:
    """The statistics a job record holds (its RunResult, or only the live curve)."""
    doc: dict[str, Any] = {k: (result or {}).get(k) for k in RECORD_METRICS_KEYS}
    doc["curve"] = curve
    doc["step_stats"] = []
    return doc


# Each task's required prediction fields (mincap has no pass rule, so no pass probability).
FINAL_PREDICTION_FIELDS: dict[str, tuple[str, ...]] = {
    "minparams": ("predicted_delta", "predicted_pass_prob"),
    "mincap": ("predicted_delta",),
}
_FLAGS = {"predicted_delta": "--predicted-delta X", "predicted_pass_prob": "--pass-prob P"}
_MEANING = {
    "predicted_delta": "your estimate of the mean held-out loss difference to the reference, in "
    "nats",
    "predicted_pass_prob": "your probability that the final passes",
}


def final_prediction(
    task: str,
    candidates: dict[int, dict[str, Any]],
    rank: int,
    spec_hash: str,
    request: FinalSetIn,
) -> tuple[float | None, float | None, str | None]:
    """The prediction and note a final_set registers (notes/pilot_gpu.md 5.3, 9.2): the task's
    prediction fields are required for a new candidate; for a spec that is already registered
    (at this rank, else at another), missing values (and a missing note) are kept from its
    registration, so a replayed `nas final SPEC.json` erases nothing."""
    values: dict[str, Any] = {
        "predicted_delta": request.predicted_delta,
        "predicted_pass_prob": request.predicted_pass_prob,
        "note": request.note,
    }
    current = registered_spec(candidates, rank, spec_hash)
    if current is not None:
        values = {k: current.get(k) if v is None else v for k, v in values.items()}
    required = FINAL_PREDICTION_FIELDS.get(task, FINAL_PREDICTION_FIELDS["minparams"])
    missing = [field for field in required if values[field] is None]
    if missing:
        flags = " ".join(_FLAGS[f] for f in required)
        meaning = "; ".join(f"{_FLAGS[f].split()[0]} is {_MEANING[f]}" for f in required)
        raise BrokerError(
            400,
            f"final rejected: a new final needs your prediction ({', '.join(missing)} missing): "
            f"nas final SPEC.json {flags} ({meaning}). Registering a spec that is already "
            "registered again without them keeps its prediction.",
        )
    delta, pass_prob = values["predicted_delta"], values["predicted_pass_prob"]
    return (
        None if delta is None else float(delta),
        None if pass_prob is None else float(pass_prob),
        values["note"],
    )


def registered_spec(
    candidates: dict[int, dict[str, Any]], rank: int, spec_hash: str
) -> dict[str, Any] | None:
    """The registration that holds `spec_hash` (at `rank`, else at another rank), if any."""
    same = [c for _, c in sorted(candidates.items(), key=lambda rc: (rc[0] != rank, rc[0]))]
    return next((c for c in same if c.get("spec_hash") == spec_hash), None)


def check_rank(ep: Episode, rank: int | None) -> None:
    """400 for a rank the episode cannot register (tasks without a pass rule, and episodes
    created before ranked finals, score one final: rank 1)."""
    if rank is None or rank <= ep.max_candidates:
        return
    allowed = (
        "a single final (rank 1): ranked candidates need a task with a pass rule"
        if ep.max_candidates == 1
        else f"at most {ep.max_candidates} ranked candidates (ranks 1-{ep.max_candidates})"
    )
    raise BrokerError(400, f"final rejected: this episode scores {allowed}")


def bar_change(ep: Episode, k_before: int) -> list[str]:
    """A warning when the list's size changed the per-candidate test level (alpha / k)."""
    k = len(ep.candidates)
    old, new = candidate_alpha(ep.pass_alpha, k_before), candidate_alpha(ep.pass_alpha, k)
    if old is None or new is None or k == k_before:
        return []
    return [
        f"{k} candidate{'s' if k > 1 else ''} now: each must pass at one-sided alpha {new:.3g} "
        f"(was {old:.3g}); update the others' --pass-prob if this changes them"
    ]
