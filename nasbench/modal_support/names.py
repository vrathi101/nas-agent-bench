"""Names and limits shared by the Modal app, its jobs and its clients (Python 3.10, stdlib only)."""

from __future__ import annotations

from typing import Literal

APP_NAME = "nasbench"
BROKER_CLASS = "Broker"
GATEWAY_FUNCTION = "gateway"
GATEWAY_LABEL = f"{APP_NAME}-gateway"

# The shared state belongs to the app: a copy of modal_app.py under another APP_NAME gets its own
# Dicts and Volumes (and the broker refuses to lead from any app but the deployed APP_NAME). Never
# take these from an environment variable: containers re-import this module without it.
# broker mirror: dispatch:<job> tokens (None once the job is final) and the leader record
STATE_DICT = f"{APP_NAME}-state"
KEYS_DICT = f"{APP_NAME}-keys"  # sha256(agent key) -> key record (read by the gateway)
PROGRESS_DICT = f"{APP_NAME}-progress"  # progress_key(job, attempt) -> live record written by jobs
STATE_VOLUME = f"{APP_NAME}-state"  # the broker's event log (authoritative state)
GATEWAY_LOGS_VOLUME = f"{APP_NAME}-gateway-logs"  # <episode>.jsonl per-call gateway records

# The frozen V2 cap (FROZEN_PROTOCOL.json v2.cap.params and .name, the reference set mincap deltas
# pair against), passed to the broker container at deploy time through a Secret; unset before
# calibration is frozen (the broker's default limits apply).
V2_CAP_ENV = "NASBENCH_V2_CAP_PARAMS"
V2_CAP_NAME_ENV = "NASBENCH_V2_CAP_NAME"

# The gateway's heartbeat and restart record in STATE_DICT (faults-r1 F3; the broker's own is
# `service.ALIVE_KEY`): GATEWAY_ALIVE_KEY = {container, unix}, written every GATEWAY_ALIVE_EVERY_S;
# GATEWAY_STARTS_KEY = [{ts, ready_ts, container, prev_alive_ts, prev_container}], appended by
# every gateway container before it accepts connections. The broker's export turns them into
# `gateway_restarts` / `gateway_downtime_s` for the episode's window.
GATEWAY_ALIVE_KEY = "gateway_alive"
GATEWAY_STARTS_KEY = "gateway_starts"
GATEWAY_ALIVE_EVERY_S = 10.0
GATEWAY_STARTS_KEPT = 500

STATE_DIR = "/state"
GATEWAY_LOGS_DIR = "/gateway-logs"
MOCK_CURVES_DIR = "/root/mock_curves"  # recorded runs (repro/results) inside the mock image

JobKind = Literal["gpu", "mock"]
JOB_KINDS: tuple[JobKind, ...] = ("gpu", "mock")

# DESIGN D10: hard cap on concurrent H100s (gpu_job max_containers): 16 since 2026-11-16
# (the first scored run: 16 one-slot episodes at once; 4 before).
MAX_GPU_CONTAINERS = 16
# The broker's concurrent inputs (`@modal.concurrent`): every GPU episode's `nas` calls at the
# gateway's per-key cap (gateway NAS_MAX_INFLIGHT 8 + the hook's 1) for MAX_GPU_CONTAINERS
# one-slot episodes, plus 16 for admin ops, scoring and the harness (64 until 2026-11-16, when
# 4 GPU episodes x 8 fit it).
BROKER_MAX_INPUTS = MAX_GPU_CONTAINERS * 9 + 16
MAX_MOCK_CONTAINERS = 64  # mock_job max_containers: the most mock slots set_capacity accepts
# No job time limit (amended 2026-11-15, notes/hardening.md "Upstream alignment"): an agent job
# runs until it is done, cancelled, out of memory or at its episode's deadline (the trainer stops
# itself there, and the broker cancels it). The Modal timeout of gpu_job / mock_job is Modal's
# maximum (24 h); training stops by itself (status "timeout") TRAIN_BACKSTOP_S after the job
# starts, between two steps, so held-out scoring, the statistics and the return fit unless a
# single step (the step-0 evaluation, a compile) outlives it: then the job's watchdog marks the
# attempt and the executor charges Modal's timeout as `timeout` (round 9, faults-r9 FR9-1,
# security-r9 SEC-R9-1; jobs.backstop_result). Agent jobs reach it only in an episode longer
# than about a day; scoring jobs have no other time cap.
JOB_TIMEOUT_S = 86_400
TRAIN_BACKSTOP_S = JOB_TIMEOUT_S - 1_800

# Per-job files (amended 2026-11-15): Volume JOBS_VOLUME, mounted at JOBS_DIR by the job
# functions (write) and the broker (read). Each finished attempt writes
# <episode>/<job>/a<attempt>/metrics.json (the full training statistics, no held-out data) and,
# if the job asked for checkpoints, best.pt and final.pt (state_dicts) next to it.
JOBS_VOLUME = f"{APP_NAME}-jobs"
JOBS_DIR = "/jobs"
METRICS_FILE = "metrics.json"


def progress_key(job_id: str, attempt: int) -> str:
    """Key of a job attempt's live record in PROGRESS_DICT."""
    return f"{job_id}#{attempt}"


def steps_key(job_id: str, attempt: int) -> str:
    """Key of a job attempt's live step statistics in PROGRESS_DICT (separate from the progress
    record, which the broker polls every second)."""
    return f"{progress_key(job_id, attempt)}:steps"


def job_dir(episode_id: str, job_id: str, attempt: int) -> str:
    """A job attempt's directory in JOBS_VOLUME, relative to its mount."""
    return f"{episode_id}/{job_id}/a{attempt}"


def dispatch_key(job_id: str) -> str:
    """Key of a job's current dispatch token in STATE_DICT (written by the broker's mirror)."""
    return f"dispatch:{job_id}"
