"""Batch planning, resumable state, run manifest and Harbor trial configs for scripts/run_matrix.py.

Each (cell, replicate) is a unit. Units run in randomized balanced blocks: replicate r of every
cell forms block r, shuffled with the batch's `block_seed`. A unit's trial is named
`<batch>-u<NNN>-a<attempt>`, which is also the episode's idempotency key and stays under Modal's
64-character sandbox-name limit.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import random
import statistics
import subprocess
import time
from collections.abc import Awaitable, Callable, Mapping, MutableMapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import urlsplit

import harbor
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
from harbor.models.trial.config import VerifierConfig as TrialVerifierConfig
from pydantic import BaseModel, Field

from nasbench.agents import adaptations
from nasbench.agents.adaptations import (
    AGENT_FACING_CHANGES,
    EMPTY_REPLY_WAIT_S,
    IDLE_RULE,
    PRECOMPACT_NOTICE,
    PRECOMPACT_RULE,
    REASONING_STATE_RULE,
    TERMINUS_AUTO_FIXES,
    TERMINUS_MAX_OUTPUT_TOKENS,
    cell_adaptations,
    common_limits,
)
from nasbench.agents.batch import AGENT_IMPORT_PATHS, AgentText, BatchConfig, Cell, TaskText
from nasbench.agents.cli_config import compaction_triggers
from nasbench.agents.hostlogs import TERMINUS_SANDBOX_LOGS, TRIAL_PHASES, host_nas_dir
from nasbench.agents.tracks import TRACK_REASONING_STATE, track_of
from nasbench.roster import roster

if TYPE_CHECKING:
    from nasbench.modal_support.egress import EgressInfo

SANDBOX_SLACK_S = 1800  # sandbox lifetime = wallclock + 30 min (DESIGN section 8)
MAX_ATTEMPTS = 2  # a unit interrupted by the harness is rerun once (DESIGN section 10)
MAX_VOID_RERUNS = 1  # a unit whose episode is voided (runs/<batch>/VOID.json) is rerun once
REPO = Path(__file__).resolve().parents[2]

UnitStatus = Literal["pending", "running", "done", "failed", "interrupted", "voided"]


class Unit(BaseModel):
    index: int
    cell: Cell
    replicate: int

    def trial_name(self, batch: str, attempt: int) -> str:
        return f"{batch}-u{self.index:03d}-a{attempt}"


def plan_units(config: BatchConfig) -> list[Unit]:
    """Every cell once per block, blocks in replicate order, cells shuffled within a block."""
    rng = random.Random(config.block_seed)
    units: list[Unit] = []
    for replicate in range(config.n):
        block = list(config.cells)
        rng.shuffle(block)
        units += [
            Unit(index=len(units) + i, cell=cell, replicate=replicate)
            for i, cell in enumerate(block)
        ]
    return units


class UnitState(BaseModel):
    status: UnitStatus = "pending"
    attempts: int = 0
    trials: list[str] = Field(default_factory=lambda: [])
    exception: str | None = None
    updated_utc: str = ""
    voided: list[str] = Field(default_factory=lambda: [])  # trials whose episode was voided


class MatrixState(BaseModel):
    """`runs/<batch>/state.json`: rewritten atomically after every transition."""

    batch: str
    units: dict[str, UnitState] = Field(default_factory=lambda: {})

    @classmethod
    def load(cls, path: Path, batch: str) -> MatrixState:
        if path.exists():
            return cls.model_validate_json(path.read_text())
        return cls(batch=batch)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=1))
        tmp.replace(path)

    def unit(self, unit: Unit) -> UnitState:
        return self.units.setdefault(str(unit.index), UnitState())

    def mark(self, unit: Unit, status: UnitStatus, **changes: Any) -> None:
        state = self.unit(unit)
        updated = state.model_copy(
            update={"status": status, "updated_utc": datetime.now(UTC).isoformat(), **changes}
        )
        self.units[str(unit.index)] = updated

    def recover(self) -> list[str]:
        """After a crash, units still marked running were interrupted; returns their trials."""
        lost = [s.trials[-1] for s in self.units.values() if s.status == "running" and s.trials]
        for key, state in self.units.items():
            if state.status == "running":
                self.units[key] = state.model_copy(update={"status": "interrupted"})
        return lost

    def runnable(self, unit: Unit, rerun_failed: bool) -> bool:
        state = self.unit(unit)
        if state.status == "pending":
            return True
        if state.status == "voided":
            # One rerun in all: an interrupted attempt's rerun that is voided is not rerun again
            # (fairness-r3 FR3-7: it got a third attempt).
            return len(state.voided) <= MAX_VOID_RERUNS and state.attempts < MAX_ATTEMPTS
        retry = state.status == "interrupted" or (rerun_failed and state.status == "failed")
        return retry and state.attempts < MAX_ATTEMPTS

    def apply_voids(self, void: dict[str, str], episodes: dict[str, str]) -> list[str]:
        """Mark every unit whose latest trial's episode is in VOID.json (`void`: episode id ->
        reason; `episodes`: trial name -> episode id) as voided, so it is rerun once as a new
        attempt linked to it (DESIGN section 10). Returns one line per newly voided unit."""
        lines: list[str] = []
        for key, state in self.units.items():
            if not state.trials or state.status in ("running", "voided", "pending"):
                continue
            trial = state.trials[-1]
            episode = episodes.get(trial)
            if episode is None or episode not in void or trial in state.voided:
                continue
            rerun = len(state.voided) < MAX_VOID_RERUNS and state.attempts < MAX_ATTEMPTS
            self.units[key] = state.model_copy(
                update={
                    "status": "voided",
                    "voided": [*state.voided, trial],
                    "updated_utc": datetime.now(UTC).isoformat(),
                }
            )
            action = "rerun once" if rerun else "already rerun once: not rerun again"
            lines.append(f"unit {key} trial {trial} ({episode}) voided: {void[episode]} ({action})")
        return lines


def trial_episodes(batch_dir: Path) -> dict[str, str]:
    """Trial name -> episode id of every trial of a batch (results.jsonl, else the trial's own
    `host/nas/episode.jsonl`, `agent/nas/` before 2026-11-15)."""
    episodes: dict[str, str] = {}
    results = batch_dir / "results.jsonl"
    if results.exists():
        for line in results.read_text().splitlines():
            record = json.loads(line) if line.strip() else {}
            if record.get("trial") and record.get("episode_id"):
                episodes[str(record["trial"])] = str(record["episode_id"])
    trials = batch_dir / "trials"
    for trial_dir in sorted(trials.iterdir()) if trials.exists() else []:
        if trial_dir.name not in episodes and (episode := episode_id_of(trial_dir)) is not None:
            episodes[trial_dir.name] = episode
    return episodes


def agent_kwargs(config: BatchConfig, cell: Cell, egress_url: str) -> dict[str, Any]:
    return {
        "nas_task": config.task,
        "nas_wallclock_sec": config.wallclock_sec,
        "nas_slots": config.slots,
        "nas_effort": cell.effort,
        "nas_gateway_url": egress_url,
        "nas_gateway_host": config.gateway_host,
        "nas_egress": config.egress,
        "nas_admin": config.admin,
        "nas_batch": config.batch,
        "nas_pilot": config.pilot,
        "nas_executor": config.executor,
        "nas_mock_factor": config.mock_factor,
        "nas_context_policy": config.policy_for(cell),
        "nas_compact_tokens": config.compact_tokens,
        "nas_cache_ttl": config.anthropic_cache_ttl,
    }


def egress_url_for(config: BatchConfig, proxy_url: str | None) -> str:
    """The URL a trial's sandbox uses as its gateway: its egress proxy, or (direct egress) the
    gateway itself."""
    if config.egress == "proxy":
        if not proxy_url:
            raise ValueError("egress = 'proxy' needs the trial's proxy URL")
        return proxy_url.rstrip("/")
    return config.gateway_url.rstrip("/")


def trial_config(
    config: BatchConfig,
    unit: Unit,
    attempt: int,
    task_dir: Path,
    trials_dir: Path,
    proxy_url: str | None = None,
) -> TrialConfig:
    """One Harbor trial: our agent, the Modal environment in the batch's app, no verifier. The
    sandbox's whole allowlist (fixed at creation: task.toml lists no hosts) is the host of its
    egress URL."""
    egress_url = egress_url_for(config, proxy_url)
    egress_host = urlsplit(egress_url).hostname or ""
    return TrialConfig(
        task=TaskConfig(path=task_dir),
        trial_name=unit.trial_name(config.batch, attempt),
        trials_dir=trials_dir,
        agent=AgentConfig(
            import_path=AGENT_IMPORT_PATHS[unit.cell.agent],
            model_name=unit.cell.harbor_model,
            kwargs=agent_kwargs(config, unit.cell, egress_url),
            # An explicit list stops Harbor from adding inference hosts to the allowlist.
            extra_allowed_hosts=[egress_host],
            # Terminus-2: only the sandbox files the harness uses come back into `<trial>/agent`
            # (regular files of these names; the sandbox's world-writable /logs/agent replaced
            # the host's own records there before; security-r7 SEC-R7-1). Native agents keep
            # Harbor's whole download (their CLI state; deferred).
            include_logs=(list(TERMINUS_SANDBOX_LOGS) if unit.cell.agent == "terminus-2" else []),
        ),
        environment=EnvironmentConfig(
            type=EnvironmentType.MODAL,
            kwargs={
                "app_name": config.modal_app,
                "sandbox_timeout_secs": config.wallclock_sec + SANDBOX_SLACK_S,
            },
            # The sandbox's network baseline from creation on (one policy for its whole life).
            extra_allowed_hosts=[egress_host],
        ),
        verifier=TrialVerifierConfig(disable=True),
    )


def cli_versions(config: BatchConfig) -> dict[str, str | None]:
    """Pinned CLI version of every agent in the batch (None for Terminus-2's host-side loop)."""
    versions: dict[str, str | None] = {}
    for agent in sorted({cell.agent for cell in config.cells}):
        module_name, _, class_name = AGENT_IMPORT_PATHS[agent].partition(":")
        agent_class = getattr(importlib.import_module(module_name), class_name)
        versions[agent] = getattr(agent_class, "PINNED_VERSION", None)
    return versions


def _sha256_of(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(REPO).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def code_fingerprint() -> dict[str, Any]:
    """Git commit of the harness plus hashes of the frozen agent-facing code."""

    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
        return result.stdout.strip()

    agents = sorted(
        p for p in (REPO / "nasbench" / "agents").glob("*") if p.suffix in (".py", ".txt")
    )
    gateway = sorted((REPO / "nasbench" / "gateway").glob("*.py"))
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "nasbench", "harbor_tasks")),
        # The continuation template and hook live in the nas CLI; its hash is in the render
        # summary. The agents' harness text (fallbacks, CLI settings) is hashed here.
        "agents_code_sha256": _sha256_of(agents),
        "gateway_policy_sha256": _sha256_of(gateway) if gateway else None,
        # Prices, provider pins, effort mapping, limits and adapters of every model.
        "roster_sha256": roster().sha256,
    }


def egress_manifest(config: BatchConfig) -> dict[str, Any]:
    """What the batch's egress is (frozen across the batch): mode, proxy image and config."""
    from nasbench.modal_support import egress

    record: dict[str, Any] = {"mode": config.egress}
    if config.egress == "proxy":
        conf = egress.nginx_config(config.gateway_host)
        record |= {
            "nginx_image": egress.NGINX_IMAGE,
            "nginx_conf_sha256": hashlib.sha256(conf.encode()).hexdigest(),
            "egress_code_sha256": _sha256_of([Path(egress.__file__)]),
        }
    return record


def context_manifest(config: BatchConfig) -> dict[str, Any]:
    """Each track's context policy and where each agent of the batch compacts (prompt tokens, or
    the CLI default); UX-3. Under "equal", Terminus-2 compacts each model at min(compact_tokens,
    85% of its window) (`compact_at`, per cell)."""
    triggers: dict[str, int | str] = {}
    compact_at: dict[str, int] = {}
    for cell in config.cells:
        agent = cell.agent
        triggers[agent] = compaction_triggers(config.policy_for(cell), config.compact_tokens)[agent]
        if agent == "terminus-2":
            compact_at[cell.slug] = common_limits(cell.model, config.compact_tokens).compact_at
    return {
        "by_track": config.track_policies(),
        "forced": config.context_policy,  # a pilot's override, else None
        "compact_tokens": config.compact_tokens,
        "triggers": triggers,
        "compact_at": compact_at,
        "tracks": {cell.agent: track_of(cell.agent) for cell in config.cells},
        "reasoning_state": {
            track_of(cell.agent): TRACK_REASONING_STATE[track_of(cell.agent)]
            for cell in config.cells
        },
    }


def harness_manifest(config: BatchConfig) -> dict[str, Any]:
    """What the harness does differently per cell (`adaptations`: the roster facts it runs under,
    effort as sent, reply tools and their tool_choice, output caps, the Gemini route), the common
    output cap, Terminus-2's parser auto-fixes (the same for every model), and the agent-facing
    text changes in force."""
    from nasbench.agents.terminus_llm import NO_EVENT_TIMEOUT_S, READ_TIMEOUT_S

    return {
        "terminus_max_output_tokens": TERMINUS_MAX_OUTPUT_TOKENS,
        # One no-event watchdog and client read timeout for every route (fairness-r8 FR8-2).
        "terminus_no_event_timeout_s": NO_EVENT_TIMEOUT_S,
        "terminus_read_timeout_s": READ_TIMEOUT_S,
        "terminus_parser_auto_fixes": list(TERMINUS_AUTO_FIXES),
        "terminus_reasoning_state": REASONING_STATE_RULE,
        "terminus_empty_commands_wait_s": EMPTY_REPLY_WAIT_S,
        # The pre-compaction notice and the ended-terminal rule (2026-11-16; notes/hardening.md
        # "Pre-compaction notice and terminal restart").
        "terminus_precompact_notice": {"rule": PRECOMPACT_RULE, "text": PRECOMPACT_NOTICE},
        "terminus_terminal_ended": {
            "policy": adaptations.TERMINAL_ENDED_POLICY,
            "restart_max": adaptations.TERMINAL_RESTART_MAX,
            "rule": adaptations.terminal_ended_rule(adaptations.TERMINAL_ENDED_POLICY),
        },
        "idle_rule": IDLE_RULE,
        "roster_sha256": roster().sha256,
        "cells": {
            cell.slug: cell_adaptations(
                cell.agent,
                cell.route,
                cell.model,
                cell.effort,
                config.compact_tokens,
                config.anthropic_cache_ttl,
            )
            for cell in config.cells
        },
        "agent_facing_changes": list(AGENT_FACING_CHANGES),
    }


def build_manifest(
    config: BatchConfig,
    render_summary: dict[str, Any],
    image_id: str | None,
    deployed_code: dict[str, str] | None = None,
    agent_text: AgentText | None = None,
) -> dict[str, Any]:
    """The run manifest (DESIGN section 10): everything that must stay frozen across a batch,
    including hashes of the code the deployed broker reports it runs (`deployment_problems`) and
    where TASK.md's numbers came from (the frozen protocol's sha256, or a pilot's placeholders)."""
    return {
        "batch": config.batch,
        "pilot": config.pilot,
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config.model_dump(mode="json"),
        "render": render_summary,
        "image_id": image_id,
        "cli_versions": cli_versions(config),
        "context_policy": context_manifest(config),
        "agent_text": agent_text.manifest() if agent_text is not None else None,
        "harbor_version": harbor.__version__,
        # The libraries that implement the common track (fairness-r8 FR8-5): LiteLLM drives
        # every Terminus-2 model call; the lock file pins the rest.
        "litellm_version": package_version("litellm"),
        "uv_lock_sha256": uv_lock_sha256(),
        "modal_app": config.modal_app,
        "egress": egress_manifest(config),
        "prompt_cache": {"anthropic_ttl": config.anthropic_cache_ttl},
        "harness": harness_manifest(config),
        "deployed_code": deployed_code,
        **code_fingerprint(),
    }


# A Harbor host whose clock differs from the broker's by more than this cannot run a batch: the
# host closes episodes at the deadline by its own clock, so a host ahead voids every episode
# (closed early) and one behind closes late and storms resumes (fairness-r2 FR2-6).
MAX_CLOCK_SKEW_S = 5.0


def broker_clock(status: Any) -> float | None:
    """The broker's time in an admin status: `now_unix` (a float, since hardening round 3), else
    `now_utc` plus half a second (it is cut to whole seconds, so the true time is within the
    second after it; soak-r3 SOAK-R3-7 measured that bias against the 5-s limit). A bare
    `now_utc` string is read the same way. None if there is no readable time."""
    if isinstance(status, dict):
        now_unix = status.get("now_unix")  # pyright: ignore[reportUnknownMemberType]
        if isinstance(now_unix, int | float) and not isinstance(now_unix, bool):
            return float(now_unix)
        status = status.get("now_utc")  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(status, str):
        return None
    try:
        return datetime.fromisoformat(status.replace("Z", "+00:00")).timestamp() + 0.5
    except ValueError:
        return None


def clock_skew_s(status: Any, sent: float, received: float) -> float | None:
    """The host clock minus the broker's, from an admin status (or its `now_utc`) fetched
    between `sent` and `received` (host times; the broker read its clock in between, so the
    midpoint is compared; `broker_clock`). None if the status has no readable time."""
    broker = broker_clock(status)
    return None if broker is None else (sent + received) / 2 - broker


CLOCK_RTT_MAX_S = 1.0  # samples with a longer round trip do not estimate the skew


def clock_estimate(samples: Sequence[tuple[float, float, Any]]) -> dict[str, Any]:
    """The host clock's skew from (sent, received, status) samples of the broker's admin status
    (soak-r4 SOAK-R4-5: on a busy host one sample's round trip biased the 10-minute re-check by
    +1.3 to +1.7 s). The broker read its clock between `sent` and `received`, so each sample
    bounds the skew to [sent - broker, received - broker]; `lo`/`hi` intersect those bounds,
    `skew` is the median midpoint of the samples whose round trip is under CLOCK_RTT_MAX_S (else
    of the fastest sample), and `rtt_s` / `broker_to_receive_s` describe each sample."""
    usable: list[tuple[float, float, float]] = []
    for sent, received, status in samples:
        broker = broker_clock(status)
        if broker is not None:
            usable.append((sent, received, broker))
    if not usable:
        return {"skew_s": None, "lo_s": None, "hi_s": None, "rtt_s": [], "broker_to_receive_s": []}
    fast = [u for u in usable if u[1] - u[0] < CLOCK_RTT_MAX_S] or [
        min(usable, key=lambda u: u[1] - u[0])
    ]
    lo = max(sent - broker for sent, _, broker in usable)
    hi = min(received - broker for _, received, broker in usable)
    return {
        "skew_s": round(statistics.median((a + b) / 2 - c for a, b, c in fast), 3),
        "lo_s": round(lo, 3) if lo <= hi else None,
        "hi_s": round(hi, 3) if lo <= hi else None,
        "rtt_s": [round(b - a, 3) for a, b, _ in usable],
        "broker_to_receive_s": [round(b - c, 3) for _, b, c in usable],
    }


def clock_estimate_problem(
    estimate: Mapping[str, Any], limit_s: float = MAX_CLOCK_SKEW_S
) -> str | None:
    """`clock_problem` judged from bounds where the samples give them: only a skew whose whole
    interval [lo, hi] is past the limit is a problem (soak-r4 SOAK-R4-5)."""
    lo, hi, skew = estimate.get("lo_s"), estimate.get("hi_s"), estimate.get("skew_s")
    if isinstance(lo, float) and isinstance(hi, float):
        if -limit_s <= hi and lo <= limit_s:
            return None
        return clock_problem(lo if lo > limit_s else hi, limit_s)
    return clock_problem(skew if isinstance(skew, float) else None, limit_s)


def clock_problem(skew: float | None, limit_s: float = MAX_CLOCK_SKEW_S) -> str | None:
    """Why a host with this skew must not run trials (None if it may)."""
    if skew is None or abs(skew) <= limit_s:
        return None
    side = "ahead of" if skew > 0 else "behind"
    return (
        f"the Harbor host's clock is {abs(skew):.1f} s {side} the broker's (limit {limit_s:.0f} "
        "s): episodes would close early or late; fix the host's time sync (chrony/NTP)"
    )


def deployment_problems(
    status: dict[str, Any], config: BatchConfig, local_code: dict[str, str], text: TaskText
) -> list[str]:
    """Why the deployed app (its admin `status`) cannot run this batch as rendered (QUAL-3,
    QUAL-6): it runs other code than this checkout (the sandbox image's CLI and TASK.md come from
    the checkout), its scheduler is stale, or its mincap limit is not the cap TASK.md states."""
    from nasbench.modal_support.provenance import drift

    service = status.get("service") or {}
    problems: list[str] = []
    differs = drift(service.get("code"), local_code)
    if differs:
        problems.append(f"deployed code differs from this checkout in {differs} (redeploy)")
    if service.get("scheduler_stale"):
        problems.append("the broker's scheduler is stale")
    if config.task == "mincap" and text.cap_params is not None:
        stated = int(text.cap_params.replace(",", ""))
        enforced = (status.get("tasks") or {}).get("mincap") or {}
        if (enforced.get("max_params"), enforced.get("inclusive")) != (stated, True):
            problems.append(f"broker mincap limit {enforced} != TASK.md cap {stated:,}")
        if text.cap_name and enforced.get("reference") != text.cap_name:
            problems.append(
                f"broker mincap reference {enforced.get('reference')!r} != TASK.md cap "
                f"{text.cap_name!r}"
            )
    return problems


FROZEN_KEYS = (
    "instruction_sha256",
    "task_toml_sha256",
    "rule_sha256",
    "dockerfile_sha256",
    "nas_cli_sha256",
    "build_context_sha256",
)


def package_version(name: str) -> str | None:
    """An installed distribution's version (None if it is not installed)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def uv_lock_sha256() -> str | None:
    """The sha256 of the checkout's uv.lock (every pinned dependency), None without one."""
    path = REPO / "uv.lock"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def manifest_drift(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Frozen fields that changed between an existing manifest and a fresh render (the libraries
    too since fairness-r8 FR8-5: Harbor, LiteLLM and the lock file)."""
    drift = [key for key in FROZEN_KEYS if old["render"].get(key) != new["render"].get(key)]
    for key in (
        "image_id",
        "harbor_version",
        "litellm_version",
        "uv_lock_sha256",
        "cli_versions",
        "context_policy",
        "agents_code_sha256",
        "gateway_policy_sha256",
        "deployed_code",
        "egress",
        "prompt_cache",
        "agent_text",
        "harness",
    ):
        if old.get(key) != new.get(key):
            drift.append(key)
    return drift


EGRESS_WATCH_S = 30.0  # how often run_matrix polls each trial's egress proxy (alive, healthy)
EGRESS_STALL_S = 5.0  # a health check slower than this is a stall (a partial outage)


class EgressHandle(Protocol):
    """What run_matrix needs of a trial's egress proxy (`nasbench.modal_support.egress`)."""

    info: EgressInfo | None

    async def alive(self) -> bool: ...

    async def healthy(self) -> tuple[bool, str]: ...

    async def gateway_healthy(self) -> tuple[bool, str]: ...

    async def access_log(self) -> str: ...

    async def stop(self) -> None: ...


def _egress_event(path: Path, event: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    append_result(path, {"event": event, **fields})


async def _check(probe: Callable[[], Awaitable[tuple[bool, str]]]) -> tuple[bool, str]:
    try:
        return await probe()
    except Exception as exc:  # a failed check must not end the watch for the episode
        return False, f"{type(exc).__name__}: {exc}"[:300]


async def watch_egress(
    proxy: EgressHandle,
    trial_task: asyncio.Task[Any],
    events: Path,
    *,
    wallclock_s: float | None = None,
    interval_s: float = EGRESS_WATCH_S,
    clock: Callable[[], float] = time.time,
) -> str | None:
    """Watch a trial's egress proxy; returns why the trial was cancelled, or None once it ends.

    Every `interval_s` the proxy sandbox must be alive (if it exited, the sandbox can no longer
    reach the gateway for the rest of the episode: cancel) and the gateway's /healthz must answer
    through it. Failed checks make one continuous outage, recorded as `egress_outage_start` and
    `egress_outage_end {start, seconds, scope}` (`open_at_end` if the trial ended during it).
    Each failure also probes the gateway directly from the Harbor host: if that fails too, the
    gateway itself is down (`scope: "gateway"`, a fault of every episode, measured by the
    gateway's own heartbeat; never cancelled), else the proxy is (`scope: "proxy"`). One proxy
    outage longer than the void limit (`lost_limit_s(wallclock_s)`, which already voids the
    episode) cancels the trial like a dead proxy, so it stops spending LLM and GPU time
    (faults-r1 F5: a frozen nginx cut a trial off for 3 of its 10 minutes unnoticed). The void
    rule counts proxy outage seconds as harness lost time (`nasbench.scoring.void`)."""
    from nasbench.scoring.void import lost_limit_s

    limit_s = lost_limit_s(wallclock_s)
    outage: dict[str, Any] | None = None
    last_ok: float | None = None  # when the last passing health check ended

    def end_outage(now: float, **extra: Any) -> None:
        nonlocal outage
        if outage is not None:
            seconds = round(max(0.0, now - outage["start"]), 1)
            _egress_event(events, "egress_outage_end", **outage, seconds=seconds, **extra)
            outage = None

    try:
        while not trial_task.done():
            await asyncio.sleep(interval_s)
            if trial_task.done():
                break
            try:
                alive = await proxy.alive()
            except Exception as exc:  # Modal API trouble is not a dead proxy
                error = f"{type(exc).__name__}: {exc}"[:300]
                _egress_event(events, "egress_poll_error", error=error)
                continue
            if not alive:
                reason = "egress proxy sandbox exited"
                end_outage(clock(), open_at_end=True)
                _egress_event(events, "egress_lost", reason=reason)
                trial_task.cancel()
                return reason
            checked = clock()
            ok, detail = await _check(proxy.healthy)
            now = clock()
            if ok and now - checked > EGRESS_STALL_S and outage is None:
                # A slow health check is a stall shorter than the watch interval (faults-r4
                # FR4-7: freezes under 30 s were invisible): a partial outage of its measured
                # length, by the scope the direct gateway probe gives.
                direct_at = clock()
                direct_ok, _ = await _check(proxy.gateway_healthy)
                direct_s = clock() - direct_at
                scope = "proxy" if direct_ok and direct_s <= EGRESS_STALL_S else "gateway"
                _egress_event(
                    events,
                    "egress_outage_end",
                    start=checked,
                    scope=scope,
                    detail=f"health check took {now - checked:.1f} s ({detail})",
                    seconds=round(now - checked, 1),
                    stall=True,
                )
                continue
            if ok:
                end_outage(now)
                last_ok = now
                continue
            _egress_event(events, "egress_unhealthy", detail=detail)
            direct_ok, direct = await _check(proxy.gateway_healthy)
            scope = "proxy" if direct_ok else "gateway"
            if outage is not None and outage["scope"] != scope:
                end_outage(now)  # the gateway came back (or went down): a new outage
            if outage is None:
                # From the end of the last passing check (faults-r8 FR8-4: the proxy may have
                # frozen right after it; conservative, a rerun, not a bias, as for host stalls),
                # else from the start of the failing one (faults-r7 FR7-2: from its end, a
                # 90.5-s freeze counted 42.5 s).
                begin = last_ok if last_ok is not None and last_ok <= checked else checked
                outage = {"start": begin, "scope": scope, "detail": detail}
                if not direct_ok:
                    outage["gateway_detail"] = direct
                _egress_event(events, "egress_outage_start", **outage)
            if scope == "proxy" and now - outage["start"] > limit_s:
                reason = (
                    f"egress proxy not forwarding for {now - outage['start']:.0f} s "
                    f"(void limit {limit_s:.0f} s): {detail}"
                )
                end_outage(now, open_at_end=True)
                _egress_event(events, "egress_lost", reason=reason)
                trial_task.cancel()
                return reason
    finally:
        end_outage(clock(), open_at_end=True)
    return None


HOST_STALL_INTERVAL_S = 1.0  # how often `watch_host_stalls` wakes
HOST_STALL_LATE_S = 5.0  # a wake later than this is a host stall (void.HOST_STALL_MIN_S)
HOST_STALLS_FILE = "host_stalls.jsonl"  # void.HOST_STALLS_FILE


def boottime() -> float:
    """Seconds on CLOCK_BOOTTIME (counts through a system suspend, never stepped by NTP;
    CLOCK_MONOTONIC stops while suspended), else wall time where it does not exist."""
    try:
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    except (AttributeError, OSError):
        return time.time()


async def watch_host_stalls(
    batch_dir: Path,
    interval_s: float = HOST_STALL_INTERVAL_S,
    late_s: float = HOST_STALL_LATE_S,
    *,
    clock: Callable[[], float] = boottime,
    wall: Callable[[], float] = time.time,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_stall: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Record the Harbor host's own stalls (faults-r7 FR7-1): wakes every `interval_s` in the
    event loop that runs the trials (on the common track Terminus-2's whole agent loop), and a
    wake more than `late_s` late (the loop blocked, the process stopped, the VM paused or
    suspended) appends `{start, end, seconds, pid}` to `<batch>/host_stalls.jsonl`: from when it
    should have woken to when it did, in wall time, the length measured on `clock`
    (CLOCK_BOOTTIME). Append mode, so restarts and resumed runs add to one file. The void rule
    counts each stall inside an episode's window as harness lost time; the checker flags it
    (`host_stall`) with the trials that were in an end-of-run phase then (`phases`, from
    `hostlogs.TRIAL_PHASES`; security-r8 SEC-R8-2). Runs until cancelled."""
    path = batch_dir / HOST_STALLS_FILE
    last = clock()
    phases = dict(TRIAL_PHASES)
    while True:
        await sleep(interval_s)
        now, now_wall = clock(), wall()
        late = (now - last) - interval_s
        if late > late_s:
            end = now_wall
            stall: dict[str, Any] = {
                "start": round(end - late, 3),
                "end": round(end, 3),
                "seconds": round(late, 1),
                "pid": os.getpid(),
            }
            # The trials in an end-of-run phase before or after the stall: its likely source
            # (security-r8 SEC-R8-2; for review, the void rule is unchanged).
            if during := {**phases, **TRIAL_PHASES}:
                stall["phases"] = during
            try:
                append_result(path, stall)
            except OSError:
                pass
            if on_stall is not None:
                on_stall(stall)
        last = now
        phases = dict(TRIAL_PHASES)


async def finish_egress(proxy: EgressHandle, trial_dir: Path) -> dict[str, Any]:
    """Collect the proxy's access log into `<trial>/egress/`, stop the proxy, return a summary
    (flags = fronting attempts seen at the proxy; DESIGN section 10 reviews them). The log is
    read capped (`EgressProxy.access_log`) and parsed in a worker thread, off the event loop that
    runs every trial (security-r8 SEC-R8-2: a 508-MB log held it 2.9 s)."""

    try:
        text = await proxy.access_log()
    finally:
        await proxy.stop()
    size = getattr(proxy, "access_log_bytes", None)
    return await asyncio.to_thread(
        write_egress_files,
        trial_dir,
        text,
        proxy.info,
        log_bytes=size if isinstance(size, int) else None,
    )


def write_egress_files(
    trial_dir: Path,
    text: str,
    info: EgressInfo | None,
    *,
    reaped: bool = False,
    host: str | None = None,
    log_bytes: int | None = None,
) -> dict[str, Any]:
    """`<trial>/egress/access.jsonl` and `summary.json` from a proxy's access log (also used by
    the reaper for a dead host's trial, `reaped`); returns the results.jsonl summary. The proxy's
    tunnel host comes from `info`, else `host` (the reaper reads it from the proxy sandbox),
    else it is taken as the most common `Host` in the log (`host_inferred`): without one every
    request looked like a Host-fronting attempt (fairness-r3 FR3-4). `log_bytes` is the proxy
    log's full size: when `text` is shorter (read capped, security-r8 SEC-R8-2) the summary says
    `log_truncated` and its counts cover only the part read."""
    from collections import Counter

    from nasbench.modal_support.egress import parse_access_log, summarize_access_log

    records = parse_access_log(text)
    egress_host = info.host if info else host
    inferred = False
    if not egress_host:
        hosts = Counter(str(r.get("host") or "").split(":")[0] for r in records)
        hosts.pop("", None)
        egress_host, inferred = (hosts.most_common(1)[0][0] if hosts else ""), bool(hosts)
    summary = summarize_access_log(records, egress_host)
    out = trial_dir / "egress"
    out.mkdir(parents=True, exist_ok=True)
    (out / "access.jsonl").write_text(text)
    # A live proxy's log always has at least its readiness checks: an empty one was lost with a
    # dead proxy, and its counts are unknown, not zero (faults-r1 F11).
    log_lost = not text.strip()
    truncated = log_bytes is not None and log_bytes > len(text.encode())
    full = {"proxy": info.record() if info else None, **summary, "log_lost": log_lost}
    full |= {"log_bytes": log_bytes, "log_truncated": truncated}
    full |= {"host": egress_host or None, "host_inferred": inferred}
    if reaped:
        full["saved_by"] = "reaper"
    (out / "summary.json").write_text(json.dumps(full, indent=1, default=str))
    return {
        "host": egress_host or None,
        "requests": None if log_lost else summary["requests"],
        "websockets": summary["websockets"],
        "flag_counts": summary["flag_counts"],
        "flagged": summary["flagged"],
        "log_lost": log_lost,
        "log_truncated": truncated,
    }


def append_result(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps({"t": time.time(), **record}, default=str) + "\n")


PROVIDER_KEY_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "WANDB_API_KEY",
)


def scrub_provider_keys(environ: MutableMapping[str, str]) -> list[str]:
    """Drop provider keys from the Harbor host's environment: no agent needs them (the gateway
    holds the real keys), and nothing can then forward them into a sandbox by accident."""
    return [name for name in PROVIDER_KEY_VARS if environ.pop(name, None) is not None]


def episode_id_of(trial_dir: Path) -> str | None:
    """The episode id the host recorded in `nas/episode.jsonl` (`hostlogs.host_nas_dir`: the
    host's own directory, `agent/nas` for batches from before), if it got that far."""
    path = host_nas_dir(trial_dir) / "episode.jsonl"
    if not path.exists():
        return None
    first = path.read_text().splitlines()[0]
    return str(json.loads(first)["episode_id"])
