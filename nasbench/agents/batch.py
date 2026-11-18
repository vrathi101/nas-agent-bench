"""Batch configuration shared by scripts/render_task.py and scripts/run_matrix.py.

A batch is one rendered task (one gateway, one episode length, one slot count, one frozen text)
run for `n` replicates of each cell. Example `batches/<name>.toml`:

    batch = "full-20261120a"
    task = "minparams"
    pilot = false             # required: pilot batches are excluded from results (DESIGN 10)
    wallclock_sec = 16200
    slots = 4
    n = 8
    gateway_url = "https://<gateway host>"   # the gateway itself (*.modal.run)
    # egress = "proxy"        # default: each episode reaches the gateway only through its own
    #                         # egress proxy (notes/egress.md); "direct" = pilots only (SEC-1)
    admin = "modal"
    # executor = "mock"       # mock soaks: CPU mock jobs, est_seconds x mock_factor each; up
    #                         # to 16 // slots episodes at once (the mock pool, not the GPU cap)
    # mock_factor = 0.25
    # anthropic_cache_ttl = "1h"  # Claude prompt-cache TTL (default; "5m" = the API default)
    # modal_app = "nasbench-dev-<name>"   # dev batches keep their sandboxes out of nasbench-agents
    # compact_tokens = 230000 # the common track's compaction trigger (UX-3)

    [[cells]]
    agent = "claude-code"
    route = "anthropic"
    model = "claude-haiku-5-5"

Every cell's model must be in the model roster (`nasbench/roster.toml`) for its route, at one of
its effort levels; scored batches run usable models only (notes/roster_v2.md).

TASK.md's numbers (pass rule, scoring seeds, reference seeds, the V2 cap) are rendered from
results/calibration/FROZEN_PROTOCOL.json (`agent_text`; STAT-6 / QUAL-4), never typed into a
scored batch. A pilot batch (`pilot = true`) may instead give placeholders, marked as such:

    [text]
    placeholder = true
    rule = "paired_t20"

TASK.md states no noise numbers and no compute cap (amended 2026-11-15, notes/hardening.md
"Upstream alignment": agents judge the noise from the 50 baseline reference runs); the retired
fields (RETIRED_TEXT_FIELDS) are still accepted, and ignored, in the protocol and in older
batch files.

Context compaction follows the cell's track (UX-3, nasbench.agents.tracks): the vendor CLIs keep
their own ("native"), the common track compacts at `compact_tokens` ("equal"). Only a pilot may
force one policy on every cell with `context_policy = "native" | "equal"`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import tomllib
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nasbench.agents.cli_config import (
    CLAUDE_CODE_MIN_COMPACT_TOKENS,
    COMPACT_TOKENS,
    MIN_COMPACT_TOKENS,
    CacheTTL,
)
from nasbench.agents.heartbeat import AGENT_APP_NAME
from nasbench.agents.models import ModelRef, Route
from nasbench.agents.tracks import (
    AGENT_TRACKS,
    TRACK_CONTEXT_POLICY,
    ContextPolicy,
    Track,
    track_of,
)
from nasbench.modal_support.egress import EgressMode
from nasbench.roster import RosterError, roster

# Harbor import paths of the nasbench agents, by the short name used in batch configs.
AGENT_IMPORT_PATHS: dict[str, str] = {
    "claude-code": "nasbench.agents.claude_code:NasClaudeCode",
    "codex": "nasbench.agents.codex:NasCodex",
    "gemini-cli": "nasbench.agents.gemini_cli:NasGeminiCli",
    "terminus-2": "nasbench.agents.terminus:NasTerminus2",
    "opencode": "nasbench.agents.opencode:NasOpenCode",
    "pi": "nasbench.agents.pi:NasPi",
}
# The gateway routes each agent's client can use (`cli_config.gateway_base_url`).
AGENT_ROUTES: dict[str, tuple[Route, ...]] = {
    "claude-code": ("anthropic", "openrouter"),
    "codex": ("openai", "openrouter"),
    "gemini-cli": ("gemini",),
    "terminus-2": ("anthropic", "openai", "openrouter"),
    "opencode": ("anthropic",),
    "pi": ("anthropic",),
}
# Exploratory cells (DESIGN D7) need the image variant with their CLIs preinstalled.
EXPLORATORY_AGENTS = frozenset(a for a, track in AGENT_TRACKS.items() if track == "exploratory")
# DESIGN D10 (amended 2026-11-16): at most 16 H100s at once, in total;
# modal_support.names.MAX_GPU_CONTAINERS is the same cap on gpu_job.
GLOBAL_GPU_CAP = 16
# The broker's mock-episode slot pool (BrokerConfig.mock_capacity; admin set_capacity can change
# the deployed value). Mock episodes never hold GPUs, so the D10 cap does not apply to them.
MOCK_POOL_SLOTS = 16
PROTOCOL_PATH = (
    Path(__file__).resolve().parents[2] / "results" / "calibration" / "FROZEN_PROTOCOL.json"
)
CAP_FIELDS = ("cap_params", "cap_name", "cap_desc", "cap_ref_seeds")
# TASK.md values retired on 2026-11-15 (notes/hardening.md "Upstream alignment"): the noise
# section's numbers and the compute cap and job limit. Accepted (FROZEN_PROTOCOL.json agent_text
# and older batch files carry them) and dropped: never rendered, never in a manifest.
RETIRED_TEXT_FIELDS = (
    "base_mean",
    "base_sd",
    "pair_sd",
    "pair_sd_lo",
    "pair_sd_hi",
    "rerun_sd",
    "cap_mean",
    "cap_sd",
    "job_limit_min",
    "est_cap_min",
    "flops_cap",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskText(_Strict):
    """Agent-visible numbers and the frozen pass rule; strings keep their exact formatting.

    From FROZEN_PROTOCOL.json `agent_text` (`text_from_protocol`), or, in a pilot batch only, typed
    in its `[text]` table with `placeholder = true`."""

    placeholder: bool = Field(
        default=False, description="typed placeholder numbers (pilot batches only)"
    )
    rule: str = Field(description="file stem in harbor_tasks/_shared/rules")
    n_scoring_seeds: int = 20
    ref_seeds: str = "0-49"
    # mincap only
    cap_params: str | None = None
    cap_name: str | None = None
    cap_desc: str | None = None
    cap_ref_seeds: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _drop_retired(cls, data: Any) -> Any:
        if isinstance(data, dict):
            fields = cast(dict[str, Any], data)
            return {k: v for k, v in fields.items() if k not in RETIRED_TEXT_FIELDS}
        return data

    def missing_for(self, task: str) -> list[str]:
        """Fields `task` needs that are not set (mincap: every cap_* field)."""
        if task != "mincap":
            return []
        return [name for name in CAP_FIELDS if getattr(self, name) is None]


class Cell(_Strict):
    """One (agent, route, model, effort) cell. The model must be in the roster for the route
    (`nasbench/roster.toml`), with the effort among its levels: a model without reasoning takes
    effort "none"; see notes/roster_v2.md."""

    agent: str
    route: Route
    model: str
    effort: Literal["none", "low", "medium", "high", "xhigh", "max"] = "high"

    @model_validator(mode="after")
    def _known_agent(self) -> Cell:
        if self.agent not in AGENT_IMPORT_PATHS:
            raise ValueError(f"unknown agent {self.agent!r}; known: {sorted(AGENT_IMPORT_PATHS)}")
        if self.route not in AGENT_ROUTES[self.agent]:
            raise ValueError(
                f"{self.agent} cannot use the {self.route} route (routes: "
                f"{list(AGENT_ROUTES[self.agent])})"
            )
        try:
            entry = roster().get(self.model, self.route)
            entry.check_level(self.effort)
        except RosterError as exc:
            raise ValueError(str(exc)) from None
        if entry.state == "excluded":
            raise ValueError(f"{self.model} is excluded from the roster: {entry.reason}")
        return self

    @property
    def status(self) -> str:
        """The model's roster status."""
        return roster().get(self.model).status

    @property
    def harbor_model(self) -> str:
        return str(ModelRef(route=self.route, model=self.model))

    @property
    def slug(self) -> str:
        model = self.model.replace("/", "-").replace(".", "_")
        return f"{self.agent}__{self.route}__{model}__{self.effort}"


class BatchConfig(_Strict):
    batch: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    task: Literal["minparams", "mincap"]
    wallclock_sec: int = Field(ge=300)
    slots: int = Field(ge=1, le=GLOBAL_GPU_CAP)
    n: int = Field(default=1, ge=1)
    # Required: pilot episodes are excluded from results (score.py and report.py skip them) and
    # may use placeholder TASK.md numbers; anything else needs the frozen protocol.
    pilot: bool
    gateway_url: str
    # How sandboxes reach the gateway (SEC-1, notes/egress.md): "proxy" = through a per-episode
    # egress proxy whose tunnel host is the sandbox's whole allowlist; "direct" = the gateway's
    # own *.modal.run host (reaches every public Modal app by Host fronting; pilots only).
    egress: EgressMode = "proxy"
    admin: str = "modal"
    # Mock soaks (DESIGN 11.4): jobs run as CPU mock jobs sleeping est_seconds x mock_factor.
    executor: Literal["gpu", "mock"] = "gpu"
    mock_factor: float = Field(default=1.0, gt=0, le=10)
    # Anthropic prompt-cache TTL for Claude Code and Terminus-2 on Claude models (notes/
    # pilot_mock.md): "1h" outlives the longest `nas wait` (540 s); writes cost 2x base input
    # instead of 1.25x. One value per batch, recorded in the manifest.
    anthropic_cache_ttl: CacheTTL = "1h"
    # Modal app of the sandboxes; dev batches use their own `nasbench-dev-*` app.
    modal_app: str = Field(default=AGENT_APP_NAME, pattern=r"^nasbench-(agents|dev-[\w.-]+)$")
    max_concurrent: int | None = Field(default=None, ge=1)
    # Every runnable unit at once or not at all (fairness-r9 FR9-1; all 16 at once
    # for the OpenAI run): run_matrix checks the deployed pool before starting anything and
    # refuses (with the commands that would clear it) rather than running in waves.
    all_at_once: bool = False
    block_seed: int = 0
    # Each track's policy (nasbench.agents.tracks; recorded in the manifest). A pilot may force
    # one policy on every cell, e.g. to soak-test "equal" on the vendor CLIs.
    context_policy: ContextPolicy | None = None
    # Below CLAUDE_CODE_MIN_COMPACT_TOKENS only in pilots and without a Claude Code cell forced
    # to "equal" (a pilot checking that compaction fires, soak-r3 SOAK-R3-2).
    compact_tokens: int = Field(default=COMPACT_TOKENS, ge=MIN_COMPACT_TOKENS, le=900_000)
    text: TaskText | None = None  # pilots only (placeholders); see the module docstring
    cells: list[Cell] = Field(min_length=1)

    @model_validator(mode="after")
    def _checks(self) -> BatchConfig:
        url = urlsplit(self.gateway_url)
        if url.scheme != "https" or not url.hostname or url.path not in ("", "/"):
            raise ValueError("gateway_url must be https://<host> with no path")
        if self.text is not None:
            if not self.pilot:
                raise ValueError(
                    "a scored batch takes TASK.md's numbers from FROZEN_PROTOCOL.json: remove "
                    "[text] (STAT-6; pilots may give placeholders with placeholder = true)"
                )
            if not self.text.placeholder:
                raise ValueError(
                    "a pilot's [text] must say placeholder = true: its numbers are not the frozen "
                    "ones (omit [text] to use FROZEN_PROTOCOL.json)"
                )
            if self.text.missing_for(self.task):
                raise ValueError("mincap needs every text.cap_* field")
        if self.context_policy is not None and not self.pilot:
            forced = sorted(
                {c.agent for c in self.cells if self.track_policy(c) != self.context_policy}
            )
            if forced:
                raise ValueError(
                    f"context_policy {self.context_policy!r} differs from the track policy of "
                    f"{forced}: scored batches use one policy per track (UX-3: native CLIs "
                    "'native', common track 'equal'); remove context_policy"
                )
        if self.compact_tokens < CLAUDE_CODE_MIN_COMPACT_TOKENS:
            if not self.pilot:
                raise ValueError(
                    f"compact_tokens under {CLAUDE_CODE_MIN_COMPACT_TOKENS:,} is for pilots only"
                )
            claude = [
                c.model
                for c in self.cells
                if c.agent == "claude-code" and self.policy_for(c) == "equal"
            ]
            if claude:
                raise ValueError(
                    f"compact_tokens {self.compact_tokens:,} is below Claude Code's smallest "
                    f"auto-compact window ({CLAUDE_CODE_MIN_COMPACT_TOKENS:,}): {claude} would "
                    "run it under the 'equal' policy"
                )
        if self.egress == "direct" and not self.pilot:
            raise ValueError("scored batches need egress = 'proxy' (SEC-1, notes/egress.md)")
        broken = sorted({f"{c.model} ({c.status})" for c in self.cells if c.status != "usable"})
        if broken and not self.pilot:
            raise ValueError(
                f"scored batches run usable roster models only; not usable: {broken} (a pilot "
                "may re-check a broken model)"
            )
        if len({cell.agent in EXPLORATORY_AGENTS for cell in self.cells}) > 1:
            raise ValueError("exploratory and vendor/common-track cells need separate batches")
        return self

    @staticmethod
    def track_policy(cell: Cell) -> ContextPolicy:
        return TRACK_CONTEXT_POLICY[track_of(cell.agent, cell.model)]

    def policy_for(self, cell: Cell) -> ContextPolicy:
        """The cell's context policy: its track's, unless a pilot forces one for every cell."""
        return self.context_policy or self.track_policy(cell)

    def track_policies(self) -> dict[Track, ContextPolicy]:
        """The context policy of each track in the batch (for the manifest)."""
        return {track_of(c.agent, c.model): self.policy_for(c) for c in self.cells}

    @property
    def exploratory(self) -> bool:
        """Whether the batch runs on the exploratory image variant."""
        return self.cells[0].agent in EXPLORATORY_AGENTS

    @property
    def gateway_host(self) -> str:
        host = urlsplit(self.gateway_url).hostname
        assert host is not None
        return host

    @property
    def pool_slots(self) -> int:
        """Slots of the broker pool the batch's episodes draw from: the global GPU cap (DESIGN
        D10) for GPU batches, the mock pool for mock batches."""
        return GLOBAL_GPU_CAP if self.executor == "gpu" else MOCK_POOL_SLOTS

    @property
    def concurrency(self) -> int:
        """Episodes at once: never more slots than the batch's pool (GPU batches: never more GPU
        slots than the global cap, DESIGN D10)."""
        return self.concurrency_in(self.pool_slots)

    def concurrency_in(self, pool_slots: int) -> int:
        """Episodes at once in a pool of `pool_slots` (at least one; `max_concurrent` caps it)."""
        fit = max(1, pool_slots // self.slots)
        return min(fit, self.max_concurrent) if self.max_concurrent else fit

    def deployed_free_slots(self, status: Mapping[str, Any] | None) -> int | None:
        """Free slots of the batch's pool in the deployed broker's admin status (None if it
        does not say): a mock batch's mock pool less the mock slots open episodes hold; a GPU
        batch's GPU pool, never above the D10 cap, less `reserved_slots` (the slots of every
        open GPU episode plus the admin reservation; fairness-r9 FR9-1: other open episodes
        were not subtracted), or less the admin slots alone in a status without
        `reserved_slots`."""
        status = status or {}

        def number(name: str) -> int | None:
            value = status.get(name)
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        if self.executor == "mock":
            pool = number("mock_capacity")
            if pool is None:
                return None
            return pool - (number("reserved_mock_slots") or 0)
        capacity = number("capacity")
        if capacity is None:
            return None
        reserved = number("reserved_slots")
        if reserved is None:
            return min(GLOBAL_GPU_CAP, capacity - (number("admin_slots") or 0))
        return min(GLOBAL_GPU_CAP, capacity) - reserved

    def deployed_concurrency(self, status: Mapping[str, Any] | None) -> int:
        """`concurrency` within the deployed broker's free pool (`deployed_free_slots`;
        set_capacity may have resized it, and other open episodes hold slots): a broker without
        room would refuse the extra episodes with a 409."""
        free = self.deployed_free_slots(status)
        return self.concurrency if free is None else self.concurrency_in(max(0, free))

    def all_at_once_problems(self, status: Mapping[str, Any] | None, units: int) -> list[str]:
        """Why `units` episodes of this batch cannot all start at once on the deployed broker
        (`all_at_once`; fairness-r9 FR9-1), each with the command that would clear it (never
        run automatically). A scored batch also needs an otherwise idle broker: no admin
        reservation, no other open episode (GPU or mock), so its inputs serve only this batch.
        Empty when there is nothing to check (no status) or nothing is wrong."""
        if status is None:
            return []
        problems: list[str] = []
        free = self.deployed_free_slots(status)
        need = units * self.slots
        if free is not None and need > free:
            problems.append(
                f"{units} episodes x {self.slots} slots = {need} > {free} free slots in the "
                f"deployed {self.executor} pool (capacity {status.get('capacity')}, admin_slots "
                f"{status.get('admin_slots')}, reserved_slots {status.get('reserved_slots')}): "
                "close the other open episodes or run admin set_capacity {gpus: 16, "
                "admin_slots: 0} when nothing else is scoring"
            )
        if units > self.concurrency:
            problems.append(f"{units} units but the batch runs at most {self.concurrency} at once")
        if not self.pilot:
            admin = status.get("admin_slots")
            if admin:
                problems.append(
                    f"admin_slots {admin}: a scored batch starts on an idle broker; run admin "
                    "set_capacity {gpus: 16, admin_slots: 0} once no scoring runs"
                )
            if status.get("reserved_slots") and not admin:
                problems.append(
                    f"reserved_slots {status.get('reserved_slots')}: other GPU episodes are "
                    "open; wait for them or close them (admin close_episode)"
                )
            others = status.get("open_episodes")
            if isinstance(others, list) and others:
                problems.append(
                    f"{len(others)} other episodes are open: a scored batch starts on an idle "
                    "broker (wait for them, or admin close_episode)"  # pyright: ignore
                )
            if status.get("reserved_mock_slots"):
                problems.append(
                    f"reserved_mock_slots {status.get('reserved_mock_slots')}: mock episodes are "
                    "open on the same broker"
                )
        return problems

    @classmethod
    def load(cls, path: Path) -> BatchConfig:
        return cls.model_validate(tomllib.loads(path.read_text()))


class ProtocolTextError(ValueError):
    """TASK.md's numbers cannot come from the frozen protocol (missing or too old)."""


@dataclass(frozen=True)
class AgentText:
    """The TASK.md numbers a batch renders and where they came from (run manifest)."""

    text: TaskText
    source: Literal["frozen_protocol", "placeholder"]
    protocol_path: str | None = None
    protocol_sha256: str | None = None
    est_seconds_coefficients: dict[str, float] | None = None

    def manifest(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "protocol_path": self.protocol_path,
            "protocol_sha256": self.protocol_sha256,
            "values": self.text.model_dump(),
        }


def text_from_protocol(document: dict[str, Any], task: str) -> TaskText:
    """TASK.md's numbers for `task` from a FROZEN_PROTOCOL.json document (`agent_text`)."""
    block = document.get("agent_text")
    if not isinstance(block, dict):
        raise ProtocolTextError(
            "the frozen protocol has no agent_text (frozen before STAT-6): re-freeze with "
            "`scripts/calibrate.py analyze --freeze ...` (delete FROZEN_PROTOCOL.json first)"
        )
    fields: dict[str, Any] = dict(block)
    if task != "mincap":  # minparams agents never see the V2 cap (leak rule UX-7)
        fields = {k: v for k, v in fields.items() if k not in CAP_FIELDS}
    try:
        text = TaskText.model_validate(fields)
    except ValidationError as exc:
        raise ProtocolTextError(f"the frozen protocol's agent_text is malformed: {exc}") from exc
    if text.placeholder or text.missing_for(task):
        raise ProtocolTextError(f"the frozen protocol's agent_text is incomplete for {task}")
    return text


def resolve_text(config: BatchConfig, protocol_path: Path = PROTOCOL_PATH) -> AgentText:
    """The batch's TASK.md numbers: a pilot's placeholder `[text]`, else the frozen protocol's
    (ProtocolTextError if there is none: scored batches need the freeze first)."""
    if config.text is not None:
        return AgentText(config.text, "placeholder")
    if not protocol_path.exists():
        raise ProtocolTextError(
            f"{protocol_path} does not exist: TASK.md's numbers come from the frozen protocol "
            "(scripts/calibrate.py analyze --freeze); pilots may give placeholders in [text]"
        )
    raw = protocol_path.read_bytes()
    document = json.loads(raw)
    coefficients = document.get("est_seconds_coefficients")
    return AgentText(
        text_from_protocol(document, config.task),
        "frozen_protocol",
        str(protocol_path),
        hashlib.sha256(raw).hexdigest(),
        (
            {str(k): float(v) for k, v in coefficients.items()}
            if isinstance(coefficients, dict)
            else None
        ),
    )
