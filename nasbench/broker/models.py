"""Strict request models for broker ops: separate agent and admin payloads.

Every model forbids unknown fields and uses strict types (no "5" -> 5, no true -> 1), so a field
that only admins may set (eval_heldout, init_seed_offset, slots, ...) is rejected outright when an
agent sends it.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from nasbench.broker.common import MAX_STEPS, json_size
from nasbench.broker.finals import MAX_CANDIDATES

MAX_SPEC_BYTES = 64 * 1024
MAX_NOTE_BYTES = 2048
MAX_SUBMIT_COMBOS = 64  # specs x seeds per agent submit
MAX_ADMIN_COMBOS = 4096
AGENT_SEEDS = (0, 999)
MAX_WAIT_S = 55
STATS_EVERY = 10  # the trainer's step-statistics interval (nasbench.task.train.STATS_EVERY)
CHECKPOINT_CHUNK_BYTES = 4 * 1024 * 1024  # most bytes per `checkpoint` call (nas CHECKPOINT_CHUNK)


def _spec_size(spec: dict[str, Any]) -> dict[str, Any]:
    if json_size(spec) > MAX_SPEC_BYTES:
        raise ValueError(f"spec JSON exceeds {MAX_SPEC_BYTES // 1024} KB")
    return spec


def _note_size(note: str) -> str:
    if len(note.encode()) > MAX_NOTE_BYTES:
        raise ValueError(f"note exceeds {MAX_NOTE_BYTES} bytes")
    return note


Spec = Annotated[dict[str, Any], AfterValidator(_spec_size)]
Note = Annotated[str, AfterValidator(_note_size)]
Tag = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:/+=-]+$")]
JobId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")]
EpisodeId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")]
AgentSeed = Annotated[int, Field(ge=AGENT_SEEDS[0], le=AGENT_SEEDS[1])]
AdminSeed = Annotated[int, Field(ge=0, le=2**31 - 1)]
StopAt = Annotated[int, Field(ge=1, le=MAX_STEPS)]
Priority = Literal["normal", "high"]
WaitTimeout = Annotated[float, Field(ge=0, le=MAX_WAIT_S, allow_inf_nan=False)]
StatusFilter = Literal[
    "queued",
    "dispatched",
    "running",
    "done",
    "failed",
    "timeout",
    "cancelled",
    "expired",
    "infra_failed",
    "active",
    "finished",
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


def _check_combos(specs: list[Any], seeds: list[int], limit: int) -> None:
    if len(specs) * len(seeds) > limit:
        raise ValueError(f"{len(specs)} specs x {len(seeds)} seeds exceeds {limit} jobs per submit")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds contain duplicates")


# ---- agent payloads -------------------------------------------------------------------------


class Empty(Strict):
    pass


class ValidateIn(Strict):
    spec: Spec


class SubmitIn(Strict):
    specs: Annotated[list[Spec], Field(min_length=1, max_length=MAX_SUBMIT_COMBOS)]
    seeds: Annotated[list[AgentSeed], Field(min_length=1, max_length=MAX_SUBMIT_COMBOS)]
    stop_at: StopAt = MAX_STEPS
    note: Note | None = None
    tag: Tag | None = None
    priority: Priority = "normal"
    # Keep the best-dev and final weights of every job of this submit (`nas checkpoint`), within
    # the episode's checkpoint storage (BrokerConfig.checkpoint_quota_bytes).
    checkpoints: bool = False

    @model_validator(mode="after")
    def _combos(self) -> SubmitIn:
        _check_combos(self.specs, self.seeds, MAX_SUBMIT_COMBOS)
        return self


class JobsIn(Strict):
    status: StatusFilter | None = None
    tag: Tag | None = None
    spec_hash: (
        Annotated[str, Field(min_length=4, max_length=128, pattern=r"^[0-9a-f]+$")] | None
    ) = None
    since: Annotated[int, Field(ge=0)] | None = None
    limit: Annotated[int, Field(ge=1, le=500)] = 50


class JobIn(Strict):
    job_id: JobId


def _every(value: int) -> int:
    if value % STATS_EVERY:
        raise ValueError(f"must be a multiple of {STATS_EVERY} (one statistics row per 10 steps)")
    return value


class MetricsIn(Strict):
    job_id: JobId
    # One step-statistics row per `every` steps (default: every row, one per 10 steps).
    every: Annotated[int, Field(ge=STATS_EVERY, le=MAX_STEPS), AfterValidator(_every)] | None = None


class CheckpointIn(Strict):
    job_id: JobId
    which: Literal["best", "final"] = "best"
    offset: Annotated[int, Field(ge=0)] = 0
    length: Annotated[int, Field(ge=1, le=CHECKPOINT_CHUNK_BYTES)] = CHECKPOINT_CHUNK_BYTES


class WaitIn(Strict):
    job_ids: Annotated[list[JobId], Field(min_length=1, max_length=256)] | None = None
    all: bool = False
    timeout: WaitTimeout = 50


class CancelIn(Strict):
    job_ids: Annotated[list[JobId], Field(min_length=1, max_length=256)] | None = None
    queued: bool = False
    tag: Tag | None = None

    @model_validator(mode="after")
    def _one_target(self) -> CancelIn:
        if (self.job_ids is None) == (not self.queued):
            raise ValueError("give exactly one of job_ids or queued=true")
        if self.tag is not None and not self.queued:
            raise ValueError("tag only applies with queued=true")
        return self


class LedgerIn(Strict):
    since: Annotated[int, Field(ge=0)] = 0
    limit: Annotated[int, Field(ge=1, le=200)] = 50


class SpecsIn(Strict):
    sort: Literal["params", "dev", "delta", "n", "recent"] = "delta"
    top: Annotated[int, Field(ge=1, le=500)] = 20


class BaselineIn(Strict):
    name: Annotated[str, Field(min_length=1, max_length=32)] | None = None


Rank = Annotated[int, Field(ge=1, le=MAX_CANDIDATES)]


class FinalSetIn(Strict):
    spec: Spec
    # None: the spec replaces the whole list as its only candidate (rank 1); a rank: it replaces
    # that rank only (broker/finals.py; tasks with a pass rule allow ranks 1-3).
    rank: Rank | None = None
    note: Note | None = None
    predicted_delta: Annotated[float, Field(ge=-10, le=10, allow_inf_nan=False)] | None = None
    predicted_pass_prob: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None


class FinalClearIn(Strict):
    rank: Rank


# ---- admin payloads -------------------------------------------------------------------------

Label = Annotated[str, Field(max_length=200)]
Short = Annotated[str, Field(min_length=1, max_length=128)]


class CreateEpisodeIn(Strict):
    task: Short
    wallclock_sec: Annotated[int, Field(ge=60, le=7 * 86400)]
    slots: Annotated[int, Field(ge=1, le=64)]
    label: Label = ""
    model: Short
    route: Literal["anthropic", "openai", "openrouter", "gemini"]
    effort: Short
    meta: dict[str, Any] = Field(default_factory=dict[str, Any])
    idempotency_key: Annotated[str, Field(min_length=1, max_length=200)]
    max_inflight: Annotated[int, Field(ge=1, le=256)] = 8
    rotate_key: bool = False
    # Two keys instead of one (the common track; hardening key split): `agent_key` with scope
    # "nas" for the sandbox and `llm_key` with scope "llm" for the Harbor host's model calls.
    key_split: bool = False

    @model_validator(mode="after")
    def _meta_size(self) -> CreateEpisodeIn:
        if json_size(self.meta) > 16 * 1024:
            raise ValueError("meta exceeds 16 KB")
        return self


class EpisodeIn(Strict):
    episode_id: EpisodeId


class CloseEpisodeIn(Strict):
    episode_id: EpisodeId
    reason: Label = "closed by admin"


class ListIn(Strict):
    active_only: bool = False


MAX_ADMIN_NOTE_DATA_BYTES = 4096


def _note_data_size(data: dict[str, Any]) -> dict[str, Any]:
    if json_size(data) > MAX_ADMIN_NOTE_DATA_BYTES:
        raise ValueError(f"data JSON exceeds {MAX_ADMIN_NOTE_DATA_BYTES} bytes")
    return data


class NoteIn(Strict):
    """An operator or monitor note on an episode (e.g. a spend alert from scripts/watch.py): kept
    in the event log and shown in the episode export's `admin_actions`. Never sent to the agent."""

    episode_id: EpisodeId
    kind: Annotated[str, Field(min_length=1, max_length=40, pattern=r"^[a-z0-9_]+$")]
    message: Label = ""
    data: Annotated[dict[str, Any], AfterValidator(_note_data_size)] = Field(
        default_factory=lambda: {}
    )


class AdminSubmitIn(Strict):
    specs: Annotated[list[Spec], Field(min_length=1, max_length=MAX_ADMIN_COMBOS)]
    seeds: Annotated[list[AdminSeed], Field(min_length=1, max_length=MAX_ADMIN_COMBOS)]
    stop_at: StopAt = MAX_STEPS
    eval_heldout: bool = False
    init_seed_offset: Annotated[int, Field(ge=0, le=2**31 - 1)] = 0
    tag: Tag | None = None
    note: Note | None = None
    priority: Priority = "normal"

    @model_validator(mode="after")
    def _combos(self) -> AdminSubmitIn:
        _check_combos(self.specs, self.seeds, MAX_ADMIN_COMBOS)
        return self


class ReferenceRunIn(Strict):
    spec: Spec
    seed: AdminSeed
    result: dict[str, Any]


class SetReferencesIn(Strict):
    task: Short
    name: Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[a-z0-9_]+$")]
    runs: Annotated[list[ReferenceRunIn], Field(max_length=1000)]


class SetCapacityIn(Strict):
    gpus: Annotated[int, Field(ge=0, le=64)]  # GPU pool: admin_slots + GPU episodes
    admin_slots: Annotated[int, Field(ge=0, le=64)] | None = None
    mock_slots: Annotated[int, Field(ge=0, le=64)] | None = None  # pool of mock episodes


class AdminJobsIn(Strict):
    episode_id: EpisodeId | None = None
    status: StatusFilter | None = None
    tag: Tag | None = None
    since: Annotated[int, Field(ge=0)] | None = None
    limit: Annotated[int, Field(ge=1, le=5000)] = 500


class AdminWaitIn(Strict):
    job_ids: Annotated[list[JobId], Field(min_length=1, max_length=5000)]
    all: bool = False
    timeout: WaitTimeout = 50


class AdminCancelIn(Strict):
    job_ids: Annotated[list[JobId], Field(min_length=1, max_length=5000)]


def describe_validation_error(exc: ValidationError, limit: int = 3) -> str:
    """'payload.seeds.0: Input should be a valid integer; ...' without echoing input values."""
    parts: list[str] = []
    for err in exc.errors(include_url=False, include_input=False, include_context=False)[:limit]:
        loc = ".".join(str(x) for x in err["loc"]) or "payload"
        msg = str(err["msg"]).removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}")
    more = exc.error_count() - limit
    return "; ".join(parts) + (f" (+{more} more)" if more > 0 else "")
