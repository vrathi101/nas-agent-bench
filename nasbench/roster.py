"""The model roster (v2): every model the benchmark may run, in one file (`roster.toml`).

One `[[model]]` entry per model, keyed by the id a client sends on the model's first route. The
gateway takes from it the list price, the OpenRouter provider pin, the effort mapping and the
routes a key may use; Terminus-2 takes the context window, the output limit and the reply adapter;
`run_matrix` checks every batch cell against it. Adding a model means adding one entry (and
running `scripts/roster_check.py` on it). Field reference and statuses: notes/roster_v2.md.

Effort modes (how a cell's effort level reaches the model; the gateway pins it on every call):
- `adaptive`: Anthropic adaptive thinking with `output_config.effort` = the level;
- `budget`: Anthropic extended thinking with `budget_tokens` from the level (pre-adaptive
  models), plus `output_config.effort` where the model takes it (`effort_param`); over OpenRouter
  (and for Gemini 2.5) OpenRouter turns `reasoning.effort` into the budget itself;
- `reasoning_effort`: OpenAI / OpenRouter `reasoning.effort` = the level (graded);
- `on_off`: OpenRouter `reasoning.effort` too, but the model only switches reasoning on (no
  grading, or always on); its only level is `high`;
- `none`: no reasoning; the gateway removes every reasoning field; its only level is `none`.

Stdlib only (Python 3.11+ for tomllib): the gateway imports it in the service image.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Any, Literal, cast, get_args

import tomllib

ROSTER_PATH = Path(__file__).with_name("roster.toml")
SCHEMA = 2

Route = Literal["anthropic", "openai", "openrouter", "gemini"]
ROUTES: tuple[Route, ...] = get_args(Route)
EffortMode = Literal["adaptive", "budget", "reasoning_effort", "on_off", "none"]
EFFORT_MODES: tuple[EffortMode, ...] = get_args(EffortMode)
# Terminus-2 reply transports (notes/format_adapters.md): `reply_tool` declares `reply(text)` with
# tool_choice "required", `reply_tool_auto` the same tool with "auto" (the message text is the
# reply when no tool is called), `respond_tool` declares `respond(analysis, plan, commands,
# task_complete)` with "required", `respond_tool_auto` the same tool with "auto" and a strict
# schema. No adapter = upstream's plain-text replies.
Adapter = Literal["reply_tool", "reply_tool_auto", "respond_tool", "respond_tool_auto"]
ADAPTERS: tuple[Adapter, ...] = get_args(Adapter)
# Adapters that force a tool call. Anthropic answers a forced tool_choice while thinking is on
# with a 400 or with thinking off (notes/gateway_cli_config.md, notes/format_adapters.md), so a
# Claude model may carry only `reply_tool_auto` or `respond_tool_auto`.
FORCED_ADAPTERS: frozenset[Adapter] = frozenset({"reply_tool", "respond_tool"})
CacheTTL = Literal["5m", "1h"]
Tier = Literal["flagship", "mid", "small", "legacy", "other"]
TIERS: tuple[Tier, ...] = get_args(Tier)
State = Literal["usable", "broken", "excluded"]
LEVELS = ("none", "low", "medium", "high", "xhigh", "max")

# Anthropic `budget` models: thinking budget per effort level (Claude Code's "think" is 4K and
# "megathink" 10K; `high` = 16K leaves half of Terminus-2's 32K output cap for the reply). The
# gateway lowers a budget to fit the request's max_tokens (the API needs budget < max_tokens).
DEFAULT_BUDGET_TOKENS: dict[str, int] = {
    "low": 4_096,
    "medium": 8_192,
    "high": 16_384,
    "xhigh": 24_576,
    "max": 24_576,
}
MIN_BUDGET_TOKENS = 1_024  # the Messages API minimum

# Common track context policy (UX-3): compact at `compact_tokens` (230K), or at this fraction of
# a smaller window.
COMPACT_WINDOW_FRACTION = 0.85

_ALLOWED_KEYS = frozenset(
    {
        "id",
        "lab",
        "family",
        "routes",
        "released",
        "tier",
        "open_weights",
        "price",
        "long_context",
        "price_changes",
        "context",
        "max_input",
        "max_output",
        "effort",
        "levels",
        "effort_map",
        "budget_tokens",
        "effort_param",
        "provider",
        "adapters",
        "cache_ttl",
        "precision",
        "interactions",
        "reasoning_context",
        "cap_scope",
        "state_kept",
        "upstream_sampling",
        "prompt_overhead",
        "status",
        "notes",
    }
)
# OpenAI Responses `reasoning.context` values the common track may send (fairness-r4 FR4-4):
# "all_turns" keeps earlier turns' reasoning items, which the API default drops for gpt-5.5, 5.4
# and 5.4-mini (and already counts for GPT-6.x and GPT-5.6); for gpt-5.3-codex and older it is a
# 400 ("Supported values are: auto and current_turn").
ReasoningContext = Literal["all_turns"]
REASONING_CONTEXTS: tuple[ReasoningContext, ...] = get_args(ReasoningContext)
PRECISIONS = ("bf16", "fp8", "fp4", "MXFP4", "NVFP4", "int4")
# What the request's output cap (max_tokens) bounds on the pinned endpoint (fairness-r6 FR6-2,
# measured with max_tokens 512 on a prompt that makes the model reason first; scripts/
# roster_check.py --checks cap): reply and reasoning (the default), the visible reply only (the
# reasoning runs unbounded: xAI's Grok, Kimi on Novita and SiliconFlow, Qwen3.8 2.4T on
# Alibaba), or nothing (Nova 2 Lite on Bedrock: no cap reaches the model).
CapScope = Literal["reply+reasoning", "reply", "none"]
CAP_SCOPES: tuple[CapScope, ...] = get_args(CapScope)
# Whether the pinned OpenRouter endpoint keeps the reasoning state Terminus-2 resends
# (fairness-r7 FR7-1; `scripts/roster_check.py --checks state`: one call's reasoning_details sent
# back, prompt tokens with and without them): "kept" (they count), "dropped" (the provider
# discards them: the prompt is the same with and without), "signature" (Gemini's thought
# signatures, which the prompt count does not show reliably). Absent: not measured.
StateKept = Literal["kept", "dropped", "signature"]
STATE_KEPT: tuple[StateKept, ...] = get_args(StateKept)
# Sampling parameters OpenRouter adds to the provider request when the client sends none
# (Terminus-2 sends none; fairness-r7 FR7-2; `roster_check.py --checks echo`, the provider's
# `debug.echo_upstream_body`): an inline table of these keys, plus the provider that served the
# measuring call (`served_by`). `{}` = OpenRouter adds nothing (the provider's API default);
# absent = not measured.
SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
)
# Prompt tokens a provider adds to every call that the client never sent (a default system prompt
# or chat-template preamble; fairness-r8 FR8-1, `scripts/roster_check.py --checks overhead`: the
# intercept of prompt tokens against the length of a single user message, at the cell effort).
# Template tokens per message are about 5-10, so an intercept under OVERHEAD_FLOOR is 0.
# Absent: not measured.
OVERHEAD_FLOOR = 30
# An `interactions` item scoped to one harness starts with its agent name and ": ".
INTERACTION_AGENTS = ("terminus-2", "claude-code", "codex", "gemini-cli")
_REQUIRED = ("family", "released", "tier", "price", "context", "max_output", "effort", "levels")


class RosterError(ValueError):
    """The roster file is malformed, or a model is not in it."""


@dataclass(frozen=True)
class Price:
    """List price in USD per million tokens. A request whose prompt exceeds
    `long_context_threshold` tokens is billed entirely at the multiplied rates. Providers without
    a cache-write fee carry `cache_write` = `input`; without prompt caching, `cache_read` =
    `input`."""

    input: float
    cache_read: float
    cache_write: float
    output: float
    long_context_threshold: int | None = None
    long_context_input_mult: float = 1.0
    long_context_output_mult: float = 1.0


@dataclass(frozen=True)
class PriceChange:
    """An announced list price that differs from `price` for a while, e.g. a promotion `until
    2026-11-30` or a rise `from 2026-12-01` (dates in UTC, both ends inclusive). With a date the
    gateway prices each call by the price in effect on the call's date (`Entry.price_at`);
    without one the row only labels a cost-table column."""

    label: str
    price: Price
    start: date | None = None  # the `from` field
    end: date | None = None  # the `until` field

    def applies(self, day: date) -> bool:
        if self.start is None and self.end is None:
            return False
        return (self.start is None or day >= self.start) and (self.end is None or day <= self.end)


@dataclass(frozen=True)
class Entry:
    """One roster model. Excluded entries carry only id, lab, routes, status and notes."""

    id: str
    lab: str
    routes: tuple[Route, ...]
    status: str
    family: str = ""
    released: str = ""
    tier: str = ""
    open_weights: bool = False
    price: Price | None = None
    price_changes: tuple[PriceChange, ...] = ()
    context: int = 0
    max_input: int | None = None
    max_output: int = 0
    effort: EffortMode = "none"
    levels: tuple[str, ...] = ()
    effort_map: Mapping[str, str] = field(default_factory=lambda: {})
    budget_tokens: Mapping[str, int] = field(default_factory=lambda: {})
    effort_param: bool = False
    provider: tuple[str, ...] = ()
    adapters: tuple[Adapter, ...] = ()
    # The longest Anthropic prompt-cache TTL the pinned endpoint accepts in `cache_control`
    # (Amazon Bedrock refuses a `ttl` field, so Claude served from there gets the 5-minute API
    # default); the agents use min(the batch's TTL, this).
    cache_ttl: CacheTTL = "1h"
    # The pinned endpoint's serving precision where it is known (OpenRouter's listing, notes):
    # reported per cell (fairness-r2 FR2-3), e.g. Kimi K2.5 int4 on SiliconFlow.
    precision: str | None = None
    # Known harness-model interactions, reported next to the model's scores and never adapted
    # (notes/roster_report.md 7); "terminus-2: ..." applies to that harness only.
    interactions: tuple[str, ...] = ()
    # The OpenAI `reasoning.context` Terminus-2 sends with the reasoning state (None: the API
    # default; fairness-r4 FR4-4). Only on the openai route with effort reasoning_effort.
    reasoning_context: ReasoningContext | None = None
    # What the output cap bounds on this endpoint (CAP_SCOPES; fairness-r6 FR6-2).
    cap_scope: CapScope = "reply+reasoning"
    # Whether the pinned OpenRouter endpoint keeps resent reasoning state (STATE_KEPT; None:
    # not measured; fairness-r7 FR7-1).
    state_kept: StateKept | None = None
    # What OpenRouter adds to the provider's sampling (SAMPLING_KEYS, `served_by`; {}: nothing;
    # None: not measured; fairness-r7 FR7-2).
    upstream_sampling: Mapping[str, Any] | None = None
    # Prompt tokens the provider adds to every call (OVERHEAD_FLOOR; None: not measured;
    # fairness-r8 FR8-1).
    prompt_overhead: int | None = None
    notes: str = ""

    @property
    def sampling(self) -> dict[str, float] | None:
        """The measured sampling values OpenRouter adds (`upstream_sampling` without
        `served_by`; {}: none added; None: not measured)."""
        if self.upstream_sampling is None:
            return None
        return {k: float(v) for k, v in self.upstream_sampling.items() if k in SAMPLING_KEYS}

    def interactions_for(self, agent: str) -> list[str]:
        """The interactions that apply to `agent` (unscoped ones apply to every harness)."""
        out: list[str] = []
        for item in self.interactions:
            scope, sep, text = item.partition(": ")
            if sep and scope in INTERACTION_AGENTS:
                if scope == agent:
                    out.append(text)
            else:
                out.append(item)
        return out

    @property
    def state(self) -> State:
        return cast(State, self.status.split(":", 1)[0])

    @property
    def reason(self) -> str:
        """Why the entry is broken or excluded ("" when usable)."""
        return self.status.partition(":")[2]

    @property
    def usable(self) -> bool:
        return self.state == "usable"

    def price_at(self, unix: float | None) -> Price | None:
        """The list price in effect at `unix` (UTC): a dated `price_changes` row whose dates
        contain that day, else `price` (also when `unix` is None)."""
        if unix is None or self.price is None:
            return self.price
        day = datetime.fromtimestamp(unix, UTC).date()
        for change in self.price_changes:
            if change.applies(day):
                return change.price
        return self.price

    @property
    def input_limit(self) -> int:
        """The prompt limit the provider documents (the context window if it gives none)."""
        return self.max_input or self.context

    def route_id(self, route: Route) -> str:
        """The model id a client sends on `route` (Gemini API ids drop `google/`)."""
        return self.id.removeprefix("google/") if route == "gemini" else self.id

    def check_level(self, level: str) -> None:
        if level not in self.levels:
            raise RosterError(
                f"effort {level!r} is not available for {self.id} (levels: {list(self.levels)})"
            )

    def wire_effort(self, level: str) -> str | None:
        """The effort value the gateway sends for a cell's level (None: no reasoning field)."""
        self.check_level(level)
        if self.effort == "none":
            return None
        return self.effort_map.get(level, level)

    def thinking_budget(self, level: str) -> int:
        """The Anthropic `budget_tokens` for a `budget` model at `level`."""
        self.check_level(level)
        return self.budget_tokens.get(level, DEFAULT_BUDGET_TOKENS[level])

    def compact_at(self, compact_tokens: int) -> int:
        """Where the common track compacts this model's context: `compact_tokens`, or 85% of a
        smaller window."""
        return min(compact_tokens, int(COMPACT_WINDOW_FRACTION * self.context))


@dataclass(frozen=True)
class Roster:
    entries: tuple[Entry, ...]
    sha256: str
    checked: str
    _index: Mapping[str, Entry] = field(repr=False, compare=False)

    def __iter__(self) -> Iterator[Entry]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def find(self, model: str, route: Route | None = None) -> Entry | None:
        """The entry a client id names (on `route`, if given: then it must be allowed there)."""
        entry = self._index.get(model)
        if entry is None or (route is not None and route not in entry.routes):
            return None
        if route is not None and model not in (entry.id, entry.route_id(route)):
            return None
        return entry

    def get(self, model: str, route: Route | None = None) -> Entry:
        entry = self.find(model, route)
        if entry is None:
            where = "" if route is None else f" on the {route} route"
            raise RosterError(f"{model!r} is not in the model roster{where} (nasbench/roster.toml)")
        return entry

    def usable(self) -> list[Entry]:
        return [e for e in self.entries if e.usable]


def _price(raw: Mapping[str, Any], long_context: Mapping[str, Any] | None, where: str) -> Price:
    try:
        lc = long_context or {}
        return Price(
            input=float(raw["input"]),
            cache_read=float(raw["cache_read"]),
            cache_write=float(raw["cache_write"]),
            output=float(raw["output"]),
            long_context_threshold=(
                int(lc["threshold"]) if lc.get("threshold") is not None else None
            ),
            long_context_input_mult=float(lc.get("input_mult", 1.0)),
            long_context_output_mult=float(lc.get("output_mult", 1.0)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RosterError(f"{where}: bad price {dict(raw)!r}: {exc}") from None


def _price_change(
    raw: Mapping[str, Any], mid: str, long_context: Mapping[str, Any] | None
) -> PriceChange:
    """One `price_changes` row; it keeps the entry's long-context rule (a promotion changes the
    rates, not where the long-context price starts)."""
    where = f"{mid} price_changes"
    allowed = {"label", "from", "until", "input", "cache_read", "cache_write", "output"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise RosterError(f"{where}: unknown fields {unknown}")

    def day(name: str) -> date | None:
        value = raw.get(name)
        if value is None:
            return None
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        try:
            return date.fromisoformat(str(value))
        except ValueError:
            raise RosterError(
                f"{where}: {name} must be a date (YYYY-MM-DD), not {value!r}"
            ) from None

    start, end = day("from"), day("until")
    if start is not None and end is not None and end < start:
        raise RosterError(f"{where}: until {end} is before from {start}")
    return PriceChange(str(raw.get("label", "")), _price(raw, long_context, where), start, end)


def _entry(raw: Mapping[str, Any]) -> Entry:
    mid = raw.get("id")
    if not isinstance(mid, str) or not mid:
        raise RosterError(f"an entry has no id: {dict(raw)!r}")
    unknown = sorted(set(raw) - _ALLOWED_KEYS)
    if unknown:
        raise RosterError(f"{mid}: unknown fields {unknown}")
    status = str(raw.get("status", ""))
    state, _, reason = status.partition(":")
    if state not in ("usable", "broken", "excluded") or (state != "usable") != bool(reason):
        raise RosterError(f"{mid}: status must be usable, broken:<reason> or excluded:<reason>")
    routes = tuple(raw.get("routes", ()))
    if not routes or any(r not in ROUTES for r in routes):
        raise RosterError(f"{mid}: routes must be a non-empty subset of {ROUTES}")
    lab = str(raw.get("lab", ""))
    if not lab:
        raise RosterError(f"{mid}: lab is required")
    if state == "excluded":
        return Entry(
            id=mid,
            lab=lab,
            routes=cast(tuple[Route, ...], routes),
            status=status,
            notes=str(raw.get("notes", "")),
        )
    missing = [k for k in _REQUIRED if k not in raw]
    if missing:
        raise RosterError(f"{mid}: missing {missing}")
    effort = raw["effort"]
    if effort not in EFFORT_MODES:
        raise RosterError(f"{mid}: effort must be one of {EFFORT_MODES}")
    levels = tuple(str(x) for x in raw["levels"])
    if not levels or any(x not in LEVELS for x in levels):
        raise RosterError(f"{mid}: levels must be a non-empty subset of {LEVELS}")
    if (effort == "none") != (levels == ("none",)):
        raise RosterError(f"{mid}: effort 'none' goes with levels ['none'] and only with it")
    if effort == "on_off" and levels != ("high",):
        raise RosterError(f"{mid}: an on_off model has the single level 'high' (reasoning on)")
    if raw["tier"] not in TIERS:
        raise RosterError(f"{mid}: tier must be one of {TIERS}")
    adapters: tuple[str, ...] = tuple(raw.get("adapters", ()))
    if any(a not in ADAPTERS for a in adapters) or len(adapters) > 1:
        raise RosterError(f"{mid}: adapters must be at most one of {ADAPTERS}")
    if lab == "Anthropic" and any(a in FORCED_ADAPTERS for a in adapters):
        raise RosterError(
            f"{mid}: a Claude model cannot force a tool call ({', '.join(adapters)}): Anthropic "
            "answers a forced tool_choice with a 400 or with thinking off; use reply_tool_auto "
            "(notes/format_adapters.md)"
        )
    provider = tuple(str(p) for p in raw.get("provider", ()))
    if ("openrouter" in routes or "gemini" in routes) != bool(provider):
        raise RosterError(f"{mid}: OpenRouter-served models (and only they) need a provider pin")
    if "anthropic" in routes and effort not in ("adaptive", "budget"):
        raise RosterError(f"{mid}: the anthropic route needs effort adaptive or budget")
    if "openai" in routes and effort != "reasoning_effort":
        raise RosterError(f"{mid}: the openai route needs effort reasoning_effort")
    if "gemini" in routes and not mid.startswith("google/"):
        raise RosterError(f"{mid}: the gemini route serves google/* models only")
    cache_ttl = raw.get("cache_ttl", "1h")
    if cache_ttl not in ("5m", "1h"):
        raise RosterError(f"{mid}: cache_ttl must be 5m or 1h")
    precision = raw.get("precision")
    if precision is not None and precision not in PRECISIONS:
        raise RosterError(f"{mid}: precision must be one of {PRECISIONS}")
    interactions = raw.get("interactions", [])
    if not isinstance(interactions, list) or not all(
        isinstance(x, str) and x for x in interactions  # pyright: ignore[reportUnknownVariableType]
    ):
        raise RosterError(f"{mid}: interactions must be a list of non-empty strings")
    reasoning_context = raw.get("reasoning_context")
    if reasoning_context is not None and (
        reasoning_context not in REASONING_CONTEXTS
        or routes != ("openai",)
        or effort != "reasoning_effort"
    ):
        raise RosterError(
            f"{mid}: reasoning_context must be one of {REASONING_CONTEXTS}, on a model served "
            "on the openai route only, with effort reasoning_effort"
        )
    cap_scope = raw.get("cap_scope", "reply+reasoning")
    if cap_scope not in CAP_SCOPES:
        raise RosterError(f"{mid}: cap_scope must be one of {CAP_SCOPES}")
    state_kept = raw.get("state_kept")
    if state_kept is not None and (state_kept not in STATE_KEPT or "openrouter" not in routes):
        raise RosterError(
            f"{mid}: state_kept must be one of {STATE_KEPT}, on an OpenRouter-served model"
        )
    sampling: Any = raw.get("upstream_sampling")
    if sampling is not None:
        if not isinstance(sampling, dict) or "openrouter" not in routes:
            raise RosterError(f"{mid}: upstream_sampling is a table, on OpenRouter models only")
        for key, value in cast(dict[str, Any], sampling).items():
            if key == "served_by":
                if not isinstance(value, str) or not value:
                    raise RosterError(f"{mid}: upstream_sampling.served_by must be a provider")
            elif key not in SAMPLING_KEYS:
                raise RosterError(f"{mid}: upstream_sampling keys are {SAMPLING_KEYS}, served_by")
            elif isinstance(value, bool) or not isinstance(value, int | float):
                raise RosterError(f"{mid}: upstream_sampling.{key} must be a number")
    overhead: Any = raw.get("prompt_overhead")
    if overhead is not None and (
        isinstance(overhead, bool)
        or not isinstance(overhead, int)
        or overhead < 0
        or 0 < overhead < OVERHEAD_FLOOR
    ):
        raise RosterError(
            f"{mid}: prompt_overhead is a whole number of tokens, 0 or at least {OVERHEAD_FLOOR}"
        )
    effort_map = {str(k): str(v) for k, v in dict(raw.get("effort_map", {})).items()}
    budget_tokens = {str(k): int(v) for k, v in dict(raw.get("budget_tokens", {})).items()}
    if any(k not in levels for k in [*effort_map, *budget_tokens]):
        raise RosterError(f"{mid}: effort_map / budget_tokens keys must be in levels")
    if any(b < MIN_BUDGET_TOKENS for b in budget_tokens.values()):
        raise RosterError(f"{mid}: thinking budgets start at {MIN_BUDGET_TOKENS}")
    context, max_output = int(raw["context"]), int(raw["max_output"])
    max_input = int(raw["max_input"]) if raw.get("max_input") is not None else None
    if context <= 0 or max_output <= 0 or (max_input is not None and max_input > context):
        raise RosterError(f"{mid}: bad context / max_input / max_output")
    changes = tuple(
        _price_change(c, mid, raw.get("long_context")) for c in raw.get("price_changes", ())
    )
    return Entry(
        id=mid,
        lab=lab,
        routes=cast(tuple[Route, ...], routes),
        status=status,
        family=str(raw["family"]),
        released=str(raw["released"]),
        tier=str(raw["tier"]),
        open_weights=bool(raw.get("open_weights", False)),
        price=_price(raw["price"], raw.get("long_context"), mid),
        price_changes=changes,
        context=context,
        max_input=max_input,
        max_output=max_output,
        effort=effort,
        levels=levels,
        effort_map=effort_map,
        budget_tokens=budget_tokens,
        effort_param=bool(raw.get("effort_param", False)),
        provider=provider,
        adapters=cast(tuple[Adapter, ...], adapters),
        cache_ttl=cache_ttl,
        precision=str(precision) if precision is not None else None,
        interactions=tuple(str(x) for x in interactions),  # pyright: ignore
        reasoning_context=reasoning_context,
        cap_scope=cap_scope,
        state_kept=state_kept,
        upstream_sampling=(dict(cast(dict[str, Any], sampling)) if sampling is not None else None),
        prompt_overhead=int(overhead) if overhead is not None else None,
        notes=str(raw.get("notes", "")),
    )


def parse(data: bytes) -> Roster:
    """Parse and validate roster TOML."""
    try:
        doc = tomllib.loads(data.decode())
    except tomllib.TOMLDecodeError as exc:
        raise RosterError(f"roster TOML: {exc}") from None
    if doc.get("schema") != SCHEMA:
        raise RosterError(f"roster schema must be {SCHEMA}")
    entries = tuple(_entry(raw) for raw in doc.get("model", []))
    index: dict[str, Entry] = {}
    for entry in entries:
        for name in {entry.route_id(r) for r in entry.routes}:
            if name in index:
                raise RosterError(f"duplicate roster id {name!r}")
            index[name] = entry
    return Roster(entries, hashlib.sha256(data).hexdigest(), str(doc.get("checked", "")), index)


def load(path: Path = ROSTER_PATH) -> Roster:
    return parse(path.read_bytes())


@cache
def roster() -> Roster:
    """The checked-in roster (parsed once per process)."""
    return load()
