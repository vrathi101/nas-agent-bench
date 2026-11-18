"""What OpenRouter forwards to the pinned provider, and what the output cap bounds there.

Pure helpers for `scripts/roster_check.py --checks echo cap` (hardening round 6):

- `forwarded_reasoning` reads the reasoning settings from OpenRouter's `debug.echo_upstream_body`
  (the body the provider received) in every shape measured by fairness-r6
  (`scratch/fairness-r6/effort_echo.jsonl`): `reasoning_effort`, `reasoning.effort` /
  `reasoning.enabled`, Anthropic `output_config.effort` and `thinking`, Google
  `thinkingConfig.thinkingLevel` / `thinkingBudget`.
- `echo_verdict` compares the forwarded effort with what the roster says the gateway sends
  (`Entry.wire_effort`): fairness-r6 FR6-1 found `high` clamped to medium on two models, while
  the roster, manifest and report said high; a mismatch now fails the check.
- `cap_scope_of` classifies a `max_tokens` probe (a prompt that makes the model reason first)
  into the roster's `cap_scope` (fairness-r6 FR6-2).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nasbench.roster import CapScope, Entry

# A completion within this share above max_tokens still respects the cap (Muse Spark overshoots
# by 2-4% while it caps reply and reasoning together).
CAP_TOLERANCE = 0.10


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}  # pyright: ignore[reportUnknownVariableType]


def forwarded_reasoning(upstream: Mapping[str, Any] | None) -> dict[str, Any]:
    """`{"effort": str | None, "budget": int | None, "on": bool | None}` of an upstream body:
    the effort level the provider received (lower case), a thinking budget, and whether
    reasoning is visibly on (None: nothing in the echo says, e.g. Bedrock's hidden fields)."""
    body = _dict(upstream)
    reasoning = _dict(body.get("reasoning"))
    thinking = _dict(body.get("thinking"))
    google = _dict(_dict(body.get("generationConfig")).get("thinkingConfig"))
    effort: Any = None
    for value in (
        body.get("reasoning_effort"),
        reasoning.get("effort"),
        _dict(body.get("output_config")).get("effort"),
        google.get("thinkingLevel"),
    ):
        if isinstance(value, str) and value:
            effort = value.lower()
            break
    budget: Any = thinking.get("budget_tokens", google.get("thinkingBudget"))
    budget = budget if isinstance(budget, int) and not isinstance(budget, bool) else None
    on: bool | None = None
    if (
        effort is not None
        or budget is not None
        or reasoning.get("enabled") is True
        or thinking.get("type") in ("enabled", "adaptive")
    ):
        on = True
    elif reasoning.get("enabled") is False or thinking.get("type") == "disabled":
        on = False
    return {"effort": effort, "budget": budget, "on": on}


def echo_verdict(
    entry: Entry, level: str, upstream: Mapping[str, Any] | None
) -> tuple[bool | None, dict[str, Any]]:
    """Whether the provider received the effort the roster says the gateway sends at `level`
    (True / False; None: the echo does not show it), with the details for the record.

    - `reasoning_effort` and `adaptive` models: the forwarded effort must equal
      `entry.wire_effort(level)` (no effort visible: None);
    - `on_off` models: reasoning must be on (`{enabled: true}` with no effort matches); a
      forwarded effort must equal the wire effort (Qwen3.8 27B's medium on DeepInfra, SEC-R4-5,
      now its `effort_map`; fairness-r7 FR7-5);
    - `budget` models: reasoning on, the budget recorded;
    - `none`: no reasoning switched on."""
    expected = entry.wire_effort(level)
    found = forwarded_reasoning(upstream)
    detail = {
        "expected_effort": expected,
        "forwarded_effort": found["effort"],
        "forwarded_budget": found["budget"],
        "reasoning_on": found["on"],
    }
    if entry.effort == "none":
        return found["on"] is not True, detail
    if entry.effort == "on_off" and found["effort"] is not None and found["effort"] != expected:
        # fairness-r7 FR7-5: a forwarded effort on an on/off model must be the one the gateway
        # sends (Qwen3.8 27B got medium from DeepInfra's mapping while high was reported).
        return False, detail
    if entry.effort in ("on_off", "budget"):
        return (None if found["on"] is None else found["on"]), detail
    if found["effort"] is None:
        return None, detail
    return found["effort"] == expected, detail


def cap_scope_of(max_tokens: int, completion: int, reasoning: int, finish: str | None) -> CapScope:
    """The roster `cap_scope` a `max_tokens` probe shows: "none" when the call ended on its own
    (not `length`) well over the cap; "reply" when it hit the cap but the completion is well
    over it (the reasoning came on top of a capped reply: completion about reasoning +
    max_tokens); else "reply+reasoning" (within CAP_TOLERANCE)."""
    if completion <= max_tokens * (1 + CAP_TOLERANCE):
        return "reply+reasoning"
    if str(finish or "").lower() not in ("length", "max_tokens"):
        return "none"
    return "reply" if reasoning > 0 else "reply+reasoning"
