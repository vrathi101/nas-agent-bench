"""List prices and per-call cost for the models the gateway serves.

Prices are USD per million tokens from the model roster (`nasbench/roster.toml`, one entry per
model). OpenRouter calls are billed at the cost OpenRouter reports, so these prices only matter
for the direct Anthropic and OpenAI routes (and as a fallback when OpenRouter omits the cost,
e.g. for a call cut before its usage arrived).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from nasbench.roster import Price, roster

CostSource = Literal["provider", "list"]


@dataclass(frozen=True)
class Usage:
    """Token counts for one call, normalized across providers.

    `input_tokens` counts every prompt token, including cache reads and cache writes.
    `output_tokens` includes reasoning tokens. `cache_write_1h_tokens` is the part of
    `cache_write_tokens` written with a one-hour TTL (Anthropic bills it at 2x input).

    `iterations` are the passes of a call that ran more than one (Anthropic `usage.iterations`,
    e.g. a server-side compaction then the message; security-r2 SEC-R2-2): the counts above are
    their sum, and the list price is computed per iteration (each with its own long-context
    check). Empty for an ordinary call, and for a sum of usages.
    """

    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int | None = None
    provider_cost_usd: float | None = None
    iterations: tuple[tuple[str, Usage], ...] = ()

    def __add__(self, other: Usage) -> Usage:
        def opt_sum(a: float | None, b: float | None) -> float | None:
            return None if a is None and b is None else (a or 0) + (b or 0)

        reasoning = opt_sum(self.reasoning_tokens, other.reasoning_tokens)
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cache_write_1h_tokens=self.cache_write_1h_tokens + other.cache_write_1h_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=None if reasoning is None else int(reasoning),
            provider_cost_usd=opt_sum(self.provider_cost_usd, other.provider_cost_usd),
        )

    def iterations_json(self) -> list[dict[str, Any]] | None:
        """`[{type, tokens}]` of a multi-pass call, for the log; None for an ordinary call."""
        if not self.iterations:
            return None
        return [{"type": kind, "tokens": usage.to_json()} for kind, usage in self.iterations]

    def to_json(self) -> dict[str, Any]:
        return {
            "input": self.input_tokens,
            "cached_read": self.cached_tokens,
            "cache_write": self.cache_write_tokens,
            "cache_write_1h": self.cache_write_1h_tokens,
            "output": self.output_tokens,
            "reasoning": self.reasoning_tokens,
        }


# Every priced roster model, by every id a client sends for it (Gemini API ids included).
PRICES: dict[str, Price] = {
    e.route_id(route): e.price for e in roster() if e.price is not None for route in e.routes
}

ANTHROPIC_1H_WRITE_MULT = 2.0  # one-hour cache writes cost 2x base input (5-minute: 1.25x)


def price_of(model: str, when: float | None = None) -> Price | None:
    """The list price of a model as the gateway logs it (the id the client sent; the Gemini
    route's records carry the Gemini API id, `gemini-4-carbon`), in effect at unix time `when`
    (a dated roster `price_changes` row, e.g. gpt-5.6-sol's promotion until 2026-11-30)."""
    entry = roster().find(model)
    return None if entry is None else entry.price_at(when)


def list_cost_usd(model: str, usage: Usage, when: float | None = None) -> float | None:
    """Cost at the list price in effect at `when`, or None if the model has no price entry."""
    price = price_of(model, when)
    if price is None:
        return None
    if usage.iterations:  # each pass is billed as its own request
        return sum(_list_cost(price, part) for _, part in usage.iterations)
    return _list_cost(price, usage)


def _list_cost(price: Price, usage: Usage) -> float:
    in_mult = out_mult = 1.0
    threshold = price.long_context_threshold
    if threshold is not None and usage.input_tokens > threshold:
        in_mult, out_mult = price.long_context_input_mult, price.long_context_output_mult
    write_5m = usage.cache_write_tokens - usage.cache_write_1h_tokens
    uncached = usage.input_tokens - usage.cached_tokens - usage.cache_write_tokens
    prompt = (
        uncached * price.input
        + usage.cached_tokens * price.cache_read
        + write_5m * price.cache_write
        + usage.cache_write_1h_tokens * price.input * ANTHROPIC_1H_WRITE_MULT
    )
    return (prompt * in_mult + usage.output_tokens * price.output * out_mult) / 1e6


def call_cost(
    model: str, usage: Usage, when: float | None = None
) -> tuple[float | None, CostSource | None]:
    """The billed cost the provider reported if any, else the list-price estimate at `when`."""
    if usage.provider_cost_usd is not None:
        return usage.provider_cost_usd, "provider"
    cost = list_cost_usd(model, usage, when)
    return (cost, "list") if cost is not None else (None, None)
