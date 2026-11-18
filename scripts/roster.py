"""Per-episode cost table for the model roster (`nasbench/roster.toml`, the one place models live).

Run `python scripts/roster.py` to print the cost table as markdown: every usable roster model
under five token scenarios, plus rows for announced price changes. `CANDIDATES` (the usable
models with the route that serves them) is also what `scripts/probe_models.py` probes.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # probe_models.py runs outside it

from nasbench.roster import Price, Route, roster  # noqa: E402

__all__ = ["CANDIDATES", "Candidate", "Price", "SCENARIOS", "cost_table", "episode_cost"]


@dataclass(frozen=True)
class Candidate:
    """One model to probe or price. `key` is unique; `model` is the provider-native model id."""

    key: str
    provider: Route
    model: str
    tier: str
    effort: str | None = "low"  # probe effort; None = model takes no effort parameter
    price: Price | None = None


CANDIDATES: list[Candidate] = [
    Candidate(
        key=f"{e.routes[0]}:{e.id}",
        provider=e.routes[0],
        model=e.id,
        tier=e.tier,
        effort=None if e.effort == "none" else ("low" if "low" in e.levels else e.levels[0]),
        price=e.price,
    )
    for e in roster().usable()
]
# Announced list-price changes (not yet in effect, or a promotion that ends), as extra rows.
SCHEDULED_PRICES: dict[str, Price] = {
    f"{e.id} ({change.label})": change.price
    for e in roster().usable()
    for change in e.price_changes
}


@dataclass(frozen=True)
class Scenario:
    """Token totals for one 10-hour agent episode (summed over all turns)."""

    name: str
    input_mtok: float  # total prompt tokens incl. cached, millions
    output_mtok: float  # total output tokens incl. reasoning, millions
    cache_hit: float = 0.9  # fraction of prompt tokens served from cache
    avg_prompt_tokens: int = 60_000  # typical per-request prompt size (long-context tiers)


# ~200 / ~500 / ~1,000 model requests per episode at ~25K / 40K / 50K prompt tokens each.
SCENARIOS: list[Scenario] = [
    Scenario("light", input_mtok=5.0, output_mtok=0.3, avg_prompt_tokens=25_000),
    Scenario("typical", input_mtok=20.0, output_mtok=1.0, avg_prompt_tokens=40_000),
    Scenario("heavy", input_mtok=50.0, output_mtok=3.0, avg_prompt_tokens=50_000),
    Scenario("heavy-150k", input_mtok=50.0, output_mtok=3.0, avg_prompt_tokens=150_000),
    Scenario("heavy-300k", input_mtok=50.0, output_mtok=3.0, avg_prompt_tokens=300_000),
]


def episode_cost(price: Price, s: Scenario) -> float:
    """USD for one episode; uncached prompt tokens are billed as cache writes."""
    in_mult, out_mult = 1.0, 1.0
    if (
        price.long_context_threshold is not None
        and s.avg_prompt_tokens > price.long_context_threshold
    ):
        in_mult, out_mult = price.long_context_input_mult, price.long_context_output_mult
    cached = s.input_mtok * s.cache_hit
    written = s.input_mtok - cached
    return (cached * price.cache_read + written * price.cache_write) * in_mult + (
        s.output_mtok * price.output * out_mult
    )


def _fmt_usd(x: float) -> str:
    return f"{x:,.0f}" if x >= 10 else f"{x:.1f}"


def cost_table(scenarios: list[Scenario] = SCENARIOS) -> str:
    """Markdown table of per-episode cost for every usable roster model."""
    header = "| key | tier | " + " | ".join(f"{s.name} $" for s in scenarios) + " |"
    rows = [header, "|" + "---|" * (2 + len(scenarios))]
    for c in CANDIDATES:
        if c.price is None:
            continue
        costs = " | ".join(_fmt_usd(episode_cost(c.price, s)) for s in scenarios)
        rows.append(f"| {c.key} | {c.tier} | {costs} |")
    for label, price in SCHEDULED_PRICES.items():
        costs = " | ".join(_fmt_usd(episode_cost(price, s)) for s in scenarios)
        rows.append(f"| {label} | scheduled | {costs} |")
    return "\n".join(rows)


if __name__ == "__main__":
    for s in SCENARIOS:
        print(
            f"- {s.name}: {s.input_mtok:g}M prompt tokens ({s.cache_hit:.0%} cached), "
            f"{s.output_mtok:g}M output tokens, ~{s.avg_prompt_tokens // 1000}K tokens/request"
        )
    print()
    print(cost_table())
