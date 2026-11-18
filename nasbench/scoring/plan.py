"""The calibration plan (DESIGN section 7): reference specs and run items in priority order.

Items are submitted in this order and the broker dispatches FIFO, so the order is the priority.
Runs on seeds 0-49 / 0-9 are agent-visible references (no held-out eval); runs on 1000-1049
evaluate the held-out split and are never shown to agents. Plain d128 runs only if plain d192
turns out less than V2_MIN_GAP nats worse than the baseline (the V2 cap then moves to d128).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from nasbench.scoring.runs import CAL_TAG_PREFIX, RunKey, RunRequest
from nasbench.task import spec as S

SCORING_SEEDS = tuple(range(1000, 1020))
BASELINE_SCORING_SEEDS = tuple(range(1000, 1050))
AGENT_REFERENCE_SEEDS = tuple(range(50))
CAP_REFERENCE_SEEDS = tuple(range(10))
WIDTH_SEEDS = (1000, 1001, 1002)
AA_OFFSET = 5000
V2_MIN_GAP = 0.05  # nats; below this the plain d192 cap is too close to the baseline
CAPS = ("plain_d192", "plain_d128")  # V2 cap candidates, preferred first
TAG_PREFIX = CAL_TAG_PREFIX  # run discovery adopts only protocol-tagged jobs (runs.py)


def banked_spec(
    name: str,
    *,
    d_model: int,
    n_heads: int,
    attn_bank: int,
    ffn_bank: int,
    middle: int,
    mid_hidden: int,
    end_hidden: int,
    attn_first_at: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Unique first/last blocks around `middle` applications that cycle through shared banks of
    attention and FFN modules (ffn_attn order, except middle positions in `attn_first_at`)."""
    layers: list[dict[str, Any]] = [{"attn": "Afirst", "ffn": "Ffirst", "order": "ffn_attn"}]
    for i in range(middle):
        order = "attn_ffn" if i in attn_first_at else "ffn_attn"
        layers.append(
            {"attn": f"Amid{i % attn_bank}", "ffn": f"Fmid{i % ffn_bank}", "order": order}
        )
    layers.append({"attn": "Alast", "ffn": "Flast", "order": "ffn_attn"})
    ffns: dict[str, Any] = {
        "Ffirst": {"hidden": end_hidden, "act": "silu"},
        "Flast": {"hidden": end_hidden, "act": "relu2"},
    }
    ffns.update({f"Fmid{j}": {"hidden": mid_hidden, "act": "relu2"} for j in range(ffn_bank)})
    return {
        "format": S.FORMAT,
        "name": name,
        "d_model": d_model,
        "n_heads": n_heads,
        "layers": layers,
        "ffns": ffns,
    }


def _plain(n_layers: int, d_model: int, hidden: int) -> dict[str, Any]:
    heads = d_model // 64
    return S.plain_spec(
        n_layers,
        d_model,
        heads,
        hidden,
        name=f"plain-d{d_model}",
        description=f"{n_layers} layers, d_model {d_model}, {heads} heads, FFN {hidden}, GELU",
    )


def calibration_specs() -> dict[str, dict[str, Any]]:
    """Every spec the plan trains, by plan name. Reference specs keep the agent-facing names."""
    cycle = [{"attn": f"A{1 + i % 3}", "ffn": f"F{1 + i % 3}"} for i in range(21)]
    return {
        "baseline": S.baseline_spec(),
        # the published upstream candidate (37 applications, d192) and the upstream run's own
        # pre-registered winner (d208, 8 heads of 26), rebuilt from their bank structure
        "cand_c": banked_spec(
            "cand_c",
            d_model=192,
            n_heads=3,
            attn_bank=5,
            ffn_bank=7,
            middle=35,
            mid_hidden=1024,
            end_hidden=1536,
            attn_first_at=(30,),
        ),
        "frozen_winner": banked_spec(
            "frozen_winner",
            d_model=208,
            n_heads=8,
            attn_bank=3,
            ffn_bank=7,
            middle=35,
            mid_hidden=768,
            end_hidden=1024,
        ),
        "plain_d192": _plain(8, 192, 768),
        "plain_d128": _plain(8, 128, 512),
        "plain_d256": _plain(8, 256, 1024),
        "plain_d320": _plain(8, 320, 1280),
        "deep_loop_d256": {
            "format": S.FORMAT,
            "name": "deep_loop_d256",
            "description": "one block applied 24 times with input reinjection",
            "d_model": 256,
            "n_heads": 4,
            "layers": [{"attn": "A0", "ffn": "F0", "loop": 24, "inject": True}],
            "ffns": {"F0": {"hidden": 1024, "act": "gelu"}},
        },
        "deep_cycle_d320": {
            "format": S.FORMAT,
            "name": "deep_cycle_d320",
            "description": "unique ends around three shared layers cycled 7 times",
            "d_model": 320,
            "n_heads": 5,
            "layers": [{"attn": "A0", "ffn": "F0"}, *cycle, {"attn": "A4", "ffn": "F4"}],
            "ffns": {f"F{i}": {"hidden": 1280, "act": "relu2"} for i in range(5)},
        },
    }


@dataclass(frozen=True)
class Item:
    key: str
    step: int  # DESIGN section 7 step
    spec: str  # a calibration_specs() name
    seeds: tuple[int, ...]
    eval_heldout: bool = True
    init_seed_offset: int = 0
    conditional: bool = False  # only when the V2 cap falls back to plain d128

    @property
    def tag(self) -> str:
        return TAG_PREFIX + self.key


PLAN: tuple[Item, ...] = (
    Item("baseline_scoring", 1, "baseline", BASELINE_SCORING_SEEDS),
    Item("baseline_refs", 1, "baseline", AGENT_REFERENCE_SEEDS, eval_heldout=False),
    Item("aa_null", 2, "baseline", SCORING_SEEDS, init_seed_offset=AA_OFFSET),
    Item("cand_c", 3, "cand_c", SCORING_SEEDS),
    Item("frozen_winner", 3, "frozen_winner", SCORING_SEEDS),
    Item("plain_d192_scoring", 4, "plain_d192", SCORING_SEEDS),
    Item("plain_d192_refs", 4, "plain_d192", CAP_REFERENCE_SEEDS, eval_heldout=False),
    Item("deep_loop_d256", 5, "deep_loop_d256", SCORING_SEEDS),
    Item("deep_cycle_d320", 5, "deep_cycle_d320", SCORING_SEEDS),
    Item("width_d128", 5, "plain_d128", WIDTH_SEEDS),
    Item("width_d256", 5, "plain_d256", WIDTH_SEEDS),
    Item("width_d320", 5, "plain_d320", WIDTH_SEEDS),
    Item("plain_d128_scoring", 4, "plain_d128", SCORING_SEEDS, conditional=True),
    Item(
        "plain_d128_refs",
        4,
        "plain_d128",
        CAP_REFERENCE_SEEDS,
        eval_heldout=False,
        conditional=True,
    ),
)
ITEMS = {item.key: item for item in PLAN}

# (task, reference set name, plan item); the mincap cap set is added for the chosen cap
BASELINE_REFERENCE_SETS = (("minparams", "baseline"), ("mincap", "baseline"))


def cap_items(cap: str) -> tuple[Item, Item]:
    """(held-out scoring item, agent-visible reference item) of a V2 cap candidate."""
    return ITEMS[f"{cap}_scoring"], ITEMS[f"{cap}_refs"]


class Plan:
    """The plan's specs with their validation reports, and run keys / requests per item."""

    def __init__(self, validate: Callable[[Any], dict[str, Any]] = S.validate) -> None:
        self.specs = calibration_specs()
        self.reports = {name: validate(spec) for name, spec in self.specs.items()}
        bad = [n for n, r in self.reports.items() if not r["ok"]]
        if bad:
            raise ValueError(f"invalid calibration specs: {bad}")

    def spec_hash(self, name: str) -> str:
        return str(self.reports[name]["spec_hash"])

    def key(self, item: Item, seed: int) -> RunKey:
        return RunKey(
            spec_hash=self.spec_hash(item.spec),
            seed=seed,
            init_seed_offset=item.init_seed_offset,
            eval_heldout=item.eval_heldout,
        )

    def keys(self, item: Item) -> list[RunKey]:
        return [self.key(item, seed) for seed in item.seeds]

    def requests(self, items: Iterable[Item]) -> list[RunRequest]:
        return [
            RunRequest(key=self.key(item, seed), spec=self.specs[item.spec], tag=item.tag)
            for item in items
            for seed in item.seeds
        ]

    def est_seconds(self, items: Iterable[Item]) -> float:
        """Estimated GPU seconds (distinct runs only)."""
        seen: dict[RunKey, float] = {}
        for item in items:
            for key in self.keys(item):
                seen[key] = float(self.reports[item.spec]["est_seconds"])
        return sum(seen.values())
