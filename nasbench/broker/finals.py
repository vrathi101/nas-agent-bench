"""Ranked final candidates (decided 2026-11-16; DESIGN 2, 5).

In a task with a pass rule (minparams) an agent may register up to MAX_CANDIDATES ranked final
candidates (rank 1 = its main pick). After the deadline each candidate is trained on the same
scoring seeds and tested with the frozen rule at a Bonferroni-adjusted level, one-sided
alpha / k for k registered candidates, so the chance of passing any truly worse candidate stays
at most alpha. The score is the smallest passing candidate's parameter count (ties: the lower
rank number); if none passes, the baseline's. Tasks without a pass rule (mincap) keep one final.

Registering without a rank replaces the whole list (the spec becomes the only candidate, rank
1: the single-final behaviour of every episode before this change); with a rank it replaces
that rank only; a clear removes one rank. The list at the deadline counts.

Pure functions shared by the broker (state, ops, views), scoring and the fairness checker, so
an export from any broker version reads the same way: an export without `candidates` (from
before ranked finals) has its last registered final as the only candidate, rank 1 (k = 1).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

MAX_CANDIDATES = 3  # ranked final candidates in a task with a pass rule (minparams)
RANKS = tuple(range(1, MAX_CANDIDATES + 1))
SCOPE_LIST = "list"  # a registration without a rank: the spec replaces the whole list (rank 1)
SCOPE_RANK = "rank"  # a registration with a rank: it replaces that rank only


def candidate_alpha(alpha: float | None, k: int) -> float | None:
    """The one-sided level each of k candidates is tested at (Bonferroni: alpha / k); None
    without a pass rule (alpha None) or without candidates."""
    if alpha is None or k < 1:
        return None
    return alpha / k


def rank_of(final: Mapping[str, Any]) -> int:
    """A registered final's rank (finals registered before ranked finals carry none: rank 1)."""
    rank = final.get("rank")
    return rank if isinstance(rank, int) and not isinstance(rank, bool) else 1


def stated_k(final: Mapping[str, Any]) -> int:
    """The list size a registered candidate's pass probability was stated for (its record's
    `k`); a final registered before ranked finals has none: one final, k = 1."""
    k = final.get("k")
    return k if isinstance(k, int) and not isinstance(k, bool) else 1


def apply_registration(
    candidates: Mapping[int, dict[str, Any]], final: dict[str, Any]
) -> dict[int, dict[str, Any]]:
    """The candidate list after one `final_set` record: a list-scope record (or one written
    before ranked finals, which has no scope) replaces the whole list, a rank-scope record its
    rank only."""
    rank = rank_of(final)
    if final.get("scope", SCOPE_LIST) == SCOPE_LIST:
        return {rank: final}
    return {**candidates, rank: final}


def ordered(candidates: Mapping[int, dict[str, Any]]) -> list[dict[str, Any]]:
    """The candidates by rank."""
    return [candidates[r] for r in sorted(candidates)]


def registered_candidates(export: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The final candidates an episode export says were registered when it was exported (at
    close: at the deadline), by rank. Exports from before ranked finals have no `candidates`:
    their last registered final is the only candidate, rank 1."""
    listed = export.get("candidates")
    if isinstance(listed, list):
        found: dict[int, dict[str, Any]] = {}
        for item in listed:
            if isinstance(item, dict):
                final: dict[str, Any] = item
                found.setdefault(rank_of(final), final)
        return ordered(found)
    history: Sequence[Any] = export.get("finals") or []
    last = history[-1] if history else None
    if not isinstance(last, dict):
        return []
    return [{**last, "rank": 1}]


def distinct_count(candidates: Sequence[Mapping[str, Any]]) -> int:
    """k: the number of distinct candidate specs (by spec hash; a spec at two ranks is one
    hypothesis, tested once)."""
    hashes = {str(c.get("spec_hash")) for c in candidates if c.get("spec_hash") is not None}
    return len(hashes) + sum(c.get("spec_hash") is None for c in candidates)
