"""Ranked final candidates (protocol amendment of 2026-11-16): up to 3
ranked candidates in minparams, each tested at one-sided alpha / k; the smallest passing one
counts. Broker ops, state replay, exports, the shared helpers and the statistics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nasbench import stats
from nasbench.broker.core import BrokerConfig
from nasbench.broker.finals import (
    MAX_CANDIDATES,
    apply_registration,
    candidate_alpha,
    distinct_count,
    registered_candidates,
    stated_k,
)
from nasbench.broker.store import JsonlEventStore
from nasbench.broker.testing import Harness, toy_spec, toy_validate

A = toy_spec(d_model=256, name="a")
B = toy_spec(d_model=192, name="b")
C = toy_spec(d_model=128, n_layers=4, hidden=512, name="c")
D = toy_spec(d_model=320, n_layers=6, name="d")
PRED: dict[str, Any] = {"predicted_delta": 0.001, "predicted_pass_prob": 0.6}


def hashes(rows: list[dict[str, Any]]) -> list[str]:
    return [r["spec_hash"] for r in rows]


def h_of(spec: dict[str, Any]) -> str:
    return toy_validate(spec)["spec_hash"]


@pytest.fixture
def h() -> Harness:
    return Harness()


# ---- broker: registering, replacing, clearing ---------------------------------------------


def test_up_to_three_ranked_candidates(h: Harness) -> None:
    ep, _ = h.episode(task="minparams")
    first = h.agent(ep, "final_set", spec=A, **PRED)
    assert first["final"]["rank"] == 1 and first["max_candidates"] == 3
    assert first["candidate_alpha"] == pytest.approx(0.05)
    second = h.agent(ep, "final_set", spec=B, rank=2, note="smaller", **PRED)
    assert second["final"]["rank"] == 2 and second["final"]["note"] == "smaller"
    assert second["candidate_alpha"] == pytest.approx(0.025)
    assert any("2 candidates now: each must pass at one-sided alpha 0.025" in w for w in (
        second["warnings"]
    ))  # fmt: skip
    third = h.agent(ep, "final_set", spec=C, rank=3, **PRED)
    assert [c["rank"] for c in third["candidates"]] == [1, 2, 3]
    assert hashes(third["candidates"]) == [h_of(A), h_of(B), h_of(C)]
    assert third["candidate_alpha"] == pytest.approx(0.05 / 3)
    info = h.agent(ep, "info")
    assert info["final"]["rank"] == 1 and info["final"]["spec_hash"] == h_of(A)
    assert [c["rank"] for c in info["candidates"]] == [1, 2, 3]
    assert all("spec" not in c for c in info["candidates"])
    got = h.agent(ep, "final_get")
    assert [c["spec"] for c in got["candidates"]] == [A, B, C] and got["final"]["spec"] == A
    export = h.admin("export", episode_id=ep)
    assert [(c["rank"], c["scope"], c["k"]) for c in export["candidates"]] == [
        (1, "list", 1),
        (2, "rank", 2),
        (3, "rank", 3),
    ]
    assert len(export["finals"]) == 3 and export["final_clears"] == []
    view = h.admin("list")["episodes"]
    mine = next(e for e in view if e["episode_id"] == ep)
    assert [c["rank"] for c in mine["candidates"]] == [1, 2, 3] and mine["max_candidates"] == 3


def test_a_rank_replaces_itself_and_no_rank_replaces_the_whole_list(h: Harness) -> None:
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, **PRED)
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)
    h.agent(ep, "final_set", spec=C, rank=3, **PRED)
    replaced = h.agent(
        ep, "final_set", spec=D, rank=2, predicted_delta=0.002, predicted_pass_prob=0.3
    )
    assert hashes(replaced["candidates"]) == [h_of(A), h_of(D), h_of(C)]
    assert not any("candidates now" in w for w in replaced["warnings"])  # k unchanged
    whole = h.agent(ep, "final_set", spec=B, **PRED)
    assert hashes(whole["candidates"]) == [h_of(B)] and whole["candidate_alpha"] == 0.05
    assert any("ranks 2, 3 removed" in w and "--rank N" in w for w in whole["warnings"])
    assert any("1 candidate now" in w and "(was 0.0167)" in w for w in whole["warnings"])
    assert h.admin("export", episode_id=ep)["candidates"][0]["scope"] == "list"


def test_a_spec_holds_one_rank(h: Harness) -> None:
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, **PRED)
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)
    status, error = h.agent_error(ep, "final_set", spec=B, rank=3, **PRED)
    assert status == 409 and "already your rank 2 candidate" in error
    assert "--clear-rank 2" in error
    renamed = dict(A, name="same model, other name")  # the hash ignores the name
    assert h.agent_error(ep, "final_set", spec=renamed, rank=2, **PRED)[0] == 409
    # the same spec again at its own rank is a replay: allowed, prediction kept
    replay = h.agent(ep, "final_set", spec=B, rank=2)
    assert replay["final"]["predicted_pass_prob"] == 0.6
    # moving it: clear its rank, then register it elsewhere (its prediction is needed again)
    h.agent(ep, "final_clear", rank=2)
    assert h.agent_error(ep, "final_set", spec=B, rank=3)[0] == 400
    h.agent(ep, "final_set", spec=B, rank=3, **PRED)
    assert [c["rank"] for c in h.agent(ep, "final_get")["candidates"]] == [1, 3]


def test_predictions_are_required_per_candidate_and_kept_for_a_registered_spec(
    h: Harness,
) -> None:
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, note="main", **PRED)
    status, error = h.agent_error(ep, "final_set", spec=B, rank=2, predicted_delta=0.0)
    assert status == 400 and "(predicted_pass_prob missing)" in error
    h.agent(ep, "final_set", spec=B, rank=2, predicted_delta=-0.002, predicted_pass_prob=0.2)
    # registering rank 2's spec as the whole list without predictions keeps rank 2's
    promoted = h.agent(ep, "final_set", spec=B)["final"]
    assert (promoted["rank"], promoted["predicted_delta"], promoted["predicted_pass_prob"]) == (
        1,
        -0.002,
        0.2,
    )
    export = h.admin("export", episode_id=ep)
    assert [c["predicted_pass_prob"] for c in export["candidates"]] == [0.2]


def test_a_kept_pass_probability_keeps_the_k_it_was_stated_for(h: Harness) -> None:
    """`k` on a registration is the list size its pass probability was stated for: a replay
    that keeps the probability keeps that k (so `k_set == k` finds the probabilities stated at
    the deadline's bar); a newly stated probability takes the list's size now."""
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, **PRED)  # stated at k = 1
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)  # stated at k = 2
    h.agent(ep, "final_set", spec=A, rank=1)  # replay, probability kept: still k = 1
    ks = [(c["rank"], c["k"]) for c in h.admin("export", episode_id=ep)["candidates"]]
    assert ks == [(1, 1), (2, 2)]
    h.agent(ep, "final_set", spec=A, rank=1, predicted_delta=0.0)  # a new delta only: kept prob
    assert h.admin("export", episode_id=ep)["candidates"][0]["k"] == 1
    h.agent(ep, "final_set", spec=A, rank=1, predicted_pass_prob=0.4)  # restated at k = 2
    assert h.admin("export", episode_id=ep)["candidates"][0]["k"] == 2
    # rank 2's spec as the whole list, its probability kept: stated for k = 2, the list is 1
    h.agent(ep, "final_set", spec=B)
    (only,) = h.admin("export", episode_id=ep)["candidates"]
    assert (only["rank"], only["predicted_pass_prob"], only["k"]) == (1, 0.6, 2)
    assert stated_k(only) == 2 and stated_k({"spec_hash": "x"}) == 1  # before ranked finals


def test_ranks_outside_the_task_are_refused(h: Harness) -> None:
    ep, _ = h.episode(task="minparams")
    for bad in (0, 4, -1, True, "2", 1.0):
        status, _ = h.agent_error(ep, "final_set", spec=A, rank=bad, **PRED)
        assert status == 400
        assert h.agent_error(ep, "final_clear", rank=bad)[0] == 400
    cap, _ = h.episode(task="mincap", key="cap")
    cap_ok = toy_spec(d_model=192, hidden=768, name="plain_d192")
    status, error = h.agent_error(cap, "final_set", spec=cap_ok, rank=2, predicted_delta=0.0)
    assert status == 400 and "a single final (rank 1)" in error
    got = h.agent(cap, "final_set", spec=cap_ok, rank=1, predicted_delta=0.0)
    assert got["max_candidates"] == 1 and got["candidate_alpha"] is None
    small = h.agent(cap, "final_set", spec=toy_spec(d_model=128, name="s"), predicted_delta=0.0)
    assert len(small["candidates"]) == 1  # mincap: always one final


def test_clearing_ranks(h: Harness) -> None:
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, **PRED)
    nothing = h.agent(ep, "final_clear", rank=3)  # idempotent: a retried clear is harmless
    assert nothing["cleared"] is None and "rank 3 is not registered" in nothing["warnings"][0]
    status, error = h.agent_error(ep, "final_clear", rank=1)
    assert status == 409 and "only final candidate" in error
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)
    h.agent(ep, "final_set", spec=C, rank=3, **PRED)
    cleared = h.agent(ep, "final_clear", rank=1)
    assert cleared["cleared"] == 1 and [c["rank"] for c in cleared["candidates"]] == [2, 3]
    assert cleared["final"]["rank"] == 2  # the main pick is now the lowest rank
    assert cleared["candidate_alpha"] == pytest.approx(0.025)
    assert any("2 candidates now" in w for w in cleared["warnings"])
    info = h.agent(ep, "info")
    assert info["final"]["spec_hash"] == h_of(B) and info["final"]["rank"] == 2
    export = h.admin("export", episode_id=ep)
    assert [c["rank"] for c in export["final_clears"]] == [1]
    assert [c["rank"] for c in registered_candidates(export)] == [2, 3]


def test_the_list_locks_at_the_deadline(h: Harness) -> None:
    ep, _ = h.episode(task="minparams", wallclock_sec=100)
    h.agent(ep, "final_set", spec=A, **PRED)
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)
    h.run(100)
    for op, body in (
        ("final_set", {"spec": C, "rank": 3, **PRED}),
        ("final_set", {"spec": C, **PRED}),
        ("final_clear", {"rank": 2}),
    ):
        status, error = h.agent_error(ep, op, **body)
        assert status == 409 and "final is locked" in error and "deadline" in error
    info = h.agent(ep, "info")
    assert [c["locked"] for c in info["candidates"]] == [True, True]
    h.admin("close_episode", episode_id=ep, reason="deadline")
    assert h.agent_error(ep, "final_clear", rank=2)[0] in (401, 403, 404, 409)
    export = h.admin("export", episode_id=ep)
    assert hashes(registered_candidates(export)) == [h_of(A), h_of(B)]


def test_ranked_candidates_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    h = Harness(store=JsonlEventStore(path))
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, **PRED)
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)
    h.agent(ep, "final_set", spec=C, rank=3, **PRED)
    h.agent(ep, "final_clear", rank=2)
    before = h.admin("export", episode_id=ep)
    restarted = Harness(store=JsonlEventStore(path), clock=h.clock, mirror=h.mirror)
    after = restarted.admin("export", episode_id=ep)
    for key in ("candidates", "finals", "final_clears"):
        assert after[key] == before[key]
    assert restarted.agent(ep, "final_get")["candidate_alpha"] == pytest.approx(0.025)


def test_events_from_before_ranked_finals_replay_as_one_final(tmp_path: Path) -> None:
    """An episode created by an older broker (no max_candidates in its event, finals without
    rank or scope) keeps the single-final rules: each final replaces the last, rank 2 is
    refused, and its export reads as k = 1, rank 1."""
    path = tmp_path / "events.jsonl"
    h = Harness(store=JsonlEventStore(path))
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, **PRED)
    h.agent(ep, "final_set", spec=B, **PRED)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    for event in events:
        if event["type"] == "episode_created":
            del event["episode"]["max_candidates"], event["episode"]["pass_alpha"]
        if event["type"] == "final_set":
            for key in ("rank", "scope", "k"):
                del event["final"][key]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    old = Harness(store=JsonlEventStore(path), clock=h.clock, mirror=h.mirror)
    got = old.agent(ep, "final_get")
    assert hashes(got["candidates"]) == [h_of(B)] and got["final"]["rank"] == 1
    assert got["max_candidates"] == 1 and got["candidate_alpha"] is None
    status, error = old.agent_error(ep, "final_set", spec=C, rank=2, **PRED)
    assert status == 400 and "a single final (rank 1)" in error
    old.agent(ep, "final_set", spec=C, rank=1, **PRED)  # rank 1 replaces it, as before
    export = old.admin("export", episode_id=ep)
    assert hashes(registered_candidates(export)) == [h_of(C)]
    # an export written before ranked finals: no candidates key, history only
    legacy = {k: v for k, v in export.items() if k not in ("candidates", "final_clears")}
    for final in legacy["finals"]:
        for key in ("rank", "scope", "k"):
            final.pop(key, None)
    assert hashes(registered_candidates(legacy)) == [h_of(C)]
    assert registered_candidates(legacy)[0]["rank"] == 1


def test_the_finals_budget_counts_clears() -> None:
    h = Harness(config=BrokerConfig(max_finals=4))
    ep, _ = h.episode(task="minparams")
    h.agent(ep, "final_set", spec=A, **PRED)
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)
    h.agent(ep, "final_clear", rank=2)
    h.agent(ep, "final_clear", rank=2)  # nothing to clear: not logged, not counted
    h.agent(ep, "final_set", spec=B, rank=2, **PRED)
    assert h.agent_error(ep, "final_clear", rank=2)[0] == 409


# ---- shared helpers ------------------------------------------------------------------------


def test_registration_and_export_helpers() -> None:
    assert MAX_CANDIDATES == 3
    one = {"spec_hash": "a", "rank": 1, "scope": "list"}
    two = {"spec_hash": "b", "rank": 2, "scope": "rank"}
    listed = apply_registration(apply_registration({}, one), two)
    assert listed == {1: one, 2: two}
    assert apply_registration(listed, {"spec_hash": "c"}) == {1: {"spec_hash": "c"}}  # legacy
    assert apply_registration(listed, {**one, "spec_hash": "z", "scope": "rank"})[2] == two
    assert candidate_alpha(0.05, 1) == 0.05 and candidate_alpha(0.05, 3) == pytest.approx(0.05 / 3)
    assert candidate_alpha(None, 2) is None and candidate_alpha(0.05, 0) is None
    assert registered_candidates({}) == [] and registered_candidates({"finals": []}) == []
    legacy = {"finals": [{"spec_hash": "x"}, {"spec_hash": "y"}]}
    assert registered_candidates(legacy) == [{"spec_hash": "y", "rank": 1}]
    new = {"finals": [one, two], "candidates": [two, one]}
    assert registered_candidates(new) == [one, two]  # by rank
    assert registered_candidates({"finals": [one], "candidates": []}) == []
    assert distinct_count([{"spec_hash": "a"}, {"spec_hash": "a"}, {"spec_hash": "b"}]) == 2


# ---- statistics ---------------------------------------------------------------------------


def test_bonferroni_levels_and_the_alpha_parameter() -> None:
    assert stats.bonferroni_alpha(0.05, 1) == 0.05
    assert stats.bonferroni_alpha(0.05, 3) == pytest.approx(0.0166667, rel=1e-4)
    with pytest.raises(ValueError):
        stats.bonferroni_alpha(0.05, 0)
    rule = stats.Rule.from_id("welch20v50")
    rng = np.random.default_rng(3)
    cand, base = 3.40 + 0.012 * rng.standard_normal(20), 3.40 + 0.012 * rng.standard_normal(50)
    plain = rule.test(cand, base)
    same = rule.test(cand, base, alpha=0.05)
    assert plain == same and plain.alpha == 0.05
    stricter = rule.test(cand, base, alpha=0.05 / 3)
    assert stricter.t_crit > plain.t_crit and stricter.ucb > plain.ucb
    assert stricter.mean_delta == plain.mean_delta and stricter.alpha == pytest.approx(0.05 / 3)
    with pytest.raises(ValueError):
        rule.test(cand, base, alpha=0.0)
    # per-row levels in the vectorized rule equal one call per level
    rows = np.stack([cand, cand, cand])
    arrays = stats.noninferiority_arrays(rows, base, "welch", 0.01, [0.05, 0.025, 0.05 / 3])
    for i, level in enumerate((0.05, 0.025, 0.05 / 3)):
        assert arrays["ucb"][i] == pytest.approx(rule.test(cand, base, alpha=level).ucb)
    paired = stats.Rule.from_id("paired_t20")
    t3 = paired.test(cand, cand + 0.001, alpha=0.05 / 3).t_crit
    assert t3 == pytest.approx(2.2944, abs=1e-3)  # TASK.md's paired rule text
    assert stats.pass_probability(rule, 0.0, 0.012, 0.0125, alpha=0.05 / 3) < (
        stats.pass_probability(rule, 0.0, 0.012, 0.0125)
    )


def test_the_smallest_passing_candidate_scores() -> None:
    assert stats.smallest_passing([], [], []) is None
    assert stats.smallest_passing([9, 5, 7], [1, 2, 3], [True, False, True]) == 2
    assert stats.smallest_passing([9, 5, 7], [1, 2, 3], [False, False, False]) is None
    assert stats.smallest_passing([5, 5], [3, 2], [True, True]) == 1  # tie: the lower rank


def test_bonferroni_keeps_the_familywise_false_pass_rate() -> None:
    """Three candidates exactly at the margin (truly 'meaningfully worse' at the boundary): with
    alpha / 3 each, the chance that any passes stays at most 0.05; at alpha each it does not."""
    rule = stats.Rule.from_id("welch20v50")
    rng = np.random.default_rng(11)
    n_sim = 4000
    base = 3.40 + 0.0125 * rng.standard_normal((n_sim, 50))
    cands = 3.41 + 0.0125 * rng.standard_normal((n_sim, 3, 20))
    any_adjusted = np.zeros(n_sim, dtype=bool)
    any_plain = np.zeros(n_sim, dtype=bool)
    for j in range(3):
        for level, hits in ((0.05 / 3, any_adjusted), (0.05, any_plain)):
            arrays = stats.noninferiority_arrays(cands[:, j], base, "welch", 0.01, level)
            hits |= arrays["passed"] > 0
    se = math.sqrt(0.05 * 0.95 / n_sim)
    assert any_adjusted.mean() <= 0.05 + 3 * se
    assert any_plain.mean() > 0.05 + 3 * se
    assert rule.alpha == 0.05
