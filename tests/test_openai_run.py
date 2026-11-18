"""The scored OpenAI run in two waves of 8 (key: freeze, 2026-11-16; notes/openai_run.md): wave 2
starts on an idle broker, before wave 1 is scored beside it; scoring reserves at most the 8 GPU
slots wave 2 leaves free (never more: the broker refuses), wave 2's episodes keep their slots
while it runs, everything stays within 16, and score.py gives its admin slots back at the end."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents import render
from nasbench.agents.batch import BatchConfig
from nasbench.agents.matrix import FROZEN_KEYS
from nasbench.broker.core import Broker, BrokerConfig
from nasbench.broker.testing import Harness, toy_spec
from nasbench.scoring.admin import (
    AdminError,
    InProcessAdmin,
    admin_slots_ready,
    restore_admin_slots,
)
from nasbench.scoring.freeze import (
    checkout_problems,
    deployed_problems,
    git_problems,
    manifest_problems,
    template_manifest,
)
from nasbench.scoring.report import check_batch_versions
from nasbench.scoring.testing import fast_executor, live_broker
from tests.test_agents_config import _scored  # pyright: ignore[reportPrivateUsage]
from tests.test_agents_render import (
    _config,  # pyright: ignore[reportPrivateUsage]
    _render,  # pyright: ignore[reportPrivateUsage]
    needs_upstream,
    sources,  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
)
from tests.test_stats_score import (
    GOOD,
    World,
    heldout,
    world,  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results" / "calibration" / "FROZEN_PROTOCOL.json"
WAVE = 8  # episodes per wave, one H100 slot each
WAVE_MODELS = ["gpt-5.2", "gpt-5.3-codex", "gpt-6.1-terra", "gpt-5", "gpt-5.6-sol",
               "gpt-5.6-luna", "gpt-6.1-sol", "o3"]  # fmt: skip


def _quiet(_: str) -> None:
    pass


def _wave_config() -> BatchConfig:
    """A scored wave as in scratch/openai/batches/openai-10h-w*.toml."""
    cells = [
        {"agent": "terminus-2", "route": "openai", "model": m, "effort": "high"}
        for m in WAVE_MODELS
    ]
    return BatchConfig.model_validate(
        _scored(
            wallclock_sec=36_000,
            slots=1,
            executor="gpu",
            max_concurrent=WAVE,
            all_at_once=True,
            block_seed=2026111602,
            cells=cells,
        )
    )


def _status(*, admin_slots: int, open_episodes: int) -> dict[str, Any]:
    return {
        "capacity": 16,
        "admin_slots": admin_slots,
        "reserved_slots": admin_slots + open_episodes,
        "mock_capacity": 16,
        "reserved_mock_slots": 0,
        "open_episodes": [f"ep-{i}" for i in range(open_episodes)],
    }


def test_a_wave_starts_all_eight_at_once_only_on_an_idle_broker() -> None:
    """The launch order of notes/openai_run.md: wave 2 starts once wave 1's episodes closed and
    before wave 1's scoring reserves admin slots; run_matrix refuses it (before anything starts)
    while wave 1 is still open or while scoring holds slots."""
    config = _wave_config()
    assert config.concurrency == WAVE and not config.pilot and len(config.cells) == WAVE
    idle = _status(admin_slots=0, open_episodes=0)
    assert config.all_at_once_problems(idle, WAVE) == []
    assert config.deployed_concurrency(idle) == WAVE
    wave_one_open = config.all_at_once_problems(_status(admin_slots=0, open_episodes=WAVE), WAVE)
    assert any("other GPU episodes are open" in p for p in wave_one_open)
    scoring = config.all_at_once_problems(_status(admin_slots=WAVE, open_episodes=0), WAVE)
    assert any("admin_slots 8" in p for p in scoring)
    # a pool that cannot hold all 8 is refused too (never a smaller wave)
    small = {**idle, "capacity": 12, "reserved_slots": 5}
    assert any(
        "8 episodes x 1 slots = 8 > 7 free" in p for p in config.all_at_once_problems(small, 8)
    )


def test_scoring_beside_a_wave_stays_within_16_and_leaves_the_wave_its_slots() -> None:
    """8 open one-slot episodes, each with work queued: scoring may reserve 8 admin slots (9 is
    refused), runs 8 admin jobs beside the 8 episode jobs (16 at once, never more), every episode
    keeps its one job running throughout, and setting the admin slots back to 0 works while the
    episodes are still open."""
    h = Harness(config=BrokerConfig())
    wave = [h.episode(slots=1, wallclock_sec=36_000, key=f"w2-{i}")[0] for i in range(WAVE)]
    spec = toy_spec(d_model=256, name="small")
    for ep in wave:
        h.agent(ep, "submit", specs=[spec], seeds=list(range(40)))
    h.run(30)
    status = h.admin("status")
    assert status["reserved_slots"] == WAVE and status["busy"] == WAVE
    admin = InProcessAdmin(h.broker)
    refused = h.broker.admin_op("set_capacity", {"gpus": 16, "admin_slots": WAVE + 1})
    assert not refused["ok"] and refused["status"] == 409
    assert admin_slots_ready(admin, WAVE, log=_quiet)
    h.admin("submit", specs=[spec], seeds=list(range(1000, 1040)), eval_heldout=True)
    peak = 0
    for _ in range(60):
        h.run(5)
        busy = int(h.admin("status")["busy"])
        assert busy <= 16
        peak = max(peak, busy)
        for ep in wave:
            info = h.agent(ep, "info")
            if info["queued"]:  # work waiting: the episode's one slot is in use, never taken
                assert info["running"] + info["dispatched"] == 1, (ep, info)
    assert peak == 16
    restore_admin_slots(admin, 0, log=_quiet)
    status = h.admin("status")
    assert status["admin_slots"] == 0 and status["reserved_slots"] == WAVE


def _load_score_script() -> Any:
    spec = importlib.util.spec_from_file_location("score", ROOT / "scripts" / "score.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _episode(broker: Broker, batch: str, unit: int, *, close: bool) -> str:
    trial = f"{batch}-u{unit:03d}-a1"
    meta = {"agent": "terminus-2", "batch": batch, "trial": trial, "pilot": False}
    created = broker.admin_op(
        "create_episode",
        {"task": "minparams", "wallclock_sec": 36_000, "slots": 1, "model": f"m{unit}",
         "route": "openai", "effort": "high", "idempotency_key": trial, "meta": meta},
    )["result"]  # fmt: skip
    episode_id = str(created["episode_id"])
    if close:
        body = {"spec": GOOD, "predicted_delta": 0.0, "predicted_pass_prob": 0.5}
        assert broker.agent_op(episode_id, "final_set", body)["ok"]
        broker.admin_op("close_episode", {"episode_id": episode_id, "reason": "deadline"})
        closed = broker._state.episodes[episode_id]  # pyright: ignore[reportPrivateUsage]
        closed.closed = closed.deadline
    return episode_id


def test_score_py_scores_wave_one_beside_wave_two_and_gives_its_slots_back(
    world: World,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scripts/score.py on wave 1 (closed) while wave 2's 8 episodes are open: `--admin-slots 9`
    is refused by the broker before anything is submitted (the slots wave 2 holds are never
    taken); `--admin-slots 8` scores wave 1 and sets the admin slots back to 0 at the end, with
    wave 2 still holding its 8."""
    score_script = _load_score_script()
    out = tmp_path / "out"
    with live_broker(fast_executor(heldout), admin_slots=0) as broker:
        admin = InProcessAdmin(broker)
        monkeypatch.setattr(score_script, "connect", lambda target: admin)  # pyright: ignore
        scored = [_episode(broker, "openai-10h-w1", u, close=True) for u in range(2)]
        wave_two = [_episode(broker, "openai-10h-w2", u, close=False) for u in range(WAVE)]
        assert admin.call("status", {})["reserved_slots"] == WAVE
        base = ["openai-10h-w1", "--admin", "x", "--protocol", str(world.tmp / "protocol.json"),
                "--out", str(out), "--runs-dir", str(tmp_path / "runs")]  # fmt: skip
        jobs_before = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
        with pytest.raises(AdminError, match="409"):
            score_script.main([*base, "--admin-slots", str(WAVE + 1)])
        assert admin.call("status", {})["admin_slots"] == 0
        assert len(admin.call("jobs", {"episode_id": "admin"})["jobs"]) == jobs_before
        assert score_script.main([*base, "--admin-slots", str(WAVE)]) == 0
        status = admin.call("status", {})
        assert status["admin_slots"] == 0 and status["reserved_slots"] == WAVE
        assert sorted(status["open_episodes"]) == sorted(wave_two)
    rows = [json.loads(line) for line in (out / "openai-10h-w1.jsonl").read_text().splitlines()]
    assert sorted(r["episode_id"] for r in rows) == sorted(scored)
    assert {r["status"] for r in rows} == {"scored"}


@needs_upstream
def test_two_waves_render_one_harness_version_so_the_report_pools_them(
    sources: render.Sources, tmp_path: Path  # noqa: F811
) -> None:
    """Two batches that differ only in their name (the two waves; a later lab's batch of the
    same settings) render byte-identical tasks: task.toml no longer carries the batch name, whose
    hash made report.py refuse to pool every pair of batches without --allow-mixed-harness."""
    base = _config().model_copy(update={"slots": 1, "wallclock_sec": 36_000})
    one = _render(base.model_copy(update={"batch": "openai-10h-w1"}), tmp_path / "w1", sources)
    two = _render(base.model_copy(update={"batch": "openai-10h-w2"}), tmp_path / "w2", sources)
    assert {k: one[k] for k in FROZEN_KEYS} == {k: two[k] for k in FROZEN_KEYS}
    toml_one = (Path(one["task_dir"]) / "task.toml").read_text()
    assert "openai-10h-w1" not in toml_one
    assert toml_one == (Path(two["task_dir"]) / "task.toml").read_text()
    manifest: dict[str, Any] = {"render": {"task": "minparams", **{k: one[k] for k in FROZEN_KEYS}}}
    other = copy.deepcopy(manifest)
    rows = [
        {"task": "minparams", "track": "common", "batch": b, "agent": "terminus-2",
         "route": "openai", "model": m, "effort": "high"}
        for b, m in (("openai-10h-w1", "gpt-5.5"), ("openai-10h-w2", "o3"))
    ]  # fmt: skip
    notes: list[str] = []
    versions = check_batch_versions(
        rows, {"openai-10h-w1": [manifest], "openai-10h-w2": [other]}, False, notes
    )
    assert not versions.differences and notes == []


def _freeze() -> dict[str, Any]:
    return dict(json.loads(PROTOCOL.read_text())["freeze"])


@needs_upstream
def test_the_checkout_is_the_frozen_harness() -> None:
    """The lock (key freeze): this checkout is the harness frozen at bench-openai-v1 (the version
    fields report.py compares, the code the deployed app must run, the trainer), with the roster
    additions of bench-openai-v1.1 (2026-11-17: a recorded roster that only adds entries reads as
    the frozen one; tests/test_roster_additions.py). A change to any of them fails here: changing
    the frozen harness is a deliberate protocol change, recorded as a new tag and freeze block
    (FROZEN_PROTOCOL.json `freeze`, DESIGN 10 "Freeze"), never by refreshing the hashes alone."""
    freeze = _freeze()
    assert freeze["tag"] == "bench-openai-v1.1"
    assert freeze["roster_additions"]["base_tag"] == "bench-openai-v1"
    assert checkout_problems(freeze, PROTOCOL) == []


@needs_upstream
def test_freeze_check_names_what_differs_from_the_frozen_harness() -> None:
    """A batch of the frozen settings matches; one that changed the agents code, the settings,
    a cell's agent or effort, or ran as a pilot or from a dirty checkout is named; so is a
    deployed app with other code, and a missing tag."""
    freeze = _freeze()
    manifest = template_manifest(freeze, PROTOCOL)
    manifest["config"]["cells"] = [
        {"agent": "terminus-2", "route": "anthropic", "model": "claude-opus-5-5", "effort": "high"}
    ]
    manifest["git_dirty"] = False  # as a batch launched from the committed tag records it
    assert manifest_problems(manifest, freeze) == []
    changed = copy.deepcopy(manifest)
    changed["agents_code_sha256"] = "0" * 64
    changed["config"]["wallclock_sec"] = 4 * 3600
    changed["config"]["cells"][0]["effort"] = "max"
    changed["pilot"] = True
    changed["git_dirty"] = True
    problems = "\n".join(manifest_problems(changed, freeze))
    for part in ("version_fields_sha256", "agents_code_sha256", "wallclock_sec", "effort max",
                 "pilot batch", "uncommitted"):  # fmt: skip
        assert part in problems, part
    code = dict(freeze["fingerprint"]["code"])
    assert deployed_problems(code, freeze) == []
    assert "deployed: task" in deployed_problems({**code, "task": "x"}, freeze)[0]
    assert deployed_problems(None, freeze) == ["deployed: the broker reports no code hashes"]
    assert git_problems("no-such-tag-xyz") == [f"git: no tag no-such-tag-xyz in {ROOT}"]


def test_the_reference_trainer_change_is_recorded_as_agent_facing() -> None:
    """The sandbox ships the trainer as /work/reference/train.py, so the head-dimension fix's
    compile option and comment are agent-visible (the fix's note said nothing agent-facing
    changed); the record names them."""
    from nasbench.agents.adaptations import AGENT_FACING_CHANGES

    entry = next(e for e in AGENT_FACING_CHANGES if e.startswith("2026-11-16 (head-dimension"))
    assert "/work/reference/train.py" in entry and "shape_padding" in entry
    trainer = (ROOT / "nasbench" / "task" / "train.py").read_text()
    assert 'options={"shape_padding": False}' in trainer
