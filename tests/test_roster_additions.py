"""Round 2 of the OpenAI run on harness v1.1 = bench-openai-v1 with roster additions only (key
v11-build; 2026-11-17; FROZEN_PROTOCOL.json `freeze.roster_additions`,
DESIGN 10 "Freeze", notes/openai_run.md "Round 2").

v1.1 adds gpt-6.2-astra and gpt-6.2-sol to the roster. Every bench-openai-v1 entry stays
byte-identical, so the 16 round-1 models run in round 2 exactly as in round 1, and report.py pools
v1 and v1.1 batches as one harness version; anything else in the roster still fails, and every
recorded version is checked at its own tag with git (also under `freeze_check.py --no-git`). Wave
B runs 13 episodes at once (two of each new model as repeated cells, and the replacement of the
voided openai-10h-w2 gpt-5.3-codex episode) and wave A is scored beside it with 3 admin slots
(13 + 3 = 16; a 4th is refused).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents.adaptations import cell_adaptations
from nasbench.agents.batch import BatchConfig
from nasbench.agents.matrix import FROZEN_KEYS, build_manifest, plan_units
from nasbench.agents.models import ModelRef
from nasbench.agents.terminus import terminus_model_info
from nasbench.broker.core import BrokerConfig
from nasbench.broker.testing import Harness, toy_spec
from nasbench.gateway.keys import KeyRecord
from nasbench.gateway.policy import openai_responses
from nasbench.gateway.pricing import Usage, list_cost_usd, price_of
from nasbench.modal_support.provenance import code_hashes
from nasbench.roster import Price, parse, roster
from nasbench.scoring.admin import AdminError, InProcessAdmin, admin_slots_ready
from nasbench.scoring.freeze import (
    checkout_problems,
    deployed_problems,
    frozen_code,
    frozen_roster_sha256,
    manifest_problems,
    roster_additions,
    roster_blocks,
    roster_git_problems,
    roster_version,
    template_manifest,
)
from nasbench.scoring.report import MixedHarnessError, check_batch_versions
from nasbench.scoring.testing import fast_executor, live_broker
from tests.test_agents_config import _scored  # pyright: ignore[reportPrivateUsage]
from tests.test_agents_reasoning_state import StateGateway, llm_for, turns
from tests.test_agents_render import needs_upstream
from tests.test_openai_run import (
    _episode,  # pyright: ignore[reportPrivateUsage]
    _load_score_script,  # pyright: ignore[reportPrivateUsage]
    _quiet,  # pyright: ignore[reportPrivateUsage]
)
from tests.test_stats_score import (
    World,
    heldout,
    world,  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the fixture)
)

# These tests check the recorded harness versions against the original repository's git tags
# (bench-openai-v1, bench-openai-v1.1), which this repository does not have (README).
_HAS_TAGS = (
    subprocess.run(
        ["git", "rev-parse", "-q", "--verify", "refs/tags/bench-openai-v1"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
    ).returncode
    == 0
)
pytestmark = pytest.mark.skipif(not _HAS_TAGS, reason="needs the original repository's git tags")

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results" / "calibration" / "FROZEN_PROTOCOL.json"
BASE_TAG, TAG = "bench-openai-v1", "bench-openai-v1.1"
NEW = ["gpt-6.2-astra", "gpt-6.2-sol"]
SIBLING = {"gpt-6.2-astra": "gpt-6-astra", "gpt-6.2-sol": "gpt-6.1-sol"}
# Wave B (scratch/openai/batches/openai-10h-r2b.toml): round 1 wave 1's 8 models, two episodes
# each of the new models, and the replacement of openai-10h-w2's voided gpt-5.3-codex episode
# (voided on 2026-11-17; runs/openai-10h-w2/VOID.json).
WAVE_B = ["gpt-5.6-terra", "gpt-5.4", "gpt-6-sol", "gpt-6-astra", "gpt-5.5", "gpt-6-luna",
          "gpt-5.4-mini", "gpt-5.1"] + ["gpt-6.2-astra", "gpt-6.2-astra", "gpt-6.2-sol",
          "gpt-6.2-sol"] + ["gpt-5.3-codex"]  # fmt: skip
WAVE_B_SLOTS, ADMIN_SLOTS = 13, 3
assert WAVE_B_SLOTS + ADMIN_SLOTS == 16  # GLOBAL_GPU_CAP


def _freeze() -> dict[str, Any]:
    return dict(json.loads(PROTOCOL.read_text())["freeze"])


def _base_roster() -> bytes:
    """nasbench/roster.toml at bench-openai-v1 (the frozen roster)."""
    shown = subprocess.run(
        ["git", "show", f"{BASE_TAG}:nasbench/roster.toml"], cwd=ROOT, capture_output=True
    )
    assert shown.returncode == 0, f"tag {BASE_TAG} missing: {shown.stderr.decode()[:200]}"
    return shown.stdout


def _current_roster() -> bytes:
    return (ROOT / "nasbench" / "roster.toml").read_bytes()


# --- the roster: additions only ------------------------------------------------------------------


def test_every_bench_openai_v1_roster_entry_is_byte_identical() -> None:
    """v1.1's roster is bench-openai-v1's with two whole blocks inserted: every frozen entry (and
    the header and comments) byte for byte, each parsed entry equal, the frozen order kept; the
    recorded version's hashes are this checkout's."""
    base, cur = _base_roster(), _current_roster()
    freeze = _freeze()
    assert hashlib.sha256(base).hexdigest() == freeze["fingerprint"]["roster_sha256"]
    added, problems = roster_additions(base.decode(), cur.decode())
    assert problems == [] and added == NEW
    old_blocks, new_blocks = roster_blocks(base.decode()), dict(roster_blocks(cur.decode()))
    assert len(dict(old_blocks)) == len(old_blocks)  # one block per id
    for mid, block in old_blocks:
        assert new_blocks[mid] == block, mid
    old, new = parse(base), parse(cur)
    assert [e.id for e in new.entries if e.id not in NEW] == [e.id for e in old.entries]
    for entry in old.entries:
        assert new.get(entry.id) == entry, entry.id
    assert len(old.entries) >= 100 and len(new.entries) == len(old.entries) + 2
    version = roster_version(freeze, "tag", TAG)
    assert version is not None and version["added"] == NEW
    assert version["roster_sha256"] == roster().sha256 == hashlib.sha256(cur).hexdigest()
    assert version["code_roster"] == code_hashes()["roster"]
    assert roster_git_problems(freeze) == []


def _block_of(text: str, mid: str) -> str:
    return dict(roster_blocks(text))[mid]


EDITS: dict[str, Callable[[str], str]] = {
    "a changed price": lambda t: t.replace(
        _block_of(t, "gpt-6-astra"),
        _block_of(t, "gpt-6-astra").replace("input = 10.0", "input = 9.0"),
    ),
    "a changed level list": lambda t: t.replace(
        _block_of(t, "o3"), _block_of(t, "o3").replace('"low", "medium", "high"', '"high"')
    ),
    "a removed entry": lambda t: t.replace(_block_of(t, "gpt-5.1"), ""),
    "a moved entry": lambda t: t.replace(_block_of(t, "gpt-6.1-sol"), "").replace(
        _block_of(t, "o3"), _block_of(t, "o3") + _block_of(t, "gpt-6.1-sol")
    ),
    "a duplicated entry": lambda t: t + "\n" + _block_of(t, "gpt-5"),
    "a changed header": lambda t: t.replace('checked = "2026-11-13"', 'checked = "2026-11-17"'),
    "a changed comment": lambda t: t.replace("# OpenAI: direct API", "# OpenAI: the direct API"),
}


@pytest.mark.parametrize("edit", sorted(EDITS))
def test_anything_but_added_entries_is_a_different_roster(edit: str) -> None:
    """A changed, removed, moved or duplicated entry, or a changed header or comment, is not an
    addition, even next to real additions."""
    base = _base_roster().decode()
    changed = EDITS[edit](base)
    assert changed != base
    _, problems = roster_additions(base, changed)
    assert problems, edit
    _, problems = roster_additions(base, EDITS[edit](_current_roster().decode()))
    assert problems, edit


def test_whole_blocks_added_anywhere_are_additions() -> None:
    """Blocks of new ids inserted before any existing block, or appended, are additions."""
    base = _base_roster().decode()
    new = _block_of(_current_roster().decode(), "gpt-6.2-sol")
    first = base.index("[[model]]")
    for text in (base[:first] + new + base[first:], base + new):
        assert roster_additions(base, text) == (["gpt-6.2-sol"], [])
    reused = new.replace('id = "gpt-6.2-sol"', 'id = "gpt-6-luna"')
    assert roster_additions(base, base + reused)[1]  # an existing id twice is not an addition


HIDDEN_HEADERS = (" [[model]]", "[[ model ]]", "\t[[model]]  # the next model", '[["model"]]')


@pytest.mark.parametrize("header", HIDDEN_HEADERS)
def test_an_unusual_model_header_cannot_hide_an_entry_in_an_added_block(header: str) -> None:
    """A second entry inside an added block, under a header TOML reads as `[[model]]` but not
    written as one (indented, spaced, commented, quoted), is seen: as its own added block (so
    the recorded `added` list no longer matches) or by the parsed check (the roster's entries
    are the frozen ones plus exactly the added ids)."""
    base, cur = _base_roster().decode(), _current_roster().decode()
    sol = _block_of(cur, "gpt-6.2-sol")
    hidden = sol.replace("[[model]]", header, 1).replace(
        'id = "gpt-6.2-sol"', 'id = "gpt-6.4-hidden"'
    )
    text = cur.replace(sol, sol.rstrip("\n") + "\n\n" + hidden)
    assert "gpt-6.4-hidden" in {e.id for e in parse(text.encode()).entries}  # valid TOML
    added, problems = roster_additions(base, text)
    assert added != NEW or problems
    if header != '[["model"]]':  # the block split sees it
        assert added == [*NEW, "gpt-6.4-hidden"]
    else:  # only the parsed check does
        assert added == NEW and any("gpt-6.4-hidden" in p for p in problems)


# --- recorded versions are checked at their tags (git) -------------------------------------------


def _git(repo: Path, *args: str) -> None:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def _tagged_repo(tmp: Path, versions: dict[str, bytes]) -> Path:
    """A git repo with roster.py and roster.toml committed and tagged: BASE_TAG with the frozen
    roster, then each of `versions` (tag -> roster.toml) in order; the checkout is the last."""
    repo = tmp / "repo"
    (repo / "nasbench").mkdir(parents=True)
    _git(repo, "init", "-q")
    loader = (ROOT / "nasbench" / "roster.py").read_bytes()
    for tag, text in {BASE_TAG: _base_roster(), **versions}.items():
        (repo / "nasbench" / "roster.py").write_bytes(loader)
        (repo / "nasbench" / "roster.toml").write_bytes(text)
        _git(repo, "add", "-A")
        _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", tag)
        _git(repo, "tag", tag)
    return repo


def _record(tag: str, text: bytes, added: list[str]) -> dict[str, Any]:
    """A `roster_additions.versions` record of roster.toml `text` (code_roster as deployed)."""
    loader = (ROOT / "nasbench" / "roster.py").read_bytes()
    code = hashlib.sha256()
    for name, data in (("roster.py", loader), ("roster.toml", text)):
        code.update(name.encode() + b"\0" + data + b"\0")
    return {"tag": tag, "added": added, "roster_sha256": hashlib.sha256(text).hexdigest(),
            "code_roster": code.hexdigest()}  # fmt: skip


def _with_versions(freeze: dict[str, Any], *versions: dict[str, Any]) -> dict[str, Any]:
    return {
        **freeze,
        "roster_additions": {**freeze["roster_additions"], "versions": list(versions)},
    }


def test_roster_git_problems_accepts_v11_at_its_tag_and_before_it_is_tagged(
    tmp_path: Path,
) -> None:
    """The recorded v1.1 (tag, added ids, roster_sha256, code_roster) checks out at its tag, and
    in this checkout before the tag exists; its record is this checkout's code hash."""
    freeze = _freeze()
    assert _record(TAG, _current_roster(), NEW) == {
        k: v
        for k, v in roster_version(freeze, "tag", TAG).items()  # type: ignore[union-attr]
        if k in ("tag", "added", "roster_sha256", "code_roster")
    }
    repo = _tagged_repo(tmp_path, {TAG: _current_roster()})
    assert roster_git_problems(freeze, repo) == []
    _git(repo, "tag", "-d", TAG)
    assert roster_git_problems(freeze, repo) == []  # not tagged yet: the checkout is it


TAMPERED: dict[str, tuple[Callable[[str], str], list[str]]] = {
    # gpt-6-astra's input price 10.0 -> 9.0 (the M2 review example), recorded as v1.1
    "a changed entry": (EDITS["a changed price"], NEW),
    # an added model while an existing entry loses a field, recorded with its new id
    "an addition with a changed entry": (
        lambda t: t.replace(
            _block_of(t, "gpt-6.1-sol"),
            _block_of(t, "gpt-6.1-sol").replace('reasoning_context = "all_turns"\n', ""),
        )
        + _block_of(t, "gpt-6.2-sol").replace('id = "gpt-6.2-sol"', 'id = "gpt-6.3-sol"'),
        [*NEW, "gpt-6.3-sol"],
    ),
}


@pytest.mark.parametrize("case", sorted(TAMPERED))
@pytest.mark.parametrize("tagged", [True, False])
def test_a_recorded_roster_that_changes_an_entry_is_refused(
    case: str, tagged: bool, tmp_path: Path
) -> None:
    """A roster that changes a frozen entry, recorded in `versions` with its own hashes, is not
    accepted: at its tag, or (not tagged yet) as this checkout."""
    edit, added = TAMPERED[case]
    text = edit(_current_roster().decode()).encode()
    assert text != _current_roster()
    freeze = _with_versions(_freeze(), _record(TAG, text, added))
    repo = _tagged_repo(tmp_path, {TAG: text})
    if not tagged:
        _git(repo, "tag", "-d", TAG)
    problems = "\n".join(roster_git_problems(freeze, repo))
    assert "differs from the frozen roster" in problems, problems


def test_every_recorded_version_is_checked_not_only_the_checkouts(tmp_path: Path) -> None:
    """The checkout runs v1.1 (fine); an earlier recorded version is still checked at its own
    tag: a changed entry there, a wrong roster_sha256, a wrong code_roster, a wrong added list,
    and a version with no tag that is not the checkout are each a problem."""
    cur = _current_roster()
    bad = EDITS["a changed price"](cur.decode()).encode()
    good = _record(TAG, cur, NEW)
    repo = _tagged_repo(tmp_path, {"bench-openai-v1.0.9": bad, TAG: cur})
    freeze = _freeze()
    assert roster_git_problems(_with_versions(freeze, good), repo) == []
    cases = {
        "differs from the frozen roster": _record("bench-openai-v1.0.9", bad, NEW),
        "recorded c9c38506bd77": {**good, "tag": "bench-openai-v1.0.9"},
        "recorded code_roster": {**good, "code_roster": "0" * 64},
        "recorded ['gpt-6.2-astra']": {**good, "added": NEW[:1]},
        "no tag bench-openai-v9": {**_record("bench-openai-v9", bad, NEW)},
    }
    for want, version in cases.items():
        problems = "\n".join(roster_git_problems(_with_versions(freeze, good, version), repo))
        assert want in problems, (want, problems)


@needs_upstream
def test_checkout_problems_checks_recorded_versions_also_without_git_mode(tmp_path: Path) -> None:
    """checkout_problems (what `freeze_check.py --no-git` runs) checks every recorded version
    with git: a bogus record fails it even though this checkout's roster is a recorded one."""
    freeze = _freeze()
    assert checkout_problems(freeze, PROTOCOL) == []
    bogus = _record(
        "bench-openai-v9", EDITS["a changed price"](_current_roster().decode()).encode(), NEW
    )
    version = roster_version(freeze, "tag", TAG)
    assert version is not None
    problems = checkout_problems(_with_versions(freeze, dict(version), bogus), PROTOCOL)
    assert problems == ["checkout: roster version bench-openai-v9: no tag bench-openai-v9, and "
                        "this checkout's roster is not it"]  # fmt: skip


# --- the new models: their siblings' settings ----------------------------------------------------


SAME_FIELDS = (
    "lab", "family", "routes", "open_weights", "context", "max_input", "max_output", "effort",
    "levels", "effort_map", "budget_tokens", "effort_param", "provider", "adapters", "cache_ttl",
    "precision", "interactions", "reasoning_context", "cap_scope", "state_kept",
    "upstream_sampling", "prompt_overhead", "status",
)  # fmt: skip


def test_the_new_models_have_their_siblings_settings_and_the_announced_prices() -> None:
    """gpt-6.2-astra / gpt-6.2-sol: gpt-6-astra's / gpt-6.1-sol's GPT-6.x settings and cell facts
    (the manifest's per-cell record), the 2026-11-17 prices with the GPT-6 cache-write (1.25x
    input) and long-context conventions, and the gateway prices and pins them."""
    prices = {
        "gpt-6.2-astra": Price(input=8.0, cache_read=0.4, cache_write=10.0, output=40.0),
        "gpt-6.2-sol": Price(input=2.0, cache_read=0.1, cache_write=2.5, output=10.0),
    }
    for new, old in SIBLING.items():
        entry, sibling = roster().get(new, "openai"), roster().get(old, "openai")
        for name in SAME_FIELDS:
            assert getattr(entry, name) == getattr(sibling, name), (new, name)
        assert entry.released == "2026-11-17" and entry.usable
        assert entry.levels == ("low", "medium", "high", "xhigh", "max")
        assert entry.reasoning_context == "all_turns" and entry.prompt_overhead == 0
        want = prices[new]
        assert (entry.price.input, entry.price.cache_read, entry.price.output) == (  # type: ignore[union-attr]
            want.input,
            want.cache_read,
            want.output,
        )
        assert entry.price is not None and sibling.price is not None
        assert entry.price.cache_write == 1.25 * entry.price.input
        assert sibling.price.cache_write == 1.25 * sibling.price.input
        for name in (
            "long_context_threshold",
            "long_context_input_mult",
            "long_context_output_mult",
        ):
            assert getattr(entry.price, name) == getattr(sibling.price, name)
        assert price_of(new) == entry.price
        facts = cell_adaptations("terminus-2", "openai", new, "high", 230_000, "1h")
        assert facts == cell_adaptations("terminus-2", "openai", old, "high", 230_000, "1h")
        info = terminus_model_info(ModelRef(route="openai", model=new))
        assert info == terminus_model_info(ModelRef(route="openai", model=old))
        key = KeyRecord(key_hash="h", episode_id="ep-1", route="openai", model=new, effort="high")
        body: dict[str, Any] = {"model": new, "input": "hi", "reasoning": {"effort": "low"}}
        assert len(openai_responses(body, key)) == 2  # store and effort pinned
        assert body["reasoning"]["effort"] == "high" and body["store"] is False
    long = Usage(input_tokens=300_000, output_tokens=1_000)
    assert list_cost_usd("gpt-6.2-astra", long) == pytest.approx((300_000 * 16 + 1_000 * 60) / 1e6)


def _requests(model: str, tmp: Path) -> list[tuple[str, dict[str, Any]]]:
    gw = StateGateway()
    thread = threading.Thread(target=gw.server.serve_forever, daemon=True)
    thread.start()
    try:
        asyncio.run(turns(llm_for(tmp, gw.url, f"openai/{model}"), 3))
    finally:
        gw.server.shutdown()
    return gw.requests


def test_terminus_sends_the_new_models_what_it_sends_their_siblings(tmp_path: Path) -> None:
    """Three Terminus-2 turns (reasoning state resent) produce the same request bodies, model id
    aside, although LiteLLM's built-in model map knows the siblings and not the new models."""
    for new, old in SIBLING.items():
        sent_new = json.dumps(_requests(new, tmp_path / new)).replace(new, "MODEL")
        sent_old = json.dumps(_requests(old, tmp_path / old)).replace(old, "MODEL")
        assert sent_new == sent_old
        assert '"all_turns"' in sent_new and '"effort": "high"' in sent_new


# --- freeze_check and report.py ------------------------------------------------------------------


def _manifest(models: list[str], *, roster_sha: str, code: dict[str, str]) -> dict[str, Any]:
    """A scored wave's manifest from this checkout's code (render hashes fixed), as run under
    the roster `roster_sha` and deployed code `code` (a bench-openai-v1 batch: the frozen
    roster's hashes; every frozen entry is byte-identical, so its cells' facts are these)."""
    cells = [
        {"agent": "terminus-2", "route": "openai", "model": m, "effort": "high"} for m in models
    ]
    config = BatchConfig.model_validate(
        _scored(wallclock_sec=36_000, slots=1, executor="gpu", all_at_once=True, cells=cells)
    )
    render = {"task": "minparams", **{k: f"{k}-hash" for k in FROZEN_KEYS}}
    manifest = build_manifest(config, render, None, code)
    manifest["roster_sha256"] = manifest["harness"]["roster_sha256"] = roster_sha
    return manifest


def _rows(batch: str, models: list[str]) -> list[dict[str, Any]]:
    return [
        {"task": "minparams", "track": "common", "batch": batch, "agent": "terminus-2",
         "route": "openai", "model": m, "effort": "high"}
        for m in models
    ]  # fmt: skip


def test_v1_and_v11_batches_pool_as_one_harness_version_in_report_py() -> None:
    """Round 1 (bench-openai-v1: the frozen roster) and round 2 (bench-openai-v1.1: the recorded
    additions-only roster) pool without --allow-mixed-harness: the same models' cells are
    compared fact by fact and match, the new models' cells stand alone, and the report notes
    which batch ran which roster."""
    freeze = _freeze()
    v1 = _manifest(WAVE_B[:8], roster_sha=freeze["fingerprint"]["roster_sha256"],
                   code=dict(freeze["fingerprint"]["code"]))  # fmt: skip
    v11 = _manifest(WAVE_B, roster_sha=roster().sha256, code=code_hashes())
    rows = _rows("openai-10h-w1", WAVE_B[:8]) + _rows("openai-10h-r2b", WAVE_B)
    notes: list[str] = []
    versions = check_batch_versions(
        rows, {"openai-10h-w1": [v1], "openai-10h-r2b": [v11]}, False, notes
    )
    assert versions.differences == []
    assert versions.labels == {"openai-10h-w1": "v1", "openai-10h-r2b": "v1"}
    assert len(notes) == 1 and "roster additions only" in notes[0]
    assert f"the {TAG} roster (+ gpt-6.2-astra, gpt-6.2-sol)" in notes[0]
    assert f"openai-10h-w1 the {BASE_TAG} roster" in notes[0]
    # the same two manifests under one roster: no note
    notes = []
    check_batch_versions(rows, {"openai-10h-w1": [v11], "openai-10h-r2b": [v11]}, False, notes)
    assert notes == []
    assert frozen_roster_sha256(roster().sha256) == freeze["fingerprint"]["roster_sha256"]
    assert frozen_code(code_hashes(), freeze) == freeze["fingerprint"]["code"]


def test_a_changed_existing_entry_is_still_a_different_harness_version() -> None:
    """A roster with an existing entry changed (or any unrecorded roster, an additions-only one
    included) is refused by report.py without --allow-mixed-harness, and by freeze_check's
    manifest and deployed checks."""
    freeze = _freeze()
    base = _base_roster().decode()
    changed = EDITS["a changed price"](_current_roster().decode())
    unrecorded = base + _block_of(_current_roster().decode(), "gpt-6.2-sol")
    assert roster_additions(base, changed)[1] and not roster_additions(base, unrecorded)[1]
    v1 = _manifest(WAVE_B[:8], roster_sha=freeze["fingerprint"]["roster_sha256"],
                   code=dict(freeze["fingerprint"]["code"]))  # fmt: skip
    rows = _rows("openai-10h-w1", WAVE_B[:8]) + _rows("other", WAVE_B[:8])
    for text in (changed, unrecorded):
        sha = hashlib.sha256(text.encode()).hexdigest()
        assert frozen_roster_sha256(sha) == sha
        other = _manifest(WAVE_B[:8], roster_sha=sha, code=code_hashes())
        with pytest.raises(MixedHarnessError, match="roster_sha256"):
            check_batch_versions(rows, {"openai-10h-w1": [v1], "other": [other]}, False, [])
        versions = check_batch_versions(rows, {"openai-10h-w1": [v1], "other": [other]}, True, [])
        assert [d[2] for d in versions.differences] == ["roster_sha256"]
    code = {**freeze["fingerprint"]["code"], "roster": "0" * 64}
    assert deployed_problems(code, freeze) == [
        f'deployed: roster is "{"0" * 64}", frozen "{freeze["fingerprint"]["code"]["roster"]}"'
    ]


def test_freeze_check_deployed_wants_the_checkouts_code() -> None:
    """--deployed: v1.1 deployed matches a v1.1 checkout; bench-openai-v1 still deployed is the
    frozen harness (round 1's code) but not this checkout's, which adds models it lacks and has
    the C-c CLI fix (freeze.cli_fix; tests/test_v11_cli_fix.py)."""
    freeze = _freeze()
    local = code_hashes()
    assert deployed_problems(local, freeze, local) == []
    old = dict(freeze["fingerprint"]["code"])
    assert deployed_problems(old, freeze) == []
    problems = deployed_problems(old, freeze, local)
    assert [p.split(" is ")[0] for p in problems] == ["deployed: cli", "deployed: roster"]
    assert all(p.endswith("(deploy this checkout)") for p in problems)


def as_v1(manifest: dict[str, Any], freeze: dict[str, Any]) -> dict[str, Any]:
    """`manifest` as bench-openai-v1 recorded it: the recorded old values of every field the C-c
    fix changes, the frozen roster and the frozen deployed code."""
    fix = freeze["cli_fix"]
    fields = fix["version_fields"]
    v1 = copy.deepcopy(manifest)
    v1["agents_code_sha256"] = fields["agents_code_sha256"]["old"]
    for key in ("nas_cli_sha256", "build_context_sha256"):
        v1["render"][key] = fields[f"render.{key}"]["old"]
    added = set(fields["harness.agent_facing_changes"]["added"])
    v1["harness"]["agent_facing_changes"] = [
        e
        for e in v1["harness"]["agent_facing_changes"]
        if hashlib.sha256(e.encode()).hexdigest() not in added
    ]
    v1["roster_sha256"] = v1["harness"]["roster_sha256"] = freeze["fingerprint"]["roster_sha256"]
    v1["deployed_code"] = dict(freeze["fingerprint"]["code"])
    return v1


@needs_upstream
def test_freeze_check_accepts_v1_and_v11_manifests_and_this_checkout() -> None:
    """The checkout (v1.1) is the frozen harness under the roster additions rule; a v1.1 batch
    manifest and the same manifest as bench-openai-v1 recorded it both match; a manifest whose
    roster is not recorded does not."""
    freeze = _freeze()
    assert freeze["tag"] == TAG and set(freeze["tags"]) == {BASE_TAG, TAG}
    assert freeze["roster_additions"]["base_tag"] == BASE_TAG
    assert checkout_problems(freeze, PROTOCOL) == []
    v11 = template_manifest(freeze, PROTOCOL)
    v11["git_dirty"] = False
    assert v11["roster_sha256"] == roster().sha256 != freeze["fingerprint"]["roster_sha256"]
    assert manifest_problems(v11, freeze) == []
    v1 = as_v1(v11, freeze)  # also without the C-c CLI fix (tests/test_v11_cli_fix.py)
    assert manifest_problems(v1, freeze) == []
    other = copy.deepcopy(v11)
    other["roster_sha256"] = "1" * 64
    other["deployed_code"] = {**v11["deployed_code"], "roster": "2" * 64}
    problems = "\n".join(manifest_problems(other, freeze))
    for part in ("version_fields_sha256", "roster_sha256", "code: roster"):
        assert part in problems, part
    no_versions = {**freeze, "roster_additions": {**freeze["roster_additions"], "versions": []}}
    assert any("roster" in p for p in manifest_problems(v11, no_versions))


# --- wave B: 13 episodes at once, two per new model; wave A scored beside it ---------------------


def _wave_b() -> BatchConfig:
    """Wave B as in scratch/openai/batches/openai-10h-r2b.toml."""
    cells = [
        {"agent": "terminus-2", "route": "openai", "model": m, "effort": "high"} for m in WAVE_B
    ]
    return BatchConfig.model_validate(
        _scored(wallclock_sec=36_000, slots=1, executor="gpu", max_concurrent=WAVE_B_SLOTS,
                all_at_once=True, block_seed=2026111702, cells=cells)  # fmt: skip
    )


def test_wave_b_runs_two_episodes_of_each_new_model_as_repeated_cells() -> None:
    """A repeated cell is its own unit (trial, episode): 13 units at once on an idle broker,
    two each for the new models, one manifest record per cell; refused beside wave A's
    scoring."""
    config = _wave_b()
    units = plan_units(config)
    assert len(units) == WAVE_B_SLOTS == config.concurrency
    names = [u.trial_name(config.batch, 1) for u in units]
    assert len(set(names)) == WAVE_B_SLOTS
    by_model = [u.cell.model for u in units]
    assert by_model.count("gpt-6.2-astra") == by_model.count("gpt-6.2-sol") == 2
    assert by_model.count("gpt-5.3-codex") == 1
    assert sorted(by_model) == sorted(WAVE_B)
    idle = {"capacity": 16, "admin_slots": 0, "reserved_slots": 0, "mock_capacity": 16,
            "reserved_mock_slots": 0, "open_episodes": []}  # fmt: skip
    assert config.all_at_once_problems(idle, WAVE_B_SLOTS) == []
    scoring = {**idle, "admin_slots": ADMIN_SLOTS, "reserved_slots": ADMIN_SLOTS}
    assert any(
        f"admin_slots {ADMIN_SLOTS}" in p
        for p in config.all_at_once_problems(scoring, WAVE_B_SLOTS)
    )
    manifest = build_manifest(config, {"task": "minparams"}, None)
    assert len(manifest["harness"]["cells"]) == len(set(WAVE_B)) == 11  # repeats share facts


def test_scoring_beside_wave_b_takes_3_admin_slots_and_never_4() -> None:
    """13 open one-slot episodes with work queued: set_capacity takes admin_slots 3 (16 in
    all) and refuses 4 (409); 16 jobs at once, never more, and every episode keeps its slot."""
    h = Harness(config=BrokerConfig())
    wave = [
        h.episode(slots=1, wallclock_sec=36_000, key=f"r2b-{i}")[0] for i in range(WAVE_B_SLOTS)
    ]
    spec = toy_spec(d_model=256, name="small")
    for ep in wave:
        h.agent(ep, "submit", specs=[spec], seeds=list(range(40)))
    h.run(30)
    assert h.admin("status")["reserved_slots"] == WAVE_B_SLOTS
    refused = h.broker.admin_op("set_capacity", {"gpus": 16, "admin_slots": ADMIN_SLOTS + 1})
    assert not refused["ok"] and refused["status"] == 409
    admin = InProcessAdmin(h.broker)
    assert admin_slots_ready(admin, ADMIN_SLOTS, log=_quiet)
    h.admin("submit", specs=[spec], seeds=list(range(1000, 1040)), eval_heldout=True)
    peak = 0
    for _ in range(60):
        h.run(5)
        busy = int(h.admin("status")["busy"])
        assert busy <= 16
        peak = max(peak, busy)
        for ep in wave:
            info = h.agent(ep, "info")
            if info["queued"]:
                assert info["running"] + info["dispatched"] == 1, (ep, info)
    assert peak == 16


def test_score_py_scores_wave_a_beside_wave_b_with_3_admin_slots(
    world: World,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scripts/score.py on wave A (closed) while wave B's 13 episodes are open: `--admin-slots 4`
    is refused before anything is submitted; `--admin-slots 3` scores and gives the slots back."""
    score_script = _load_score_script()
    out = tmp_path / "out"
    with live_broker(fast_executor(heldout), admin_slots=0) as broker:
        admin = InProcessAdmin(broker)
        monkeypatch.setattr(score_script, "connect", lambda target: admin)  # pyright: ignore
        scored = [_episode(broker, "openai-10h-r2a", u, close=True) for u in range(2)]
        wave_b = [_episode(broker, "openai-10h-r2b", u, close=False) for u in range(WAVE_B_SLOTS)]
        assert admin.call("status", {})["reserved_slots"] == WAVE_B_SLOTS
        base = ["openai-10h-r2a", "--admin", "x", "--protocol", str(world.tmp / "protocol.json"),
                "--out", str(out), "--runs-dir", str(tmp_path / "runs")]  # fmt: skip
        jobs_before = len(admin.call("jobs", {"episode_id": "admin"})["jobs"])
        with pytest.raises(AdminError, match="409"):
            score_script.main([*base, "--admin-slots", str(ADMIN_SLOTS + 1)])
        assert len(admin.call("jobs", {"episode_id": "admin"})["jobs"]) == jobs_before
        assert score_script.main([*base, "--admin-slots", str(ADMIN_SLOTS)]) == 0
        status = admin.call("status", {})
        assert status["admin_slots"] == 0 and status["reserved_slots"] == WAVE_B_SLOTS
        assert sorted(status["open_episodes"]) == sorted(wave_b)
    rows = [json.loads(line) for line in (out / "openai-10h-r2a.jsonl").read_text().splitlines()]
    assert sorted(r["episode_id"] for r in rows) == sorted(scored)
