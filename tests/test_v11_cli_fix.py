"""Harness v1.1 = bench-openai-v1 + roster additions + the C-c CLI fix (key int11; 2026-11-17;
FROZEN_PROTOCOL.json `freeze.cli_fix`, notes/ctrlc_fix.md).

The fix (key ctrlc-build) changes exactly three frozen fingerprint fields: version_fields_sha256
(the render's nas.py and build-context hashes, agents_code_sha256 and the agent-facing changes
list behind it), agents_code_sha256 and the deployed `cli` hash. Each is recorded as an
(old -> new) pair, and the checks read a batch as bench-openai-v1 only when it is exactly the
recorded new harness: round-1 and round-2 manifests pool without --allow-mixed-harness, while
another nas.py or any other code change is still a different harness version.
"""

from __future__ import annotations

import copy
import hashlib
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents.adaptations import AGENT_FACING_CHANGES
from nasbench.modal_support.provenance import code_hashes
from nasbench.scoring.freeze import (
    canonical_sha256,
    checkout_problems,
    cli_fix_git_problems,
    deployed_problems,
    frozen_cli_fields,
    frozen_code,
    manifest_fingerprint,
    manifest_problems,
    ran_cli_fix,
    template_manifest,
)
from nasbench.scoring.report import MixedHarnessError, check_batch_versions, version_fields
from tests.test_agents_render import needs_upstream
from tests.test_roster_additions import (
    PROTOCOL,
    _freeze,  # pyright: ignore[reportPrivateUsage]
    _rows,  # pyright: ignore[reportPrivateUsage]
    as_v1,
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
CELL = ["gpt-6-luna"]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _v11(freeze: dict[str, Any]) -> dict[str, Any]:
    """The manifest a round-2 batch of the frozen settings writes from this checkout."""
    manifest = template_manifest(freeze, PROTOCOL)
    manifest["git_dirty"] = False
    return manifest


def test_the_record_is_the_ctrlc_fix_and_three_fingerprint_fields() -> None:
    """freeze.cli_fix records the decision, the evidence, the two files, and exactly the
    three fingerprint fields as (old -> new) pairs whose old values are the frozen ones."""
    freeze = _freeze()
    fix = freeze["cli_fix"]
    assert fix["evidence"] == "notes/ctrlc_fix.md"  # the design notes are not in this repository
    assert (fix["base_tag"], fix["tag"]) == ("bench-openai-v1", freeze["tag"])
    assert fix["files"] == ["nasbench/cli/nas.py", "nasbench/agents/adaptations.py"]
    pairs = fix["fingerprint"]
    assert sorted(pairs) == ["agents_code_sha256", "code.cli", "version_fields_sha256"]
    fingerprint = freeze["fingerprint"]
    assert pairs["version_fields_sha256"]["old"] == fingerprint["version_fields_sha256"]
    assert pairs["agents_code_sha256"]["old"] == fingerprint["agents_code_sha256"]
    assert pairs["code.cli"]["old"] == fingerprint["code"]["cli"]
    assert all(p["old"] != p["new"] for p in pairs.values())
    assert pairs["code.cli"]["new"] == code_hashes()["cli"]
    entry = next(e for e in AGENT_FACING_CHANGES if "key ctrlc-build" in e)
    assert fix["version_fields"]["harness.agent_facing_changes"]["added"] == [_sha(entry)]
    amendment = next(a for a in freeze_amendments() if "C-c CLI fix" in a["text"])
    assert "roster additions" in amendment["text"] and "notes/ctrlc_fix.md" in amendment["text"]
    assert "cli_fix" in freeze["rule"] and "cli_fix" in freeze["tags"][freeze["tag"]]


def freeze_amendments() -> list[dict[str, Any]]:
    import json

    return json.loads(PROTOCOL.read_text())["amendments"]


@needs_upstream
def test_v1_and_v11_manifests_pool_as_one_harness_without_allow_mixed() -> None:
    """A round-2 manifest (this checkout: roster additions + the C-c fix) and the same batch as
    bench-openai-v1 recorded it both match the freeze, have the frozen fingerprint, and pool in
    report.py without --allow-mixed-harness, with notes naming which batch ran what."""
    freeze = _freeze()
    v11 = _v11(freeze)
    v1 = as_v1(v11, freeze)
    raw = version_fields(v1, "minparams", "common", [], freeze={**freeze, "cli_fix": None})
    assert canonical_sha256(raw) == freeze["fingerprint"]["version_fields_sha256"]  # v1 exactly
    assert manifest_problems(v1, freeze) == [] and manifest_problems(v11, freeze) == []
    assert ran_cli_fix(v11, "minparams", "common") and not ran_cli_fix(v1, "minparams", "common")
    for manifest in (v1, v11):
        found = manifest_fingerprint(manifest, "minparams", "common", freeze)
        assert {k: found[k] for k in freeze["fingerprint"]} == freeze["fingerprint"]
    rows = _rows("openai-10h-w1", CELL) + _rows("openai-10h-r2a", CELL)
    notes: list[str] = []
    versions = check_batch_versions(
        rows, {"openai-10h-w1": [v1], "openai-10h-r2a": [v11]}, False, notes
    )
    assert versions.differences == []
    assert versions.labels == {"openai-10h-w1": "v1", "openai-10h-r2a": "v1"}
    assert len(notes) == 2 and "roster additions only" in notes[0]
    assert "C-c CLI fix" in notes[1] and "ran in openai-10h-r2a, not in openai-10h-w1" in notes[1]


def _other_nas_py(m: dict[str, Any]) -> None:
    m["render"]["nas_cli_sha256"] = "0" * 64


def _other_build_context(m: dict[str, Any]) -> None:
    m["render"]["build_context_sha256"] = "0" * 64


def _other_agents_code(m: dict[str, Any]) -> None:
    m["agents_code_sha256"] = "0" * 64


def _other_gateway(m: dict[str, Any]) -> None:
    m["gateway_policy_sha256"] = "0" * 64


def _another_agent_facing_change(m: dict[str, Any]) -> None:
    m["harness"]["agent_facing_changes"].append("2026-11-18 (another change)")


def _fix_entry_dropped(m: dict[str, Any]) -> None:
    m["harness"]["agent_facing_changes"].pop()


def _other_instruction(m: dict[str, Any]) -> None:
    m["render"]["instruction_sha256"] = "0" * 64


OTHER: dict[str, Callable[[dict[str, Any]], None]] = {
    "another nas.py": _other_nas_py,
    "another build context": _other_build_context,
    "other agents code": _other_agents_code,
    "another gateway policy": _other_gateway,
    "another agent-facing change": _another_agent_facing_change,
    "the fix's agent-facing entry dropped": _fix_entry_dropped,
    "another TASK.md": _other_instruction,
}


@needs_upstream
@pytest.mark.parametrize("change", sorted(OTHER))
def test_any_other_change_on_top_of_v11_is_still_a_different_harness(change: str) -> None:
    """Only the recorded pairs, as a whole, read as bench-openai-v1: any further change refuses
    in freeze_check's manifest check and in report.py without --allow-mixed-harness."""
    freeze = _freeze()
    v11 = _v11(freeze)
    v1 = as_v1(v11, freeze)
    other = copy.deepcopy(v11)
    OTHER[change](other)
    assert any("version_fields_sha256" in p for p in manifest_problems(other, freeze))
    raw = version_fields(other, "minparams", "common", CELL)
    assert frozen_cli_fields(raw, freeze) == raw  # nothing read as the frozen harness
    rows = _rows("openai-10h-w1", CELL) + _rows("other", CELL)
    with pytest.raises(MixedHarnessError):
        check_batch_versions(rows, {"openai-10h-w1": [v1], "other": [other]}, False, [])


@needs_upstream
def test_a_tampered_record_reads_nothing_as_frozen() -> None:
    """The pairs are checked as a whole: with one recorded old value wrong, the fixed fields
    no longer reconstruct the frozen ones and nothing is read as bench-openai-v1."""
    freeze = _freeze()
    v11 = _v11(freeze)
    bad = copy.deepcopy(freeze)
    bad["cli_fix"]["version_fields"]["render.nas_cli_sha256"]["old"] = "0" * 64
    raw = version_fields(v11, "minparams", "common", [], freeze={**bad, "cli_fix": None})
    assert frozen_cli_fields(raw, bad) == raw
    assert any("version_fields_sha256" in p for p in manifest_problems(v11, bad))


@needs_upstream
def test_the_sandbox_and_the_deployed_app_must_both_have_the_fix_or_neither() -> None:
    """A batch whose sandbox ran the fix but whose deployed app did not (or the reverse) is not
    v1 or v1.1."""
    freeze = _freeze()
    v11 = _v11(freeze)
    v1 = as_v1(v11, freeze)
    old_app = copy.deepcopy(v11)
    old_app["deployed_code"]["cli"] = freeze["cli_fix"]["fingerprint"]["code.cli"]["old"]
    assert any("is in its sandbox only" in p for p in manifest_problems(old_app, freeze))
    new_app = copy.deepcopy(v1)
    new_app["deployed_code"]["cli"] = freeze["cli_fix"]["fingerprint"]["code.cli"]["new"]
    assert any("is in its deployed app only" in p for p in manifest_problems(new_app, freeze))


def test_deployed_cli_hash_is_read_as_frozen_only_for_the_recorded_pair() -> None:
    """The deployed app: the recorded new `cli` hash reads as the frozen one; any other cli
    hash is a problem."""
    freeze = _freeze()
    local = code_hashes()
    assert frozen_code(local, freeze) == freeze["fingerprint"]["code"]
    assert deployed_problems(local, freeze, local) == []
    other = {**local, "cli": "0" * 64}
    problems = deployed_problems(other, freeze)
    assert problems == [
        f'deployed: cli is "{"0" * 64}", frozen "{freeze["fingerprint"]["code"]["cli"]}"'
    ]


def test_the_recorded_hashes_are_the_code_at_both_tags() -> None:
    """With git: at bench-openai-v1 nas.py, nasbench/cli and nasbench/agents hash to the
    recorded old values, in this checkout (v1.1 before its tag) or at bench-openai-v1.1 to the
    new ones, and only the two recorded files differ there; a wrong record is named."""
    freeze = _freeze()
    assert cli_fix_git_problems(freeze) == []
    bad = copy.deepcopy(freeze)
    bad["cli_fix"]["fingerprint"]["code.cli"]["new"] = "0" * 64
    bad["cli_fix"]["files"] = ["nasbench/cli/nas.py"]
    problems = cli_fix_git_problems(bad)
    assert any("code cli is" in p and "recorded new 000000000000" in p for p in problems)
    assert any("recorded files ['nasbench/cli/nas.py']" in p for p in problems)


@needs_upstream
def test_this_checkout_is_v11_under_both_rules() -> None:
    """The checkout check (as freeze_check runs it) passes with the record and fails without
    it: the fix is a change to the frozen harness that only the record makes v1.1."""
    freeze = _freeze()
    assert checkout_problems(freeze, PROTOCOL) == []
    unrecorded = {k: v for k, v in freeze.items() if k != "cli_fix"}
    found = "\n".join(checkout_problems(unrecorded, PROTOCOL))
    for part in ("version_fields_sha256", "agents_code_sha256", "code: cli"):
        assert part in found, part
