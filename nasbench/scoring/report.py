"""Pre-registered report tables and figure (DESIGN section 10; the review's validity lens).

Per task and track (common = Terminus-2 for every model, native = vendor CLIs, exploratory =
other harnesses), one row per (agent, model, effort) cell: n, the primary score with a 95%
Student-t CI over episodes and its Holm tier (Holm-adjusted pairwise permutation tests on
per-episode scores, valid at small n), the S_soft diagnostic, the pass rate and mean held-out
delta with CIs from the JOINT bootstrap (episodes plus the shared scoring seeds, since every
agent is compared with the same baseline runs; percentile intervals that under-cover at small
n), median params, FLOPs ratio, API $, GPU-h, runs, slot utilization, API wall time,
no-submission rate and Brier score. Also: pairwise P(A > B) from the episode bootstrap
(descriptive, not a test), the harness effect (native minus common for the same model, Welch t
interval), and a params-vs-delta scatter.

Primary score (frozen in the protocol, PRIMARY_SCORES): the hard score for minparams (the told
payoff, log scale), nats gained over the cap reference for mincap; S_soft (floored at 0) is a
reported diagnostic.

Ranked final candidates (minparams, amendment 2026-11-16): the headline columns keep their
meaning per episode (pass = any candidate passed at alpha / k; hard = r of the smallest passing
candidate; mean delta and S_soft of the selected candidate), and the joint bootstrap redoes each
episode's selection under every seed resample. Candidate-level columns: the mean k and the
episodes won by a candidate other than rank 1 (cells.csv, the table), each episode's k, alpha,
winning and selected rank and its candidates' params, UCBs and passes (episodes.csv), one row
per candidate (candidates.csv), and the Brier score and a calibration table of predicted pass
probabilities over candidates (each against its own pass). Score rows from before ranked finals
read as one candidate, rank 1, at the rule's alpha.

Pilot episodes (score rows with `pilot` not false) are dropped with a note (DESIGN 10). Every
report states where the pinned effort sits on each cell's ladder of levels (`effort_note`, a
`rung` column such as `high 3/5`; UX-11, fairness-r1 F4) and each track's context policy
(`context_note`; UX-3).

Harness versions (fairness-r6 FR6-4, DESIGN 10): the cells of one task and track are compared
and pooled only within one harness version: `check_batch_versions` stops the report when the
reported batches (or a batch resumed with `--allow-drift`, its `manifest.drift-*.json`) differ
in the track's rule fields, the code and frozen fields run_matrix freezes within a batch, or a
reported cell's facts; `--allow-mixed-harness` pools them with a "Harness versions" section, a
`harness_version` column in episodes.csv and cells.csv, pooled cells marked in the tables, and
harness effects whose two sides come from different versions marked. A recorded additions-only
roster (FROZEN_PROTOCOL.json `freeze.roster_additions`, adopted 2026-11-17: the
frozen roster with whole entries added, every frozen entry byte-identical) counts as the frozen
roster, and the recorded C-c CLI fix (`freeze.cli_fix`: exactly its recorded hash pairs) as
the frozen CLI, so bench-openai-v1 and bench-openai-v1.1 batches pool as one version, with notes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from nasbench import stats
from nasbench.agents.adaptations import TERMINUS_MAX_OUTPUT_TOKENS, reply_mode
from nasbench.agents.adaptations import effort_rung as adaptation_effort_rung
from nasbench.agents.matrix import FROZEN_KEYS
from nasbench.roster import Entry, roster
from nasbench.scoring.fairness import BatchFairness, compaction_view, episode_facts
from nasbench.scoring.fairness_data import cell_slug
from nasbench.scoring.freeze import (
    frozen_cli_fields,
    frozen_roster_sha256,
    ran_cli_fix,
    repo_freeze,
    roster_version,
)
from nasbench.scoring.protocol import Protocol
from nasbench.scoring.score import FINAL_STATUSES, unresolved_candidate
from nasbench.scoring.void import load_void, void_path
from nasbench.stats import FloatArray, IndexArray

TRACKS = ("common", "native", "cross", "exploratory")
DEFAULT_COMPACT_TOKENS = 230_000  # the common track's trigger for windows of 271K and up
TASKS = ("minparams", "mincap")
TRACK_COLORS = {
    "common": "#2a78d6",
    "native": "#eb6834",
    "cross": "#8e5cd9",
    "exploratory": "#1baf7a",
}
INK, MUTED, GRID, BASELINE_INK = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"


@dataclass(frozen=True)
class Selection:
    rows: list[dict[str, Any]]
    notes: list[str]


class UnvoidedRerunError(ValueError):
    """A rerun unit's earlier attempt is not in VOID.json."""


class UnvoidedInfraError(ValueError):
    """An episode meets the mechanical void rule (`nasbench.scoring.void`) but is not voided."""


class MissingHarnessError(ValueError):
    """A reported batch has no manifest (or no `harness` block), or a reported cell is not in
    it: its harness adaptations cannot be reported (fairness-r2 FR2-3)."""


class MixedHarnessError(ValueError):
    """Reported cells of one task and track come from batches (or a batch resumed with
    `--allow-drift`) that ran different harness rules or code (fairness-r6 FR6-4)."""


class UnreviewedFairnessError(ValueError):
    """An episode's batch has no fairness check, or its fairness flags are neither reviewed
    (FAIRNESS_REVIEW.json) nor voided (notes/fairness_checker.md)."""


def _read_rows(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Score rows, one per episode: the same episode in several files must be the same row."""
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "episode_id" not in row:
                raise ValueError(f"{path}:{n}: not a score row (no episode_id)")
            episode = str(row["episode_id"])
            if episode in rows and rows[episode] != row:
                raise ValueError(f"{path}:{n}: episode {episode} appears with different rows")
            rows[episode] = row
    return list(rows.values())


def batch_voids(paths: Sequence[Path], runs_dir: Path) -> dict[str, str]:
    """Every `runs/<batch>/VOID.json` of the batches in the score rows, merged."""
    void: dict[str, str] = {}
    for batch in sorted({str(row.get("batch")) for row in _read_rows(paths)}):
        void |= load_void(void_path(runs_dir, batch))
    return void


Harness = Mapping[str, Mapping[str, Any] | None]  # batch -> its manifest's `harness` block


def batch_harness(paths: Sequence[Path], runs_dir: Path) -> dict[str, dict[str, Any] | None]:
    """Every batch's manifest `harness` block (`runs/<batch>/manifest.json`; None if missing):
    the per-cell adaptations and interactions the report lists (fairness-r2 FR2-3)."""
    out: dict[str, dict[str, Any] | None] = {}
    for batch in sorted({str(row.get("batch")) for row in _read_rows(paths)}):
        path = runs_dir / batch / "manifest.json"
        block = json.loads(path.read_text()).get("harness") if path.exists() else None
        out[batch] = block if isinstance(block, dict) else None
    return out


def sampling_model(row: Mapping[str, Any]) -> str | None:
    """The model of a Terminus-2 OpenRouter row, for the roster's sampling fallback."""
    if row.get("agent") == "terminus-2" and row.get("route") == "openrouter":
        return str(row.get("model"))
    return None


def terminus_model(row: Mapping[str, Any]) -> str | None:
    """The model of a Terminus-2 row (any route), for the roster's prompt-overhead fallback."""
    return str(row.get("model")) if row.get("agent") == "terminus-2" else None


def row_harness(row: Mapping[str, Any], harness: Harness) -> dict[str, Any] | None:
    """The row's cell in its batch's manifest (`harness.cells[<cell slug>]`)."""
    block = harness.get(str(row.get("batch"))) or {}
    found = (block.get("cells") or {}).get(cell_slug(dict(row)))
    return found if isinstance(found, dict) else None


# --- harness versions (fairness-r6 FR6-4) -------------------------------------------------------

Manifests = Mapping[str, Sequence[Mapping[str, Any]]]  # batch -> [manifest, *drift manifests]
# Track-level rule fields of the manifest's `harness` block, per track (all tracks: the idle rule
# and the agent-facing text changes).
TRACK_RULE_KEYS: dict[str, tuple[str, ...]] = {
    "common": (
        "terminus_reasoning_state",
        "terminus_max_output_tokens",
        "terminus_no_event_timeout_s",  # fairness-r8 FR8-2
        "terminus_read_timeout_s",
        "terminus_parser_auto_fixes",
        "terminus_empty_commands_wait_s",
        "terminus_precompact_notice",  # 2026-11-16
        "terminus_terminal_ended",
    ),
}
ALL_TRACK_RULE_KEYS = ("idle_rule", "agent_facing_changes")
# The code and frozen fields run_matrix already freezes within a batch (`matrix.manifest_drift`),
# compared by hash or value, not by image or deploy ids.
MANIFEST_VERSION_KEYS = (
    "agents_code_sha256",
    "gateway_policy_sha256",
    "roster_sha256",
    "cli_versions",
    "prompt_cache",
    # The libraries that implement the common track (fairness-r8 FR8-5).
    "harbor_version",
    "litellm_version",
    "uv_lock_sha256",
)
# Per-cell facts that change what a cell runs (a difference stops the report), as opposed to
# prose-only facts (interactions: the recorded text changed).
PROSE_FACTS = frozenset({"interactions", "roster_interactions"})


def batch_manifests(paths: Sequence[Path], runs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Every reported batch's whole manifest, then its `manifest.drift-*.json` (written by
    run_matrix `--allow-drift` when frozen fields changed on a resume); [] if it has none."""
    out: dict[str, list[dict[str, Any]]] = {}
    for batch in sorted({str(row.get("batch")) for row in _read_rows(paths)}):
        found: list[dict[str, Any]] = []
        main = runs_dir / batch / "manifest.json"
        drifts = sorted((runs_dir / batch).glob("manifest.drift-*.json"))
        for path in [main, *drifts] if main.exists() else []:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                found.append(data)  # pyright: ignore[reportUnknownArgumentType]
        out[batch] = found
    return out


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def version_fields(
    manifest: Mapping[str, Any],
    task: str,
    track: str,
    cells: Iterable[str],
    freeze: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What a batch's version of one task and track is made of (fairness-r6 FR6-4): (a) the
    track's rule fields, (b) the code and frozen fields run_matrix freezes within a batch (by
    hash: context policy, egress mode and hashes, prompt cache, the agent-facing values, the
    task's render hashes), (c) each reported cell's facts, key by key. A recorded additions-only
    roster's `roster_sha256` reads as the frozen roster's (`freeze.frozen_roster_sha256`, the
    roster additions rule of 2026-11-17; `freeze` defaults to this checkout's FROZEN_PROTOCOL.json):
    the same harness for the frozen roster's models, whose cells' facts are still compared."""
    harness: Mapping[str, Any] = manifest.get("harness") or {}
    out: dict[str, Any] = {}
    for key in (*ALL_TRACK_RULE_KEYS, *TRACK_RULE_KEYS.get(track, ())):
        out[f"harness.{key}"] = harness.get(key)
    for key in MANIFEST_VERSION_KEYS:
        out[key] = manifest.get(key)
    out["roster_sha256"] = frozen_roster_sha256(out["roster_sha256"], freeze)
    policy: Mapping[str, Any] = manifest.get("context_policy") or {}
    out["context_policy"] = {
        k: policy.get(k) for k in ("by_track", "reasoning_state", "compact_tokens", "forced")
    }
    egress: Mapping[str, Any] = manifest.get("egress") or {}
    out["egress"] = {
        k: v for k, v in egress.items() if k == "mode" or k.endswith(("sha256", "_image"))
    }
    out["agent_text"] = (manifest.get("agent_text") or {}).get("values")
    render: Mapping[str, Any] = manifest.get("render") or {}
    if render.get("task") in (None, task):
        out["render"] = {k: render.get(k) for k in FROZEN_KEYS}
    cell_facts: Mapping[str, Any] = harness.get("cells") or {}
    for cell in cells:
        facts = cell_facts.get(cell)
        if isinstance(facts, dict):
            out[f"cell {cell}"] = True  # the cell is in this manifest
            for key, value in facts.items():  # pyright: ignore[reportUnknownVariableType]
                out[f"cell {cell}: {key}"] = value
    return frozen_cli_fields(out, repo_freeze() if freeze is None else freeze)


def _value_label(value: Any) -> str:
    text = _canonical(value)
    digest = hashlib.sha256(text.encode()).hexdigest()[:8]
    return f"{digest} {' '.join(text.split()[:6])[:60]}"


@dataclass
class HarnessVersions:
    """The harness version of each reported batch and what differs (fairness-r6 FR6-4)."""

    labels: dict[str, str] = field(default_factory=lambda: {})  # batch -> v1, v2, ... (v1+v2)
    # (task, track, key, {version label: value label}, kind "rule" / "behaviour" / "prose")
    differences: list[tuple[str, str, str, dict[str, str], str]] = field(default_factory=lambda: [])

    def lines(self) -> list[str]:
        """The report's "Harness versions" section."""
        out = [
            "## Harness versions",
            "",
            "Reported cells of one task and track come from batches that ran different harness "
            "rules or code (pooled with --allow-mixed-harness; fairness-r6 FR6-4). Versions: "
            + ", ".join(f"{b} {v}" for b, v in sorted(self.labels.items()))
            + ". What differs (version: short hash and first words of the value):",
            "",
        ]
        for task, track, key, values, kind in self.differences:
            held = "; ".join(f"{v}: {text}" for v, text in sorted(values.items()))
            out.append(f"- {task} {track} track, {key} ({kind}): {held}")
        return out + [""]


def _kind(key: str) -> str:
    if key.startswith("cell "):
        return "prose" if key.rsplit(": ", 1)[-1] in PROSE_FACTS else "behaviour"
    return "rule"


def roster_note(
    task: str,
    track: str,
    rosters: Mapping[str, Any],
    variants: Mapping[str, Mapping[str, Any]],
    notes: list[str],
) -> None:
    """A note when batches pooled as one version ran different rosters that the roster
    additions rule reads as the frozen one (FROZEN_PROTOCOL.json `freeze.roster_additions`)."""
    if len(set(map(_canonical, rosters.values()))) < 2:
        return
    if len({_canonical(v.get("roster_sha256")) for v in variants.values()}) > 1:
        return  # a real difference: check_batch_versions names it
    freeze = repo_freeze()
    ran: list[str] = []
    for name, sha in sorted(rosters.items()):
        version = roster_version(freeze, "roster_sha256", sha)
        ran.append(
            f"{name} the {version['tag']} roster (+ {', '.join(version['added'])})"
            if version
            else f"{name} the {freeze.get('roster_additions', {}).get('base_tag')} roster"
        )
    notes.append(
        f"{task} {track} track: roster additions only (FROZEN_PROTOCOL.json "
        "freeze.roster_additions, adopted 2026-11-17): " + "; ".join(ran) + "; "
        "every frozen entry byte-identical, so one harness version for the frozen roster's models"
    )


def check_batch_versions(
    rows: Sequence[Mapping[str, Any]],
    manifests: Manifests,
    allow_mixed: bool,
    notes: list[str],
) -> HarnessVersions:
    """MixedHarnessError unless every task and track's reported cells come from batches with one
    harness version (`version_fields`), and no reported batch was resumed into another version
    (its `manifest.drift-*.json`); with `allow_mixed`, the differences are returned for the
    report's "Harness versions" section and its `harness_version` columns, with a note. Applies
    to every track. Batches without a manifest are left to `check_harness`."""
    groups: dict[tuple[str, str], dict[str, set[str]]] = {}
    for row in rows:
        key = (str(row.get("task")), str(row.get("track")))
        groups.setdefault(key, {}).setdefault(str(row.get("batch")), set()).add(
            cell_slug(dict(row))
        )
    fingerprints: dict[str, list[str]] = {}
    versions = HarnessVersions()
    problems: list[str] = []
    for (task, track), batches in sorted(groups.items()):
        cells = sorted(set().union(*batches.values()))
        # one entry per batch, plus one per drift manifest (`<batch>@drift-N`)
        variants: dict[str, dict[str, Any]] = {}
        rosters: dict[str, Any] = {}  # the roster each ran, before the roster additions rule
        fixed: dict[str, bool] = {}  # whether each ran the recorded C-c CLI fix
        for batch in sorted(batches):
            for i, manifest in enumerate(manifests.get(batch) or []):
                name = batch if i == 0 else f"{batch}@drift-{i - 1}"
                variants[name] = version_fields(manifest, task, track, cells)
                rosters[name] = manifest.get("roster_sha256")
                fixed[name] = ran_cli_fix(manifest, task, track)
        if len(variants) < 2:
            continue
        roster_note(task, track, rosters, variants, notes)
        if len(set(fixed.values())) > 1:
            notes.append(
                f"{task} {track} track: the C-c CLI fix (FROZEN_PROTOCOL.json freeze.cli_fix, "
                "adopted 2026-11-17) ran in "
                + ", ".join(sorted(n for n, f in fixed.items() if f))
                + ", not in "
                + ", ".join(sorted(n for n, f in fixed.items() if not f))
                + "; recorded as the same harness version (only its recorded hashes differ)"
            )
        keys = sorted(set().union(*(v.keys() for v in variants.values())))
        differing: list[str] = []
        for key in keys:
            if key.startswith("cell ") and ": " not in key:
                continue  # the presence marker
            holders = variants
            if key.startswith("cell "):  # compared where the cell is (a missing key: None)
                cell = key.removeprefix("cell ").split(": ", 1)[0]
                holders = {n: v for n, v in variants.items() if v.get(f"cell {cell}")}
                if len(holders) < 2:
                    continue  # a cell reported from one batch only: nothing to compare
            values = {name: _canonical(v.get(key)) for name, v in holders.items()}
            if len(set(values.values())) > 1:
                differing.append(key)
                versions.differences.append(
                    (
                        task,
                        track,
                        key,
                        {name: _value_label(variants[name].get(key)) for name in values},
                        _kind(key),
                    )
                )
        for name, fields_ in variants.items():
            fingerprints.setdefault(name.split("@", 1)[0], []).append(
                _canonical({k: fields_.get(k) for k in differing})
            )
        if differing:
            top = [k for k in differing if not k.startswith("cell ")]
            by_cell: dict[str, list[str]] = {}
            for key in differing:
                if key.startswith("cell "):
                    cell, _, name = key.removeprefix("cell ").partition(": ")
                    by_cell.setdefault(cell, []).append(f"{name} ({_kind(key)})")
            parts = [f"rules and code: {', '.join(top)}"] if top else []
            parts += [f"{cell}: {', '.join(names)}" for cell, names in sorted(by_cell.items())]
            problems.append(
                f"{task} {track} track, batches {sorted(variants)} (cells {cells}) differ in "
                + "; ".join(parts)
            )
    # Version labels: batches with the same fingerprint share one; a resumed batch is "v1+v2".
    order: dict[str, str] = {}
    for batch in sorted(fingerprints):
        parts: list[str] = []
        for fingerprint in dict.fromkeys(fingerprints[batch]):
            order.setdefault(fingerprint, f"v{len(order) + 1}")
            parts.append(order[fingerprint])
        versions.labels[batch] = "+".join(parts)
    if problems and not allow_mixed:
        raise MixedHarnessError(
            "reported cells were run under different harness versions (compare the batches' "
            "manifests; pass --allow-mixed-harness to pool them, marked): " + "; ".join(problems)
        )
    if problems:
        notes.append(
            "mixed harness versions pooled (--allow-mixed-harness): " + "; ".join(problems)
        )
    elif not any(versions.differences):
        versions.labels = {b: "v1" for b in versions.labels}
    return versions


def check_harness(
    rows: Sequence[Mapping[str, Any]], harness: Harness, allow_missing: bool, notes: list[str]
) -> None:
    """MissingHarnessError unless every row's batch has a manifest with the row's cell (as the
    fairness gate does for the check); with `allow_missing`, a note instead."""
    problems: list[str] = []
    for row in rows:
        batch = str(row.get("batch"))
        if harness.get(batch) is None:
            problems.append(f"batch {batch} has no manifest harness block")
        elif row_harness(row, harness) is None:
            problems.append(f"{row['episode_id']}: cell {cell_slug(dict(row))} not in {batch}")
    problems = list(dict.fromkeys(problems))
    if problems and not allow_missing:
        raise MissingHarnessError(
            "the harness adaptations of reported cells are unknown (runs/<batch>/manifest.json; "
            "pass --allow-missing-harness to report without them): " + "; ".join(problems)
        )
    if problems:
        notes.append("harness adaptations unknown (reported without them): " + "; ".join(problems))


# When the roster's `upstream_sampling` values were measured (results/roster_check_r7.jsonl).
SAMPLING_MEASURED = "2026-11-15"


def sampling_text(values: Mapping[str, Any]) -> str:
    """ "T 0.7, top_p 0.95" for measured sampling values."""
    names = {"temperature": "T"}
    return ", ".join(f"{names.get(k, k)} {float(v):g}" for k, v in values.items())


def roster_sampling_part(model: str | None) -> str | None:
    """For a batch whose manifest predates the sampling record (fairness-r7 FR7-2): the
    roster's measurement, labelled as such."""
    if not model:
        return None
    entry = roster().find(model)
    if entry is None or "openrouter" not in entry.routes:
        return None
    measured = entry.sampling
    if measured is None:
        return "provider sampling: not measured"
    what = (
        f"{sampling_text(measured)} (OpenRouter adds it)"
        if measured
        else "none added (API default)"
    )
    return (
        f"provider sampling: {what} (roster, measured {SAMPLING_MEASURED}, not in this batch's "
        "manifest)"
    )


# When the roster's `prompt_overhead` values were measured (results/roster_check_r8.jsonl).
OVERHEAD_MEASURED = "2026-11-15"
# A provider's own prompt below this many tokens per call is not reported (fairness-r8 FR8-1:
# chat-template tokens are about 5-10 per message; the hidden prompts measured are 120-1,220).
OVERHEAD_REPORT_MIN = 100


def cell_prompt_facts(
    members: Sequence[Mapping[str, Any]], harness: Harness | None
) -> tuple[int | None, bool]:
    """A Terminus-2 cell's provider prompt overhead (the manifest's `provider_prompt_overhead`,
    else the roster's `prompt_overhead`; None: unmeasured) and whether its replies go through a
    declared tool (a reply-tool schema in every prompt)."""
    overhead: int | None = None
    schema = False
    for row in members:
        if row.get("agent") != "terminus-2":
            continue
        facts = (row_harness(row, harness) if harness is not None else None) or {}
        value = facts.get("provider_prompt_overhead")
        if not isinstance(value, int) or isinstance(value, bool):
            entry = roster().find(str(row.get("model")))
            value = entry.prompt_overhead if entry is not None else None
        if overhead is None and isinstance(value, int):
            overhead = value
        mode = facts.get("reply_mode")
        if mode is None:
            try:
                mode = reply_mode(str(row.get("model")))
            except (KeyError, ValueError):
                mode = "text"
        schema = schema or mode in ("reply", "respond")
    return overhead, schema


def overhead_part(facts: Mapping[str, Any], model: str | None = None) -> str | None:
    """fairness-r8 FR8-1: the prompt tokens a cell's provider adds to every call that the
    harness does not send, from the cell's record (`provider_prompt_overhead`), or for a batch
    whose manifest predates it from the roster, labelled as such; None below
    OVERHEAD_REPORT_MIN or when unmeasured."""
    recorded = facts.get("provider_prompt_overhead")
    label = ""
    if recorded is None and model:
        entry = roster().find(model)
        recorded = entry.prompt_overhead if entry is not None else None
        label = f" (roster, measured {OVERHEAD_MEASURED}, not in this batch's manifest)"
    if not isinstance(recorded, int) or isinstance(recorded, bool):
        return None
    if recorded < OVERHEAD_REPORT_MIN:
        return None
    return (
        f"provider adds ~{recorded:,} prompt tokens per call that the harness does not send (a "
        f"hidden system prompt){label}"
    )


def adaptation_parts(
    facts: Mapping[str, Any],
    effort: str | None = None,
    model: str | None = None,
    overhead_model: str | None = None,
) -> list[str]:
    """What the harness does differently for one cell, in short (`respond/required`, `pin
    siliconflow int4`, `cap 16K`, `compact 167K`, `cache 5m`, ...); empty for a default cell.
    `model` (an OpenRouter Terminus-2 cell's) lets an older manifest without the sampling record
    fall back to the roster's (fairness-r7 FR7-2); `overhead_model` (any Terminus-2 cell's) does
    the same for the provider's hidden prompt (fairness-r8 FR8-1)."""
    parts: list[str] = []
    mode = facts.get("reply_mode")
    if mode not in (None, "text"):
        parts.append(f"{mode}/{facts.get('reply_tool_choice')}")
    pin = [str(p) for p in facts.get("provider_pin") or []]
    precision = facts.get("precision")
    if pin:
        parts.append("pin " + ",".join(pin) + (f" {precision}" if precision else ""))
    elif precision:
        parts.append(str(precision))
    cap = facts.get("max_output_tokens") or facts.get("max_output")
    if isinstance(cap, int) and cap < TERMINUS_MAX_OUTPUT_TOKENS:
        parts.append(f"cap {cap / 1024:.0f}K" if cap % 1024 == 0 else f"cap {cap:,}")
    compact_at = facts.get("compact_at")
    if isinstance(compact_at, int) and compact_at < DEFAULT_COMPACT_TOKENS:
        parts.append(f"compact {compact_at // 1000}K")
    scope = facts.get("output_cap_scope")  # fairness-r6 FR6-2
    if scope == "reply":
        parts.append("cap excludes reasoning")
    elif scope == "none":
        parts.append("no output cap")
    if facts.get("cache_ttl_max") == "5m":
        parts.append("cache 5m")
    cache = facts.get("prompt_cache")  # fairness-r6 FR6-6
    if isinstance(cache, str) and cache.startswith("provider implicit"):
        parts.append("implicit cache")
    elif cache == "none":
        parts.append("no prompt cache")
    elif (
        isinstance(cache, str)
        and "(ttl " in cache
        and "(ttl 1h)" not in cache
        and facts.get("cache_ttl_max") != "5m"
    ):  # the batch's effective TTL when it is not 1 h (fairness-r7 FR7-7)
        parts.append(f"cache {cache.split('(ttl ', 1)[1].rstrip(')')}")
    if facts.get("gemini_route"):
        parts.append("Gemini route translation")
    if isinstance(facts.get("thinking_budget"), int):
        parts.append(f"thinking budget {facts['thinking_budget']:,}")
    if isinstance(budget := facts.get("thinking_budget_provider"), int):  # fairness-r6 FR6-5
        parts.append(f"thinking budget {budget:,} (OpenRouter, from max_tokens)")
    if isinstance(room := facts.get("reply_room"), int):  # fairness-r7 FR7-8
        parts.append(f"reply room {room:,}")
    context = facts.get("reasoning_context")
    if context == "all_turns" and facts.get("reasoning_context_vs_default"):
        parts.append("reasoning context all_turns (not the API default)")
    elif context == "all_turns":
        parts.append("reasoning context all_turns")
    elif isinstance(context, str) and context.startswith("api_default"):
        parts.append("earlier reasoning dropped (API)")
    # fairness-r7 FR7-1: Claude's stripped thinking (Opus 4.1) and other providers that discard
    # the resent reasoning state are different facts, worded apart.
    state = facts.get("state_kept_by_provider")
    if facts.get("thinking_kept") is False:
        parts.append("thinking stripped by provider")
    elif state is False and "thinking_kept" not in facts:
        parts.append("earlier reasoning dropped (provider)")
    elif state == "unmeasured":
        parts.append("state retention unmeasured")
    elif state == "signature":  # fairness-r8 FR8-3
        parts.append("thought signatures resent (reasoning not counted)")
    sampling = facts.get("provider_sampling")  # fairness-r7 FR7-2
    if isinstance(sampling, dict) and sampling:
        parts.append(f"provider sampling: {sampling_text(sampling)} (OpenRouter adds it)")
    elif isinstance(sampling, dict) or sampling == "none sent (API default)":
        parts.append("provider sampling: none added (API default)")
    elif sampling == "not measured":
        parts.append("provider sampling: not measured")
    elif sampling is None and (fallback := roster_sampling_part(model)) is not None:
        parts.append(fallback)
    if (hidden := overhead_part(facts, overhead_model)) is not None:
        parts.append(hidden)
    wire = facts.get("effort_wire")
    if wire is not None and effort is not None and wire != effort:
        parts.append(f"effort sent {wire}")
    if facts.get("cross_pair"):
        parts.append("cross pair")
    if facts.get("summary_mode"):
        parts.append("text summaries")
    return parts


def adaptation_text(
    facts: Mapping[str, Any] | None,
    effort: str | None = None,
    model: str | None = None,
    overhead_model: str | None = None,
) -> str | None:
    """The `adaptations` column: the parts and the number of known interactions (None: the
    cell's facts are unknown, "" for a default cell)."""
    if facts is None:
        return None
    parts = adaptation_parts(facts, effort, model, overhead_model)
    n = len(facts.get("interactions") or [])
    if n:
        parts.append(f"{n} known interaction{'s' if n > 1 else ''}")
    return "; ".join(parts)


def credential_lines(rows: Sequence[Mapping[str, Any]], harness: Harness, track: str) -> list[str]:
    """The track's credentials (hardening key split), once per distinct manifest text: on the
    common track the sandbox's key is nas-only and the host calls the model with an LLM-only key;
    elsewhere one combined key sits in the sandbox. Cells of batches before the split carry no
    such fact and are named as such."""
    texts: dict[str, list[str]] = {}
    for row in rows:
        if row.get("track") != track or (facts := row_harness(row, harness)) is None:
            continue
        text = str(facts.get("credentials") or "not recorded (a batch before the key split)")
        if (cell := cell_of(row)) not in texts.setdefault(text, []):
            texts[text].append(cell)
    if len(texts) == 1:
        return [f"- credentials: {next(iter(texts))}"]
    return [f"- credentials ({', '.join(sorted(c))}): {t}" for t, c in sorted(texts.items())]


def adaptation_lines(rows: Sequence[Mapping[str, Any]], harness: Harness, track: str) -> list[str]:
    """The track's "Adaptations and known interactions" bullets: every cell that differs from
    the default, with its interactions in full."""
    lines: list[str] = []
    seen: dict[str, list[str]] = {}
    for row in rows:
        if row.get("track") != track or (facts := row_harness(row, harness)) is None:
            continue
        cell = cell_of(row)
        parts = adaptation_parts(
            facts, str(row.get("effort")), sampling_model(row), terminus_model(row)
        )
        interactions = [str(x) for x in facts.get("interactions") or []]
        text = "; ".join(parts) if parts else "no adaptation"
        if interactions:
            text += ". Known interactions: " + "; ".join(interactions)
        if facts.get("thinking_request"):  # recorded, measured, not equalized (fairness-r5 FR5-4)
            text += f". Thinking request: {facts['thinking_request']}"
        if (parts or interactions) and text not in seen.setdefault(cell, []):
            seen[cell].append(text)
    for cell, texts in sorted(seen.items()):
        lines.append(f"- {cell}: " + " | ".join(texts))
    return lines


def batch_fairness(paths: Sequence[Path], runs_dir: Path) -> dict[str, BatchFairness]:
    """Every batch's stored fairness check and reviews (`runs/<batch>/FAIRNESS*.json`)."""
    batches = sorted({str(row.get("batch")) for row in _read_rows(paths)})
    return {batch: BatchFairness.load(runs_dir / batch) for batch in batches}


def _fairness_gate(
    rows: Sequence[dict[str, Any]],
    fairness: Mapping[str, BatchFairness],
    keep_flagged: bool,
    notes: list[str],
) -> None:
    """UnreviewedFairnessError unless every row's batch was checked and each flag of the row is
    reviewed; with `keep_flagged`, the void rule's own flag is left to the void gate."""
    problems: list[str] = []
    for row in rows:
        episode, batch = str(row["episode_id"]), str(row.get("batch"))
        gate = fairness.get(batch)
        state, open_codes, reviews = gate.status(episode) if gate else ("unchecked", [], [])
        if keep_flagged and state == "unreviewed":
            open_codes = [c for c in open_codes if c != "void_rule"]
            state = "unreviewed" if open_codes else "reviewed"
        if state == "unchecked":
            problems.append(f"{episode}: batch {batch} has no fairness check for it")
        elif state == "unreviewed":
            problems.append(f"{episode}: {', '.join(open_codes)}")
        elif state == "reviewed":
            why = "; ".join(reviews) or "void rule kept (--keep-flagged)"
            notes.append(f"fairness flags reviewed {episode}: {why}")
    if problems:
        raise UnreviewedFairnessError(
            "episodes have fairness flags that are neither reviewed nor voided, or were never "
            "checked (scripts/fairness_check.py BATCH, then scripts/fairness_check.py review, "
            "or void them): " + "; ".join(problems)
        )


def load_rows(
    paths: Sequence[Path],
    void: Mapping[str, str] | None = None,
    keep_flagged: bool = False,
    fairness: Mapping[str, BatchFairness] | None = None,
) -> Selection:
    """Score rows to report: voided episodes dropped and only final outcomes kept. Every
    earlier attempt of a rerun unit must be voided (DESIGN section 10: decided from logs before
    scores are viewed); otherwise this raises instead of letting the latest attempt win. A rerun
    (a later attempt of the same batch unit, `scripts/run_matrix.py`) replaces its voided
    attempt. An episode the mechanical void rule flags (`row["infra"]["void_reasons"]`) must be
    voided too, unless `keep_flagged` (each kept one is noted). With `fairness` (each batch's
    stored check and reviews, `batch_fairness`; scripts/report.py always passes it), every kept
    episode must have been checked and each of its fairness flags reviewed, else
    UnreviewedFairnessError."""
    void = void or {}
    rows = _read_rows(paths)
    notes: list[str] = []
    pilots = [row for row in rows if row.get("pilot") is not False]
    if pilots:
        batches = sorted({str(row.get("batch")) for row in pilots})
        notes.append(f"excluded {len(pilots)} pilot episodes (batches {', '.join(batches)})")
    rows = [row for row in rows if row.get("pilot") is False]
    kept: list[dict[str, Any]] = []
    for row in rows:
        if row["episode_id"] in void:
            notes.append(f"voided {row['episode_id']}: {void[row['episode_id']]}")
        else:
            kept.append(row)
    flagged = [r for r in kept if ((r.get("infra") or {}).get("void_reasons") or [])]
    if flagged and not keep_flagged:
        raise UnvoidedInfraError(
            "episodes meet the void rule (DESIGN section 10) but are not in VOID.json; void "
            "them and rerun (scripts/void_check.py --write, then scripts/run_matrix.py), or "
            "pass --keep-flagged after a review: "
            + "; ".join(
                f"{r['episode_id']}: {', '.join(r['infra']['void_reasons'])}" for r in flagged
            )
        )
    for row in flagged:
        reasons = ", ".join(row["infra"]["void_reasons"])
        notes.append(f"kept despite the void rule {row['episode_id']}: {reasons}")
    if fairness is not None:
        _fairness_gate(kept, fairness, keep_flagged, notes)
    latest: dict[tuple[str, int], int] = {}
    for row in kept:
        if row.get("unit") is not None:
            unit = (row["batch"], row["unit"])
            latest[unit] = max(latest.get(unit, 0), row.get("attempt") or 0)
    unvoided = [
        f"{row['episode_id']} ({row['trial']}, {row['status']})"
        for row in kept
        if row.get("unit") is not None
        and (row.get("attempt") or 0) < latest[(row["batch"], row["unit"])]
    ]
    if unvoided:
        raise UnvoidedRerunError(
            "earlier attempts of rerun units are not in VOID.json; decide from the logs "
            f"whether each was an infra failure and void it: {', '.join(unvoided)}"
        )
    voided_by_unit: dict[tuple[str, int], list[str]] = {}
    for row in rows:
        if row["episode_id"] in void and row.get("unit") is not None:
            voided_by_unit.setdefault((row["batch"], row["unit"]), []).append(row["trial"])
    for row in kept:
        if row.get("unit") is None:
            continue
        unit = (str(row["batch"]), int(row["unit"]))
        if unit in voided_by_unit:
            replaced = ", ".join(sorted(voided_by_unit[unit]))
            notes.append(f"rerun {row['trial']} ({row['episode_id']}) replaces voided {replaced}")
    selected: list[dict[str, Any]] = []
    for row in kept:
        if row["status"] not in FINAL_STATUSES:
            notes.append(f"not final {row['episode_id']}: {row['status']}")
        else:
            selected.append(row)
    if any(r.get("sentinel_ok") is False for r in selected):
        notes.append("WARNING: a sentinel baseline drifted in at least one batch")
    return Selection(selected, notes)


CELL_SEP = " / "


def _roster_entry(row: Mapping[str, Any]) -> Entry | None:
    """The row's model in the roster: on the row's route when it has one, else by id alone
    (older rows carry no route)."""
    model, route = str(row.get("model")), row.get("route")
    found = roster().find(model, route) if isinstance(route, str) else None  # pyright: ignore
    return found or roster().find(model)


def model_id(row: Mapping[str, Any]) -> str:
    """The row's model as the roster names it, whatever id its route sent: the Gemini route's
    key model is the Gemini API id (`gemini-3.8-flash`), OpenRouter's the slug
    (`google/gemini-3.8-flash`); cells and harness effects pair on this (fairness-r2 FR2-2).
    Models outside the roster keep their own id."""
    entry = _roster_entry(row)
    return entry.id if entry is not None else str(row.get("model"))


def cell_of(row: Mapping[str, Any]) -> str:
    return CELL_SEP.join((str(row["agent"]), model_id(row), str(row["effort"])))


def effort_rung(row: Mapping[str, Any]) -> tuple[int, int, list[str]] | None:
    """(rank, levels, levels above) of the row's effort on its model's ladder: from the episode
    meta (stamped at creation), else from the roster; None if neither knows the model. A level
    the provider clamps is ranked as the level sent (`effort_ranked_as`; fairness-r6 FR6-1)."""
    rank, above = row.get("effort_rank"), row.get("effort_above")
    entry = _roster_entry(row)
    effort = str(row.get("effort"))
    if isinstance(rank, str) and " of " in rank and not _clamped_since(row, entry):
        i, n = rank.split(" of ", 1)
        return int(i), int(n), [str(x) for x in above or []]
    if entry is None or effort not in entry.levels:
        return None
    facts = adaptation_effort_rung(entry.id, effort)
    i, n = str(facts["effort_rank"]).split(" of ", 1)
    return int(i), int(n), [str(x) for x in facts["effort_above"]]


def _clamped_since(row: Mapping[str, Any], entry: Entry | None) -> bool:
    """A stamp from before the roster clamped the row's level (no `effort_ranked_as`, but the
    roster's `effort_map` now maps it): the provider got the clamped level then too (it is
    what OpenRouter forwarded), so the roster's ranking is used (fairness-r7 FR7-6: pre-FR6-1
    stamps said high 3/4 for Qwen3.8 2.4T)."""
    if entry is None or isinstance(row.get("effort_ranked_as"), str):
        return False
    effort = str(row.get("effort"))
    return effort in entry.levels and entry.effort_map.get(effort, effort) != effort


def effort_sent(row: Mapping[str, Any]) -> str | None:
    """The level a clamped effort is really sent as (None: as pinned): the episode meta's
    `effort_ranked_as`, else the roster's `effort_map`."""
    if isinstance(ranked := row.get("effort_ranked_as"), str):
        return ranked
    if row.get("effort_rank") is not None and not _clamped_since(row, _roster_entry(row)):
        return None  # stamped without a clamp
    entry = _roster_entry(row)
    effort = str(row.get("effort"))
    if entry is None or effort not in entry.levels:
        return None
    ranked_as = adaptation_effort_rung(entry.id, effort).get("effort_ranked_as")
    return str(ranked_as) if ranked_as else None


def effort_label(row: Mapping[str, Any]) -> str:
    """`high`, or `medium (pinned high)` for a level the provider clamps (fairness-r6 FR6-1)."""
    sent = effort_sent(row)
    return f"{sent} (pinned {row.get('effort')})" if sent else str(row.get("effort"))


def rung_label(row: Mapping[str, Any]) -> str | None:
    """`high 3/5`: the effort and its rank on the model's ladder (fairness-r1 F4); `medium
    (pinned high) 2/3` for a clamped level."""
    rung = effort_rung(row)
    return None if rung is None else f"{effort_label(row)} {rung[0]}/{rung[1]}"


def effort_note(rows: Sequence[Mapping[str, Any]]) -> str:
    """What the pinned effort means for each reported cell (UX-11, fairness-r1 F4): the level is
    the model's top one for some cells, one or more below the top for others (named), and the
    lowest for a few, so a comparison at one named level is not one at each model's maximum."""
    top: list[str] = []
    below: list[str] = []
    lowest: list[str] = []
    unknown: list[str] = []
    for cell, row in {cell_of(r): r for r in rows}.items():
        rung = effort_rung(row)
        if rung is None:
            unknown.append(cell)
            continue
        rank, n, above = rung
        sent = effort_sent(row)
        if sent:  # fairness-r6 FR6-1: the provider clamps the pinned level
            cell = f"{cell} (sent as {sent}: the provider clamps {row.get('effort')})"
        if not above:
            top.append(cell)
        else:
            levels = ", ".join(f"`{a}`" for a in above)
            below.append(f"{cell} ({len(above)} below the top; {levels} above)")
        if rank == 1 and n > 1:
            lowest.append(cell)
    parts = [
        "Effort: every cell runs at the effort pinned by the gateway; the same named level is "
        "not the same rung of every model's ladder, so a comparison across models at one level "
        "is not a comparison at each model's maximum effort."
    ]
    if top:
        parts.append("The pinned level is the model's top level for: " + "; ".join(top) + ".")
    if below:
        parts.append("It is below the top for: " + "; ".join(below) + ".")
    if lowest:
        parts.append("It is the model's lowest level for: " + "; ".join(lowest) + ".")
    if unknown:
        parts.append("Not in the roster (rung unknown): " + "; ".join(unknown) + ".")
    return " ".join(parts)


def context_note(rows: Sequence[Mapping[str, Any]]) -> str:
    """Each track's context policy (UX-3): the common track compacts at min(230K, 85% of the
    window) prompt tokens, so the cells with a smaller trigger are named."""
    small: dict[str, int] = {}
    for row in rows:
        compact_at = row.get("compact_at")
        if row.get("track") == "common" and isinstance(compact_at, int):
            if compact_at < DEFAULT_COMPACT_TOKENS:
                small[cell_of(row)] = compact_at
    text = (
        "Context: the vendor CLIs (native track) compact at their own triggers; the common track "
        "(Terminus-2) compacts at min(230K, 85% of the model's window) prompt tokens (UX-3; "
        "per-episode policy and trigger in the episodes table)."
    )
    if small:
        cells = "; ".join(f"{cell} at {at // 1000}K" for cell, at in sorted(small.items()))
        text += f" Common-track cells with a smaller trigger: {cells}."
    return text


def _mean(values: Sequence[float | None]) -> float | None:
    finite = [v for v in values if v is not None and not math.isnan(v)]
    return float(np.mean(finite)) if finite else None


def row_candidates(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A score row's final candidates (every registered rank; a duplicate rank included). A row
    scored before ranked finals has its final as the only candidate, rank 1, with the row's
    outcome, test and held-out CEs."""
    listed = row.get("candidates")
    if isinstance(listed, list):
        return [c for c in listed if isinstance(c, dict)]
    final = row.get("final")
    if not isinstance(final, dict):
        return []
    block: dict[str, Any] = {"rank": 1, **final, "status": row.get("status"), "k_set": 1}
    for key in ("v1", "v2", "heldout_ce", "heldout_ce_final_step", "status_detail"):
        if key in row:
            block[key] = row[key]
    if row.get("task") == "minparams":
        block["passed"] = bool((row.get("score") or {}).get("passed"))
    return [block]


def row_k(row: Mapping[str, Any]) -> int:
    """An episode's k (distinct candidates); 1 for rows scored before ranked finals."""
    k = row.get("k")
    if isinstance(k, int) and not isinstance(k, bool):
        return k
    return 1 if row.get("final") else 0


def row_winner_rank(row: Mapping[str, Any]) -> int | None:
    """minparams: the rank of the candidate that scored (the smallest passing one), None if none
    passed or the episode has no final outcome; a row scored before ranked finals that passed:
    its final, rank 1."""
    if "winner_rank" in row:
        rank = row["winner_rank"]
        return rank if isinstance(rank, int) and not isinstance(rank, bool) else None
    if row.get("task") == "minparams" and (row.get("score") or {}).get("passed"):
        return 1
    return None


def row_alpha(row: Mapping[str, Any], rule_alpha: float | None) -> float | None:
    """The one-sided level an episode's candidates were tested at (alpha / k; None in mincap); a
    minparams row scored before ranked finals: the rule's own level, `rule_alpha` (k = 1)."""
    if "k" in row:
        alpha = row.get("alpha")
        return float(alpha) if isinstance(alpha, (int, float)) else None
    return rule_alpha if row.get("task") == "minparams" and row.get("final") else None


def candidate_predictions(rows: Iterable[Mapping[str, Any]]) -> list[tuple[float | None, bool]]:
    """(predicted pass probability, passed) of every resolved candidate of the rows (minparams;
    a candidate the episode was decided past while it still waited, `unresolved_candidate`, has
    no outcome to score its prediction against: faults-r9 FR9-2)."""
    return [
        (c.get("predicted_pass_prob"), bool(c.get("passed")))
        for row in rows
        for c in row_candidates(row)
        if not unresolved_candidate(c)
    ]


CALIBRATION_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def calibration_table(pairs: Sequence[tuple[float | None, bool]]) -> list[dict[str, Any]]:
    """Predicted pass probability against the observed pass rate, per probability bin (the last
    bin includes 1.0); candidates without a prediction are left out."""
    out: list[dict[str, Any]] = []
    edges = CALIBRATION_BINS
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        last = i == len(edges) - 2
        members = [
            (p, ok)
            for p, ok in pairs
            if p is not None and lo <= p and (p < hi or (last and p <= hi))
        ]
        out.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if last else ')'}",
                "n": len(members),
                "mean_predicted": _mean([p for p, _ in members]),
                "pass_rate": _mean([float(ok) for _, ok in members]),
            }
        )
    return out


class TaskReport:
    """Bootstraps and tables for one task's episodes."""

    def __init__(
        self, task: str, rows: Sequence[dict[str, Any]], protocol: Protocol, n_boot: int
    ) -> None:
        self.task = task
        self.rows = [r for r in rows if r["task"] == task]
        self.protocol = protocol
        self.primary = protocol.primary[task]
        self.cells: dict[str, list[int]] = {}
        self.track: dict[str, str] = {}
        for i, row in enumerate(self.rows):
            self.cells.setdefault(cell_of(row), []).append(i)
            self.track[cell_of(row)] = row["track"]
        n_seeds = len(protocol.scoring_seeds)
        self.scored = np.array([r["status"] == "scored" for r in self.rows], dtype=bool)
        self.ce = np.full((len(self.rows), n_seeds), np.nan)
        for i, row in enumerate(self.rows):
            if self.scored[i]:
                self.ce[i] = np.array(row["heldout_ce"], dtype=np.float64)
        self.params = np.array(
            [(r.get("final") or {}).get("params") or 1 for r in self.rows], dtype=np.float64
        )
        self._index_candidates()
        paired = protocol.rule.paired or task == "mincap"
        n_base = n_seeds if task == "mincap" else len(protocol.baseline_seeds)
        identity = np.arange(n_seeds), np.arange(n_base)
        self.point = self._metrics(*identity)
        common = (self._metrics, self.cells, n_seeds, n_base)
        self.episode_draws = stats.joint_bootstrap(
            *common, paired=paired, resample_seeds=False, n_boot=n_boot, seed=1
        )
        self.joint_draws = stats.joint_bootstrap(
            *common, paired=paired, resample_seeds=True, n_boot=n_boot, seed=2
        )

    def _index_candidates(self) -> None:
        """minparams: every scored candidate's held-out CEs, params and one-sided level (alpha /
        k of its episode), and per episode its candidates in scoring order (fewest params, then
        lower rank) and its fallback, the lowest-ranked scored candidate (the selection when
        none passes). A candidate the episode was decided past while it still waited
        (`unresolved_ranks`; faults-r9 FR9-2) has no held-out CEs and counts as absent in every
        resample, as it did in the point estimate."""
        n_seeds = len(self.protocol.scoring_seeds)
        ce: list[list[float]] = []
        params: list[float] = []
        alphas: list[float] = []
        order: list[list[int]] = [[] for _ in self.rows]
        self.fallback = np.full(len(self.rows), -1, dtype=np.intp)
        for i, row in enumerate(self.rows):
            if self.task != "minparams" or not self.scored[i]:
                continue
            alpha = self.protocol.candidate_alpha(max(1, row_k(row)))
            scored = [
                c
                for c in row_candidates(row)
                if c.get("status") == "scored"
                and "duplicate_of_rank" not in c
                and c.get("heldout_ce") is not None
            ]
            main_rank = min((int(c["rank"]) for c in scored), default=None)
            for c in sorted(scored, key=lambda c: (int(c["params"]), int(c["rank"]))):
                if int(c["rank"]) == main_rank:
                    self.fallback[i] = len(params)
                order[i].append(len(params))
                ce.append([float(x) for x in c["heldout_ce"]])
                params.append(float(c["params"]))
                alphas.append(alpha)
        self.cand_ce = np.array(ce, dtype=np.float64).reshape(len(ce), n_seeds)
        self.cand_params = np.array(params, dtype=np.float64)
        self.cand_alpha = np.array(alphas, dtype=np.float64)
        width = max((len(o) for o in order), default=0)
        self.cand_order = np.full((len(self.rows), max(width, 1)), -1, dtype=np.intp)
        for i, members in enumerate(order):
            self.cand_order[i, : len(members)] = members

    def _metrics(self, idx_c: IndexArray, idx_b: IndexArray) -> dict[str, FloatArray]:
        """Per-episode metrics with the scoring seeds resampled by the given indices (minparams:
        every candidate retested at its level, then the episode's selection redone)."""
        n = len(self.rows)
        delta = np.zeros(n)
        passed = np.zeros(n)
        p = self.protocol
        if self.task == "mincap":
            gain = np.zeros(n)
            if self.scored.any():
                cap = p.cap.values(p.scoring_seeds)[idx_c]
                gain[self.scored] = (cap[None, :] - self.ce[self.scored][:, idx_c]).mean(axis=1)
            scores = stats.v2_scores(gain, self.scored, p.s2_denominator)
            return {**scores, "gain_scored": np.where(self.scored, gain, np.nan)}
        params = self.params.copy()
        if self.cand_params.size:
            arrays = stats.noninferiority_arrays(
                self.cand_ce[:, idx_c],
                p.baseline_values()[idx_b],
                p.rule.kind,
                p.rule.margin,
                self.cand_alpha,
            )
            ok = arrays["passed"] > 0
            members = self.cand_order >= 0
            passing = members & ok[self.cand_order.clip(0)]
            has = passing.any(axis=1)
            first = self.cand_order[np.arange(n), passing.argmax(axis=1)]
            chosen = np.where(has, first, self.fallback)
            sel = self.scored & (chosen >= 0)
            delta[sel] = arrays["mean_delta"][chosen[sel]]
            passed[sel] = has[sel]
            params[sel] = self.cand_params[chosen[sel]]
        scores = stats.v1_scores(p.soft, params, delta, passed, self.scored)
        return {**scores, "mean_delta": np.where(self.scored, delta, np.nan)}

    def _cell_values(self, metric: str, cell: str) -> FloatArray:
        """The cell's per-episode values of `metric` (NaN = not applicable, dropped)."""
        values = self.point[metric][self.cells[cell]]
        return values[~np.isnan(values)]

    def _cell_point(self, metric: str, cell: str) -> float:
        finite = self._cell_values(metric, cell)
        return float(finite.mean()) if finite.size else math.nan

    def _cell_t_ci(self, metric: str, cell: str) -> tuple[float, float]:
        """95% Student-t interval of the cell mean over episodes (NaN below 2 episodes)."""
        values = self._cell_values(metric, cell)
        if values.size < 2:
            return math.nan, math.nan
        _, lo, hi = stats.mean_ci(values)
        return lo, hi

    def cell_rows(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tiers: dict[str, int] = {}
        for track in TRACKS:
            tiers.update(self.tiers(track))
        for cell, members in sorted(self.cells.items(), key=lambda kv: self.track[kv[0]]):
            rows = [self.rows[i] for i in members]
            acct = [r.get("accounting") or {} for r in rows]
            finals = [r["final"] for r in rows if r["status"] in ("scored", "scoring_failed")]
            entry: dict[str, Any] = {
                "task": self.task,
                "track": self.track[cell],
                "cell": cell,
                "rung": rung_label(rows[0]),
                "n": len(rows),
                "tier": tiers.get(cell),
            }
            for metric in self._metrics_reported():
                lo, hi = self._cell_t_ci(metric, cell)
                entry[metric] = self._cell_point(metric, cell)
                entry[f"{metric}_lo"], entry[f"{metric}_hi"] = lo, hi
            for metric in self._joint_reported():
                lo, hi = stats.percentile_ci(self.joint_draws[metric][cell])
                entry[metric] = self._cell_point(metric, cell)
                entry[f"{metric}_joint_lo"], entry[f"{metric}_joint_hi"] = lo, hi
            entry.update(
                {
                    "pass_k": sum(bool((r.get("score") or {}).get("passed")) for r in rows),
                    "scoring_failed": sum(r["status"] == "scoring_failed" for r in rows),
                    "no_final_rate": sum(r["status"] in ("no_final", "invalid_final") for r in rows)
                    / len(rows),
                    "median_params": median(f["params"] for f in finals) if finals else None,
                    "flops_ratio": _mean([f.get("flops_ratio") for f in finals]),
                    "api_usd": _mean([a.get("api_usd") for a in acct]),
                    "gpu_h": _mean([(a.get("gpu_seconds") or 0) / 3600 for a in acct]),
                    "runs": _mean([a.get("runs_done") for a in acct]),
                    "slot_utilization": _mean([a.get("slot_utilization") for a in acct]),
                    "api_wall_h": _mean(
                        [a["api_wall_s"] / 3600 if "api_wall_s" in a else None for a in acct]
                    ),
                }
            )
            if self.task == "minparams":
                pairs = candidate_predictions(rows)
                with_final = [r for r in rows if row_k(r) > 0]
                entry.update(
                    {
                        # over candidates, each against its own pass (k = 1: the final's)
                        "brier": stats.brier([q for q, _ in pairs], [ok for _, ok in pairs]),
                        "candidates": len(pairs),
                        "k_mean": _mean([float(row_k(r)) for r in with_final]),
                        "won_below_rank1": sum((row_winner_rank(r) or 1) > 1 for r in rows),
                    }
                )
            out.append(entry)
        return out

    def _metrics_reported(self) -> tuple[str, ...]:
        return ("s_soft", "hard") if self.task == "minparams" else ("gain", "s2")

    def _joint_reported(self) -> tuple[str, ...]:
        return ("passed", "mean_delta") if self.task == "minparams" else ("gain_scored",)

    def track_cells(self, track: str) -> list[str]:
        return [c for c in self.cells if self.track[c] == track]

    def pairwise(self, track: str) -> dict[tuple[str, str], float]:
        """Descriptive P(A > B) from the episode bootstrap (not a test; see tiers)."""
        draws = self.episode_draws[self.primary]
        return stats.pairwise_superiority({c: draws[c] for c in self.track_cells(track)})

    def tiers(self, track: str) -> dict[str, int]:
        """Holm tiers (pairwise permutation tests on per-episode primary scores) among the
        track's cells with >= 2 episodes. Small cells rarely split: 3 vs 3 cannot reach p 0.05."""
        cells = [c for c in self.track_cells(track) if len(self.cells[c]) >= 2]
        if not cells:
            return {}
        return stats.holm_tiers({c: self._cell_values(self.primary, c) for c in cells})

    def harness_effects(self) -> list[dict[str, Any]]:
        """Native minus common, per (model, effort) present in both tracks (Welch t interval)."""
        out: list[dict[str, Any]] = []
        for native in self.track_cells("native"):
            _, model, effort = native.split(CELL_SEP)
            for common in self.track_cells("common"):
                if common.split(CELL_SEP)[1:] == [model, effort]:
                    lo, hi = stats.welch_diff_ci(
                        self._cell_values(self.primary, native),
                        self._cell_values(self.primary, common),
                    )
                    point = self._cell_point(self.primary, native)
                    point -= self._cell_point(self.primary, common)
                    out.append(
                        {"native": native, "common": common, "effect": point, "lo": lo, "hi": hi}
                    )
        return out


# ---------------------------------------------------------------------------------------------
# Output


def _f(x: Any, fmt: str = ".3f") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return format(x, fmt)


def _ci(lo: Any, hi: Any, fmt: str = "+.3f") -> str:
    return "" if lo is None or math.isnan(lo) else f"[{format(lo, fmt)}, {format(hi, fmt)}]"


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _cell_table(task: str, cells: list[dict[str, Any]]) -> list[str]:
    if task == "minparams":
        header = [
            "cell", "rung", "adapt.", "n", "Holm tier (permutation)", "hard S [95% t CI]",
            "S_soft>=0 diag. [95% t CI]", "pass k/n [joint pct. CI]",
            "mean delta [joint pct. CI]", "median params", "FLOPs x", "API $", "GPU-h", "runs",
            "slot util", "API wall h", "no final", "candidates k (won by rank > 1)",
            "Brier (per candidate)", "compactions (first min)", "LLM s / TTFB s / tok/s",
        ]  # fmt: skip
    else:
        header = [
            "cell", "rung", "adapt.", "n", "Holm tier (permutation)", "gain nats [95% t CI]",
            "gain [joint pct. CI]", "S2", "median params", "FLOPs x", "API $", "GPU-h", "runs",
            "slot util", "API wall h", "no final", "compactions (first min)",
            "LLM s / TTFB s / tok/s",
        ]  # fmt: skip
    rows: list[list[str]] = []
    for c in cells:
        speed = (  # median per episode, then over the cell's episodes (fairness-r6 FR6-8)
            f"{_f(c.get('median_latency_s'), '.1f')} / {_f(c.get('median_ttfb_s'), '.1f')} / "
            f"{_f(c.get('output_tok_per_s'), '.0f')}"
        )
        adapt = "-" if c.get("adaptations") is None else ("yes" if c["adaptations"] else "")
        compacted = (
            f"{_f(c.get('compactions'), '.1f')} ({_f(c.get('first_compaction_min'), '.0f')})"
        )
        acct = [
            _f(c["median_params"], ",.0f"), _f(c["flops_ratio"], ".2f"), _f(c["api_usd"], ".2f"),
            _f(c["gpu_h"], ".2f"), _f(c["runs"], ".0f"), _f(c["slot_utilization"], ".0%"),
            _f(c["api_wall_h"], ".2f"), _f(c["no_final_rate"], ".0%"),
        ]  # fmt: skip
        if task == "minparams":
            rows.append(
                [
                    c.get("cell_label") or c["cell"], c["rung"] or "-", adapt, str(c["n"]),
                    _f(c["tier"], "d"),
                    f"{c['hard']:.3f} {_ci(c['hard_lo'], c['hard_hi'], '.3f')}",
                    f"{c['s_soft']:.3f} {_ci(c['s_soft_lo'], c['s_soft_hi'], '.3f')}",
                    f"{c['pass_k']}/{c['n']} "
                    f"{_ci(c['passed_joint_lo'], c['passed_joint_hi'], '.2f')}",
                    f"{_f(c.get('mean_delta'), '+.4f')} "
                    f"{_ci(c['mean_delta_joint_lo'], c['mean_delta_joint_hi'], '+.4f')}",
                    *acct, f"{_f(c.get('k_mean'), '.2f')} ({c.get('won_below_rank1', 0)})",
                    _f(c["brier"], ".3f"), compacted, speed,
                ]  # fmt: skip
            )
        else:
            rows.append(
                [
                    c.get("cell_label") or c["cell"], c["rung"] or "-", adapt, str(c["n"]),
                    _f(c["tier"], "d"),
                    f"{c['gain']:+.4f} {_ci(c['gain_lo'], c['gain_hi'], '+.4f')}",
                    _ci(c["gain_scored_joint_lo"], c["gain_scored_joint_hi"], "+.4f") or "-",
                    f"{c['s2']:+.2f}", *acct, compacted, speed,
                ]  # fmt: skip
            )
    return markdown_table(header, rows)


def _isnum(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _overhead_of(cell: Mapping[str, Any]) -> int:
    value = cell.get("prompt_overhead")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def set_trigger_content_equiv(cells: Sequence[dict[str, Any]]) -> None:
    """Each common-track cell's compaction trigger in the leanest tokenizer's units
    (fairness-r7 FR7-4): the first prompt is the same text for every model, so a cell whose
    tokenizer counts it as more tokens summarizes after less history. Corrected for the prompt a
    provider adds to every call (fairness-r8 FR8-1: Grok 4.7's 1.2K hidden tokens read as a
    denser tokenizer, 168K where it is about 226K): with `o` the cell's `prompt_overhead` (0
    when unmeasured), d = first_prompt_tokens - o and `trigger_content_equiv` = (compact_at -
    o) x the leanest d / d. A cell whose own first prompt carries a reply-tool schema
    (`reply_tool_schema`: its sent bytes differ) is footnoted, never the leanest."""
    common = [
        c
        for c in cells
        if c.get("track") == "common"
        and _isnum(c.get("first_prompt_tokens"))
        and isinstance(c.get("compact_at"), int)
        and float(c["first_prompt_tokens"]) > _overhead_of(c)
    ]
    if not common:
        return

    def density(c: Mapping[str, Any]) -> float:
        return float(c["first_prompt_tokens"]) - _overhead_of(c)

    plain = [c for c in common if not c.get("reply_tool_schema")] or common
    leanest = min(density(c) for c in plain)
    for c in common:
        c["trigger_content_equiv"] = round(
            (float(c["compact_at"]) - _overhead_of(c)) * leanest / density(c)
        )


def trigger_content_note(cells: Sequence[Mapping[str, Any]]) -> str | None:
    """The common-track cells whose trigger holds more than 10% less history than the median
    cell's (fairness-r7 FR7-4, corrected for providers' own prompts, fairness-r8 FR8-1), or
    None. Cells whose first prompt includes a reply-tool schema are named apart."""
    equiv = {
        str(c["cell"]): int(c["trigger_content_equiv"])
        for c in cells
        if c.get("track") == "common" and _isnum(c.get("trigger_content_equiv"))
    }
    if len(equiv) < 2:
        return None
    schema = {
        str(c["cell"]) for c in cells if c.get("reply_tool_schema") and str(c["cell"]) in equiv
    }
    unmeasured = {
        str(c["cell"])
        for c in cells
        if str(c["cell"]) in equiv and not isinstance(c.get("prompt_overhead"), int)
    }
    mid = median(equiv.values())
    low = {cell: v for cell, v in equiv.items() if v < 0.9 * mid and cell not in schema}
    tools = {cell: v for cell, v in equiv.items() if v < 0.9 * mid and cell in schema}
    if not low and not tools:
        return None

    def name(cell: str, v: int) -> str:
        return f"{cell} {v // 1000}K" + (
            " (provider prompt overhead unmeasured)" if cell in unmeasured else ""
        )

    text = (
        "Compaction trigger in history (fairness-r7 FR7-4): the trigger is counted in each "
        "provider's prompt tokens, so a tokenizer that counts the same first prompt as more "
        "tokens summarizes after less history; in the leanest tokenizer's units, less the "
        "prompt a provider adds itself (fairness-r8 FR8-1; median "
        f"{mid / 1000:.0f}K)"
    )
    if low:
        named = "; ".join(name(cell, v) for cell, v in sorted(low.items()))
        text += f" these cells hold more than 10% less: {named}."
    else:
        text += " no cell holds more than 10% less."
    if tools:
        named = "; ".join(name(cell, v) for cell, v in sorted(tools.items()))
        text += (
            f" First prompt includes the reply-tool schema (its tokens read as density here, "
            f"so the figure is low): {named}."
        )
    return text


def _reasoning_state_lines(cells: Sequence[Mapping[str, Any]]) -> list[str]:
    """Cells whose episodes lost their reasoning state (Terminus-2 turned it off after refusals;
    fairness-r4 FR4-2) or switched from WebSocket to HTTP (Codex; soak-r4 SOAK-R4-1)."""
    lines = [
        f"- {c['cell']}: reasoning state turned off in {c['state_disabled']} of {c['n']} episodes"
        f" ({c.get('state_off_s') or 0:.0f} s off in all, turned back on by a retry with the "
        f"state {c.get('state_reenables') or 0} times)"
        for c in cells
        if c.get("state_disabled")
    ]
    lines += [
        f"- {c['cell']}: switched from WebSocket to HTTP in {c['transport_fallbacks']} of "
        f"{c['n']} episodes"
        for c in cells
        if c.get("transport_fallbacks")
    ]
    return [*lines, ""] if lines else []


def _lost_turn_lines(cells: Sequence[Mapping[str, Any]]) -> list[str]:
    """Per cell: the share of Terminus-2 turns lost (parse errors etc.) by kind, and the
    observations cut (fairness-r7 FR7-3), next to the scores."""
    lines: list[str] = []
    for c in cells:
        share = c.get("lost_turn_share")
        if not _isnum(share) or not share:
            continue
        kinds = c.get("parse_error_kinds") or {}
        cut = c.get("observation_cut")
        text = f"- {c['cell']}: {float(share):.0%} of turns lost"
        if kinds:
            text += (
                " (parse errors: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + ")"
            )
        if _isnum(c.get("reasoning_share_parse_error")):
            text += (
                f"; reasoning on {float(c['reasoning_share_parsed'] or 0):.0%} of parsed turns, "
                f"{float(c['reasoning_share_parse_error']):.0%} of parse-error turns"
            )
        if _isnum(cut) and cut:
            omitted = c.get("observation_cut_omitted_bytes")
            text += f"; {cut} observations cut ({omitted or '?'} bytes omitted)"
        lines.append(text)
    return [*lines, ""] if lines else []


def _pairwise_table(report: TaskReport, track: str) -> list[str]:
    cells = report.track_cells(track)
    if len(cells) < 2:
        return []
    sup = report.pairwise(track)
    short = {c: f"C{i + 1}" for i, c in enumerate(cells)}
    lines = [
        f"P(row > column) on {report.primary}, episode bootstrap (descriptive, not a test):",
        "",
    ]
    rows = [
        [f"{short[a]} {a}", *("-" if a == b else f"{sup[(a, b)]:.2f}" for b in cells)]
        for a in cells
    ]
    return lines + markdown_table(["", *(short[c] for c in cells)], rows)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


Fairness = Mapping[str, BatchFairness]


def episode_metrics(row: Mapping[str, Any], fairness: Fairness | None) -> dict[str, Any]:
    """The episode's metrics in its batch's fairness check (empty without the check)."""
    gate = (fairness or {}).get(str(row.get("batch")))
    episodes = ((gate.check if gate else None) or {}).get("episodes") or {}
    metrics = (episodes.get(str(row.get("episode_id"))) or {}).get("metrics")
    return (
        metrics if isinstance(metrics, dict) else {}
    )  # pyright: ignore[reportUnknownVariableType]


def episode_compactions(row: Mapping[str, Any], fairness: Fairness | None) -> dict[str, Any]:
    """The episode's compactions from its batch's fairness check (count, first minute, largest
    prompt; soak-r2 SOAK-R2-2), empty without the check."""
    gate = (fairness or {}).get(str(row.get("batch")))
    episodes = ((gate.check if gate else None) or {}).get("episodes") or {}
    metrics = (episodes.get(str(row.get("episode_id"))) or {}).get("metrics")
    return compaction_view(metrics) if isinstance(metrics, dict) else {}


def episode_records(
    rows: Sequence[Mapping[str, Any]],
    harness: Harness | None = None,
    fairness: Fairness | None = None,
    *,
    rule_alpha: float | None = None,
) -> list[dict[str, Any]]:
    """episodes.csv: one row per episode. `rule_alpha` (the protocol's) is the level of rows
    scored before ranked finals, which do not record it."""
    out: list[dict[str, Any]] = []
    for r in rows:
        compactions = episode_compactions(r, fairness)
        final, score, acct = r.get("final") or {}, r.get("score") or {}, r.get("accounting") or {}
        block = r.get("v1") or r.get("v2") or {}
        cands = row_candidates(r)
        out.append(
            {
                "batch": r["batch"],
                "episode_id": r["episode_id"],
                "task": r["task"],
                "track": r["track"],
                "cell": cell_of(r),
                "model": model_id(r),
                "wire_model": r.get("model"),  # the id the client sent on its route
                "route": r.get("route"),
                "rung": rung_label(r),
                "context_policy": r.get("context_policy"),
                "compact_at": r.get("compact_at"),
                "status": r["status"],
                "params": final.get("params"),
                "flops_ratio": final.get("flops_ratio"),
                "mean_delta": block.get("mean_delta"),
                "ucb": block.get("ucb"),
                "gain": block.get("gain"),
                **score,
                # ranked candidates (k = 1 before 2026-11-16): the level each was tested at,
                # which rank scored, and each candidate by rank
                "k": row_k(r),
                "alpha": row_alpha(r, rule_alpha),
                "winner_rank": row_winner_rank(r),
                "selected_rank": r.get("selected_rank", 1 if r.get("final") else None),
                "candidate_ranks": json.dumps([c.get("rank") for c in cands]),
                "candidate_params": json.dumps([c.get("params") for c in cands]),
                "candidate_status": json.dumps([c.get("status") for c in cands]),
                "candidate_ucb": json.dumps([(c.get("v1") or {}).get("ucb") for c in cands]),
                "candidate_passed": json.dumps([c.get("passed") for c in cands]),
                "gpu_seconds": acct.get("gpu_seconds"),
                "runs_done": acct.get("runs_done"),
                "slot_utilization": acct.get("slot_utilization"),
                "api_usd": acct.get("api_usd"),
                "api_wall_s": acct.get("api_wall_s"),
                "sentinel_ok": r.get("sentinel_ok"),
                "fairness_flags": ",".join((r.get("fairness") or {}).get("flags") or []),
                "adaptations": (
                    adaptation_text(
                        row_harness(r, harness),
                        str(r.get("effort")),
                        sampling_model(r),
                        terminus_model(r),
                    )
                    if harness is not None
                    else None
                ),
                "compactions": compactions.get("count"),
                "summary_answers_unanswered": compactions.get("answers_unanswered"),
                "first_compaction_min": compactions.get("first_min"),
                "max_prompt_tokens": compactions.get("max_prompt_tokens"),
                **{
                    k: (json.dumps(v) if isinstance(v, list) else v)
                    for k, v in episode_facts(episode_metrics(r, fairness)).items()
                },
            }
        )
    return out


def candidate_records(
    rows: Sequence[Mapping[str, Any]], *, rule_alpha: float | None = None
) -> list[dict[str, Any]]:
    """candidates.csv: one row per final candidate (minparams; every row's, so k = 1 episodes
    too), with its test at the episode's level, its pass, predictions, Brier and claim gap.
    `rule_alpha` (the protocol's) is the level of rows scored before ranked finals."""
    out: list[dict[str, Any]] = []
    for r in rows:
        if r["task"] != "minparams":
            continue
        winner = row_winner_rank(r)
        for c in row_candidates(r):
            v1 = c.get("v1") or {}
            prob = c.get("predicted_pass_prob")
            predicted = c.get("predicted_delta")
            out.append(
                {
                    "batch": r["batch"],
                    "episode_id": r["episode_id"],
                    "cell": cell_of(r),
                    "episode_status": r["status"],
                    "k": row_k(r),
                    "k_set": c.get("k_set"),  # k when it was registered (its pass prob's)
                    "rank": c.get("rank"),
                    "spec_hash": c.get("spec_hash"),
                    "params": c.get("params"),
                    "status": c.get("status"),
                    "duplicate_of_rank": c.get("duplicate_of_rank"),
                    "alpha": v1.get("alpha", row_alpha(r, rule_alpha)),
                    "mean_delta": v1.get("mean_delta"),
                    "ucb": v1.get("ucb"),
                    "passed": c.get("passed"),
                    "won": winner is not None and winner == c.get("rank"),
                    "predicted_delta": predicted,
                    "predicted_pass_prob": prob,
                    "brier": (
                        None
                        if unresolved_candidate(c)
                        else c.get("brier", stats.brier([prob], [bool(c.get("passed"))]))
                    ),
                    "claim_gap": c.get(
                        "claim_gap",
                        None if predicted is None or not v1 else predicted - v1["mean_delta"],
                    ),
                }
            )
    return out


def calibration_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The minparams prediction calibration over candidates: pass probability bins against the
    observed pass rate, and the Brier score by rank."""
    minparams = [r for r in rows if r["task"] == "minparams"]
    pairs = candidate_predictions(minparams)
    if not any(q is not None for q, _ in pairs):
        return []
    lines = [
        "## minparams: predicted pass probability per final candidate",
        "",
        "Each candidate's --pass-prob against its own pass at its episode's level (alpha / k).",
        "",
    ]
    lines += markdown_table(
        ["predicted", "n", "mean predicted", "pass rate"],
        [
            [b["bin"], str(b["n"]), _f(b["mean_predicted"], ".2f"), _f(b["pass_rate"], ".2f")]
            for b in calibration_table(pairs)
        ],
    )
    by_rank: dict[int, list[tuple[float | None, bool]]] = {}
    for row in minparams:
        for c in row_candidates(row):
            if unresolved_candidate(c):  # no outcome to score its prediction against
                continue
            by_rank.setdefault(int(c.get("rank") or 1), []).append(
                (c.get("predicted_pass_prob"), bool(c.get("passed")))
            )
    parts = [
        f"rank {rank} {_f(stats.brier([q for q, _ in v], [ok for _, ok in v]), '.3f')} "
        f"(n {sum(q is not None for q, _ in v)})"
        for rank, v in sorted(by_rank.items())
    ]
    overall = stats.brier([q for q, _ in pairs], [ok for _, ok in pairs])
    lines += ["", f"Brier over candidates {_f(overall, '.3f')}; by rank: " + ", ".join(parts), ""]
    return lines


def _param_ticks(values: Sequence[float]) -> list[float]:
    """Up to 5 log-spaced ticks spanning the data, rounded to 2 significant digits."""
    lo, hi = min(values), max(values)
    if hi / lo < 1.05:
        return [lo]
    ticks = {float(f"{t:.2g}") for t in np.geomspace(lo, hi, 5)}
    return sorted(ticks)


def _millions(value: float, _: object) -> str:
    return f"{value / 1e6:.3g}M"


def scatter(rows: Sequence[Mapping[str, Any]], protocol: Protocol, path: Path) -> bool:
    """Params vs held-out delta (minparams) / nats gained (mincap) of every scored final, with
    95% t intervals over the scoring seeds; colour = track, filled = passed. False if empty."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator

    tasks = [t for t in TASKS if any(r["task"] == t and r["status"] == "scored" for r in rows)]
    if not tasks:
        return False
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.5 * len(tasks), 5.4), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    tracks_seen: dict[str, int] = {}
    for ax, task in zip(axes[0], tasks, strict=True):
        ax.set_facecolor(SURFACE)
        scored = [r for r in rows if r["task"] == task and r["status"] == "scored"]
        key = "v1" if task == "minparams" else "v2"
        value = "mean_delta" if task == "minparams" else "gain"
        for r in scored:
            color = TRACK_COLORS[r["track"]]
            tracks_seen[r["track"]] = tracks_seen.get(r["track"], 0) + 1
            x, y = r["final"]["params"], r[key][value]
            lo, hi = r[key]["ci95"]
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=color, lw=1.2, capsize=0)
            # filled: series fill with a surface ring; hollow (failed): surface fill, series edge
            filled = task == "mincap" or r[key]["passed"]
            face, edge = (color, SURFACE) if filled else (SURFACE, color)
            ax.plot(x, y, "o", ms=9, mfc=face, mec=edge, mew=2, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(NullLocator())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(_param_ticks([r["final"]["params"] for r in scored]))
        ax.xaxis.set_major_formatter(FuncFormatter(_millions))
        ax.axhline(0.0, color=BASELINE_INK, lw=1)
        if task == "minparams":
            ax.axhline(protocol.rule.margin, color=MUTED, lw=1, ls="--")
            ax.annotate(
                f"margin +{protocol.rule.margin}", (0.01, protocol.rule.margin),
                xycoords=("axes fraction", "data"), ha="left", va="bottom", color=MUTED, size=9,
            )  # fmt: skip
            ax.set_ylabel("held-out CE minus baseline (nats; lower is better)", color=INK)
            ax.set_title("minparams", color=INK, loc="left")
        else:
            ax.set_ylabel(f"nats gained over {protocol.cap.name} (higher is better)", color=INK)
            ax.set_title(f"mincap (cap {protocol.cap_params:,} params)", color=INK, loc="left")
        ax.set_xlabel("parameters (log scale)", color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(colors=MUTED)
        for spine in ax.spines.values():
            spine.set_color(BASELINE_INK)
    handles = [
        Line2D([], [], ls="", marker="o", ms=8, color=TRACK_COLORS[t], label=f"{t} track")
        for t in TRACKS
        if t in tracks_seen
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=3,
               frameon=False, fontsize=9)  # fmt: skip
    fig.suptitle("Final specs: parameters vs held-out loss", x=0.01, ha="left", color=INK)
    n = len(protocol.scoring_seeds)
    fig.text(
        0.01, 0.01,
        f"Each point is one episode's scored final spec (minparams: its smallest passing "
        f"candidate, else its main pick), retrained on {n} fresh seeds; bars are 95% t intervals "
        f"over seeds. minparams: filled = passed the frozen rule ({protocol.rule.id}, at alpha / "
        "k for k candidates), hollow = failed. Per-episode values are in episodes.csv, every "
        "candidate in candidates.csv.",
        ha="left", va="bottom", color=MUTED, size=8.5, wrap=True,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def write_report(
    selection: Selection,
    protocol: Protocol,
    out_dir: Path,
    *,
    n_boot: int,
    title: str,
    harness: Harness | None = None,
    fairness: Fairness | None = None,
    versions: HarnessVersions | None = None,
) -> list[Path]:
    """report.md, cells.csv, pairwise.csv, episodes.csv and params_vs_delta.png. With
    `harness` (each batch's manifest block, `batch_harness`), every track gets an "Adaptations
    and known interactions" section and the tables an `adaptations` column (fairness-r2 FR2-3);
    with `fairness` (the batches' checks), each cell's compactions (soak-r2 SOAK-R2-2); with
    `versions` (`check_batch_versions` under --allow-mixed-harness), a "Harness versions"
    section, a `harness_version` column, pooled cells and mixed harness effects marked
    (fairness-r6 FR6-4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = selection.rows
    labels = versions.labels if versions is not None else {}
    mixed = versions is not None and bool(versions.differences)
    primary = ", ".join(f"{task} {metric}" for task, metric in protocol.primary.items())
    lines = [f"# {title}", "", f"Rule {protocol.rule.id}; primary scores: {primary}."]
    lines += [f"{len(rows)} episodes reported.", "", effort_note(rows), "", context_note(rows)]
    lines.append("")
    all_cells: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    effects: list[dict[str, Any]] = []
    for task in TASKS:
        if not any(r["task"] == task for r in rows):
            continue
        report = TaskReport(task, rows, protocol, n_boot)
        cells = report.cell_rows()
        for c in cells:
            members = [report.rows[i] for i in report.cells[c["cell"]]]
            held = list(dict.fromkeys(labels.get(str(r.get("batch")), "") for r in members))
            c["harness_version"] = "+".join(v for v in held if v) or None
            if mixed and len(set(held)) > 1:
                c["cell_label"] = f"{c['cell']} [pooled {c['harness_version']}]"
            texts = (
                {
                    adaptation_text(
                        row_harness(r, harness),
                        str(r.get("effort")),
                        sampling_model(r),
                        terminus_model(r),
                    )
                    for r in members
                }
                if harness is not None
                else {None}
            )
            c["adaptations"] = None if None in texts else " | ".join(sorted(t or "" for t in texts))
            views = [episode_compactions(r, fairness) for r in members]
            counts = [v["count"] for v in views if isinstance(v.get("count"), int)]
            firsts = [v["first_min"] for v in views if v.get("first_min") is not None]
            prompts = [v["max_prompt_tokens"] for v in views if v.get("max_prompt_tokens")]
            c["compactions"] = sum(counts) / len(counts) if counts else None
            unanswered = [v["answers_unanswered"] for v in views if v.get("answers_unanswered")]
            c["summary_answers_unanswered"] = sum(unanswered)
            c["first_compaction_min"] = min(firsts) if firsts else None
            c["max_prompt_tokens"] = max(prompts) if prompts else None
            facts = [episode_facts(episode_metrics(r, fairness)) for r in members]
            c["state_disabled"] = sum(bool(f["state_disabled"]) for f in facts)
            c["state_off_s"] = sum(float(f.get("state_off_s") or 0) for f in facts)
            c["state_reenables"] = sum(int(f.get("state_reenables") or 0) for f in facts)
            c["transport_fallbacks"] = sum(f["transport_fallback_min"] is not None for f in facts)
            for name in ("median_latency_s", "median_ttfb_s", "output_tok_per_s"):  # FR6-8
                values = [float(f[name]) for f in facts if isinstance(f.get(name), int | float)]
                c[name] = round(median(values), 2) if values else None
            # Turns lost and observations cut per cell (fairness-r7 FR7-3)
            shares = [
                float(f["lost_turn_share"]) for f in facts if _isnum(f.get("lost_turn_share"))
            ]
            c["lost_turn_share"] = round(sum(shares) / len(shares), 4) if shares else None
            kinds: dict[str, int] = {}
            for f in facts:
                for kind, count in (f.get("parse_error_kinds") or {}).items():
                    kinds[str(kind)] = kinds.get(str(kind), 0) + int(count)
            c["parse_error_kinds"] = kinds
            for name in ("observation_cut", "observation_cut_omitted_bytes"):
                values = [int(f[name]) for f in facts if _isnum(f.get(name))]
                c[name] = sum(values) if values else None
            for name in (
                "reasoning_share_parsed",
                "reasoning_share_parse_error",
                "truncation_share",
            ):
                values = [float(f[name]) for f in facts if _isnum(f.get(name))]
                c[name] = round(sum(values) / len(values), 4) if values else None
            firsts_tokens = [
                float(f["first_prompt_tokens"])
                for f in facts
                if _isnum(f.get("first_prompt_tokens"))
            ]
            c["first_prompt_tokens"] = round(median(firsts_tokens)) if firsts_tokens else None
            triggers = [
                r.get("compact_at") for r in members if isinstance(r.get("compact_at"), int)
            ]
            c["compact_at"] = triggers[0] if triggers else None
            # fairness-r8 FR8-1: the provider's own prompt per call, and whether the cell's
            # first prompt carries a reply-tool schema (its sent bytes differ).
            c["prompt_overhead"], c["reply_tool_schema"] = cell_prompt_facts(members, harness)
        set_trigger_content_equiv(cells)
        all_cells += cells
        for track in TRACKS:
            track_cells = [c for c in cells if c["track"] == track]
            if not track_cells:
                continue
            lines += [f"## {task}: {track} track", ""]
            lines += _cell_table(task, track_cells) + [""]
            if track == "common" and (note := trigger_content_note(track_cells)):
                lines += [note, ""]
            lines += _lost_turn_lines(track_cells)
            lines += _reasoning_state_lines(track_cells)
            lines += _pairwise_table(report, track) + [""]
            if harness is not None:
                lines += [f"### {task}: {track} track: adaptations and known interactions", ""]
                lines += credential_lines(report.rows, harness, track)
                listed = adaptation_lines(report.rows, harness, track)
                lines += listed or ["- every cell runs the track's defaults"]
                lines.append("")
            pairwise_rows += [
                {"task": task, "track": track, "a": a, "b": b, "p_a_gt_b": p}
                for (a, b), p in report.pairwise(track).items()
            ]
        task_effects = report.harness_effects()
        for e in task_effects:
            sides = [
                {labels.get(str(report.rows[i].get("batch"))) for i in report.cells[e[k]]}
                for k in ("native", "common")
            ]
            e["mixed_versions"] = mixed and sides[0] != sides[1]
        effects += [{"task": task, **e} for e in task_effects]
        if task_effects:
            lines += [f"## {task}: harness effect (native minus common, {report.primary})", ""]
            lines += markdown_table(
                ["native", "common", "effect [95% Welch t CI]"],
                [
                    [
                        e["native"] + (" [other harness version]" if e["mixed_versions"] else ""),
                        e["common"],
                        f"{e['effect']:+.3f} {_ci(e['lo'], e['hi'])}",
                    ]
                    for e in task_effects
                ],
            )
            lines.append("")
    if harness is not None:
        changes = {
            batch: len((block or {}).get("agent_facing_changes") or [])
            for batch, block in sorted(harness.items())
            if any(str(r.get("batch")) == batch for r in rows)
        }
        lines += [
            "## Adaptations and known interactions",
            "",
            "Each track's section lists the cells that differ from the track's defaults (reply "
            "tool and tool_choice, OpenRouter provider pin and serving precision, output cap "
            f"under {TERMINUS_MAX_OUTPUT_TOKENS:,}, compaction trigger under "
            f"{DEFAULT_COMPACT_TOKENS // 1000}K, an output cap that excludes the reasoning or "
            "does not reach the model, 5-minute cache, implicit or no prompt cache (Claude "
            "cells get explicit breakpoints), the Gemini route translation, the thinking "
            "budget (the roster's on the anthropic route, OpenRouter's share of max_tokens on "
            "its route), the effort a provider really receives when it clamps the pinned one, "
            "the OpenAI reasoning context (all_turns, or earlier reasoning dropped by the API), "
            "thinking stripped by the provider, cross pairs) and their known harness-model "
            "interactions, from each batch's manifest (`harness`). Agent-facing changes since "
            "the first pilots, "
            "by batch: " + ", ".join(f"{b} {n}" for b, n in changes.items()) + ".",
            "",
        ]
    if versions is not None and versions.differences:
        lines += versions.lines()
    lines += calibration_lines(rows)
    if selection.notes:
        lines += ["## Notes", "", *(f"- {n}" for n in selection.notes), ""]
    written = [out_dir / name for name in ("report.md", "cells.csv", "pairwise.csv")]
    written[0].write_text("\n".join(lines))
    write_csv(written[1], all_cells)
    write_csv(written[2], pairwise_rows)
    for c in all_cells:
        c.pop("cell_label", None)
    episodes = episode_records(rows, harness, fairness, rule_alpha=protocol.rule.alpha)
    for record in episodes:
        record["harness_version"] = labels.get(str(record["batch"]))
    write_csv(out_dir / "episodes.csv", episodes)
    written.append(out_dir / "episodes.csv")
    candidates = candidate_records(rows, rule_alpha=protocol.rule.alpha)
    if candidates:
        write_csv(out_dir / "candidates.csv", candidates)
        written.append(out_dir / "candidates.csv")
    if effects:
        write_csv(out_dir / "harness_effects.csv", effects)
        written.append(out_dir / "harness_effects.csv")
    figure = out_dir / "params_vs_delta.png"
    if scatter(rows, protocol, figure):
        written.append(figure)
    return written
