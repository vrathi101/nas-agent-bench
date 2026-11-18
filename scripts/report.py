"""Pre-registered report: markdown + CSV tables and the params-vs-delta scatter (DESIGN 10).

    uv run python scripts/report.py results/scores/BATCH.jsonl [...] --out results/reports/NAME
        [--void VOID.json ...] [--runs-dir runs] [--keep-flagged] [--n-boot 4000]

VOID.json maps episode ids to the reason they were voided (infra failures decided from logs
before scores are viewed, DESIGN section 10; `scripts/void_check.py` proposes them). By default
every batch's `runs/<batch>/VOID.json` is read (plus any `--void` files). Every earlier attempt
of a rerun unit must be voided, and the rerun (`scripts/run_matrix.py` reruns voided units as
new attempts) is what the report uses; an episode the mechanical void rule flags must be voided
or explicitly kept with --keep-flagged (the report stops otherwise). Every reported episode
must have been through its batch's fairness check (`runs/<batch>/FAIRNESS.json`, written by
run_matrix or scripts/fairness_check.py) with each flag reviewed (`FAIRNESS_REVIEW.json`) or
the episode voided; the report stops otherwise (notes/fairness_checker.md). An episode in several
score files must have the same row in each. Pilot episodes are dropped (with a note) even if
passed: score.py --pilot writes them to results/scores/pilots/ anyway. Every reported cell's
harness adaptations and known interactions come from its batch's manifest (`harness`); the
report stops on a batch without a manifest or a cell missing from it unless
--allow-missing-harness (noted). Cells of one task and track are pooled and compared only within
one harness version (fairness-r6 FR6-4, DESIGN 10): the report stops when the reported batches
(or a batch resumed with --allow-drift: its manifest.drift-*.json) differ in the track's rule
fields, the frozen code and render hashes, or a reported cell's facts, naming the track, the
batches, the keys and the cells; --allow-mixed-harness pools them, with a "Harness versions"
section, a `harness_version` column (episodes.csv, cells.csv) and pooled cells marked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nasbench.scoring.protocol import Protocol
from nasbench.scoring.report import (
    batch_fairness,
    batch_harness,
    batch_manifests,
    batch_voids,
    check_batch_versions,
    check_harness,
    load_rows,
    write_report,
)
from nasbench.scoring.void import load_void

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO / "results" / "calibration" / "FROZEN_PROTOCOL.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="nasbench report tables")
    parser.add_argument("scores", nargs="+", type=Path, help="results/scores/<batch>.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "--void", type=Path, action="append", default=[], help="JSON {episode_id: reason}"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=REPO / "runs", help="<batch>/VOID.json, FAIRNESS*.json"
    )
    parser.add_argument(
        "--keep-flagged", action="store_true", help="report episodes the void rule flags"
    )
    parser.add_argument(
        "--allow-missing-harness",
        action="store_true",
        help="report cells whose batch manifest (harness adaptations) is missing, with a note",
    )
    parser.add_argument(
        "--allow-mixed-harness",
        action="store_true",
        help="pool cells run under different harness versions, marked (fairness-r6 FR6-4)",
    )
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--title", default="nas-agent-bench results")
    args = parser.parse_args(argv)

    try:
        void = batch_voids(args.scores, args.runs_dir)
        for path in args.void:
            void |= load_void(path)
        fairness = batch_fairness(args.scores, args.runs_dir)
        selection = load_rows(args.scores, void, keep_flagged=args.keep_flagged, fairness=fairness)
        harness = batch_harness(args.scores, args.runs_dir)
        check_harness(selection.rows, harness, args.allow_missing_harness, selection.notes)
        versions = check_batch_versions(
            selection.rows,
            batch_manifests(args.scores, args.runs_dir),
            args.allow_mixed_harness,
            selection.notes,
        )
    except ValueError as exc:  # unvoided reruns or flags, unreviewed fairness flags, bad rows
        print(exc, file=sys.stderr)
        return 1
    if not selection.rows:
        print("no final episode rows to report", file=sys.stderr)
        return 1
    protocol = Protocol.load(args.protocol)
    paths = write_report(
        selection,
        protocol,
        args.out,
        n_boot=args.n_boot,
        title=args.title,
        harness=harness,
        fairness=fairness,
        versions=versions,
    )
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
