"""Fairness and health check of a batch's episodes (notes/fairness_checker.md).

    uv run python scripts/fairness_check.py BATCH --collect --admin modal
    uv run python scripts/fairness_check.py BATCH [--data DIR ...] [--thresholds FILE]
    uv run python scripts/fairness_check.py review BATCH TARGET --flags CODE[,CODE] --note TEXT
    uv run python scripts/fairness_check.py status BATCH

`scripts/run_matrix.py` runs the check at the end of every batch; this script reruns it (after a
rerun of voided units, with other thresholds, or offline). `--collect` first copies each
episode's broker export and gateway log into `runs/<BATCH>/episodes/` (missing ones only;
`--refresh` refetches); without it the check reads them from there and from `--data`
directories with the same file names (`<trial>.export.json`, `<trial>.gateway.jsonl`). The check
is written to `runs/<BATCH>/FAIRNESS.json` (flags and metrics per episode) and `FAIRNESS.md`,
and summarized in `manifest.json` (`fairness`). Thresholds: `nasbench.scoring.fairness.
Thresholds`; `--thresholds FILE` overrides some from a TOML `[thresholds]` table.

A flagged episode counts in `scripts/report.py` only once it is reviewed or voided. `review`
records a review in `runs/<BATCH>/FAIRNESS_REVIEW.json`: TARGET is an episode id or a whole cell
(`cell:<agent>/<route>/<model>/<effort>`), `--flags` the codes it covers (`*` for all; a code
like `outlier` covers every `outlier:<metric>`), and `--note` says why they do not bias the
comparison (or that the episode is voided instead: then add it to VOID.json, not here).
`status` prints each episode's review state. Exit codes: 0 no unreviewed flag, 3 unreviewed
flags, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from nasbench.scoring.fairness import (
    FAIRNESS_FILE,
    REVIEW_FILE,
    BatchFairness,
    Thresholds,
    load_review,
    summary_lines,
)
from nasbench.scoring.fairness_data import (
    ExportFn,
    LogFn,
    check_and_store,
    directory_log_reader,
    modal_log_reader,
)
from nasbench.scoring.void import load_void, void_path

REPO = Path(__file__).resolve().parents[1]


def print_status(batch_dir: Path) -> int:
    """Each episode's review state; 3 if any flagged episode is neither reviewed nor voided."""
    fairness = BatchFairness.load(batch_dir)
    if fairness.check is None:
        print(f"no {FAIRNESS_FILE} in {batch_dir}: run the check first", file=sys.stderr)
        return 2
    void = load_void(void_path(batch_dir.parent, batch_dir.name))
    open_count = 0
    episodes = fairness.check["episodes"]
    for episode_id, check in sorted(episodes.items(), key=lambda kv: str(kv[1].get("trial"))):
        state, open_codes, notes = fairness.status(episode_id)
        if episode_id in void:
            state = "voided"
        elif state == "unreviewed":
            open_count += 1
        detail = ", ".join(open_codes) if state == "unreviewed" else "; ".join(notes)
        print(f"{episode_id}  {check.get('trial')!s:34s} {state:10s} {detail}")
    print(f"{open_count} flagged episodes are neither reviewed nor voided")
    return 3 if open_count else 0


def cmd_review(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="fairness_check.py review")
    parser.add_argument("batch")
    parser.add_argument("target", help="episode id, or cell:<agent>/<route>/<model>/<effort>")
    parser.add_argument("--flags", required=True, help="comma-separated flag codes, or *")
    parser.add_argument("--note", required=True, help="why the flags do not bias the comparison")
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    args = parser.parse_args(argv)
    batch_dir = args.runs_dir / args.batch
    check = BatchFairness.load(batch_dir).check
    if check is None:
        print(f"no {FAIRNESS_FILE} in {batch_dir}: run the check first", file=sys.stderr)
        return 2
    target = str(args.target)
    episodes = check["episodes"]
    cells = {f"cell:{c['cell'].get('agent')}/{c['cell'].get('route')}/{c['cell'].get('model')}/"
             f"{c['cell'].get('effort')}" for c in episodes.values()}  # fmt: skip
    if target not in episodes and target not in cells:
        print(f"{target} is neither an episode nor a cell of {args.batch}", file=sys.stderr)
        return 2
    flags = [f.strip() for f in str(args.flags).split(",") if f.strip()]
    if not flags or not str(args.note).strip():
        print("a review needs flag codes and a note", file=sys.stderr)
        return 2
    path = batch_dir / REVIEW_FILE
    review = load_review(path)
    review[target] = {
        "flags": flags,
        "note": str(args.note).strip(),
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(review, indent=1) + "\n")
    print(f"recorded the review of {target} in {path}")
    return print_status(batch_dir)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["review"]:
        return cmd_review(argv[1:])
    if argv[:1] == ["status"]:
        parser = argparse.ArgumentParser(prog="fairness_check.py status")
        parser.add_argument("batch")
        parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
        args = parser.parse_args(argv[1:])
        return print_status(args.runs_dir / args.batch)
    parser = argparse.ArgumentParser(description="per-batch fairness and health check")
    parser.add_argument("batch")
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    parser.add_argument("--collect", action="store_true", help="fetch exports and gateway logs")
    parser.add_argument("--admin", default="modal", help="'modal' or the devserver URL")
    parser.add_argument(
        "--gateway-logs", type=Path, help="local <episode>.jsonl logs (devserver), for --collect"
    )
    parser.add_argument("--refresh", action="store_true", help="refetch collected files")
    parser.add_argument(
        "--data", type=Path, action="append", default=[], help="more <trial>.* data directories"
    )
    parser.add_argument("--thresholds", type=Path, help="TOML file with a [thresholds] table")
    args = parser.parse_args(argv)

    batch_dir = args.runs_dir / args.batch
    if not (batch_dir / "trials").exists():
        print(f"{batch_dir} has no trials", file=sys.stderr)
        return 2
    try:
        thresholds = Thresholds.from_toml(args.thresholds) if args.thresholds else Thresholds()
    except (OSError, ValueError) as exc:
        print(f"thresholds: {exc}", file=sys.stderr)
        return 2
    export_of: ExportFn | None = None
    log_of: LogFn | None = None
    if args.collect:
        from nasbench.scoring.admin import connect

        admin = connect(args.admin)

        def export_episode(episode_id: str) -> dict[str, object]:
            return admin.call("export", {"episode_id": episode_id})

        export_of = export_episode
        if args.gateway_logs is not None:
            log_of = directory_log_reader(args.gateway_logs)
        elif args.admin == "modal":
            log_of = modal_log_reader()
        else:
            print("--collect from a devserver needs --gateway-logs", file=sys.stderr)
            return 2
    check = check_and_store(
        batch_dir,
        export_of=export_of,
        log_of=log_of,
        extra_data=args.data,
        thresholds=thresholds,
        refresh=args.refresh,
    )
    for line in summary_lines(check):
        print(line)
    print(f"wrote {batch_dir / FAIRNESS_FILE} and FAIRNESS.md; review: scripts/fairness_check.py "
          f"review {args.batch} ...")  # fmt: skip
    return print_status(batch_dir)


if __name__ == "__main__":
    sys.exit(main())
