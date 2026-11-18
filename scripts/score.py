"""Score a batch's closed episodes under the frozen protocol (DESIGN sections 2 and 8).

    uv run python scripts/score.py BATCH --admin modal [--gateway-logs DIR] [--episodes ID,...]
        [--admin-slots N] [--pilot] [--plan] [--confirm-slow] [--keep-admin-slots]
    uv run python scripts/score.py forget JOB_ID... --reason TEXT
    uv run python scripts/score.py charge JOB_ID... --reason TEXT

Resumable: rerun the same command after any interruption; scoring runs already stored (or
in flight on the broker) are reused, and a spec seen in any earlier batch or in calibration is
never retrained. A scoring run that fails for a reason not charged to the agent (anything but a
non-finite loss, out of memory or the 23.5-h backstop) is retried once automatically; an illegal
memory access (or misaligned address) that the retry reproduces is charged (round 9). Writes
<out>/<BATCH>.jsonl (one row per episode, with its fairness flags and their review state from
runs/<BATCH>/FAIRNESS.json; `--episodes` rows are merged into it),
<out>/<BATCH>.summary.json, the episode exports under <out>/<BATCH>/exports/ and the scoring run
store <out>/run_store/runs.jsonl (default out: results/scores).

Pilot batches (batch config `pilot = true`) are refused unless `--pilot` is given; their rows
and summary then go to <out>/pilots/ (never passed to scripts/report.py, which drops pilot rows
anyway), while their scoring runs share the run store, so a spec scored in a pilot is not
retrained later.

`forget` is an operator action, always logged in the run store: it drops stored scoring runs
(by broker job id) so the next scoring command resubmits them. Use it only for runs that the
outcome flags as provenance_mismatch or for a hand-reviewed scoring_error, never to rerun a
scored candidate because of a bad score. Calibration runs are forgotten with
`scripts/calibrate.py forget`.

Before anything is submitted the batch's scoring plan is printed (each distinct spec's
est_seconds, layer applications and seeds to go, their GPU-hours and $; round 9):
`--plan` prints it and exits, and a plan with a run estimated above 2 h or more than 400
GPU-hours to go needs `--confirm-slow` (logged in the run store). Slow specs run one seed first
(canary). The admin slots reserved with `--admin-slots` are set back to their previous value
when the command ends after waiting (`--keep-admin-slots` keeps them; with `--no-wait` they stay
reserved, since the submitted runs need them), so scoring cannot shrink the next batch's pool
(fairness-r9 FR9-1).

`charge` is the other operator action for a hand-reviewed scoring_error (round 9, security-r9
SEC-R9-2), always logged in the run store: it marks stored failed scoring runs (by broker job
id) as charged to the agent, so the candidate is scoring_failed (its reason in the detail)
instead of waiting for good. Only a failed run can be charged; use it when the review finds the
failure is the spec's own (for example a fault that reproduces on a dev copy).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from nasbench.scoring import timing
from nasbench.scoring.admin import admin_slots_ready, connect, restore_admin_slots
from nasbench.scoring.fairness import BatchFairness
from nasbench.scoring.protocol import Protocol, ProtocolError
from nasbench.scoring.runs import RunStore, charge_jobs, forget_jobs
from nasbench.scoring.score import (
    SLOW_BATCH_GPU_H,
    SLOW_RUN_S,
    PilotBatchError,
    Scorer,
    ScoringNotConfirmed,
    batch_episodes,
    check_batch_kind,
    merge_rows,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO / "results" / "calibration" / "FROZEN_PROTOCOL.json"
DEFAULT_OUT = REPO / "results" / "scores"
STORE = Path("run_store") / "runs.jsonl"  # a subdirectory, so <out>/*.jsonl are score rows only
NOT_FINAL = ("pending", "provenance_mismatch", "scoring_error")


def describe(row: dict[str, Any]) -> str:
    final = row.get("final") or {}
    score = row.get("score") or {}
    params = f"{final['params']:>11,}" if final.get("params") else f"{'-':>11s}"
    if row["task"] == "minparams" and "v1" in row:
        v1 = row["v1"]
        verdict = "PASS" if v1["passed"] else "fail"
        result = f"delta {v1['mean_delta']:+.4f} UCB {v1['ucb']:+.4f} {verdict}"
        result += f" hard {score['hard']:.3f} S_soft {score['s_soft']:.3f}"
        if (row.get("k") or 1) > 1:  # ranked candidates: the selected one's line, and which
            won = row.get("winner_rank")
            result += f" | k {row['k']} alpha {row['alpha']:.4f} "
            result += f"won by rank {won}" if won else f"none passed (rank {row['selected_rank']})"
    elif "v2" in row:
        result = f"gain {row['v2']['gain']:+.4f} S2 {score['s2']:+.3f}"
    else:
        result = row.get("status_detail") or ""
    if row.get("unresolved_ranks"):  # decided past candidates that could not change it
        result += f" | ranks {row['unresolved_ranks']} still waiting (cannot change the outcome)"
    who = f"{row['agent']!s:12s} {row['model']:28s}"
    return f"{row['episode_id']}  {who} {row['status']:14s} {params}  {result}"


def cmd_forget(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="score.py forget", description="drop stored scoring runs so they are resubmitted"
    )
    parser.add_argument("job_ids", nargs="+", help="broker job ids (a-...) of stored runs")
    parser.add_argument("--reason", required=True, help="why (kept in the run store)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    store = RunStore(args.out / STORE)
    try:
        records = forget_jobs(store, args.job_ids, args.reason)
    except (KeyError, ValueError) as exc:
        print(f"{exc} (calibration runs: scripts/calibrate.py forget)", file=sys.stderr)
        return 2
    for record in records:
        print(f"forgot {record.job_id} {record.key} ({record.status} {record.error or ''})")
    print(f"logged in {store.path}; the next scoring command resubmits {len(records)} runs")
    return 0


def plan_lines(plan: dict[str, Any]) -> list[str]:
    """The scoring plan, one line per distinct spec, then the total."""
    lines = ["scoring plan (runs to go x est_seconds, each capped at 24 h; $ at H100 list):"]
    for spec in plan["specs"]:
        apps = spec["applications"]
        flags = " SLOW" if spec["slow"] else ""
        flags += " canary first" if spec["canary"] else ""
        name = str(spec["name"])[:24]
        lines.append(
            f"  {spec['spec_hash'][:12]} {name:24s} est {spec['est_seconds']:>11,.0f} s"
            f"  applications {apps if apps is not None else '?':>7}  runs {spec['runs_to_go']:>2}"
            f"  {spec['gpu_h']:>9,.1f} GPU-h  ${spec['usd']:>10,.0f}{flags}"
        )
    lines.append(
        f"  total {plan['runs_to_go']} runs, {plan['gpu_h']:,.1f} GPU-h, ${plan['usd']:,.0f}; "
        f"slowest run est {plan['slowest_run_s']:,.0f} s"
    )
    return lines


def cmd_charge(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="score.py charge",
        description="charge stored failed scoring runs to the agent after review (logged)",
    )
    parser.add_argument("job_ids", nargs="+", help="broker job ids (a-...) of stored failed runs")
    parser.add_argument("--reason", required=True, help="the review's finding (kept in the store)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    store = RunStore(args.out / STORE)
    try:
        records = charge_jobs(store, args.job_ids, args.reason)
    except (KeyError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    for record in records:
        print(f"charged {record.job_id} {record.key} ({record.status} {record.error or ''})")
    print(f"logged in {store.path}; rerun the scoring command to update the rows")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["forget"]:
        return cmd_forget(argv[1:])
    if argv[:1] == ["charge"]:
        return cmd_charge(argv[1:])
    parser = argparse.ArgumentParser(description="nasbench post hoc scoring")
    parser.add_argument("batch")
    parser.add_argument("--admin", required=True, help="'modal' or the devserver URL")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--episodes", help="comma-separated episode ids (default: all closed)")
    parser.add_argument("--gateway-logs", type=Path, help="directory of <episode>.jsonl logs")
    parser.add_argument(
        "--runs-dir", type=Path, default=REPO / "runs", help="<batch>/FAIRNESS.json (fairness)"
    )
    parser.add_argument("--admin-slots", type=int, help="reserve this many GPUs for admin jobs")
    parser.add_argument("--no-wait", action="store_true", help="submit scoring runs and return")
    parser.add_argument(
        "--pilot", action="store_true", help="score a pilot batch (rows go to <out>/pilots)"
    )
    parser.add_argument("--plan", action="store_true", help="print the scoring plan and exit")
    parser.add_argument(
        "--confirm-slow",
        action="store_true",
        help=f"score although a run is estimated above {SLOW_RUN_S / 3600:.0f} h or the plan "
        f"above {SLOW_BATCH_GPU_H:.0f} GPU-h (logged in the run store)",
    )
    parser.add_argument(
        "--keep-admin-slots",
        action="store_true",
        help="leave the reserved admin slots in place at the end (default: set them back)",
    )
    args = parser.parse_args(argv)

    try:
        protocol = Protocol.load(args.protocol)
    except ProtocolError as exc:
        print(exc, file=sys.stderr)
        return 2
    problems = timing.differences(protocol.est_seconds_coefficients)
    if problems:  # checked again by Scorer; here before any GPU slots are reserved
        print(
            "spec.py's est_seconds coefficients differ from the protocol (STAT-2):", file=sys.stderr
        )
        print("\n".join(problems), file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    admin = connect(args.admin)
    try:
        check_batch_kind(batch_episodes(admin, args.batch), args.batch, args.pilot)
    except PilotBatchError as exc:
        print(exc, file=sys.stderr)
        return 2
    previous_slots = int(admin.call("status", {})["admin_slots"])
    if not args.plan and not admin_slots_ready(admin, args.admin_slots) and not args.no_wait:
        return 2
    store = RunStore(args.out / STORE, fallbacks=[RunStore(Path(protocol.calibration_runs))])
    scorer = Scorer(admin, protocol, store)
    rows_dir = args.out / "pilots" if args.pilot else args.out
    rows_dir.mkdir(parents=True, exist_ok=True)

    def confirm(plan: dict[str, Any]) -> bool:
        print("\n".join(plan_lines(plan)))
        if args.plan:
            return False
        if plan["needs_confirmation"] and not args.confirm_slow:
            print(
                f"a run is estimated above {SLOW_RUN_S / 3600:.0f} h or the plan above "
                f"{SLOW_BATCH_GPU_H:.0f} GPU-h: rerun with --confirm-slow to score it",
                file=sys.stderr,
            )
            return False
        if plan["needs_confirmation"]:
            store.note("confirm_slow", {"batch": args.batch, "plan": plan})
        return True

    release = args.admin_slots is not None and not args.keep_admin_slots and not args.no_wait
    try:
        rows, summary = scorer.score_batch(
            args.batch,
            episode_ids=args.episodes.split(",") if args.episodes else None,
            gateway_logs=args.gateway_logs,
            exports_dir=rows_dir / args.batch / "exports",
            wait=not args.no_wait,
            pilot=args.pilot,
            fairness=BatchFairness.load(args.runs_dir / args.batch),
            batch_dir=args.runs_dir / args.batch,
            confirm=confirm,
        )
    except PilotBatchError as exc:
        print(exc, file=sys.stderr)
        return 2
    except ScoringNotConfirmed:
        return 0 if args.plan else 2
    finally:
        if release and not args.plan:
            restore_admin_slots(admin, previous_slots)
    target = rows_dir / f"{args.batch}.jsonl"
    merged = merge_rows(target, rows) if args.episodes else rows
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in merged))
    tmp.replace(target)
    (rows_dir / f"{args.batch}.summary.json").write_text(json.dumps(summary, indent=1))

    for row in rows:
        print(describe(row))
    sentinel = summary["sentinel"]
    if sentinel["drift"] is not None:
        state = "ok" if sentinel["ok"] else "DRIFT: re-run the baseline set before trusting scores"
        drift = f"{sentinel['drift']:+.4f} nats on seeds {sentinel['seeds']}"
        print(f"sentinel baseline drift {drift}: {state}")
    fairness = summary["fairness"]
    if not fairness["checked"]:
        print(f"no fairness check for {args.batch}: run scripts/fairness_check.py {args.batch}")
    elif fairness["unreviewed"]:
        print(f"fairness flags to review or void before report.py: {fairness['unreviewed']}")
    pending = [r["episode_id"] for r in rows if r["status"] in NOT_FINAL]
    print(f"wrote {target} ({len(merged)} episodes, {len(pending)} not final: {pending})")
    return 0 if not pending and sentinel["ok"] is not False else 3


if __name__ == "__main__":
    sys.exit(main())
