"""Calibration (DESIGN section 7): run the plan through the broker's admin API, analyse, freeze.

    uv run python scripts/calibrate.py plan
    uv run python scripts/calibrate.py run --admin modal [--admin-slots 4] [--items KEY,...]
    uv run python scripts/calibrate.py analyze [--json]
    uv run python scripts/calibrate.py est-refit [--write]
    uv run python scripts/calibrate.py analyze --freeze --approved-by NAME --admin modal \
        --est-seconds refit|current [--rule paired_t20|welch20v50] [--cap plain_d192|plain_d128] \
        [--k1 3] [--rerun-sd 0.0026]
    uv run python scripts/calibrate.py forget JOB_ID... --reason TEXT

`run` is resumable: rerun the same command after any interruption; finished runs are skipped and
the broker's in-flight calibration jobs (tag cal:*) are adopted, never resubmitted; other admin
jobs (e.g. modal-verify-*) are ignored. Results go to <out>/runs.jsonl (default
results/calibration). `run` stops at once if the broker reserves no admin slots (pass
--admin-slots N). Dry run: start the broker devserver
(`uv run python -m nasbench.broker.devserver --speed 2000 --admin-slots 4 --reference-seeds 0`)
and pass `--admin http://127.0.0.1:8790 --out /tmp/nasbench-calibration`.

Freezing pins the est_seconds coefficients (STAT-2) and TASK.md's numbers (`agent_text`, from
which run_matrix renders every scored batch; STAT-6). `--est-seconds refit` pins the timing
refit and refuses unless spec.py already holds it: run `est-refit --write` first (rewrites the
EST_* lines of nasbench/task/spec.py, rounded to 3 significant digits; their values are masked
from task_code_hash, so calibration runs stay valid), then `scripts/gen_spec_docs.py`, commit,
redeploy (the broker validates with spec.py), and freeze. `--est-seconds current` keeps spec.py's
provisional coefficients. `--rerun-sd` is TASK.md's rerun noise (no calibration item measures it,
STAT-11; default: the trainer audit's best-dev value).

`forget` is an operator action, always logged in runs.jsonl (whose sha256 the protocol freezes):
it drops stored runs (by broker job id) so the next `run` resubmits their keys. Use it for
reference runs that failed for infrastructure or hardware reasons, never to redo a run because
of its value.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nasbench.scoring.admin import admin_slots_ready, connect, restore_admin_slots
from nasbench.scoring.calibration import (
    DEFAULT_RERUN_SD,
    DEFAULT_SENTINEL_DRIFT,
    DEFAULT_SENTINEL_SEEDS,
    Calibration,
    FreezeError,
    freeze,
    publish_references,
    run_calibration,
)
from nasbench.scoring.calibration_analysis import analyze, format_analysis
from nasbench.scoring.plan import CAPS, ITEMS, PLAN, Plan
from nasbench.scoring.runs import RunStore, forget_jobs
from nasbench.scoring.timing import SPEC_PATH, differences, pinned_now, rounded, spec_text

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "results" / "calibration"
USD_PER_GPU_SECOND = 0.00125  # H100 + 8 CPU + 32 GiB on Modal, measured in notes/repro.md


def cmd_plan(plan: Plan) -> int:
    print(f"{'item':20s} step {'spec':16s} {'runs':>4s} {'held-out':8s} {'est GPU-h':>9s}")
    for item in PLAN:
        hours = plan.est_seconds([item]) / 3600
        cond = " (only if the V2 cap moves to d128)" if item.conditional else ""
        heldout = "yes" if item.eval_heldout else "no"
        print(
            f"{item.key:20s} {item.step:4d} {item.spec:16s} {len(item.seeds):4d} {heldout:8s} "
            f"{hours:9.2f}{cond}"
        )
    seconds = plan.est_seconds(i for i in PLAN if not i.conditional)
    print(
        f"total (unconditional): {seconds / 3600:.1f} GPU-h, about "
        f"${seconds * USD_PER_GPU_SECOND:.0f} at ${USD_PER_GPU_SECOND}/s (cold starts excluded)"
    )
    return 0


def newer_references(args: argparse.Namespace) -> bool:
    """True once the frozen protocol names reference sets newer than the calibration runs
    (`references.source`, written by the post-e2e rerun, scripts/references.py): `run` must then
    not republish the calibration sets over them."""
    protocol = args.out / "FROZEN_PROTOCOL.json"
    if not protocol.exists():
        return False
    return "source" in json.loads(protocol.read_text()).get("references", {})


def cmd_run(args: argparse.Namespace, plan: Plan, store: RunStore) -> int:
    only = set(args.items.split(",")) if args.items else None
    unknown = (only or set()) - set(ITEMS)
    if unknown:
        print(f"unknown items: {sorted(unknown)}; see `calibrate.py plan`", file=sys.stderr)
        return 2
    admin = connect(args.admin)
    previous_slots = int(admin.call("status", {})["admin_slots"])
    if not admin_slots_ready(admin, args.admin_slots) and not args.no_wait:
        return 2
    # Set the reservation back when done, unless asked not to (fairness-r9 FR9-1).
    release = args.admin_slots is not None and not args.keep_admin_slots and not args.no_wait
    try:
        run_calibration(
            admin, store, plan, only=only, wait=not args.no_wait, publish=not newer_references(args)
        )
    finally:
        if release:
            restore_admin_slots(admin, previous_slots)
    if not args.no_wait:
        print(format_analysis(analyze(Calibration(store, plan))))
    return 0


def cmd_analyze(args: argparse.Namespace, plan: Plan, store: RunStore) -> int:
    cal = Calibration(store, plan)
    analysis = analyze(cal)
    (args.out / "analysis.json").write_text(json.dumps(analysis, indent=1))
    print(json.dumps(analysis, indent=1) if args.json else format_analysis(analysis))
    if not args.freeze:
        return 0
    target = args.out / "FROZEN_PROTOCOL.json"
    if target.exists():
        print(f"{target} exists; the protocol is frozen (delete it to re-freeze)", file=sys.stderr)
        return 1
    if not args.approved_by or not args.admin or not args.est_seconds:
        print("--freeze needs --approved-by, --admin and --est-seconds", file=sys.stderr)
        return 2
    try:
        document = freeze(
            cal,
            analysis,
            approved_by=args.approved_by,
            rule_id=args.rule,
            cap=args.cap,
            k1=args.k1,
            accept_task_hashes=tuple(args.accept_task_hash),
            sentinel_seeds=DEFAULT_SENTINEL_SEEDS,
            sentinel_max_drift=DEFAULT_SENTINEL_DRIFT,
            est_seconds=args.est_seconds,
            rerun_sd=args.rerun_sd,
        )
    except FreezeError as exc:
        print(f"cannot freeze: {exc}", file=sys.stderr)
        return 1
    publish_references(connect(args.admin), cal, document["v2"]["cap"]["name"])
    target.write_text(json.dumps(document, indent=1))
    rule, cap = document["rule"]["id"], document["v2"]["cap"]["name"]
    print(f"froze {target}: rule {rule}, V2 cap {cap}, k1 {document['soft_score']['k1']}")
    return 0


def cmd_est_refit(args: argparse.Namespace, plan: Plan, store: RunStore) -> int:
    """Print the rounded est_seconds refit; with --write, put it into spec.py (STAT-2)."""
    timing = analyze(Calibration(store, plan)).get("timing")
    if timing is None:
        print("no refit yet: fewer than 4 specs have finished full-length runs", file=sys.stderr)
        return 1
    pinned = {**pinned_now(), **rounded(timing["fitted"])}
    for name, value in pinned.items():
        print(f"{name} = {value!r}")
    print(
        f"max |error| {timing['max_rel_err_current']:.1%} with spec.py's current coefficients, "
        f"{timing['max_rel_err_refit']:.1%} refit"
    )
    problems = differences(pinned)
    if not problems:
        print("spec.py already holds these")
        return 0
    if not args.write:
        print("spec.py differs (pass --write to apply):\n" + "\n".join(problems))
        return 0
    SPEC_PATH.write_text(spec_text(pinned, SPEC_PATH.read_text()))
    print(
        f"wrote {SPEC_PATH}. Next: uv run python scripts/gen_spec_docs.py; commit; redeploy "
        "(scripts/deploy.py); then freeze with --est-seconds refit"
    )
    return 0


def cmd_forget(args: argparse.Namespace, store: RunStore) -> int:
    try:
        records = forget_jobs(store, args.job_ids, args.reason)
    except (KeyError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    for record in records:
        print(f"forgot {record.job_id} {record.key} ({record.status} {record.error or ''})")
    print(f"logged in {store.path}; the next `run` resubmits {len(records)} runs")
    if (args.out / "FROZEN_PROTOCOL.json").exists():
        print("note: the protocol is frozen; its calibration_runs sha256 no longer matches")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="nasbench calibration (DESIGN section 7)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="results directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="list the plan with GPU-hour estimates")
    run = sub.add_parser("run", help="submit missing runs, collect them, publish references")
    run.add_argument("--admin", required=True, help="'modal' or the devserver URL")
    run.add_argument("--items", help="comma-separated plan items (default: all)")
    run.add_argument("--admin-slots", type=int, help="reserve this many GPUs for admin jobs")
    run.add_argument("--no-wait", action="store_true", help="submit and return")
    run.add_argument(
        "--keep-admin-slots",
        action="store_true",
        help="leave the reserved admin slots in place at the end (default: set them back)",
    )
    ana = sub.add_parser("analyze", help="print the analysis; --freeze writes the protocol")
    ana.add_argument("--json", action="store_true")
    ana.add_argument("--freeze", action="store_true")
    ana.add_argument("--approved-by")
    ana.add_argument("--admin", help="'modal' or the devserver URL (to publish the cap refs)")
    ana.add_argument("--rule", choices=("paired_t20", "welch20v50"))
    ana.add_argument("--cap", choices=CAPS)
    ana.add_argument("--k1", type=float, default=3.0)
    ana.add_argument("--accept-task-hash", action="append", default=[])
    ana.add_argument(
        "--est-seconds",
        choices=("refit", "current"),
        help="pin the timing refit (spec.py must hold it: est-refit --write) or spec.py's current",
    )
    ana.add_argument("--rerun-sd", type=float, default=DEFAULT_RERUN_SD, help="TASK.md rerun_sd")
    refit = sub.add_parser("est-refit", help="the est_seconds refit; --write puts it in spec.py")
    refit.add_argument("--write", action="store_true")
    forget = sub.add_parser("forget", help="drop stored runs so `run` resubmits them (logged)")
    forget.add_argument("job_ids", nargs="+", help="broker job ids (a-...) of stored runs")
    forget.add_argument("--reason", required=True, help="why (kept in runs.jsonl)")
    args = parser.parse_args(argv)

    plan = Plan()
    if args.command == "plan":
        return cmd_plan(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    store = RunStore(args.out / "runs.jsonl")
    if args.command == "run":
        return cmd_run(args, plan, store)
    if args.command == "forget":
        return cmd_forget(args, store)
    if args.command == "est-refit":
        return cmd_est_refit(args, plan, store)
    return cmd_analyze(args, plan, store)


if __name__ == "__main__":
    sys.exit(main())
