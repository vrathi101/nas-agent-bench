"""Apply DESIGN section 10's void rule to a batch's closed episodes, before scoring.

    uv run python scripts/void_check.py BATCH --admin modal [--write]
        [--runs-dir runs] [--gateway-logs DIR]
    uv run python scripts/void_check.py BATCH --local [--write] [--runs-dir runs]

For every closed episode of the batch (broker admin `list` / `export`) it prints the time lost to
failed calls by fault (provider, harness; the gateway summary in the export, or the episode's
gateway log when one is at hand), the egress proxy's outages and the calls cut before the
gateway's log (from the trial's `egress/` files), broker and gateway downtime, starved slots,
the close reason and the void reasons (`nasbench.scoring.void`). `--local` reads everything
from `runs/<BATCH>/` instead (the exports, gateway logs and egress files run_matrix and
`scripts/fairness_check.py --collect` keep in `episodes/` and `trials/`), with no broker: use it
to re-decide a batch under the current rule. With --write, episodes with reasons are added to
`runs/<BATCH>/VOID.json` (existing entries are kept, nothing is removed). Then rerun the batch's
`scripts/run_matrix.py` command: it reruns each voided unit once as a new attempt, and
`scripts/report.py` uses the rerun. Stalls the logs cannot show (for example an agent shell that
ignored C-c) still need a human look at the trajectories; add those to VOID.json by hand with
the reason.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from nasbench.scoring.admin import connect
from nasbench.scoring.fairness_data import load_batch
from nasbench.scoring.score import batch_episodes
from nasbench.scoring.void import infra_summary, load_void, trial_infra_inputs, void_path

REPO = Path(__file__).resolve().parents[1]


def gateway_records(directory: Path | None, episode_id: str) -> list[dict[str, Any]] | None:
    if directory is None or not (path := directory / f"{episode_id}.jsonl").exists():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def describe(episode_id: str, trial: str, infra: dict[str, Any]) -> str:
    lost = infra["lost"] or {}
    provider, harness = lost.get("provider_error_seconds"), lost.get("harness_error_seconds")
    if not lost:
        lost_text = "lost ?"
    else:
        lost_text = f"lost {provider:.0f}+{harness:.0f} s"
        extra = float(lost.get("egress_outage_seconds") or 0.0) + float(
            lost.get("proxy_unlogged_seconds") or 0.0
        )
        if extra:
            lost_text += f" (+{extra:.0f} s egress/cut; total {lost['total_lost_seconds']:.0f} s)"
        if host := float(lost.get("host_stall_seconds") or 0.0):  # faults-r7 FR7-1
            lost_text += f" (+{host:.0f} s host stalled; total {lost['total_lost_seconds']:.0f} s)"
    verdict = "VOID: " + "; ".join(infra["void_reasons"]) if infra["void_reasons"] else "ok"
    return (
        f"{episode_id}  {trial:<32} {lost_text} (limit {infra['lost_limit_s']:.0f} s)  "
        f"broker down {infra['broker_downtime_s'] or 0:.0f} s  "
        f"gateway down {infra['gateway_downtime_s'] or 0:.0f} s "
        f"({infra['gateway_restarts']} restarts)  "
        f"starved {infra['starved_slot_fraction'] or 0:.1%}  close {infra['close_reason']}  "
        f"{verdict}"
    )


def local_summaries(batch_dir: Path) -> list[tuple[str, str, dict[str, Any]]]:
    """(episode id, trial, infra summary) of every closed episode kept in the batch directory."""
    out: list[tuple[str, str, dict[str, Any]]] = []
    for inputs in load_batch(batch_dir):
        export = inputs.export
        if export is None or not (export.get("episode") or {}).get("closed_utc"):
            continue
        infra = infra_summary(
            export,
            inputs.records,
            egress_events=inputs.egress_events,
            proxy_requests=inputs.proxy_requests,
            terminus_events=inputs.terminus_events,
            segments=inputs.segments,
            host_stalls=inputs.host_stalls,
        )
        out.append((inputs.episode_id, inputs.trial, infra))
    return out


def admin_summaries(
    target: str, batch: str, batch_dir: Path, logs: Path | None
) -> list[tuple[str, str, dict[str, Any]]]:
    """The same from the broker's exports (and the batch directory's egress files, if any)."""
    admin = connect(target)
    out: list[tuple[str, str, dict[str, Any]]] = []
    for view in batch_episodes(admin, batch):
        if not view.get("closed_utc"):
            continue
        episode_id = str(view["episode_id"])
        trial = str((view.get("meta") or {}).get("trial") or "")
        export = admin.call("export", {"episode_id": episode_id})
        infra = infra_summary(
            export, gateway_records(logs, episode_id), **trial_infra_inputs(batch_dir, trial)
        )
        out.append((episode_id, trial, infra))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DESIGN section 10's void rule for a batch")
    parser.add_argument("batch")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--admin", help="'modal' or the devserver URL")
    source.add_argument("--local", action="store_true", help="read runs/<BATCH>/ only (no broker)")
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    parser.add_argument(
        "--gateway-logs", type=Path, help="<episode>.jsonl logs, to recompute lost time"
    )
    parser.add_argument("--write", action="store_true", help="add flagged episodes to VOID.json")
    args = parser.parse_args(argv)

    batch_dir = args.runs_dir / args.batch
    if args.local:
        summaries = local_summaries(batch_dir)
    else:
        summaries = admin_summaries(args.admin, args.batch, batch_dir, args.gateway_logs)
    if not summaries:
        print(f"no closed episodes in batch {args.batch}", file=sys.stderr)
        return 1
    path = void_path(args.runs_dir, args.batch)
    void = load_void(path)
    added: dict[str, str] = {}
    for episode_id, trial, infra in summaries:
        print(
            describe(episode_id, trial, infra) + ("  (in VOID.json)" if episode_id in void else "")
        )
        if infra["void_reasons"] and episode_id not in void:
            added[episode_id] = f"infra ({trial}): " + "; ".join(infra["void_reasons"])
    if added and args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**void, **added}, indent=1) + "\n")
        print(f"added {len(added)} episodes to {path}; rerun the batch's run_matrix command")
    elif added:
        print(f"{len(added)} episodes meet the void rule; --write adds them to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
