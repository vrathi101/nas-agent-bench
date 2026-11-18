"""Rerun the agent-visible reference runs with the current trainer, compare, publish.

The reference runs agents see (`nas baseline`, the paired `d_ref` and the reference-mean delta)
were trained during calibration (task code bd32a7494e88), before every job recorded its full
training statistics. This script reruns the same sets with the current trainer, so that the
references carry them too (`nas metrics ref-...`: step statistics, per-conversation dev losses,
peak memory, parameters by module): the baseline on seeds 0-49 (both tasks' baseline set) and
plain_d192 on seeds 0-9 (mincap's primary set). No held-out evaluation.

    uv run python scripts/references.py run --admin-slots 4 --release  # resumable
    uv run python scripts/references.py compare                                   # offline
    uv run python scripts/references.py publish                        # set_references

`run` stores each finished run in results/calibration/references_v2_runs.jsonl (admin tag
`sentinel:refs-v2`, so a restart adopts its own running jobs and never the calibration runs).
`compare` writes results/calibration/references_v2_compare.json: per set, the old and new mean
and sd of best dev CE, the difference with its standard error, and per-seed differences.
`publish` archives the published calibration sets to results/calibration/references_v1.json
(exactly the payloads calibrate.py published) and then publishes the new runs with
`set_references`; it refuses unless every run is done and `compare` is current.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nasbench.scoring.admin import AdminClient, admin_slots_ready, connect
from nasbench.scoring.plan import (
    AGENT_REFERENCE_SEEDS,
    BASELINE_REFERENCE_SETS,
    CAP_REFERENCE_SEEDS,
    calibration_specs,
)
from nasbench.scoring.runs import RunKey, RunRecord, RunRequest, RunStore, ensure_runs
from nasbench.scoring.runs import strip_heldout as strip_heldout_fields
from nasbench.task import spec as S

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "results" / "calibration"
CALIBRATION_RUNS = CALIBRATION / "runs.jsonl"
STORE = CALIBRATION / "references_v2_runs.jsonl"
COMPARE = CALIBRATION / "references_v2_compare.json"
ARCHIVE = CALIBRATION / "references_v1.json"
TAG = "sentinel:refs-v2"


@dataclass(frozen=True)
class RefSet:
    """One reference spec, its seeds, the calibration item that trained the old runs, and the
    (task, set name) pairs it is published as."""

    name: str
    seeds: tuple[int, ...]
    old_tag: str
    published_as: tuple[tuple[str, str], ...]


SETS = (
    RefSet("baseline", AGENT_REFERENCE_SEEDS, "cal:baseline_refs", BASELINE_REFERENCE_SETS),
    RefSet("plain_d192", CAP_REFERENCE_SEEDS, "cal:plain_d192_refs", (("mincap", "plain_d192"),)),
)


def spec_of(ref: RefSet) -> dict[str, Any]:
    return calibration_specs()[ref.name]


def spec_hash(spec: Mapping[str, Any]) -> str:
    return str(S.validate(dict(spec))["spec_hash"])


def key_of(ref: RefSet, seed: int) -> RunKey:
    return RunKey(spec_hash(spec_of(ref)), seed, eval_heldout=False, replica=TAG)


def requests(sets: Sequence[RefSet]) -> list[RunRequest]:
    return [RunRequest(key_of(ref, s), spec_of(ref), TAG) for ref in sets for s in ref.seeds]


def old_runs(ref: RefSet, path: Path | None = None) -> dict[int, RunRecord]:
    """The calibration runs of a set (latest record per seed), done only."""
    out: dict[int, RunRecord] = {}
    for line in (path or CALIBRATION_RUNS).read_text().splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        if data.get("tag") != ref.old_tag or "key" not in data:
            continue
        record = RunRecord.from_json(data)
        if record.ok and record.key.replica == "":
            out[record.key.seed] = record
    return out


def new_runs(ref: RefSet, store: RunStore) -> dict[int, RunRecord]:
    out: dict[int, RunRecord] = {}
    for seed in ref.seeds:
        record = store.get(key_of(ref, seed))
        if record is not None:
            out[seed] = record
    return out


def _summary(values: Sequence[float]) -> dict[str, Any]:
    n = len(values)
    return {
        "n": n,
        "mean": statistics.fmean(values) if n else None,
        "sd": statistics.stdev(values) if n > 1 else None,
    }


def compare_set(old: Mapping[int, RunRecord], new: Mapping[int, RunRecord]) -> dict[str, Any]:
    """Old vs new best dev CE (and best step) of one reference set."""
    seeds = sorted(set(old) & {s for s, r in new.items() if r.ok})
    old_dev = [float(old[s].value("best_dev_ce") or 0.0) for s in seeds]
    new_dev = [float(new[s].value("best_dev_ce") or 0.0) for s in seeds]
    o, n = _summary(old_dev), _summary(new_dev)
    out: dict[str, Any] = {
        "seeds": seeds,
        "old": o | {"task_code_hashes": sorted({old[s].task_code_hash for s in seeds})},
        "new": n | {"task_code_hashes": sorted({new[s].task_code_hash for s in seeds})},
        "new_failed": sorted(s for s, r in new.items() if not r.ok),
    }
    if len(seeds) > 1 and o["sd"] is not None and n["sd"] is not None:
        diff = n["mean"] - o["mean"]
        se = (o["sd"] ** 2 / len(seeds) + n["sd"] ** 2 / len(seeds)) ** 0.5
        per_seed = [b - a for a, b in zip(old_dev, new_dev, strict=True)]
        rho = statistics.correlation(old_dev, new_dev) if len(seeds) > 2 else None
        out |= {
            "mean_diff": diff,
            "mean_diff_se": se,
            "mean_diff_z": diff / se if se > 0 else None,
            "sd_ratio": n["sd"] / o["sd"] if o["sd"] else None,
            "per_seed_diff": _summary(per_seed)
            | {"values": dict(zip(seeds, per_seed, strict=True))},
            "same_seed_correlation": rho,
            "best_step": {
                "old": _summary([float(old[s].value("best_step") or 0) for s in seeds]),
                "new": _summary([float(new[s].value("best_step") or 0) for s in seeds]),
            },
            "gpu_seconds_new": sum(new[s].gpu_seconds for s in seeds),
        }
    return out


def store_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def cmd_run(args: argparse.Namespace) -> int:
    admin = connect(args.admin)
    if not admin_slots_ready(admin, args.admin_slots):
        return 2
    store = RunStore(STORE)
    try:
        report = ensure_runs(admin, store, requests(SETS), poll_s=30.0, label="refs-v2")
    finally:
        if args.release:
            capacity = admin.call("status", {})["capacity"]
            admin.call("set_capacity", {"gpus": capacity, "admin_slots": 0})
            print("admin slots set to 0")
    print(f"complete {report.complete}/{report.requested}, unresolved {len(report.unresolved)}")
    return 0 if report.complete == report.requested else 1


def compare_document(store: RunStore) -> dict[str, Any]:
    return {
        "store": str(STORE.relative_to(ROOT)),
        "store_sha256": store_digest(STORE),
        "sets": {ref.name: compare_set(old_runs(ref), new_runs(ref, store)) for ref in SETS},
    }


def cmd_compare(args: argparse.Namespace) -> int:
    document = compare_document(RunStore(STORE))
    COMPARE.write_text(json.dumps(document, indent=2) + "\n")
    for name, block in document["sets"].items():
        o, n = block["old"], block["new"]
        line = f"{name}: n {n['n']}, old mean {o['mean']}, sd {o['sd']}; new mean {n['mean']}"
        if "mean_diff" in block:
            line += (
                f", sd {n['sd']:.5f}; diff {block['mean_diff']:+.5f} +- "
                f"{block['mean_diff_se']:.5f} (z {block['mean_diff_z']:+.2f}); per-seed sd "
                f"{block['per_seed_diff']['sd']:.5f}; rho {block['same_seed_correlation']:+.3f}"
            )
        print(line)
    print(f"wrote {COMPARE.relative_to(ROOT)}")
    return 0


def payload(task: str, name: str, runs: Mapping[int, RunRecord]) -> dict[str, Any]:
    """A set_references payload (held-out fields stripped, as calibrate.py publishes)."""
    return {
        "task": task,
        "name": name,
        "runs": [
            {"spec": r.spec, "seed": s, "result": strip_heldout_fields(r.result or {})}
            for s, r in sorted(runs.items())
        ],
    }


def publish(admin: AdminClient, store: RunStore) -> list[dict[str, Any]]:
    """Archive the calibration sets, then publish the new ones. Refuses unless every run of
    every set is done and the compare document matches the store."""
    compare = json.loads(COMPARE.read_text()) if COMPARE.exists() else {}
    if compare.get("store_sha256") != store_digest(STORE):
        raise SystemExit("run `compare` first: references_v2_compare.json is missing or stale")
    archive: list[dict[str, Any]] = []
    new_payloads: list[dict[str, Any]] = []
    for ref in SETS:
        new = new_runs(ref, store)
        missing = [s for s in ref.seeds if s not in new or not new[s].ok]
        if missing:
            raise SystemExit(f"{ref.name}: seeds {missing} are not done")
        old = old_runs(ref)
        for task, name in ref.published_as:
            archive.append(payload(task, name, old))
            new_payloads.append(payload(task, name, new))
    if not ARCHIVE.exists():
        ARCHIVE.write_text(
            json.dumps({"source": str(CALIBRATION_RUNS.relative_to(ROOT)), "sets": archive}) + "\n"
        )
        print(f"archived the calibration sets to {ARCHIVE.relative_to(ROOT)}")
    answers = [admin.call("set_references", p) for p in new_payloads]
    for answer in answers:
        print(f"published {answer['task']}/{answer['name']}: {answer['n']} runs")
    return answers


def cmd_publish(args: argparse.Namespace) -> int:
    publish(connect(args.admin), RunStore(STORE))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="train the missing runs (resumable)")
    run.add_argument("--admin", default="modal")
    run.add_argument("--admin-slots", type=int, default=None)
    run.add_argument("--release", action="store_true", help="set admin_slots 0 at the end")
    sub.add_parser("compare", help="old vs new reference statistics (offline)")
    pub = sub.add_parser("publish", help="archive the old sets, publish the new ones")
    pub.add_argument("--admin", default="modal")
    args = parser.parse_args(argv)
    handlers = {"run": cmd_run, "compare": cmd_compare, "publish": cmd_publish}
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
