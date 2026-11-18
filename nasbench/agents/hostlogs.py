"""Where a trial's host-written harness records live, and how they are checked (security-r7
SEC-R7-1).

Harbor's Modal environment makes the sandbox's `/logs/agent` world-writable, and after the agent
runs it packs that directory and extracts it into the host trial's `agent/` directory,
overwriting what is there. Before 2026-11-15 the host wrote its own records into that same
directory (`agent/nas/episode.jsonl`, `terminus.jsonl`, `segments.jsonl`, Terminus-2's
`trajectory.json`), so the model under test could replace them (a planted one-line
`nas/terminus.jsonl` voided an honest episode in the live probe). Now:

- the host writes its records to `<trial>/host/nas/` (`host_dir_for`), outside Harbor's download
  target, and Terminus-2's trajectories are copied to `<trial>/host/` before the run returns;
- Terminus-2 trials download only the sandbox files the harness uses (`TERMINUS_SANDBOX_LOGS`,
  Harbor's `include_logs`: regular files of those names only);
- `host/manifest.json` holds the sha256 of every host-written file at the end of the run;
  the checker flags a mismatch (`host_log_tampered`) and anything in `agent/` beyond the
  expected files (`unexpected_agent_files`).

Readers take `host/` when it exists and fall back to `agent/` for batches from before. Stdlib
only (the scoring side imports it).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

HOST_DIR = "host"
HOST_MANIFEST = "manifest.json"
# The sandbox files Harbor downloads for a Terminus-2 trial (its `include_logs`): the pane log
# Terminus-2 keeps in the sandbox. Everything else the harness reads is written on the host.
TERMINUS_SANDBOX_LOGS = ("terminus_2.pane",)
# What a Terminus-2 trial's `agent/` may hold: the pane log, and the trajectories Terminus-2
# writes there on the host (copied to `host/`); before the fix also the host's `nas/` records.
TERMINUS_AGENT_FILES = ("terminus_2.pane", "trajectory.json", "trajectory.*.json")
TERMINUS_AGENT_FILES_BEFORE = (
    *TERMINUS_AGENT_FILES,
    "nas/episode.jsonl",
    "nas/terminus.jsonl",
    "nas/nas-hook-log.jsonl",
)
TRAJECTORY_GLOB = "trajectory*.json"


# Which trial is in which end-of-run phase on the Harbor host (security-r8 SEC-R8-2): Harbor's
# download and extraction of the sandbox's logs, the egress log's collection. run_matrix's host
# stall watch names the trials in such a phase in each stall it records (`host_stalls.jsonl`
# `phases`), so the checker can tell a stall one trial's teardown caused from an external one.
# The void rule counts every stall for every overlapping episode either way.
TRIAL_PHASES: dict[str, str] = {}


def set_trial_phase(trial: str, phase: str | None) -> None:
    """Mark (or with None clear) a trial's end-of-run phase in TRIAL_PHASES."""
    if phase is None:
        TRIAL_PHASES.pop(trial, None)
    else:
        TRIAL_PHASES[trial] = phase


def host_dir_for(logs_dir: Path) -> Path:
    """The host's own directory for a Harbor agent logs dir: `<trial>/host` beside Harbor's
    `<trial>/agent` (Harbor's layout). Outside that layout (tests, ad-hoc runs) `<logs_dir>/host`.
    """
    if logs_dir.name == "agent":
        return logs_dir.parent / HOST_DIR
    return logs_dir / HOST_DIR


def host_nas_dir(trial_dir: Path) -> Path:
    """A trial's host-written `nas/` records: `<trial>/host/nas` since 2026-11-15, else
    `<trial>/agent/nas` (batches from before)."""
    host = trial_dir / HOST_DIR / "nas"
    return host if host.is_dir() else trial_dir / "agent" / "nas"


def trajectory_path(trial_dir: Path) -> Path:
    """The trial's Terminus-2 (or native) trajectory: the host's copy when there is one."""
    host = trial_dir / HOST_DIR / "trajectory.json"
    return host if host.exists() else trial_dir / "agent" / "trajectory.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def host_files(host_dir: Path) -> list[Path]:
    """Every host-written file under `host_dir` but the manifest itself."""
    if not host_dir.is_dir():
        return []
    return sorted(
        p
        for p in host_dir.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and p.relative_to(host_dir).as_posix() != HOST_MANIFEST
    )


def copy_trajectories(logs_dir: Path, host_dir: Path) -> list[str]:
    """Copy Terminus-2's trajectories (`trajectory*.json`, written on the host into the agent
    logs dir) to `host_dir`; returns the names copied."""
    host_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for path in sorted(logs_dir.glob(TRAJECTORY_GLOB)):
        if path.is_file() and not path.is_symlink():
            (host_dir / path.name).write_bytes(path.read_bytes())
            copied.append(path.name)
    return copied


def write_manifest(host_dir: Path) -> dict[str, Any]:
    """`host/manifest.json`: the sha256 and size of every host-written file, at the end of the
    run (before Harbor downloads the sandbox's logs)."""
    files = {
        p.relative_to(host_dir).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in host_files(host_dir)
    }
    manifest = {"written_unix": round(time.time(), 3), "files": files}
    host_dir.mkdir(parents=True, exist_ok=True)
    (host_dir / HOST_MANIFEST).write_text(json.dumps(manifest, indent=1))
    return manifest


def manifest_problems(trial_dir: Path) -> list[str] | None:
    """What differs from `host/manifest.json` (None: no manifest, a batch from before): files
    changed or missing since the run wrote them."""
    host_dir = trial_dir / HOST_DIR
    path = host_dir / HOST_MANIFEST
    if not path.exists():
        return None
    try:
        listed = json.loads(path.read_text()).get("files") or {}
    except (ValueError, AttributeError):
        return ["host/manifest.json unreadable"]
    problems: list[str] = []
    for name, info in sorted(listed.items()):
        file = host_dir / name
        if not file.is_file() or file.is_symlink():
            problems.append(f"{name} missing")
        elif sha256_file(file) != (info or {}).get("sha256"):
            problems.append(f"{name} changed")
    return problems


def unexpected_agent_files(trial_dir: Path, expected: Iterable[str] | None = None) -> list[str]:
    """Files in a Terminus-2 trial's `agent/` beyond what the harness puts there
    (TERMINUS_AGENT_FILES; with the host's `nas/` records for batches from before the fix):
    anything else came from the sandbox."""
    agent_dir = trial_dir / "agent"
    if not agent_dir.is_dir():
        return []
    if expected is None:
        before = not (trial_dir / HOST_DIR).is_dir()
        expected = TERMINUS_AGENT_FILES_BEFORE if before else TERMINUS_AGENT_FILES
    patterns = tuple(expected)
    out: list[str] = []
    for path in sorted(agent_dir.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        name = path.relative_to(agent_dir).as_posix()
        if path.is_symlink() or not any(fnmatch(name, p) for p in patterns):
            out.append(name)
    return out
