"""Close episodes and terminate sandboxes whose Harbor process died (see nasbench/agents/reaper.py).

    uv run python scripts/reaper.py --admin modal            # reap stale trials
    uv run python scripts/reaper.py --admin modal --dry-run  # only report
    uv run python scripts/reaper.py --admin modal --terminate-orphans
    uv run python scripts/reaper.py --admin modal --loop 120 # a pass every 2 minutes

Safe next to scripts/run_matrix.py: it touches only trials whose heartbeat is stale and whose
host process is gone (each in the trial's own Modal app, `sandbox_app`), and reports orphan
sandboxes in the `nasbench-agents` app (or the app given with --app). A reaped trial's egress
proxy (`eg-<trial>`) is terminated with it, after its access log is saved into the trial
directory; an orphaned proxy also dies on its own at its timeout. A dead trial whose heartbeat
never got its episode id has its open episodes found by trial name in the broker's list.

`--loop SECONDS` runs a pass every SECONDS and never exits on a failed pass (it logs it). Run it
this way as a long-lived service on the machine that runs run_matrix, so a dead run_matrix's
episodes, slots, sandboxes and proxies are cleaned up within about 5 minutes (STALE_S + one
pass; faults-r1 F6).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Any

import modal

from nasbench.agents.admin import make_admin
from nasbench.agents.heartbeat import AGENT_APP_NAME, heartbeat_dir, read_all
from nasbench.agents.reaper import (
    FindOpen,
    egress_saver,
    open_episode_finder,
    orphan_apps,
    orphans,
    reap,
    report_lines,
    terminator,
)
from nasbench.modal_support.egress import EGRESS_TAG, NAME_PREFIX

log = logging.getLogger("reaper")


async def sandbox_names(app_name: str, create: bool = True) -> list[str]:
    """The sandboxes of one app (an app that no longer exists has none: a stopped dev app is
    never created again unless it is the reaper's own `--app`)."""
    try:
        app = await modal.App.lookup.aio(app_name, create_if_missing=create)
    except modal.exception.NotFoundError:
        return []
    names: list[str] = []
    async for sandbox in modal.Sandbox.list.aio(app_id=app.app_id):
        tags = await sandbox.get_tags.aio()
        if EGRESS_TAG in tags:  # a trial's egress proxy, named eg-<trial>
            names.append(NAME_PREFIX + tags[EGRESS_TAG])
        else:
            names.append(tags.get("harbor.session_id", sandbox.object_id))
    return names


def broker_open_episodes(target: str) -> FindOpen | None:
    """The broker's open episodes by trial name (None for the fake admin, which keeps no
    list): a dead host's trial with no episode id in its heartbeat is closed through this."""
    if target == "fake":
        return None
    from nasbench.scoring.admin import connect

    async def list_open() -> list[dict[str, Any]]:
        def call() -> list[dict[str, Any]]:
            return list(connect(target).call("list", {"active_only": True}).get("episodes") or [])

        return await asyncio.to_thread(call)

    return open_episode_finder(list_open)


async def run_pass(args: argparse.Namespace) -> int:
    """One pass: reap, then report orphan sandboxes; 1 if any trial could not be reaped."""
    admin = make_admin(args.admin)
    terminate = terminator(args.app)
    verdicts = await reap(
        args.heartbeats,
        admin,
        terminate,
        dry_run=args.dry_run,
        find_open=broker_open_episodes(args.admin),
        save_egress=egress_saver(args.app),
    )
    for line in report_lines(verdicts):
        log.info("%s", line)
    records, now = read_all(args.heartbeats), time.time()
    stray_total = running = 0
    per_app: list[str] = []
    for app in orphan_apps(args.app, records, now):
        try:
            names = await sandbox_names(app, create=app == args.app)
        except Exception as exc:  # one app's listing must not stop the pass
            log.warning("orphan scan of %s failed: %s: %s", app, type(exc).__name__, exc)
            continue
        stray = orphans(names, records, now)
        for name in stray:
            log.info("orphan sandbox %s (app %s)", name, app)
            if args.terminate_orphans and not args.dry_run:
                await terminate(name, app)
        stray_total += len(stray)
        running += len(names)
        per_app.append(f"{app} {len(stray)}/{len(names)}")
    reaped = sum(v.action == "reap" for v in verdicts)
    failed = sum(v.action == "error" for v in verdicts)
    log.info(
        "reaper: %d reaped, %d failed, %d orphan sandboxes of %d running (%s)",
        reaped,
        failed,
        stray_total,
        running,
        ", ".join(per_app),
    )
    return 1 if failed else 0


async def main_async(args: argparse.Namespace) -> int:
    if args.loop is None:
        return await run_pass(args)
    log.info("reaper loop: a pass every %.0f s (heartbeats in %s)", args.loop, args.heartbeats)
    while True:
        try:
            await run_pass(args)
        except Exception:  # Modal or broker trouble: log it, try again next pass
            log.exception("reaper pass failed")
        await asyncio.sleep(args.loop)


def main() -> int:
    parser = argparse.ArgumentParser(description="Reap episodes whose Harbor process died.")
    parser.add_argument("--admin", required=True, help="'modal' or the broker devserver URL")
    parser.add_argument("--heartbeats", type=Path, default=heartbeat_dir())
    parser.add_argument("--app", default=AGENT_APP_NAME, help="Modal app of orphan sandboxes")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--terminate-orphans", action="store_true")
    parser.add_argument(
        "--loop", type=float, metavar="SECONDS", help="run a pass every SECONDS, forever"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
