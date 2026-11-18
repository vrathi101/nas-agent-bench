"""Clean up after Harbor processes that died mid-episode (CLI: scripts/reaper.py).

A heartbeat that is not closed, has gone stale and whose host process is gone means the Harbor
process died with the episode open: close the episode (lock the final, cancel its jobs) and
terminate its sandbox. Sandboxes in the agents' Modal app without any live heartbeat are
orphans; they are reported and, on request, terminated.

The heartbeat directory is shared by every checkout on the host, so records of another Modal app
(another broker: a dev copy, or production seen from a dev copy) are left alone (`foreign`), and
a record whose close or terminate fails is reported (`error`) without stopping the others: one
bad record must not leave every other dead trial's episode open, its slots reserved and its
sandboxes running (faults-r1, 2026-11-14). Each step is tried on its own: a failed close still
terminates the sandbox and the egress proxy. An episode the broker does not know (404: a
fresh-state reset, a deleted dev copy's trial) has nothing to close: the record is closed with a
note and is not an error, so it does not make every later pass fail. Other close failures
(network, 5xx) stay `error` with the record open, and the next pass retries them.

`run_pass` is one reaper pass with its report lines; `scripts/reaper.py --loop` runs it every
two minutes as a long-lived service on the Harbor host, and
run_matrix reaps its own lost trials before it reruns them.
"""

from __future__ import annotations

import asyncio
import os
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from nasbench.agents.admin import AdminError, EpisodeAdmin
from nasbench.agents.heartbeat import HEARTBEAT_INTERVAL_S, Heartbeat, read_all, write
from nasbench.modal_support.egress import NAME_PREFIX as EGRESS_PREFIX
from nasbench.modal_support.names import APP_NAME

STALE_S = 6 * HEARTBEAT_INTERVAL_S
REAP_REASON = "harness_lost"

# (sandbox name, Modal app or None for the reaper's own --app) -> whether a sandbox was terminated
Terminate = Callable[[str, str | None], Awaitable[bool]]
# trial name -> ids of the broker's open episodes created for it (meta.trial or idempotency key)
FindOpen = Callable[[str], Awaitable[list[str]]]
# (proxy name, Modal app or None, trial directory) -> whether the access log was saved
SaveEgress = Callable[[str, str | None, Path], Awaitable[bool]]


@dataclass(frozen=True)
class Verdict:
    record: Heartbeat
    action: str  # "reap" | "alive" | "hung" | "closed" | "foreign" | "error"
    error: str | None = None  # why reaping failed (action "error")


def process_alive(record: Heartbeat) -> bool | None:
    """Whether the heartbeat's Harbor process still runs (None if it ran on another host)."""
    if record.host != socket.gethostname():
        return None
    try:
        os.kill(record.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def judge(record: Heartbeat, now: float, stale_s: float = STALE_S, app: str = APP_NAME) -> Verdict:
    if record.closed:
        return Verdict(record, "closed")
    if record.app is not None and record.app != app:
        return Verdict(record, "foreign")
    if record.age_s(now) < stale_s:
        return Verdict(record, "alive")
    # Stale: reap unless the process demonstrably still runs (then a human should look).
    return Verdict(record, "hung" if process_alive(record) else "reap")


async def reap(
    directory: Path,
    admin: EpisodeAdmin,
    terminate: Terminate,
    *,
    now: float | None = None,
    stale_s: float = STALE_S,
    dry_run: bool = False,
    app: str = APP_NAME,
    find_open: FindOpen | None = None,
    save_egress: SaveEgress | None = None,
) -> list[Verdict]:
    """Close and terminate every reapable trial of `app`; returns the verdict for every
    heartbeat. A trial whose close or terminate raises gets the verdict `error` (its heartbeat
    stays open, so the next run retries it) and the others are still reaped.

    A host that died between creating the episode and recording its id left a heartbeat with no
    episode id: `find_open` looks up the broker's open episodes created for the trial (its name
    is their meta.trial and idempotency key) and they are closed too (fairness-r2 FR2-5; their
    slots stayed reserved until the deadline). Before the egress proxy is terminated,
    `save_egress` writes its access log into the trial directory (`<trial>/egress/`), as a
    finishing trial does (fairness-r2 FR2-7: the log was lost with the proxy)."""
    verdicts = [judge(record, now or time.time(), stale_s, app) for record in read_all(directory)]
    for index, verdict in enumerate(verdicts):
        record = verdict.record
        if verdict.action != "reap" or dry_run:
            continue
        problems: list[str] = []
        note: str | None = None
        closed = True
        episodes = [record.episode_id] if record.episode_id is not None else []
        if record.episode_id is None and find_open is not None:
            try:
                episodes = await find_open(record.trial_name)
            except Exception as exc:
                closed = False
                problems.append(f"list: {type(exc).__name__}: {exc}"[:300])
        for episode_id in episodes:
            try:
                await admin.close_episode(episode_id, REAP_REASON)
            except AdminError as exc:
                if exc.status != 404:
                    closed = False
                    problems.append(f"close: {exc}"[:300])
                else:
                    note = f"episode unknown to the {app} broker"
            except Exception as exc:
                closed = False
                problems.append(f"close: {type(exc).__name__}: {exc}"[:300])
        egress_note = await _save_egress(record, save_egress)
        found = False
        # The sandbox, then the trial's egress proxy (direct-egress trials have none).
        for name in (record.sandbox_name, EGRESS_PREFIX + record.trial_name):
            try:
                hit = await terminate(name, record.sandbox_app)
            except Exception as exc:
                problems.append(f"terminate {name}: {type(exc).__name__}: {exc}"[:300])
                continue
            found = found or (hit and name == record.sandbox_name)
        if problems:  # the record stays open: the next pass retries
            verdicts[index] = Verdict(record, "error", "; ".join(problems)[:600])
            continue
        if closed:
            write(replace(record, closed=True, note=note), directory)
        details = [d for d in (note, egress_note) if d]
        if not found:  # closed, but its sandbox was not where we looked: say so
            where = record.sandbox_app or "the reaper's --app"
            details.append(f"sandbox not found in {where}")
        if details:
            verdicts[index] = Verdict(record, "reap", "; ".join(details))
    return verdicts


async def _save_egress(record: Heartbeat, save: SaveEgress | None) -> str | None:
    """Save the trial's proxy access log before the proxy goes; a note if it was not saved."""
    if save is None:
        return None
    if record.trial_dir is None:
        return "egress log not saved (trial directory unknown)"
    try:
        saved = await save(
            EGRESS_PREFIX + record.trial_name, record.sandbox_app, Path(record.trial_dir)
        )
    except Exception as exc:  # the log is evidence, never a reason not to reap
        return f"egress log not saved ({type(exc).__name__}: {exc})"[:300]
    return None if saved else "egress log not saved (no proxy)"


def open_episode_finder(list_open: Callable[[], Awaitable[list[dict[str, Any]]]]) -> FindOpen:
    """`FindOpen` over the broker's admin list of open episodes (`list_open`)."""

    async def find(trial: str) -> list[str]:
        return [
            str(e["episode_id"])
            for e in await list_open()
            if not e.get("closed_utc")
            and trial in ((e.get("meta") or {}).get("trial"), e.get("idempotency_key"))
        ]

    return find


def egress_saver(default_app: str) -> SaveEgress:
    """`SaveEgress` for Modal: read the proxy sandbox's access log and write `<trial>/egress/`
    (access.jsonl and summary.json, as `matrix.finish_egress`; Modal credentials needed)."""
    from urllib.parse import urlsplit

    import modal

    from nasbench.agents.matrix import write_egress_files
    from nasbench.modal_support.egress import ACCESS_LOG_READ, PROXY_PORT, split_access_log

    async def save(name: str, sandbox_app: str | None, trial_dir: Path) -> bool:
        try:
            sandbox = await modal.Sandbox.from_name.aio(sandbox_app or default_app, name)
        except modal.exception.NotFoundError:
            return False
        process = await sandbox.exec.aio("sh", "-c", ACCESS_LOG_READ, timeout=120)
        text, size = split_access_log(await process.stdout.read.aio())
        await process.wait.aio()
        host: str | None = None
        try:  # the proxy's tunnel host, so its own requests are not read as fronting (FR3-4)
            tunnels = await sandbox.tunnels.aio(timeout=30)
            host = urlsplit(tunnels[PROXY_PORT].url).hostname
        except Exception:
            host = None  # write_egress_files infers it from the log
        write_egress_files(trial_dir, text, None, reaped=True, host=host, log_bytes=size)
        return True

    return save


def terminator(default_app: str) -> Terminate:
    """Terminate a sandbox by name in the trial's own Modal app (`sandbox_app`, from its
    heartbeat) or in `default_app`; False if there is no such sandbox (Modal credentials
    needed)."""
    import modal

    async def terminate(name: str, sandbox_app: str | None) -> bool:
        try:
            sandbox = await modal.Sandbox.from_name.aio(sandbox_app or default_app, name)
        except modal.exception.NotFoundError:
            return False
        await sandbox.terminate.aio()
        return True

    return terminate


def report_lines(verdicts: list[Verdict]) -> list[str]:
    """One line per heartbeat that is not simply closed."""
    lines: list[str] = []
    for verdict in verdicts:
        if verdict.action == "closed":
            continue
        r = verdict.record
        line = f"{verdict.action:7} {r.trial_name} episode={r.episode_id} age={r.age_s():.0f}s"
        if verdict.action == "foreign":
            line += f" app={r.app} (not {APP_NAME}: left alone)"
        label = "ERROR" if verdict.action == "error" else "NOTE"
        lines.append(line + (f" {label} {verdict.error}" if verdict.error else ""))
    return lines


async def reap_lost_trials(
    trials: list[str],
    directory: Path,
    admin: EpisodeAdmin,
    terminate: Terminate,
    *,
    stale_s: float = STALE_S,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], Awaitable[None]] | None = None,
    find_open: FindOpen | None = None,
    save_egress: SaveEgress | None = None,
) -> list[Verdict]:
    """Reap the trials a crashed run left open (run_matrix's `state.recover()`), waiting first
    until each one's heartbeat is stale (a host that died a moment ago wrote one recently), so
    their reruns never share the GPU pool with the dead episodes' jobs (faults-r1 F6). Returns
    the pass's verdicts for those trials (trials without a heartbeat: nothing to do)."""
    pause = sleep or asyncio.sleep
    records = {r.trial_name: r for r in read_all(directory) if r.trial_name in trials}
    open_records = [r for r in records.values() if not r.closed]
    if open_records:
        wait = max(stale_s - r.age_s(clock()) for r in open_records)
        if wait > 0:
            await pause(wait + 1.0)
    verdicts = await reap(
        directory,
        admin,
        terminate,
        now=clock(),
        stale_s=stale_s,
        find_open=find_open,
        save_egress=save_egress,
    )
    return [v for v in verdicts if v.record.trial_name in trials]


ORPHAN_APP_HORIZON_S = 2 * 86400.0  # apps of heartbeats this recent are scanned for orphans


def orphan_apps(default_app: str, records: list[Heartbeat], now: float) -> list[str]:
    """The Modal apps whose sandboxes the orphan scan lists: the reaper's own app plus every app
    a recent heartbeat names (`sandbox_app`), so dev and pilot batches in their own
    `nasbench-dev-*` apps get orphan coverage too (soak-r3 SOAK-R3-9). Apps no heartbeat of
    this host names (other apps) are never scanned."""
    named = {
        r.sandbox_app for r in records if r.sandbox_app and r.age_s(now) < ORPHAN_APP_HORIZON_S
    }
    return [default_app, *sorted(named - {default_app})]


def orphans(sandbox_names: list[str], records: list[Heartbeat], now: float) -> list[str]:
    """Sandboxes no live heartbeat accounts for; a trial's egress proxy (`eg-<trial>`) counts
    as part of its trial. Live: unclosed and fresh, or unclosed and stale while its Harbor
    process is not demonstrably gone (`judge`'s "hung": alive on this host; or on another host,
    where it cannot be told): such a trial still runs, with its episode and keys open, and
    `--terminate-orphans` must never kill it (faults-r7 FR7-5). A proxy whose trial has not
    written a heartbeat yet (sandbox still starting) is reported too: check its age before
    terminating it."""
    kept = [
        r
        for r in records
        if not r.closed and (r.age_s(now) < STALE_S or process_alive(r) is not False)
    ]  # any app's
    live = {r.sandbox_name for r in kept} | {EGRESS_PREFIX + r.trial_name for r in kept}
    return sorted(name for name in sandbox_names if name not in live)
