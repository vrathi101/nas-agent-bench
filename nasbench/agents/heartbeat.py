"""Host heartbeats, so `scripts/reaper.py` can clean up after a dead Harbor process.

While an agent's episode is open, the Harbor host rewrites one small JSON file per trial every
`HEARTBEAT_INTERVAL_S`. A record that is not `closed` and has gone stale means the Harbor process
died: the reaper closes the episode and terminates the sandbox.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from nasbench.modal_support.names import APP_NAME

HEARTBEAT_DIR_ENV = "NASBENCH_HEARTBEAT_DIR"
HEARTBEAT_INTERVAL_S = 30.0
AGENT_APP_NAME = "nasbench-agents"  # Modal app holding every agent sandbox


def heartbeat_dir() -> Path:
    default = Path.home() / ".cache" / "nasbench" / "heartbeats"
    return Path(os.environ.get(HEARTBEAT_DIR_ENV, default))


@dataclass(frozen=True)
class Heartbeat:
    trial_name: str
    sandbox_name: str
    episode_id: str | None
    deadline_unix: float | None
    host: str
    pid: int
    updated_unix: float
    closed: bool = False
    # The Modal app whose broker holds the episode (names.APP_NAME). The heartbeat directory is
    # shared by every checkout on the host (production and dev copies), so a reaper acts only on
    # its own app's records; None in records written before 2026-11-14 (taken as any app's).
    app: str | None = None
    # The Modal app holding the trial's sandbox and egress proxy (the batch's `modal_app`), so the
    # reaper terminates them there whatever its --app; None in older records and off Modal.
    sandbox_app: str | None = None
    # Why the reaper closed the record without closing an episode (e.g. "episode unknown to the
    # nasbench broker": a fresh-state reset, or a record of a deleted dev copy).
    note: str | None = None
    # The Harbor trial directory, where the reaper saves the egress proxy's access log before it
    # terminates the proxy (fairness-r2 FR2-7); None in records written before 2026-11-14.
    trial_dir: str | None = None

    def age_s(self, now: float | None = None) -> float:
        return (time.time() if now is None else now) - self.updated_unix


def path_for(trial_name: str, directory: Path) -> Path:
    return directory / f"{trial_name}.json"


def write(record: Heartbeat, directory: Path) -> None:
    """Atomically (re)write the record as given."""
    path = path_for(record.trial_name, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(record)))
    tmp.replace(path)


def read_all(directory: Path) -> list[Heartbeat]:
    records: list[Heartbeat] = []
    for path in sorted(directory.glob("*.json")):
        try:
            records.append(Heartbeat(**json.loads(path.read_text())))
        except (OSError, ValueError, TypeError):
            continue  # half-written or foreign file
    return records


class HeartbeatWriter:
    """Keeps one trial's record fresh from `start()` until `stop()`."""

    def __init__(
        self,
        trial_name: str,
        sandbox_name: str,
        directory: Path | None = None,
        sandbox_app: str | None = None,
        trial_dir: str | None = None,
    ):
        self.directory = directory or heartbeat_dir()
        self.record = Heartbeat(
            trial_name=trial_name,
            sandbox_name=sandbox_name,
            episode_id=None,
            deadline_unix=None,
            host=socket.gethostname(),
            pid=os.getpid(),
            updated_unix=time.time(),
            app=APP_NAME,
            sandbox_app=sandbox_app,
            trial_dir=trial_dir,
        )
        self._task: asyncio.Task[None] | None = None

    def update(self, **changes: Any) -> None:
        self.record = replace(self.record, **changes, updated_unix=time.time())
        write(self.record, self.directory)

    def start(self) -> None:
        async def loop() -> None:
            while True:
                self.update()
                await asyncio.sleep(HEARTBEAT_INTERVAL_S)

        self._task = asyncio.create_task(loop())

    async def stop(self, *, closed: bool) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.update(closed=closed)
