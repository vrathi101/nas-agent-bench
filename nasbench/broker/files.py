"""Per-job files the broker serves to agents: metrics.json and checkpoints (`nas metrics`,
`nas checkpoint`), and the live step statistics of running jobs.

Each finished job attempt writes `<episode>/<job>/a<attempt>/` on the jobs Volume
(`nasbench.modal_support.jobs.write_job_files`; names.JOBS_VOLUME): `metrics.json` (the full
training statistics, never held-out data) and, if the job asked for them, `best.pt` and
`final.pt`. A running attempt publishes its step statistics so far to the progress KV
(`names.steps_key`). The broker reads both through `JobFiles`: `VolumeJobFiles` in production,
`MemoryJobFiles` in tests and the dev server. Paths come only from the broker's own job records
(never from a request), and ownership is checked before any read.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)

RELOAD_MIN_INTERVAL_S = 2.0


class JobFiles(Protocol):
    def read(self, rel_dir: str, name: str, offset: int = 0, length: int | None = None) -> bytes:
        """Bytes [offset, offset + length) of a job file (FileNotFoundError if absent)."""
        ...

    def size(self, rel_dir: str, name: str) -> int:
        """A job file's size in bytes (FileNotFoundError if absent)."""
        ...

    def live_steps(self, job_id: str, attempt: int) -> list[dict[str, Any]] | None:
        """The step statistics a running (or stopped) attempt published, or None."""
        ...


def read_json(files: JobFiles, rel_dir: str, name: str) -> dict[str, Any] | None:
    """A job's JSON file as a dict, or None if absent or malformed."""
    try:
        value = json.loads(files.read(rel_dir, name))
    except (FileNotFoundError, ValueError):
        return None
    return value if isinstance(value, dict) else None


class ProgressReader(Protocol):
    def get(self, key: str, default: Any = None, /) -> Any: ...


class VolumeJobFiles:
    """Job files on a mounted Modal Volume (reloaded on a miss, at most every
    RELOAD_MIN_INTERVAL_S) and live step statistics from the progress KV."""

    def __init__(
        self,
        root: str | Path,
        reload: Callable[[], None],
        progress: ProgressReader,
        steps_key: Callable[[str, int], str],
    ) -> None:
        self.root = Path(root)
        self._reload = reload
        self._progress = progress
        self._steps_key = steps_key
        self._lock = threading.Lock()
        self._last_reload = float("-inf")

    def _path(self, rel_dir: str, name: str) -> Path:
        path = (self.root / rel_dir / name).resolve()
        if self.root.resolve() not in path.parents:
            raise FileNotFoundError(name)  # defensive: records hold relative paths only
        return path

    def _refresh(self) -> None:
        with self._lock:
            if time.monotonic() - self._last_reload < RELOAD_MIN_INTERVAL_S:
                return
            try:
                self._reload()
                self._last_reload = time.monotonic()
            except Exception:
                log.warning("jobs volume reload failed", exc_info=True)

    def _with_reload(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except FileNotFoundError:
            self._refresh()  # written by a job since this container last saw the Volume
            return fn()

    def read(self, rel_dir: str, name: str, offset: int = 0, length: int | None = None) -> bytes:
        path = self._path(rel_dir, name)

        def read() -> bytes:
            with path.open("rb") as handle:
                handle.seek(offset)
                return handle.read() if length is None else handle.read(length)

        return bytes(self._with_reload(read))

    def size(self, rel_dir: str, name: str) -> int:
        path = self._path(rel_dir, name)
        return int(self._with_reload(lambda: path.stat().st_size))

    def live_steps(self, job_id: str, attempt: int) -> list[dict[str, Any]] | None:
        try:
            record = self._progress.get(self._steps_key(job_id, attempt))
        except Exception:
            log.warning("live steps of %s#%d unavailable", job_id, attempt, exc_info=True)
            return None
        steps = record.get("steps") if isinstance(record, dict) else None
        return list(steps) if isinstance(steps, list) else None


class MemoryJobFiles:
    """In-memory JobFiles (tests, the dev server, FakeExecutor)."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.steps: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def put(self, rel_dir: str, name: str, blob: bytes) -> None:
        with self._lock:
            self.files[f"{rel_dir}/{name}"] = blob

    def set_live_steps(self, job_id: str, attempt: int, steps: list[dict[str, Any]]) -> None:
        with self._lock:
            self.steps[(job_id, attempt)] = list(steps)

    def read(self, rel_dir: str, name: str, offset: int = 0, length: int | None = None) -> bytes:
        with self._lock:
            blob = self.files.get(f"{rel_dir}/{name}")
        if blob is None:
            raise FileNotFoundError(name)
        return blob[offset:] if length is None else blob[offset : offset + length]

    def size(self, rel_dir: str, name: str) -> int:
        return len(self.read(rel_dir, name))

    def live_steps(self, job_id: str, attempt: int) -> list[dict[str, Any]] | None:
        with self._lock:
            steps = self.steps.get((job_id, attempt))
        return list(steps) if steps is not None else None
