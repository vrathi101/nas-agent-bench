"""Persistence for the broker: event logs, a key-value mirror and leader fencing.

The broker is event-sourced. Every state change is one JSON event appended to an EventStore; on
start the in-memory state is rebuilt by replaying the log. Records (episodes, jobs, dispatch
tokens, key records) are also written through to a KV so other processes can read them without
calling the broker. The Modal layer backs EventStore with a JSONL file on a Volume and KV with
modal.Dict (whose `get`/`put` already match the KV protocol).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Protocol

from nasbench.broker.common import json_copy

log = logging.getLogger(__name__)


class EventStore(Protocol):
    def append(self, event: dict[str, Any]) -> None: ...

    def replay(self) -> Iterator[dict[str, Any]]: ...


class MemoryEventStore:
    """Event log kept in memory as JSON lines (so it round-trips exactly like the file store)."""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._lock = threading.Lock()

    def append(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, separators=(",", ":"), allow_nan=False)
        with self._lock:
            self._lines.append(line)

    def replay(self) -> Iterator[dict[str, Any]]:
        with self._lock:
            lines = list(self._lines)
        for line in lines:
            yield json.loads(line)

    def __len__(self) -> int:
        return len(self._lines)


class JsonlEventStore:
    """Append-only JSONL file. A torn final line (crash mid-write) is dropped on replay."""

    def __init__(self, path: str | Path, *, fsync: bool = False) -> None:
        self.path = Path(path)
        self._fsync = fsync
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_tail()

    def append(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            if self._fsync:
                os.fsync(f.fileno())

    def replay(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self._lock:
            text = self.path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{self.path}:{number}: corrupt event line") from exc

    def _repair_tail(self) -> None:
        """Truncate a partial last line so later appends start on a fresh line."""
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if not data or data.endswith(b"\n"):
            return
        keep = data.rfind(b"\n") + 1
        log.warning("dropping torn final event line in %s (%d bytes)", self.path, len(data) - keep)
        with self.path.open("r+b") as f:
            f.truncate(keep)


class KV(Protocol):
    """Minimal key-value interface; modal.Dict satisfies it (`update` is one batched write)."""

    def get(self, key: str, default: Any = None, /) -> Any: ...

    def put(self, key: str, value: Any, /) -> Any: ...

    def update(self, items: Mapping[str, Any], /) -> Any: ...


class MemoryKV:
    """Thread-safe in-memory KV that stores JSON copies (like modal.Dict stores pickled copies)."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._lock = threading.Lock()

    def get(self, key: str, default: Any = None, /) -> Any:
        with self._lock:
            return json_copy(self._data[key]) if key in self._data else default

    def put(self, key: str, value: Any, /) -> None:
        self.update({key: value})

    def update(self, items: Mapping[str, Any], /) -> None:
        copied = {k: json_copy(v) for k, v in items.items()}
        with self._lock:
            self._data.update(copied)

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._data)


class Fence(Protocol):
    """Leader fencing: the broker dispatches only while `is_leader()`."""

    @property
    def epoch(self) -> int: ...

    def is_leader(self) -> bool: ...


class SoloFence:
    """Single-process deployments (tests, devserver): always the leader."""

    epoch = 0

    def is_leader(self) -> bool:
        return True


class KVLeaderFence:
    """Claims leadership by writing {owner, epoch + 1} under `key`; a newer claim deposes this one.

    The KV has no compare-and-swap, so two simultaneous claims can race; the Modal deployment
    avoids that with max_containers=1, and fencing only has to stop a draining old container.
    """

    def __init__(self, kv: KV, owner: str, key: str = "leader") -> None:
        self._kv = kv
        self._key = key
        current = kv.get(key)
        epoch = int(current["epoch"]) + 1 if isinstance(current, dict) else 1
        self._claim = {"owner": owner, "epoch": epoch}
        kv.put(key, self._claim)

    @property
    def epoch(self) -> int:
        return int(self._claim["epoch"])

    def is_leader(self) -> bool:
        return self._kv.get(self._key) == self._claim
