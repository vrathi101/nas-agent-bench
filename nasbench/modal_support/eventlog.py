"""SegmentedEventStore: the broker's event log on a Modal Volume, one segment per leader epoch.

A broker that becomes leader with epoch e copies the newest older segment into
`events-e<e>.jsonl` (dropping a torn last line) and from then on appends and replays only there.
A deposed broker (the old container during a redeploy or restart) may still append to its own
segment, and its Volume commits may land after the new leader started, but that can never touch
the new leader's log. `depose()` makes further appends raise, so a deposed broker fails requests
loudly instead of recording events nobody will replay. The newest `keep` segments are retained
as history.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nasbench.broker.store import JsonlEventStore

log = logging.getLogger(__name__)

SEGMENT_RE = re.compile(r"events-e(\d{6,})\.jsonl")


class DeposedError(RuntimeError):
    """This broker is no longer the leader; its events would be lost."""


def segment_name(epoch: int) -> str:
    return f"events-e{epoch:06d}.jsonl"


def segments(directory: Path) -> dict[int, Path]:
    """epoch -> segment file."""
    found: dict[int, Path] = {}
    for path in directory.glob("events-e*.jsonl"):
        match = SEGMENT_RE.fullmatch(path.name)
        if match:
            found[int(match.group(1))] = path
    return found


class SegmentedEventStore:
    def __init__(self, directory: str | Path, epoch: int, *, keep: int = 5) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.epoch = epoch
        self.path = self.directory / segment_name(epoch)
        self.appends = 0  # since construction; the owner commits the Volume when this moves
        self._deposed = False
        existing = segments(self.directory)
        older = [e for e in existing if e < epoch]
        if not self.path.exists() and older:
            self._copy(existing[max(older)])
        self._inner = JsonlEventStore(self.path)
        for old in sorted(older)[: max(0, len(older) - (keep - 1))]:
            existing[old].unlink(missing_ok=True)

    def append(self, event: dict[str, Any]) -> None:
        if self._deposed:
            raise DeposedError(f"epoch {self.epoch} was deposed; refusing to record events")
        self._inner.append(event)
        self.appends += 1

    def replay(self) -> Iterator[dict[str, Any]]:
        return self._inner.replay()

    def depose(self) -> None:
        self._deposed = True

    @property
    def deposed(self) -> bool:
        return self._deposed

    def _copy(self, source: Path) -> None:
        data = source.read_bytes()
        complete = data[: data.rfind(b"\n") + 1]
        if len(complete) < len(data):
            log.warning("dropping a torn final line of %s (%d bytes)", source.name, len(data))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(complete)
        tmp.replace(self.path)
        log.info(
            "epoch %d: copied %d bytes of event log from %s", self.epoch, len(complete), source
        )
