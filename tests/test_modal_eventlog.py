"""SegmentedEventStore: per-epoch segments that a deposed broker cannot corrupt."""

from __future__ import annotations

from pathlib import Path

import pytest

from nasbench.modal_support.eventlog import (
    DeposedError,
    SegmentedEventStore,
    segment_name,
    segments,
)


def _events(store: SegmentedEventStore) -> list[int]:
    return [e["n"] for e in store.replay()]


def test_a_new_epoch_continues_from_the_previous_segment(tmp_path: Path) -> None:
    first = SegmentedEventStore(tmp_path, 1)
    for n in range(3):
        first.append({"type": "x", "n": n})
    second = SegmentedEventStore(tmp_path, 2)
    assert _events(second) == [0, 1, 2] and second.appends == 0
    second.append({"type": "x", "n": 3})
    first.append({"type": "x", "n": 99})  # a deposed broker that has not noticed yet
    assert _events(second) == [0, 1, 2, 3]
    assert _events(SegmentedEventStore(tmp_path, 3)) == [0, 1, 2, 3]


def test_deposed_stores_refuse_appends(tmp_path: Path) -> None:
    store = SegmentedEventStore(tmp_path, 1)
    store.depose()
    with pytest.raises(DeposedError):
        store.append({"type": "x", "n": 0})
    assert store.deposed and _events(store) == []


def test_a_torn_final_line_is_dropped_when_copying(tmp_path: Path) -> None:
    (tmp_path / segment_name(4)).write_text('{"type":"x","n":0}\n{"type":"x","n":1')
    store = SegmentedEventStore(tmp_path, 5)
    store.append({"type": "x", "n": 2})
    assert _events(store) == [0, 2]


def test_reopening_the_same_epoch_keeps_its_segment(tmp_path: Path) -> None:
    SegmentedEventStore(tmp_path, 1).append({"type": "x", "n": 0})
    store = SegmentedEventStore(tmp_path, 2)
    store.append({"type": "x", "n": 1})
    assert _events(SegmentedEventStore(tmp_path, 2)) == [0, 1]


def test_only_the_newest_segments_are_kept(tmp_path: Path) -> None:
    for epoch in range(1, 9):
        SegmentedEventStore(tmp_path, epoch, keep=3).append({"type": "x", "n": epoch})
    assert sorted(segments(tmp_path)) == [6, 7, 8]
    assert _events(SegmentedEventStore(tmp_path, 9)) == list(range(1, 9))
