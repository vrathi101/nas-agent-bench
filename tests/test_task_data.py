"""Data pipeline: exact upstream stream, split sizes, encoding, cache, byte-exact rebuild."""

from __future__ import annotations

import hashlib
import shutil
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from nasbench.task import data

DATA = data.DEFAULT_DATA_DIR
# Recorded upstream runs: answer tokens seen over 5,000 steps of 8 rows.
ANSWER_TOKENS_SEEN = {0: 27_974_610, 1: 27_976_370, 2: 27_989_048, 3: 27_972_084}


def test_answer_tokens_seen_match_recorded_runs() -> None:
    train = data.load_examples(DATA, "train")
    assert len(train) == 48_375
    for seed, expected in ANSWER_TOKENS_SEEN.items():
        blocks = data.training_blocks(train, seed, 8)
        assert sum(int(next(blocks)[4].sum()) for _ in range(5000)) == expected, seed


def test_split_sizes() -> None:
    train = data.load_examples(DATA, "train")
    dev = data.pack(data.load_examples(DATA, "dev"), None)
    assert (len(dev[0]), int(dev[4].sum())) == (83, 57_684)
    diag = data.train_diag_subset(train)
    assert (len(diag[0]), int(diag[4].sum())) == (22, 14_874)
    heldout = data.load_examples(DATA, "validation")
    assert len(heldout) == 2_599
    assert sum(int(sup[1:].sum()) for _, sup in heldout) == 142_203


def test_encoding_and_packing_layout() -> None:
    ids, sup = data.load_examples(DATA, "dev")[0]
    assert ids[0] == data.BOS and ids[1] == data.USER and ids[-1] == data.EOS
    assistant = int(np.flatnonzero(ids == data.ASSISTANT)[0])
    assert ids[assistant - 1] == data.EOS  # end of the prompt
    assert not sup[: assistant + 1].any() and sup[assistant + 1 :].all()
    inp, tgt, seg, pos, wt = data.pack([(ids, sup), (ids, sup)], None)
    n = len(ids) - 1
    assert (inp[0, :n] == ids[:-1]).all() and (tgt[0, :n] == ids[1:]).all()
    assert (wt[0, :n] == sup[1:]).all() and (pos[0, n : 2 * n] == np.arange(n)).all()
    assert (
        (seg[0, :n] == 0).all() and (seg[0, n : 2 * n] == 1).all() and (seg[0, 2 * n :] == -1).all()
    )


def test_cache_round_trip_and_hash_check(tmp_path: Path) -> None:
    for name in ("train.json", "tokenizer.json"):
        shutil.copy(DATA / name, tmp_path / name)
    fresh = data.load_examples(tmp_path, "dev")  # encodes and writes the cache
    assert len(list((tmp_path / "cache").glob("dev-*.npz"))) == 1
    cached = data.load_examples(tmp_path, "dev")
    assert len(fresh) == len(cached) == 1_000
    for (ids_a, sup_a), (ids_b, sup_b) in zip(fresh, cached, strict=True):
        assert np.array_equal(ids_a, ids_b) and np.array_equal(sup_a, sup_b)
    (tmp_path / "train.json").write_bytes((DATA / "train.json").read_bytes() + b" ")
    with pytest.raises(data.DataError, match="pinned sha256"):
        data.load_examples(tmp_path, "dev")
    with pytest.raises(data.DataError, match="cannot read"):
        data.load_examples(tmp_path, "validation")


def test_rebuild_is_byte_exact() -> None:
    try:
        source = data.fetch_alpaca(Path.home() / ".cache" / "nasbench" / "alpaca_data.json")
    except (OSError, urllib.error.URLError) as error:
        pytest.skip(f"pinned Alpaca source unavailable offline: {error}")
    for name, blob in data.build_splits(source).items():
        assert hashlib.sha256(blob).hexdigest() == data.SHA256[name]
        assert blob == (DATA / name).read_bytes()
