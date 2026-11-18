"""Alpaca chat encoding, the fixed train/dev split, packed batches and the byte-exact data rebuild.

Format: BOS <|user|> prompt EOS <|assistant|> answer EOS. Only answer tokens and the answer's
EOS are supervised. `validation.json` (the held-out split) is read only by
`load_examples(data_dir, "validation")`, which only held-out scoring calls; agent data dirs do
not contain it.

The encoding, split and packing logic is copied from the reference trainer without semantic
changes, so a seed gives exactly the reference data stream (answer tokens seen over 5,000 steps:
27,974,610 / 27,976,370 / 27,989,048 / 27,972,084 for seeds 0-3).

CLI:
    python -m nasbench.task.data verify DATA_DIR [--heldout]   # check pinned sha256s
    python -m nasbench.task.data cache DATA_DIR                # pre-tokenize train (and dev)
    python -m nasbench.task.data rebuild OUT_DIR [--source alpaca_data.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SEQ_LEN = 1024  # longest training conversation is 1,021 tokens
DEV_SIZE = 1000  # carved from train.json for checkpoint selection
SPLIT_SEED = 1234
PAD, BOS, EOS, USER, ASSISTANT = 0, 1, 2, 4, 5
TRAIN_DIAG_CONVERSATIONS = 256
TRAIN_DIAG_SEED = 20261111

SHA256 = {
    "train.json": "7d3ad84b50f76a6a973d4b640c337fffd7a57cdb05956e71d1c587fc20c109ad",
    "validation.json": "d6f290d6ac42d34db4dd7418d81b5548a0f2e0262f0a9ad6bdf6bb058818c081",
    "tokenizer.json": "f1d3bcbb41fb9539124133e73c53787de299378269f329beee9fae8037fde268",
}

# train.json and validation.json are derived from this pinned Stanford Alpaca file.
ALPACA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/"
    "761dc5bfbdeeffa89b8bff5d038781a4055f796a/alpaca_data.json"
)
ALPACA_SHA256 = "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419"
HELDOUT_SHUFFLE_SEED = 42
HELDOUT_FRACTION = 0.05

CACHE_VERSION = 1  # bump when encode() changes

Split = Literal["train", "dev", "validation"]
Example = tuple[NDArray[np.int32], NDArray[np.bool_]]  # (ids, supervised)
IntRows = NDArray[np.int32]
# (inputs, targets, segments, positions, weights), each [rows, SEQ_LEN]
Packed = tuple[IntRows, IntRows, IntRows, IntRows, NDArray[np.float32]]
Record = dict[str, list[dict[str, str]]]


class DataError(RuntimeError):
    """A data file is missing or does not match its pinned hash."""


def read_verified(path: Path) -> bytes:
    """Read a data file and check it against its pinned sha256."""
    try:
        blob = path.read_bytes()
    except OSError as error:
        raise DataError(f"cannot read {path}: {error}") from error
    if hashlib.sha256(blob).hexdigest() != SHA256[path.name]:
        raise DataError(f"{path} does not match its pinned sha256 {SHA256[path.name]}")
    return blob


def tokenizer(blob: bytes) -> Tokenizer:
    """The pinned byte-level BPE tokenizer (vocab 32,768) from tokenizer.json bytes."""
    tok = Tokenizer.from_str(blob.decode())
    tok.encode_special_tokens = True  # literal "<|eos|>" in text stays text
    return tok


def encode(
    tok: Tokenizer, messages: list[dict[str, str]], generation_prompt: bool = False
) -> tuple[list[int], list[bool]]:
    """Return (ids, supervised) where supervised[i] marks ids[i] as a target."""
    ids, sup = [BOS], [False]
    for m in messages:
        body = tok.encode(m["content"], add_special_tokens=False).ids + [EOS]
        ids += [USER if m["role"] == "user" else ASSISTANT] + body
        sup += [False] + [m["role"] == "assistant"] * len(body)
    if generation_prompt:
        ids.append(ASSISTANT)
        sup.append(False)
    return ids, sup


def split_records(records: list[Record], name: Split) -> list[Record]:
    """'train' and 'dev' partition train.json; 'validation' is the held-out file as is."""
    if name == "validation":
        return records
    order = list(range(len(records)))
    random.Random(SPLIT_SEED).shuffle(order)
    keep = order[:DEV_SIZE] if name == "dev" else order[DEV_SIZE:]
    return [records[i] for i in sorted(keep)]


def load_examples(data_dir: Path, split: Split) -> list[Example]:
    """Encoded conversations of one split, cached as .npz under data_dir/cache when writable."""
    source = data_dir / ("validation.json" if split == "validation" else "train.json")
    source_blob = read_verified(source)
    tok_blob = read_verified(data_dir / "tokenizer.json")
    key = hashlib.sha256(
        f"{CACHE_VERSION}:{SHA256[source.name]}:{SHA256['tokenizer.json']}".encode()
    ).hexdigest()[:16]
    cache = data_dir / "cache" / f"{split}-{key}.npz"
    if cache.exists():
        with np.load(cache) as arrays:
            return _unflatten(arrays["ids"], arrays["sup"], arrays["lengths"])
    tok = tokenizer(tok_blob)
    records = split_records(json.loads(source_blob), split)
    encoded = [encode(tok, r["messages"]) for r in records]
    lengths = np.array([len(ids) for ids, _ in encoded], np.int64)
    ids = np.array([i for ids, _ in encoded for i in ids], np.int32)
    sup = np.array([s for _, sup in encoded for s in sup], np.bool_)
    _try_write_cache(cache, ids=ids, sup=sup, lengths=lengths)
    return _unflatten(ids, sup, lengths)


def _unflatten(ids: NDArray[Any], sup: NDArray[Any], lengths: NDArray[Any]) -> list[Example]:
    bounds = np.cumsum(lengths)[:-1]
    ids_split = np.split(ids.astype(np.int32), bounds)
    sup_split = np.split(sup.astype(np.bool_), bounds)
    return list(zip(ids_split, sup_split, strict=True))


def _try_write_cache(path: Path, **arrays: NDArray[Any]) -> None:
    """Atomically write the cache; a read-only data dir just means no cache."""
    try:
        path.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            np.savez(handle, **arrays)
        os.chmod(handle.name, 0o644)
        os.replace(handle.name, path)
    except OSError:
        pass


def pack(examples: Sequence[Example], rng: random.Random | None, seq_len: int = SEQ_LEN) -> Packed:
    """Greedily pack whole conversations into rows (shuffled when rng is given).

    Returns int32 arrays inputs, targets, segments, positions and a float32 weight array, each
    [rows, seq_len]. Segment ids give a block-diagonal causal mask, so packed conversations
    cannot attend to each other; positions restart at zero in every conversation. Padding has
    segment -1 and weight 0.
    """
    order = list(range(len(examples)))
    if rng is not None:
        rng.shuffle(order)
    rows: list[list[int]] = []
    row: list[int] = []
    used = 0
    for i in order:
        n = len(examples[i][0])
        if used + n > seq_len + 1 and row:
            rows.append(row)
            row, used = [], 0
        row.append(i)
        used += n
    if row:
        rows.append(row)
    n_rows = len(rows)
    inp = np.full((n_rows, seq_len), PAD, np.int32)
    tgt = np.zeros((n_rows, seq_len), np.int32)
    seg = np.full((n_rows, seq_len), -1, np.int32)
    pos = np.zeros((n_rows, seq_len), np.int32)
    wt = np.zeros((n_rows, seq_len), np.float32)
    for r, members in enumerate(rows):
        c = 0
        for s, i in enumerate(members):
            ids, sup = examples[i]
            n = len(ids) - 1  # predict ids[1:] from ids[:-1]
            n = min(n, seq_len - c)
            inp[r, c : c + n] = ids[:n]
            tgt[r, c : c + n] = ids[1 : n + 1]
            wt[r, c : c + n] = sup[1 : n + 1]
            seg[r, c : c + n] = s
            pos[r, c : c + n] = np.arange(n)
            c += n
    return inp, tgt, seg, pos, wt


def training_blocks(examples: Sequence[Example], seed: int, batch_rows: int) -> Iterator[Packed]:
    """The training stream: blocks of batch_rows packed rows, forever.

    Each epoch re-packs the whole split with one random.Random(seed); rows left over at the end
    of an epoch (fewer than batch_rows) are dropped. Depends only on the seed.
    """
    rng = random.Random(seed)
    while True:
        packed = pack(examples, rng)
        n_rows = len(packed[0])
        if n_rows < batch_rows:
            raise ValueError("packed training split has fewer rows than batch_rows")
        for start in range(0, n_rows - batch_rows + 1, batch_rows):
            yield _rows(packed, start, start + batch_rows)


def _rows(packed: Packed, start: int, stop: int) -> Packed:
    inp, tgt, seg, pos, wt = packed
    return inp[start:stop], tgt[start:stop], seg[start:stop], pos[start:stop], wt[start:stop]


def train_diag_subset(train_examples: Sequence[Example]) -> Packed:
    """A fixed training-only diagnostic subset (256 conversations), independent of every seed."""
    n = min(TRAIN_DIAG_CONVERSATIONS, len(train_examples))
    indices = sorted(random.Random(TRAIN_DIAG_SEED).sample(range(len(train_examples)), n))
    return pack([train_examples[i] for i in indices], rng=None)


# ---------------------------------------------------------------------------------------------
# Rebuilding train.json / validation.json from the pinned Alpaca source


def _convert(record: dict[str, str]) -> Record | None:
    instruction, extra, output = (record[k].strip() for k in ("instruction", "input", "output"))
    if not instruction or not output:
        return None
    user = f"{instruction}\n\n{extra}" if extra else instruction
    messages = [{"role": "user", "content": user}, {"role": "assistant", "content": output}]
    return {"messages": messages}


def build_splits(alpaca: bytes) -> dict[str, bytes]:
    """train.json and validation.json, byte-exact, from the pinned alpaca_data.json bytes.

    Conversion: user = stripped instruction (+ two newlines + stripped input if present),
    assistant = stripped output. Records with an empty instruction or output and repeated user
    prompts (after the first) are dropped; random.Random(42) shuffles the rest and the first
    round(5%) become validation.json.
    """
    if hashlib.sha256(alpaca).hexdigest() != ALPACA_SHA256:
        raise DataError(f"alpaca source does not match its pinned sha256 {ALPACA_SHA256}")
    seen: set[str] = set()
    kept: list[Record] = []
    for raw in json.loads(alpaca):
        record = _convert(raw)
        if record is None or record["messages"][0]["content"] in seen:
            continue
        seen.add(record["messages"][0]["content"])
        kept.append(record)
    order = list(range(len(kept)))
    random.Random(HELDOUT_SHUFFLE_SEED).shuffle(order)
    n_heldout = round(HELDOUT_FRACTION * len(kept))
    splits = {
        "validation.json": [kept[i] for i in order[:n_heldout]],
        "train.json": [kept[i] for i in order[n_heldout:]],
    }
    return {
        name: (json.dumps(records, indent=2, ensure_ascii=False) + "\n").encode()
        for name, records in splits.items()
    }


def fetch_alpaca(dest: Path) -> bytes:
    """The pinned alpaca_data.json: read from dest, or download it there first."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(ALPACA_URL, timeout=60) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != ALPACA_SHA256:
            raise DataError(f"download from {ALPACA_URL} does not match its pinned sha256")
        dest.write_bytes(blob)
    return dest.read_bytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nasbench.task.data")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="check the data files against their pinned sha256s")
    verify.add_argument("data_dir", type=Path)
    verify.add_argument("--heldout", action="store_true", help="also check validation.json")
    cache = sub.add_parser("cache", help="pre-tokenize the train and dev splits")
    cache.add_argument("data_dir", type=Path)
    rebuild = sub.add_parser("rebuild", help="rebuild train.json and validation.json")
    rebuild.add_argument("out_dir", type=Path)
    rebuild.add_argument(
        "--source",
        type=Path,
        default=Path.home() / ".cache" / "nasbench" / "alpaca_data.json",
        help="pinned alpaca_data.json (downloaded here if missing)",
    )
    args = parser.parse_args(argv)
    if args.command == "verify":
        names = ["train.json", "tokenizer.json"] + (["validation.json"] if args.heldout else [])
        for name in names:
            read_verified(args.data_dir / name)
            print(f"{name}: OK")
    elif args.command == "cache":
        for split in ("train", "dev"):
            print(f"{split}: {len(load_examples(args.data_dir, split))} conversations")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, blob in build_splits(fetch_alpaca(args.source)).items():
            (args.out_dir / name).write_bytes(blob)
            ok = hashlib.sha256(blob).hexdigest() == SHA256[name]
            print(f"{name}: {'OK' if ok else 'MISMATCH'}")
            if not ok:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
