"""Leak scan of rendered task directories: anything that could reveal the upstream answer.

Flags: candidate C's parameter count (11458944 / 11,458,944), its hash prefix
(c1bd3493) and name, the words nas-alpaca / lakkapragada, every upstream proposal name and
architecture hash (from upstream experiments/cuda/*proposals*), and any JSON spec with candidate
C's shape (d_model 192, 37 layer applications). The instruction (TASK.md text) is also checked for
mentions of Codex, Anish or "candidate C". minparams tasks must not mention the plain d192 / d128
models (V2's cap candidates; candidate C has d_model 192): TASK_LITERALS. CLI: scripts/leak_scan.py.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_UPSTREAM = REPO / "upstream" / "nas-alpaca"
STATIC_LITERALS = ("11458944", "11,458,944", "c1bd3493", "nas-alpaca", "lakkapragada")
INSTRUCTION_REGEXES = (r"\bcodex\b", r"\banish\b", r"\bcandidate c\b")
INSTRUCTION_FILES = ("instruction.md", "TASK.md")
HASH_PREFIX_LEN = 12
MIN_NAME_LEN = 15  # shorter upstream names ("Candidate C") are generic; see INSTRUCTION_REGEXES
_HEX_RUN = re.compile(rf"[0-9a-f]{{{HASH_PREFIX_LEN},}}")
_HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
C_SHAPE = (192, 37)  # (d_model, layer applications) of candidate C
TASK_LITERALS: dict[str, tuple[str, ...]] = {
    "minparams": (
        "plain_d1",
        "plain-d1",
        "d_model 192",
        "d_model=192",
        '"d_model": 192',
        "d_model 128",
        "d_model=128",
        '"d_model": 128',
    ),
    "mincap": (),
}


@dataclass(frozen=True)
class Hit:
    path: Path
    pattern: str
    context: str

    def __str__(self) -> str:
        return f"{self.path}: {self.pattern!r} in ...{self.context}..."


@dataclass(frozen=True)
class Patterns:
    literals: tuple[str, ...]  # lowercase substrings
    hash_prefixes: frozenset[str]  # lowercase hex, HASH_PREFIX_LEN long

    def for_task(self, task: str) -> Patterns:
        """These patterns plus the task's own forbidden literals."""
        return Patterns(
            literals=(*self.literals, *TASK_LITERALS[task]), hash_prefixes=self.hash_prefixes
        )


def upstream_patterns(upstream: Path) -> Patterns:
    """Proposal names and architecture hashes from the upstream search, plus the static list."""
    cuda = upstream / "experiments" / "cuda"
    files = sorted(cuda.glob("*proposals*/*.json")) + sorted(cuda.glob("candidate-c/*.json"))
    if not files:
        raise FileNotFoundError(f"no upstream proposals under {cuda}; pass --upstream")
    sys.path.insert(0, str(upstream))
    try:
        architecture_hash = importlib.import_module("nas.cuda_minparams_search").architecture_hash
    finally:
        sys.path.remove(str(upstream))
    names: set[str] = set()
    hashes: set[str] = set()
    for path in files:
        record = json.loads(path.read_text())
        if not isinstance(record, dict):
            continue
        names.update(_names(record))
        hashes.update(_architecture_ids(record))
        if "frame" in record and "spec" in record:
            hashes.add(architecture_hash(record["frame"], record["spec"]))
    literals = {*STATIC_LITERALS, *(n.lower() for n in names if len(n) >= MIN_NAME_LEN)}
    prefixes = frozenset(h[:HASH_PREFIX_LEN] for h in hashes)
    return Patterns(literals=tuple(sorted(literals)), hash_prefixes=prefixes)


def _names(record: dict[str, Any]) -> Iterator[str]:
    for value in (record.get("name"), record.get("label"), (record.get("spec") or {}).get("name")):
        if isinstance(value, str):
            yield value


def _architecture_ids(record: dict[str, Any]) -> Iterator[str]:
    """Upstream architecture hashes a record names (its parents, or candidate C's id)."""
    for value in [*(record.get("parents") or []), record.get("architecture_id")]:
        if isinstance(value, str) and _HEX64.fullmatch(value):
            yield value


def _context(text: str, start: int, length: int) -> str:
    return text[max(0, start - 30) : start + length + 30].replace("\n", " ")


def scan_text(text: str, path: Path, patterns: Patterns, instruction: bool) -> list[Hit]:
    lower = text.lower()
    hits = [
        Hit(path, literal, _context(text, index, len(literal)))
        for literal in patterns.literals
        if (index := lower.find(literal)) >= 0
    ]
    for run in _HEX_RUN.finditer(lower):
        token = run.group()
        for offset in range(len(token) - HASH_PREFIX_LEN + 1):
            if token[offset : offset + HASH_PREFIX_LEN] in patterns.hash_prefixes:
                hits.append(Hit(path, "upstream hash", _context(text, run.start(), len(token))))
                break
    if instruction:
        for regex in INSTRUCTION_REGEXES:
            if match := re.search(regex, lower):
                hits.append(Hit(path, regex, _context(text, match.start(), len(match.group()))))
    return hits


def scan_spec_shape(data: Any, path: Path) -> list[Hit]:
    """Flag a JSON spec with candidate C's width and depth."""
    if not isinstance(data, dict) or not isinstance(data.get("layers"), list):
        return []
    layers: list[Any] = data["layers"]
    loops = [layer.get("loop", 1) for layer in layers if isinstance(layer, dict)]
    applications = sum(loop for loop in loops if isinstance(loop, int))
    if (data.get("d_model"), applications) == C_SHAPE:
        return [Hit(path, "candidate C shape", f"d_model 192 with {applications} applications")]
    return []


def iter_files(root: Path) -> Iterable[Path]:
    return (p for p in sorted(root.rglob("*")) if p.is_file())


def scan(root: Path, patterns: Patterns) -> list[Hit]:
    hits: list[Hit] = []
    for path in iter_files(root):
        text = path.read_bytes().decode("utf-8", errors="ignore")
        hits += scan_text(text, path, patterns, instruction=path.name in INSTRUCTION_FILES)
        if path.suffix == ".json":
            try:
                hits += scan_spec_shape(json.loads(text), path)
            except ValueError:
                pass
    return hits
