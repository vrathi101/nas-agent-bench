"""The agent-facing SPEC.md and examples are generated from spec.py and stay in sync with it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nasbench.task import spec as S

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "harbor_tasks" / "_shared" / "docs"


def test_generated_docs_are_up_to_date() -> None:
    out = subprocess.run(
        [sys.executable, "scripts/gen_spec_docs.py", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("baseline.json", 27_144_960),
        ("syntax_tour.json", 9_832_961),
        ("plain_d192.json", 10_033_536),
    ],
)
def test_examples_validate(name: str, params: int) -> None:
    report = S.validate(S.loads((DOCS / "examples" / name).read_text()))
    assert report["ok"] and report["warnings"] == []
    assert report["params"] == params


def test_syntax_tour_uses_every_field() -> None:
    tour = json.loads((DOCS / "examples" / "syntax_tour.json").read_text())
    assert set(tour) == set(S.ROOT_KEYS)
    assert set().union(*tour["layers"]) == set(S.LAYER_KEYS)
    assert set().union(*tour["ffns"].values()) == set(S.FFN_KEYS)
    assert {None} < {layer["attn"] for layer in tour["layers"]}
    assert {None} < {layer["ffn"] for layer in tour["layers"]}


def test_docs_have_no_upstream_identifiers() -> None:
    for path in [DOCS / "SPEC.md", *sorted((DOCS / "examples").glob("*.json"))]:
        text = path.read_text().lower()
        for needle in ("11458944", "11,458,944", "c1bd3493", "nas-alpaca", "lakkapragada", "codex"):
            assert needle not in text, (path.name, needle)
