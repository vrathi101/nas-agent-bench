"""Hashes of the code a process actually runs, by component (stdlib only, Python 3.10).

The deployed broker reports `code_hashes()` of its own mounted package in `admin status`
(`service.code`), so a deploy or a batch can check that the containers run the local checkout:
the broker and the gateway ship in one deploy and one package mount, and the sandbox gets the
local `nasbench/task/spec.py` as `nasbench_spec`, so equal `task` hashes mean the CLI and the
broker validate specs with the same code.

These are raw byte hashes (sorted `*.py`, `name\\0bytes\\0`, like the trainer's task_code_hash
but without its masking of spec.py's EST_* coefficients): an est_seconds refit changes what the
broker accepts, so it must show up here. Use `nasbench.task.train.task_code_hash()` for the
trainer provenance that scoring pairs runs on.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]  # the nasbench package
COMPONENTS = ("task", "broker", "gateway", "modal_support", "cli")
ROSTER_FILES = ("roster.py", "roster.toml")


def dir_sha256(name: str, package: Path = PACKAGE) -> str:
    """sha256 over the sorted `*.py` files of one package directory."""
    digest = hashlib.sha256()
    for path in sorted((package / name).glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def code_hashes(package: Path = PACKAGE) -> dict[str, str]:
    """Component -> dir_sha256, plus `modal_app` (the app declaration itself) and `roster` (the
    model roster and its loader: the gateway's prices, pins and effort mapping)."""
    hashes = {name: dir_sha256(name, package) for name in COMPONENTS}
    app_file = package / "modal_app.py"
    if app_file.exists():
        hashes["modal_app"] = hashlib.sha256(app_file.read_bytes()).hexdigest()
    roster = [package / name for name in ROSTER_FILES if (package / name).exists()]
    if roster:
        digest = hashlib.sha256()
        for path in roster:
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
        hashes["roster"] = digest.hexdigest()
    return hashes


def drift(deployed: object, local: dict[str, str] | None = None) -> list[str]:
    """Components whose deployed hash differs from the local one (all of them if `deployed` is
    not a hash map, e.g. a broker too old to report its code)."""
    local = code_hashes() if local is None else local
    if not isinstance(deployed, dict):
        return sorted(local)
    return sorted(name for name, digest in local.items() if deployed.get(name) != digest)
