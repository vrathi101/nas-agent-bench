"""The Modal app's declarations: shared names, deploy-time broker settings, pins, provenance."""

from __future__ import annotations

import json
from pathlib import Path

import nasbench.modal_app as modal_app
from nasbench.modal_support import names, provenance
from nasbench.modal_support.names import V2_CAP_ENV, V2_CAP_NAME_ENV
from nasbench.modal_support.service import task_limits


def test_shared_names_are_unchanged_for_the_production_app() -> None:
    """Renaming would orphan the deployed state (event log, keys, progress)."""
    assert names.APP_NAME == "nasbench"
    assert (names.STATE_DICT, names.KEYS_DICT, names.PROGRESS_DICT) == (
        "nasbench-state",
        "nasbench-keys",
        "nasbench-progress",
    )
    assert (names.STATE_VOLUME, names.GATEWAY_LOGS_VOLUME, names.GATEWAY_LABEL) == (
        "nasbench-state",
        "nasbench-gateway-logs",
        "nasbench-gateway",
    )


def test_broker_env_carries_the_frozen_v2_cap(tmp_path: Path) -> None:
    protocol = tmp_path / "FROZEN_PROTOCOL.json"
    assert modal_app.broker_env(protocol) == {}  # before the freeze: default limits
    protocol.write_text(json.dumps({"v2": {"cap": {"name": "plain_d128", "params": 5_902_592}}}))
    env = modal_app.broker_env(protocol)
    assert env == {V2_CAP_ENV: "5902592", V2_CAP_NAME_ENV: "plain_d128"}
    mincap = task_limits(env)["mincap"]
    assert (mincap.max_params, mincap.reference) == (5_902_592, "plain_d128")


def test_provenance_hashes_every_component(tmp_path: Path) -> None:
    hashes = provenance.code_hashes()
    assert set(hashes) == {*provenance.COMPONENTS, "modal_app", "roster"}
    assert provenance.drift(hashes, hashes) == []
    assert provenance.drift(None, hashes) == sorted(hashes)  # a broker too old to report it
    assert provenance.drift(hashes | {"task": "0" * 64}, hashes) == ["task"]
    # Raw bytes of every *.py file, so an est_seconds refit in spec.py changes the task hash.
    package = tmp_path / "nasbench"
    (package / "task").mkdir(parents=True)
    spec = package / "task" / "spec.py"
    spec.write_text("EST_STEP_S = 0.01\n")
    before = provenance.dir_sha256("task", package)
    spec.write_text("EST_STEP_S = 0.02\n")
    after = provenance.dir_sha256("task", package)
    assert after != before
    (package / "task" / "notes.txt").write_text("not code")  # only *.py files are hashed
    assert provenance.dir_sha256("task", package) == after


def test_no_modal_object_is_looked_up_by_a_literal_name() -> None:
    """faults-r1 F8: nasbench.scoring.admin hard-coded "nasbench", so a dev copy's scoring,
    calibration and fairness tools talked to production. Every by-name lookup of a Modal app,
    class, function, Dict, Volume or sandbox must take its name from a variable (the
    `nasbench.modal_support.names` constants, AGENT_APP_NAME, a batch's `modal_app`)."""
    import ast

    root = Path(__file__).resolve().parents[1]
    lookups = {"from_name", "lookup"}
    found: list[str] = []
    for path in sorted([*root.glob("nasbench/**/*.py"), *root.glob("scripts/*.py")]):
        tree = ast.parse(path.read_text(), str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            func = node.func
            name = func.attr
            if name == "aio" and isinstance(func.value, ast.Attribute):
                name = func.value.attr  # modal.X.from_name.aio(...)
            if name not in lookups or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.append(f"{path.relative_to(root)}:{node.lineno} {name}({first.value!r})")
    assert found == [], found
