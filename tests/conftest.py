"""Shared test setup."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_heartbeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent setups in any test write their host heartbeats under the test's temporary
    directory, never into the reaper's (`~/.cache/nasbench/heartbeats`): a running reaper
    would otherwise try to close a test's fake episode on the deployed broker."""
    monkeypatch.setenv("NASBENCH_HEARTBEAT_DIR", str(tmp_path / "heartbeats"))


@pytest.fixture(autouse=True)
def _no_trial_phases() -> None:
    """The host's end-of-run phase registry (`hostlogs.TRIAL_PHASES`, process-wide) starts empty
    in every test: a Terminus-2 run leaves its trial in "harbor_teardown" for run_matrix to clear.
    """
    from nasbench.agents.hostlogs import TRIAL_PHASES

    TRIAL_PHASES.clear()
