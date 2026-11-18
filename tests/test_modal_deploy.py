"""scripts/deploy.py without Modal: refusals, the version guard, status retries, code checks."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import modal.exception
import pytest

from nasbench.modal_support.provenance import code_hashes

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"ANTHROPIC_API_KEY": "sk-a", "OPENAI_API_KEY": "sk-o", "OPENROUTER_API_KEY": "sk-r"}


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("deploy_script", ROOT / "scripts" / "deploy.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def deploy(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load()
    monkeypatch.setattr(module, "POLL_S", 0.0)
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(module, "git_state", lambda: ("abc123", False))
    return module


def _status(**overrides: Any) -> dict[str, Any]:
    status: dict[str, Any] = {
        "capacity": 4,
        "admin_slots": 0,
        "reserved_slots": 0,
        "busy": 0,
        "queued": 0,
        "n_events": 10,
        "open_episodes": [],
        "leader": {"epoch": 3, "is_leader": True},
        "tasks": {
            "minparams": {"max_params": 27_144_960, "inclusive": False},
            "mincap": {"max_params": 10_033_536, "inclusive": True},
        },
        "service": {"epoch": 3, "ticks": 5, "scheduler_stale": False, "code": code_hashes()},
    }
    return status | overrides


class FakeRemote:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = replies
        self.calls = 0

    def remote(self, op: str, payload: dict[str, Any]) -> Any:
        assert op == "status"
        self.calls += 1
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _fake_broker(monkeypatch: pytest.MonkeyPatch, module: ModuleType, remote: FakeRemote) -> None:
    class Broker:
        admin_op = remote

    def from_name(app: str, cls: str) -> Any:
        return Broker

    monkeypatch.setattr(module.modal.Cls, "from_name", from_name)


def no_recent_closes(now: float) -> list[str]:
    return []


def _no_deploy(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("must not deploy")


def test_refuses_unresolved_keys_dirty_trees_and_new_modal(
    deploy: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(deploy, "broker_status", _no_deploy)
    monkeypatch.setenv("OPENAI_API_KEY", "secret://vault/openai")
    monkeypatch.setattr(deploy, "git_state", lambda: ("abc123", True))
    monkeypatch.setattr(deploy, "modal_version_problem", lambda: "modal 1.7.0 cannot deploy")
    assert deploy.deploy(force=False, allow_dirty=False) == 2
    err = capsys.readouterr().err
    assert "OPENAI_API_KEY is an unresolved secret reference, not a key" in err
    assert "uncommitted changes" in err and "modal 1.7.0" in err
    assert "vault/openai" not in err  # key values are never printed


def test_modal_version_guard(deploy: ModuleType) -> None:
    assert deploy.modal_version_problem("1.6.4") is None
    assert deploy.modal_version_problem("1.7.0") is not None
    assert deploy.modal_version_problem("2.0.1") is not None


def test_deploy_tags_are_valid_modal_tags(deploy: ModuleType) -> None:
    """Modal rejects '+' (and anything but [A-Za-z0-9._-], at most 50 characters)."""
    for dirty in (False, True):
        tag = deploy.deploy_tag("c8566c5f1281", dirty)
        assert re.fullmatch(r"[A-Za-z0-9._-]{1,50}", tag), tag
    assert deploy.deploy_tag("c8566c5f1281", True) == "c8566c5f1281-dirty"


def test_refuses_to_redeploy_over_live_work(
    deploy: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(deploy, "modal_version_problem", lambda: None)
    monkeypatch.setattr(deploy, "broker_status", lambda: _status(open_episodes=["ep-1"], busy=1))
    import nasbench.modal_app

    monkeypatch.setattr(nasbench.modal_app.app, "deploy", _no_deploy)
    monkeypatch.setattr(deploy, "recently_closed", no_recent_closes)
    assert deploy.deploy(force=False, allow_dirty=False) == 2
    assert "refusing to redeploy: open episodes ['ep-1']" in capsys.readouterr().err


def test_refuses_to_redeploy_while_a_batch_settles_or_admin_slots_are_held(
    deploy: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """faults-r1 F4 (minor): production was redeployed during a batch's 120 s settle-and-collect
    window after its deadline."""
    import time

    import nasbench.modal_app

    monkeypatch.setattr(deploy, "modal_version_problem", lambda: None)
    monkeypatch.setattr(deploy, "broker_status", lambda: _status(admin_slots=2))
    monkeypatch.setattr(nasbench.modal_app.app, "deploy", _no_deploy)
    now = time.time()
    episodes = [
        {"episode_id": "ep-old", "closed_utc": "2026-01-01T00:00:00Z"},
        {"episode_id": "ep-new", "closed_utc": deploy.datetime.fromtimestamp(now - 60).isoformat()},
        {"episode_id": "ep-open", "closed_utc": None},
    ]
    recent = deploy.closed_within(episodes, now, deploy.SETTLE_S)
    assert recent == ["ep-new (60 s ago)"]
    monkeypatch.setattr(deploy, "recently_closed", lambda now: recent)  # pyright: ignore
    assert deploy.deploy(force=False, allow_dirty=False) == 2
    err = capsys.readouterr().err
    assert "admin_slots 2" in err and "closed less than 180 s ago: ep-new" in err


def test_git_state_reads_commit_and_dirty_paths(tmp_path: Path) -> None:
    real = _load().git_state

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "nasbench").mkdir()
    (tmp_path / "nasbench" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    commit, dirty = real(tmp_path)
    assert len(commit) == 12 and dirty is False
    (tmp_path / "scratch.txt").write_text("untracked elsewhere is fine")
    assert real(tmp_path)[1] is False
    (tmp_path / "nasbench" / "a.py").write_text("x = 2\n")
    assert real(tmp_path)[1] is True


def test_broker_status_retries_a_broker_being_replaced(
    deploy: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        modal.exception.ConnectionError("api"),
        {"ok": False, "status": 503, "error": "broker is being replaced; retry"},
        {"ok": True, "result": _status()},
    ]
    remote = FakeRemote(replies)
    _fake_broker(monkeypatch, deploy, remote)
    assert deploy.broker_status(timeout_s=60)["n_events"] == 10 and remote.calls == 3

    _fake_broker(monkeypatch, deploy, FakeRemote([{"ok": False, "status": 500, "error": "x"}]))
    with pytest.raises(deploy.DeployError):
        deploy.broker_status(timeout_s=60)


def test_waits_until_the_broker_runs_the_local_code(
    deploy: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _status(service={"epoch": 2})  # a container from before the deploy: no code hashes
    new = _status()
    remote = FakeRemote([{"ok": True, "result": old}, {"ok": True, "result": new}])
    _fake_broker(monkeypatch, deploy, remote)
    assert deploy.wait_for_code(code_hashes(), timeout_s=60) == new and remote.calls == 2

    _fake_broker(monkeypatch, deploy, FakeRemote([{"ok": True, "result": old}]))
    with pytest.raises(deploy.DeployError, match="still runs other code"):
        deploy.wait_for_code(code_hashes(), timeout_s=0)


def test_status_problems_catch_stale_schedulers_and_an_unfrozen_cap(
    deploy: ModuleType, tmp_path: Path
) -> None:
    assert deploy.status_problems(_status(), None) == []
    assert deploy.status_problems(_status(), 10_033_536) == []
    (problem,) = deploy.status_problems(_status(), 5_902_592)
    assert "!= frozen protocol cap 5,902,592" in problem
    stale = _status(service={"scheduler_stale": True, "last_tick_utc": "2026-11-13T00:00:00Z"})
    assert "scheduler is stale" in deploy.status_problems(stale, None)[0]
    protocol = tmp_path / "FROZEN_PROTOCOL.json"
    assert deploy.protocol_cap(protocol) is None
    protocol.write_text(json.dumps({"v2": {"cap": {"params": 5_902_592}}}))
    assert deploy.protocol_cap(protocol) == 5_902_592


def test_report_prints_limits_code_and_the_egress_mode(
    deploy: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(deploy, "gateway_url", lambda: "https://x--nasbench-gateway.modal.run")

    def healthy(url: str, timeout_s: float) -> dict[str, Any]:
        return {"ok": True}

    monkeypatch.setattr(deploy, "wait_healthy", healthy)
    monkeypatch.setattr(deploy, "protocol_cap", lambda: None)
    monkeypatch.setattr(deploy, "recently_closed", no_recent_closes)
    assert deploy.report(_status(), code_hashes()) == 0
    out = capsys.readouterr().out
    assert "mincap <= 10,033,536, minparams < 27,144,960" in out
    assert "= local checkout" in out and "D1 does not hold" not in out
    assert "egress    proxy (batch default)" in out  # the per-episode proxy is the design
    monkeypatch.setattr(deploy, "protocol_cap", lambda: 5_902_592)
    assert deploy.report(_status(), code_hashes()) == 1


def test_main_parses_flags(deploy: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    def fake(force: bool, allow_dirty: bool) -> int:
        seen.append((force, allow_dirty))
        return 0

    monkeypatch.setattr(deploy, "deploy", fake)
    monkeypatch.setattr(sys, "argv", ["deploy.py", "--force", "--allow-dirty"])
    assert deploy.main() == 0 and seen == [(True, True)]
