"""Exploratory agents (OpenCode, Pi), the exploratory image variant and mock-episode options."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext

from nasbench.agents import cli_config
from nasbench.agents.batch import BatchConfig
from nasbench.agents.episode import EpisodeSession, NasOptions
from nasbench.agents.matrix import agent_kwargs, plan_units, trial_config
from nasbench.agents.opencode import NasOpenCode
from nasbench.agents.pi import NasPi
from nasbench.agents.render import Sources, render
from tests.test_agents_loop import OPTIONS, FakeSandbox
from tests.test_agents_render import needs_upstream

# Calibrated noise facts of TASK.md (TaskText requires them).
NOISE = {"pair_sd": "0.0110", "pair_sd_lo": "0.0040", "pair_sd_hi": "0.0190", "rerun_sd": "0.0026"}

GW = "https://gw.example.modal.run"
AGENT_KWARGS: dict[str, Any] = {**OPTIONS, "nas_wallclock_sec": 122}


@pytest.fixture(autouse=True)
def _no_deadline_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    async def skip(self: EpisodeSession) -> None:
        return None

    monkeypatch.setattr(EpisodeSession, "wait_for_deadline", skip)


def _batch(**overrides: Any) -> BatchConfig:
    data: dict[str, Any] = {
        "batch": "unit",
        "task": "minparams",
        "wallclock_sec": 600,
        "slots": 1,
        "gateway_url": GW,
        "pilot": True,
        "text": {"placeholder": True, "rule": "paired_t20", "base_mean": "3.4231"}
        | {"base_sd": "0.0151", **NOISE},
        "cells": [{"agent": "opencode", "route": "anthropic", "model": "claude-haiku-5-5"}],
    }
    return BatchConfig.model_validate(data | overrides)


def test_opencode_config_pins_model_gateway_and_web_tools() -> None:
    config = cli_config.opencode_config(
        model="claude-haiku-5-5", route="anthropic", base_url=f"{GW}/anthropic"
    )
    assert config["model"] == config["small_model"] == "anthropic/claude-haiku-5-5"
    options = config["provider"]["anthropic"]["options"]
    assert options == {"baseURL": f"{GW}/anthropic/v1", "apiKey": "{env:NAS_GATEWAY_KEY}"}
    assert config["permission"] == {"webfetch": "deny", "websearch": "deny"}
    assert config["provider"]["anthropic"]["models"]["claude-haiku-5-5"]["limit"]["output"] > 0
    env = cli_config.opencode_env("nbk_x")
    assert env["NAS_GATEWAY_KEY"] == "nbk_x"
    assert env["OPENCODE_DISABLE_MODELS_FETCH"] == env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"


def test_pi_models_json_uses_adaptive_thinking() -> None:
    models = cli_config.pi_models_json(
        model="claude-haiku-5-5", route="anthropic", base_url=f"{GW}/anthropic"
    )
    provider = models["providers"]["nasgw"]
    assert provider["baseUrl"] == f"{GW}/anthropic" and provider["apiKey"] == "$NAS_GATEWAY_KEY"
    assert provider["models"][0]["compat"] == {"forceAdaptiveThinking": True}


@pytest.mark.parametrize("build", [cli_config.opencode_config, cli_config.pi_models_json])
def test_exploratory_agents_are_anthropic_only(build: Any) -> None:
    with pytest.raises(ValueError, match="anthropic route only"):
        build(model="gpt-6-luna", route="openai", base_url=f"{GW}/openai/v1")


class OpenCodeSandbox(FakeSandbox):
    """Its output file names an OpenCode session once a segment has run."""

    async def exec(self, command: str, *args: Any, **kwargs: Any) -> ExecResult:
        if command.startswith("grep ") and self.segments:
            return ExecResult(stdout='"sessionID":"ses_abc123"', return_code=0)
        return await super().exec(command, *args, **kwargs)


def test_opencode_resumes_the_same_session(tmp_path: Path) -> None:
    agent = NasOpenCode(logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", **AGENT_KWARGS)
    sandbox = OpenCodeSandbox(version="1.19.5", exit_codes=[0], segment_s=0.2)
    asyncio.run(_setup_and_run(agent, sandbox))
    config = json.loads(sandbox.files[cli_config.OPENCODE_CONFIG_PATH])
    assert config["provider"]["anthropic"]["options"]["baseURL"] == f"{GW}/anthropic/v1"
    first, env = sandbox.segments[0]
    assert "--session" not in first and "--variant high" in first
    assert env["NAS_GATEWAY_KEY"].startswith("nbk_")
    assert "--session ses_abc123" in sandbox.segments[1][0]


def test_pi_continues_and_keeps_its_exit_code(tmp_path: Path) -> None:
    agent = NasPi(logs_dir=tmp_path, model_name="anthropic/claude-haiku-5-5", **AGENT_KWARGS)
    sandbox = FakeSandbox(version="1.5.2", exit_codes=[0], segment_s=0.2)
    asyncio.run(_setup_and_run(agent, sandbox))
    assert f"{cli_config.PI_AGENT_DIR}/models.json" in sandbox.files
    first, env = sandbox.segments[0]
    assert first.count("bash -o pipefail -c") == 1 and "--continue" not in first
    assert env["PI_CODING_AGENT_DIR"] == cli_config.PI_AGENT_DIR
    assert "--continue" in sandbox.segments[1][0]


async def _setup_and_run(agent: Any, sandbox: FakeSandbox) -> None:
    environment = cast(BaseEnvironment, sandbox)
    agent.session_id = "trial-x__agent"
    await agent.setup(environment)
    await agent.run("task", environment, AgentContext())


@needs_upstream
def test_exploratory_batches_get_the_image_variant(tmp_path: Path) -> None:
    batch = _batch()
    assert batch.text is not None
    summary = render(batch, tmp_path, batch.text)
    dockerfile = (Path(summary["task_dir"]) / "environment" / "Dockerfile").read_text()
    assert "opencode-ai@1.19.5" in dockerfile
    vendor = _batch(cells=[{"agent": "codex", "route": "openai", "model": "gpt-6-luna"}])
    summary = render(vendor, tmp_path / "vendor", batch.text, Sources())
    assert (
        "opencode-ai" not in (Path(summary["task_dir"]) / "environment" / "Dockerfile").read_text()
    )
    with pytest.raises(ValueError, match="separate batches"):
        _batch(
            cells=[
                {"agent": "opencode", "route": "anthropic", "model": "claude-haiku-5-5"},
                {"agent": "claude-code", "route": "anthropic", "model": "claude-haiku-5-5"},
            ]
        )


def test_mock_episodes_and_dev_app(tmp_path: Path) -> None:
    config = _batch(executor="mock", mock_factor=0.25, modal_app="nasbench-dev-x")
    proxy = "https://ta-01x-8000-abc.w.modal.host"
    kwargs = agent_kwargs(config, config.cells[0], proxy)
    assert kwargs["nas_executor"] == "mock" and kwargs["nas_mock_factor"] == 0.25
    (unit,) = plan_units(config)
    trial = trial_config(config, unit, 1, tmp_path, tmp_path, proxy)
    assert trial.environment.kwargs["app_name"] == "nasbench-dev-x"
    with pytest.raises(ValueError):
        _batch(modal_app="someone-elses-app")
    options = NasOptions.model_validate(OPTIONS | {"nas_wallclock_sec": 60} | kwargs)
    assert options.episode_meta() == {"executor": "mock", "mock_factor": 0.25}
    gpu = NasOptions.model_validate(OPTIONS | {"nas_wallclock_sec": 60})
    assert gpu.episode_meta() == {}
