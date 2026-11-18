"""Codex CLI 0.167.1 (`codex exec` + Stop hook) through the nasbench gateway.

Harbor: `--agent-import-path nasbench.agents.codex:NasCodex -m openai/gpt-6-astra`
(or `openrouter/<slug>` for a cross pair over OpenRouter's Responses endpoint).
"""

from __future__ import annotations

import json
import shlex
from typing import override

import toml
from harbor.agents.installed.codex import Codex, CodexOptions
from harbor.environments.base import BaseEnvironment

from nasbench.agents.cli_config import (
    CODEX_SYSTEM_CONFIG_PATH,
    LOGS_DIR,
    WORKDIR,
    codex_config,
    codex_key_env,
    codex_overrides,
    gateway_base_url,
)
from nasbench.agents.episode import NasOptions, put_root_file
from nasbench.agents.native import NativeCliMixin

CODEX_HOME = "/home/agent/.codex"
_EXEC_FLAGS = (
    "--json --dangerously-bypass-approvals-and-sandbox --dangerously-bypass-hook-trust "
    "--skip-git-repo-check"
)


class NasCodexOptions(CodexOptions, NasOptions):
    """Harbor's Codex options plus the nasbench episode options."""


class NasCodex(NativeCliMixin, Codex):
    CLI_NAME = "Codex"
    CLI_BINARY = "codex"
    PINNED_VERSION = "0.167.1"
    OUTPUT_FILE = "codex.txt"

    options_model = NasCodexOptions

    _thread_id: str | None = None

    @property
    @override
    def nas_options(self) -> NasOptions:
        assert isinstance(self.options, NasCodexOptions)
        return self.options

    def _route_url(self) -> str:
        return gateway_base_url(
            self.nas_options.nas_gateway_url, "openai-responses", self.model_ref.route
        )

    @override
    def cli_env(self) -> dict[str, str]:
        key_env = codex_key_env(self.session.episode.agent_key, self.model_ref.route)
        return {"CODEX_HOME": CODEX_HOME} | key_env

    @override
    def cli_command(self, prompt_path: str, resume: bool) -> str:
        overrides = shlex.join(
            codex_overrides(
                model=self.model_ref.model,
                effort=self.nas_options.nas_effort,
                compact_tokens=self.nas_options.cli_compact_tokens,
            )
        )
        prompt = f"- < {shlex.quote(prompt_path)}"
        if resume and self._thread_id is not None:
            return f"codex exec resume {_EXEC_FLAGS} {overrides} {self._thread_id} {prompt}"
        return f"codex exec {_EXEC_FLAGS} {overrides} -C {WORKDIR} {prompt}"

    @override
    async def write_cli_config(self, environment: BaseEnvironment) -> None:
        ref = self.model_ref
        config = codex_config(
            model=ref.model,
            effort=self.nas_options.nas_effort,
            route=ref.route,
            base_url=self._route_url(),
            compact_tokens=self.nas_options.cli_compact_tokens,
        )
        await put_root_file(environment, CODEX_SYSTEM_CONFIG_PATH, toml.dumps(config))
        result = await environment.exec(f"mkdir -p {CODEX_HOME}")
        if result.return_code != 0:
            raise RuntimeError(f"could not create {CODEX_HOME}: {result.stderr}")

    @override
    async def can_resume(self, environment: BaseEnvironment) -> bool:
        if self._thread_id is None:
            result = await environment.exec(
                f"grep -m1 '\"thread.started\"' {LOGS_DIR}/{self.OUTPUT_FILE}"
            )
            if result.return_code == 0 and result.stdout:
                self._thread_id = str(json.loads(result.stdout)["thread_id"])
        return self._thread_id is not None

    @override
    async def after_segment(self, environment: BaseEnvironment) -> None:
        """Mirror the rollouts to /logs/agent/sessions, where Harbor converts them to ATIF."""
        await environment.exec(
            f"if [ -d {CODEX_HOME}/sessions ]; then mkdir -p {LOGS_DIR}/sessions && "
            f"cp -R {CODEX_HOME}/sessions/. {LOGS_DIR}/sessions/; fi"
        )
