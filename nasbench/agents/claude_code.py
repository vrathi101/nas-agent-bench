"""Claude Code 2.1.322 through the nasbench gateway, kept working until the deadline.

Harbor: `--agent-import-path nasbench.agents.claude_code:NasClaudeCode -m anthropic/claude-opus-5-5`
(or `openrouter/<slug>` for a cross pair over OpenRouter's Anthropic endpoint).
"""

from __future__ import annotations

import json
import shlex
import uuid
from pathlib import Path
from typing import Any, override

from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
from harbor.environments.base import BaseEnvironment

from nasbench.agents.adaptations import cache_ttl
from nasbench.agents.cli_config import (
    CLAUDE_CONFIG_DIR,
    CLAUDE_MANAGED_SETTINGS_PATH,
    claude_env,
    claude_key_env,
    claude_managed_settings,
    gateway_base_url,
)
from nasbench.agents.episode import NasOptions, put_root_file
from nasbench.agents.native import NativeCliMixin


class NasClaudeCodeOptions(ClaudeCodeOptions, NasOptions):
    """Harbor's Claude Code options plus the nasbench episode options."""


class NasClaudeCode(NativeCliMixin, ClaudeCode):
    CLI_NAME = "Claude Code"
    CLI_BINARY = "claude"
    PINNED_VERSION = "2.1.322"
    OUTPUT_FILE = "claude-code.txt"

    options_model = NasClaudeCodeOptions

    def __init__(self, logs_dir: Path, *args: Any, **kwargs: Any) -> None:
        super().__init__(logs_dir, *args, **kwargs)
        self._claude_session_id = str(uuid.uuid4())

    @property
    @override
    def nas_options(self) -> NasOptions:
        assert isinstance(self.options, NasClaudeCodeOptions)
        return self.options

    def _route_url(self) -> str:
        return gateway_base_url(
            self.nas_options.nas_gateway_url, "anthropic-messages", self.model_ref.route
        )

    @override
    def cli_env(self) -> dict[str, str]:
        ref = self.model_ref
        env = claude_env(
            model=ref.model,
            effort=self.nas_options.nas_effort,
            base_url=self._route_url(),
            compact_tokens=self.nas_options.cli_compact_tokens,
            cache_ttl=cache_ttl(ref.model, self.nas_options.nas_cache_ttl),
        )
        return env | claude_key_env(self.session.episode.agent_key, ref.route)

    @override
    def cli_command(self, prompt_path: str, resume: bool) -> str:
        session = (
            f"--resume {self._claude_session_id}"
            if resume
            else f"--session-id {self._claude_session_id}"
        )
        return (
            "claude -p --verbose --output-format stream-json "
            f"--model {shlex.quote(self.model_ref.model)} "
            f"--effort {shlex.quote(self.nas_options.nas_effort)} "
            f"--dangerously-skip-permissions {session} < {shlex.quote(prompt_path)}"
        )

    @override
    async def write_cli_config(self, environment: BaseEnvironment) -> None:
        settings = claude_managed_settings(
            model=self.model_ref.model,
            effort=self.nas_options.nas_effort,
            base_url=self._route_url(),
            compact_tokens=self.nas_options.cli_compact_tokens,
            cache_ttl=cache_ttl(self.model_ref.model, self.nas_options.nas_cache_ttl),
        )
        await put_root_file(
            environment, CLAUDE_MANAGED_SETTINGS_PATH, json.dumps(settings, indent=2)
        )
        result = await environment.exec(f"mkdir -p {CLAUDE_CONFIG_DIR}/projects")
        if result.return_code != 0:
            raise RuntimeError(f"could not create {CLAUDE_CONFIG_DIR}: {result.stderr}")

    @override
    async def can_resume(self, environment: BaseEnvironment) -> bool:
        result = await environment.exec(
            f"ls {CLAUDE_CONFIG_DIR}/projects/*/{self._claude_session_id}.jsonl"
        )
        return result.return_code == 0
