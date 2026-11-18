"""Gemini CLI 0.68.0 through the nasbench gateway (Gemini API route), working until the deadline.

Harbor: `--agent-import-path nasbench.agents.gemini_cli:NasGeminiCli -m gemini/gemini-4-carbon`.
Unlike Harbor's GeminiCli this never reinstalls the CLI and never rewrites the user settings:
the harness settings are merged into the root-owned system overrides file.
"""

from __future__ import annotations

import json
import shlex
import uuid
from pathlib import Path
from typing import Any, override

from harbor.agents.installed.gemini_cli import GeminiCli, GeminiCliOptions
from harbor.environments.base import BaseEnvironment

from nasbench.agents.cli_config import (
    GEMINI_MAIN_ALIAS,
    GEMINI_SYSTEM_SETTINGS_PATH,
    LOGS_DIR,
    gateway_base_url,
    gemini_env,
    gemini_system_settings,
    merge_settings,
)
from nasbench.agents.episode import NasOptions, put_root_file
from nasbench.agents.native import NativeCliMixin

GEMINI_CHATS_GLOB = "/home/agent/.gemini/tmp/*/chats"


class NasGeminiCliOptions(GeminiCliOptions, NasOptions):
    """Harbor's Gemini CLI options plus the nasbench episode options."""


class NasGeminiCli(NativeCliMixin, GeminiCli):
    CLI_NAME = "Gemini CLI"
    CLI_BINARY = "gemini"
    PINNED_VERSION = "0.68.0"
    OUTPUT_FILE = "gemini-cli.txt"

    options_model = NasGeminiCliOptions

    def __init__(self, logs_dir: Path, *args: Any, **kwargs: Any) -> None:
        super().__init__(logs_dir, *args, **kwargs)
        self._gemini_session_id = str(uuid.uuid4())

    @property
    @override
    def nas_options(self) -> NasOptions:
        assert isinstance(self.options, NasGeminiCliOptions)
        return self.options

    @override
    def cli_env(self) -> dict[str, str]:
        base_url = gateway_base_url(
            self.nas_options.nas_gateway_url, "gemini", self.model_ref.route
        )
        return gemini_env(key=self.session.episode.agent_key, base_url=base_url)

    @override
    def cli_command(self, prompt_path: str, resume: bool) -> str:
        session = (
            f"--resume {self._gemini_session_id}"
            if resume
            else f"--session-id {self._gemini_session_id}"
        )
        return (
            f"gemini --approval-mode yolo -o stream-json -m {GEMINI_MAIN_ALIAS} {session} "
            f'-p "$(cat {shlex.quote(prompt_path)})" < /dev/null'
        )

    @override
    async def write_cli_config(self, environment: BaseEnvironment) -> None:
        ours = gemini_system_settings(
            model=self.model_ref.model,
            effort=self.nas_options.nas_effort,
            compact_tokens=self.nas_options.cli_compact_tokens,
        )
        existing = await environment.exec(f"cat {GEMINI_SYSTEM_SETTINGS_PATH}", user="root")
        base: dict[str, Any] = (
            json.loads(existing.stdout) if existing.return_code == 0 and existing.stdout else {}
        )
        merged = merge_settings(base, ours)
        await put_root_file(environment, GEMINI_SYSTEM_SETTINGS_PATH, json.dumps(merged, indent=2))

    @override
    async def can_resume(self, environment: BaseEnvironment) -> bool:
        prefix = self._gemini_session_id[:8]
        result = await environment.exec(f"ls {GEMINI_CHATS_GLOB}/session-*-{prefix}*.jsonl")
        return result.return_code == 0

    @override
    async def after_segment(self, environment: BaseEnvironment) -> None:
        """Copy the session transcript to where Harbor converts it into ATIF."""
        prefix = self._gemini_session_id[:8]
        await environment.exec(
            f"for f in {GEMINI_CHATS_GLOB}/session-*-{prefix}*.jsonl; do "
            f'[ -f "$f" ] && cp "$f" {LOGS_DIR}/gemini-cli.trajectory.jsonl; done; true'
        )
