"""OpenCode 1.19.5 through the nasbench gateway (exploratory cell, DESIGN D7).

Harbor: `--agent-import-path nasbench.agents.opencode:NasOpenCode -m anthropic/claude-haiku-5-5`.
`opencode run` ends with the model's turn and has no stop hook, so every turn end is a CLI exit
that the resume loop continues in the same session (shared template and idle backoff).
Needs the exploratory image variant (harbor_tasks/_shared/environment/Dockerfile.exploratory).
"""

from __future__ import annotations

import json
import re
import shlex
from typing import override

from harbor.agents.installed.opencode import OpenCode, OpenCodeOptions
from harbor.environments.base import BaseEnvironment

from nasbench.agents.cli_config import (
    LOGS_DIR,
    OPENCODE_CONFIG_PATH,
    OPENCODE_DATA_DIR,
    gateway_base_url,
    opencode_config,
    opencode_env,
)
from nasbench.agents.episode import NasOptions, put_root_file
from nasbench.agents.native import NativeCliMixin

_SESSION_RE = re.compile(r'"sessionID":"(ses_[A-Za-z0-9]+)"')


class NasOpenCodeOptions(OpenCodeOptions, NasOptions):
    """Harbor's OpenCode options plus the nasbench episode options."""


class NasOpenCode(NativeCliMixin, OpenCode):
    CLI_NAME = "OpenCode"
    CLI_BINARY = "opencode"
    PINNED_VERSION = "1.19.5"
    OUTPUT_FILE = "opencode.txt"  # Harbor converts this JSON event stream into ATIF

    options_model = NasOpenCodeOptions

    _opencode_session: str | None = None

    @property
    @override
    def nas_options(self) -> NasOptions:
        assert isinstance(self.options, NasOpenCodeOptions)
        return self.options

    @override
    def cli_env(self) -> dict[str, str]:
        return opencode_env(self.session.episode.agent_key)

    @override
    def cli_command(self, prompt_path: str, resume: bool) -> str:
        session = (
            f"--session {self._opencode_session} " if resume and self._opencode_session else ""
        )
        return (
            "opencode run --format=json --thinking --dangerously-skip-permissions "
            f"-m {shlex.quote('anthropic/' + self.model_ref.model)} "
            f"--variant {shlex.quote(self.nas_options.nas_effort)} {session}"
            f'-- "$(cat {shlex.quote(prompt_path)})" < /dev/null'
        )

    @override
    async def write_cli_config(self, environment: BaseEnvironment) -> None:
        ref = self.model_ref
        base_url = gateway_base_url(
            self.nas_options.nas_gateway_url, "anthropic-messages", ref.route
        )
        config = opencode_config(model=ref.model, route=ref.route, base_url=base_url)
        await put_root_file(environment, OPENCODE_CONFIG_PATH, json.dumps(config, indent=2))
        result = await environment.exec(f"mkdir -p {OPENCODE_DATA_DIR}")
        if result.return_code != 0:
            raise RuntimeError(f"could not create {OPENCODE_DATA_DIR}: {result.stderr}")

    @override
    async def can_resume(self, environment: BaseEnvironment) -> bool:
        if self._opencode_session is None:
            result = await environment.exec(
                f'grep -m1 -o \'"sessionID":"ses_[A-Za-z0-9]*"\' {LOGS_DIR}/{self.OUTPUT_FILE}'
            )
            match = _SESSION_RE.search(result.stdout or "")
            if match:
                self._opencode_session = match.group(1)
        return self._opencode_session is not None
