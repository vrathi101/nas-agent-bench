"""Pi 1.5.2 (`@earendil-works/pi-coding-agent`) through the nasbench gateway (exploratory cell).

Harbor: `--agent-import-path nasbench.agents.pi:NasPi -m anthropic/claude-haiku-5-5`.
`pi --print` ends with the model's turn and has no stop hook, so every turn end is a CLI exit
that the resume loop continues (`--continue`, the shared template and idle backoff).
Needs the exploratory image variant (harbor_tasks/_shared/environment/Dockerfile.exploratory).
"""

from __future__ import annotations

import json
import shlex
from typing import override

from harbor.agents.installed.pi import Pi, PiOptions
from harbor.environments.base import BaseEnvironment

from nasbench.agents.cli_config import (
    PI_AGENT_DIR,
    PI_PROVIDER,
    PI_SESSIONS_DIR,
    gateway_base_url,
    pi_env,
    pi_models_json,
)
from nasbench.agents.episode import NasOptions, put_root_file
from nasbench.agents.native import NativeCliMixin

# Per-token deltas grow the log by megabytes per minute; Harbor's Pi agent drops them too.
_DROP_DELTAS = 'grep --line-buffered -v \'"type":"message_update"\''


class NasPiOptions(PiOptions, NasOptions):
    """Harbor's Pi options plus the nasbench episode options."""


class NasPi(NativeCliMixin, Pi):
    CLI_NAME = "Pi"
    CLI_BINARY = "pi"
    PINNED_VERSION = "1.5.2"
    OUTPUT_FILE = "pi.txt"  # Harbor converts this event stream and the sessions into ATIF

    options_model = NasPiOptions

    @property
    @override
    def nas_options(self) -> NasOptions:
        assert isinstance(self.options, NasPiOptions)
        return self.options

    @override
    def cli_env(self) -> dict[str, str]:
        return pi_env(self.session.episode.agent_key)

    @override
    def cli_command(self, prompt_path: str, resume: bool) -> str:
        pi = (
            f"pi --print --mode json --offline --no-extensions --session-dir {PI_SESSIONS_DIR} "
            f"{'--continue ' if resume else ''}--provider {PI_PROVIDER} "
            f"--model {shlex.quote(self.model_ref.model)} "
            f"--thinking {shlex.quote(self.nas_options.nas_effort)} "
            f'-- "$(cat {shlex.quote(prompt_path)})" < /dev/null | {_DROP_DELTAS}'
        )
        # pipefail keeps Pi's exit code; timeout(1) signals the whole pipeline at the deadline.
        return f"bash -o pipefail -c {shlex.quote(pi)}"

    @override
    async def write_cli_config(self, environment: BaseEnvironment) -> None:
        ref = self.model_ref
        base_url = gateway_base_url(
            self.nas_options.nas_gateway_url, "anthropic-messages", ref.route
        )
        result = await environment.exec(f"mkdir -p {PI_AGENT_DIR} {PI_SESSIONS_DIR}")
        if result.return_code != 0:
            raise RuntimeError(f"could not create the Pi directories: {result.stderr}")
        models = pi_models_json(model=ref.model, route=ref.route, base_url=base_url)
        await put_root_file(
            environment, f"{PI_AGENT_DIR}/models.json", json.dumps(models, indent=2)
        )

    @override
    async def can_resume(self, environment: BaseEnvironment) -> bool:
        result = await environment.exec(f"ls {PI_SESSIONS_DIR}/*.jsonl")
        return result.return_code == 0
