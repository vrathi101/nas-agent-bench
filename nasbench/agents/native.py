"""Shared continuation mixin for the vendor CLIs (Claude Code, Codex, Gemini CLI).

Subclasses provide the CLI-specific pieces (config files, environment, command line, how to tell
whether the session can be resumed); the mixin owns the episode lifecycle and the loop that keeps
the same session working until the deadline. It never writes to `AgentContext`: Harbor fills
token/cost totals from the CLI transcripts only while the context is still empty.
"""

from __future__ import annotations

import asyncio
import re
import shlex
import time
from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, override

from harbor.agents.agent_auth_resolution import ResolvedModelConnection
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from nasbench.agents.cli_config import LOGS_DIR, WORKDIR
from nasbench.agents.continuation import (
    EXEC_SLACK_S,
    KILL_GRACE_S,
    LOST_EXIT_CODE,
    MIN_SEGMENT_S,
    OUTAGE_WAIT_S,
    RENDER_TIMEOUT_S,
    HostNas,
    QuickExitCounter,
    SegmentRecord,
    describe_exit,
    error_exit,
    fallback_continuation_text,
    idle_backoff_s,
    resume_prefix,
    wrap_segment,
)
from nasbench.agents.episode import EpisodeSession, NasOptions
from nasbench.agents.models import ModelRef

if TYPE_CHECKING:
    from harbor.agents.installed.base import BaseInstalledAgent

    _Base = BaseInstalledAgent
else:
    _Base = object

MAX_TRANSPORT_FAILURES = 3  # consecutive failed sandbox execs = the sandbox is gone
SEGMENT_PATTERN = f"^timeout -s INT -k {KILL_GRACE_S} "  # cmdline of a running segment (pgrep -f)
SEGMENT_POLL_S = 15.0


class SandboxLostError(RuntimeError):
    """The sandbox stopped answering; the episode is an infra failure."""


class NativeCliMixin(_Base):
    """Mix in before the Harbor agent class: `class NasCodex(NativeCliMixin, Codex)`."""

    CLI_NAME: ClassVar[str]  # shown in the resume prefix, e.g. "Claude Code"
    CLI_BINARY: ClassVar[str]
    PINNED_VERSION: ClassVar[str]
    OUTPUT_FILE: ClassVar[str]  # file in /logs/agent that receives the CLI's stdout and stderr
    # Harbor resolves no provider credentials or inference hosts for these agents: the episode key
    # is created at setup and the sandbox may reach only the gateway.
    MODEL_CONNECTION = None

    _episode_session: EpisodeSession | None = None

    @property
    @abstractmethod
    def nas_options(self) -> NasOptions: ...

    @abstractmethod
    def cli_env(self) -> dict[str, str]:
        """Environment of every CLI segment (includes the episode key)."""

    @abstractmethod
    def cli_command(self, prompt_path: str, resume: bool) -> str:
        """The CLI invocation for one segment, reading its prompt from `prompt_path`."""

    @abstractmethod
    async def write_cli_config(self, environment: BaseEnvironment) -> None:
        """Write the root-owned CLI settings (runs once, at setup)."""

    @abstractmethod
    async def can_resume(self, environment: BaseEnvironment) -> bool:
        """Whether the CLI has a session transcript to resume (else start a fresh session)."""

    async def after_segment(self, environment: BaseEnvironment) -> None:
        """Copy CLI state Harbor converts into an ATIF trajectory to /logs/agent (optional)."""

    @classmethod
    @override
    def resolve_model_connection_config(
        cls,
        model_name: str | None,
        resolve_env: Callable[..., tuple[str, str] | None],
        **kwargs: Any,
    ) -> ResolvedModelConnection:
        return ResolvedModelConnection()

    @classmethod
    @override
    def check_model_credentials(cls, connection: Any, **kwargs: Any) -> None:
        return None

    @property
    def model_ref(self) -> ModelRef:
        if not self.model_name:
            raise ValueError("a model name of the form <route>/<model> is required")
        return ModelRef.parse(self.model_name)

    @property
    def session(self) -> EpisodeSession:
        if self._episode_session is None:
            raise RuntimeError("setup() has not created the episode")
        return self._episode_session

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """The CLIs are preinstalled and pinned in the image; never install over the network."""
        result = await environment.exec(f"{self.CLI_BINARY} --version")
        found = parse_semver(result.stdout or "") if result.return_code == 0 else None
        if found != self.PINNED_VERSION:
            raise RuntimeError(
                f"{self.CLI_BINARY} {self.PINNED_VERSION} is not installed in the image "
                f"(found {found!r}); rebuild the task image"
            )
        self._version = found

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        await super().setup(environment)
        session = EpisodeSession(
            options=self.nas_options,
            model=self.model_ref,
            agent_name=self.name(),
            logs_dir=self.logs_dir,
            logger=self.logger,
        )
        trial_name = (self.session_id or str(self.context_id)).removesuffix("__agent")
        await session.open(environment, trial_name=trial_name)
        self._episode_session = session
        try:
            await self.write_cli_config(environment)
        except BaseException:
            await session.close(environment, "setup_failed")
            raise

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        reason = "error"
        try:
            text = await self.session.write_task(environment, instruction)
            await self._run_until_deadline(environment, text)
            await self.session.wait_for_deadline()
            reason = "deadline"
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        except SandboxLostError:
            reason = "sandbox_lost"
            raise
        finally:
            await self.session.close(environment, reason)

    async def _run_until_deadline(self, environment: BaseEnvironment, instruction: str) -> None:
        message, source = instruction, "instruction"
        quick_exits = QuickExitCounter()
        transport_failures = 0
        index = 0
        while (left := self.session.seconds_left()) > MIN_SEGMENT_S:
            resume = index > 0 and await self.can_resume(environment)
            prompt_path = await self.session.put_prompt(environment, message, index)
            command = wrap_segment(
                self.cli_command(prompt_path, resume),
                int(left),
                f"{LOGS_DIR}/{self.OUTPUT_FILE}",
                WORKDIR,
            )
            started = time.time()
            return_code: int | None = None
            error: str | None = None
            try:
                result = await environment.exec(
                    command,
                    env=self.cli_env(),
                    timeout_sec=int(left) + KILL_GRACE_S + EXEC_SLACK_S,
                )
                return_code = result.return_code
                transport_failures = 0
            except Exception as exc:  # Modal transport errors; the CLI may still be running
                error = f"{type(exc).__name__}: {exc}"[:500]
                transport_failures += 1
                await self._wait_for_segment_exit(environment)
            try:
                await self.after_segment(environment)
            except Exception as exc:
                self.logger.warning("after_segment failed: %s", exc)
            record = SegmentRecord(
                index=index,
                resumed=resume,
                started_unix=started,
                ended_unix=time.time(),
                return_code=return_code,
                seconds_left_at_end=self.session.seconds_left(),
                resume_text_source=source,
                error=error,
            )
            record.append_to(self.session.nas_dir / "segments.jsonl")
            if transport_failures >= MAX_TRANSPORT_FAILURES:
                raise SandboxLostError(error or "sandbox exec failed")
            index += 1
            if self.session.seconds_left() <= MIN_SEGMENT_S:
                break
            message, source = await self._resume_message(
                environment, describe_exit(return_code), record, quick_exits
            )
            # The broker's clock decides too: a host clock behind it would otherwise resume a CLI
            # whose hook already allows the stop, again and again (fairness-r3 FR3-10).
            broker_left = await self._host_nas().seconds_left()
            if broker_left is not None and broker_left <= MIN_SEGMENT_S:
                break

    async def _wait_for_segment_exit(self, environment: BaseEnvironment) -> None:
        """After losing the exec stream, never start a second CLI next to one still running."""
        while self.session.seconds_left() > 0:
            try:
                result = await environment.exec(f"pgrep -f {shlex.quote(SEGMENT_PATTERN)}")
            except Exception:
                return  # the caller counts transport failures
            if result.return_code != 0:
                return
            await asyncio.sleep(SEGMENT_POLL_S)

    def _host_nas(self) -> HostNas:
        """The episode's `nas` ops from the host (the fallback's idle rule and backoff)."""
        return HostNas(self.session.options.nas_gateway_url, self.session.episode.agent_key)

    async def _resume_message(
        self,
        environment: BaseEnvironment,
        reason: str,
        segment: SegmentRecord,
        quick_exits: QuickExitCounter,
    ) -> tuple[str, str]:
        """The shared continuation text from `nas hook --render-resume`, which applies the idle
        backoff, or the outage rule after an error exit or a failed model call (fairness-r3
        FR3-2: the exit code goes to the hook)."""
        code = LOST_EXIT_CODE if segment.return_code is None else segment.return_code
        command = (
            f"nas hook --render-resume --agent {shlex.quote(self.CLI_NAME)} "
            f"--reason {shlex.quote(reason)} --exit-code {code}"
        )
        try:
            result = await environment.exec(command, timeout_sec=RENDER_TIMEOUT_S)
            if result.return_code == 0 and (result.stdout or "").strip():
                quick_exits.reset()  # the hook keeps the streak; the fallback starts over
                return result.stdout or "", "nas"
            self.logger.warning("nas hook --render-resume failed: %s", result.stderr)
        except Exception as exc:
            self.logger.warning("nas hook --render-resume failed: %s", exc)
        # The hook's rules on the host: the outage rule after an error exit or a failed model
        # call, else the idle rule (the segment's wall time minus its LLM seconds).
        llm_s, last_failed = await self._host_nas().llm_status(segment.started_unix)
        left = max(0.0, self.session.seconds_left() - MIN_SEGMENT_S)
        if error_exit(segment.return_code) or last_failed is True:
            delay = min(OUTAGE_WAIT_S, left)  # the idle streak stays as it was
        else:
            streak = quick_exits.update(segment.duration_s - (llm_s or 0.0))
            delay = min(idle_backoff_s(streak), left)
        if delay > 0:
            await self._host_nas().backoff_wait(delay)  # a job finishing ends it early
        text = fallback_continuation_text(
            resume_prefix(self.CLI_NAME, reason, failed_calls=last_failed is True),
            self.session.episode.deadline_unix,
            time.time(),
        )
        return text, "fallback"


_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+)")


def parse_semver(text: str) -> str:
    """First `X.Y.Z` in a `--version` output (e.g. `codex-cli 0.167.1`)."""
    match = _VERSION_RE.search(text)
    return match.group(1) if match else text.strip()
