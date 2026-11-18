"""Deadline continuation shared by every agent (DESIGN sections 8 and 9.2).

The episode never ends before its deadline. In-session, the CLI's Stop/AfterAgent hook
(`nas hook --format X`) refuses early stops. If the CLI exits anyway (hook bypassed, crash, API
error, non-zero exit), the host resumes the same session with the shared continuation text from
`nas hook --render-resume`, which also applies the idle backoff. Each CLI segment runs as
`setsid -w timeout -s INT -k 60 <seconds_left> <cli>`, so the deadline is enforced inside the
sandbox even if the Harbor host dies; nothing kills the agent's process group between segments,
so its background jobs survive a resume.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

KILL_GRACE_S = 60  # SIGINT at the deadline, SIGKILL this much later
MIN_SEGMENT_S = 120  # stops are allowed in the last 120 s, so no new segment starts then
RENDER_TIMEOUT_S = 660  # `nas hook --render-*` may sleep up to 540 s of idle backoff
EXEC_SLACK_S = 120  # host-side exec timeout beyond the in-sandbox deadline
# timeout(1) sent its signal: 124. A CLI is resumed only with time left, so a 137 there is a
# SIGKILL from elsewhere (the kernel's OOM killer, a kill), not the deadline's (harden-r3: a killed
# Claude Code was told "it was stopped by the harness").
TIMEOUT_EXIT_CODES = (124,)
# Signals that really end CLIs (128 + N). Other codes above 128 are the CLI's own exit codes,
# e.g. Gemini CLI exits 144 after an API error.
_KILL_SIGNALS = {
    1: "SIGHUP",
    2: "SIGINT",
    3: "SIGQUIT",
    6: "SIGABRT",
    9: "SIGKILL",
    11: "SIGSEGV",
    15: "SIGTERM",
}


def wrap_segment(cli_command: str, seconds_left: int, output_path: str, workdir: str) -> str:
    """Shell command running one CLI segment with an in-sandbox deadline.

    `-w` makes setsid wait (it forks when it is already a process-group leader). Output is
    appended to a file rather than piped, so detached agent jobs never hold the exec open.
    """
    return (
        f"cd {shlex.quote(workdir)} && "
        f"setsid -w timeout -s INT -k {KILL_GRACE_S} {max(1, seconds_left)} "
        f"{cli_command} >> {shlex.quote(output_path)} 2>&1"
    )


def describe_exit(return_code: int | None) -> str:
    """The `{REASON}` of the resume prefix ("<agent> exited (<reason>) and was restarted ...")."""
    if return_code is None:
        return "the harness lost contact with it"
    if return_code in TIMEOUT_EXIT_CODES:
        return "it was stopped by the harness"
    if return_code - 128 in _KILL_SIGNALS:
        return f"killed by {_KILL_SIGNALS[return_code - 128]}"
    return f"exit code {return_code}"


def idle_backoff_s(streak: int) -> float:
    """min(540, 60 * 2^(k-1)) s for the k-th consecutive quick stop; 0 when k = 0."""
    return 0.0 if streak <= 0 else float(min(540, 60 * 2 ** (streak - 1)))


# The outage rule (fairness-r3 FR3-2; the same values as `nas.OUTAGE_WAIT_S` and
# `nas.NORMAL_EXIT_CODES`, which the hook applies): a CLI exit with an error, or a stop right after
# a failed model call, waits a fixed OUTAGE_WAIT_S (job long-polls) and leaves the idle streak as
# it was. 0, 124 (timeout at the deadline), 130 (SIGINT) and 143 (SIGTERM) are not errors.
OUTAGE_WAIT_S = 30.0
NORMAL_EXIT_CODES = frozenset({0, 124, 130, 143})
LOST_EXIT_CODE = -1  # passed to the hook for a segment whose exit the host never saw


def error_exit(return_code: int | None) -> bool:
    """Whether a segment's exit was an error (a lost exec counts as one)."""
    return return_code is None or return_code not in NORMAL_EXIT_CODES


TERMINUS_PREFIX = "task_complete is ignored until the deadline."


def resume_prefix(agent: str, reason: str, failed_calls: bool = False) -> str:
    """The resume prefix; after failed model calls it says so (fairness-r3 FR3-2: a crash is
    not an idle stop, and the message must not suggest one)."""
    if failed_calls:
        return (
            f"{agent} exited ({reason}) after failed model calls and was restarted in the same "
            "session."
        )
    return f"{agent} exited ({reason}) and was restarted in the same session."


def fallback_continuation_text(prefix: str, deadline_unix: float, now: float) -> str:
    """Used only when `nas hook --render-*` fails (e.g. the nas CLI itself is broken).

    Mirrors `render_continuation` in nasbench/cli/nas.py with the status unavailable.
    """
    minutes = max(0, int((deadline_unix - now) // 60))

    def hm(unix: float) -> str:
        return datetime.fromtimestamp(unix, tz=UTC).strftime("%H:%M")

    return "\n".join(
        [
            f"[nas harness, automatic message] {prefix} It is {hm(now)} UTC. "
            f"{minutes // 60}h{minutes % 60:02d}m remain until the deadline "
            f"({hm(deadline_unix)} UTC). The episode does not end when you end your turn; it ends "
            "only at the deadline, and no human will reply before then.",
            "Status: not available right now (run `nas info`).",
            "Continue working on the task in /work/TASK.md. To wait for jobs, run `nas wait` "
            "instead of ending your turn.",
        ]
    )


@dataclass(frozen=True)
class SegmentRecord:
    """One CLI invocation, appended to `<logs_dir>/nas/segments.jsonl`."""

    index: int
    resumed: bool
    started_unix: float
    ended_unix: float
    return_code: int | None
    seconds_left_at_end: float
    resume_text_source: str  # "nas" | "fallback" | "instruction"
    error: str | None = None

    @property
    def duration_s(self) -> float:
        return self.ended_unix - self.started_unix

    def append_to(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(asdict(self)) + "\n")


class QuickExitCounter:
    """Counts consecutive segments with less than `quick_s` of work (for the fallback backoff
    only): pass the segment's wall time minus its LLM seconds, the hook's rule (fairness-r1 F3),
    or its wall time when the LLM seconds are unknown."""

    def __init__(self, quick_s: float = 30.0) -> None:
        self.quick_s = quick_s
        self.streak = 0

    def update(self, work_s: float) -> int:
        self.streak = self.streak + 1 if work_s < self.quick_s else 0
        return self.streak

    def reset(self) -> None:
        self.streak = 0


HOST_POLL_S = 55  # one `wait` long-poll (the broker caps it at 55 s)
HOST_POLL_SLACK_S = 30.0  # the HTTP timeout beyond the poll, as the CLI's


class HostNas:
    """The episode's `nas` ops from the Harbor host, for the fallbacks when `nas hook` fails in
    the sandbox: the same gateway endpoints and episode key the CLI uses, so the fallback's
    idle rule and backoff are the hook's (fairness-r1 F3)."""

    def __init__(
        self, gateway_url: str, key: str, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._url = gateway_url.rstrip("/") + "/nas/v1/"
        self._headers = {"Authorization": f"Bearer {key}", "User-Agent": "nasbench-host/1"}
        self._transport = transport

    async def _post(self, op: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
            response = await client.post(self._url + op, json=payload, headers=self._headers)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"{op}: expected an object")
        return dict(data)  # pyright: ignore[reportUnknownArgumentType]

    async def llm_status(self, since: float) -> tuple[float | None, bool | None]:
        """The episode's LLM seconds since `since` and whether its last LLM call since then
        failed with a fault (None for what the gateway does not answer)."""
        try:
            response = await self._post("llm_seconds", {"since": since}, 10.0)
        except Exception:
            return None, None
        value, failed = response.get("llm_seconds"), response.get("last_llm_failed")
        seconds = float(value) if isinstance(value, int | float) else None
        return seconds, failed if isinstance(failed, bool) else None

    async def llm_seconds(self, since: float) -> float | None:
        """The episode's LLM seconds since `since` (None if the gateway does not answer)."""
        return (await self.llm_status(since))[0]

    async def seconds_left(self) -> float | None:
        """The broker's seconds left in the episode (`info`; None if it does not answer)."""
        try:
            value = (await self._post("info", {}, 10.0)).get("seconds_left")
        except Exception:
            return None
        return float(value) if isinstance(value, int | float) else None

    async def backoff_wait(
        self, seconds: float, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    ) -> tuple[float, bool]:
        """Up to `seconds` as job long-polls: True as soon as a job finishes (`nas.backoff_wait`);
        any failure sleeps out the rest."""
        start = time.monotonic()
        end = start + seconds
        while (left := end - time.monotonic()) > 0:
            poll = min(HOST_POLL_S, int(left))
            if poll < 1:
                await sleep(left)
                break
            try:
                payload = {"all": False, "timeout": poll}
                response = await self._post("wait", payload, poll + HOST_POLL_SLACK_S)
            except Exception:
                await sleep(max(0.0, end - time.monotonic()))
                break
            if response.get("finished"):
                return time.monotonic() - start, True
            if not response.get("pending"):
                await sleep(min(poll, max(0.0, end - time.monotonic())))
        return time.monotonic() - start, False


def seconds_left(deadline_unix: float, now: float | None = None) -> float:
    return deadline_unix - (time.time() if now is None else now)
