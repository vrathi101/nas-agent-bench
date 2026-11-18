"""The episode lifecycle shared by every nasbench Harbor agent.

`setup()` creates the episode from the Harbor host (idempotent by trial name), writes
`/etc/nas/env` root-owned inside the sandbox and starts the host heartbeat. `run()` writes
`/work/TASK.md` with the episode's deadline filled in. When the run ends for any reason the host
closes the episode (lock the final, cancel jobs, revoke its keys) exactly once.

Credentials (`tracks.key_mode`; hardening key split): a common-track episode gets two keys, the
sandbox's nas-only key, written to `/etc/nas/env`, and an LLM-only key for the host's model
calls, which stays on `Episode.llm_key` in this process's memory (never uploaded, executed,
logged or written); every other track gets one combined key, written to `/etc/nas/env` as
before.

The host's own records (`episode.jsonl`, Terminus-2's `terminus.jsonl`, a native CLI's
`segments.jsonl`, the hook log copied at close) go to `<trial>/host/nas/`, never into
`<trial>/agent/`, which Harbor overwrites with the sandbox's world-writable `/logs/agent` after
the run (security-r7 SEC-R7-1; `nasbench.agents.hostlogs`).

Everything the host fetches from the sandbox at the end is agent-controlled and bounded
(hardening round 8): the hook log is staged by root with one no-follow, size-capped read
(`HOOK_STAGE_SCRIPT`, HOOK_LOG_MAX_BYTES) and downloaded under a timeout (security-r8 SEC-R8-1:
an unbounded hook log filled the host's disk, a symlink raced into staging was followed as
root); Terminus-2's pane log is swapped out of `/logs/agent` and a capped copy put in its place
before Harbor packs and extracts that directory on the host's event loop (`stage_pane_log`;
SEC-R8-2). Each cut or refusal is recorded in `episode.jsonl` (`hook_log`, `pane_log`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import stat
import tempfile
import time
from datetime import UTC
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from harbor.environments.base import BaseEnvironment
from pydantic import BaseModel, Field, model_validator

from nasbench.agents import adaptations
from nasbench.agents.adaptations import common_limits, effort_rung
from nasbench.agents.admin import Episode, EpisodeRequest, make_admin
from nasbench.agents.cli_config import (
    COMPACT_TOKENS,
    MIN_COMPACT_TOKENS,
    WORKDIR,
    CacheTTL,
)
from nasbench.agents.continuation import seconds_left
from nasbench.agents.heartbeat import HeartbeatWriter
from nasbench.agents.hostlogs import copy_trajectories, host_dir_for, write_manifest
from nasbench.agents.models import ModelRef
from nasbench.agents.tracks import ContextPolicy, key_mode
from nasbench.modal_support.egress import (
    CANARY_HOST,
    CHECK_PATH,
    HARNESS_UA,
    SANDBOX_CHECK,
    EgressMode,
    evaluate_sandbox_check,
)
from nasbench.roster import RosterError

NAS_ENV_PATH = "/etc/nas/env"
TASK_MD_PATH = f"{WORKDIR}/TASK.md"
HOOK_LOG_PATH = "/tmp/nas-hook-log.jsonl"  # written by `nas hook` (cli contract)
# Root-only staging copy of the hook log at close (security-r7 SEC-R7-4).
HOOK_STAGING_DIR = "/var/lib/nas-harness"
HOOK_LOG_NAME = "nas-hook-log.jsonl"
# The hook log is advisory (`adaptations.IDLE_RULE`): at most this much of it is staged and
# downloaded (security-r8 SEC-R8-1; the kept logs are under 15 KB, one 512-MB plant filled the
# host's disk at 70 MB/s).
HOOK_LOG_MAX_BYTES = 16 * 1024 * 1024
HOOK_STAGE_TIMEOUT_S = 60  # the root staging exec
HOOK_FETCH_TIMEOUT_S = 60.0  # the host's download of the staged copy
HOOK_COLLECT_TIMEOUT_S = 150.0  # the whole advisory fetch at close
# The staging, as root, in one exec with the sandbox's python3 in isolated mode (-I: no cwd,
# no PYTHON* variables, no user site, so nothing the agent wrote is imported): one open that
# refuses a symlink (O_NOFOLLOW) and never blocks (O_NONBLOCK: a FIFO), a regular file only
# (fstat on that descriptor: no check-then-copy race), copied into a fresh 0600 file of a
# root-only directory (O_EXCL | O_NOFOLLOW), at most `cap` bytes (security-r8 SEC-R8-1: 65 of
# 400 `test -L` + `cp --no-dereference` runs staged a raced symlink, which the download then
# followed as root to a root-only file and to /dev/zero).
HOOK_STAGE_SCRIPT = """\
import errno, os, stat, sys
src, folder, name, cap = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(folder, 0o700, exist_ok=True)
st = os.lstat(folder)
if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
    print("HOOK_REFUSED staging directory")
    sys.exit(0)
os.chmod(folder, 0o700)
dst = os.path.join(folder, name)
try:
    os.unlink(dst)
except FileNotFoundError:
    pass
try:
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY)
except FileNotFoundError:
    print("HOOK_ABSENT")
    sys.exit(0)
except OSError as exc:
    print("HOOK_REFUSED " + errno.errorcode.get(exc.errno or 0, "error"))
    sys.exit(0)
st = os.fstat(fd)
if not stat.S_ISREG(st.st_mode):
    print("HOOK_REFUSED not a regular file")
    sys.exit(0)
out = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
copied = 0
while copied < cap:
    chunk = os.read(fd, min(1 << 20, cap - copied))
    if not chunk:
        break
    view = memoryview(chunk)
    while view:
        view = view[os.write(out, view):]
    copied += len(chunk)
more = copied >= cap and bool(os.read(fd, 1))
os.close(out)
print("HOOK_STAGED %d %d %d" % (copied, int(more), st.st_size))
"""
# Terminus-2's pane log (Harbor's TmuxSession `pipe-pane`, `/logs/agent/terminus_2.pane`, owned
# by the agent user): nothing in nasbench reads it, and Harbor packs `/logs/agent` as root and
# extracts the archive synchronously on the host's one event loop, which the void rule counts
# against every overlapping episode (security-r8 SEC-R8-2: an 8-GB sparse pane packed in 44 s,
# a 4-GB extraction froze the loop 9.5 s). At the end of the run the host moves the sandbox's
# directory aside and leaves a fresh root-owned `/logs/agent` holding a capped copy: the first
# PANE_LOG_HEAD_BYTES and the last PANE_LOG_TAIL_BYTES (the kept panes are under 700 KB).
SANDBOX_AGENT_LOGS = "/logs/agent"  # Harbor's EnvironmentPaths.agent_dir
PANE_LOG_NAME = "terminus_2.pane"  # hostlogs.TERMINUS_SANDBOX_LOGS
PANE_LOG_HEAD_BYTES = 8 * 1024 * 1024
PANE_LOG_TAIL_BYTES = 8 * 1024 * 1024
PANE_STAGE_TIMEOUT_S = 120
SANDBOX_AGENT_USER = "agent"  # the task image's non-root user (DESIGN 8)
# As root, in one exec (python3 -I, as HOOK_STAGE_SCRIPT): if `/logs` is not a root-owned
# directory closed to other writers, the agent user's processes are stopped first (else it
# could recreate `/logs/agent` between the rename and the mkdir); rename(2) moves the
# directory (or a symlink in its place) without following it; the pane is opened no-follow,
# non-blocking, regular files only, and copied with a marker where bytes were left out.
PANE_STAGE_SCRIPT = """\
import errno, json, os, stat, subprocess, sys
logs, name, user = sys.argv[1], sys.argv[2], sys.argv[5]
head, tail = int(sys.argv[3]), int(sys.argv[4])
out = {"original_size": None, "bytes": 0, "truncated": False, "refused": None, "killed": False}
parent = os.path.dirname(logs)
st = os.lstat(parent)
if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o022:
    subprocess.run(["pkill", "-KILL", "-u", user], check=False, capture_output=True)
    out["killed"] = True
moved, n = logs + ".sandbox", 0
while os.path.lexists(moved):
    n += 1
    moved = "%s.sandbox.%d" % (logs, n)
if os.path.lexists(logs):
    os.rename(logs, moved)
os.mkdir(logs, 0o755)
os.chmod(logs, 0o755)
try:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
    fd = os.open(os.path.join(moved, name), flags)
except FileNotFoundError:
    fd, out["refused"] = None, "absent"
except OSError as exc:
    fd, out["refused"] = None, errno.errorcode.get(exc.errno or 0, "error")
if fd is not None and not stat.S_ISREG(os.fstat(fd).st_mode):
    fd, out["refused"] = None, "not a regular file"
if fd is not None:
    size = os.fstat(fd).st_size
    out["original_size"] = size
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    dst = os.open(os.path.join(logs, name), flags, 0o644)

    def copy(limit):
        done = 0
        while done < limit:
            chunk = os.read(fd, min(1 << 20, limit - done))
            if not chunk:
                break
            view = memoryview(chunk)
            while view:
                view = view[os.write(dst, view):]
            done += len(chunk)
        return done

    if size > head + tail:
        kept = copy(head)
        marker = "\\n[... nasbench: %d bytes of the pane log left out ...]\\n"
        os.write(dst, (marker % (size - head - tail)).encode())
        os.lseek(fd, size - tail, os.SEEK_SET)
        kept += copy(tail)
        out["truncated"] = True
    else:
        kept = copy(head + tail)
    out["bytes"] = kept
    os.close(dst)
print("PANE_STAGED " + json.dumps(out))
"""
DEADLINE_TOKEN = "@@DEADLINE_UTC@@"  # left in instruction.md by scripts/render_task.py
PROMPT_DIR = "/tmp/nas"


class NasOptions(BaseModel):
    """Episode options every nasbench agent accepts as Harbor agent kwargs (`--ak nas_x=...`)."""

    nas_task: Literal["minparams", "mincap"] = Field(description="Task variant.")
    nas_wallclock_sec: int = Field(
        gt=0, description="Episode length; the deadline is set at setup."
    )
    nas_slots: int = Field(default=4, ge=1, le=4, description="GPU slots of the episode.")
    nas_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] = Field(
        default="high", description="Reasoning effort (also pinned by the gateway)."
    )
    nas_gateway_url: str = Field(
        description="What the sandbox uses as the gateway URL: the episode's egress proxy "
        "(https://<tunnel host>) or, with nas_egress=direct, the gateway itself."
    )
    nas_gateway_host: str = Field(
        default="", description="The gateway's own host (checked unreachable with proxy egress)."
    )
    nas_egress: EgressMode = Field(
        default="proxy",
        description="'proxy': nas_gateway_url is the per-episode egress proxy, and setup refuses "
        "to start the agent unless the sandbox check passes (SEC-1). 'direct': the gateway's own "
        "URL (pilots only; the check is recorded, not enforced).",
    )
    nas_admin: str = Field(description="'modal', 'fake' or the broker devserver URL.")
    nas_label: str = Field(default="", description="Free-form episode label.")
    nas_batch: str = Field(default="", description="Batch name (run manifest).")
    nas_pilot: bool = Field(
        default=True,
        description="Pilot episode (excluded from results; recorded in the episode meta). "
        "run_matrix passes the batch's `pilot`; anything launched otherwise counts as a pilot.",
    )
    nas_executor: Literal["gpu", "mock"] = Field(
        default="gpu", description="'mock' runs jobs as CPU mock jobs (soak tests, no H100)."
    )
    nas_mock_factor: float = Field(
        default=1.0, gt=0, le=10, description="Mock jobs sleep est_seconds x this factor."
    )
    nas_context_policy: ContextPolicy = Field(
        default="native",
        description="'native': each vendor CLI compacts at its own default; 'equal': at "
        "nas_compact_tokens. Terminus-2 always uses nas_compact_tokens. run_matrix passes the "
        "cell's track policy (UX-3: vendor CLIs native, common track equal).",
    )
    nas_compact_tokens: int = Field(
        default=COMPACT_TOKENS,
        # Pilots that check compaction go down to 30K (soak-r3 SOAK-R3-2); Claude Code refuses a
        # window under 100K itself (`cli_config.claude_env`), so only its "equal" cells need more.
        ge=MIN_COMPACT_TOKENS,
        le=900_000,
        description="Common context compaction trigger, in prompt tokens.",
    )
    nas_cache_ttl: CacheTTL = Field(
        default="1h",
        description="Anthropic prompt-cache TTL of Claude Code and Terminus-2 (Claude models): "
        "'1h' outlives the longest `nas wait` (540 s); '5m' is the API default. One-hour cache "
        "writes cost 2x base input instead of 1.25x.",
    )

    @model_validator(mode="after")
    def _egress_needs_gateway_host(self) -> NasOptions:
        if self.nas_egress == "proxy" and not self.nas_gateway_host:
            raise ValueError("nas_egress=proxy needs nas_gateway_host (the gateway's own host)")
        return self

    @property
    def cli_compact_tokens(self) -> int | None:
        """The vendor CLIs' compaction trigger: None keeps each CLI's default."""
        return self.nas_compact_tokens if self.nas_context_policy == "equal" else None

    def episode_meta(self) -> dict[str, Any]:
        """Executor selection for the broker's `create_episode` meta (mock episodes only)."""
        if self.nas_executor == "gpu":
            return {}
        return {"executor": "mock", "mock_factor": self.nas_mock_factor}


def format_deadline(episode: Episode) -> str:
    return episode.deadline_utc.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def nas_env_file(gateway_url: str, episode: Episode) -> str:
    """`/etc/nas/env` in the format the `nas` CLI reads (cli -> harbor contract). It holds the
    sandbox's key (`agent_key`), never the host's LLM-only key."""
    deadline = episode.deadline_utc.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (
        "# Written by the nasbench harness at episode start. Do not edit.\n"
        f"NAS_GATEWAY_URL={gateway_url.rstrip('/')}\n"
        f"NAS_KEY={episode.agent_key}\n"
        f"NAS_DEADLINE_UTC={deadline}\n"
        f"NAS_WORKDIR={WORKDIR}\n"
    )


async def put_root_file(
    environment: BaseEnvironment, path: str, content: str, mode: str = "0644"
) -> None:
    """Write a root-owned file inside the sandbox (the agent user cannot modify it)."""
    with tempfile.TemporaryDirectory(prefix="nasbench-") as tmp:
        local = Path(tmp) / "file"
        local.write_text(content)
        await environment.upload_file(local, path)
    quoted = shlex.quote(path)
    result = await environment.exec(
        f"chown root:root {quoted} && chmod {mode} {quoted}", user="root"
    )
    if result.return_code != 0:
        raise RuntimeError(f"could not set ownership of {path}: {result.stderr}")


EGRESS_CHECK_ATTEMPTS = 3
EGRESS_CHECK_RETRY_S = 15.0


class EgressCheckError(RuntimeError):
    """The agent sandbox can reach more than the episode's egress proxy (SEC-1)."""


async def check_sandbox_egress(environment: BaseEnvironment, options: NasOptions) -> dict[str, Any]:
    """Run SANDBOX_CHECK inside the sandbox as the agent user; returns raw results and verdicts."""
    await put_root_file(environment, CHECK_PATH, SANDBOX_CHECK)
    gateway_host = options.nas_gateway_host or urlsplit(options.nas_gateway_url).hostname or ""
    command = " ".join(
        shlex.quote(part)
        for part in (
            "python3",
            CHECK_PATH,
            options.nas_gateway_url,
            gateway_host,
            CANARY_HOST,
            HARNESS_UA,
        )
    )
    result = await environment.exec(command, user="agent", timeout_sec=180)
    raw: dict[str, Any]
    try:
        parsed = json.loads(result.stdout or "")
        raw = parsed if isinstance(parsed, dict) else {"error": f"not an object: {parsed!r}"}
    except json.JSONDecodeError:
        raw = {"error": f"exit {result.return_code}: {(result.stderr or '')[:500]}"}
    checks = evaluate_sandbox_check(raw, options.nas_egress) if "error" not in raw else {}
    return {
        "mode": options.nas_egress,
        "egress_url": options.nas_gateway_url,
        "results": raw,
        "checks": checks,
        "ok": bool(checks) and all(checks.values()),
    }


def _parse_hook_staging(stdout: str) -> tuple[str, list[str]]:
    """The staging script's verdict line: ("staged", [bytes, more, size]), ("absent", []),
    ("refused", [reason]) or ("failed", [])."""
    line = next((x.strip() for x in reversed(stdout.splitlines()) if x.startswith("HOOK_")), "")
    if line == "HOOK_ABSENT":
        return "absent", []
    if line.startswith("HOOK_REFUSED"):
        return "refused", [line.removeprefix("HOOK_REFUSED").strip() or "refused"]
    parts = line.split()
    if len(parts) == 4 and parts[0] == "HOOK_STAGED" and all(p.isdigit() for p in parts[1:]):
        return "staged", parts[1:]
    return "failed", []


async def _fetch_hook_log(
    environment: BaseEnvironment, nas_dir: Path, record: dict[str, Any]
) -> None:
    staged = f"{HOOK_STAGING_DIR}/{HOOK_LOG_NAME}"
    command = " ".join(
        [
            "cd / && python3 -I -c",
            shlex.quote(HOOK_STAGE_SCRIPT),
            shlex.quote(HOOK_LOG_PATH),
            shlex.quote(HOOK_STAGING_DIR),
            shlex.quote(HOOK_LOG_NAME),
            str(HOOK_LOG_MAX_BYTES),
        ]
    )
    result = await environment.exec(command, user="root", timeout_sec=HOOK_STAGE_TIMEOUT_S)
    verdict, values = _parse_hook_staging(result.stdout or "")
    if verdict == "absent":
        record["absent"] = True
        return
    if verdict != "staged":
        record["refused"] = values[0] if values else f"staging failed (exit {result.return_code})"
        return
    copied, more, size = int(values[0]), values[1] == "1", int(values[2])
    record |= {"original_size": size, "truncated": more or size > copied}
    # Checked again on the host's side before the download: a regular file within the cap.
    check = await environment.exec(
        f"stat -c '%F %s' {shlex.quote(staged)}", user="root", timeout_sec=30
    )
    kind, _, size_text = (check.stdout or "").strip().rpartition(" ")
    if (
        check.return_code != 0
        or kind not in ("regular file", "regular empty file")
        or not size_text.isdigit()
        or int(size_text) > HOOK_LOG_MAX_BYTES
    ):
        record["refused"] = f"staged copy is {(check.stdout or '').strip()[:80]!r}"
        return
    nas_dir.mkdir(parents=True, exist_ok=True)
    part = nas_dir / f"{HOOK_LOG_NAME}.part"
    try:
        await asyncio.wait_for(environment.download_file(staged, part), HOOK_FETCH_TIMEOUT_S)
        info = part.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > HOOK_LOG_MAX_BYTES:
            record["refused"] = f"downloaded {info.st_size} bytes, over the cap or not a file"
            return
        part.replace(nas_dir / HOOK_LOG_NAME)
        record["bytes"] = info.st_size
    finally:
        part.unlink(missing_ok=True)


async def collect_hook_log(
    environment: BaseEnvironment, nas_dir: Path, logger: logging.Logger
) -> dict[str, Any]:
    """Copy the sandbox's hook log into the host's `nas/` (security-r7 SEC-R7-1, SEC-R7-4;
    security-r8 SEC-R8-1): root stages at most HOOK_LOG_MAX_BYTES of it with one no-follow read
    (`HOOK_STAGE_SCRIPT`) into a root-only directory, the host checks the staged copy (a regular
    file within the cap) and downloads it under HOOK_FETCH_TIMEOUT_S into a temporary name,
    renamed into place only within the cap; the whole fetch is bounded by
    HOOK_COLLECT_TIMEOUT_S. Returns the `hook_log` record for `episode.jsonl` (bytes kept,
    `truncated`, the original size, why it was refused): every cut or refusal is recorded and
    the checker flags it (`hook_log_truncated`). The log itself is written by `nas hook` as the
    agent user: advisory (`adaptations.IDLE_RULE`)."""
    record: dict[str, Any] = {
        "event": "hook_log",
        "bytes": 0,
        "truncated": False,
        "original_size": None,
        "refused": None,
        "cap_bytes": HOOK_LOG_MAX_BYTES,
    }
    try:
        await asyncio.wait_for(
            _fetch_hook_log(environment, nas_dir, record), HOOK_COLLECT_TIMEOUT_S
        )
    except TimeoutError:
        record["refused"] = "timed out"
    except Exception as exc:
        record["refused"] = f"{type(exc).__name__}: {exc}"[:200]
    if record["refused"] is not None or record["truncated"]:
        logger.warning("hook log: %s", {k: v for k, v in record.items() if k != "event"})
    return record


async def stage_pane_log(environment: BaseEnvironment, logger: logging.Logger) -> dict[str, Any]:
    """Swap the sandbox's `/logs/agent` for a fresh root-owned directory holding a capped copy
    of Terminus-2's pane log (`PANE_STAGE_SCRIPT`; security-r8 SEC-R8-2), so Harbor's download
    of that directory (its `find`, `tar` and synchronous extraction on the host's event loop)
    handles one bounded file. Returns the `pane_log` record."""
    command = " ".join(
        [
            "cd / && python3 -I -c",
            shlex.quote(PANE_STAGE_SCRIPT),
            shlex.quote(SANDBOX_AGENT_LOGS),
            shlex.quote(PANE_LOG_NAME),
            str(PANE_LOG_HEAD_BYTES),
            str(PANE_LOG_TAIL_BYTES),
            shlex.quote(SANDBOX_AGENT_USER),
        ]
    )
    record: dict[str, Any] = {
        "event": "pane_log",
        "cap_bytes": PANE_LOG_HEAD_BYTES + PANE_LOG_TAIL_BYTES,
    }
    try:
        result = await asyncio.wait_for(
            environment.exec(command, user="root", timeout_sec=PANE_STAGE_TIMEOUT_S),
            PANE_STAGE_TIMEOUT_S + 30,
        )
        line = next(
            (
                x
                for x in reversed((result.stdout or "").splitlines())
                if x.startswith("PANE_STAGED ")
            ),
            None,
        )
        if line is None:
            stderr = (result.stderr or "").strip()[-200:]
            record["error"] = f"staging failed (exit {result.return_code}): {stderr}"
        else:
            staged = json.loads(line.removeprefix("PANE_STAGED "))
            if isinstance(staged, dict):
                record |= staged
    except Exception as exc:  # the sandbox may already be gone
        record["error"] = f"{type(exc).__name__}: {exc}"[:200]
    if record.get("error") or record.get("truncated") or record.get("killed"):
        logger.warning("pane log: %s", {k: v for k, v in record.items() if k != "event"})
    return record


class EpisodeSession:
    """One benchmark episode seen from the Harbor host."""

    def __init__(
        self,
        *,
        options: NasOptions,
        model: ModelRef,
        agent_name: str,
        logs_dir: Path,
        logger: logging.Logger,
    ) -> None:
        self.options = options
        self.model = model
        self.agent_name = agent_name
        self.logs_dir = logs_dir
        self.logger = logger
        self.admin = make_admin(options.nas_admin)
        self._episode: Episode | None = None
        self._heartbeat: HeartbeatWriter | None = None
        self._closed = False
        # Two keys for the common track (a nas-only sandbox key, an LLM-only host key).
        self.key_split = key_mode(agent_name) == "split"

    @property
    def episode(self) -> Episode:
        if self._episode is None:
            raise RuntimeError("the episode has not been created yet (setup() did not run)")
        return self._episode

    @property
    def host_dir(self) -> Path:
        """The host's own directory for this trial, `<trial>/host` (`hostlogs.host_dir_for`):
        outside `<trial>/agent`, which Harbor overwrites with the sandbox's `/logs/agent` after
        the run (security-r7 SEC-R7-1)."""
        return host_dir_for(self.logs_dir)

    @property
    def nas_dir(self) -> Path:
        """Host-side harness logs for this trial (`<trial>/host/nas`): written by the host only,
        never in the directory the sandbox's logs are synced into."""
        return self.host_dir / "nas"

    def seconds_left(self) -> float:
        return seconds_left(self.episode.deadline_unix)

    def cell_facts(self) -> dict[str, Any]:
        """Facts of this cell stamped on the episode's meta, so score rows and reports carry them
        without the roster at report time (fairness-r1 F4): where the pinned effort sits on the
        model's ladder, the common track's compaction trigger in prompt tokens, and its
        pre-compaction notice and terminal policy (2026-11-16)."""
        facts: dict[str, Any] = {}
        if self.agent_name == "terminus-2":
            facts["precompact_notice"] = True
            facts["terminal_ended_policy"] = adaptations.TERMINAL_ENDED_POLICY
            facts["terminal_restart_max"] = adaptations.TERMINAL_RESTART_MAX
        try:
            facts |= effort_rung(self.model.model, self.options.nas_effort)
            if self.agent_name == "terminus-2" and self.options.nas_context_policy == "equal":
                limits = common_limits(self.model.model, self.options.nas_compact_tokens)
                facts["compact_at"] = limits.compact_at
        except (KeyError, ValueError, RosterError):  # a model outside the roster (tests)
            pass
        return facts

    async def open(self, environment: BaseEnvironment, trial_name: str) -> Episode:
        # Harbor's Modal environment keeps its app name private; other environments have none.
        sandbox_app = getattr(environment, "_app_name", None)
        self._heartbeat = HeartbeatWriter(
            trial_name,
            environment.session_id,
            sandbox_app=sandbox_app if isinstance(sandbox_app, str) else None,
            # <trial>/agent is the agent's logs dir; absolute, since the reaper runs elsewhere
            trial_dir=str(self.logs_dir.parent.resolve()),
        )
        self._heartbeat.start()
        request = EpisodeRequest(
            task=self.options.nas_task,
            wallclock_sec=self.options.nas_wallclock_sec,
            slots=self.options.nas_slots,
            label=self.options.nas_label or f"{self.agent_name}:{self.model}",
            model=self.model.model,
            route=self.model.route,
            effort=self.options.nas_effort,
            idempotency_key=trial_name,
            key_split=self.key_split,
            meta={
                "agent": self.agent_name,
                "batch": self.options.nas_batch,
                "trial": trial_name,
                "pilot": self.options.nas_pilot,
                "context_policy": self.options.nas_context_policy,
                **self.cell_facts(),
                **self.options.episode_meta(),
            },
        )
        try:
            self._episode = await self.admin.create_episode(request)
        except BaseException:
            await self._heartbeat.stop(closed=True)
            raise
        self._heartbeat.update(
            episode_id=self._episode.episode_id, deadline_unix=self._episode.deadline_unix
        )
        self._write_record({"event": "created", "request": request.payload()})
        try:
            await put_root_file(
                environment, NAS_ENV_PATH, nas_env_file(self.options.nas_gateway_url, self.episode)
            )
            check: dict[str, Any] = {}
            for attempt in range(1, EGRESS_CHECK_ATTEMPTS + 1):
                check = await check_sandbox_egress(environment, self.options)
                self._write_record({"event": "egress_check", "attempt": attempt, **check})
                if check["ok"] or self.options.nas_egress == "direct":
                    break
                if attempt < EGRESS_CHECK_ATTEMPTS:  # e.g. the gateway restarting
                    await asyncio.sleep(EGRESS_CHECK_RETRY_S)
            if not check.get("ok"):
                failed = [name for name, ok in check["checks"].items() if not ok] or check
                if self.options.nas_egress == "proxy":
                    raise EgressCheckError(f"sandbox egress check failed: {failed}")
                self.logger.warning("direct egress (pilot only); egress check: %s", failed)
        except BaseException:
            await self.close(environment, "setup_failed")
            raise
        self.logger.info(
            "episode %s created; deadline %s", self.episode.episode_id, self.episode.deadline_utc
        )
        return self.episode

    def render(self, instruction: str) -> str:
        """Fill in the per-episode deadline left as a token by scripts/render_task.py."""
        return instruction.replace(DEADLINE_TOKEN, format_deadline(self.episode))

    async def write_task(self, environment: BaseEnvironment, instruction: str) -> str:
        """Write /work/TASK.md (root-owned, read-only) and commit it; returns the rendered text."""
        text = self.render(instruction)
        await put_root_file(environment, TASK_MD_PATH, text, mode="0444")
        result = await environment.exec(
            f"cd {WORKDIR} && git add TASK.md && git commit -q -m 'Add TASK.md'"
        )
        if result.return_code != 0:
            self.logger.warning("could not commit TASK.md: %s", result.stderr)
        return text

    async def put_prompt(self, environment: BaseEnvironment, text: str, index: int) -> str:
        path = f"{PROMPT_DIR}/prompt-{index:03d}.txt"
        await put_root_file(environment, path, text)
        return path

    async def wait_for_deadline(self) -> None:
        """Agents may stop in the last 120 s, but the episode (and its key, which the agent's
        detached scripts may still use) stays open until the deadline."""
        await asyncio.sleep(max(0.0, self.seconds_left()))

    async def close(self, environment: BaseEnvironment, reason: str) -> None:
        """Close the episode once; safe to call from `finally` blocks and during cancellation."""
        if self._closed or self._episode is None:
            return
        self._closed = True
        await asyncio.shield(self._close(environment, reason))

    async def _close(self, environment: BaseEnvironment, reason: str) -> None:
        closed = False
        record: dict[str, Any] = {"event": "closed", "reason": reason}
        try:
            record["result"] = await self.admin.close_episode(self.episode.episode_id, reason)
            closed = True
        except Exception as exc:  # the reaper retries closes it could not finish
            record["error"] = f"{type(exc).__name__}: {exc}"[:1000]
            self.logger.error("closing episode %s failed: %s", self.episode.episode_id, exc)
        self._write_record(record)
        try:
            # Advisory and bounded as a whole (security-r8 SEC-R8-1): it can neither fill the
            # host's disk nor hold the close.
            self._write_record(await collect_hook_log(environment, self.nas_dir, self.logger))
        finally:
            if self._heartbeat is not None:
                await self._heartbeat.stop(closed=closed)

    async def stage_pane_log(self, environment: BaseEnvironment) -> dict[str, Any]:
        """Terminus-2 at the end of its run (before Harbor's download): swap the sandbox's
        `/logs/agent` for a root-owned one with a capped copy of the pane log, and record what
        was kept (`pane_log` in `episode.jsonl`; security-r8 SEC-R8-2)."""
        record = await stage_pane_log(environment, self.logger)
        if self._episode is not None:
            self._write_record(record)
        return record

    def finish_host_records(self) -> None:
        """At the end of the run (before Harbor downloads the sandbox's logs): copy the
        trajectories written into the agent logs dir to `host/` and write `host/manifest.json`
        with the sha256 of every host-written file (security-r7 SEC-R7-1)."""
        try:
            copy_trajectories(self.logs_dir, self.host_dir)
            write_manifest(self.host_dir)
        except Exception as exc:  # never let the record break the run's end
            self.logger.error("could not write the host records' manifest: %s", exc)

    def _write_record(self, record: dict[str, Any]) -> None:
        """Append to `<trial>/host/nas/episode.jsonl` (never includes a key)."""
        self.nas_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "t": time.time(),
            "episode_id": self.episode.episode_id,
            "deadline_utc": self.episode.deadline_utc.isoformat(),
            **record,
        }
        with (self.nas_dir / "episode.jsonl").open("a") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
