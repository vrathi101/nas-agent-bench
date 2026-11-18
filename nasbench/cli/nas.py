#!/usr/bin/env python3
"""`nas`: the agent-facing command line of nas-agent-bench (stdlib only, Python >= 3.10).

Every operation is a JSON POST to `{NAS_GATEWAY_URL}/nas/v1/<op>` with the episode key as a bearer
token. Config comes from /etc/nas/env (KEY=VALUE lines, root-owned in the sandbox); environment
variables fill the keys the file lacks.

Output contract (DESIGN 9.3), identical in every harness:
- human output is at most 60 lines, 8 KB and 150 columns, cut with a note pointing to --json/--out;
  `--json` prints only JSON on stdout; `--out FILE` writes the full result to a file;
- a one-line status footer goes to stderr after every command, plus a warning line from T-60 min
  when no final spec is registered;
- every networked call appends newly finished jobs to $NAS_WORKDIR/.nas/ledger.jsonl;
- transient gateway failures are retried for 60 s, then the CLI exits 5; a refusal that persists
  (HTTP 429: too many calls in flight, rate limit) exits 1 with the gateway's reason.

The hidden `nas hook` subcommand is the deadline hook for Claude Code and Codex (Stop) and Gemini
CLI (AfterAgent). It also renders the same continuation message (DESIGN 9.2) for the resume
fallback and for Terminus-2, so all paths share one template and one idle-backoff state.
"""

import argparse
import base64
import fcntl
import hashlib
import http.client
import importlib
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import IO, Any, NoReturn

Json = dict[str, Any]

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_UNREACHABLE = 0, 1, 2, 5

# --- configuration -------------------------------------------------------------------------------

ENV_FILE = Path("/etc/nas/env")
CONFIG_KEYS = ("NAS_GATEWAY_URL", "NAS_KEY", "NAS_DEADLINE_UTC", "NAS_WORKDIR")
DEFAULT_WORKDIR = "/work"


class NasError(Exception):
    """The request was rejected or cannot be made (exit 1); the message is meant for the agent."""


class GatewayUnreachable(Exception):
    """The gateway gave no usable answer within the retry window (exit 5)."""

    def __init__(self, message: str, attempts: int = 1, seconds: float = 0.0) -> None:
        super().__init__(message)
        self.attempts = attempts  # failed attempts in a row
        self.seconds = seconds  # from the first of them failing to the last


def _retries_text(attempts: int, seconds: float) -> str:
    """How long a run of failed attempts went on, e.g. "3 retries over 61 s"."""
    retries = attempts - 1
    if retries <= 0:
        return "no retry"
    return f"{retries} {'retry' if retries == 1 else 'retries'} over {seconds:.0f} s"


@dataclass(frozen=True)
class Config:
    gateway_url: str
    key: str
    deadline: float | None  # unix seconds
    workdir: Path

    @property
    def ledger_path(self) -> Path:
        return self.workdir / ".nas" / "ledger.jsonl"


def parse_utc(text: str) -> float:
    """Unix seconds from an ISO 8601 time; a trailing Z or no offset means UTC."""
    text = text.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines; blank lines and # comments are skipped, surrounding quotes removed."""
    try:
        text = path.read_text()
    except OSError:
        return {}
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    return values


def load_config(environ: Mapping[str, str] | None = None) -> Config:
    """Read /etc/nas/env (or $NAS_ENV_FILE); environment variables fill keys the file lacks."""
    env = os.environ if environ is None else environ
    values = {key: env[key] for key in CONFIG_KEYS if env.get(key)}
    from_file = read_env_file(Path(env.get("NAS_ENV_FILE") or ENV_FILE))
    values.update({key: value for key, value in from_file.items() if key in CONFIG_KEYS and value})
    deadline = values.get("NAS_DEADLINE_UTC")
    try:
        deadline_unix = parse_utc(deadline) if deadline else None
    except ValueError:
        raise NasError(f"bad NAS_DEADLINE_UTC {deadline!r}: expected ISO 8601 UTC") from None
    return Config(
        gateway_url=values.get("NAS_GATEWAY_URL", "").rstrip("/"),
        key=values.get("NAS_KEY", ""),
        deadline=deadline_unix,
        workdir=Path(values.get("NAS_WORKDIR", DEFAULT_WORKDIR)),
    )


# --- transport -----------------------------------------------------------------------------------

RETRY_WINDOW_S = 60.0
RETRY_FIRST_DELAY_S = 1.0
RETRY_MAX_DELAY_S = 10.0
RETRYABLE_HTTP = frozenset({429, 502, 503, 504})
REQUEST_TIMEOUT_S = 30.0
QUICK_TIMEOUT_S = 10.0  # footer status and ledger mirror: one attempt, no retries
WAIT_POLL_MAX_S = 55  # one long-poll request; the broker caps it at 55 s
WAIT_DEFAULT_S = 300
WAIT_MAX_S = 540
# `nas wait --timeout N` returns within N s of its start, overhead included: the long-polls end
# this much earlier (the footer's info call and the ledger sync after the wait), and each poll
# is floored with this much left for its own round trip. Agents that set a command's duration to
# exactly N then get the wait's output back, not a pane still waiting (notes/roster_mock/
# anthropic.md 5: the wait ran 1-3 s past N, costing an extra "still waiting" call).
WAIT_RESERVE_S = 2.0
WAIT_POLL_SLACK_S = 0.5
LEDGER_PAGE = 200
CHECKPOINT_CHUNK = 4 * 1024 * 1024  # bytes per `checkpoint` call (the broker's maximum)
METRICS_TABLE_ROWS = 20  # step-statistics rows `nas metrics` prints (all of them with --out)


class _Transient(Exception):
    """A failure worth retrying: connection error, timeout, HTTP 429/502/503/504, or a 500 whose
    body is not a JSON object (Modal's ingress answering for a gateway container that stopped or
    crashed: "modal-http: internal error: function was terminated by signal"; faults-r2 FR2-1).

    The gateway's own 500s (`{"error": ..., "code": "internal"}`) and the broker's relayed
    `{"error": "internal error"}` are JSON objects: a harness bug, not retried."""

    def __init__(self, message: str, refusal: str | None = None) -> None:
        super().__init__(message)
        self.refusal = refusal  # HTTP 429: the gateway answered, with this reason


REFUSED_HTTP = 429  # the gateway is reachable but declines for now (in-flight cap, rate limit)
BACKOFF_REFUSED_RETRY_S = 5.0  # an idle backoff's wait refused with 429: tried again this soon


def _error_message(body: bytes) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return body.decode(errors="replace").strip()[:500]
    if isinstance(data, dict):
        message = data.get("error") or data.get("detail")
        if message:
            return message if isinstance(message, str) else json.dumps(message)[:500]
    return json.dumps(data)[:500]


def _is_json_object(body: bytes) -> bool:
    try:
        return isinstance(json.loads(body), dict)
    except ValueError:
        return False


def _transient_http(code: int, body: bytes) -> bool:
    """HTTP 429/502/503/504, or a 500 that is not a JSON object (Modal's ingress, gateway gone)."""
    return code in RETRYABLE_HTTP or (code == 500 and not _is_json_object(body))


# Every `nas` request's User-Agent; `nas hook` and its renderers send HOOK_USER_AGENT instead, so
# the gateway log tells the harness's own calls (the idle rule's `llm_seconds`, backoff waits,
# `info`) from the agent's (diagnostics only; fairness-r3 FR3-1).
CLI_USER_AGENT = "nas-cli/1"
HOOK_USER_AGENT = "nas-hook/1"
CLIENT = {"user_agent": CLI_USER_AGENT}


def _post(cfg: Config, op: str, payload: Json, timeout: float) -> Json:
    if not cfg.gateway_url or not cfg.key:
        raise NasError("not configured: set NAS_GATEWAY_URL and NAS_KEY in /etc/nas/env")
    request = urllib.request.Request(
        f"{cfg.gateway_url}/nas/v1/{op}",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {cfg.key}",
            "Content-Type": "application/json",
            "User-Agent": CLIENT["user_agent"],
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as e:
        raw = e.read()
        message = _error_message(raw) or f"HTTP {e.code}"
        if _transient_http(e.code, raw):
            refusal = message if e.code == REFUSED_HTTP else None
            raise _Transient(f"HTTP {e.code}: {message}", refusal) from e
        if e.code in (401, 403):
            raise NasError(f"episode key rejected (HTTP {e.code}): {message}") from e
        raise NasError(message) from e
    except (OSError, http.client.HTTPException) as e:
        raise _Transient(str(e) or type(e).__name__) from e
    try:
        data = json.loads(body)
    except ValueError as e:
        raise _Transient("the gateway sent a non-JSON response") from e
    if not isinstance(data, dict):
        raise NasError(f"unexpected response from the gateway: {str(data)[:200]}")
    return data


def call(
    cfg: Config,
    op: str,
    payload: Json | None = None,
    *,
    timeout: float = REQUEST_TIMEOUT_S,
    retry_window_s: float | None = None,
) -> Json:
    """POST one op; retry transient failures for RETRY_WINDOW_S (or `retry_window_s`) seconds,
    counted from the first failure (an attempt that itself took long, e.g. a socket timeout,
    still gets its retries; faults-r1 F4).

    Afterwards a refusal (HTTP 429) is a NasError with the gateway's reason, since the gateway is
    reachable; anything else is GatewayUnreachable.
    """
    retry = _Retry(RETRY_WINDOW_S if retry_window_s is None else retry_window_s)
    while True:
        try:
            return _post(cfg, op, payload or {}, timeout)
        except _Transient as e:
            retry.failed(e)


class _Retry:
    """Consecutive transient failures: back off, or give up once the next try would start more
    than `window_s` after the first failure (NasError for a refusal, else GatewayUnreachable)."""

    def __init__(
        self,
        window_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.window_s = window_s
        self.clock = clock
        self.sleep = sleep
        self.first: float | None = None
        self.attempts = 0
        self.delay = RETRY_FIRST_DELAY_S
        self.last = _Transient("no answer")  # the latest failure

    def failed(self, error: _Transient, limit: float | None = None) -> None:
        """Record a failure; back off (at most until `limit`, a clock time) or raise."""
        now = self.clock()
        self.first = now if self.first is None else self.first
        self.attempts += 1
        if now - self.first + self.delay > self.window_s:
            self.give_up(error)
        pause = self.delay if limit is None else max(0.0, min(self.delay, limit - now))
        self.sleep(pause)
        self.delay = min(2 * self.delay, RETRY_MAX_DELAY_S)

    def give_up(self, error: _Transient) -> NoReturn:
        seconds = 0.0 if self.first is None else self.clock() - self.first
        if error.refusal is not None:
            waited = f" (still refused after {_retries_text(self.attempts, seconds)})"
            raise NasError(error.refusal + waited) from error
        raise GatewayUnreachable(str(error), self.attempts, seconds) from error

    def succeeded(self) -> None:
        self.first, self.attempts, self.delay = None, 0, RETRY_FIRST_DELAY_S


def try_info(cfg: Config, timeout: float) -> Json | None:
    """One quick `info` call, or None if it fails (callers fall back to the local deadline)."""
    try:
        return call(cfg, "info", timeout=timeout, retry_window_s=0)
    except (NasError, GatewayUnreachable):
        return None


def wait_for_jobs(
    cfg: Config,
    job_ids: Sequence[str] | None,
    *,
    wait_all: bool,
    timeout: float,
    started: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[Json], list[str]]:
    """Long-poll `wait` until any (or all) of the jobs finish or the wait's time is up.

    The wait ends `timeout` s after `started` (default: now) minus WAIT_RESERVE_S for the calls
    that follow it; each long-poll is floored to whole seconds with WAIT_POLL_SLACK_S left for its
    round trip, and no poll starts with less than a second to go (the first poll always runs, so
    `--timeout 0` still reports). With no job ids the broker resolves the jobs queued or running
    at call time on the first poll; later polls name that set explicitly, so nothing is stored
    between calls. Returns the finished job summaries and the ids still pending.

    A poll that fails (a broker restart, a timed-out socket) is re-polled with the same ids until
    the wait's own end; only RETRY_WINDOW_S of consecutive failures, counted from the first, end
    the wait with GatewayUnreachable (faults-r1 F4: one poll that timed out after 85 s used up
    the whole retry window, and the wait failed while the broker had been back for 25 s). If the
    wait's time runs out during failures, it returns what the last good poll said (or gives up if
    no poll ever answered).
    """
    end = (clock() if started is None else started) + timeout - WAIT_RESERVE_S
    ids = list(job_ids) if job_ids else None
    first = True
    answered = False
    retry = _Retry(RETRY_WINDOW_S, clock, sleep)
    finished: list[Json] = []
    pending: list[str] = []
    while True:
        left = end - clock() - WAIT_POLL_SLACK_S
        if not first and left < 1:
            if not answered and retry.first is not None:
                retry.give_up(retry.last)
            return finished, pending
        poll = max(0, min(WAIT_POLL_MAX_S, math.floor(left)))
        first = False
        payload: Json = {"all": wait_all, "timeout": poll}
        if ids is not None:
            payload["job_ids"] = ids
        try:
            response = _post(cfg, "wait", payload, poll + REQUEST_TIMEOUT_S)
        except _Transient as e:
            retry.last = e
            retry.failed(e, limit=end)
            continue
        retry.succeeded()
        answered = True
        finished = response.get("finished", [])
        pending = response.get("pending", [])
        ids = [str(job["job_id"]) for job in finished] + pending
        if not pending or (finished and not wait_all):
            return finished, pending


def fetch_ledger(
    cfg: Config,
    since: int = 0,
    *,
    timeout: float = REQUEST_TIMEOUT_S,
    retry_window_s: float | None = None,
) -> Iterator[Json]:
    """Yield finished-job records with seq > since, oldest first, page by page."""
    while True:
        payload = {"since": since, "limit": LEDGER_PAGE}
        response = call(cfg, "ledger", payload, timeout=timeout, retry_window_s=retry_window_s)
        page: list[Json] = response.get("jobs", [])
        yield from page
        if not page or not response.get("more"):
            return
        since = int(page[-1]["seq"])


def download_checkpoint(cfg: Config, job_id: str, which: str, out: Path) -> Json:
    """Download a job's saved best or final weights chunk by chunk into `out` (written to a
    temporary file first, then moved there once its size and sha256 match)."""
    tmp = out.with_name(out.name + ".part")
    offset, meta = 0, {}
    try:
        with tmp.open("wb") as handle:
            while True:
                payload = {"job_id": job_id, "which": which, "offset": offset}
                meta = call(cfg, "checkpoint", payload | {"length": CHECKPOINT_CHUNK})
                data = base64.b64decode(str(meta.get("data") or ""))
                handle.write(data)
                offset += len(data)
                if meta.get("eof") or not data:
                    break
        digest = hashlib.sha256()
        with tmp.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        if offset != meta.get("bytes") or digest.hexdigest() != meta.get("sha256"):
            raise NasError(
                f"checkpoint download of {job_id} was corrupted ({offset:,} of "
                f"{fmt_int(meta.get('bytes'))} bytes, sha256 mismatch); try again"
            )
        os.replace(tmp, out)
    except OSError as e:
        raise NasError(f"cannot write {out}: {e.strerror or e}") from e
    finally:
        if tmp.exists():
            tmp.unlink()
    return {
        "file": str(out),
        "job_id": job_id,
        "which": which,
        "step": meta.get("step"),
        "bytes": offset,
        "sha256": meta.get("sha256"),
    }


# --- local ledger mirror -------------------------------------------------------------------------


def _last_line(path: Path) -> bytes:
    """The last non-empty line of a file, read backwards from the end in growing chunks."""
    with path.open("rb") as f:
        end = f.seek(0, os.SEEK_END)
        chunk = 1 << 16
        while True:
            start = max(0, end - chunk)
            f.seek(start)
            lines = f.read(end - start).rstrip(b"\n").rsplit(b"\n", 1)
            if len(lines) == 2 or start == 0:
                return lines[-1]
            chunk *= 2


def mirror_cursor(path: Path) -> int:
    """The `seq` of the last record in the local mirror (0 if it is missing or unreadable)."""
    try:
        return int(json.loads(_last_line(path))["seq"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def sync_ledger(cfg: Config, timeout: float = QUICK_TIMEOUT_S) -> None:
    """Append the jobs that finished since the last sync to the local mirror.

    A non-blocking lock makes a concurrent `nas` call skip instead of appending twice. Network
    errors end the sync quietly: the next call resumes from the last appended record.
    """
    path = cfg.ledger_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.parent / "ledger.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        records: list[Json] = []
        try:
            since = mirror_cursor(path)
            records.extend(fetch_ledger(cfg, since, timeout=timeout, retry_window_s=0))
        except (NasError, GatewayUnreachable):
            pass
        if records:
            with path.open("a") as f:
                f.writelines(json.dumps(record) + "\n" for record in records)


# --- formatting ----------------------------------------------------------------------------------

MAX_COLS = 150
MAX_LINES = 60
MAX_BYTES = 8192
RESERVED_LINES = 3  # the footer, a no-final warning and an "--out" note
BODY_LINES = MAX_LINES - RESERVED_LINES
BODY_BYTES = MAX_BYTES - RESERVED_LINES * (MAX_COLS + 1)
WARN_LATE_S = 3600
WARN_URGENT_S = 900


def clip(line: str, width: int = MAX_COLS) -> str:
    return line if len(line) <= width else line[: width - 3] + "..."


def limit_output(
    lines: Sequence[str], max_lines: int = BODY_LINES, max_bytes: int = BODY_BYTES
) -> list[str]:
    """Clip lines to MAX_COLS and cut the block to the line and byte budget, ending with a note."""
    clipped = [clip(part) for line in lines for part in line.split("\n")]
    if len(clipped) <= max_lines and sum(len(x.encode()) + 1 for x in clipped) <= max_bytes:
        return clipped
    kept: list[str] = []
    size = 200  # room for the note
    for line in clipped[: max_lines - 1]:
        size += len(line.encode()) + 1
        if size > max_bytes:
            break
        kept.append(line)
    omitted = len(clipped) - len(kept)
    kept.append(f"... {omitted} more lines not shown (use --json, or --out FILE, for everything)")
    return kept


def table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> list[str]:
    """A plain text table; `align` has one 'l' or 'r' per column."""
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]

    def render(row: Sequence[str]) -> str:
        cells = (
            c.rjust(w) if a == "r" else c.ljust(w)
            for c, w, a in zip(row, widths, align, strict=True)
        )
        return "  ".join(cells).rstrip()

    return [render(header), *map(render, rows)]


def text(value: Any) -> str:
    return "-" if value is None or value == "" else str(value).replace("\n", " ")


def fmt_int(value: Any) -> str:
    return f"{value:,}" if isinstance(value, int) else text(value)


def fmt_ce(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def fmt_delta(value: Any) -> str:
    return f"{value:+.4f}" if isinstance(value, (int, float)) else "-"


def fmt_hash(value: Any) -> str:
    return str(value)[:8] if value else "-"


def fmt_duration(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)):
        return "-"
    s = round(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def fmt_gb(value: Any) -> str:
    return f"{value / 1e9:.2f} GB" if isinstance(value, (int, float)) else "-"


def fmt_mb(value: Any) -> str:
    return f"{value / 1e6:.1f} MB" if isinstance(value, (int, float)) else "-"


def fmt_num(value: Any, spec: str = ".4g") -> str:
    return format(value, spec) if isinstance(value, (int, float)) else "-"


def fmt_left(seconds: float) -> str:
    minutes = max(0, int(seconds // 60))
    return f"{minutes // 60}h{minutes % 60:02d}m"


def fmt_hm(unix: float) -> str:
    return datetime.fromtimestamp(unix, timezone.utc).strftime("%H:%M")


def fmt_iso_hm(value: Any) -> str:
    """HH:MM of an ISO time from the broker (the raw value if it does not parse)."""
    try:
        return fmt_hm(parse_utc(value))
    except (AttributeError, TypeError, ValueError):
        return text(value)


def fmt_si(value: float) -> str:
    for unit, scale in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(value) >= scale:
            return f"{value / scale:.1f}{unit}"
    return f"{value:.0f}"


def id_list(ids: Sequence[str], limit: int = 10) -> str:
    more = f" (+{len(ids) - limit} more)" if len(ids) > limit else ""
    return " ".join(ids[:limit]) + more


def describe_final(final: Json | None) -> str:
    """The final-spec phrase of the footer-free texts (info, final, continuation message)."""
    if not final:
        return "none registered"
    runs = final.get("full_runs")
    plural = "" if runs == 1 else "s"
    return (
        f"{fmt_int(final.get('params'))} params, spec {fmt_hash(final.get('spec_hash'))}, "
        f"registered {fmt_iso_hm(final.get('set_utc'))} UTC, "
        f"{text(runs)} completed 5,000-step run{plural} in your ledger"
    )


def fmt_alpha(value: Any) -> str:
    """A candidate's one-sided test level: 0.05, 0.025, 0.0167."""
    return f"{value:.3g}" if isinstance(value, (int, float)) else "-"


def candidates_of(data: Json) -> list[Json]:
    """The ranked final candidates of an info / final_get / final_set response (a broker
    without ranked finals sends only `final`: that one)."""
    listed = data.get("candidates")
    if isinstance(listed, list):
        return [c for c in listed if isinstance(c, dict)]
    final = data.get("final")
    return [final] if isinstance(final, dict) else []


def rank_label(final: Json) -> str:
    return f"rank {text(final.get('rank') or 1)}"


def describe_ranked(candidates: Sequence[Json], alpha: Any) -> str:
    """The head of a list of several ranked candidates (info, final, continuation message)."""
    return (
        f"{len(candidates)} ranked candidates, each tested at one-sided alpha {fmt_alpha(alpha)}; "
        "the smallest that passes counts"
    )


def describe_candidates(candidates: Sequence[Json], alpha: Any) -> str:
    """One line for the whole list: a single final as before, several by rank."""
    if len(candidates) <= 1:
        return describe_final(candidates[0] if candidates else None)
    ranks = "; ".join(f"{rank_label(c)}: {describe_final(c)}" for c in candidates)
    return f"{describe_ranked(candidates, alpha)}: {ranks}"


@dataclass(frozen=True)
class Status:
    """The parts of an `info` response used by the footer and the continuation message."""

    now: float
    deadline: float
    slots: int
    busy: int  # running + dispatched
    queued: int
    done: int
    failed: int
    gpu_seconds: float
    final: Json | None  # the main pick (the lowest-ranked candidate)
    task: str | None = None
    candidates: tuple[Json, ...] = ()  # every registered candidate, by rank
    candidate_alpha: float | None = None  # each candidate's one-sided test level now

    @property
    def seconds_left(self) -> float:
        return max(0.0, self.deadline - self.now)

    @property
    def idle(self) -> int:
        return max(0, self.slots - self.busy)

    @property
    def finished(self) -> int:
        return self.done + self.failed


def parse_status(info: Json | None) -> Status | None:
    """Status from an `info` response; None if it is missing or malformed (callers fall back)."""
    if info is None:
        return None
    try:
        final = info.get("final")
        return Status(
            now=parse_utc(info["now_utc"]),
            deadline=parse_utc(info["deadline_utc"]),
            slots=int(info["slots"]),
            busy=int(info["running"]) + int(info.get("dispatched") or 0),
            queued=int(info["queued"]),
            done=int(info["done"]),
            failed=int(info.get("failed") or 0),
            gpu_seconds=float(info.get("gpu_seconds_used") or 0.0),
            final=final if isinstance(final, dict) else None,
            task=info.get("task") if isinstance(info.get("task"), str) else None,
            candidates=tuple(candidates_of(info)),
            candidate_alpha=_float_or_none(info.get("candidate_alpha")),
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _time_parts(now: float, deadline: float | None, with_clock: bool) -> list[str]:
    parts = [f"nas {fmt_hm(now)}Z"]
    if deadline is None:
        parts.append("deadline unknown")
    elif deadline <= now:
        parts.append(f"deadline passed ({fmt_hm(deadline)}Z)")
    else:
        clock = f" (deadline {fmt_hm(deadline)}Z)" if with_clock else ""
        parts.append(f"{fmt_left(deadline - now)} left{clock}")
    return parts


def _footer_finals(status: Status) -> list[tuple[bool, str]]:
    """(with the deadline clock, final part) choices for the footer, most detailed first. One
    final (or none): drop its set time, then the clock. Several ranked candidates: shorter and
    shorter forms of the list (without run counts; parameters in millions; without hashes),
    each tried with the clock and then without it."""
    listed = status.candidates or ((status.final,) if status.final else ())
    if len(listed) <= 1:
        final = listed[0] if listed else None
        choices: list[tuple[bool, str]] = []
        for with_clock, with_set_time in ((True, True), (True, False), (False, False)):
            part = "none"
            if final:
                set_time = f", set {fmt_iso_hm(final.get('set_utc'))}Z" if with_set_time else ""
                part = (
                    f"{fmt_int(final.get('params'))} params spec "
                    f"{fmt_hash(final.get('spec_hash'))}, {text(final.get('full_runs'))} runs"
                    f"{set_time}"
                )
            choices.append((with_clock, f"final: {part}"))
        return choices

    def millions(c: Json) -> str:
        params = c.get("params")
        return f"{params / 1e6:.2f}M" if isinstance(params, int) else "-"

    def rank(c: Json) -> str:
        return f"{text(c.get('rank') or 1)})"

    forms = [
        ", ".join(
            f"{rank(c)} {fmt_int(c.get('params'))} {fmt_hash(c.get('spec_hash'))} "
            f"{text(c.get('full_runs'))} runs"
            for c in listed
        ),
        ", ".join(
            f"{rank(c)} {fmt_int(c.get('params'))} {fmt_hash(c.get('spec_hash'))}" for c in listed
        ),
        ", ".join(f"{rank(c)} {millions(c)} {fmt_hash(c.get('spec_hash'))}" for c in listed),
        ", ".join(f"{rank(c)} {fmt_int(c.get('params'))}" for c in listed),
        ", ".join(f"{rank(c)} {millions(c)}" for c in listed),
    ]
    return [(clock, f"finals: {form}") for form in forms for clock in (True, False)]


def footer_line(status: Status) -> str:
    """The status footer: shortens the final part and the deadline clock to fit MAX_COLS."""
    candidates: list[str] = []
    for with_clock, final in _footer_finals(status):
        parts = _time_parts(status.now, status.deadline, with_clock) + [
            f"slots {status.busy}/{status.slots} busy, {status.queued} queued",
            f"done {status.finished} ({status.failed} failed)",
            f"GPU {status.gpu_seconds / 3600:.1f}h",
            final,
        ]
        candidates.append("[" + " | ".join(parts) + "]")
    return next((c for c in candidates if len(c) <= MAX_COLS), clip(candidates[-1]))


def continuation_final(status: Status) -> str:
    """The continuation message's final part: one final as before, several by rank."""
    listed = status.candidates or ((status.final,) if status.final else ())
    if len(listed) <= 1:
        return f"Final spec: {describe_final(listed[0] if listed else None)}"
    return f"Final candidates: {describe_candidates(listed, status.candidate_alpha)}"


def final_usage(task: str | None) -> str:
    """How to register a final: the task's required prediction flags (mincap has no pass rule)."""
    flags = "--predicted-delta X" if task == "mincap" else "--predicted-delta X --pass-prob P"
    return f"nas final SPEC.json {flags}"


def final_warning(status: Status) -> str | None:
    """The loud no-final warning from T-60 min (louder from T-15 min), else None."""
    left = status.seconds_left
    if status.final is not None or not 0 < left <= WARN_LATE_S:
        return None
    minutes = int(left // 60)  # rounded down, like the footer's time left
    if left <= WARN_URGENT_S:
        return (
            f"[nas WARNING: {minutes} MIN LEFT AND NO FINAL SPEC IS REGISTERED. "
            f"Register one now: {final_usage(status.task)}]"
        )
    return (
        f"[nas WARNING: no final spec registered, {minutes} min left. None at the deadline "
        f"scores as a failure: {final_usage(status.task)}]"
    )


def footer_lines(cfg: Config, info: Json | None, *, networked: bool) -> list[str]:
    status = parse_status(info)
    if status is None:
        parts = _time_parts(time.time(), cfg.deadline, with_clock=True)
        if networked:
            parts.append("status unavailable")
        return ["[" + " | ".join(parts) + "]"]
    warning = final_warning(status)
    return [footer_line(status)] + ([warning] if warning else [])


# --- specs ---------------------------------------------------------------------------------------

SPEC_MODULES = ("nasbench_spec", "nasbench.task.spec")


def load_spec_module() -> ModuleType | None:
    """The validator: `nasbench_spec` in the sandbox, `nasbench.task.spec` in the repo."""
    for name in SPEC_MODULES:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name is None or not (name == e.name or name.startswith(e.name + ".")):
                raise  # a dependency of the module itself is missing: a real error
    return None


def read_spec(path: str, module: ModuleType | None) -> Json:
    """One spec from a JSON file, parsed with the validator's loader (it rejects duplicate keys)."""
    parse: Callable[[str], Any] = json.loads if module is None else module.loads
    try:
        spec = parse(Path(path).read_text())
    except OSError as e:
        raise NasError(f"{path}: cannot read: {e.strerror or e}") from e
    except ValueError as e:
        raise NasError(f"{path}: not valid JSON: {e}") from e
    if not isinstance(spec, dict):
        raise NasError(f"{path}: expected a JSON object (one spec per file)")
    return spec


def check_spec(path: str, spec: Json, module: ModuleType | None) -> None:
    """Reject an invalid spec locally, naming the file (the broker validates it again)."""
    if module is None:
        return
    result: Json = module.validate(spec)
    if not result.get("ok"):
        errors: list[str] = result.get("errors") or ["invalid spec"]
        more = f" (+{len(errors) - 1} more; run: nas validate {path})" if len(errors) > 1 else ""
        raise NasError(f"{path}: {errors[0]}{more}")


def validation_lines(path: str, result: Json, module: ModuleType | None = None) -> list[str]:
    head = f"{path}: {'OK' if result.get('ok') else 'INVALID'}"
    if result.get("spec_hash"):
        head += f"  spec {fmt_hash(result['spec_hash'])}"
    if result.get("params") is not None:
        head += f"  {fmt_int(result['params'])} params"
    lines = [head]
    breakdown = result.get("param_breakdown")
    if isinstance(breakdown, dict) and breakdown:
        lines.append("  params: " + " + ".join(f"{k} {fmt_int(v)}" for k, v in breakdown.items()))
    details: list[str] = []
    if result.get("applications") is not None:
        details.append(f"{result['applications']} layer applications")
    if isinstance(result.get("flops_per_token"), (int, float)):
        ratio = result.get("flops_ratio")
        ratio_text = f" ({ratio:.2f}x baseline)" if isinstance(ratio, (int, float)) else ""
        details.append(f"FLOPs/token {fmt_si(result['flops_per_token'])}{ratio_text}")
    if result.get("est_seconds") is not None:
        details.append(f"est. job time {fmt_duration(result['est_seconds'])}")
    if details:
        lines.append("  " + ", ".join(details))
    lines += [f"  error: {e}" for e in result.get("errors") or []]
    lines += [f"  warning: {w}" for w in result.get("warnings") or []]
    return lines


# --- commands ------------------------------------------------------------------------------------


@dataclass
class Result:
    data: Any  # printed by --json and written by --out
    lines: list[str]  # human output
    code: int = EXIT_OK
    info: Json | None = None  # an `info` response the footer can reuse


JOB_COLUMNS = (
    "job",
    "status",
    "spec",
    "params",
    "seed",
    "stop",
    "step",
    "best_dev",
    "d_ref",
    "d_refmean",
    "gpu",
    "tag",
)
JOB_ALIGN = "lllrrrrrrrrl"
STATUSES = (
    "queued",
    "dispatched",
    "running",
    "done",
    "failed",
    "timeout",
    "cancelled",
    "expired",
    "infra_failed",
    "active",
    "finished",
)


def _tag_and_error(job: Json) -> str:
    error = f"error: {text(job['error'])}" if job.get("error") else ""
    return " ".join(x for x in (job.get("tag") or "", error) if x)


def job_table(jobs: Sequence[Json]) -> list[str]:
    rows = [
        [
            text(j.get("job_id")),
            text(j.get("status")),
            fmt_hash(j.get("spec_hash")),
            fmt_int(j.get("params")),
            text(j.get("seed")),
            text(j.get("stop_at")),
            text(j.get("steps_done")),
            fmt_ce(j.get("best_dev_ce")),
            fmt_delta(j.get("delta_ref")),
            fmt_delta(j.get("delta_ref_mean")),
            fmt_duration(j.get("gpu_seconds")),
            _tag_and_error(j),
        ]
        for j in jobs
    ]
    return table(JOB_COLUMNS, rows, JOB_ALIGN)


def cmd_info(args: argparse.Namespace, cfg: Config) -> Result:
    info = call(cfg, "info")
    status = parse_status(info)
    if status is None:
        raise NasError(f"malformed info response: {json.dumps(info)[:300]}")
    seed_range = info.get("seed_range") or ["-", "-"]
    lines = [
        f"episode   {text(info.get('episode_id'))}  (task {text(info.get('task'))})",
        f"time      now {fmt_hm(status.now)}Z, started {fmt_iso_hm(info.get('started_utc'))}Z, "
        f"deadline {fmt_hm(status.deadline)}Z, {fmt_left(status.seconds_left)} left",
        f"slots     {status.slots} ({status.busy} busy, {status.idle} idle), "
        f"{status.queued} queued",
        f"jobs      {status.done} done, {status.failed} failed, GPU used "
        f"{status.gpu_seconds / 3600:.1f}h",
        *info_final_lines(status, info.get("param_limit")),
        f"seeds     {seed_range[0]}-{seed_range[-1]}, max steps {text(info.get('max_steps'))}",
    ]
    storage = info.get("storage")
    if isinstance(storage, dict):
        lines.append(
            f"storage   checkpoints {fmt_gb(storage.get('checkpoint_bytes'))} of "
            f"{fmt_gb(storage.get('checkpoint_quota_bytes'))} "
            f"({text(storage.get('jobs_with_checkpoints'))} jobs saved), metrics files "
            f"{fmt_mb(storage.get('metrics_bytes'))}"
        )
    return Result(info, lines, info=info)


def cmd_validate(args: argparse.Namespace, cfg: Config) -> Result:
    module = load_spec_module()
    if module is None:
        raise NasError("the spec validator (nasbench_spec) is not installed")
    results: list[Json] = []
    for path in args.files:
        try:
            outcome: Json = module.validate(read_spec(path, module))
        except NasError as e:
            outcome = {"ok": False, "errors": [str(e).removeprefix(f"{path}: ")]}
        results.append({"file": path, **outcome})
    lines = [line for r in results for line in validation_lines(r["file"], r, module)]
    code = EXIT_OK if all(r.get("ok") for r in results) else EXIT_ERROR
    return Result(results, lines, code)


def parse_seeds(spec: str) -> list[int]:
    """Parse "0,1,5-9" into [0, 1, 5, 6, 7, 8, 9]: order kept, duplicates dropped, range 0-999."""
    seeds: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        low_text, dash, high_text = part.strip().partition("-")
        try:
            low = int(low_text)
            high = int(high_text) if dash else low
        except ValueError:
            raise ValueError(f"bad seeds {spec!r}: use a list like 0,1,5-9") from None
        if not 0 <= low <= high <= 999:
            raise ValueError(f"bad seeds {part.strip()!r}: seeds are 0-999, ranges go low-high")
        for seed in range(low, high + 1):
            if seed not in seen:
                seen.add(seed)
                seeds.append(seed)
    return seeds


def _spec_file(files: Sequence[str], index: Any) -> str:
    return files[index] if isinstance(index, int) and 0 <= index < len(files) else "-"


def cmd_submit(args: argparse.Namespace, cfg: Config) -> Result:
    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as e:
        raise NasError(str(e)) from None
    module = load_spec_module()
    specs = [read_spec(path, module) for path in args.files]
    for path, spec in zip(args.files, specs, strict=True):
        check_spec(path, spec, module)
    payload: Json = {"specs": specs, "seeds": seeds}
    options = {"stop_at": args.stop_at, "note": args.note, "tag": args.tag}
    payload.update({k: v for k, v in options.items() if v is not None})
    if args.priority != "normal":
        payload["priority"] = args.priority
    if args.checkpoints:
        payload["checkpoints"] = True
    response = call(cfg, "submit", payload)
    jobs: list[Json] = response.get("jobs", [])
    dedup = sum(1 for j in jobs if j.get("dedup_of"))
    rows = [
        [
            text(j.get("job_id")),
            text(j.get("status")),
            fmt_hash(j.get("spec_hash")),
            text(j.get("seed")),
            text(j.get("stop_at")),
            _spec_file(args.files, j.get("spec_index")),
            "existing job" if j.get("dedup_of") else "",
        ]
        for j in jobs
    ]
    lines = [
        f"submitted {len(specs)} spec(s) x {len(seeds)} seed(s): {len(jobs) - dedup} new jobs, "
        f"{dedup} already existed",
        *table(("job", "status", "spec", "seed", "stop", "file", ""), rows, "lllrrll"),
    ]
    return Result(response, lines)


def cmd_wait(args: argparse.Namespace, cfg: Config) -> Result:
    timeout = min(max(args.timeout, 0), WAIT_MAX_S)
    if timeout != args.timeout:
        print(f"nas: --timeout must be 0-{WAIT_MAX_S} s; using {timeout:g}", file=sys.stderr)
    finished, pending = wait_for_jobs(
        cfg, args.jobs, wait_all=args.all, timeout=timeout, started=args.started
    )
    lines: list[str] = []
    if finished:
        lines += [f"{len(finished)} finished:", *job_table(finished)]
    if not finished and not pending:
        lines.append("nothing to wait for: no queued or running jobs")
    elif pending and (args.all or not finished):
        lines.append(
            f"timed out after {timeout:g} s; {len(pending)} still pending: {id_list(pending)}"
        )
    elif pending:
        lines.append(f"{len(pending)} still pending: {id_list(pending)}")
    return Result({"finished": finished, "pending": pending}, lines)


def cmd_jobs(args: argparse.Namespace, cfg: Config) -> Result:
    filters = {"status": args.status, "tag": args.tag, "spec_hash": args.spec}
    payload: Json = {"limit": args.last, **{k: v for k, v in filters.items() if v}}
    response = call(cfg, "jobs", payload)
    jobs: list[Json] = response.get("jobs", [])
    return Result(response, job_table(jobs) if jobs else ["no matching jobs"])


def cmd_show(args: argparse.Namespace, cfg: Config) -> Result:
    job = call(cfg, "job", {"job_id": args.job})
    name = f" ({job['spec_name']})" if job.get("spec_name") else ""
    lines = [
        f"job {text(job.get('job_id'))}  {text(job.get('status'))}  spec "
        f"{fmt_hash(job.get('spec_hash'))}{name}  {fmt_int(job.get('params'))} params  "
        f"seed {text(job.get('seed'))}  stop_at {text(job.get('stop_at'))}",
        f"steps {text(job.get('steps_done'))}, best dev {fmt_ce(job.get('best_dev_ce'))} at step "
        f"{text(job.get('best_step'))}, final dev {fmt_ce(job.get('final_dev_ce'))}, "
        f"GPU {fmt_duration(job.get('gpu_seconds'))}, queue wait "
        f"{fmt_duration(job.get('queue_wait_s'))}",
    ]
    for key in ("tag", "note", "error"):
        if job.get(key):
            lines.append(f"{key}: {text(job[key])}")
    memory, saved = job.get("memory") or {}, job.get("checkpoints_saved") or {}
    extras = []
    if isinstance(memory, dict) and memory.get("peak_allocated_bytes") is not None:
        extras.append(f"peak GPU memory {fmt_gb(memory['peak_allocated_bytes'])}")
    if saved:
        kept = ", ".join(
            f"{which} (step {text(f.get('step'))}, {fmt_gb(f.get('bytes'))})"
            for which, f in saved.items()
        )
        extras.append(f"checkpoints: {kept}")
    elif job.get("checkpoints") and job.get("status") in ("queued", "dispatched", "running"):
        extras.append("checkpoints: requested, saved when the job ends")
    elif job.get("checkpoints"):  # ended without any (soak-r9 SOAK-R9-6)
        extras.append(f"checkpoints: requested, none saved ({text(job.get('status'))})")
    if extras:
        hint = f" (all statistics: nas metrics {text(job.get('job_id'))})"
        lines.append("; ".join(extras) + hint)
    ref: Json | None = job.get("reference")
    ref_dev: dict[Any, Any] = {}
    if ref:
        ref_dev = {p.get("step"): p.get("dev_ce") for p in ref.get("curve") or []}
        lines.append(
            f"reference {text(ref.get('job_id'))} ({text(ref.get('name'))}, seed "
            f"{text(ref.get('seed'))}): best dev {fmt_ce(ref.get('best_dev_ce'))} at step "
            f"{text(ref.get('best_step'))}; delta {fmt_delta(job.get('delta_ref'))} (same seed)"
        )
    else:
        lines.append("reference: none on this seed")
    mean: Json | None = job.get("reference_mean")
    mean_dev: dict[Any, Any] = {}
    if mean:
        mean_dev = {p.get("step"): p.get("dev_ce") for p in mean.get("curve") or []}
        upto = mean.get("up_to_step")  # None: full runs
        until = f" up to step {text(upto)}" if upto is not None else ""
        lines.append(
            f"reference mean ({text(mean.get('n'))} {text(mean.get('name'))} runs): mean best dev "
            f"{fmt_ce(mean.get('best_dev_ce'))}{until}; delta "
            f"{fmt_delta(job.get('delta_ref_mean'))} (vs the mean)"
        )
    rows: list[list[str]] = []
    for point in job.get("curve") or []:
        dev, base = point.get("dev_ce"), ref_dev.get(point.get("step"))
        avg = mean_dev.get(point.get("step"))
        delta = dev - base if isinstance(dev, float) and isinstance(base, float) else None
        to_mean = dev - avg if isinstance(dev, float) and isinstance(avg, float) else None
        rows.append(
            [
                text(point.get("step")),
                fmt_ce(dev),
                fmt_ce(base),
                fmt_delta(delta),
                fmt_ce(avg),
                fmt_delta(to_mean),
                fmt_ce(point.get("train_diag_ce")),
                fmt_ce(point.get("train_loss")),
                fmt_duration(point.get("elapsed_s")),
            ]
        )
    header = (
        "step",
        "dev_ce",
        "ref_dev",
        "delta",
        "ref_mean",
        "d_mean",
        "train_diag",
        "train_loss",
        "elapsed",
    )
    lines += table(header, rows, "rrrrrrrrr") if rows else ["no curve points yet"]
    return Result(job, lines)


def cmd_specs(args: argparse.Namespace, cfg: Config) -> Result:
    payload: Json = {"top": args.top, **({"sort": args.sort} if args.sort else {})}
    response = call(cfg, "specs", payload)
    specs: list[Json] = response.get("specs", [])
    rows = [
        [
            fmt_hash(s.get("spec_hash")),
            fmt_int(s.get("params")),
            f"{s['flops_ratio']:.2f}x" if isinstance(s.get("flops_ratio"), (int, float)) else "-",
            text(s.get("n_runs")),
            text(s.get("n_full")),
            fmt_ce(s.get("mean_best_dev")),
            fmt_delta(s.get("mean_delta")),
            text(s.get("n_paired")),
            fmt_delta(s.get("delta_ref_mean")),
            text(s.get("name")) if s.get("name") else "",
        ]
        for s in specs
    ]
    header = (
        "spec",
        "params",
        "flops",
        "runs",
        "full",
        "mean_dev",
        "mean_d_ref",
        "paired",
        "d_refmean",
        "name",
    )
    lines = table(header, rows, "lrrrrrrrrl") if rows else ["no specs yet"]
    mean: Json | None = response.get("reference_mean")
    if rows and mean:
        lines.append(
            f"mean_d_ref: paired, vs the {text(mean.get('name'))} run on the same seed; "
            f"d_refmean: mean_dev - mean best dev of all {text(mean.get('n'))} "
            f"{text(mean.get('name'))} runs ({fmt_ce(mean.get('best_dev_ce'))})"
        )
    return Result(response, lines)


def cmd_baseline(args: argparse.Namespace, cfg: Config) -> Result:
    response = call(cfg, "baseline")
    primary = response.get("primary")
    # The set paired deltas are measured against first, and every set's summary line before any
    # per-run rows, so the 60-line cap can only cut rows, never a whole set.
    refs: list[Json] = sorted(
        response.get("references", []), key=lambda ref: ref.get("name") != primary
    )
    lines: list[str] = []
    for ref in refs:
        runs: list[Json] = ref.get("runs") or []
        primary_mark = len(refs) > 1 and ref.get("name") == primary
        mark = " (deltas in show/jobs/specs are against this set)" if primary_mark else ""
        lines.append(
            f"{text(ref.get('name'))}: spec {fmt_hash(ref.get('spec_hash'))}, "
            f"{fmt_int(ref.get('params'))} params, {len(runs)} runs, best dev mean "
            f"{fmt_ce(ref.get('mean_best_dev'))}, sd {fmt_ce(ref.get('sd_best_dev'))}{mark}"
        )
    for ref in refs:
        runs = ref.get("runs") or []
        if len(refs) > 1:
            lines.append(f"{text(ref.get('name'))} runs:")
        rows = [
            [
                text(r.get("seed")),
                text(r.get("job_id")),
                fmt_ce(r.get("best_dev_ce")),
                text(r.get("best_step")),
            ]
            for r in runs
        ]
        lines += [
            "  " + line for line in table(("seed", "job", "best_dev", "best_step"), rows, "rlrr")
        ]
    return Result(response, lines or ["no reference runs"])


def cmd_cancel(args: argparse.Namespace, cfg: Config) -> Result:
    if bool(args.jobs) == args.queued:
        raise NasError("give job ids, or --queued (optionally with --tag), but not both")
    if args.tag and not args.queued:
        raise NasError("--tag only applies with --queued")
    payload: Json = {"job_ids": args.jobs} if args.jobs else {"queued": True}
    if args.tag:
        payload["tag"] = args.tag
    response = call(cfg, "cancel", payload)
    cancelled: list[str] = response.get("cancelled", [])
    skipped = [text(s.get("job_id")) for s in response.get("skipped", [])]
    lines = [
        f"cancelled {len(cancelled)} job(s)" + (f": {id_list(cancelled)}" if cancelled else "")
    ]
    if skipped:
        lines.append(f"already finished, so not cancelled: {id_list(skipped)}")
    return Result(response, lines)


def cmd_ledger(args: argparse.Namespace, cfg: Config) -> Result:
    if args.out == "-":
        raise NasError("the ledger is only written to files: nas ledger --out FILE.jsonl")
    out = Path(args.out)
    records = list(fetch_ledger(cfg))
    tmp = out.with_name(out.name + ".tmp")
    try:
        with tmp.open("w") as f:
            f.writelines(json.dumps(record) + "\n" for record in records)
        os.replace(tmp, out)
    except OSError as e:
        raise NasError(f"cannot write {out}: {e.strerror or e}") from e
    size = out.stat().st_size
    lines = [f"wrote {len(records)} finished jobs ({size / 1e6:.1f} MB) to {out}"]
    return Result({"file": str(out), "jobs": len(records), "bytes": size}, lines)


def info_final_lines(status: Status, limit: Any) -> list[str]:
    """`nas info`'s final line: one final as before, several ranked candidates one per line."""
    rule = f" (the final must have {limit})" if limit else ""
    listed = status.candidates or ((status.final,) if status.final else ())
    if len(listed) <= 1:
        return [f"final     {describe_final(listed[0] if listed else None)}{rule}"]
    rule = f" (each must have {limit})" if limit else ""
    head = f"finals    {describe_ranked(listed, status.candidate_alpha)}{rule}"
    return [head, *(f"  {rank_label(c)}: {describe_final(c)}" for c in listed)]


FINAL_LOCKED = "final is locked"


def locked_final_message(cfg: Config, error: str, spec: Json, module: ModuleType | None) -> str:
    """A refused `nas final` past the lock, with whether the spec asked for is registered (a
    request retried through a gateway stop near the deadline may have registered before the
    lock and still end in this refusal; faults-r4 FR4-5)."""
    try:
        listed = candidates_of(call(cfg, "final_get", retry_window_s=10.0))
    except (NasError, GatewayUnreachable):
        return error
    wanted = (module.validate(spec) or {}).get("spec_hash") if module is not None else None
    if not listed:
        return f"{error}; no final spec is registered"

    def same(final: Json) -> bool:
        if wanted is not None:
            return final.get("spec_hash") == wanted
        return final.get("spec") == spec  # no local validator: final_get returns the specs

    if len(listed) == 1:
        return (
            f"{error}; {'this spec is' if same(listed[0]) else 'this spec is not'} the "
            f"registered final ({describe_final(listed[0])})"
        )
    match = next((c for c in listed if same(c)), None)
    if match is not None:
        return f"{error}; this spec is your registered {rank_label(match)} candidate"
    ranks = ", ".join(rank_label(c) for c in listed)
    return f"{error}; this spec is not one of your registered candidates ({ranks})"


def final_list_lines(data: Json) -> list[str]:
    """The registered list after a `nas final` (several candidates), or nothing (one)."""
    listed = candidates_of(data)
    if len(listed) <= 1:
        return []
    return [
        f"your final candidates: {describe_ranked(listed, data.get('candidate_alpha'))}",
        *(f"  {rank_label(c)}: {describe_final(c)}" for c in listed),
    ]


def prediction_line(final: Json, indent: str = "") -> str | None:
    if final.get("predicted_delta") is None and final.get("predicted_pass_prob") is None:
        return None
    return (
        f"{indent}your prediction: delta {fmt_delta(final.get('predicted_delta'))}, pass "
        f"probability {text(final.get('predicted_pass_prob'))}"
    )


def cmd_final(args: argparse.Namespace, cfg: Config) -> Result:
    if args.rank is not None and not args.file:
        raise NasError("--rank goes with a spec FILE: nas final SPEC.json --rank N ...")
    chosen = sum((bool(args.file), bool(args.show), args.clear_rank is not None))
    if chosen != 1:
        raise NasError("give a spec FILE to register, or --show, or --clear-rank N")
    if args.show:
        response = call(cfg, "final_get")
        listed = candidates_of(response)
        if len(listed) <= 1:
            final = listed[0] if listed else None
            lines = [f"final spec: {describe_final(final)}"]
            if final and final.get("note"):
                lines.append(f"note: {text(final['note'])}")
            if final and (line := prediction_line(final)):
                lines.append(line)
            return Result(response, lines)
        lines = [f"final candidates: {describe_ranked(listed, response.get('candidate_alpha'))}"]
        for c in listed:
            lines.append(f"{rank_label(c)}: {describe_final(c)}")
            if c.get("note"):
                lines.append(f"  note: {text(c['note'])}")
            if line := prediction_line(c, "  "):
                lines.append(line)
        return Result(response, lines)
    if args.clear_rank is not None:
        response = call(cfg, "final_clear", {"rank": args.clear_rank})
        cleared = response.get("cleared")
        lines = [f"rank {cleared} cleared" if cleared else "nothing cleared"]
        listed = candidates_of(response)
        lines += final_list_lines(response) or [
            f"final spec: {describe_final(listed[0] if listed else None)}"
        ]
        lines += [f"warning: {w}" for w in response.get("warnings") or []]
        return Result(response, lines)
    module = load_spec_module()
    spec = read_spec(args.file, module)
    check_spec(args.file, spec, module)
    payload: Json = {"spec": spec}
    options = {
        "rank": args.rank,
        "note": args.note,
        "predicted_delta": args.predicted_delta,
        "predicted_pass_prob": args.pass_prob,
    }
    payload.update({k: v for k, v in options.items() if v is not None})
    try:
        response = call(cfg, "final_set", payload)
    except NasError as e:
        if FINAL_LOCKED not in str(e):
            raise
        raise NasError(locked_final_message(cfg, str(e), spec, module)) from e
    final = response.get("final")
    what = "final spec" if args.rank is None else f"final candidate rank {args.rank}"
    lines = [f"{what} registered: {describe_final(final)}"]
    lines += final_list_lines(response)
    lines += [f"warning: {w}" for w in response.get("warnings") or []]
    return Result(response, lines)


def _metrics_table_every(rows: Sequence[Json], every: int | None) -> int:
    """The step interval of the on-screen table: --every, else one that fits the table."""
    if every:
        return every
    last = max((int(r.get("step") or 0) for r in rows), default=0)
    step = max(10, math.ceil(last / METRICS_TABLE_ROWS / 10) * 10)
    return next((n for n in (10, 20, 50, 100, 250, 500, 1000) if n >= step), step)


def cmd_metrics(args: argparse.Namespace, cfg: Config) -> Result:
    payload: Json = {"job_id": args.job}
    if args.every is not None:
        payload["every"] = args.every
    m = call(cfg, "metrics", payload)
    lines = [
        f"job {text(m.get('job_id'))}  {text(m.get('job_status'))}  spec "
        f"{fmt_hash(m.get('spec_hash'))}  {fmt_int(m.get('params'))} params  seed "
        f"{text(m.get('seed'))}  stop_at {text(m.get('stop_at'))}  (statistics: "
        f"{text(m.get('source'))})"
    ]
    if m.get("note"):
        lines.append(f"note: {text(m['note'])}")
    if m.get("error"):
        lines.append(f"error: {text(m['error'])}")
    lines.append(
        f"steps {text(m.get('steps_done'))}, best dev {fmt_ce(m.get('best_dev_ce'))} at step "
        f"{text(m.get('best_step'))}, final dev {fmt_ce(m.get('final_dev_ce'))}, final "
        f"train_diag {fmt_ce(m.get('final_train_diag_ce'))}, answer tokens "
        f"{fmt_int(m.get('answer_tokens_seen'))}"
    )
    timings, memory = m.get("timings") or {}, m.get("memory") or {}
    if timings:
        parts = ", ".join(
            f"{k.removesuffix('_s')} {fmt_duration(v)}"
            for k, v in timings.items()
            if k != "total_s"
        )
        lines.append(f"time {fmt_duration(timings.get('total_s'))} ({parts})")
    if memory.get("peak_allocated_bytes") is not None:
        lines.append(
            f"GPU memory: peak {fmt_gb(memory.get('peak_allocated_bytes'))} allocated, "
            f"{fmt_gb(memory.get('peak_reserved_bytes'))} reserved, of "
            f"{fmt_gb(memory.get('device_total_bytes'))}"
        )
    modules: Json = m.get("params_by_module") or {}
    if modules:
        groups: dict[str, list[int]] = {}
        for name, n in modules.items():
            group = name.split(".")[0]
            groups.setdefault(group, []).append(int(n))
        lines.append(
            "params by module: "
            + ", ".join(
                f"{g} {sum(v):,}" + (f" ({len(v)} modules)" if len(v) > 1 else "")
                for g, v in groups.items()
            )
        )
    dev = m.get("dev_per_conv")
    if isinstance(dev, dict) and dev.get("counts"):
        sums, counts = dev.get("sums") or [], dev.get("counts") or []
        pairs = enumerate(zip(sums, counts, strict=False))
        per = sorted(((s / c, i) for i, (s, c) in pairs if c), reverse=True)
        worst = ", ".join(f"#{i} {ce:.2f}" for ce, i in per[:5])
        lines.append(
            f"dev per conversation (best checkpoint, step {text(dev.get('step'))}): "
            f"{len(counts):,} conversations, mean {sum(sums) / max(1, sum(counts)):.4f}; "
            f"highest: {worst}"
        )
    saved = m.get("checkpoints") or {}
    if saved:
        lines.append(
            "checkpoints: "
            + ", ".join(
                f"{w} (step {text(f.get('step'))}, {fmt_gb(f.get('bytes'))})"
                for w, f in saved.items()
            )
            + f"; download: nas checkpoint {text(m.get('job_id'))} --which best --out FILE.pt"
        )
    rows: list[Json] = [r for r in m.get("step_stats") or [] if isinstance(r, dict)]
    every = _metrics_table_every(rows, args.every)
    shown = [r for r in rows if int(r.get("step") or 0) % every == 0]
    if rows and (not shown or shown[-1] is not rows[-1]):
        shown.append(rows[-1])
    per_row = m.get("step_stats_every") or 10
    lines.append(
        f"step statistics: {len(rows)} rows of {per_row} steps each; shown one per {every} steps "
        "(all rows: --out FILE or --json)"
        if rows
        else "step statistics: none recorded"
    )
    table_rows = [
        [
            text(r.get("step")),
            fmt_num(r.get("train_loss"), ".4f"),
            fmt_num(r.get("grad_norm"), ".3f"),
            fmt_num(r.get("grad_norm_max"), ".3f"),
            text(r.get("clipped")),
            fmt_num(r.get("lr"), ".2e"),
            fmt_num(r.get("step_time_s"), ".4f"),
            fmt_si(r["tokens_per_s"]) if isinstance(r.get("tokens_per_s"), (int, float)) else "-",
        ]
        for r in shown[-METRICS_TABLE_ROWS - 1 :]
    ]
    if table_rows:
        header = ("step", "train_loss", "grad_norm", "max_norm", "clipped", "lr", "step_s", "tok/s")
        lines += table(header, table_rows, "rrrrrrrr")
    return Result(m, lines)


def cmd_checkpoint(args: argparse.Namespace, cfg: Config) -> Result:
    if args.out == "-":
        raise NasError("checkpoints are only written to files: nas checkpoint JOB --out FILE.pt")
    out = Path(args.out)
    saved = download_checkpoint(cfg, args.job, args.which, out)
    lines = [
        f"wrote the {args.which} checkpoint of {args.job} (step {text(saved.get('step'))}, "
        f"{saved['bytes'] / 1e6:.1f} MB, sha256 {fmt_hash(saved.get('sha256'))}) to {out}",
        "it is a state_dict: model = reference.model.SpecGPT(reference.spec.parse(spec)); "
        f"model.load_state_dict(torch.load('{out}', weights_only=True))",
    ]
    return Result(saved, lines)


HELP_ROWS = (
    ("nas info", "time left, slots, queue, GPU time used and the current final"),
    ("nas validate SPEC.json ...", "local: errors, parameter breakdown, FLOPs, est. time, hash"),
    ("nas submit SPEC.json ... --seeds 0,1,5-9", "queue one job per (spec, seed)"),
    ("    [--stop-at N] [--note TEXT] [--tag T] [--priority high] [--checkpoints]", ""),
    ("nas wait [JOB ...] [--all] [--timeout S]", "block until a job (or all) ends; 300 s, max 540"),
    ("nas jobs [--status S] [--tag T] [--spec HASH] [--last N]", ""),
    ("", "one line per job (default: the newest 30)"),
    ("nas show JOB", "one job: details and dev curve vs the same-seed baseline and the mean"),
    ("nas specs [--sort KEY] [--top N]", "per spec: params, runs, mean dev, paired and mean delta"),
    ("nas baseline", "the reference baseline runs and their mean and sd"),
    ("nas cancel JOB ... | --queued [--tag T]", "cancel jobs"),
    ("nas ledger --out FILE.jsonl", "every finished job, with curves and specs, to a file"),
    ("nas metrics JOB [--out FILE] [--every N]", "all of a job's training statistics"),
    ("nas checkpoint JOB [--which best|final] --out FILE", ""),
    ("", "a job's saved weights (submitted with --checkpoints)"),
    ("nas final SPEC.json [--rank N] --predicted-delta X --pass-prob P [--note TEXT]", ""),
    ("", "register the spec scored at the deadline (replaceable)"),
    ("", "with your prediction (the same spec again: kept)"),
    ("", "--rank 1-3: up to 3 ranked candidates (see TASK.md)"),
    ("nas final --show | --clear-rank N", "the registered final(s); remove one rank"),
    ("nas help [COMMAND]", "this overview, or one command's options"),
)


def help_text(cfg: Config) -> list[str]:
    rows = [f"  {usage:<42} {summary}".rstrip() for usage, summary in HELP_ROWS]
    return [
        f"nas: train architecture specs on the harness GPUs (reference: {cfg.workdir}/docs/CLI.md)",
        "",
        *rows,
        "",
        "Every command takes --json (only JSON on stdout) and --out FILE (full result as JSON).",
        "Output is capped at 60 lines; a status line (time left, slots, final) follows on stderr.",
        f"Finished jobs are also appended to {cfg.ledger_path} on every call.",
        "Exit codes: 0 ok, 1 rejected or invalid, 2 usage error, 5 gateway unreachable "
        "(your jobs keep running).",
    ]


def cmd_help(args: argparse.Namespace, cfg: Config) -> Result:
    if not args.topic:
        return Result({"help": help_text(cfg)}, help_text(cfg))
    _, commands = build_parser()
    if args.topic not in commands:
        raise NasError(f"unknown command {args.topic!r}; see: nas help")
    usage = commands[args.topic].format_help().splitlines()
    return Result({"help": usage}, usage)


COMMANDS: dict[str, Callable[[argparse.Namespace, Config], Result]] = {
    "info": cmd_info,
    "validate": cmd_validate,
    "submit": cmd_submit,
    "wait": cmd_wait,
    "jobs": cmd_jobs,
    "show": cmd_show,
    "specs": cmd_specs,
    "baseline": cmd_baseline,
    "cancel": cmd_cancel,
    "ledger": cmd_ledger,
    "metrics": cmd_metrics,
    "checkpoint": cmd_checkpoint,
    "final": cmd_final,
    "help": cmd_help,
}
LOCAL_COMMANDS = frozenset({"validate", "help"})


def build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    """The `nas` parser (without the hidden `hook`) and its subcommand parsers."""
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="print only JSON on stdout"
    )
    shared.add_argument(
        "--out", metavar="FILE", default=argparse.SUPPRESS, help="write the full result to FILE"
    )
    parser = argparse.ArgumentParser(prog="nas", epilog="Run `nas help` for an overview.")
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", metavar="FILE", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    commands: dict[str, argparse.ArgumentParser] = {}

    def add(
        name: str, summary: str, parents: list[argparse.ArgumentParser] | None = None
    ) -> argparse.ArgumentParser:
        commands[name] = sub.add_parser(
            name,
            parents=[shared] if parents is None else parents,
            help=summary,
            description=summary,
        )
        return commands[name]

    add("info", "time left, slots, queue, GPU time used and the current final")
    p = add(
        "validate", "check specs locally: errors, parameter breakdown, FLOPs, est. job time, hash"
    )
    p.add_argument("files", nargs="+", metavar="SPEC.json")
    p = add("submit", "queue one job per (spec, seed)")
    p.add_argument("files", nargs="+", metavar="SPEC.json")
    p.add_argument("--seeds", required=True, help="e.g. 0,1,5-9 (seeds 0-999)")
    p.add_argument("--stop-at", type=int, help="stop after N steps of the 5,000-step schedule")
    p.add_argument("--note", help="why you ran this (at most 2 KB)")
    p.add_argument("--tag", help="a label for filtering (at most 64 chars)")
    p.add_argument("--priority", choices=("normal", "high"), default="normal")
    p.add_argument(
        "--checkpoints",
        action="store_true",
        help="keep each job's best and final weights (nas checkpoint)",
    )
    p = add("wait", "block until any (or --all) of the jobs finish; no JOB = all queued/running")
    p.add_argument("jobs", nargs="*", metavar="JOB")
    p.add_argument("--all", action="store_true", help="wait for all of them")
    p.add_argument("--timeout", type=float, default=WAIT_DEFAULT_S, help="seconds, at most 540")
    p = add("jobs", "one line per job, oldest first")
    p.add_argument("--status", choices=STATUSES)
    p.add_argument("--tag")
    p.add_argument("--spec", metavar="HASH", help="spec hash or its first 8 characters")
    p.add_argument(
        "--last", type=int, default=30, metavar="N", help="the N newest jobs (default 30)"
    )
    p = add("show", "one job: details and dev curve vs the same-seed reference run and the mean")
    p.add_argument("job", metavar="JOB")
    p = add("specs", "one line per spec: params, runs, mean best dev, paired and mean delta")
    p.add_argument("--sort", choices=("delta", "dev", "params", "n", "recent"))
    p.add_argument("--top", type=int, default=30, metavar="N")
    add("baseline", "the reference baseline runs and their mean and sd")
    p = add("cancel", "cancel jobs by id, or all queued jobs (optionally one tag)")
    p.add_argument("jobs", nargs="*", metavar="JOB")
    p.add_argument("--queued", action="store_true")
    p.add_argument("--tag")
    ledger_only = argparse.ArgumentParser(add_help=False)
    ledger_only.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    ledger_only.add_argument("--out", required=True, metavar="FILE.jsonl")
    add("ledger", "write every finished job (curves, specs) to a JSONL file", [ledger_only])
    p = add(
        "metrics",
        "a job's training statistics: loss, gradient norm, lr, step time and tokens/s every 10 "
        "steps, evaluations, memory, parameters, timings, per-conversation dev losses",
    )
    p.add_argument("job", metavar="JOB")
    p.add_argument(
        "--every",
        type=int,
        metavar="N",
        help="one step-statistics row per N steps (a multiple of 10; default: all rows in --json "
        "and --out, a sample on screen)",
    )
    checkpoint_only = argparse.ArgumentParser(add_help=False)
    checkpoint_only.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    checkpoint_only.add_argument("--out", required=True, metavar="FILE")
    p = add(
        "checkpoint",
        "download a job's best-dev or final weights (a state_dict; jobs submitted with "
        "--checkpoints)",
        [checkpoint_only],
    )
    p.add_argument("job", metavar="JOB")
    p.add_argument("--which", choices=("best", "final"), default="best")
    p = add(
        "final",
        "register the spec that is scored at the deadline (or a ranked candidate), --show the "
        "registered list, or --clear-rank one",
    )
    p.add_argument("file", nargs="?", metavar="SPEC.json")
    p.add_argument("--show", action="store_true")
    p.add_argument(
        "--rank",
        type=int,
        choices=(1, 2, 3),
        help="replace only this rank of your ranked candidates (tasks with a pass rule; rank 1 "
        "is your main pick); without --rank the spec replaces your whole list",
    )
    p.add_argument(
        "--clear-rank",
        type=int,
        choices=(1, 2, 3),
        metavar="N",
        help="remove ranked candidate N (never your only one)",
    )
    p.add_argument("--note")
    p.add_argument(
        "--predicted-delta",
        type=float,
        metavar="X",
        help="required for a new final: your estimate of its mean held-out loss difference to "
        "the reference, in nats",
    )
    p.add_argument(
        "--pass-prob",
        type=float,
        metavar="P",
        help="required for a new final in tasks with a pass rule: your probability that it passes",
    )
    p = add("help", "an overview of all commands, or one command's options")
    p.add_argument("topic", nargs="?", metavar="COMMAND")
    return parser, commands


def emit(result: Result, args: argparse.Namespace) -> None:
    body = limit_output(result.lines)
    out = getattr(args, "out", None)
    if out and args.command not in ("ledger", "checkpoint"):
        try:
            Path(out).write_text(json.dumps(result.data, indent=1) + "\n")
        except OSError as e:
            raise NasError(f"cannot write {out}: {e.strerror or e}") from e
        body.append(clip(f"full result written to {out}"))
    if args.json:
        print(json.dumps(result.data))
    elif body:
        print("\n".join(body))


def report_error(args: argparse.Namespace, code: int, message: str, detail: str = "") -> int:
    """Print an error to stderr (and as JSON on stdout with --json); returns the exit code."""
    prefix = "nas: " if code == EXIT_UNREACHABLE else "nas: error: "
    print(prefix + message + detail, file=sys.stderr)
    if args.json:
        print(json.dumps({"error": message, "exit_code": code}))
    return code


LEDGER_SYNC_THREAD = "nas-ledger-sync"


def refresh(cfg: Config, info: Json | None, timeout: float = QUICK_TIMEOUT_S) -> Json | None:
    """Sync the ledger mirror and fetch footer status (unless already known), in parallel."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix=LEDGER_SYNC_THREAD) as pool:
        sync = pool.submit(sync_ledger, cfg, timeout)
        if info is None:
            info = try_info(cfg, timeout)
        try:
            sync.result()
        except OSError as e:
            print(f"nas: could not update {cfg.ledger_path}: {e}", file=sys.stderr)
    return info


INTERRUPTED_EXIT = 130  # 128 + SIGINT, as a shell reports it
INTERRUPTED_MESSAGE = "nas: interrupted; submitted jobs keep running"


def main(argv: Sequence[str] | None = None) -> int:
    """`nas` with one line, not a traceback, when C-c interrupts it, which then ends it by SIGINT
    (`exit_interrupted`)."""
    try:
        return run_command(argv)
    except KeyboardInterrupt:
        return exit_interrupted()


def exit_interrupted() -> int:
    """After C-c: print INTERRUPTED_MESSAGE, then end the process by SIGINT the standard way
    (SIG_DFL, then the signal to itself), as a program that does not catch C-c ends.

    The shell then sees a death by SIGINT and stops the loop or `;` list the command ran in. An
    exit with status 130 looked like a normal exit: bash ran the next `nas wait` of a `for` loop
    after each C-c (key ctrlc-build; notes/ctrlc_fix.md). A second C-c ends nas at once.
    Returns 130 only where the signal cannot be raised: outside the main thread, or SIGINT
    blocked."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        can_signal = True
    except ValueError:  # not the main thread
        can_signal = False
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        pass
    try:
        print(INTERRUPTED_MESSAGE, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass
    if not can_signal:
        return INTERRUPTED_EXIT
    # A second C-c can leave the footer's ledger sync running (`refresh`); a normal exit waits for
    # it to finish appending to the mirror, and so does this.
    for thread in threading.enumerate():
        if thread.name.startswith(LEDGER_SYNC_THREAD):
            thread.join(QUICK_TIMEOUT_S)
    os.kill(os.getpid(), signal.SIGINT)
    return INTERRUPTED_EXIT


def run_command(argv: Sequence[str] | None = None) -> int:
    started = time.monotonic()  # `nas wait` keeps its --timeout from here, overhead included
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["hook"]:
        return hook_main(arguments[1:])
    try:
        cfg = load_config()
    except NasError as e:
        print(f"nas: error: {e}", file=sys.stderr)
        return EXIT_ERROR
    parser, _ = build_parser()
    try:
        args = parser.parse_args(arguments)
    except SystemExit as e:  # usage error or -h: still end with the footer
        sys.stdout.flush()
        print("\n".join(footer_lines(cfg, None, networked=False)), file=sys.stderr)
        return e.code if isinstance(e.code, int) else EXIT_USAGE
    args.command = args.command or "help"
    args.started = started
    if args.command == "help":
        args.topic = getattr(args, "topic", None)
    networked = args.command not in LOCAL_COMMANDS
    info: Json | None = None
    code = EXIT_OK
    try:
        result = COMMANDS[args.command](args, cfg)
        info = result.info
        emit(result, args)
        code = result.code
    except NasError as e:
        code = report_error(args, EXIT_ERROR, str(e))
    except GatewayUnreachable as e:
        message = "gateway unreachable; your jobs keep running"
        detail = f" (gave up after {_retries_text(e.attempts, e.seconds)}; last error: {e})"
        code, networked = report_error(args, EXIT_UNREACHABLE, message, detail), False
    if networked:
        # `nas wait` keeps its --timeout overall: the footer calls get what is left of it.
        footer_timeout = QUICK_TIMEOUT_S
        if args.command == "wait":
            budget = min(max(args.timeout, 0), WAIT_MAX_S) - (time.monotonic() - started)
            footer_timeout = min(QUICK_TIMEOUT_S, max(1.0, budget))
        info = refresh(cfg, info, footer_timeout)
    sys.stdout.flush()  # a piped stdout is block-buffered: the footer must come after the output
    print("\n".join(footer_lines(cfg, info, networked=networked)), file=sys.stderr)
    return code


# --- hidden: nas hook ----------------------------------------------------------------------------

HOOK_STATE_FILE = Path("/tmp/nas-hook-state.json")
HOOK_LOG_FILE = Path("/tmp/nas-hook-log.jsonl")
HOOK_INFO_TIMEOUT_S = 3.0
STOP_ALLOWED_S = 120  # the agent may end the episode only this close to the deadline
# A stop counts as idle (quick) when the agent did less than this much work since the previous
# continuation: wall time minus the episode's LLM seconds in between (the gateway's
# `llm_seconds`), so a model's own call latency counts neither for nor against it (fairness-r1
# F3: fast models were backed off for what slow ones did unpunished). One rule for every harness,
# computed here in the sandbox: the CLI hooks, the resume renderer and Terminus-2's renderer
# (soak-r3 SOAK-R3-1: Terminus-2's host used to pass "no command typed", a looser rule).
IDLE_WINDOW_S = 30
IDLE_REASONS = {
    "work": f"with under {IDLE_WINDOW_S} s of work outside model calls in between",
    "elapsed": f"each within {IDLE_WINDOW_S} s of the previous message",
}
# The outage rule (fairness-r3 FR3-2): a CLI that exited with an error, or any stop or exit right
# after a failed model call, is not an idle stop. It waits a fixed OUTAGE_WAIT_S (as job
# long-polls a finishing job ends) and leaves the idle streak as it was, so the time a harness
# needs to recover from a provider outage does not depend on the idle backoff. Exit codes that
# are not errors: 0, timeout's 124 at the deadline, SIGINT 130, SIGTERM 143.
OUTAGE_WAIT_S = 30
NORMAL_EXIT_CODES = frozenset({0, 124, 130, 143})
BACKOFF_BASE_S = 60
BACKOFF_MAX_S = 540
HOOK_DECISION_WORD = {"claude": "block", "codex": "block", "gemini": "deny"}
TERMINUS_PREFIX = "task_complete is ignored until the deadline."


@dataclass
class HookState:
    """Idle-backoff state shared by the hook and both renderers (one file per sandbox)."""

    last_continue: float = 0.0  # unix time the previous continuation message was issued
    idle_streak: int = 0  # k: consecutive idle stops (IDLE_WINDOW_S)
    finished: int = 0  # finished-job count when the agent last ended its turn


def load_hook_state(path: Path) -> HookState:
    try:
        raw = json.loads(path.read_text())
        return HookState(float(raw["last_continue"]), int(raw["idle_streak"]), int(raw["finished"]))
    except (OSError, ValueError, KeyError, TypeError):
        return HookState()


def save_hook_state(path: Path, state: HookState) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(asdict(state)))
        os.replace(tmp, path)
    except OSError:
        pass  # without state the next stop simply gets no backoff


def backoff_seconds(idle_streak: int) -> float:
    """min(540, 60 * 2^(k-1)) seconds for k >= 1 consecutive idle stops; 0 for k = 0."""
    if idle_streak < 1:
        return 0.0
    return float(min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** min(idle_streak - 1, 10)))


def render_continuation(
    *,
    now: float,
    deadline: float,
    status: Status | None,
    new: int,
    prefix: str = "",
    delayed_s: float = 0.0,
    idle_turns: int = 0,
    idle_rule: str = "work",
    workdir: Path = Path(DEFAULT_WORKDIR),
) -> str:
    """The continuation message (DESIGN 9.2) shared by the hook, resume fallback and Terminus-2."""
    lead = "[nas harness, automatic message]" + (f" {prefix}" if prefix else "")
    lines = [
        f"{lead} It is {fmt_hm(now)} UTC. {fmt_left(deadline - now)} remain until the deadline "
        f"({fmt_hm(deadline)} UTC). The episode does not end when you end your turn; it ends only "
        "at the deadline, and no human will reply before then."
    ]
    if status is None:
        lines.append("Status: not available right now (run `nas info`).")
    else:
        lines.append(
            f"Status: {status.busy} running, {status.queued} queued ({status.idle} of "
            f"{status.slots} GPU slots idle); {status.finished} jobs finished, {new} since you "
            f"last ended your turn. {continuation_final(status)}."
        )
        if status.final is None and deadline - now < WARN_LATE_S:
            lines.append(
                "WARNING: no final spec is registered. If none is registered at the deadline the "
                f"episode scores as a failure. Use `{final_usage(status.task)}`."
            )
    lines.append(
        f"Continue working on the task in {workdir / 'TASK.md'}. To wait for jobs, run `nas wait` "
        "instead of ending your turn."
    )
    if delayed_s > 0:
        reason = IDLE_REASONS.get(idle_rule, IDLE_REASONS["work"])
        lines.append(
            f"(This message was delayed {delayed_s:.0f} s because you ended your turn "
            f"{idle_turns} times in a row {reason}. Use `nas wait` to wait for jobs.)"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class TurnDecision:
    message: str | None  # the continuation message; None means the agent may stop
    seconds_left: float
    idle_streak: int = 0
    slept_s: float = 0.0
    live: bool = False  # the status came from the broker, not only the local deadline
    idle_rule: str | None = None  # how the stop was judged: work | elapsed | outage
    work_s: float | None = None  # wall time minus LLM seconds since the previous continuation
    woke: bool = False  # a job finished during the backoff, which ended it (streak reset)
    busy: bool = False  # jobs were queued or running during the backoff
    outage: bool = False  # the outage rule applied (an error exit or a failed last model call)
    last_llm_failed: bool | None = None  # the gateway's answer (None: unknown)


def llm_status_since(cfg: Config, since: float) -> tuple[float | None, bool | None]:
    """The gateway's `llm_seconds`: the episode's LLM seconds since `since` and whether its last
    LLM call since then failed with a fault (None for what the gateway did not answer)."""
    try:
        response = call(
            cfg, "llm_seconds", {"since": since}, timeout=HOOK_INFO_TIMEOUT_S, retry_window_s=0
        )
    except (NasError, GatewayUnreachable):
        return None, None
    value = response.get("llm_seconds")
    seconds = (
        float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None
    )
    failed = response.get("last_llm_failed")
    return seconds, failed if isinstance(failed, bool) else None


def llm_seconds_since(cfg: Config, since: float) -> float | None:
    """The episode's LLM seconds since `since` (the gateway's `llm_seconds`; None on failure)."""
    return llm_status_since(cfg, since)[0]


def backoff_wait(
    cfg: Config,
    seconds: float,
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[float, bool, bool]:
    """The idle backoff: up to `seconds`, spent as `nas wait` long-polls on the episode's jobs,
    so it ends early when any job finishes and never leaves a slot idle for the rest of a
    backoff (fairness-r1 F3: a 9-min sleep kept slots idle after their jobs ended). With nothing
    queued or running it polls again every 55 s (a background script may submit); a refusal
    for now (HTTP 429: the episode's in-flight cap or rate limit, which agent scripts share) is
    retried every BACKOFF_REFUSED_RETRY_S within the backoff (faults-r5 FR5-9: it slept out the
    rest, blind to jobs finishing); if the gateway fails otherwise it sleeps out the rest.
    Returns (seconds waited, whether a job finished, whether jobs were queued or running during
    it)."""
    start = clock()
    end = start + seconds
    busy = False
    while (left := end - clock()) > 0:
        poll = min(WAIT_POLL_MAX_S, math.floor(left))
        if poll < 1:
            sleep(left)
            break
        try:
            response = _post(cfg, "wait", {"all": False, "timeout": poll}, poll + REQUEST_TIMEOUT_S)
        except _Transient as e:
            if e.refusal is not None:  # refused for now: try again shortly
                sleep(min(BACKOFF_REFUSED_RETRY_S, max(0.0, end - clock())))
                continue
            sleep(max(0.0, end - clock()))
            break
        except NasError:
            sleep(max(0.0, end - clock()))
            break
        if response.get("finished"):
            return clock() - start, True, True
        busy = busy or bool(response.get("pending"))
        if not response.get("pending"):  # nothing to wait for: this poll's span as a sleep
            sleep(min(poll, max(0.0, end - clock())))
    return clock() - start, False, busy


def next_turn(
    cfg: Config,
    *,
    prefix: str = "",
    may_stop: bool = True,
    state_path: Path = HOOK_STATE_FILE,
    fetch_info: Callable[[], Json | None] | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    llm_seconds: Callable[[float], float | None] | None = None,
    last_llm_failed: Callable[[float], bool | None] | None = None,
    wait_jobs: Callable[[float], tuple[float, bool, bool]] | None = None,
    exit_code: int | None = None,
    failed_prefix: str | None = None,
) -> TurnDecision:
    """Decide what happens when the agent ends its turn (or its CLI exits).

    Before T-120 s the agent must continue: after the idle backoff it gets the continuation
    message with live status from `info` (3 s timeout, deadline-only text if that fails). With
    `may_stop` (the Stop/AfterAgent hook) a stop from T-120 s on is allowed; the renderers
    (may_stop=False) always return a message. Raises NasError without a deadline.

    Idle backoff: k consecutive idle stops wait min(540, 60 * 2^(k-1)) s, never past T-120 s, as
    job long-polls (`backoff_wait`): a job finishing ends the wait and resets k. A stop is idle
    when the wall time since the previous continuation minus the episode's LLM seconds in it
    (`llm_seconds`, from the gateway) is under IDLE_WINDOW_S; if the LLM seconds are not
    available, the wall time alone decides (the rule before fairness-r1 F3). The same rule for
    every harness (soak-r3 SOAK-R3-1).

    Outage rule (fairness-r3 FR3-2): when the CLI exited with an error (`exit_code` not in
    NORMAL_EXIT_CODES) or the episode's last LLM call since the previous continuation failed
    with a fault (`last_llm_failed`, from the gateway), the stop is not judged idle: the
    streak stays as it was, the wait is a fixed OUTAGE_WAIT_S (job long-polls), and the
    message carries no backoff note; with a failed call it starts with `failed_prefix` (if
    given) instead of `prefix`.
    """
    fetch = fetch_info or (lambda: try_info(cfg, HOOK_INFO_TIMEOUT_S))
    answers: dict[float, tuple[float | None, bool | None]] = {}

    def gateway_status(since: float) -> tuple[float | None, bool | None]:
        if since not in answers:  # one gateway call for both answers
            answers[since] = llm_status_since(cfg, since)
        return answers[since]

    def jobs_or_sleep(seconds: float) -> tuple[float, bool, bool]:
        return backoff_wait(cfg, seconds, clock=clock, sleep=sleep)

    def gateway_seconds(since: float) -> float | None:
        return gateway_status(since)[0]

    def gateway_failed(since: float) -> bool | None:
        # With injected LLM seconds (tests) and no answer for this, nothing is known.
        return None if llm_seconds is not None else gateway_status(since)[1]

    llm = llm_seconds or gateway_seconds
    failed_last = last_llm_failed or gateway_failed
    waiter = wait_jobs or jobs_or_sleep
    state = load_hook_state(state_path)
    now = clock()
    deadline = cfg.deadline
    if deadline is None:
        status = parse_status(fetch())
        if status is None:
            raise NasError("the deadline is unknown: NAS_DEADLINE_UTC is not set")
        deadline = status.deadline
    if may_stop and deadline - now <= STOP_ALLOWED_S:
        return TurnDecision(None, deadline - now)
    work: float | None = None
    error_exit = exit_code is not None and exit_code not in NORMAL_EXIT_CODES
    call_failed = failed_last(max(0.0, state.last_continue))
    outage = error_exit or call_failed is True
    if outage:
        quick, rule = False, "outage"
    elif state.last_continue <= 0:  # the first stop: there was no previous continuation
        quick, rule = False, "work"
    else:
        elapsed = now - state.last_continue
        spent = llm(state.last_continue)
        rule = "elapsed" if spent is None else "work"
        work = elapsed if spent is None else max(0.0, elapsed - spent)
        quick = work < IDLE_WINDOW_S
    if outage:
        streak = state.idle_streak  # neither idle nor busy: the streak is left as it was
        wanted = float(OUTAGE_WAIT_S)
    else:
        streak = state.idle_streak + 1 if quick else 0
        wanted = backoff_seconds(streak)
    budget = min(wanted, max(0.0, deadline - now - STOP_ALLOWED_S))
    slept, woke, busy = waiter(budget) if budget > 0 else (0.0, False, False)
    status = parse_status(fetch())  # fresh after the backoff; the broker's deadline wins
    if status is not None:
        deadline = status.deadline
    now = clock()
    kept = 0 if woke and not outage else streak  # a job finished: the streak starts over
    if may_stop and deadline - now <= STOP_ALLOWED_S:
        return TurnDecision(
            None,
            deadline - now,
            streak,
            slept,
            status is not None,
            rule,
            work,
            woke,
            busy,
            outage,
            call_failed,
        )
    finished = state.finished if status is None else status.finished
    message = render_continuation(
        now=now,
        deadline=deadline,
        status=status,
        new=max(0, finished - state.finished),
        prefix=failed_prefix if call_failed and failed_prefix else prefix,
        delayed_s=0.0 if outage else slept,
        idle_turns=streak + 1,
        idle_rule=rule,
        workdir=cfg.workdir,
    )
    save_hook_state(state_path, HookState(clock(), kept, finished))
    return TurnDecision(
        message,
        deadline - now,
        kept,
        slept,
        status is not None,
        rule,
        work,
        woke,
        busy,
        outage,
        call_failed,
    )


def hook_response(fmt: str, message: str | None) -> str:
    """Hook stdout: Claude Code/Codex Stop `block`, Gemini CLI AfterAgent `deny`; `{}` allows."""
    if message is None:
        return "{}"
    return json.dumps({"decision": HOOK_DECISION_WORD[fmt], "reason": message})


def read_hook_input(stream: IO[str]) -> Json:
    try:
        data = json.loads(stream.read() or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def log_hook(path: Path, record: Json) -> None:
    try:
        with path.open("a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass  # the log is diagnostics only


def hook_main(argv: Sequence[str]) -> int:
    """`nas hook --format F` (stdin: the CLI's hook JSON) or `--render-resume/--render-terminus`."""
    parser = argparse.ArgumentParser(prog="nas hook")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--format", choices=tuple(HOOK_DECISION_WORD))
    mode.add_argument("--render-resume", action="store_true")
    mode.add_argument("--render-terminus", action="store_true")
    # Deprecated no-ops (Terminus-2's host passed its own idle rule until soak-r3 SOAK-R3-1; the
    # sandbox's work rule now applies to every harness).
    activity = parser.add_mutually_exclusive_group()
    activity.add_argument("--idle", action="store_true", help=argparse.SUPPRESS)
    activity.add_argument("--active", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--agent", default="The agent", help="resume: the CLI that exited")
    parser.add_argument("--reason", default="unknown reason", help="resume: why it exited")
    parser.add_argument("--exit-code", type=int, default=None, help="resume: the CLI's exit code")
    parser.add_argument("--state-file", type=Path, default=HOOK_STATE_FILE)
    parser.add_argument("--log-file", type=Path, default=HOOK_LOG_FILE)
    args = parser.parse_args(argv)
    CLIENT["user_agent"] = HOOK_USER_AGENT
    hook_input = read_hook_input(sys.stdin) if args.format else {}
    failed_prefix: str | None = None
    exit_code: int | None = None
    if args.format:
        prefix, mode_name = "", "hook"
    elif args.render_terminus:
        prefix, mode_name = TERMINUS_PREFIX, "terminus"
    else:
        prefix = f"{args.agent} exited ({args.reason}) and was restarted in the same session."
        failed_prefix = (
            f"{args.agent} exited ({args.reason}) after failed model calls and was restarted "
            "in the same session."
        )
        mode_name, exit_code = "resume", args.exit_code
    record: Json = {"t": round(time.time(), 1), "mode": mode_name, "format": args.format}
    if exit_code is not None:
        record["exit_code"] = exit_code
    try:
        decision = next_turn(
            load_config(),
            prefix=prefix,
            may_stop=bool(args.format),
            state_path=args.state_file,
            exit_code=exit_code,
            failed_prefix=failed_prefix,
        )
    except NasError as e:
        CLIENT["user_agent"] = CLI_USER_AGENT
        log_hook(args.log_file, {**record, "error": str(e)})
        if args.format:  # cannot enforce the deadline: let the agent stop (the resume path remains)
            print(hook_response(args.format, None))
            return EXIT_OK
        print(f"nas hook: error: {e}", file=sys.stderr)
        return EXIT_ERROR
    record.update(
        decision="continue" if decision.message else "allow",
        seconds_left=round(decision.seconds_left),
        k=decision.idle_streak,
        slept_s=round(decision.slept_s),
        woke=decision.woke,
        busy=decision.busy,
        idle_rule=decision.idle_rule,
        work_s=None if decision.work_s is None else round(decision.work_s, 1),
        outage=decision.outage,
        last_llm_failed=decision.last_llm_failed,
        live=decision.live,
        event=hook_input.get("hook_event_name"),
        stop_hook_active=hook_input.get("stop_hook_active"),
    )
    CLIENT["user_agent"] = CLI_USER_AGENT
    log_hook(args.log_file, record)
    print(hook_response(args.format, decision.message) if args.format else decision.message)
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:  # e.g. `nas jobs | head -3`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(EXIT_ERROR)
