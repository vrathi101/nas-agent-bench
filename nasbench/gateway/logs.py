"""Per-call gateway records and where they are written.

Every request the gateway receives produces exactly one JSON record (DESIGN section 6), appended
to `<episode>.jsonl` (`_unauthenticated.jsonl` when no valid key was presented). The records are
the source of truth for tokens, cost, latency and policy violations.
"""

from __future__ import annotations

import asyncio
import bisect
import json
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from nasbench.gateway.pricing import CostSource, Usage, call_cost

Kind = Literal["llm", "nas", "other"]
# Where a record's usage came from when not from the response itself: OpenRouter's billing record
# of the generation, or an estimate for a response cut before its usage (client disconnect).
UsageSource = Literal["openrouter_generation", "estimated"]
UNAUTHENTICATED = "_unauthenticated"
# Finish reasons of HTTP-200 responses that did not end normally (compared case-insensitively):
# Gemini's malformed or unexpected function calls (unbilled, often no text), safety and recitation
# stops, OpenRouter's `error` finish, refusals, failed or truncated responses. The summary counts
# them by reason instead of letting them pass as clean 200s.
ABNORMAL_STOP_REASONS = frozenset(
    {
        "malformed_function_call",
        "unexpected_tool_call",
        "too_many_tool_calls",
        "error",
        "safety",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
        "image_safety",
        "language",
        "other",
        "finish_reason_unspecified",
        "content_filter",
        "refusal",
        "failed",
        "incomplete:content_filter",
        "incomplete:max_output_tokens",
        "max_tokens",
        "length",
        "model_context_window_exceeded",
    }
)


def abnormal_stop(record: dict[str, Any]) -> str | None:
    """The finish reason of a 200 LLM response that did not end normally, else None."""
    reason = record.get("stop_reason")
    if record.get("kind") != "llm" or record.get("status") != 200 or not isinstance(reason, str):
        return None
    return reason if reason.lower() in ABNORMAL_STOP_REASONS else None


class LogSink(Protocol):
    async def write(self, record: dict[str, Any]) -> None: ...


class MemoryLogSink:
    """Keeps records in a list (tests and local runs)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    async def write(self, record: dict[str, Any]) -> None:
        self.records.append(record)


class JsonlLogSink:
    """Appends each record to `<directory>/<episode>.jsonl` (a Volume mount on Modal)."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict[str, Any]) -> None:
        name = str(record.get("episode") or UNAUTHENTICATED).replace("/", "_")
        with open(self.directory / f"{name}.jsonl", "a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")

    async def write(self, record: dict[str, Any]) -> None:
        await asyncio.to_thread(self._append, record)


USER_AGENT_CHARS = 120
WEB_SEARCH_FEE_USD = 0.01  # Anthropic's per-search fee ($10 per 1,000), billed beyond tokens


def user_agent(headers: Any) -> str | None:
    """A request's User-Agent header, cut to USER_AGENT_CHARS (None if absent)."""
    value = headers.get("user-agent")
    return value[:USER_AGENT_CHARS] if isinstance(value, str) else None


ORIGIN_HEADER = "x-nasbench-origin"  # the egress proxy's own header (security-r6 SEC-R6-3)
SANDBOX_ORIGIN = "sandbox"


def request_origin(headers: Any) -> str | None:
    """Where a request came from: "sandbox" when an episode's egress proxy relayed it (the proxy
    sets the header on every request, overwriting any client value), None for a direct call.
    In proxy egress mode the Harbor host's calls (Terminus-2's LLM loop, HostNas) go through
    the same proxy, so they are "sandbox" too: this tells proxied from direct calls, not the
    host from the sandbox. On the common track the key does that (`key_scope`: the host's
    model calls carry its LLM-only key, which the sandbox never holds; hardening key split)."""
    value = headers.get(ORIGIN_HEADER)
    return str(value)[:32] if isinstance(value, str) else None


def _now() -> float:
    return time.perf_counter()


@dataclass
class CallRecord:
    """Mutable state of one call while it runs; `to_json` renders the log record."""

    route: str
    path: str
    method: str
    kind: Kind = "llm"
    transport: Literal["http", "ws"] = "http"
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    ts: float = field(default_factory=time.time)
    started: float = field(default_factory=_now)
    episode_id: str | None = None
    model: str | None = None
    stream: bool | None = None
    status: int | None = None
    upstream_sent: float | None = None
    first_byte: float | None = None
    # The first event with generated content (a text, reasoning or tool-call delta, a content
    # block, or the final usage; keepalives, SSE comments and stream framing do not count):
    # `ttfc_s`, which tells a provider stall from a long reply (faults-r6 FR6-1).
    first_content: float | None = None
    ended: float | None = None
    bytes_in: int = 0
    bytes_out: int = 0
    usage: Usage | None = None
    violation: str | None = None
    rewrites: list[str] = field(default_factory=lambda: [])
    upstream_request_id: str | None = None
    served_by: str | None = None
    # The provider's own name for the model that served the call and its service tier
    # (fairness-r9 FR9-3: several roster ids are moving aliases; a tier other than the default
    # changes latency and price).
    served_model: str | None = None
    service_tier: str | None = None
    stop_reason: str | None = None
    # A refusal's `stop_details` (`TapResult.stop_details`: category, explanation), logged
    # only when the response carried one (review e2ereview).
    stop_details: dict[str, Any] | None = None
    error: str | None = None
    betas: str | None = None
    usage_source: UsageSource | None = None
    refusal: str | None = None  # the gateway's refusal code (`GatewayError.code`), if it refused
    wait_poll_s: float | None = None  # `nas wait`: the poll time asked of the broker
    ws: dict[str, Any] | None = None  # a WebSocket's lifecycle (its own record, kind "other")
    # The client's User-Agent (first USER_AGENT_CHARS): which client made the call, so a harness
    # CLI's abandoned call can be told from an agent script's own (security-r2 SEC-R2-4).
    user_agent: str | None = None
    # "sandbox" when the call came through the episode's egress proxy (`request_origin`).
    origin: str | None = None
    # The scope of the key that authenticated the call ("all", "nas" or "llm"; None if none
    # did): on the common track an "llm" call is the Harbor host's by construction, and a "nas"
    # key on a model route is a refused sandbox attempt (hardening key split).
    key_scope: str | None = None
    finalized: bool = False
    # An answered model call whose body carried no usage the gateway could read: its usage was
    # recovered or estimated (`usage_source`) and the record says so (security-r5 SEC-R5-1).
    usage_missing: bool = False
    # Server-side tool uses the response reported (`TapResult.server_tool_requests` etc.): the
    # policy refuses every server tool, so any is a bypass (security-r6 SEC-R6-1).
    server_tool_requests: int = 0
    web_search_requests: int = 0
    server_tool_blocks: int = 0
    # Not logged: what usage recovery needs when a response is cut before its final usage event.
    cut: bool = False  # the upstream answered 2xx but the response did not reach its end
    streamed_chars: int = 0  # generated text relayed before the cut
    reasoning_chars: int = 0  # visible reasoning text in the response (logged)
    prompt_estimate: int | None = None  # request text / CHARS_PER_TOKEN (no exact count known)
    continues_previous: bool = False  # WebSocket `previous_response_id`: the prompt is larger
    response_id: str | None = None  # from the response body (OpenRouter: the generation id)

    def mark_upstream_sent(self) -> None:
        self.upstream_sent = _now()

    def mark_first_byte(self) -> None:
        if self.first_byte is None:
            self.first_byte = _now()

    def mark_first_content(self) -> None:
        if self.first_content is None:
            self.first_content = _now()

    def server_tool_uses(self) -> int:
        return max(self.server_tool_requests, self.server_tool_blocks)

    def cost(self) -> tuple[float | None, CostSource | None]:
        if self.usage is None or self.model is None:
            return None, None
        cost, source = call_cost(self.model, self.usage, self.ts)
        if cost is not None and source == "list" and self.web_search_requests:
            # Anthropic's web search fee, on top of the tokens (a provider-reported cost
            # already includes it).
            cost += self.web_search_requests * WEB_SEARCH_FEE_USD
        return cost, source

    def to_json(self) -> dict[str, Any]:
        ended = self.ended if self.ended is not None else _now()

        def since_start(t: float | None) -> float | None:
            return None if t is None else round(t - self.started, 4)

        cost, cost_source = self.cost()
        tokens = None if self.usage is None else self.usage.to_json()
        reported = self.reasoning_reported()
        if tokens is not None and reported is False:
            tokens["reasoning"] = None  # reasoning text came back but usage said 0: unknown
        return {
            "ts": datetime.fromtimestamp(self.ts, UTC).isoformat(timespec="milliseconds"),
            "request_id": self.request_id,
            "episode": self.episode_id,
            "kind": self.kind,
            "route": self.route,
            "path": self.path,
            "method": self.method,
            "transport": self.transport,
            "model": self.model,
            "stream": self.stream,
            "status": self.status,
            "latency_s": round(ended - self.started, 4),
            "ttfb_s": since_start(self.first_byte),
            "ttfc_s": since_start(self.first_content),
            "overhead_s": since_start(self.upstream_sent),
            "tokens": tokens,
            "reasoning_chars": self.reasoning_chars,
            "reasoning_reported": reported,
            "cost_usd": None if cost is None else round(cost, 8),
            "cost_source": cost_source,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "violation": self.violation,
            "rewrites": self.rewrites,
            "upstream_request_id": self.upstream_request_id,
            "served_by": self.served_by,
            "served_model": self.served_model,
            "service_tier": self.service_tier,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "betas": self.betas,
            "usage_source": self.usage_source,
            "refusal": self.refusal,
            "wait_poll_s": self.wait_poll_s,
            "user_agent": self.user_agent,
            "origin": self.origin,
            "key_scope": self.key_scope,
            **({"stop_details": self.stop_details} if self.stop_details is not None else {}),
            **({"ws": self.ws} if self.ws is not None else {}),
            **({"usage_missing": True} if self.usage_missing else {}),
            **({"server_tools": self._server_tools()} if self.server_tool_uses() else {}),
            **({"iterations": its} if (its := self._iterations()) is not None else {}),
        }

    def _server_tools(self) -> dict[str, int]:
        return {
            "requests": self.server_tool_requests,
            "web_search_requests": self.web_search_requests,
            "blocks": self.server_tool_blocks,
        }

    def _iterations(self) -> list[dict[str, Any]] | None:
        return None if self.usage is None else self.usage.iterations_json()

    def reasoning_reported(self) -> bool | None:
        """False when the response carried reasoning text but its usage reported no reasoning
        tokens (MiMo V2.5 Pro on DigitalOcean, StepFun's endpoint: the reasoning is billed as
        output, but the count is missing), True when it reported some, None otherwise. Records
        with False log `tokens.reasoning` as None, "not reported by the endpoint"."""
        if self.usage is None:
            return None
        if self.usage.reasoning_tokens:
            return True
        return False if self.reasoning_chars > 0 else None

    def generation_id(self) -> str | None:
        """The OpenRouter generation id (`gen-...`) of this call, if known."""
        for candidate in (self.upstream_request_id, self.response_id):
            if candidate is not None and candidate.startswith("gen-"):
                return candidate
        return None


Fault = Literal["provider", "harness"]
# Calls that end this close to the deadline are the harness closing the episode (the agent CLI is
# interrupted at the deadline), not lost time.
DEADLINE_GRACE_S = 30.0
# Gateway refusals of a request's own format (unparseable JSON, unsupported or malformed
# compression, too many JSON values): whoever sent the request caused them, so they are not
# harness lost time (security-r1 SEC-R1-4: an agent script's malformed calls must not void an
# episode). `no_upstream_key` (a route not configured) and `internal` stay harness faults.
REQUEST_FORMAT_REFUSALS = frozenset({"bad_json", "encoding", "json_size"})
# An SSE stream or JSON body that was already complete when the upstream connection broke (the
# record keeps the reason, but the client got the whole response: not a failure; faults-r1 F1).
BROKE_AFTER_COMPLETE = "after the response completed"
WS_RECYCLE = "connection limit reached"  # OpenAI's 60-minute Responses WebSocket limit
# `nas wait` long-polls: the CLI gives up on a poll this long after its requested poll time
# (`nas.REQUEST_TIMEOUT_S`); records from before `wait_poll_s` was logged polled at most 55 s.
WAIT_CLIENT_SLACK_S = 30.0
WAIT_POLL_DEFAULT_S = 55.0
# A refused 4xx costs only its own latency when a successful call of any kind follows within this
# long: more than the longest legitimate silence of a working agent (a Terminus-2 command wait of
# 600 s, or a `nas wait` poll). A dead CLI or LLM loop has no success after its 400s, so its run
# extends to the next success or the deadline (fairness-r2 FR2-1: a Terminus-2 history-format
# 400 storm, 48 failures over 10 min and no success after, cost 2 s under the old rule).
BOUNDED_FOLLOW_S = 660.0


# LLM-route paths answered without a usage because they generate nothing and are free.
FREE_PATH_SUFFIXES = ("/count_tokens",)


def free_call(path: Any) -> bool:
    """A free LLM-route call (Anthropic `count_tokens`): answered with no usage, costs $0."""
    return str(path or "").endswith(FREE_PATH_SUFFIXES)


def no_usage_call(record: Mapping[str, Any]) -> bool:
    """An answered (200, not failed by a fault) model call that reported no prompt tokens: no
    usage block, OpenRouter's all-zero one (unbilled), or a body whose usage the gateway could
    not read (`usage_missing`, then estimated). Free calls (count_tokens) are not counted."""
    if record.get("kind") != "llm" or record.get("status") != 200 or free_call(record.get("path")):
        return False
    if call_fault(dict(record)) is not None:
        return False  # a failure: counted (and its usage recovered or estimated) as such
    tokens: Any = record.get("tokens")
    has_input = isinstance(tokens, dict) and bool(tokens.get("input"))  # pyright: ignore
    return not has_input or bool(record.get("usage_missing"))


def usage_unknown(record: Mapping[str, Any]) -> bool:
    """`no_usage_call` without OpenRouter's all-zero usage: no usage block at all, or one the
    gateway could not read (`usage_missing`), so the call's spend is missing or estimated
    (security-r5 SEC-R5-1: `/responses/compact` answers were logged with no tokens and $0,
    invisible to the spend monitor and the episode's totals)."""
    return no_usage_call(record) and (
        record.get("tokens") is None or bool(record.get("usage_missing"))
    )


def server_tool_call(record: Mapping[str, Any]) -> bool:
    """An answered call whose response reported a server-side tool use (`server_tools`): the
    policy refuses every server tool, so this is a bypass (security-r6 SEC-R6-1)."""
    tools = record.get("server_tools")
    if not isinstance(tools, dict):
        return False
    return any(
        isinstance(v, int) and v > 0
        for v in tools.values()  # pyright: ignore[reportUnknownVariableType]
    )


def client_abort(record: dict[str, Any]) -> bool:
    """An LLM call the client gave up on: HTTP 408 / 499, or a client disconnect or close."""
    status = int(record.get("status") or 0)
    error = str(record.get("error") or "").lower()
    return status in (408, 499) or "client disconnected" in error or "client closed" in error


def harness_client(record: Mapping[str, Any], harness_uas: Sequence[str] | None) -> bool:
    """Whether the call came from the cell's harness client.

    By key first (hardening key split, 2026-11-15): a call made with an episode's LLM-only key
    (`key_scope` "llm") is the harness's by construction, since only the Harbor host holds that
    key (Terminus-2's LLM loop, the common track); a call with a nas-only key (`key_scope`
    "nas", the sandbox's) is not (the gateway refuses it on every model route, so it never
    reaches a provider). User-Agents, the proxy's `origin` and the withdrawn SEC-R6-3 forgery
    rule play no part for such records.

    Combined keys (scope "all": the native and exploratory tracks, whose CLIs call the model
    from inside the sandbox) and records logged before the split keep the User-Agent rule: the
    logged User-Agent prefix (`harness_uas`, e.g. `claude-cli/`; security-r2 SEC-R2-4). A
    record logged before the User-Agent was (no `user_agent` key, before 2026-11-14) or a cell
    with no known prefixes counts as the harness's (the rule before). Since hardening round 6
    (security-r6 SEC-R6-3) a logged record with no User-Agent is not the harness's: every
    harness client sends one. There a forged harness User-Agent from an agent script stays
    detectable only by review (out of scope: native track)."""
    scope = record.get("key_scope")
    if scope == "llm":
        return True
    if scope == "nas":
        return False
    if harness_uas is None:
        return True
    if "user_agent" not in record:
        return True  # logged before the User-Agent was
    ua = record.get("user_agent")
    return isinstance(ua, str) and ua.startswith(tuple(harness_uas))


def ws_recycle(record: Mapping[str, Any]) -> bool:
    """OpenAI's answer to the first request after 60 minutes on a Responses WebSocket ("...
    connection limit reached ..."): the client reconnects at once, a provider recycle, not a
    failed call (soak-r4 SOAK-R4-7)."""
    return record.get("transport") == "ws" and WS_RECYCLE in str(record.get("error") or "").lower()


def call_fault(record: dict[str, Any], harness_uas: Sequence[str] | None = None) -> Fault | None:
    """Whose fault a failed call was, from the gateway's own status and error text; None for a
    call that did not fail (or failed by the agent's choice: policy violations, its own
    concurrency, unknown jobs, request bodies the gateway could not parse).

    - provider: the provider (or the network to it) failed: upstream 5xx or 429, upstream
      timeout or unreachable, a stream that broke or ended in an error (OpenRouter's `error`
      finish, an in-stream error event).
    - harness: our side failed the agent: the client gave up on a call (Gemini CLI's 60 s header
      limit, a CLI killed and resumed), a body that never arrived, a route not configured, an
      upstream 4xx (the provider refused what the harness or the gateway's translation sent),
      an internal gateway error, or the broker unavailable / timed out on a `nas` call.

    A client abort (408, 499, a client disconnect) is the harness's only if the call came from
    the cell's harness client (`harness_client`; security-r2 SEC-R2-4): an agent script's own
    client timeouts are its own (15 aborts at 60 s would void an honest 4-h episode).
    """
    if record.get("violation") is not None:
        return None
    if record.get("refusal") in REQUEST_FORMAT_REFUSALS:
        return None
    status = int(record.get("status") or 0)
    error = str(record.get("error") or "").lower()
    if ws_recycle(record):
        return None
    if record.get("kind") == "nas":
        return "harness" if status in (502, 503, 504) else None
    if record.get("kind") != "llm":
        return None
    if record.get("refusal") == "internal":
        return "harness"
    if client_abort(record):
        return "harness" if harness_client(record, harness_uas) else None
    if status == 429 and "too many concurrent" in error:
        return None  # the gateway's per-key cap: the agent's own concurrency, refused at once
    if status == 503 and "not configured" in error:
        return "harness"
    if status >= 500 or status == 429:
        return "provider"
    if 400 <= status < 500:
        return "harness"
    if status == 200 and BROKE_AFTER_COMPLETE in error:
        return None
    if status == 200 and (error or str(record.get("stop_reason") or "").lower() == "error"):
        return "provider"
    return None


def _start_unix(record: dict[str, Any]) -> float | None:
    ts = record.get("ts")
    if not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _union_seconds(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for lo, hi in sorted(intervals):
        if hi > end:
            total += hi - max(lo, end)
            end = hi
    return total


def _bounded(record: dict[str, Any]) -> bool:
    """A 4xx other than 408/429/499: clients do not back off and retry those (it was the
    request), so it costs its own latency only (security-r1 SEC-R1-4)."""
    status = int(record.get("status") or 0)
    return 400 <= status < 500 and status not in (408, 429, 499)


def wait_poll_s(record: dict[str, Any]) -> float | None:
    """The poll time a `nas wait` record asked the broker for (None for other records)."""
    if record.get("kind") != "nas" or not str(record.get("path") or "").endswith("/wait"):
        return None
    poll = record.get("wait_poll_s")
    if isinstance(poll, int | float) and not isinstance(poll, bool) and poll >= 0:
        return float(poll)
    return WAIT_POLL_DEFAULT_S


def hung_wait(record: dict[str, Any], latency_s: float) -> bool:
    """A `nas wait` long-poll that outlived its poll time and failed (the broker died while it
    waited, faults-r1 F4), or that the client abandoned (latency past poll + the CLI's slack,
    even if the gateway later logged a 200)."""
    poll = wait_poll_s(record)
    if poll is None:
        return False
    if latency_s > poll + WAIT_CLIENT_SLACK_S:
        return True
    return call_fault(record) == "harness" and latency_s >= poll


# start, end, stream, fault, how. stream: "llm" (the cell's harness client, `harness_client`),
# "llm-other" (LLM calls from any other client: agent scripts) or "nas". how: "run" (extends a
# run), "own" (a bounded 4xx), "wait" (a hung `nas wait`), "ok" (succeeded), "refused" (the
# agent's own refusal), "close" (the deadline close)
Timed = tuple[float, float, str, Fault | None, str]


Spans = dict[Fault, list[tuple[float, float]]]


def lost_time(
    records: Iterable[dict[str, Any]],
    deadline_unix: float | None = None,
    grace_s: float = DEADLINE_GRACE_S,
    harness_uas: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Wall time an episode lost to failed calls, by fault (`lost_spans`), in seconds."""
    spans, calls = lost_spans(records, deadline_unix, grace_s, harness_uas)
    return {
        "provider_error_seconds": round(_union_seconds(spans["provider"]), 1),
        "harness_error_seconds": round(_union_seconds(spans["harness"]), 1),
        "provider_error_calls": calls["provider"],
        "harness_error_calls": calls["harness"],
    }


def union_seconds(intervals: Iterable[tuple[float, float]]) -> float:
    """Seconds covered by the union of `intervals`."""
    return _union_seconds(list(intervals))


def lost_spans(
    records: Iterable[dict[str, Any]],
    deadline_unix: float | None = None,
    grace_s: float = DEADLINE_GRACE_S,
    harness_uas: Sequence[str] | None = None,
    error_exits: Sequence[float] = (),
) -> tuple[Spans, dict[Fault, int]]:
    """Wall time an episode lost to failed calls, by fault (`call_fault`), cut at the deadline:
    the lost intervals and the failed calls of each fault.

    Failed calls come in runs: a 429 fails in 0.1-0.6 s and the time lost is the client's retry
    backoff between failures, which no record covers (Muse Glimmer 30B: 25 429s, 5.1 s of call
    time, 109 s of wall time; notes/roster_mock/west.md H1). So for each stream of calls in
    start order (the harness client's LLM calls, other clients' LLM calls, `nas` calls), a run
    of consecutive failed calls of one fault counts from the first failed call's start to the
    start of the next call of its stream that did not fail with that fault (a success, an
    agent-side refusal, or a failure of the other fault, which starts its own run).

    Past its last failure a run of the harness client's LLM failures (`harness_client`) extends
    to the next answered LLM call of the harness client, else to the end of the window: the
    harness's own `nas` calls (`nas hook`'s `llm_seconds`, its backoff `wait` polls and `info`,
    the host's HostNas) and an agent script's calls do not show that the agent's model loop is
    working again (amended 2026-11-14, notes/hardening.md round 3, fairness-r3 FR3-1: a native
    CLI that exited after a provider outage was counted until the resume hook's first `nas`
    call, 0.5 s after the exit, so its idle backoff and restart were never counted, while
    Terminus-2's host-side failures counted to the next answered call). Any other run (other
    clients' LLM calls, `nas` calls) extends at most to the next successful call of any kind and,
    if nothing follows at all, to the end of the window (without one: the last failed call's
    end), so an agent script's failures cannot void an honest episode (security-r1 SEC-R1-4).
    Overlapping spans of one fault are counted once. Calls failed by a client disconnect within
    `grace_s` of the deadline are the episode's close and not counted.

    Two kinds of failed call cost their own span only and never extend a run (amended
    2026-11-14, notes/hardening.md rounds 1 to 3):
    - a 4xx other than 408/429/499 (`_bounded`) that a success follows within
      BOUNDED_FOLLOW_S: the request was refused and the agent went on working. For the harness
      client's LLM calls that success must be an answered LLM call of the harness client, and
      no native CLI error exit (`error_exits`: the unix ends of the trial's segments whose
      return code is not in NORMAL_EXIT_CODES, host-side `segments.jsonl`) may fall between
      the 4xx's start and that answer: a CLI that exited on the refusal and was restarted lost
      the whole time to the answer (amended 2026-11-14, notes/hardening.md round 4, faults-r4
      FR4-1: Gemini CLI exited 144 on each of 10 reasoning-state 400s and was resumed after
      the outage rule's 30 s; the old rule counted 5.8 s for 325 s lost). For other calls, a
      successful call of any kind. Without one it is an ordinary failure of its run (a dead
      CLI or loop);
    - a hung `nas wait` long-poll (`hung_wait`): it costs the time from when its poll would have
      returned (start + `wait_poll_s`) to the earliest of its end, the CLI's own timeout (poll +
      WAIT_CLIENT_SLACK_S) and the agent's next call of any kind; never the gateway's 120 s.
    A client abort from another client than the cell's harness (`harness_uas`, `call_fault`) is
    no fault and does not count as a success either. `deadline_unix` is the end of the
    episode's window: callers pass the earlier of the deadline and the close (fairness-r2).
    DESIGN section 10 voids an episode whose provider + harness seconds exceed 15 min or 5% of
    its wall time (`nasbench.scoring.void`)."""
    spans: Spans = {"provider": [], "harness": []}
    calls: dict[Fault, int] = {"provider": 0, "harness": 0}
    timed: list[Timed] = []
    for record in records:
        start = _start_unix(record)
        kind = record.get("kind")
        if start is None or kind not in ("llm", "nas"):
            continue
        stream = str(kind)
        if kind == "llm" and not harness_client(record, harness_uas):
            stream = "llm-other"
        latency = float(record.get("latency_s") or 0.0)
        end = start + latency
        fault = call_fault(record, harness_uas)
        how = "run"
        if hung_wait(record, latency):
            fault, how = "harness", "wait"
            poll = wait_poll_s(record) or 0.0
            start, end = start + poll, min(end, start + poll + WAIT_CLIENT_SLACK_S)
        elif fault is not None and _bounded(record):
            how = "own"
        elif fault is None and kind == "llm" and client_abort(record):
            how = "refused"  # another client's abort: not ours, and not a success
        elif fault is None:
            how = "ok" if int(record.get("status") or 0) < 400 else "refused"
        if fault == "harness" and deadline_unix is not None and end >= deadline_unix - grace_s:
            fault, how = None, "close"  # the episode's close, not lost time
        timed.append((start, end, stream, fault, how))
    timed.sort()
    successes = sorted(t[0] for t in timed if t[4] == "ok")
    answers = sorted(t[0] for t in timed if t[4] == "ok" and t[2] == "llm")

    def next_success(after: float, stream: str) -> float | None:
        """The next success that ends a run of `stream` (its tail cap)."""
        found = answers if stream == "llm" else successes
        i = bisect.bisect_left(found, after)
        return found[i] if i < len(found) else None

    # A refused 4xx stays bounded only if the agent went on working (BOUNDED_FOLLOW_S) and, for
    # the harness client, its CLI did not exit with an error before the next answer.
    exits = sorted(error_exits)
    for i, (start, end, stream, fault, how) in enumerate(timed):
        if how == "own":
            following = next_success(end, stream)
            if following is None or following - end > BOUNDED_FOLLOW_S:
                timed[i] = (start, end, stream, fault, "run")
            elif stream == "llm" and exits:
                j = bisect.bisect_left(exits, start)
                if j < len(exits) and exits[j] <= following:
                    timed[i] = (start, end, stream, fault, "run")

    def next_call(after: float) -> float | None:
        later = [t[0] for t in timed if t[0] > after and t[4] != "wait"]
        return min(later, default=None)

    for start, end, _, fault, how in timed:
        if fault is None or how == "run":
            continue
        calls[fault] += 1
        if how == "wait":
            following = next_call(start)
            end = min(end, following) if following is not None else end
        spans[fault].append((start, end))
    for stream in ("llm", "llm-other", "nas"):
        run: tuple[Fault, float, float] | None = None  # fault, first start, last failed end
        for start, end, _, fault, how in (t for t in timed if t[2] == stream):
            if run is not None and (how != "run" or fault != run[0]):
                cap = next_success(run[2], stream)
                closed = start if cap is None else min(start, cap)
                spans[run[0]].append((run[1], max(closed, run[2])))
                run = None
            if fault is None or how != "run":
                continue
            calls[fault] += 1
            run = (fault, start, end) if run is None else (fault, run[1], max(run[2], end))
        if run is not None:
            closed = deadline_unix if deadline_unix is not None else run[2]
            if (cap := next_success(run[2], stream)) is not None:
                closed = min(closed, cap)
            spans[run[0]].append((run[1], max(closed, run[2])))
    for fault, intervals in spans.items():
        clipped = [
            (lo, min(hi, deadline_unix) if deadline_unix is not None else hi)
            for lo, hi in intervals
        ]
        spans[fault] = [(lo, hi) for lo, hi in clipped if hi > lo]
    return spans, calls


# A harness-client LLM call that waited this long beyond what its reply needed, or a call cut at
# the close with no content for this long, is a provider stall (faults-r6 FR6-1: a provider
# that held a call 600 s before any content and then answered was counted 0 s; production's
# largest first byte in 6,635 answered calls was 37.8 s).
STALL_MIN_S = 60.0
# The cell's generation rate (output tokens incl. reasoning per second after the first content)
# is the median over answered calls with at least this much generation time and output, and
# needs at least STALL_RATE_MIN_CALLS of them; else STALL_FALLBACK_TOK_S, slower than any
# usable roster endpoint's pace, so an unknown rate can only under-count a stall.
STALL_RATE_MIN_GEN_S = 2.0
STALL_RATE_MIN_TOKENS = 100
STALL_RATE_MIN_CALLS = 3
STALL_FALLBACK_TOK_S = 20.0


def first_content_s(record: Mapping[str, Any]) -> float | None:
    """When a call's first generated content arrived (`ttfc_s`, logged since 2026-11-15; older
    records: `ttfb_s`), in seconds from its start; None if none arrived."""
    value = record.get("ttfc_s") if "ttfc_s" in record else record.get("ttfb_s")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def provider_stalls(
    records: Iterable[dict[str, Any]],
    harness_uas: Sequence[str] | None = None,
    deadline_unix: float | None = None,
    grace_s: float = DEADLINE_GRACE_S,
) -> list[dict[str, Any]]:
    """The harness client's LLM calls that a provider held without content (faults-r6 FR6-1),
    each with the span counted as provider lost time (`start`, `end`, unix).

    Only the harness client's calls count (`harness_client`): an agent script's calls are its
    own. From the cell's answered calls: the median time to first content (`first_content_s`)
    and the median generation rate over the streamed calls (output tokens, reasoning included,
    over latency minus the earlier of the call's first content and the median, so a model whose
    reasoning does not stream is not credited with an inflated rate; whole answers, whose
    content comes at their end, give no rate; STALL_RATE_* above). Then:
    - an answered call whose latency exceeds the median first content plus its output at the
      median rate (the expected time) by more than max(STALL_MIN_S, the expected time), and
      whose own first content came more than STALL_MIN_S after the median, counts the smaller
      of the two from start + median first content: the wait before any content, never a slow
      generation after it (a long reply at a fluctuating rate never reaches it: Haiku 5.5's
      32,768-token reply in 87.6 s expected 138 s; nor an endpoint that streams early and
      generates slowly, MiMo V2.5 on Venice: 150 s for 156 reported tokens, content at 10.5 s);
    - a call cut at the episode's close (ending within `grace_s` of `deadline_unix`, which is not
      counted by `lost_spans`) that had no content for more than STALL_MIN_S counts from start +
      median first content to its first content, its end or the window end, whichever is first.
    Failed calls are left to `lost_spans` (provider and harness faults), so nothing counts
    twice. A first content that is a keepalive or an SSE comment (OpenRouter's ': OPENROUTER
    PROCESSING') is not content: a hang behind early bytes is still seen."""
    calls: list[tuple[float, dict[str, Any]]] = []
    for record in records:
        if record.get("kind") != "llm" or free_call(record.get("path")):
            continue
        if not harness_client(record, harness_uas):
            continue
        if (start := _start_unix(record)) is not None:
            calls.append((start, record))
    answered = [
        (start, r)
        for start, r in calls
        if r.get("status") == 200
        and call_fault(r, harness_uas) is None
        and not client_abort(r)
        and isinstance(r.get("tokens"), dict)
    ]
    firsts = [f for _, r in answered if (f := first_content_s(r)) is not None]
    first = _median(firsts) if firsts else 0.0
    rates: list[float] = []
    for _, r in answered:
        out = int((r.get("tokens") or {}).get("output") or 0)
        latency, own = float(r.get("latency_s") or 0.0), first_content_s(r)
        if own is None or latency - own < STALL_RATE_MIN_GEN_S or out < STALL_RATE_MIN_TOKENS:
            continue  # a whole answer (no generation seen after its first content) or tiny
        rates.append(out / (latency - min(first, own)))
    rate = _median(rates) if len(rates) >= STALL_RATE_MIN_CALLS else STALL_FALLBACK_TOK_S
    replied = {id(r) for _, r in answered}
    stalls: list[dict[str, Any]] = []
    for start, r in calls:
        latency = float(r.get("latency_s") or 0.0)
        content = first_content_s(r)
        output = int((r.get("tokens") or {}).get("output") or 0) if r.get("tokens") else 0
        base = {
            "ts": r.get("ts"),
            "request_id": r.get("request_id"),
            "latency_s": round(latency, 1),
            "ttfc_s": None if content is None else round(content, 1),
            "output_tokens": output,
            "median_ttfc_s": round(first, 1),
            "tok_per_s": round(rate, 1),
        }
        if id(r) in replied:
            expected = first + output / rate
            excess = latency - expected
            held = (content - first) if content is not None else 0.0
            if excess > max(STALL_MIN_S, expected) and held > STALL_MIN_S:
                lo, counted = start + first, min(excess, held)
                stalls.append(
                    base
                    | {"kind": "answered", "expected_s": round(expected, 1)}
                    | {"excess_s": round(counted, 1), "start": lo, "end": lo + counted}
                )
            continue
        end = start + latency
        at_close = deadline_unix is not None and end >= deadline_unix - grace_s
        if not at_close or call_fault(r, harness_uas) == "provider":
            continue  # a failure mid-episode: `lost_spans` counts it
        stop = min(end, deadline_unix) if deadline_unix is not None else end
        if content is not None:
            stop = min(stop, start + content)
        lo = start + first
        if stop - start > first + STALL_MIN_S:
            cut = {"kind": "cut", "excess_s": round(stop - lo, 1), "start": lo, "end": stop}
            stalls.append(base | cut)
    return stalls


def summarize(
    records: Iterable[dict[str, Any]],
    deadline_unix: float | None = None,
    harness_uas: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Totals over one episode's records: calls, violations, tokens and cost.

    `abnormal_finishes` counts 200 LLM responses by finish reason when they did not end normally
    (`ABNORMAL_STOP_REASONS`, e.g. Gemini's MALFORMED_FUNCTION_CALL); `no_usage_calls` counts 200
    LLM responses that reported no prompt tokens (no usage block, or an all-zero one: unbilled);
    `reasoning_unreported_calls` counts LLM responses with reasoning text whose usage reported
    no reasoning tokens (their `tokens.reasoning` is None: not reported by the endpoint);
    `usage_sources` counts records whose usage was looked up or estimated (cut responses), and
    `estimated_cost_usd` is the estimated part of `cost_usd`. `provider_error_seconds` /
    `harness_error_seconds` (and `*_calls`) are the time lost in failed calls (`lost_time`),
    `provider_stall_seconds` / `_calls` the harness client's calls a provider held without
    content (`provider_stalls`; the void rule unites both).
    """
    records = list(records)
    totals: dict[str, Any] = {
        "llm_calls": 0,
        "nas_calls": 0,
        "violations": 0,
        "errors": 0,
        "abnormal_finishes": {},
        "no_usage_calls": 0,
        "reasoning_unreported_calls": 0,
        "usage_sources": {},
        "cost_usd": 0.0,
        "estimated_cost_usd": 0.0,
        "tokens": {"input": 0, "cached_read": 0, "cache_write": 0, "output": 0, "reasoning": 0},
        "models": {},
    }
    for rec in records:
        kind = rec.get("kind")
        totals["llm_calls" if kind == "llm" else "nas_calls"] += kind in ("llm", "nas")
        totals["violations"] += rec.get("violation") is not None
        totals["errors"] += (rec.get("status") or 0) >= 400 and rec.get("violation") is None
        if (reason := abnormal_stop(rec)) is not None:
            totals["abnormal_finishes"][reason] = totals["abnormal_finishes"].get(reason, 0) + 1
        if no_usage_call(rec):
            totals["no_usage_calls"] += 1  # no usage block, OpenRouter's all-zero one, unread
        if kind == "llm" and rec.get("reasoning_reported") is False:
            totals["reasoning_unreported_calls"] += 1  # reasoning text, 0 reasoning tokens
        if (source := rec.get("usage_source")) is not None:
            totals["usage_sources"][source] = totals["usage_sources"].get(source, 0) + 1
            if source == "estimated":
                totals["estimated_cost_usd"] += rec.get("cost_usd") or 0.0
        totals["cost_usd"] += rec.get("cost_usd") or 0.0
        tokens = rec.get("tokens") or {}
        for name in totals["tokens"]:
            totals["tokens"][name] += tokens.get(name) or 0
        if kind == "llm" and rec.get("model"):
            totals["models"][rec["model"]] = totals["models"].get(rec["model"], 0) + 1
    totals["cost_usd"] = round(totals["cost_usd"], 6)
    totals["estimated_cost_usd"] = round(totals["estimated_cost_usd"], 6)
    totals.update(lost_time(records, deadline_unix, harness_uas=harness_uas))
    stalls = provider_stalls(records, harness_uas, deadline_unix)
    spans = [(float(x["start"]), float(x["end"])) for x in stalls]
    totals["provider_stall_seconds"] = round(_union_seconds(spans), 1)
    totals["provider_stall_calls"] = len(stalls)
    return totals
