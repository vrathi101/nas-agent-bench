"""DESIGN section 10's void rule, checked mechanically from an episode's broker export.

An episode is an infra failure, voided and rerun once, when any of these hold:
- time lost to failed calls exceeds 15 minutes or 5% of the episode's wall time: the union of
  the gateway-logged failures (`nasbench.gateway.logs.lost_spans`: provider faults plus harness
  faults, e.g. a provider 502 after 316 s, or a CLI that gave up on a call), the harness
  client's calls a provider held without content (`logs.provider_stalls`: an answered call
  that took more than max(60 s, its expected time) beyond what its reply needed, or a call cut
  at the close with no content for over 60 s; amended 2026-11-15, faults-r6 FR6-1),
  Terminus-2's host loop's failed LLM attempts (`terminus_lost_spans`; fairness-r2 FR2-1),
  the egress proxy's own outages (`egress_outage_end` events of scope "proxy", written by
  run_matrix's `watch_egress`; faults-r1 F5), calls that failed at the proxy without ever
  reaching the gateway's log (a gateway restart or crash cuts them; faults-r1 F3), each counted
  with its proxy time, and the Harbor host's own stalls (`host_stalls.jsonl`, written by
  run_matrix's `watch_host_stalls`: its event loop woke more than 5 s late, a frozen or
  suspended host; amended 2026-11-15, faults-r7 FR7-1), which take the time of every episode
  whose agent loop runs on that host;
- the broker and the gateway together were down (export `broker_downtime_s` +
  `gateway_downtime_s`, from their heartbeats) for more than the same limit;
- GPU slots were lost to infra more than 5% of the time: starved (export
  `starved_slot_fraction`: dispatched, not yet started, beyond the cold-start allowance) plus
  held by job attempts lost after they started (`infra_lost_slot_fraction`: a preempted or
  lost GPU container, run time thrown away; amended 2026-11-15, faults-r6 FR6-2);
- the episode did not run to its deadline (closed earlier for any other reason: a lost sandbox,
  a crashed harness, setup failure; or closed as "deadline" more than `early_close_grace_s` before
  the broker's deadline, i.e. by a Harbor host whose clock runs ahead).

Stalls the logs cannot show (an agent shell that ignored C-c, notes/pilot_gpu.md 9.3.3) still
need a human look. `scripts/void_check.py` prints and records these reasons in
`runs/<batch>/VOID.json` before scoring; score rows carry them (`infra`), and `report.py`
refuses a flagged episode that is not voided.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from nasbench.agents.hostlogs import host_nas_dir
from nasbench.gateway.logs import (
    DEADLINE_GRACE_S,
    Fault,
    lost_spans,
    provider_stalls,
    union_seconds,
)

LOST_SECONDS_LIMIT = 900.0  # 15 minutes
LOST_FRACTION_LIMIT = 0.05
STARVED_FRACTION_LIMIT = 0.05
# A close at the deadline: "deadline", or "terminal_ended" (Terminus-2: the agent ended its own
# terminal; the episode stayed open and closed at its deadline; security-r8 SEC-R8-3, a track
# rule: before, a failed send ended the run as an "error", voided and rerun once). Since
# 2026-11-16 the track restarts an ended terminal (policy (b)) up to 25 times, so
# "terminal_ended" closes only after that cap or a failed restart (or under policy (a), "end").
NORMAL_CLOSE = frozenset({"deadline", "terminal_ended"})
# A close this near the deadline is the deadline: at most 60 s, the host clock's tolerance (the
# run_matrix check, `matrix.MAX_CLOCK_SKEW_S`, plus a few seconds of closing work) and half the
# void limit (fairness-r3 FR3-3: a 60-s grace exceeded a 20-min pilot's 60-s limit).
EARLY_CLOSE_GRACE_S = 60.0
HOST_CLOCK_TOLERANCE_S = 5.0  # matrix.MAX_CLOCK_SKEW_S
CLOSE_WORK_S = 5.0


def early_close_grace_s(limit_s: float) -> float:
    """How long before the deadline a close still counts as the deadline's."""
    return min(EARLY_CLOSE_GRACE_S, HOST_CLOCK_TOLERANCE_S + CLOSE_WORK_S, limit_s / 2)


VOID_FILE = "VOID.json"


def _unix(text: Any) -> float | None:
    if not isinstance(text, str):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def lost_limit_s(wallclock_s: float | None) -> float:
    """The void threshold: 15 minutes, or 5% of the wall time if that is less."""
    if wallclock_s is None or wallclock_s <= 0:
        return LOST_SECONDS_LIMIT
    return min(LOST_SECONDS_LIMIT, LOST_FRACTION_LIMIT * wallclock_s)


# A proxy request and the gateway's record of it start this close together (the gateway logs a
# request when it arrives, after Modal's ingress; clocks agree to well under a second).
PROXY_MATCH_SLACK_S = 5.0
HARNESS_UA = "nasbench-egress-watch"  # the watch's own health checks through the proxy


def egress_outages(events: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The proxy's outages from run_matrix's egress events (`egress_outage_end`)."""
    out: list[dict[str, Any]] = []
    for event in events or []:
        if event.get("event") != "egress_outage_end":
            continue
        start, seconds = event.get("start"), event.get("seconds")
        if isinstance(start, int | float) and isinstance(seconds, int | float):
            out.append(
                {
                    "start": float(start),
                    "seconds": float(seconds),
                    "scope": str(event.get("scope") or "proxy"),
                    "open_at_end": bool(event.get("open_at_end")),
                }
            )
    return out


def _path(uri: Any) -> str:
    return str(uri or "").split("?", 1)[0]


# Paths the gateway serves; a proxy request on any other path is not a call the gateway could
# have cut (security-r2 SEC-R2-4).
GATEWAY_PREFIXES = ("/anthropic/", "/openai/", "/openrouter/", "/gemini/", "/nas/v1/")
_SLASHES = re.compile(r"/{2,}")
_INGRESS_REFUSED = re.compile(r"^//[^/]")  # Modal's ingress answers 500 AssertionError


def gateway_path(uri: Any) -> str | None:
    """The path the gateway sees for a raw request URI, as Modal's ingress normalizes it
    (`%2F` decoded, repeated slashes collapsed: the gateway serves and logs `/%2F/nas/v1/info`
    as `/nas/v1/info`); None for a path that never reaches the gateway (a raw `//x` gets a 500
    AssertionError from the ingress: the request's own malformed path, not harness time)."""
    raw = _path(uri)
    if _INGRESS_REFUSED.match(raw):
        return None
    decoded = re.sub("%2[fF]", "/", raw)
    return _SLASHES.sub("/", unquote(decoded) if "%" in decoded else decoded)


# Long-poll routes: an unlogged one cut by a gateway restart was waiting normally until the
# gateway went down, so it is counted from the restart's outage (less the 10-s heartbeat), not
# from its own start (faults-r6 FR6-3: a 300-s `nas wait` cut at its 290th second counted 290 s).
LONG_POLL_PATHS = ("/nas/v1/wait",)
GATEWAY_HEARTBEAT_S = 10.0


def _restart_down_from(
    restarts: Sequence[dict[str, Any]], begin: float, end: float
) -> float | None:
    """The start of the gateway outage (its `down_from_utc`, less one heartbeat) that cut a
    request open from `begin` to `end`, if one did."""
    found: list[float] = []
    for restart in restarts:
        down = _unix(restart.get("down_from_utc"))
        up = _unix(restart.get("restarted_utc"))
        if down is None:
            continue
        down -= GATEWAY_HEARTBEAT_S
        if down <= end and (up is None or up >= begin):
            found.append(down)
    return max(found) if found else None


def unlogged_proxy_failures(
    proxy_requests: list[dict[str, Any]] | None,
    records: list[dict[str, Any]],
    deadline: float | None = None,
    grace_s: float = DEADLINE_GRACE_S,
    restarts: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Agent requests the proxy saw fail (5xx, or abandoned by the client: 499) that match no
    gateway record by path and start time: calls cut by a gateway restart or crash, whose
    records it never wrote (faults-r1 F3: two `nas wait` polls cut by a gateway stop and a
    SIGKILL, 500 after 9.9 s and 20.2 s). Each record matches at most one request.

    Raw URIs are normalized as Modal's ingress does (`gateway_path`) and only gateway routes
    count; requests that start after `deadline` or end within `grace_s` of it are the
    episode's close (security-r2 SEC-R2-4, fairness-r2 FR2-6)."""
    starts: dict[str, list[float]] = {}
    for record in records:
        if (start := _unix(record.get("ts"))) is not None:
            starts.setdefault(_path(record.get("path")), []).append(start)
    used: set[tuple[str, float]] = set()
    out: list[dict[str, Any]] = []
    for request in sorted(proxy_requests or [], key=lambda r: float(r.get("t") or 0)):
        try:
            status, end, rt = int(request["status"]), float(request["t"]), float(request["rt"])
        except (KeyError, TypeError, ValueError):
            continue
        if request.get("ua") == HARNESS_UA:
            continue
        path = gateway_path(request.get("uri"))
        if path is None or not path.startswith(GATEWAY_PREFIXES):
            continue
        if status < 500 and status != 499:
            continue
        begin = end - rt
        if deadline is not None and (begin > deadline or end >= deadline - grace_s):
            continue
        near = [
            t
            for t in starts.get(path, [])
            if abs(t - begin) <= PROXY_MATCH_SLACK_S and (path, t) not in used
        ]
        if near:
            used.add((path, min(near, key=lambda t: abs(t - begin))))
            continue
        start = begin
        if path.startswith(LONG_POLL_PATHS):
            down = _restart_down_from(restarts, begin, end)
            if down is not None:
                start = min(end, max(begin, down))
        out.append({"start": start, "seconds": end - start, "path": path, "status": status})
    return out


# Terminus-2's host loop (terminus.NasTerminus2._handle_llm_interaction): one attempt is
# upstream's `_query_llm` (3 tries, no wait) around GatewayLiteLLM's `_call` (3 tries, Harbor's
# tenacity waits of 4 s), so up to 9 calls and 4 s between the tries of each group of 3; then
# a backoff of 30 * 2^(k-1) s (at most 540 s) before the next attempt, until the deadline.
TERMINUS_TRIES_PER_ATTEMPT = 9
TERMINUS_INNER_TRIES = 3
TERMINUS_INNER_WAIT_S = 4.0
# LiteLLM exception names (and texts) of failures on the provider's side; anything else that
# ended a Terminus-2 attempt (an upstream 4xx such as a refused history, a gateway refusal, a
# bug in the harness) is the harness's, as in `logs.call_fault`. LiteLLM raises `APIError`
# (wrapped in `MidStreamFallbackError` when it broke mid-stream) for OpenRouter's in-band
# "Provider returned error" chunks (faults-r5 FR5-5: these were counted as harness time); a
# 4xx it maps to BadRequestError etc. stays the harness's (`_HARNESS_ERRORS` is checked first).
_PROVIDER_ERRORS = re.compile(
    r"RateLimitError|InternalServerError|ServiceUnavailable|APIConnectionError|Timeout|"
    r"BadGatewayError|overloaded|stream (?:error|ended without)|response failed|"
    r"\bAPIError\b|MidStreamFallbackError|Provider returned error|"
    r"\b(?:429|5\d\d)\b",
    re.IGNORECASE,
)
_HARNESS_ERRORS = re.compile(
    r"BadRequestError|NotFoundError|AuthenticationError|PermissionDenied|UnprocessableEntity|"
    r"HarnessStreamStall",  # the host's own no-event watchdog (soak-r7 SOAK-R7-1)
    re.IGNORECASE,
)
# A harness client-abort record ending this close to a failed attempt was that attempt's call.
ABORT_MATCH_SLACK_S = 2.0


def terminus_error_fault(error: str) -> Fault:
    """Whose fault a failed Terminus-2 attempt was, from its logged exception text."""
    if _HARNESS_ERRORS.search(error):
        return "harness"
    return "provider" if _PROVIDER_ERRORS.search(error) else "harness"


def harness_abort_ends(
    records: Sequence[dict[str, Any]] | None, harness_uas: Sequence[str] | None
) -> list[float]:
    """The unix ends of the gateway's records of LLM calls the harness client itself gave up on
    (`logs.client_abort` by `logs.harness_client`: "client disconnected" with the host's key or
    the harness's User-Agent)."""
    from nasbench.gateway.logs import client_abort, harness_client

    out: list[float] = []
    for record in records or []:
        if record.get("kind") != "llm" or not client_abort(record):
            continue
        if not harness_client(record, harness_uas):
            continue
        start = _unix(record.get("ts"))
        latency = _num(record.get("latency_s"))
        if start is not None:
            out.append(start + (latency or 0.0))
    return sorted(out)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _attempt_start(error: dict[str, Any], turn: dict[str, Any], floor: float | None) -> float:
    """When the first failed attempt of a turn began: logged (`started`) since 2026-11-14, else
    estimated as the error's time minus the latencies of its calls and the tenacity waits
    between them (no earlier than the previous Terminus event)."""
    if (started := _num(error.get("started"))) is not None:
        return started
    calls = [c for c in turn.get("calls") or [] if isinstance(c, dict)]
    if calls and (started := _num(calls[0].get("started"))) is not None:
        return started
    failed = [c for c in calls if c.get("outcome") == "error"][:TERMINUS_TRIES_PER_ATTEMPT]
    tries = len(failed)
    waits = (tries - math.ceil(tries / TERMINUS_INNER_TRIES)) * TERMINUS_INNER_WAIT_S
    latency = sum(_num(c.get("latency_s")) or 0.0 for c in failed)
    start = float(error["t"]) - latency - waits
    return max(start, floor) if floor is not None else start


def _answered_start(turn: dict[str, Any]) -> float:
    """When the turn's answered call began (its `started`, else the turn's time minus its
    latency)."""
    calls = [c for c in turn.get("calls") or [] if isinstance(c, dict)]
    last = calls[-1] if calls else {}
    if (started := _num(last.get("started"))) is not None:
        return started
    return float(turn["t"]) - (_num(last.get("latency_s")) or 0.0)


def terminus_lost_spans(
    events: Sequence[dict[str, Any]] | None,
    end: float | None,
    start: float | None = None,
    harness_aborts: Sequence[float] = (),
) -> list[tuple[float, float, Fault]]:
    """Wall time Terminus-2's host loop lost to failed LLM attempts (its `nas/terminus.jsonl`:
    `llm_error` events, then the turn's record), by fault (`terminus_error_fault`).

    For every turn with failed attempts: from the start of its first failed call to the start
    of its next answered call, or, if the turn ended at the deadline (outcome "deadline" or
    "cancelled", or no turn record followed), to `end` (the earlier of the deadline and the
    close). Each attempt's share runs from its start to the next attempt's (its backoff
    included) and takes that attempt's fault. These calls also reach the gateway's log, but
    the gateway cannot tell the harness's 400s from an agent script's; the host log can
    (fairness-r2 FR2-1: 48 history-format 400s over 10 min, no answered call after).

    Spans are clipped to [`start`, `end`] (the episode's window: a host-log event whose
    `started` precedes the episode cannot add time before it; security-r7 SEC-R7-2). An attempt
    whose error text reads as the provider's (an in-band "Provider returned error",
    `MidStreamFallbackError`, ...) but during which the gateway logged the harness client
    abandoning a call (`harness_aborts`: the ends of its client-abort records) is the
    harness's: the host cut its own stream (soak-r7 SOAK-R7-1: LiteLLM's shared client closed
    under a stream; the httpx transport raises MidStreamFallbackError for such a cut).

    A turn's failed calls that were retried and answered inside the same attempt (no
    `llm_error`; e.g. the no-event watchdog's abort, then an answer) count too, each from its
    start to the next call's (faults-r8 FR8-1); every span is united with the others."""
    out: list[tuple[float, float, Fault]] = []
    errors: list[dict[str, Any]] = []
    floor: float | None = None
    window_start = start
    ordered = sorted(
        (e for e in events or [] if _num(e.get("t")) is not None), key=lambda e: float(e["t"])
    )

    def close(turn: dict[str, Any] | None) -> None:
        if not errors:
            return
        start = _attempt_start(errors[0], turn or {}, floor)
        if turn is not None and turn.get("outcome") == "ok":
            stop = _answered_start(turn)
        else:
            stop = end if end is not None else float((turn or errors[-1])["t"])
        bounds = [start]
        for error in errors[1:]:
            started = _num(error.get("started"))
            previous = float(errors[len(bounds) - 1]["t"])
            bounds.append(started if started is not None else previous)
        bounds.append(stop)
        for i, error in enumerate(errors):
            lo, hi = bounds[i], bounds[i + 1]
            fault = terminus_error_fault(str(error.get("error") or ""))
            if fault == "provider" and _aborted_within(
                harness_aborts, lo, float(error.get("t") or lo)
            ):
                fault = "harness"
            if end is not None:
                hi = min(hi, end)
            if window_start is not None:
                lo = max(lo, window_start)
            if hi > lo:
                out.append((lo, hi, fault))
        errors.clear()

    def inner(turn: dict[str, Any]) -> None:
        """A turn's failed calls retried inside the same attempt (no `llm_error` event: the
        retry answered; faults-r8 FR8-1): each from its start to the next attempt's start,
        by its fault (the abort match as above). The gateway cannot always see these (a host
        that abandons a stream gone quiet leaves no gateway record), the host log can."""
        calls = [c for c in turn.get("calls") or [] if isinstance(c, dict)]
        for call, following in zip(calls, calls[1:], strict=False):
            error = str(call.get("error") or "")
            if call.get("outcome") != "error" or error.startswith("ContextLengthExceededError"):
                continue
            lo, hi = _num(call.get("started")), _num(following.get("started"))
            if lo is None or hi is None:
                continue
            fault = terminus_error_fault(error)
            latency = _num(call.get("latency_s")) or 0.0
            if fault == "provider" and _aborted_within(harness_aborts, lo, lo + latency):
                fault = "harness"
            if end is not None:
                hi = min(hi, end)
            if window_start is not None:
                lo = max(lo, window_start)
            if hi > lo:
                out.append((lo, hi, fault))

    for event in ordered:
        kind = event.get("event")
        if kind == "llm_error":
            errors.append(event)
        elif kind == "turn":
            close(event)
            inner(event)
            floor = float(event["t"])
    close(None)
    return out


def _aborted_within(aborts: Sequence[float], lo: float, hi: float) -> bool:
    """Whether a harness client abort ended within [lo, hi] (ABORT_MATCH_SLACK_S each side)."""
    i = bisect.bisect_left(aborts, lo - ABORT_MATCH_SLACK_S)
    return i < len(aborts) and aborts[i] <= hi + ABORT_MATCH_SLACK_S


# A native CLI segment's exit that is not an error (continuation.NORMAL_EXIT_CODES, also
# `nas.NORMAL_EXIT_CODES`): 0, 124 (timeout at the deadline), 130 (SIGINT), 143 (SIGTERM).
NORMAL_EXIT_CODES = frozenset({0, 124, 130, 143})


def segment_error_exits(segments: Sequence[dict[str, Any]] | None) -> list[float]:
    """The unix ends of the native CLI segments that exited with an error (host-side
    `nas/segments.jsonl`: any return code but NORMAL_EXIT_CODES, or an exec the host lost);
    the void rule extends a harness 4xx past such an exit (faults-r4 FR4-1)."""
    out: list[float] = []
    for segment in segments or []:
        end = _num(segment.get("ended_unix"))
        code = segment.get("return_code")
        if end is None:
            continue
        if not isinstance(code, int) or isinstance(code, bool) or code not in NORMAL_EXIT_CODES:
            out.append(end)
    return sorted(out)


def infra_lost_slots(
    export: dict[str, Any], window_end: float | None
) -> tuple[float | None, list[dict[str, Any]]]:
    """The share of the episode's slot-time held by job attempts lost after their container
    started, and those attempts (faults-r6 FR6-2): the export's `infra_lost_slot_fraction` /
    `lost_attempts` (broker since 2026-11-15), else computed from its jobs' `attempts`
    (`views.lost_attempts`) over [start, window end]; None when the window is unknown."""
    from nasbench.broker.views import lost_attempts

    stats: dict[str, Any] = export.get("stats") or {}
    if "infra_lost_slot_fraction" in stats:
        fraction = stats.get("infra_lost_slot_fraction")
        listed = stats.get("lost_attempts") or []
        return (float(fraction) if isinstance(fraction, int | float) else None), list(listed)
    episode = export.get("episode") or {}
    start = _unix(episode.get("started_utc"))
    slots = episode.get("slots")
    if start is None or window_end is None or not isinstance(slots, int) or slots <= 0:
        return None, []
    found = lost_attempts(list(export.get("jobs") or []), start, window_end)
    window = slots * (window_end - start)
    seconds = sum(float(a["seconds"]) for a in found)
    return (round(seconds / window, 4) if window > 0 else None), found


def _clip(
    spans: Sequence[tuple[float, float]], lo: float | None, hi: float | None
) -> list[tuple[float, float]]:
    """`spans` cut to [lo, hi] (either bound optional), empty ones dropped."""
    out: list[tuple[float, float]] = []
    for a, b in spans:
        a = max(a, lo) if lo is not None else a
        b = min(b, hi) if hi is not None else b
        if b > a:
            out.append((a, b))
    return out


# A Harbor host stall shorter than this is never recorded (run_matrix's `watch_host_stalls`
# late_s) nor counted (faults-r7 FR7-1).
HOST_STALL_MIN_S = 5.0


def host_stall_spans(
    stalls: Sequence[dict[str, Any]] | None, start: float | None, end: float | None
) -> list[tuple[float, float]]:
    """The Harbor host's stalls (`<batch>/host_stalls.jsonl`: `start`, `end` unix, `seconds`)
    of at least HOST_STALL_MIN_S, clipped to the episode's window [start, end] (faults-r7 FR7-1:
    a SIGSTOP of the run_matrix process froze both Terminus-2 loops for 202 s, and nothing
    counted it)."""
    out: list[tuple[float, float]] = []
    for stall in stalls or []:
        lo, hi = _num(stall.get("start")), _num(stall.get("end"))
        seconds = _num(stall.get("seconds"))
        if lo is None or hi is None or hi <= lo:
            continue
        if seconds is not None and seconds < HOST_STALL_MIN_S:
            continue
        if hi - lo < HOST_STALL_MIN_S:
            continue
        if start is not None:
            lo = max(lo, start)
        if end is not None:
            hi = min(hi, end)
        if hi > lo:
            out.append((lo, hi))
    return out


def harness_user_agents(export: dict[str, Any]) -> tuple[str, ...] | None:
    """The User-Agent prefixes of the episode's harness clients (from its agent; None when the
    agent has none recorded: every client abort then counts as the harness's)."""
    from nasbench.agents.adaptations import harness_user_agents as by_agent

    agent = ((export.get("episode") or {}).get("meta") or {}).get("agent")
    return by_agent(str(agent)) if agent else None


def infra_summary(
    export: dict[str, Any],
    gateway_records: list[dict[str, Any]] | None = None,
    *,
    egress_events: list[dict[str, Any]] | None = None,
    proxy_requests: list[dict[str, Any]] | None = None,
    terminus_events: list[dict[str, Any]] | None = None,
    segments: list[dict[str, Any]] | None = None,
    host_stalls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The infra facts of one episode and the void reasons they imply.

    Lost call time is recomputed from `gateway_records` (the episode's gateway log, so the
    current rule applies) when given, else taken from the export's gateway summary, else it is
    unknown (None). `egress_events` (the trial's `egress/events.jsonl`) add the proxy's own
    outages, `proxy_requests` (its `egress/access.jsonl`, with the records) the failed calls the
    gateway never logged, `terminus_events` (Terminus-2's `nas/terminus.jsonl`) the time its
    host loop lost to failed LLM attempts (`terminus_lost_spans`), `segments` (a native CLI's
    `nas/segments.jsonl`) the CLI's error exits, past which a harness 4xx is no longer bounded
    (`segment_error_exits`; faults-r4 FR4-1), `host_stalls` (the batch's `host_stalls.jsonl`)
    the Harbor host's own stalls (`host_stall_spans`, harness time for every agent: on the
    common track the whole agent loop runs there; faults-r7 FR7-1); with the records, all of
    them are united as time intervals, so nothing counts twice. Client aborts count as harness time
    only from the cell's harness clients (`logs.harness_client`: with split keys, the calls
    made with the host's LLM-only key; with a combined key, by `harness_user_agents`). Every
    span ends at the earlier of the deadline and the close (fairness-r2 FR2-8)."""
    episode = export["episode"]
    stats: dict[str, Any] = export.get("stats") or {}
    gateway: dict[str, Any] = export.get("gateway") or {}
    started, deadline = _unix(episode.get("started_utc")), _unix(episode.get("deadline_utc"))
    wallclock = deadline - started if started is not None and deadline is not None else None
    closed = _unix(episode.get("closed_utc"))
    window_end = deadline if closed is None or deadline is None else min(deadline, closed)
    # A "deadline" close before the deadline (a host clock ahead) cut the episode short: those
    # seconds are harness lost time (fairness-r3 FR3-3), united with the other spans.
    early_spans: list[tuple[float, float]] = []
    if (
        episode.get("close_reason") in NORMAL_CLOSE
        and closed is not None
        and deadline is not None
        and closed < deadline
    ):
        early_spans.append((closed, deadline))
    outages = [o for o in egress_outages(egress_events) if o["scope"] == "proxy"]
    outage_spans = [(o["start"], o["start"] + o["seconds"]) for o in outages]
    if window_end is not None:
        outage_spans = [(lo, min(hi, window_end)) for lo, hi in outage_spans if lo < window_end]
    stall_host = host_stall_spans(host_stalls, started, window_end)
    harness_uas = harness_user_agents(export)
    terminus = terminus_lost_spans(
        terminus_events, window_end, started, harness_abort_ends(gateway_records, harness_uas)
    )
    terminus_by: dict[Fault, list[tuple[float, float]]] = {"provider": [], "harness": []}
    for lo, hi, fault in terminus:
        terminus_by[fault].append((lo, hi))
    terminus_s = round(union_seconds((lo, hi) for lo, hi, _ in terminus), 1)
    lost: dict[str, Any] | None
    unlogged: list[dict[str, Any]] = []
    stalls: list[dict[str, Any]] = []
    if gateway_records is not None:
        spans, calls = lost_spans(
            gateway_records,
            window_end,
            harness_uas=harness_uas,
            error_exits=segment_error_exits(segments),
        )
        restarts = list(stats.get("gateway_restarts") or [])
        unlogged = unlogged_proxy_failures(
            proxy_requests, gateway_records, window_end, restarts=restarts
        )
        unlogged_spans = [(u["start"], u["start"] + u["seconds"]) for u in unlogged]
        # Calls a provider held without content (faults-r6 FR6-1), united with the provider's
        # failed-call spans, so a stall inside a failed run counts once.
        stalls = provider_stalls(gateway_records, harness_uas, window_end)
        stall_spans = [(float(x["start"]), float(x["end"])) for x in stalls]
        if window_end is not None:
            stall_spans = [(lo, min(hi, window_end)) for lo, hi in stall_spans if lo < window_end]
        # Every span source clipped to the episode's window (security-r7 SEC-R7-2: nothing
        # before the episode's start counts, as nothing after its end does).
        provider_all = _clip(
            spans["provider"] + terminus_by["provider"] + stall_spans, started, window_end
        )
        harness_logged = _clip(spans["harness"] + terminus_by["harness"], started, window_end)
        harness_all = harness_logged + _clip(
            outage_spans + unlogged_spans + early_spans + stall_host, started, None
        )
        lost = {
            "provider_error_seconds": round(union_seconds(provider_all), 1),
            "harness_error_seconds": round(union_seconds(harness_logged), 1),
            "provider_error_calls": calls["provider"],
            "harness_error_calls": calls["harness"],
            "egress_outage_seconds": round(union_seconds(outage_spans), 1),
            "proxy_unlogged_failures": len(unlogged),
            "proxy_unlogged_seconds": round(union_seconds(unlogged_spans), 1),
            "terminus_error_seconds": terminus_s,
            "early_close_seconds": round(union_seconds(early_spans), 1),
            "provider_stall_seconds": round(union_seconds(stall_spans), 1),
            "provider_stall_calls": len(stalls),
            "host_stall_seconds": round(union_seconds(stall_host), 1),
            "total_lost_seconds": round(union_seconds(provider_all + harness_all), 1),
        }
    elif "provider_error_seconds" in gateway:
        lost = {k: gateway.get(k) for k in ("provider_error_seconds", "harness_error_seconds")}
        lost |= {k: gateway.get(k) for k in ("provider_error_calls", "harness_error_calls")}
        egress_s = round(union_seconds(outage_spans), 1)
        lost["egress_outage_seconds"] = egress_s
        lost["terminus_error_seconds"] = terminus_s
        early_s = round(union_seconds(early_spans), 1)
        lost["early_close_seconds"] = early_s
        host_s = round(union_seconds(stall_host), 1)
        lost["host_stall_seconds"] = host_s
        # Without the records nothing can be united: the larger of the gateway's and the host
        # loop's own count, so the host's view is never lost.
        logged = float(lost.get("provider_error_seconds") or 0.0) + float(
            lost.get("harness_error_seconds") or 0.0
        )
        lost["total_lost_seconds"] = round(max(logged, terminus_s) + egress_s + early_s + host_s, 1)
    else:
        lost = None
    limit = lost_limit_s(wallclock)
    reasons: list[str] = []
    if lost is not None:
        provider = float(lost.get("provider_error_seconds") or 0.0)
        harness = float(lost.get("harness_error_seconds") or 0.0)
        total = float(lost.get("total_lost_seconds") or 0.0)
        if total > limit:
            extra = [
                f"{name} {float(lost.get(key) or 0.0):.0f} s"
                for name, key in (
                    ("provider stalls without content", "provider_stall_seconds"),
                    ("egress proxy outages", "egress_outage_seconds"),
                    ("calls cut before the gateway log", "proxy_unlogged_seconds"),
                    ("Terminus-2 host loop", "terminus_error_seconds"),
                    ("host stalled", "host_stall_seconds"),
                    ("closed before the deadline", "early_close_seconds"),
                )
                if lost.get(key)
            ]
            reasons.append(
                f"{total:.0f} s lost to failed calls (provider {provider:.0f} s, harness "
                f"{harness:.0f} s" + "".join(f", {e}" for e in extra) + f") > {limit:.0f} s "
                "(15 min or 5% of wall time)"
            )
    downtime = float(stats.get("broker_downtime_s") or 0.0)
    gateway_down = float(stats.get("gateway_downtime_s") or 0.0)
    if downtime + gateway_down > limit:
        if gateway_down:
            reasons.append(
                f"broker down {downtime:.0f} s + gateway down {gateway_down:.0f} s > {limit:.0f} s"
            )
        else:
            reasons.append(f"broker down {downtime:.0f} s > {limit:.0f} s")
    starved = stats.get("starved_slot_fraction")
    lost_frac, lost_list = infra_lost_slots(export, window_end)
    starved_f = float(starved) if isinstance(starved, int | float) else 0.0
    if starved_f + (lost_frac or 0.0) > STARVED_FRACTION_LIMIT:
        if lost_frac:
            reasons.append(
                f"slots lost to infra {starved_f + lost_frac:.1%} (starved {starved_f:.1%}, "
                f"lost attempts {lost_frac:.1%}) > {STARVED_FRACTION_LIMIT:.0%}"
            )
        else:
            reasons.append(f"starved slots {starved_f:.1%} > {STARVED_FRACTION_LIMIT:.0%}")
    close, closed = episode.get("close_reason"), _unix(episode.get("closed_utc"))
    grace = early_close_grace_s(limit)
    early = closed is None or deadline is None or closed < deadline - grace
    if close is not None and close not in NORMAL_CLOSE and early:
        reasons.append(f"closed early ({close})")
    elif close in NORMAL_CLOSE and closed is not None and deadline is not None and early:
        # The Harbor host closes at the deadline by its own clock: a host clock ahead of the
        # broker's cut the episode short under the name "deadline" (faults-r1, 2026-11-14).
        reasons.append(
            f"closed {deadline - closed:.0f} s before its deadline as {close!r} "
            "(the Harbor host's clock ahead of the broker's?)"
        )
    return {
        "wallclock_s": wallclock,
        "lost": lost,
        "lost_limit_s": limit,
        "broker_downtime_s": stats.get("broker_downtime_s"),
        "gateway_downtime_s": stats.get("gateway_downtime_s"),
        "gateway_restarts": len(stats.get("gateway_restarts") or []),
        "egress_outages": outages,
        "host_stalls": [
            {"start": lo, "end": hi, "seconds": round(hi - lo, 1)} for lo, hi in stall_host
        ],
        "proxy_unlogged": unlogged,
        "provider_stalls": stalls,
        "starved_slot_fraction": starved,
        "infra_lost_slot_fraction": lost_frac,
        "lost_attempts": lost_list,
        "close_reason": close,
        # Terminus-2 restarts of a terminal the agent ended itself (security-r8 SEC-R8-3 policy
        # (b), 2026-11-16): the agent's own doing, never lost time and never a void reason (a
        # model must not be able to force a rerun of its own episode); for the record.
        "terminal_restarts": sum(
            e.get("event") == "terminal_restart" for e in terminus_events or []
        ),
        "void_reasons": reasons,
    }


HOST_STALLS_FILE = "host_stalls.jsonl"  # run_matrix's `watch_host_stalls`, per batch


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            out.append(record)  # pyright: ignore[reportUnknownArgumentType]
    return out


def trial_infra_inputs(batch_dir: Path, trial: str) -> dict[str, Any]:
    """The kept trial files `infra_summary` reads besides the export and the gateway log: the
    egress proxy's events and access log, Terminus-2's host log and a native CLI's segments
    (`hostlogs.host_nas_dir`: `<trial>/host/nas` since security-r7 SEC-R7-1, else
    `<trial>/agent/nas`), and the batch's host stalls (empty where absent)."""
    trial_dir = batch_dir / "trials" / trial
    egress = trial_dir / "egress"
    access = egress / "access.jsonl"
    nas = host_nas_dir(trial_dir)
    return {
        "egress_events": _jsonl(egress / "events.jsonl"),
        "proxy_requests": _jsonl(access) if access.exists() else None,
        "terminus_events": _jsonl(nas / "terminus.jsonl"),
        "segments": _jsonl(nas / "segments.jsonl"),
        "host_stalls": _jsonl(batch_dir / HOST_STALLS_FILE),
    }


def void_path(runs_dir: Path, batch: str) -> Path:
    return runs_dir / batch / VOID_FILE


def load_void(path: Path) -> dict[str, str]:
    """VOID.json: {episode_id: reason} (empty if the file does not exist)."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object {{episode_id: reason}}")
    return {
        str(k): str(v) for k, v in data.items()
    }  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
