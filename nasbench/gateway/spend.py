"""Per-episode LLM spend: running totals and windowed rates, for monitoring only (SEC-9).

Nothing here refuses, delays or caps a call: the benchmark has no budget caps. The numbers feed
alerts (scripts/watch.py) and the episode export.

- `SpendTracker` (in the gateway): running totals per episode. Each LLM call record gets
  `episode_running` = the episode's totals including that call, so the log itself shows spend
  over time. After a gateway restart the totals are rebuilt from the episode's existing log the
  first time the episode is seen again.
- `SpendMonitor` (wherever the gateway log files are readable: the broker container, a local
  devserver): reads each `<episode>.jsonl` incrementally and reports totals plus rates over the
  last `window_s` (default 10 minutes): $/h, tokens/min (input incl. cache + output), output
  tokens/min and calls/min. `peak_rates` gives the same rates' maximum over any window of an
  episode (for the export).

A call counts when it ends (`ts` + `latency_s`), since its cost is known only then.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nasbench.gateway.logs import server_tool_call, summarize, usage_unknown

TOKEN_FIELDS = ("input", "cached_read", "cache_write", "output", "reasoning")
RATE_WINDOW_S = 600.0

Record = Mapping[str, Any]


def _tokens(record: Record) -> dict[str, int]:
    tokens = record.get("tokens")
    tokens = tokens if isinstance(tokens, Mapping) else {}
    return {name: int(tokens.get(name) or 0) for name in TOKEN_FIELDS}


def _cost(record: Record) -> float:
    cost = record.get("cost_usd")
    return float(cost) if isinstance(cost, int | float) else 0.0


def is_llm_call(record: Record) -> bool:
    return record.get("kind") == "llm" and bool(record.get("episode"))


def call_end_unix(record: Record) -> float | None:
    """When the call ended: its start (`ts`, ISO UTC) plus its latency."""
    ts = record.get("ts")
    if not isinstance(ts, str):
        return None
    try:
        start = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
    latency = record.get("latency_s")
    return start + (float(latency) if isinstance(latency, int | float) else 0.0)


def _utc(unix: float | None) -> str | None:
    if unix is None:
        return None
    return datetime.fromtimestamp(unix, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class Totals:
    """Running totals of one episode's LLM calls."""

    llm_calls: int = 0
    cost_usd: float = 0.0
    tokens: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TOKEN_FIELDS, 0))
    # Answered calls whose usage is unknown (`logs.usage_unknown`; security-r5 SEC-R5-1): their $
    # is an estimate or missing, so watch.py alerts on them.
    usage_unknown_calls: int = 0
    # Answered calls that used a server-side tool (`logs.server_tool_call`; security-r6
    # SEC-R6-1): a policy bypass, so watch.py alerts on them.
    server_tool_calls: int = 0

    def add(self, record: Record) -> None:
        self.llm_calls += 1
        self.cost_usd += _cost(record)
        for name, value in _tokens(record).items():
            self.tokens[name] += value
        self.usage_unknown_calls += usage_unknown(record)
        self.server_tool_calls += server_tool_call(record)

    def to_json(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "cost_usd": round(self.cost_usd, 6),
            "tokens": dict(self.tokens),
            "usage_unknown_calls": self.usage_unknown_calls,
            "server_tool_calls": self.server_tool_calls,
        }


History = Callable[[str], Iterable[Record]]


class SpendTracker:
    """The gateway's running totals per episode (in memory; rebuilt from `history` once per
    episode and process, so a restarted gateway continues the totals)."""

    def __init__(self, history: History | None = None) -> None:
        self._history = history
        self._episodes: dict[str, Totals] = {}
        self._seed_lock = asyncio.Lock()

    async def observe(self, record: Record) -> dict[str, Any] | None:
        """Add one LLM call record; returns the episode's totals including it (None for other
        records). Call before the record is written, so the history does not hold it yet."""
        if not is_llm_call(record):
            return None
        episode = str(record["episode"])
        if episode not in self._episodes:
            async with self._seed_lock:
                if episode not in self._episodes:
                    totals = Totals()
                    history = self._history
                    if history is not None:
                        old = await asyncio.to_thread(lambda: list(history(episode)))
                        for item in old:
                            if is_llm_call(item):
                                totals.add(item)
                    self._episodes[episode] = totals
        totals = self._episodes[episode]
        totals.add(record)
        return totals.to_json()

    def totals(self, episode: str) -> dict[str, Any] | None:
        totals = self._episodes.get(episode)
        return None if totals is None else totals.to_json()


Call = tuple[float, float, int, int]  # (end unix, $, input + output tokens, output tokens)


def _call(end: float, record: Record) -> Call:
    tokens = _tokens(record)
    return (end, _cost(record), tokens["input"] + tokens["output"], tokens["output"])


@dataclass
class _Window:
    """The calls that ended in the last window (appended roughly in end order)."""

    calls: deque[Call] = field(default_factory=lambda: deque())

    def add(self, end: float, record: Record) -> None:
        self.calls.append(_call(end, record))

    def rates(self, now: float, window_s: float) -> dict[str, float]:
        while self.calls and self.calls[0][0] < now - 2 * window_s:  # bounded memory
            self.calls.popleft()
        return _rates([c for c in self.calls if now - window_s <= c[0] <= now], window_s)


def _rates(calls: Iterable[Call], window_s: float) -> dict[str, float]:
    cost = 0.0
    tokens = output = n = 0
    for _, c, t, o in calls:
        cost += c
        tokens += t
        output += o
        n += 1
    minutes = window_s / 60.0
    return {
        "usd_per_hour": round(cost * 3600.0 / window_s, 4),
        "tokens_per_min": round(tokens / minutes, 1),
        "output_tokens_per_min": round(output / minutes, 1),
        "calls_per_min": round(n / minutes, 3),
    }


def peak_rates(records: Iterable[Record], window_s: float = RATE_WINDOW_S) -> dict[str, Any]:
    """The highest rates over any `window_s` window of an episode's LLM calls (each window ends
    at a call), with the end of the window that had the highest $/h."""
    calls = sorted(
        _call(end, r) for r in records if is_llm_call(r) and (end := call_end_unix(r)) is not None
    )
    peak = {"usd_per_hour": 0.0, "tokens_per_min": 0.0, "output_tokens_per_min": 0.0}
    at: float | None = None
    lo = 0
    for hi in range(len(calls)):
        while calls[lo][0] < calls[hi][0] - window_s:
            lo += 1
        rates = _rates(calls[lo : hi + 1], window_s)
        if rates["usd_per_hour"] > peak["usd_per_hour"]:
            at = calls[hi][0]
        for name in peak:
            peak[name] = max(peak[name], rates[name])
    return {"window_s": window_s, **peak, "peak_usd_window_end_utc": _utc(at)}


@dataclass
class _Tail:
    offset: int = 0
    totals: Totals = field(default_factory=Totals)
    window: _Window = field(default_factory=_Window)
    first_end: float | None = None
    last_end: float | None = None


class SpendMonitor:
    """Totals and recent rates per episode from the gateway's `<episode>.jsonl` files, reading
    only what was appended since the last call (thread-safe)."""

    def __init__(self, directory: str | Path, window_s: float = RATE_WINDOW_S) -> None:
        self.directory = Path(directory)
        self.window_s = window_s
        self._tails: dict[str, _Tail] = {}
        self._lock = threading.Lock()

    def _update(self, episode_id: str) -> _Tail:
        tail = self._tails.setdefault(episode_id, _Tail())
        path = self.directory / f"{episode_id.replace('/', '_')}.jsonl"
        if not path.exists():
            return tail
        if path.stat().st_size < tail.offset:  # replaced or truncated: start over
            tail = self._tails[episode_id] = _Tail()
        with open(path, "rb") as handle:
            handle.seek(tail.offset)
            chunk = handle.read()
        complete = chunk.rfind(b"\n") + 1  # a line still being appended is read next time
        tail.offset += complete
        for line in chunk[:complete].splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or not is_llm_call(record):
                continue
            tail.totals.add(record)
            end = call_end_unix(record)
            if end is not None:
                tail.window.add(end, record)
                tail.first_end = end if tail.first_end is None else min(tail.first_end, end)
                tail.last_end = end if tail.last_end is None else max(tail.last_end, end)
        return tail

    def view(self, episode_id: str, now: float) -> dict[str, Any]:
        """Totals, rates over the last window, and the average $/h since the first call."""
        with self._lock:
            tail = self._update(episode_id)
            rates = tail.window.rates(now, self.window_s)
            elapsed = None if tail.first_end is None else max(now - tail.first_end, self.window_s)
            return {
                **tail.totals.to_json(),
                "first_call_utc": _utc(tail.first_end),
                "last_call_utc": _utc(tail.last_end),
                "window_s": self.window_s,
                **rates,
                "usd_per_hour_avg": (
                    None if elapsed is None else round(tail.totals.cost_usd * 3600.0 / elapsed, 4)
                ),
            }


def read_records(directory: str | Path, episode_id: str) -> list[dict[str, Any]]:
    """Every parsable record of one episode's gateway log (empty if there is none)."""
    path = Path(directory) / f"{episode_id.replace('/', '_')}.jsonl"
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line being appended
        if isinstance(record, dict):
            records.append(record)
    return records


def export_window(episode: Mapping[str, Any]) -> tuple[float | None, tuple[str, ...] | None]:
    """The end of an episode's window for lost time (the earlier of its deadline and its close;
    fairness-r2 FR2-8) and its harness's User-Agent prefixes (security-r2 SEC-R2-4)."""
    try:
        from nasbench.agents.adaptations import harness_user_agents
    except ImportError:  # a container without the agents package: the old abort rule

        def harness_user_agents(agent: str) -> tuple[str, ...] | None:
            return None

    def unix(text: Any) -> float | None:
        if not isinstance(text, str):
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None

    deadline, closed = unix(episode.get("deadline_utc")), unix(episode.get("closed_utc"))
    end = deadline if closed is None or deadline is None else min(deadline, closed)
    agent = (episode.get("meta") or {}).get("agent")
    return end, harness_user_agents(str(agent)) if agent else None


def export_summary(
    records: list[dict[str, Any]],
    window_s: float = RATE_WINDOW_S,
    deadline_unix: float | None = None,
    harness_uas: Sequence[str] | None = None,
) -> dict[str, Any]:
    """An episode's gateway totals for the broker export: `logs.summarize` (with the time lost to
    failed calls up to `deadline_unix`, the earlier of the deadline and the close; client aborts
    counted only from `harness_uas`), the record count and the peak rates."""
    totals = summarize(records, deadline_unix, harness_uas)
    return totals | {"records": len(records), "peak": peak_rates(records, window_s)}
