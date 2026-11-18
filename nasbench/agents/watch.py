"""Spend and token-rate alerts for open episodes (SEC-9; CLI: scripts/watch.py).

Monitoring only: an alert never stops, slows or caps an episode (the benchmark has no budget
caps). The broker's admin `status` reports each open episode's `spend` from the gateway log
(running $ and tokens, and rates over the last 10 minutes; `nasbench.gateway.spend`). An episode
whose $/h or tokens/min (input incl. cache + output) is above its threshold raises an alert: it is
printed, appended to a local JSONL log and written to the episode's own record with the broker's
admin `note` op (kind `spend_alert`, shown in the export's `admin_actions`). While the rate stays
above the threshold the alert repeats every `repeat_s`; when it falls back, a `spend_cleared`
note follows. An episode's answered model calls whose usage is unknown (`usage_unknown_calls`:
their $ is an estimate or missing; security-r5 SEC-R5-1) raise an alert each time the count
grows, and so do its answered calls that used a server-side tool (`server_tool_calls`: a policy
bypass, every server tool is refused; security-r6 SEC-R6-1).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from nasbench.scoring.admin import AdminClient, AdminError

Metric = Literal["usd_per_hour", "tokens_per_min", "usage_unknown_calls", "server_tool_calls"]
METRICS: tuple[Metric, ...] = ("usd_per_hour", "tokens_per_min")  # rate metrics
COUNTS: tuple[Metric, ...] = ("usage_unknown_calls", "server_tool_calls")  # alert on each rise
UNITS = {
    "usd_per_hour": "$/h",
    "tokens_per_min": "tokens/min",
    "usage_unknown_calls": "calls",
    "server_tool_calls": "calls",
}
# Starting points, not limits: Claude Code + Haiku 5.5 ran at ~0.1 $/h and ~120K tokens/min,
# Gemini CLI + Gemini 3.8 Flash at ~1.5 $/h (notes/audit_round1.md section 5); flagship models
# at 230K-token contexts are expected near 10-20 $/h and up to ~1M tokens/min.
DEFAULT_USD_PER_HOUR = 25.0
DEFAULT_TOKENS_PER_MIN = 1_500_000.0
DEFAULT_REPEAT_S = 1800.0


class NoSpendError(RuntimeError):
    """The broker's status has no `spend` block (deployed before SEC-9: redeploy)."""


@dataclass(frozen=True)
class Thresholds:
    usd_per_hour: float = DEFAULT_USD_PER_HOUR
    tokens_per_min: float = DEFAULT_TOKENS_PER_MIN
    repeat_s: float = DEFAULT_REPEAT_S

    def of(self, metric: Metric) -> float:
        return self.usd_per_hour if metric == "usd_per_hour" else self.tokens_per_min


@dataclass(frozen=True)
class Event:
    """An alert (`spend_alert`) or the end of one (`spend_cleared`) for one episode and metric."""

    kind: Literal["spend_alert", "spend_cleared"]
    episode_id: str
    metric: Metric
    value: float
    threshold: float
    spend: dict[str, Any]

    def message(self) -> str:
        if self.metric == "server_tool_calls":
            return (
                f"{self.episode_id}: {self.value:.0f} answered model calls used a server-side "
                f"tool (was {self.threshold:.0f}; every server tool is refused by the policy: "
                "a bypass, check the gateway log's `server_tools`)"
            )
        if self.metric == "usage_unknown_calls":
            return (
                f"{self.episode_id}: {self.value:.0f} answered model calls without a usage "
                f"(was {self.threshold:.0f}; their $ is estimated or missing: check the gateway "
                f"log; episode so far: ${float(self.spend.get('cost_usd') or 0):.2f}, "
                f"{self.spend.get('llm_calls')} calls)"
            )
        unit = UNITS[self.metric]
        window = int(float(self.spend.get("window_s") or 0) // 60)
        state = "above" if self.kind == "spend_alert" else "back below"
        return (
            f"{self.episode_id}: {self.value:,.4g} {unit} over the last {window} min, {state} the "
            f"alert threshold {self.threshold:,.4g} {unit} (episode so far: "
            f"${float(self.spend.get('cost_usd') or 0):.2f}, {self.spend.get('llm_calls')} calls)"
        )

    def note(self) -> dict[str, Any]:
        """The admin `note` payload."""
        data = {
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
            "spend": self.spend,
        }
        return {
            "episode_id": self.episode_id,
            "kind": self.kind,
            "message": self.message()[:200],
            "data": data,
        }


@dataclass
class SpendWatch:
    """Alert state across polls: when each (episode, metric) alerted last."""

    thresholds: Thresholds = field(default_factory=Thresholds)
    _alerted: dict[tuple[str, Metric], float] = field(default_factory=lambda: {})
    _counts_seen: dict[tuple[str, Metric], int] = field(default_factory=lambda: {})

    def check(self, status: dict[str, Any], now: float) -> list[Event]:
        """Events for one admin `status` (NoSpendError if it carries no spend)."""
        spend = status.get("spend")
        if not isinstance(spend, dict):
            raise NoSpendError("broker status has no `spend` (deployed before SEC-9; redeploy)")
        events: list[Event] = []
        for episode_id, view in sorted(spend.items()):
            if not isinstance(view, dict):
                continue
            for metric in METRICS:
                value = float(view.get(metric) or 0.0)
                threshold = self.thresholds.of(metric)
                key = (str(episode_id), metric)
                last = self._alerted.get(key)
                if value > threshold:
                    if last is None or now - last >= self.thresholds.repeat_s:
                        self._alerted[key] = now
                        events.append(
                            Event("spend_alert", key[0], metric, value, threshold, dict(view))
                        )
                elif last is not None:
                    del self._alerted[key]
                    events.append(
                        Event("spend_cleared", key[0], metric, value, threshold, dict(view))
                    )
            for metric in COUNTS:
                count = int(view.get(metric) or 0)
                key = (str(episode_id), metric)
                seen = self._counts_seen.get(key, 0)
                if count > seen:
                    self._counts_seen[key] = count
                    events.append(Event("spend_alert", key[0], metric, count, seen, dict(view)))
        open_now = set(spend)
        for key in [k for k in self._alerted if k[0] not in open_now]:
            del self._alerted[key]  # closed episodes
        for key in [k for k in self._counts_seen if k[0] not in open_now]:
            del self._counts_seen[key]
        return events


def _utc(now: float) -> str:
    return datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class Delivery:
    """Where events go: stdout, a local JSONL log, and the episode's record (admin `note`)."""

    admin: AdminClient
    log_path: Path | None
    out: Callable[[str], None] = print
    note_supported: bool = True

    def send(self, event: Event, now: float) -> bool:
        """Deliver one event; True if the broker recorded it on the episode."""
        word = "ALERT" if event.kind == "spend_alert" else "cleared"
        self.out(f"[watch {_utc(now)}] {word} {event.message()}")
        noted = False
        if self.note_supported:
            try:
                self.admin.call("note", event.note())
                noted = True
            except AdminError as exc:
                if exc.status == 404 and "note" in str(exc):
                    self.note_supported = False
                    self.out(
                        "[watch] the deployed broker has no `note` op (deployed before SEC-9); "
                        "alerts go to stdout and the local log until the next deploy"
                    )
                else:
                    self.out(f"[watch] could not note {event.episode_id}: {exc}")
            except Exception as exc:  # the next poll tries the next event again
                self.out(f"[watch] could not note {event.episode_id}: {exc}")
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"ts": _utc(now), "noted": noted, **event.note()}
            with self.log_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        return noted


def spend_table(status: dict[str, Any]) -> list[str]:
    """One line per open episode: running $ and tokens, and the recent rates."""
    lines: list[str] = []
    for episode_id, view in sorted((status.get("spend") or {}).items()):
        tokens = view.get("tokens") or {}
        lines.append(
            f"  {episode_id}  ${float(view.get('cost_usd') or 0):8.2f}  "
            f"{int(view.get('llm_calls') or 0):5d} calls  "
            f"{int(tokens.get('input') or 0) + int(tokens.get('output') or 0):>12,} tokens  "
            f"{float(view.get('usd_per_hour') or 0):7.2f} $/h  "
            f"{float(view.get('tokens_per_min') or 0):>11,.0f} tok/min (last "
            f"{int(float(view.get('window_s') or 0) // 60)} min)"
        )
    return lines


def poll_once(
    admin: AdminClient, watch: SpendWatch, delivery: Delivery, now: float | None = None
) -> tuple[dict[str, Any], list[Event]]:
    """One status poll: check and deliver; returns the status and the events."""
    now = time.time() if now is None else now
    status = admin.call("status", {})
    events = watch.check(status, now)
    for event in events:
        delivery.send(event, now)
    return status, events
