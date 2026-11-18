"""Small shared helpers: the broker error type, UTC formatting and JSON utilities."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any

MAX_STEPS = 5000  # the frozen recipe's training steps; stop_at truncates this schedule


class BrokerError(Exception):
    """An expected, client-facing failure. `message` is short and safe to show to an agent."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def utc_iso(ts: float | None) -> str | None:
    """Unix seconds -> '2026-11-12T19:20:05Z' (None stays None)."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: str) -> float:
    """Inverse of utc_iso."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def utc_unix(text: Any) -> float | None:
    """`parse_utc` for a value that may be missing or malformed (None then)."""
    if not isinstance(text, str):
        return None
    try:
        return parse_utc(text)
    except ValueError:
        return None


def json_copy(value: Any) -> Any:
    """Deep copy through JSON, which also asserts the value holds only JSON primitives."""
    return json.loads(json.dumps(value, allow_nan=False))


def finite(value: Any) -> Any:
    """Copy of a JSON-like value with NaN/inf floats replaced by None (a diverged run's curve)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite(v) for v in value]
    return value


def json_size(value: Any) -> int:
    """Size in bytes of the compact JSON encoding."""
    return len(json.dumps(value, separators=(",", ":")).encode())


def spec_key(spec: dict[str, Any]) -> str:
    """Content key of a spec for storing it once: sha256 of its canonical JSON, every field
    included (unlike the validator's spec_hash, which ignores name and description)."""
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def clip(text: str, limit: int = 300) -> str:
    """Truncate a message for display."""
    return text if len(text) <= limit else text[: limit - 3] + "..."
