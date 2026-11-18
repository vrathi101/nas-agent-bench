"""Test doubles for the broker: a manual clock, a toy spec validator and a test harness.

`toy_validate` mimics the shape of nasbench.task.spec.validate (ok, errors, params, spec_hash,
flops_ratio, est_seconds, ...) with simplified rules, so broker tests do not depend on the task
core. It is NOT the benchmark's validator.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from typing import Any

from nasbench.broker.core import Broker, BrokerConfig
from nasbench.broker.executor import FakeExecutor, FaultKind
from nasbench.broker.files import MemoryJobFiles
from nasbench.broker.keys import KeyRegistry
from nasbench.broker.store import EventStore, Fence, MemoryEventStore, MemoryKV

VOCAB = 32768
CONTEXT = 1024
BASELINE_FLOPS = 59_768_832  # toy formula applied to the baseline


class ManualClock:
    """A clock that only moves when told to (thread-safe)."""

    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self._now = start
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += seconds
            return self._now


def toy_spec(
    d_model: int = 384, n_layers: int = 8, hidden: int = 1536, name: str | None = None
) -> dict[str, Any]:
    """A plain transformer spec in nas-bench.arch.v1 format (the baseline by default)."""
    spec: dict[str, Any] = {
        "format": "nas-bench.arch.v1",
        "d_model": d_model,
        "n_heads": max(1, d_model // 64),
        "layers": [{"attn": f"A{i}", "ffn": f"F{i}"} for i in range(n_layers)],
        "ffns": {f"F{i}": {"hidden": hidden, "act": "gelu"} for i in range(n_layers)},
    }
    if name is not None:
        spec["name"] = name
    return spec


def toy_validate(spec: dict[str, Any]) -> dict[str, Any]:
    """Simplified validator: checks the core shape, counts params, hashes semantic fields."""
    errors: list[str] = []
    allowed = {"format", "name", "description", "d_model", "n_heads", "layers", "ffns"}
    errors += [f"{k}: unknown key" for k in sorted(set(spec) - allowed)]
    if spec.get("format") != "nas-bench.arch.v1":
        errors.append('format: must be "nas-bench.arch.v1"')
    d, heads = spec.get("d_model"), spec.get("n_heads")
    layers, ffns = spec.get("layers"), spec.get("ffns")
    if not isinstance(d, int) or not 32 <= d <= 1024:
        errors.append("d_model: must be an int in [32, 1024]")
    if not isinstance(heads, int) or heads < 1 or (isinstance(d, int) and d % heads):
        errors.append("n_heads: must divide d_model")
    if not isinstance(layers, list) or not layers:
        errors.append("layers: must be a non-empty list")
    if not isinstance(ffns, dict):
        errors.append("ffns: must be an object")
    if errors:
        return {"ok": False, "errors": errors, "warnings": []}
    assert isinstance(d, int) and isinstance(layers, list) and isinstance(ffns, dict)
    attn_ids = {layer.get("attn") for layer in layers if layer.get("attn")}
    ffn_ids = {layer.get("ffn") for layer in layers if layer.get("ffn")}
    if ffn_ids - set(ffns):
        return {"ok": False, "errors": ["layers: undefined FFN id"], "warnings": []}
    hidden = {fid: int(ffns[fid]["hidden"]) for fid in ffn_ids}
    attn = len(attn_ids) * (4 * d * d + 2 * d)
    ffn = sum(2 * d * h + 2 * d for h in hidden.values())
    params = (VOCAB + CONTEXT) * d + 2 * d + attn + ffn
    flops = 2 * VOCAB * d + sum(
        8 * d * d + 2 * CONTEXT * d + (4 * d * hidden[layer["ffn"]] if layer.get("ffn") else 0)
        for layer in layers
    )
    semantic = {k: v for k, v in spec.items() if k not in ("name", "description")}
    spec_hash = hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()[:16]
    ratio = flops / BASELINE_FLOPS
    return {
        "ok": True,
        "errors": [],
        "warnings": [],
        "params": params,
        "param_breakdown": {},
        "applications": len(layers),
        "flops_per_token": flops,
        "flops_ratio": round(ratio, 4),
        "est_seconds": round(60 + 60 * ratio, 1),
        "spec_hash": spec_hash,
    }


class Harness:
    """A Broker over a FakeExecutor, a manual clock and in-memory stores, with assert helpers."""

    def __init__(
        self,
        *,
        config: BrokerConfig | None = None,
        executor: FakeExecutor | None = None,
        fault: Callable[[dict[str, Any]], FaultKind | None] | None = None,
        store: EventStore | None = None,
        mirror: MemoryKV | None = None,
        fence: Fence | None = None,
        clock: ManualClock | None = None,
        keys: KeyRegistry | None = None,
        prev_alive_ts: float | None = None,
        files: MemoryJobFiles | None = None,
    ) -> None:
        self.clock = clock or ManualClock()
        self.mirror = mirror if mirror is not None else MemoryKV()
        self.files = files if files is not None else MemoryJobFiles()
        self.executor = executor or FakeExecutor(
            clock=self.clock, token_kv=self.mirror, fault=fault, files=self.files
        )
        self.store: EventStore = store if store is not None else MemoryEventStore()
        self.broker = Broker(
            validate=toy_validate,
            executor=self.executor,
            config=config,
            store=self.store,
            keys=keys,
            mirror=self.mirror,
            fence=fence,
            clock=self.clock,
            prev_alive_ts=prev_alive_ts,
            files=self.files,
        )

    def admin(self, op: str, **payload: Any) -> Any:
        envelope = self.broker.admin_op(op, payload)
        assert envelope["ok"], envelope
        return envelope["result"]

    def agent(self, episode_id: str, op: str, **payload: Any) -> Any:
        envelope = self.broker.agent_op(episode_id, op, payload)
        assert envelope["ok"], envelope
        return envelope["result"]

    def agent_error(self, episode_id: str, op: str, **payload: Any) -> tuple[int, str]:
        envelope = self.broker.agent_op(episode_id, op, payload)
        assert not envelope["ok"], envelope
        return envelope["status"], envelope["error"]

    def episode(
        self,
        task: str = "minparams",
        slots: int = 2,
        wallclock_sec: int = 7200,
        key: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Create an episode; returns (episode_id, agent_key)."""
        result = self.admin(
            "create_episode",
            task=task,
            wallclock_sec=wallclock_sec,
            slots=slots,
            model="test-model",
            route="anthropic",
            effort="high",
            meta=meta or {},
            idempotency_key=key or f"trial-{len(self.admin('list')['episodes'])}",
        )
        return result["episode_id"], result["agent_key"]

    def run(self, seconds: float, step: float = 5.0) -> None:
        """Advance the clock in `step`s, ticking after each."""
        elapsed = 0.0
        while elapsed < seconds:
            self.clock.advance(step)
            self.broker.tick()
            elapsed += step
