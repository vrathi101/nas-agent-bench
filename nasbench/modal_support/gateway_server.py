"""The gateway inside its Modal container: adapters and uvicorn.

`serve()` is the body of the `@modal.web_server` function. In order:

1. build `nasbench.gateway.app.create_app` with a modal.Dict key store, a Modal-RPC broker
   client, the real provider keys from the environment (a Modal Secret) and a JSONL log sink on
   the gateway-logs Volume;
2. run uvicorn on 0.0.0.0:<port> in a daemon thread and wait until it accepts connections;
3. commit the logs Volume every few seconds from another daemon thread.

Before uvicorn starts, `GatewayHeartbeat` appends this container's start to the state Dict
(with the previous container's last heartbeat), and from then on writes a heartbeat there every
10 s: the broker's export measures gateway restarts and downtime from them, as it does its own
(faults-r1 F3; a SIGKILLed gateway left no record, and the Volume loses its uncommitted tail).
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Protocol

import uvicorn

from nasbench.gateway.app import create_app
from nasbench.gateway.bodies import MAX_BODY_BYTES
from nasbench.gateway.logs import JsonlLogSink
from nasbench.gateway.spend import read_records
from nasbench.modal_support.names import (
    GATEWAY_ALIVE_EVERY_S,
    GATEWAY_ALIVE_KEY,
    GATEWAY_STARTS_KEPT,
    GATEWAY_STARTS_KEY,
)

log = logging.getLogger(__name__)

UPSTREAM_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
LOG_COMMIT_S = 10.0


class AioDictGet(Protocol):
    async def aio(self, key: Any, default: Any = None) -> Any: ...


class AioRemote(Protocol):
    async def aio(self, *args: Any) -> Any: ...


class DictKeyStore:
    """The gateway's KeyStore over modal.Dict "nasbench-keys" (written by the broker)."""

    def __init__(self, get: AioDictGet) -> None:
        self._get = get  # modal.Dict(...).get

    async def get(self, key_hash: str) -> Mapping[str, Any] | None:
        record = await self._get.aio(key_hash)
        return record if isinstance(record, dict) else None


class RpcBrokerClient:
    """The gateway's BrokerClient: `Broker().agent_op.remote.aio(...)` on the deployed app."""

    def __init__(self, remote: AioRemote) -> None:
        self._remote = remote  # Broker().agent_op.remote

    async def agent_op(self, episode_id: str, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        envelope = await self._remote.aio(episode_id, op, payload)
        if not isinstance(envelope, dict):
            raise TypeError(f"broker returned {type(envelope).__name__}, expected an envelope")
        return envelope


class PeriodicCommit:
    """Calls `commit` every `interval_s` on a daemon thread (Volume commits of the call logs)."""

    def __init__(self, commit: Callable[[], None], interval_s: float = LOG_COMMIT_S) -> None:
        self._commit = commit
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="log-commit", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(30)
        self._commit_once()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._commit_once()

    def _commit_once(self) -> None:
        try:
            self._commit()
        except Exception:
            log.warning("gateway log volume commit failed", exc_info=True)


class SyncKV(Protocol):
    """The state Dict as the gateway uses it (modal.Dict's blocking get/put)."""

    def get(self, key: str, default: Any = None, /) -> Any: ...

    def put(self, key: str, value: Any, /) -> Any: ...


class GatewayHeartbeat:
    """This gateway container's start record and heartbeat in the state Dict (module docstring;
    `names.GATEWAY_*`). Failures are logged and never stop the gateway."""

    def __init__(
        self,
        kv: SyncKV,
        container: str,
        *,
        interval_s: float = GATEWAY_ALIVE_EVERY_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._kv = kv
        self.container = container
        self._interval_s = interval_s
        self._clock = clock
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gateway-alive", daemon=True)
        self.record: dict[str, Any] | None = None

    def record_start(self) -> dict[str, Any]:
        """Append {ts, container, prev_alive_ts, prev_container} (before accepting connections)."""
        alive = self._safe_get(GATEWAY_ALIVE_KEY)
        record: dict[str, Any] = {
            "ts": self._clock(),
            "container": self.container,
            "prev_alive_ts": float(alive["unix"]) if isinstance(alive, dict) else None,
            "prev_container": alive.get("container") if isinstance(alive, dict) else None,
        }
        self.record = record
        self._append(record)
        return record

    def mark_ready(self) -> None:
        """The container now listens: its outage ends here (`ready_ts`); starts the heartbeat."""
        if self.record is not None:
            self.record["ready_ts"] = self._clock()
            self._append(self.record, replace=True)
        self.beat()
        self._thread.start()

    def beat(self) -> None:
        try:
            self._kv.put(GATEWAY_ALIVE_KEY, {"container": self.container, "unix": self._clock()})
        except Exception:
            log.warning("gateway heartbeat write failed", exc_info=True)

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.beat()

    def _safe_get(self, key: str) -> Any:
        try:
            return self._kv.get(key)
        except Exception:
            log.warning("gateway state read failed", exc_info=True)
            return None

    def _append(self, record: dict[str, Any], replace: bool = False) -> None:
        starts = self._safe_get(GATEWAY_STARTS_KEY)
        items = [s for s in starts if isinstance(s, dict)] if isinstance(starts, list) else []
        if replace:
            items = [s for s in items if s.get("container") != record["container"]]
        items.append(dict(record))
        try:
            self._kv.put(GATEWAY_STARTS_KEY, items[-GATEWAY_STARTS_KEPT:])
        except Exception:
            log.warning("gateway start record write failed", exc_info=True)


def upstream_keys(environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Provider keys by upstream; an absent key, or an unresolved secret-manager reference (a
    value containing "://"), leaves that route off."""
    keys = {name: environ.get(var, "") for name, var in UPSTREAM_ENV.items()}
    return {name: key for name, key in keys.items() if key and "://" not in key}


def wait_for_port(port: int, timeout_s: float, thread: threading.Thread) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("uvicorn exited during startup")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"gateway not listening on port {port} after {timeout_s:.0f}s")


def uvicorn_config(app: Any, port: int) -> uvicorn.Config:
    """The gateway's server settings. WebSocket messages have the HTTP body cap (32 MB) and no
    per-message deflate: a small deflated frame inflated on the event loop, up to twice the
    HTTP cap, and WebSocket messages count against no upload cap (security-r2 SEC-R2-3). Codex
    connects and runs calls without it (it applies to every harness alike: transport only)."""
    return uvicorn.Config(
        app,
        host="0.0.0.0",
        port=port,
        ws_max_size=MAX_BODY_BYTES,
        ws_per_message_deflate=False,
        timeout_keep_alive=75,
        log_level="warning",
    )


def serve(
    *,
    port: int,
    keys_get: AioDictGet,
    broker_remote: AioRemote,
    logs_dir: str,
    commit_logs: Callable[[], None],
    state_kv: SyncKV | None = None,
    container: str | None = None,
) -> PeriodicCommit:
    """Start the gateway (see the module docstring); returns the running log committer."""
    heartbeat = None
    if state_kv is not None:
        name = container or os.environ.get("MODAL_TASK_ID", "local")
        heartbeat = GatewayHeartbeat(state_kv, name)
        heartbeat.record_start()
    keys = upstream_keys()
    log.info("gateway upstreams configured: %s", sorted(keys))
    app = create_app(
        DictKeyStore(keys_get),
        RpcBrokerClient(broker_remote),
        keys,
        JsonlLogSink(logs_dir),
        spend_history=partial(read_records, logs_dir),
    )
    server = uvicorn.Server(uvicorn_config(app, port))
    thread = threading.Thread(target=server.run, name="gateway-uvicorn", daemon=True)
    thread.start()
    wait_for_port(port, 60.0, thread)
    if heartbeat is not None:
        heartbeat.mark_ready()
    committer = PeriodicCommit(commit_logs)
    committer.start()
    return committer
