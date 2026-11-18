"""Local gateway for development and CLI compatibility runs (no Modal).

    uv run python -m nasbench.gateway.devserver --port 8780 \\
        --episode anthropic:claude-haiku-5-5 --episode gemini:gemini-3.8-flash \\
        --log-dir /tmp/nb_gw_logs

Runs the gateway on 127.0.0.1 with an in-process broker (FakeExecutor, as in
`nasbench.broker.devserver`) whose key registry is the gateway's key store, so `--episode`
creates an episode and prints a working virtual key. The broker devserver app is mounted at
`/_broker` (its `/admin/<op>` routes stay loopback-only), so a Harbor agent can use
`nas_admin=http://127.0.0.1:<port>/_broker`; its admin `status` / `export` include the episodes'
spend from this server's logs (`scripts/watch.py --admin http://127.0.0.1:<port>/_broker`). Real
provider keys come from the ANTHROPIC_API_KEY, OPENAI_API_KEY and OPENROUTER_API_KEY
environment variables.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Mapping
from functools import partial
from typing import Any

import uvicorn
from starlette.concurrency import run_in_threadpool
from starlette.routing import Mount

from nasbench.broker import devserver as broker_devserver
from nasbench.broker.core import Broker, BrokerConfig
from nasbench.broker.executor import FakeExecutor
from nasbench.broker.files import MemoryJobFiles
from nasbench.broker.keys import KeyRegistry
from nasbench.broker.store import MemoryEventStore
from nasbench.gateway.app import create_app
from nasbench.gateway.bodies import MAX_BODY_BYTES
from nasbench.gateway.logs import JsonlLogSink
from nasbench.gateway.spend import read_records

UPSTREAM_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


class RegistryKeyStore:
    """The gateway's KeyStore over the in-process broker's key registry."""

    def __init__(self, registry: KeyRegistry) -> None:
        self.registry = registry

    async def get(self, key_hash: str) -> Mapping[str, Any] | None:
        return self.registry.get(key_hash)


class InProcessBroker:
    """The gateway's BrokerClient over a local Broker (its ops are synchronous)."""

    def __init__(self, broker: Broker) -> None:
        self.broker = broker

    async def agent_op(self, episode_id: str, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await run_in_threadpool(self.broker.agent_op, episode_id, op, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="nasbench gateway dev server")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--log-dir", default="/tmp/nasbench-gateway-logs")
    parser.add_argument("--speed", type=float, default=60.0, help="fake GPU jobs: sim s per s")
    parser.add_argument(
        "--episode",
        action="append",
        default=[],
        metavar="ROUTE:MODEL[:EFFORT[:SECONDS]]",
        help="create an episode and print its virtual key (repeatable)",
    )
    args = parser.parse_args()

    from nasbench.task.spec import validate

    registry = KeyRegistry()
    files = MemoryJobFiles()
    broker = Broker(
        validate=validate,
        executor=FakeExecutor(speed=args.speed, files=files),
        config=BrokerConfig(capacity=max(4, len(args.episode))),
        store=MemoryEventStore(),
        keys=registry,
        files=files,
    )
    broker_devserver.synthetic_references(broker, validate, range(10))
    for n, item in enumerate(args.episode):
        route, model, *rest = item.split(":")
        effort = rest[0] if rest else "high"
        seconds = int(rest[1]) if len(rest) > 1 else 7200
        envelope = broker.admin_op(
            "create_episode",
            {
                "task": "minparams",
                "wallclock_sec": seconds,
                "slots": 1,
                "model": model,
                "route": route,
                "effort": effort,
                "label": "gateway-devserver",
                "idempotency_key": f"gw-dev-{time.time_ns()}-{n}",
            },
        )
        if not envelope["ok"]:
            raise SystemExit(f"--episode {item}: {envelope['error']}")
        result = envelope["result"]
        print(
            f"episode {result['episode_id']} {route}/{model} key {result['agent_key']}", flush=True
        )
    broker.start_scheduler(0.25)

    app = create_app(
        RegistryKeyStore(registry),
        InProcessBroker(broker),
        {name: os.environ.get(env, "") for name, env in UPSTREAM_ENV.items()},
        JsonlLogSink(args.log_dir),
        spend_history=partial(read_records, args.log_dir),
    )
    broker_app = broker_devserver.create_app(broker, gateway_logs=args.log_dir)
    app.router.routes.insert(0, Mount("/_broker", app=broker_app))
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=args.port,
        log_level="warning",
        ws_max_size=MAX_BODY_BYTES,
        ws_per_message_deflate=False,  # as in production (gateway_server.uvicorn_config)
    )


if __name__ == "__main__":
    main()
