"""Local dev server: the broker's agent and admin ops over HTTP, backed by a FakeExecutor.

    uv run python -m nasbench.broker.devserver --port 8790 --speed 60 --episode minparams:3600:4

POST /nas/v1/<op>  JSON payload, `Authorization: Bearer nbk_...` (the episode comes from the key)
POST /admin/<op>   JSON payload, loopback clients only
GET  /healthz

Success: HTTP 200 with the op result as the body. Failure: the broker's status code with
{"error": "<short message>"}. This mirrors what the gateway's /nas relay serves in production.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from nasbench.broker.common import MAX_STEPS, utc_iso
from nasbench.broker.core import Broker, BrokerConfig, Validator
from nasbench.broker.executor import FakeExecutor, synthetic_curve, synthetic_result
from nasbench.broker.files import MemoryJobFiles
from nasbench.broker.keys import KeyRegistry, record_scope, scope_allows
from nasbench.broker.store import EventStore, JsonlEventStore, MemoryEventStore
from nasbench.gateway.spend import SpendMonitor, export_summary, export_window, read_records

log = logging.getLogger("nasbench.devserver")

MAX_BODY_BYTES = 1 << 20
LOOPBACK = frozenset({"127.0.0.1", "::1"})


def create_app(
    broker: Broker,
    *,
    admin_hosts: frozenset[str] = LOOPBACK,
    max_body: int = MAX_BODY_BYTES,
    gateway_logs: str | Path | None = None,
) -> FastAPI:
    """`gateway_logs`: a gateway log directory; admin `status` then reports each open episode's
    `spend` and `export` its `gateway` summary, as the deployed broker does (SEC-9)."""
    monitor = SpendMonitor(gateway_logs) if gateway_logs is not None else None
    app = FastAPI(title="nasbench broker (dev)", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "now_utc": utc_iso(time.time())}

    @app.post("/nas/v1/{op}")
    async def agent(op: str, request: Request) -> JSONResponse:
        auth = request.headers.get("authorization", "")
        scheme, _, token = auth.partition(" ")
        record = broker.keys.resolve(token.strip(), time.time()) if scheme == "Bearer" else None
        if record is None:
            return _error(401, "invalid, revoked or expired key")
        if not scope_allows(record_scope(record), "nas"):  # a split episode's LLM-only key
            return _error(403, "this key is not valid on nas routes")
        payload = await _read_json(request, max_body)
        if isinstance(payload, JSONResponse):
            return payload
        envelope = await run_in_threadpool(broker.agent_op, record["episode_id"], op, payload)
        return _respond(envelope)

    @app.post("/admin/{op}")
    async def admin(op: str, request: Request) -> JSONResponse:
        if request.client is None or request.client.host not in admin_hosts:
            return _error(403, "admin ops are local-only")
        payload = await _read_json(request, 64 * max_body)
        if isinstance(payload, JSONResponse):
            return payload
        envelope = await run_in_threadpool(broker.admin_op, op, payload)
        if monitor is not None and envelope["ok"]:
            result = envelope["result"]
            if op == "status":
                episodes = list(result.get("open_episodes") or [])
                result["spend"] = {e: monitor.view(e, time.time()) for e in episodes}
            elif op == "export" and result["episode"]["episode_id"] != "admin":
                records = read_records(monitor.directory, result["episode"]["episode_id"])
                end, uas = export_window(result["episode"])
                result["gateway"] = export_summary(records, monitor.window_s, end, uas)
        return _respond(envelope)

    return app


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _respond(envelope: dict[str, Any]) -> JSONResponse:
    if envelope["ok"]:
        return JSONResponse(envelope["result"])
    return _error(envelope["status"], envelope["error"])


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name} is not allowed")


async def _read_json(request: Request, limit: int) -> Any:
    """The JSON body ({} if empty), or an error response for oversized / malformed bodies."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        return _error(413, f"request body exceeds {limit} bytes")
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            return _error(413, f"request body exceeds {limit} bytes")
    if not body.strip():
        return {}
    try:
        return json.loads(body, parse_constant=_reject_constant)
    except ValueError:
        return _error(400, "request body must be valid JSON")


def plain_spec(name: str, d_model: int, hidden: int) -> dict[str, Any]:
    """A plain 8-layer transformer (64-dim heads) in nas-bench.arch.v1."""
    return {
        "format": "nas-bench.arch.v1",
        "name": name,
        "d_model": d_model,
        "n_heads": d_model // 64,
        "layers": [{"attn": f"A{i}", "ffn": f"F{i}"} for i in range(8)],
        "ffns": {f"F{i}": {"hidden": hidden, "act": "gelu"} for i in range(8)},
    }


# task -> synthetic reference sets: the 27,144,960-param baseline, plus the V2 plain-d192 anchor
REFERENCE_SPECS = {
    "minparams": [plain_spec("baseline", 384, 1536)],
    "mincap": [plain_spec("baseline", 384, 1536), plain_spec("plain_d192", 192, 768)],
}


def synthetic_references(broker: Broker, validate: Validator, seeds: range) -> None:
    """Register FakeExecutor-style runs as each task's reference sets (see REFERENCE_SPECS)."""
    for task, specs in REFERENCE_SPECS.items():
        for spec in specs:
            report = validate(spec)
            runs: list[dict[str, Any]] = []
            for seed in seeds:
                payload = {
                    "spec_hash": report["spec_hash"],
                    "params": report["params"],
                    "seed": seed,
                    "stop_at": MAX_STEPS,
                }
                curve = synthetic_curve(report["spec_hash"], report["params"], seed, MAX_STEPS)
                result = synthetic_result(payload, curve, status="done", duration_s=150.0)
                runs.append({"spec": spec, "seed": seed, "result": result})
            request = {"task": task, "name": spec["name"], "runs": runs}
            envelope = broker.admin_op("set_references", request)
            if not envelope["ok"]:
                raise RuntimeError(f"could not register references: {envelope['error']}")


def _load_validator() -> Validator:
    from nasbench.task.spec import validate

    return validate


def main() -> None:
    parser = argparse.ArgumentParser(description="nasbench broker dev server (FakeExecutor)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--speed", type=float, default=60.0, help="simulated seconds per second")
    parser.add_argument("--cold-start", type=float, default=20.0, help="simulated cold start (s)")
    parser.add_argument("--capacity", type=int, default=16, help="GPU slot pool (D10: 16)")
    parser.add_argument("--mock-capacity", type=int, default=16, help="slot pool of mock episodes")
    parser.add_argument("--admin-slots", type=int, default=0)
    parser.add_argument("--state", help="JSONL event log (default: in memory)")
    parser.add_argument("--tick", type=float, default=0.25, help="scheduler interval (s)")
    parser.add_argument(
        "--episode",
        action="append",
        default=[],
        metavar="TASK:SECONDS:SLOTS",
        help="create an episode at startup and print its key (repeatable)",
    )
    parser.add_argument("--reference-seeds", type=int, default=10, help="synthetic baseline refs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    validate = _load_validator()
    store: EventStore = JsonlEventStore(args.state) if args.state else MemoryEventStore()
    config = BrokerConfig(
        capacity=args.capacity, admin_slots=args.admin_slots, mock_capacity=args.mock_capacity
    )
    files = MemoryJobFiles()
    executor = FakeExecutor(speed=args.speed, cold_start_s=args.cold_start, files=files)
    broker = Broker(
        validate=validate,
        executor=executor,
        config=config,
        store=store,
        keys=KeyRegistry(),
        files=files,
    )
    if args.reference_seeds > 0:
        synthetic_references(broker, validate, range(args.reference_seeds))
    for n, item in enumerate(args.episode):
        task, seconds, slots = item.split(":")
        envelope = broker.admin_op(
            "create_episode",
            {
                "task": task,
                "wallclock_sec": int(seconds),
                "slots": int(slots),
                "model": "dev-model",
                "route": "anthropic",
                "effort": "high",
                "label": "devserver",
                "idempotency_key": f"devserver-{time.time_ns()}-{n}",
            },
        )
        if not envelope["ok"]:
            raise SystemExit(f"--episode {item}: {envelope['error']}")
        result = envelope["result"]
        print(
            f"episode {result['episode_id']} task {task} deadline {result['deadline_utc']} "
            f"key {result['agent_key']}",
            flush=True,
        )
    broker.start_scheduler(args.tick)
    uvicorn.run(create_app(broker), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
