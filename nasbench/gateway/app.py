"""The nasbench LLM gateway: the only egress of an agent sandbox (DESIGN section 6).

`create_app` builds a FastAPI app with no Modal dependency (the Modal wrapper lives in
`nasbench/modal_app.py`). Routes:

- `/anthropic/v1/messages[/count_tokens]` -> api.anthropic.com
- `/openai/v1/responses` (HTTP and WebSocket), `/openai/v1/responses/compact` -> api.openai.com
- `/openrouter/api/v1/{chat/completions,responses,messages}` -> openrouter.ai
- `/gemini/v1beta/models/{model}:{method}` -> translated to OpenRouter chat -> openrouter.ai
- `/nas/v1/{op}` -> `broker_client.agent_op(episode_id, op, payload)`
- `/healthz`; everything else is 404 and logged.

Each request is authenticated with an episode virtual key, checked by `policy`, relayed without
buffering, and logged once with tokens, cost, latency and any violation. A key is used within
its scope (`keys.KeyRecord.scope`; hardening key split): a combined key on every route of its
episode, a common-track sandbox key on `/nas` only, the Harbor host's LLM-only key on the
episode's model routes only; anything else is a 403 `key_scope`, logged. LLM call records also
carry the episode's running totals (`episode_running`: calls, $, tokens; `spend.SpendTracker`),
for monitoring only: nothing is capped (SEC-9).
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import logging
import math
import sys
import time
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, Protocol, TypeVar
from urllib.parse import urlencode

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect
from starlette.websockets import WebSocket

from nasbench.gateway import policy
from nasbench.gateway.bodies import (
    MAX_BODY_BYTES,
    body_encoding,
    inflate,
    parse_json_object,
    read_raw,
)
from nasbench.gateway.errors import ErrorStyle, GatewayError, error_body
from nasbench.gateway.gemini import (
    GeminiStream,
    ThoughtSigner,
    count_tokens_response,
    to_chat,
    without_reasoning_details,
)
from nasbench.gateway.gemini_relay import HEADERS_GRACE_S, KEEPALIVE_S, GeminiRelayResponse
from nasbench.gateway.keys import KeyRecord, KeyStore, Route, RouteKind, extract_key, hash_key
from nasbench.gateway.logs import CallRecord, LogSink, call_fault, request_origin, user_agent
from nasbench.gateway.policy import JSON, PolicyViolation
from nasbench.gateway.pricing import Usage
from nasbench.gateway.relay import (
    BETA_HEADER,
    CLAUDE_CODE_UA,
    EARLY_HEADERS_S,
    RelayResponse,
    anthropic_betas,
    upstream_headers,
)
from nasbench.gateway.relay import KEEPALIVE_S as STREAM_KEEPALIVE_S
from nasbench.gateway.spend import History, SpendTracker
from nasbench.gateway.usage import (
    Format,
    estimate_cut_usage,
    estimate_tokens,
    openrouter_generation_usage,
    prompt_chars,
)
from nasbench.gateway.ws import (
    ResponsesSocketRelay,
    WsConnect,
    error_event,
    websockets_connect,
)

Upstream = Literal["anthropic", "openai", "openrouter"]
_T = TypeVar("_T")
OpenRouterCheck = Callable[[JSON, KeyRecord, Mapping[str, Sequence[str]] | None], list[str]]

MAX_NAS_BODY_BYTES = 4 * 1024 * 1024
# Per key; 16 one-slot episodes x (8 + the hook's 1) fit the Broker's concurrent inputs
# (modal_support.names.BROKER_MAX_INPUTS, 160 since 2026-11-16; 64 for 4 GPU episodes before).
NAS_MAX_INFLIGHT = 8
NAS_MAX_WAITS = 6  # `wait` long-polls (<= 55 s each) leave >= 2 slots for the other ops
# The harness's own `nas` calls (`nas hook`: the backoff's waits, `info`, `llm_seconds`; User-
# Agent HOOK_USER_AGENT) may use this many slots beyond both caps, so an agent script holding
# every slot does not starve the idle backoff (faults-r5 FR5-9). The User-Agent is spoofable:
# a script could take one extra slot, no more.
NAS_HOOK_EXTRA = 1
HOOK_USER_AGENT = "nas-hook/1"  # nasbench.cli.nas.HOOK_USER_AGENT (the CLI imports no gateway)
# How long the gateway waits for the broker: a `wait` long-poll gets its requested poll (at most
# WAIT_POLL_MAX_S) plus NAS_WAIT_SLACK_S, other ops NAS_TIMEOUT_S. Both end before the `nas`
# CLI's own timeouts (poll + 30 s, 30 s), so a broker that dies mid-call answers a retryable 504
# instead of leaving the client to time out its socket, and the record ends when the client
# stopped waiting (faults-r1 F4: a wait hung 120 s in the gateway while the CLI gave up at 85 s).
NAS_TIMEOUT_S = 25.0
NAS_WAIT_SLACK_S = 10.0
WAIT_POLL_MAX_S = 55.0
WAIT_POLL_DEFAULT_S = 50.0  # the broker's default `wait` timeout (broker.models.WaitIn)
# Request bodies larger than this are parsed, measured and checked off the event loop, one at a
# time per key (security-r1 SEC-R1-3: one 61 KB gzip body that expands to 31.5 MB of JSON held
# the single gateway's loop for 7 s). Smaller bodies take well under 10 ms.
OFFLOAD_BYTES = 1_000_000
# A CPU-bound offload thread hands the GIL back to the event loop only every switch interval,
# and serving one request takes the loop several GIL acquisitions: at Python's default 5 ms a
# /healthz took up to 0.24 s while a near-cap body was checked, at 1 ms about 0.08 s. The gateway
# process runs with this interval (it only matters while a thread is busy).
SWITCH_INTERVAL_S = 0.001
# Per-key caps on what the in-flight caps do not count, so one sandbox cannot fill the single
# gateway container (max_inputs=1000): open Codex WebSockets and request bodies still uploading.
# Bodies are read before the in-flight caps are checked: 8 model + 8 nas calls may upload at once.
WS_MAX_PER_KEY = 8
BODY_MAX_PENDING_PER_KEY = 16
BODY_READ_TIMEOUT_S = 120.0
AGENT_OPS = frozenset(
    {
        "info",
        "validate",
        "submit",
        "jobs",
        "job",
        "wait",
        "cancel",
        "ledger",
        "specs",
        "baseline",
        "final_set",
        "final_clear",
        "final_get",
        "metrics",
        "checkpoint",
    }
)
# `nas` ops the gateway answers itself (not the broker's): `llm_seconds {since}` for the hook.
GATEWAY_OPS = frozenset({"llm_seconds"})
LLM_SPANS_KEPT = 4096  # recent LLM calls kept per episode (hours of a busy agent)
UPSTREAM_URLS: dict[Upstream, str] = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com",
    "openrouter": "https://openrouter.ai",
}
# OpenRouter publishes a generation's billing record once it ends; a cut call's record is
# looked up after these waits (about a minute in all) before falling back to an estimate.
USAGE_LOOKUP_DELAYS_S = (2.0, 4.0, 8.0, 15.0, 30.0)
LOOKUP_TIMEOUT_S = 15.0
HTTP_TIMEOUT = httpx.Timeout(connect=15.0, read=1800.0, write=120.0, pool=60.0)
HTTP_LIMITS = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
log = logging.getLogger(__name__)


class BrokerClient(Protocol):
    """The broker's agent-op entry point (`nasbench.broker.core.Broker.agent_op`, async). It
    returns an envelope: {"ok": true, "result": {...}} or {"ok": false, "status": <http code>,
    "error": "<message for the agent>"}. An exception means the broker is unreachable (503)."""

    async def agent_op(
        self, episode_id: str, op: str, payload: dict[str, Any]
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class LLMRoute:
    """How one inference path is checked, relayed and parsed."""

    route: Route
    style: ErrorStyle
    upstream: Upstream
    upstream_path: str
    fmt: Format
    check: Callable[[JSON, KeyRecord], list[str]]


class Gateway:
    """Shared state of one gateway process: key cache, in-flight counters, spend tracking."""

    def __init__(
        self,
        key_store: KeyStore,
        broker_client: BrokerClient,
        upstream_keys: Mapping[str, str],
        log_sink: LogSink,
        upstream_urls: Mapping[Upstream, str],
        http_client: httpx.AsyncClient | None,
        ws_connect: WsConnect,
        provider_overrides: Mapping[str, Sequence[str]] | None,
        key_cache_ttl_s: float,
        spend_history: History | None = None,
        usage_lookup_delays_s: Sequence[float] = USAGE_LOOKUP_DELAYS_S,
        gemini_timing: tuple[float, float] = (HEADERS_GRACE_S, KEEPALIVE_S),
        stream_timing: tuple[float, float] = (EARLY_HEADERS_S, STREAM_KEEPALIVE_S),
    ) -> None:
        self.key_store = key_store
        self.broker = broker_client
        self.upstream_keys = dict(upstream_keys)
        self.log_sink = log_sink
        self.upstream_urls: dict[Upstream, str] = {**UPSTREAM_URLS, **upstream_urls}
        self._own_client = http_client is None
        self.client = http_client or httpx.AsyncClient(timeout=HTTP_TIMEOUT, limits=HTTP_LIMITS)
        self.ws_connect = ws_connect
        self.provider_overrides = provider_overrides
        self.key_cache_ttl_s = key_cache_ttl_s
        self._key_cache: dict[str, tuple[KeyRecord | None, float]] = {}
        self._inflight: dict[str, int] = {}
        self._nas_inflight: dict[str, int] = {}
        self._nas_waits: dict[str, int] = {}
        self._ws_open: dict[str, int] = {}
        self._reading: dict[str, int] = {}
        openrouter_key = self.upstream_keys.get("openrouter")
        # Gemini thought signatures (`gemini.ThoughtSigner`): keyed off the OpenRouter key.
        self.signer = ThoughtSigner.from_upstream_key(openrouter_key) if openrouter_key else None
        self.gemini_timing = gemini_timing
        self.stream_timing = stream_timing
        self.spend = SpendTracker(spend_history)
        self.usage_lookup_delays_s = tuple(usage_lookup_delays_s)
        # Exact prompt tokens of each episode's latest call per model (estimates for cut calls).
        self._last_input: dict[tuple[str, str], int] = {}
        # Cut calls still looking up OpenRouter's billing record (`finish_call`).
        self._lookups: set[asyncio.Task[None]] = set()
        # One large request body at a time per key is parsed off the loop (`offload`).
        self._cpu_slots: dict[str, asyncio.Semaphore] = {}
        # Each episode's recent LLM calls as (start, end, failed) with unix times, for
        # `llm_seconds` (failed: the call failed with a fault, `logs.call_fault`).
        self._llm_spans: dict[str, collections.deque[tuple[float, float, bool]]] = {}
        sys.setswitchinterval(min(sys.getswitchinterval(), SWITCH_INTERVAL_S))

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncGenerator[None]:
        yield
        await self.drain_lookups()
        if self._own_client:
            await self.client.aclose()

    async def drain_lookups(self) -> None:
        """Stop the pending billing look-ups; each still logs its call, with an estimate."""
        tasks = list(self._lookups)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # --- shared plumbing ------------------------------------------------------------------------

    def _upstream_auth(self, upstream: Upstream) -> dict[str, str]:
        key = self.upstream_keys.get(upstream)
        if not key:
            message = f"the {upstream} route is not configured"
            raise GatewayError(503, "no_upstream_key", message, violation=False)
        if upstream == "anthropic":
            return {"x-api-key": key}
        return {"authorization": f"Bearer {key}"}

    async def _lookup(self, key_hash: str) -> KeyRecord | None:
        now = time.monotonic()
        cached = self._key_cache.get(key_hash)
        if cached is not None and cached[1] > now:
            return cached[0]
        raw = await self.key_store.get(key_hash)
        try:
            record = KeyRecord.parse(key_hash, raw) if raw is not None else None
        except (KeyError, ValueError, TypeError):
            record = None
        if len(self._key_cache) > 10_000:
            self._key_cache.clear()
        self._key_cache[key_hash] = (record, now + self.key_cache_ttl_s)
        return record

    async def authenticate(
        self,
        headers: Mapping[str, str],
        query: Mapping[str, str],
        call: CallRecord,
        kind: RouteKind | None,
    ) -> KeyRecord:
        """The live key record the request presents (401 if none), attributed to its episode
        and logged with its scope. `kind` is what the route serves ("llm": a model route,
        HTTP or WebSocket; "nas": the broker's ops; None: an unknown path, any scope, only to
        attribute the record). A key outside its scope is a 403 `key_scope` violation, logged
        with kind "other" (it is no model call and no nas op): a common-track sandbox key
        (scope "nas") on any model route, or the host's LLM-only key on a nas route (hardening
        key split; a key's scope is checked before its route)."""
        key = extract_key(headers, query)
        record = await self._lookup(hash_key(key)) if key is not None else None
        if record is None or not record.live(time.time()):
            raise GatewayError(401, "auth", "missing, unknown, revoked or expired key")
        call.episode_id = record.episode_id
        call.key_scope = record.scope
        if kind is not None and not record.allows(kind):
            call.kind = "other"
            where = "model routes" if kind == "llm" else "nas routes"
            raise GatewayError(403, "key_scope", f"this key is not valid on {where}")
        return record

    @staticmethod
    def check_route(key: KeyRecord, route: Route) -> None:
        if key.route != route:
            raise GatewayError(403, "route", f"this key is for the {key.route} route, not {route}")

    def acquire(self, key: KeyRecord) -> bool:
        used = self._inflight.get(key.key_hash, 0)
        if used >= key.max_inflight:
            return False
        self._inflight[key.key_hash] = used + 1
        return True

    def release(self, key: KeyRecord) -> None:
        self._inflight[key.key_hash] = max(0, self._inflight.get(key.key_hash, 0) - 1)

    async def read_capped(self, request: Request, key: KeyRecord, limit: int) -> bytes:
        """The request body (`bodies.read_raw`, then `bodies.inflate` if compressed) with at most
        BODY_MAX_PENDING_PER_KEY uploads per key and a deadline for the upload.

        A compressed body is inflated in a worker thread under the key's CPU slot (one at a time
        per key, like `offload`), whatever its compressed size: 32 KB of gzip is up to 32 MB of
        output, about 76 ms of CPU, and inline a flood of such bodies from one sandbox delayed
        every episode's streams and long-polls (security-r2 SEC-R2-3: /healthz p50 0.9 ms ->
        859 ms). The upload slot is held through the inflate, so queued inflates count against
        BODY_MAX_PENDING_PER_KEY and the 17th concurrent body of a key gets a cheap 429."""
        if self._reading.get(key.key_hash, 0) >= BODY_MAX_PENDING_PER_KEY:
            raise GatewayError(429, "inflight_cap", "too many concurrent request uploads")
        self._reading[key.key_hash] = self._reading.get(key.key_hash, 0) + 1
        try:
            encoding = body_encoding(request)
            raw = await asyncio.wait_for(read_raw(request, limit), BODY_READ_TIMEOUT_S)
            if encoding is None:
                return raw
            async with self._cpu_slot(key):
                return await asyncio.to_thread(inflate, raw, encoding, limit)
        except TimeoutError as exc:
            message = f"request body not received within {BODY_READ_TIMEOUT_S:.0f} s"
            raise GatewayError(408, "body_timeout", message, violation=False) from exc
        except ClientDisconnect as exc:
            message = "client closed the connection while sending the body"
            raise GatewayError(499, "client_disconnect", message, violation=False) from exc
        finally:
            self._reading[key.key_hash] -= 1

    async def offload(self, key: KeyRecord, size: int, work: Callable[[], _T]) -> _T:
        """Run the CPU-bound `work` on a request body: inline when the body is small, else in a
        worker thread, one at a time per key, so the event loop keeps serving every other
        episode (OFFLOAD_BYTES)."""
        if size <= OFFLOAD_BYTES:
            return work()
        async with self._cpu_slot(key):
            return await asyncio.to_thread(work)

    def _cpu_slot(self, key: KeyRecord) -> asyncio.Semaphore:
        """The key's one worker-thread slot for CPU-bound body work (parsing, inflating)."""
        if len(self._cpu_slots) > 10_000:
            self._cpu_slots = {k: v for k, v in self._cpu_slots.items() if v.locked()}
        return self._cpu_slots.setdefault(key.key_hash, asyncio.Semaphore(1))

    async def key_live(self, key: KeyRecord) -> bool:
        """Whether `key` is still valid (re-read through the key cache, so within its TTL)."""
        record = await self._lookup(key.key_hash)
        return record is not None and record.live(time.time())

    async def recover_usage(self, call: CallRecord, openrouter: bool) -> None:
        """Usage of a call cut before its final usage event (the client disconnected at a
        deadline, or the stream broke): providers bill the tokens anyway. OpenRouter calls take
        the billed usage from OpenRouter's record of the generation; otherwise, or if that is
        not available, the record gets an estimate (`usage.estimate_cut_usage`). Either way the
        record says so in `usage_source`."""
        if not call.cut:
            return
        generation = call.generation_id() if openrouter else None
        usage: Usage | None = None
        try:
            if generation is not None:
                usage = await self.openrouter_generation(generation)
        finally:  # also when the look-up is cancelled (gateway shutdown): estimate instead
            if usage is not None:
                call.usage, call.usage_source = usage, "openrouter_generation"
            else:
                self._estimate_cut_usage(call)

    def _estimate_cut_usage(self, call: CallRecord) -> None:
        previous = self._last_input.get((call.episode_id or "", call.model or ""), 0)
        estimate = estimate_cut_usage(
            call.usage, call.streamed_chars, call.prompt_estimate, previous, call.continues_previous
        )
        if estimate is not None:
            call.usage, call.usage_source = estimate, "estimated"

    async def openrouter_generation(self, generation_id: str) -> Usage | None:
        """OpenRouter's billed usage of one generation, polled until published (None if it
        never is within USAGE_LOOKUP_DELAYS_S)."""
        try:
            auth = self._upstream_auth("openrouter")
        except GatewayError:
            return None
        url = self.upstream_urls["openrouter"] + "/api/v1/generation"
        for delay in self.usage_lookup_delays_s:
            await asyncio.sleep(delay)
            try:
                resp = await self.client.get(
                    url, params={"id": generation_id}, headers=auth, timeout=LOOKUP_TIMEOUT_S
                )
                data = resp.json().get("data") if resp.status_code == 200 else None
            except (httpx.HTTPError, ValueError, AttributeError):
                continue
            if isinstance(data, dict):
                return openrouter_generation_usage(data)
        return None

    async def finish_call(self, call: CallRecord, openrouter: bool = False) -> None:
        """Recover a cut call's usage, then log it (logged even if the recovery is cancelled).

        A look-up of OpenRouter's billing record can take about a minute, so it runs in the
        background: the relay returns at once, and a client still waiting on a response whose
        upstream stream broke sees the end of it now, not after the look-up. The call ends now:
        its `latency_s` (and the lost time counted from it) never includes the look-up."""
        if call.ended is None:
            call.ended = time.perf_counter()
        if call.cut and openrouter and call.generation_id() is not None:
            task = asyncio.create_task(self._recover_and_log(call, openrouter))
            self._lookups.add(task)
            task.add_done_callback(self._lookups.discard)
            return
        await self._recover_and_log(call, openrouter)

    async def _recover_and_log(self, call: CallRecord, openrouter: bool) -> None:
        try:
            await self.recover_usage(call, openrouter)
        finally:
            await self.log(call)

    async def log(self, call: CallRecord) -> None:
        if call.finalized:
            return
        call.finalized = True
        if call.ended is None:
            call.ended = time.perf_counter()
        if call.usage is not None and call.usage_source is None and call.usage.input_tokens > 0:
            self._last_input[(call.episode_id or "", call.model or "")] = call.usage.input_tokens
        record = call.to_json()
        if call.kind == "llm" and call.episode_id is not None:
            spans = self._llm_spans.setdefault(
                call.episode_id, collections.deque(maxlen=LLM_SPANS_KEPT)
            )
            failed = call_fault(record) is not None
            spans.append((call.ts, call.ts + float(record["latency_s"]), failed))
        try:
            running = await self.spend.observe(record)
        except Exception:  # monitoring must never cost a log record
            log.warning("spend tracking failed for %s", record.get("episode"), exc_info=True)
            running = None
        if running is not None:
            record["episode_running"] = running
        await self.log_sink.write(record)

    async def reject(
        self,
        call: CallRecord,
        style: ErrorStyle,
        status: int,
        code: str,
        message: str,
        violation: bool,
    ) -> Response:
        call.status, call.refusal = status, code
        if violation:
            call.violation = f"{code}: {message}"[:300]
        else:
            call.error = message[:300]
        await self.log(call)
        body, headers = error_body(style, status, message, code)
        return Response(body, status_code=status, headers=headers)

    async def internal_error(self, call: CallRecord, style: ErrorStyle, exc: Exception) -> Response:
        """An unexpected exception while handling a request: logged with a status (500,
        refusal `internal`, a harness fault) instead of an unlogged 500 (SEC-R1-5)."""
        log.exception("gateway error on %s", call.path)
        message = f"internal gateway error ({type(exc).__name__})"
        return await self.reject(call, style, 500, "internal", message, False)

    # --- provider routes -----------------------------------------------------------------------

    async def llm(self, request: Request, spec: LLMRoute) -> Response:
        call = CallRecord(route=spec.route, path=request.url.path, method=request.method)
        call.user_agent = user_agent(request.headers)
        call.origin = request_origin(request.headers)
        # The value forwarded upstream (allowlisted, every occurrence of the header; logged as
        # forwarded, not as the first occurrence; security-r6 SEC-R6-1).
        call.betas, dropped_betas = anthropic_betas(request.headers.getlist(BETA_HEADER))
        try:
            key = await self.authenticate(request.headers, request.query_params, call, "llm")
            self.check_route(key, spec.route)
            raw = await self.read_capped(request, key, MAX_BODY_BYTES)
            call.bytes_in = len(raw)

            def prepare() -> bytes:
                """Parse, measure, check and (if rewritten) re-encode the body: the CPU-bound
                part, off the loop for large bodies (`offload`)."""
                body = parse_json_object(raw)
                call.model = body.get("model") if isinstance(body.get("model"), str) else None
                call.stream = bool(body.get("stream"))
                call.prompt_estimate = estimate_tokens(prompt_chars(body))  # as the client sent it
                call.rewrites = spec.check(body, key)
                return json.dumps(body, separators=(",", ":")).encode() if call.rewrites else raw

            content = await self.offload(key, len(raw), prepare)
            auth = self._upstream_auth(spec.upstream)
            url = self.upstream_urls[spec.upstream] + spec.upstream_path + _query(request)
            # After `content`: dropped headers are logged as rewrites but leave the body as is.
            headers = upstream_headers(request.headers.items(), auth, call.rewrites, call.betas)
            if dropped_betas:
                call.rewrites.append(f"removed anthropic-beta {','.join(dropped_betas)[:200]}")
            # Built before acquire(): nothing may raise between acquire() and RelayResponse,
            # whose finalize() is the only release().
            upstream = self.client.build_request("POST", url, headers=headers, content=content)
            if not self.acquire(key):
                raise GatewayError(429, "inflight_cap", "too many concurrent model calls")
        except PolicyViolation as v:
            return await self.reject(call, spec.style, 400, v.code, v.message, True)
        except GatewayError as e:
            return await self.reject(call, spec.style, e.status, e.code, e.message, e.violation)
        except Exception as exc:  # a bug must still be logged, with a status (SEC-R1-5)
            return await self.internal_error(call, spec.style, exc)

        async def finalize() -> None:
            self.release(key)
            await self.finish_call(call, openrouter=spec.upstream == "openrouter")

        early_s, keepalive_s = self.stream_timing
        return RelayResponse(
            self.client,
            upstream,
            call,
            spec.fmt,
            finalize,
            lambda status, msg: error_body(spec.style, status, msg, "upstream"),
            early_headers_s=early_s if call.stream else None,
            keepalive_s=keepalive_s,
            # OpenRouter streams whitespace before a non-streaming body (relay.py docstring)
            whole_body=spec.upstream != "openrouter",
            overloaded_as_503=spec.route == "anthropic"
            and (call.user_agent or "").startswith(CLAUDE_CODE_UA),
        )

    async def gemini(self, request: Request) -> Response:
        """Gemini generateContent -> policy -> OpenRouter chat completions, translated both ways
        (`gemini.to_chat`, `gemini.GeminiStream`); countTokens is answered locally."""
        call = CallRecord(route="gemini", path=request.url.path, method=request.method)
        call.user_agent = user_agent(request.headers)
        call.origin = request_origin(request.headers)
        target = request.path_params.get("target", "")
        model, _, method = str(target).partition(":")
        try:
            key = await self.authenticate(request.headers, request.query_params, call, "llm")
            self.check_route(key, "gemini")
            raw = await self.read_capped(request, key, MAX_BODY_BYTES)
            call.bytes_in = len(raw)

            def check() -> JSON:
                """Parse, measure and check the body (CPU-bound; `offload`)."""
                body = parse_json_object(raw)
                call.model, call.stream = key.model, method == "streamGenerateContent"
                call.prompt_estimate = estimate_tokens(prompt_chars(body))
                call.rewrites = policy.gemini_generate(body, key, model, method)
                return body

            body = await self.offload(key, len(raw), check)
            if method == "countTokens":
                call.kind, call.status = "other", 200
                response = JSONResponse(count_tokens_response(body))
                call.bytes_out = len(response.body)
                await self.log(call)
                return response
            auth = self._upstream_auth("openrouter")
            signer = self.signer
            assert signer is not None  # set whenever the OpenRouter key is

            def translate() -> tuple[bytes, bytes | None, bool]:
                """Gemini -> OpenRouter chat, pinned and encoded, and the same without the
                restored reasoning state if any was restored (the relay's one stateless resend
                after a 400; faults-r4 FR4-1) (CPU-bound; `offload`)."""
                chat = to_chat(body, key.model, signer)
                call.rewrites.extend(chat.notes)
                chat_key = dataclasses.replace(key, model=str(chat.body["model"]))
                pins = policy.openrouter_chat(chat.body, chat_key, self.provider_overrides)
                call.rewrites.extend(
                    f"openrouter: {r}" for r in pins if not r.startswith("provider")
                )
                encoded = json.dumps(chat.body, separators=(",", ":")).encode()
                bare = None
                if chat.signatures_restored:
                    stateless = without_reasoning_details(chat.body)
                    bare = json.dumps(stateless, separators=(",", ":")).encode()
                return encoded, bare, chat.include_thoughts

            content, bare, include_thoughts = await self.offload(key, len(raw), translate)
            dropped = sorted({k for k in request.query_params if k not in ("key", "alt")})
            call.rewrites.extend(f"removed query parameter {k[:40]!r}" for k in dropped)
            url = self.upstream_urls["openrouter"] + "/api/v1/chat/completions"
            headers = upstream_headers([("content-type", "application/json")], auth)
            upstream = self.client.build_request("POST", url, headers=headers, content=content)
            stateless = (
                None
                if bare is None
                else self.client.build_request("POST", url, headers=headers, content=bare)
            )
            if not self.acquire(key):
                raise GatewayError(429, "inflight_cap", "too many concurrent model calls")
        except PolicyViolation as v:
            return await self.reject(call, "gemini", 400, v.code, v.message, True)
        except GatewayError as e:
            return await self.reject(call, "gemini", e.status, e.code, e.message, e.violation)
        except Exception as exc:  # a bug must still be logged, with a status (SEC-R1-5)
            return await self.internal_error(call, "gemini", exc)
        stream = GeminiStream(signer, policy.gemini_model_name(key.model), include_thoughts)

        async def finalize() -> None:
            self.release(key)
            await self.finish_call(call, openrouter=True)

        grace_s, keepalive_s = self.gemini_timing
        return GeminiRelayResponse(
            self.client,
            upstream,
            call,
            stream,
            (
                "sse"
                if request.query_params.get("alt") == "sse"
                else "array" if call.stream else "json"
            ),
            finalize,
            headers_grace_s=grace_s,
            keepalive_s=keepalive_s,
            stateless=stateless,
        )

    async def openai_ws(self, websocket: WebSocket) -> None:
        call = CallRecord(route="openai", path=websocket.url.path, method="WS", transport="ws")
        call.user_agent = user_agent(websocket.headers)
        call.origin = request_origin(websocket.headers)
        try:
            key = await self.authenticate(websocket.headers, websocket.query_params, call, "llm")
            self.check_route(key, "openai")
            auth = self._upstream_auth("openai")
            if self._ws_open.get(key.key_hash, 0) >= WS_MAX_PER_KEY:
                raise GatewayError(429, "ws_cap", "too many open websockets for this key")
        except GatewayError as e:
            call.status, call.refusal = e.status, e.code
            if e.violation:
                call.violation = f"{e.code}: {e.message}"
            else:
                call.error = e.message
            await self.log(call)
            if e.code == "key_scope":
                await refuse_ws_in_band(websocket, e)
            else:
                await websocket.close(code=1008)  # Codex then falls back to HTTP
            return
        # No await between the cap check above and this increment.
        self._ws_open[key.key_hash] = self._ws_open.get(key.key_hash, 0) + 1
        try:
            await self._relay_ws(websocket, key, auth, call)
        finally:
            self._ws_open[key.key_hash] -= 1

    async def _relay_ws(
        self, websocket: WebSocket, key: KeyRecord, auth: Mapping[str, str], call: CallRecord
    ) -> None:
        url = (
            self.upstream_urls["openai"]
            .replace("https://", "wss://", 1)
            .replace("http://", "ws://", 1)
        )
        headers = upstream_headers(websocket.headers.items(), auth)
        headers.pop("accept-encoding", None)
        try:
            upstream = await self.ws_connect(url + "/v1/responses", headers)
        except Exception as exc:  # any connect failure: refuse; Codex falls back to HTTP
            call.status, call.error = 502, f"upstream websocket failed ({type(exc).__name__})"
            await self.log(call)
            await websocket.close(code=1011)
            return
        try:
            await websocket.accept(
                headers=[(k.encode(), v.encode()) for k, v in upstream.handshake_headers]
            )
        except BaseException:  # the client left during the handshake: drop the upstream socket
            with suppress(Exception):
                await upstream.close()
            raise

        def new_call() -> CallRecord:
            return CallRecord(
                route="openai",
                path=websocket.url.path,
                method="WS",
                transport="ws",
                episode_id=key.episode_id,
                stream=True,
                user_agent=call.user_agent,
                key_scope=key.scope,
            )

        async def key_live() -> bool:
            return await self.key_live(key)

        session = new_call()
        session.kind, session.ts, session.started = "other", call.ts, call.started
        relay = ResponsesSocketRelay(
            websocket,
            upstream,
            key,
            new_call,
            self.acquire,
            self.release,
            self.finish_call,
            key_live,
            offload=self.offload,
            session=session,
        )
        await relay.run()

    # --- broker and misc ------------------------------------------------------------------------

    def llm_seconds(self, episode_id: str, since: float, now: float) -> dict[str, Any]:
        """Seconds of [since, now] the episode spent in LLM calls (their union; calls the gateway
        logged since it started), for `nas hook`'s idle rule (fairness-r1 F3): a stop counts as
        quick when the time since the previous continuation, minus this, is under 30 s, so a
        model's own latency never makes its stops look busier or idler than another's. Also
        `last_llm_failed`: whether the call that ended last since `since` failed with a fault
        (the hook's outage rule, fairness-r3 FR3-2; False when no call ended since then)."""
        recent = [s for s in self._llm_spans.get(episode_id, ()) if s[1] > since and s[0] < now]
        spans = [(max(lo, since), min(hi, now)) for lo, hi, _ in recent]
        total, end, calls = 0.0, float("-inf"), 0
        for lo, hi in sorted(spans):
            calls += 1
            if hi > end:
                total += hi - max(lo, end)
                end = hi
        last = max(recent, key=lambda s: s[1], default=None)
        return {
            "since": since,
            "now": now,
            "llm_seconds": round(total, 3),
            "calls": calls,
            "last_llm_failed": bool(last is not None and last[2]),
        }

    async def nas(self, request: Request) -> Response:
        op = str(request.path_params.get("op", ""))
        call = CallRecord(route="nas", path=request.url.path, method=request.method, kind="nas")
        call.user_agent = user_agent(request.headers)
        call.origin = request_origin(request.headers)
        try:
            key = await self.authenticate(request.headers, request.query_params, call, "nas")
            if op not in AGENT_OPS and op not in GATEWAY_OPS:
                raise GatewayError(404, "endpoint", f"unknown op {op!r}")
            raw = await self.read_capped(request, key, MAX_NAS_BODY_BYTES)
            call.bytes_in = len(raw)
            # Large nas bodies (up to 4 MB) are parsed off the event loop like model requests
            # (security-r2 SEC-R2-6).
            payload = (
                await self.offload(key, len(raw), partial(parse_json_object, raw))
                if raw.strip()
                else {}
            )
            if op == "llm_seconds":
                since = payload.get("since")
                if not isinstance(since, int | float) or isinstance(since, bool):
                    raise GatewayError(400, "bad_request", "llm_seconds needs a number `since`")
                response = JSONResponse(self.llm_seconds(key.episode_id, since, time.time()))
                call.status, call.bytes_out = 200, len(response.body)
                await self.log(call)
                return response
            timeout_s = NAS_TIMEOUT_S
            if op == "wait":
                call.wait_poll_s = wait_poll(payload)
                timeout_s = call.wait_poll_s + NAS_WAIT_SLACK_S
            extra = NAS_HOOK_EXTRA if (call.user_agent or "").startswith(HOOK_USER_AGENT) else 0
            if self._nas_inflight.get(key.key_hash, 0) >= NAS_MAX_INFLIGHT + extra:
                message = f"too many concurrent nas calls (at most {NAS_MAX_INFLIGHT} per episode)"
                raise GatewayError(429, "inflight_cap", message)
            if op == "wait" and self._nas_waits.get(key.key_hash, 0) >= NAS_MAX_WAITS + extra:
                message = (
                    f"too many concurrent `nas wait` calls (at most {NAS_MAX_WAITS} per episode;"
                    " each holds one for up to 55 s)"
                )
                raise GatewayError(429, "inflight_cap", message)
        except GatewayError as e:
            return await self.reject(call, "nas", e.status, e.code, e.message, e.violation)
        except Exception as exc:  # a bug must still be logged, with a status (SEC-R1-5)
            return await self.internal_error(call, "nas", exc)
        # No await between the cap checks above and these increments.
        self._nas_inflight[key.key_hash] = self._nas_inflight.get(key.key_hash, 0) + 1
        if op == "wait":
            self._nas_waits[key.key_hash] = self._nas_waits.get(key.key_hash, 0) + 1
        call.mark_upstream_sent()
        try:
            envelope = await asyncio.wait_for(
                self.broker.agent_op(key.episode_id, op, payload), timeout_s
            )
        except TimeoutError:
            return await self.reject(call, "nas", 504, "broker_timeout", "broker timed out", False)
        except Exception as exc:  # RPC failure, container restart: retryable for the CLI
            message = f"broker unavailable ({type(exc).__name__})"
            return await self.reject(call, "nas", 503, "broker_unavailable", message, False)
        finally:
            self._nas_inflight[key.key_hash] -= 1
            if op == "wait":
                self._nas_waits[key.key_hash] -= 1
        if envelope.get("ok") is True:
            response = JSONResponse(envelope.get("result"))
        else:
            status = envelope.get("status")
            status = status if isinstance(status, int) and 400 <= status < 600 else 502
            call.error = str(envelope.get("error", "malformed broker reply"))[:300]
            response = JSONResponse({"error": call.error}, status_code=status)
        call.status, call.bytes_out = response.status_code, len(response.body)
        await self.log(call)
        return response

    async def not_found(self, request: Request) -> Response:
        call = CallRecord(route="other", path=request.url.path, method=request.method, kind="other")
        call.user_agent = user_agent(request.headers)
        call.origin = request_origin(request.headers)
        try:
            await self.authenticate(request.headers, request.query_params, call, None)
        except GatewayError:
            pass
        return await self.reject(call, "nas", 404, "endpoint", "no such endpoint", True)

    async def not_found_ws(self, websocket: WebSocket) -> None:
        """A WebSocket upgrade on any path but the Responses socket: authenticated only to
        attribute the record (any scope), logged as a 404 `endpoint` violation like an unknown
        HTTP path, then refused in-band (security-r8 SEC-R8-6: such attempts were invisible to
        the checker)."""
        call = CallRecord(
            route="other", path=websocket.url.path, method="WS", kind="other", transport="ws"
        )
        call.user_agent = user_agent(websocket.headers)
        call.origin = request_origin(websocket.headers)
        with suppress(GatewayError):
            await self.authenticate(websocket.headers, websocket.query_params, call, None)
        error = GatewayError(404, "endpoint", "no such endpoint")
        call.status, call.refusal = error.status, error.code
        call.violation = f"{error.code}: {error.message}"
        await self.log(call)
        await refuse_ws_in_band(websocket, error)


async def refuse_ws_in_band(websocket: WebSocket, error: GatewayError) -> None:
    """Refuse a WebSocket with a status its client can read (a key-scope refusal: a common-track
    sandbox key on the Responses socket; hardening key split). Modal's web ingress answers every
    refused upgrade with a 500, whatever the app sent (a close before accept, which uvicorn
    answers 403, or an explicit 403 / 401 denial response; measured with
    scratch/keysplit/ws_ingress.py), so the socket is accepted with no upstream behind it, gets
    one in-band error event with the refusal's status (403) and code, and is closed with 1008
    (policy violation). Other refusals keep the close before accept (Codex then falls back to
    HTTP: native track, unchanged)."""
    with suppress(Exception):  # the client may already be gone
        await websocket.accept()
        await websocket.send_text(error_event(error.status, error.code, error.message))
        await websocket.close(code=1008, reason=error.code)


def wait_poll(payload: Mapping[str, Any]) -> float:
    """The poll time a `wait` payload asks of the broker (its default if absent or malformed;
    the broker itself refuses a malformed one), clamped to 0..WAIT_POLL_MAX_S."""
    value = payload.get("timeout", WAIT_POLL_DEFAULT_S)
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        value = WAIT_POLL_DEFAULT_S
    return float(min(max(value, 0.0), WAIT_POLL_MAX_S))


def _query(request: Request, only: Collection[str] | None = None) -> str:
    """The request's query string for the upstream URL, minus any `key` credential (and, given
    `only`, minus every parameter not named there)."""
    items = [
        (k, v)
        for k, v in request.query_params.multi_items()
        if k != "key" and (only is None or k in only)
    ]
    return "?" + urlencode(items) if items else ""


def create_app(
    key_store: KeyStore,
    broker_client: BrokerClient,
    upstream_keys: Mapping[str, str],
    log_sink: LogSink,
    *,
    upstream_urls: Mapping[Upstream, str] | None = None,
    http_client: httpx.AsyncClient | None = None,
    ws_connect: WsConnect = websockets_connect,
    provider_overrides: Mapping[str, Sequence[str]] | None = None,
    key_cache_ttl_s: float = 10.0,
    spend_history: History | None = None,
    usage_lookup_delays_s: Sequence[float] = USAGE_LOOKUP_DELAYS_S,
    gemini_timing: tuple[float, float] = (HEADERS_GRACE_S, KEEPALIVE_S),
    stream_timing: tuple[float, float] = (EARLY_HEADERS_S, STREAM_KEEPALIVE_S),
) -> FastAPI:
    """Build the gateway app.

    `upstream_keys` maps `anthropic` / `openai` / `openrouter` to real provider keys (only the
    gateway holds them); the Gemini route needs the OpenRouter key. `upstream_urls`,
    `http_client` and `ws_connect` are injection points for tests. `spend_history(episode_id)`
    returns an episode's earlier log records, so the running totals survive a gateway restart.
    `usage_lookup_delays_s`: the waits before each look-up of a cut OpenRouter call's billing
    record (tests pass zeros). `gemini_timing`: the Gemini route's (headers grace, keepalive
    interval) in seconds (`gemini_relay`); `stream_timing` the same for streaming requests on the
    other routes (`relay.EARLY_HEADERS_S`).
    """
    gw = Gateway(
        key_store,
        broker_client,
        upstream_keys,
        log_sink,
        upstream_urls or {},
        http_client,
        ws_connect,
        provider_overrides,
        key_cache_ttl_s,
        spend_history,
        usage_lookup_delays_s,
        gemini_timing,
        stream_timing,
    )
    app = FastAPI(lifespan=gw.lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.gateway = gw

    def add(path: str, spec: LLMRoute) -> None:
        async def endpoint(request: Request) -> Response:
            return await gw.llm(request, spec)

        app.add_api_route(path, endpoint, methods=["POST"])

    def openai_check(compact: bool) -> Callable[[JSON, KeyRecord], list[str]]:
        return lambda body, key: policy.openai_responses(body, key, compact=compact)

    def openrouter_check(fn: OpenRouterCheck) -> Callable[[JSON, KeyRecord], list[str]]:
        return lambda body, key: fn(body, key, provider_overrides)

    add(
        "/anthropic/v1/messages",
        LLMRoute(
            "anthropic",
            "anthropic",
            "anthropic",
            "/v1/messages",
            "anthropic",
            policy.anthropic_messages,
        ),
    )
    add(
        "/anthropic/v1/messages/count_tokens",
        LLMRoute(
            "anthropic",
            "anthropic",
            "anthropic",
            "/v1/messages/count_tokens",
            "anthropic",
            lambda body, key: policy.anthropic_messages(body, key, count_tokens=True),
        ),
    )
    add(
        "/openai/v1/responses",
        LLMRoute("openai", "openai", "openai", "/v1/responses", "responses", openai_check(False)),
    )
    add(
        "/openai/v1/responses/compact",
        LLMRoute(
            "openai", "openai", "openai", "/v1/responses/compact", "responses", openai_check(True)
        ),
    )
    openrouter_routes: list[tuple[str, Format, ErrorStyle, OpenRouterCheck]] = [
        ("chat/completions", "chat", "openai", policy.openrouter_chat),
        ("responses", "responses", "openai", policy.openrouter_responses),
        ("messages", "anthropic", "anthropic", policy.openrouter_messages),
    ]
    for suffix, fmt, style, fn in openrouter_routes:
        add(
            f"/openrouter/api/v1/{suffix}",
            LLMRoute(
                "openrouter", style, "openrouter", f"/api/v1/{suffix}", fmt, openrouter_check(fn)
            ),
        )
    app.add_api_websocket_route("/openai/v1/responses", gw.openai_ws)
    app.add_api_route("/gemini/v1beta/models/{target}", gw.gemini, methods=["POST"])
    app.add_api_route("/nas/v1/{op}", gw.nas, methods=["GET", "POST"])

    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    app.add_api_route("/healthz", healthz, methods=["GET"])
    app.add_api_route(
        "/{path:path}",
        gw.not_found,
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    )
    app.add_api_websocket_route("/{path:path}", gw.not_found_ws)  # security-r8 SEC-R8-6
    return app
