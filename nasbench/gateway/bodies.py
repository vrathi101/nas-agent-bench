"""Reading and parsing request bodies: size caps, decompression and strict JSON."""

from __future__ import annotations

import json
import math
import zlib
from typing import Any

from fastapi import Request

from nasbench.gateway.errors import GatewayError
from nasbench.gateway.policy import JSON


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _finite_float(text: str) -> float:
    """Numbers like 1e999 parse to inf, which `json.dumps` would send upstream as `Infinity`
    (invalid JSON) after a policy rewrite (security-r1 SEC-R1-5)."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"number {text[:40]} is out of range")
    return value


# An upper bound on the JSON values in a body, counted on the raw bytes before parsing: every
# value after the first is preceded by `,` or opens with `{` / `[` (or follows one), so
# `count(,) + count({) + count([)` is never lower than the number of values (commas inside
# strings only raise it). Parsing, the prompt-size walk and the policy walk cost about 0.65 us
# per value: security-r1 SEC-R1-3 measured 6.8 s of CPU for one 61 KB gzip body that expands to
# 31.5 MB of `{"a":{}}` (10.5M values) on the single gateway event loop. Real bodies stay far
# below the cap: about 80K for the largest measured one (1.9 MB); a 4 MB body of a 1M-token
# window made only of CSV-like text would count about 500K, hence 1M (about 0.65 s of CPU, run
# off the event loop for large bodies, `app.OFFLOAD_BYTES`).
MAX_JSON_NODES = 1_000_000


def json_nodes_bound(raw: bytes) -> int:
    """`MAX_JSON_NODES`'s upper bound on the values in `raw` (about 20 ms for 31.5 MB)."""
    return raw.count(b",") + raw.count(b"{") + raw.count(b"[")


def parse_json_object(raw: bytes) -> JSON:
    """Strict JSON parse: UTF-8, no duplicate keys (parser differentials), no NaN or out-of-range
    numbers, an object, at most MAX_JSON_NODES values (413 `json_size`) and no nesting deep
    enough to exhaust the parser's recursion limit (400 `bad_json`, logged like any refusal
    instead of an unlogged 500)."""
    if (nodes := json_nodes_bound(raw)) > MAX_JSON_NODES:
        message = f"request body has too many JSON values (over {MAX_JSON_NODES:,}; {nodes:,})"
        raise GatewayError(413, "json_size", message, False)
    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise GatewayError(400, "bad_json", "invalid JSON body (nested too deeply)", False) from exc
    except ValueError as exc:  # includes UnicodeDecodeError and JSONDecodeError
        raise GatewayError(400, "bad_json", f"invalid JSON body ({exc})"[:200], False) from exc
    if not isinstance(obj, dict):
        raise GatewayError(400, "bad_json", "the body must be a JSON object", False)
    return obj


# Request body caps (the same for HTTP bodies and WebSocket messages; security-r2 SEC-R2-3).
MAX_BODY_BYTES = 32 * 1024 * 1024
ENCODINGS = frozenset({"gzip", "deflate"})


def body_encoding(request: Request) -> str | None:
    """The request's content-encoding: None for identity, else gzip / deflate (415 otherwise),
    checked before the body is read."""
    encoding = request.headers.get("content-encoding", "identity").strip().lower()
    if encoding in ("", "identity"):
        return None
    if encoding not in ENCODINGS:
        raise GatewayError(415, "encoding", f"content-encoding {encoding!r} is not supported")
    return encoding


async def read_raw(request: Request, limit: int) -> bytes:
    """The request body as sent (still compressed), refusing anything over `limit` bytes by its
    declared or streamed size."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise GatewayError(413, "body_size", f"request body over {limit} bytes")
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > limit:
            raise GatewayError(413, "body_size", f"request body over {limit} bytes")
    return bytes(raw)


def inflate(raw: bytes, encoding: str, limit: int) -> bytes:
    """Decompress a gzip / deflate body, refusing one that expands past `limit` bytes. Pure and
    CPU-bound (32 KB of input can be 32 MB of output, about 76 ms): the gateway runs it in a
    worker thread, one at a time per key (`Gateway.read_capped`; security-r2 SEC-R2-3). zlib
    releases the GIL while it works."""
    inflater = zlib.decompressobj(wbits=31 if encoding == "gzip" else 15)
    try:
        body = inflater.decompress(raw, limit + 1)
    except zlib.error as exc:
        raise GatewayError(400, "encoding", "malformed compressed body", False) from exc
    if len(body) > limit or inflater.unconsumed_tail:
        raise GatewayError(413, "body_size", f"decompressed body over {limit} bytes")
    return body


async def read_body(request: Request, limit: int) -> bytes:
    """The request body, decompressed if gzip/deflate, refusing anything over `limit` bytes (on
    the event loop: tests and tools; the gateway inflates off the loop, `Gateway.read_capped`)."""
    encoding = body_encoding(request)
    raw = await read_raw(request, limit)
    return raw if encoding is None else inflate(raw, encoding, limit)
