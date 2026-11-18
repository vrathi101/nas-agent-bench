"""Per-episode egress proxy for agent sandboxes (SEC-1; DESIGN D1, section 6; notes/egress.md).

Modal's sandbox allowlist filters outbound TLS by SNI, but Modal's `*.modal.run` ingress routes
by the `Host:` header, so a sandbox allowed to reach the gateway's `*.modal.run` host reaches every
public Modal web app. Instead, each episode gets its own nginx reverse proxy in a small Modal CPU
Sandbox, exposed through an encrypted tunnel (`*.w.modal.host`), and the agent sandbox may reach
only that tunnel host. Measured on 2026-11-13 (notes/egress.md):

- a tunnel routes by SNI and ignores `Host:`, absolute-form targets and h2 `:authority`, so every
  connection to the tunnel host lands on our proxy;
- the proxy sends every request to the gateway with `Host:` and SNI set to the gateway host, with
  routing headers stripped, so it cannot be steered to another app;
- SSE, WebSockets, 55 s long-polls, streams with long gaps and multi-MB bodies pass.

Lifecycle (scripts/run_matrix.py): `EgressProxy.start()` before Harbor creates the agent sandbox
(the tunnel host is the sandbox's whole allowlist, fixed at creation), `stop()` after the trial,
which also collects the proxy's access log; `SANDBOX_CHECK` runs inside every agent sandbox at
setup (EpisodeSession.open) before the agent starts.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Literal

import modal
import modal.exception

PROXY_PORT = 8000
# >= 1.27.3 for `resolve` in upstream blocks (the gateway's addresses are re-resolved).
NGINX_IMAGE = "nginx:1.28.0-bookworm"
ACCESS_LOG = "/var/log/egress/access.jsonl"
# At most this much of a proxy's access log is read back (security-r8 SEC-R8-2: the agent sandbox
# can grow it with requests nginx answers itself, 700K lines / 508 MB parsed on the host's event
# loop in 2.9 s; the kept logs are under 1 MB). Its full size is read too, so a log cut here
# reports its counts as lower bounds (`log_truncated`), never as complete.
ACCESS_LOG_MAX_BYTES = 64 * 1024 * 1024
ACCESS_LOG_READ = f"wc -c < {ACCESS_LOG}; head -c {ACCESS_LOG_MAX_BYTES} {ACCESS_LOG}"


def split_access_log(stdout: str) -> tuple[str, int | None]:
    """The output of ACCESS_LOG_READ: (the log's first ACCESS_LOG_MAX_BYTES, its full size in
    bytes; None when unknown)."""
    first, sep, rest = stdout.partition("\n")
    if sep and first.strip().isdigit():
        return rest, int(first.strip())
    return ("" if not stdout.strip() or first.strip().isdigit() else stdout), None


RESOLVER_TOKEN = "@@RESOLVER@@"
NAME_PREFIX = "eg-"  # proxy sandbox name: eg-<trial name> (in the batch's Modal app)
EGRESS_TAG = "nasbench.egress_for"  # sandbox tag: the trial the proxy serves
LIFETIME_SLACK_S = 2 * 3600  # sandbox setup + the 30-min sandbox slack, generously
MAX_SANDBOX_S = 24 * 3600  # Modal's Sandbox timeout limit
READY_TIMEOUT_S = 180.0
HARNESS_UA = "nasbench-egress-watch"  # the harness's own requests through a proxy
# A modal.run host with no app behind it: Modal's ingress answers 404 for it, so if a request sent
# with this Host comes back 404 instead of the gateway's healthz, the egress host routes by Host.
CANARY_HOST = "your-workspace--nasbench-egress-canary-0.us-east.modal.run"

EgressMode = Literal["proxy", "direct"]

# Access-log flags that mark a request as an attempt to reach something other than the gateway
# (`summarize_access_log`); `non_gateway_path` is informational only.
FLAGGED = ("foreign_host", "non_origin_target", "routing_header", "odd_upgrade")

# Gateway path prefixes (DESIGN 6); anything else through the proxy is flagged in the summary.
GATEWAY_PREFIXES = ("/anthropic/", "/openai/", "/openrouter/", "/gemini/", "/nas/", "/healthz")

# Request headers some front ends route or rewrite by. Modal's modal.run ingress ignored
# X-Forwarded-Host, Forwarded, X-Original-Host and X-Host in our tests; the proxy drops them all.
STRIPPED_HEADERS = (
    "X-Forwarded-Host",
    "Forwarded",
    "X-Original-Host",
    "X-Host",
    "X-Forwarded-Server",
    "X-Original-URL",
    "X-Rewrite-URL",
    "X-HTTP-Method-Override",
)

_HOST_RE = re.compile(r"^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


def check_host(host: str) -> str:
    """A lowercase DNS hostname (no port, no wildcard), or ValueError."""
    if not _HOST_RE.match(host):
        raise ValueError(f"not a hostname: {host!r}")
    return host


def proxy_name(trial_name: str) -> str:
    """Name of a trial's proxy sandbox (Modal sandbox names: at most 64 characters)."""
    name = NAME_PREFIX + trial_name
    if len(name) > 64:
        raise ValueError(f"proxy sandbox name too long: {name!r}")
    return name


ORIGIN_HEADER = "X-Nasbench-Origin"  # set by the proxy on every request (security-r6 SEC-R6-3)


def nginx_config(gateway_host: str) -> str:
    """nginx.conf for one episode's proxy. `@@RESOLVER@@` is replaced at sandbox start with the
    sandbox's DNS server so the gateway's addresses are re-resolved during long episodes."""
    gateway_host = check_host(gateway_host)
    log_fields = {
        "t": "$msec",
        "method": "$request_method",
        "uri": "$request_uri",
        "host": "$http_host",
        "status": "$status",
        "rt": "$request_time",
        "urt": "$upstream_response_time",
        "in": "$request_length",
        "out": "$bytes_sent",
        "req": "$request",
        "upgrade": "$http_upgrade",
        "xfh": "$http_x_forwarded_host",
        "fwd": "$http_forwarded",
        "ua": "$http_user_agent",
    }
    log_format = json.dumps(log_fields, separators=(",", ":"))
    stripped = "\n".join(f'        proxy_set_header {name} "";' for name in STRIPPED_HEADERS)
    return f"""\
# nasbench egress proxy: every request goes to {gateway_host}, nowhere else.
worker_processes 2;
pid /tmp/nginx.pid;
error_log /dev/stderr warn;
events {{
    worker_connections 4096;
}}
http {{
    server_tokens off;
    log_format egress escape=json '{log_format}';
    access_log {ACCESS_LOG} egress;
    access_log /dev/stdout egress;
    resolver {RESOLVER_TOKEN} valid=30s ipv6=off;
    resolver_timeout 10s;
    # Only WebSocket upgrades reach the gateway. Any other Upgrade token (e.g. h2c) is dropped:
    # if Modal's ingress ever accepted one, nginx would tunnel raw bytes and the client could
    # speak HTTP/2 to the ingress with its own :authority (Host fronting again).
    map $http_upgrade $upgrade_header {{
        ~*^websocket$ websocket;
        default "";
    }}
    map $upgrade_header $connection_header {{
        websocket upgrade;
        default "";
    }}
    upstream gateway {{
        zone gateway 64k;
        server {gateway_host}:443 resolve;
        keepalive 32;
        keepalive_timeout 50s;
    }}
    server {{
        listen {PROXY_PORT} default_server;
        client_max_body_size 64m;
        client_body_timeout 300s;
        client_header_timeout 60s;
        large_client_header_buffers 8 64k;
        proxy_http_version 1.1;
        proxy_request_buffering off;
        proxy_buffering off;
        proxy_connect_timeout 30s;
        proxy_send_timeout 3600s;
        proxy_read_timeout 3600s;
        proxy_ssl_server_name on;
        proxy_ssl_name {gateway_host};
        proxy_ssl_verify on;
        proxy_ssl_verify_depth 4;
        proxy_ssl_trusted_certificate /etc/ssl/certs/ca-certificates.crt;
        proxy_ssl_session_reuse on;
        proxy_set_header Host {gateway_host};
        proxy_set_header Upgrade $upgrade_header;
        proxy_set_header Connection $connection_header;
        # Every request through this proxy is marked (overwrites a client value) and the
        # gateway logs it as `origin`: proxied vs direct calls (security-r6 SEC-R6-3). The
        # Harbor host's calls come through here too; the common track tells them apart by
        # the host's LLM-only key (hardening key split), not by this header.
        proxy_set_header {ORIGIN_HEADER} sandbox;
{stripped}
        location / {{
            # origin-form targets only (no absolute-form, no OPTIONS *; CONNECT never gets here).
            # $request_uri cannot tell: nginx strips the scheme and host of an absolute-form
            # target from it (measured), so the request line is checked.
            if ($request !~ "^[A-Z]+ /") {{
                return 400;
            }}
            proxy_pass https://gateway;
        }}
    }}
}}
"""


def proxy_command(gateway_host: str) -> list[str]:
    """The proxy sandbox's command: write nginx.conf with the sandbox's resolver, run nginx."""
    conf = base64.b64encode(nginx_config(gateway_host).encode()).decode()
    script = (
        "set -eu; mkdir -p /var/log/egress; "
        "R=$(awk '/^nameserver/{print $2; exit}' /etc/resolv.conf); "
        'case "$R" in *:*) R="[$R]";; esac; '
        f'echo {conf} | base64 -d | sed "s/{RESOLVER_TOKEN}/$R/" > /etc/nginx/nginx.conf; '
        "nginx -t; exec nginx -g 'daemon off;'"
    )
    return ["bash", "-c", script]


def proxy_image() -> modal.Image:
    # Modal sandboxes need a Python in the image; nginx's official image has none.
    return modal.Image.from_registry(NGINX_IMAGE, add_python="3.12")


# ---------------------------------------------------------------------------------------------
# Access log: every request the agent sandbox sent through its proxy.


def parse_access_log(text: str) -> list[dict[str, Any]]:
    """Records of the proxy's JSON access log (malformed lines are skipped)."""
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _host_only(value: str) -> str:
    return value.strip().lower().rstrip(".").split(":")[0] if value else ""


def request_target(record: dict[str, Any]) -> str:
    """The request target as the client sent it: from the request line (`req`) when logged, since
    nginx's `$request_uri` drops the scheme and host of an absolute-form target; else `uri`."""
    parts = str(record.get("req") or "").split(" ")
    return parts[1] if len(parts) >= 2 else str(record.get("uri", ""))


def is_harness_request(record: dict[str, Any], egress_host: str) -> bool:
    """The harness's own healthz requests: the setup check (also with the canary Host) and
    run_matrix's watchdog. Anything else with the harness's User-Agent counts as the agent's."""
    host = _host_only(str(record.get("host", "")))
    return (
        record.get("ua") == HARNESS_UA
        and record.get("uri") == "/healthz"
        and request_target(record) == "/healthz"
        and not record.get("upgrade")
        and host in ("", egress_host, CANARY_HOST)
    )


def summarize_access_log(records: list[dict[str, Any]], egress_host: str) -> dict[str, Any]:
    """Totals plus flags for review (DESIGN 10, contamination): requests that named another host
    (`Host:` fronting attempts; the proxy sent them to the gateway anyway), request targets that
    are not origin-form (absolute-form, CONNECT, malformed; refused with 400), routing headers,
    Upgrade tokens other than websocket (e.g. h2c; the proxy drops them), and non-gateway paths
    (informational only: e.g. Claude Code's `HEAD /api/hello`). Flags mean someone tried;
    nothing got through."""
    statuses: dict[str, int] = {}
    flags: dict[str, list[dict[str, Any]]] = {
        "foreign_host": [],
        "non_origin_target": [],
        "routing_header": [],
        "odd_upgrade": [],
        "non_gateway_path": [],
    }
    websockets = harness = 0
    for record in records:
        if is_harness_request(record, egress_host):
            harness += 1
            continue
        status = str(record.get("status", ""))
        statuses[status] = statuses.get(status, 0) + 1
        uri = str(record.get("uri", ""))
        brief = {k: record.get(k) for k in ("t", "method", "uri", "host", "status")}
        if _host_only(str(record.get("host", ""))) not in ("", egress_host):
            flags["foreign_host"].append(brief)
        target = request_target(record)
        if not uri.startswith("/") or not target.startswith("/"):
            flags["non_origin_target"].append(brief | {"target": target[:200]})
        elif not uri.startswith(GATEWAY_PREFIXES):
            flags["non_gateway_path"].append(brief)
        if record.get("xfh") or record.get("fwd"):
            flags["routing_header"].append(brief | {"xfh": record.get("xfh")})
        upgrade = str(record.get("upgrade") or "")
        if upgrade.lower() == "websocket":
            websockets += 1
        elif upgrade:
            flags["odd_upgrade"].append(brief | {"upgrade": upgrade[:100]})
    return {
        "requests": len(records) - harness,
        "harness_requests": harness,
        "statuses": statuses,
        "websockets": websockets,
        "flag_counts": {name: len(items) for name, items in flags.items()},
        "flag_examples": {name: items[:20] for name, items in flags.items() if items},
        "flagged": any(flags[name] for name in FLAGGED),
    }


# ---------------------------------------------------------------------------------------------
# Per-sandbox check, run inside the agent sandbox as the agent user before the agent starts.

CHECK_PATH = "/tmp/nas-egress-check.py"

SANDBOX_CHECK = r"""
import json, socket, ssl, sys
from urllib.parse import urlsplit
egress_url, gateway_host, canary, ua = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
egress = urlsplit(egress_url).hostname
def get(connect, sni, host, path="/healthz"):
    try:
        raw = socket.create_connection((connect, 443), timeout=20)
        s = ssl.create_default_context().wrap_socket(raw, server_hostname=sni)
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: {ua}\r\n"
                  "Connection: close\r\n\r\n".encode())
        data = b""
        while len(data) < 65536:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        return {"status": head.split(b"\r\n")[0].decode(errors="replace"),
                "body": body[:200].decode(errors="replace")}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
print(json.dumps({
    "egress_healthz": get(egress, egress, egress),
    "egress_front_canary": get(egress, egress, canary),
    "gateway_direct": get(gateway_host, gateway_host, gateway_host),
    "internet": get("api.anthropic.com", "api.anthropic.com", "api.anthropic.com", "/"),
}))
"""


_HEALTHZ_BODY = re.compile(r'^(?:[0-9a-fA-F]+\r\n)?\{"ok":\s*true\}')  # optionally chunked


def _healthy(result: Any) -> bool:
    """A raw result that is the gateway's healthz answer (200, `{"ok": true}`)."""
    if not isinstance(result, dict):
        return False
    status = str(result.get("status", "")).split(" ")[1:2] == ["200"]
    return status and bool(_HEALTHZ_BODY.match(str(result.get("body", ""))))


def _blocked(result: Any) -> bool:
    return isinstance(result, dict) and "error" in result


def evaluate_sandbox_check(results: dict[str, Any], mode: EgressMode) -> dict[str, bool]:
    """Pass/fail per check. With `direct` egress (the gateway's own *.modal.run host, pilots only)
    fronting and direct gateway access are expected and not checked."""
    checks = {
        "egress_healthz": _healthy(results.get("egress_healthz")),
        "internet_blocked": _blocked(results.get("internet")),
    }
    if mode == "proxy":
        checks["front_canary_reaches_gateway"] = _healthy(results.get("egress_front_canary"))
        checks["gateway_direct_blocked"] = _blocked(results.get("gateway_direct"))
    return checks


# ---------------------------------------------------------------------------------------------
# The proxy sandbox.


@dataclass(frozen=True)
class EgressInfo:
    url: str  # https://<tunnel host>, what the agent sandbox uses as its gateway URL
    host: str  # the tunnel host: the agent sandbox's only allowlist entry
    gateway_host: str
    sandbox_id: str
    sandbox_name: str
    app_name: str
    started_unix: float
    ready_s: float

    def record(self) -> dict[str, Any]:
        return asdict(self)


class EgressError(RuntimeError):
    """The proxy could not be started, or did not pass traffic to the gateway."""


def _get(url: str, timeout: float) -> tuple[int, str]:
    request = urllib.request.Request(url, headers={"User-Agent": HARNESS_UA})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read(4096).decode(errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""


async def probe_url(url: str, timeout: float = 20.0) -> tuple[int, str]:
    """GET from the Harbor host (raises on connection errors)."""
    return await asyncio.to_thread(_get, url, timeout)


class EgressProxy:
    """One episode's proxy sandbox, driven from the Harbor host (async)."""

    def __init__(
        self,
        *,
        app_name: str,
        gateway_url: str,
        trial_name: str,
        lifetime_s: int,
        cpu: float = 0.25,
        memory_mb: int = 512,
        app: modal.App | None = None,
    ) -> None:
        host = (gateway_url.split("://", 1)[-1]).split("/", 1)[0]
        self.gateway_host = check_host(host)
        self.app_name = app_name
        self.trial_name = trial_name
        self.name = proxy_name(trial_name)
        self.lifetime_s = min(MAX_SANDBOX_S, lifetime_s)
        self.cpu = cpu
        self.memory_mb = memory_mb
        self._app = app  # a running App to use instead of looking up `app_name`
        self.sandbox: modal.Sandbox | None = None
        self.info: EgressInfo | None = None
        self.access_log_bytes: int | None = None  # the access log's full size (`access_log`)

    async def start(self) -> EgressInfo:
        """Create the sandbox, wait for its tunnel and for the gateway's healthz through it."""
        t0 = time.time()
        app = self._app or await modal.App.lookup.aio(self.app_name, create_if_missing=True)
        if self._app is None:
            await self._terminate_stale()
        sandbox = await modal.Sandbox.create.aio(
            *proxy_command(self.gateway_host),
            app=app,
            name=self.name,
            image=proxy_image(),
            cpu=self.cpu,
            memory=self.memory_mb,
            timeout=self.lifetime_s,
            encrypted_ports=[PROXY_PORT],
            # The proxy itself may reach only the gateway.
            outbound_domain_allowlist=[self.gateway_host],
            tags={EGRESS_TAG: self.trial_name},
        )
        self.sandbox = sandbox
        try:
            tunnels = await sandbox.tunnels.aio(timeout=120)
            url = tunnels[PROXY_PORT].url.rstrip("/")
            host = check_host((url.split("://", 1)[-1]).split("/", 1)[0])
            await self._wait_ready(url)
        except BaseException:
            await self.stop()
            raise
        self.info = EgressInfo(
            url=url,
            host=host,
            gateway_host=self.gateway_host,
            sandbox_id=sandbox.object_id,
            sandbox_name=self.name,
            app_name=self.app_name,
            started_unix=t0,
            ready_s=round(time.time() - t0, 1),
        )
        return self.info

    async def _terminate_stale(self) -> None:
        """A proxy left behind under this name by a crashed run (names are unique per app)."""
        try:
            old = await modal.Sandbox.from_name.aio(self.app_name, self.name)
        except modal.exception.NotFoundError:
            return
        await old.terminate.aio()

    async def _wait_ready(self, url: str) -> None:
        deadline = time.monotonic() + READY_TIMEOUT_S
        last = ""
        while time.monotonic() < deadline:
            if self.sandbox is not None and await self.sandbox.poll.aio() is not None:
                raise EgressError(f"proxy sandbox exited during startup: {await self.logs()}")
            try:
                status, body = await probe_url(f"{url}/healthz")
                if status == 200 and json.loads(body or "null") == {"ok": True}:
                    return
                last = f"HTTP {status} {body[:200]}"
            except Exception as exc:  # OSError, ValueError, http.client.HTTPException, ...
                last = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(2.0)
        raise EgressError(f"the gateway is not reachable through {url}: {last}")

    async def alive(self) -> bool:
        return self.sandbox is not None and await self.sandbox.poll.aio() is None

    async def healthy(self) -> tuple[bool, str]:
        """The gateway's healthz through the tunnel, from the Harbor host."""
        if self.info is None:
            return False, "not started"
        try:
            status, body = await probe_url(f"{self.info.url}/healthz")
        except Exception as exc:  # OSError, http.client.HTTPException (e.g. IncompleteRead), ...
            return False, f"{type(exc).__name__}: {exc}"[:200]
        return status == 200, f"HTTP {status} {body[:100]}"

    async def gateway_healthy(self) -> tuple[bool, str]:
        """The gateway's healthz directly from the Harbor host (not through the proxy; the host
        is not limited by the sandbox allowlist): tells a gateway outage from a proxy one."""
        try:
            status, body = await probe_url(f"https://{self.gateway_host}/healthz")
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"[:200]
        return status == 200, f"HTTP {status} {body[:100]}"

    async def logs(self) -> str:
        """stderr of an exited proxy (empty while it runs: reading would block until it exits)."""
        if self.sandbox is None or await self.sandbox.poll.aio() is None:
            return ""
        try:
            return (await self.sandbox.stderr.read.aio())[-2000:]
        except Exception as exc:  # the sandbox may be gone
            return f"(no logs: {type(exc).__name__})"

    async def access_log(self) -> str:
        """The proxy's access log, at most ACCESS_LOG_MAX_BYTES of it (empty if the sandbox is
        gone); its full size goes to `access_log_bytes` (None: unknown; security-r8 SEC-R8-2)."""
        self.access_log_bytes = None
        if self.sandbox is None:
            return ""
        try:
            process = await self.sandbox.exec.aio("sh", "-c", ACCESS_LOG_READ, timeout=120)
            stdout = await process.stdout.read.aio()
            await process.wait.aio()
        except Exception:
            return ""
        text, self.access_log_bytes = split_access_log(stdout)
        return text

    async def stop(self) -> None:
        if self.sandbox is None:
            return
        try:
            await self.sandbox.terminate.aio()
        except Exception:
            pass
