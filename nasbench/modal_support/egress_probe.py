"""Acceptance test for the agent sandbox's egress (SEC-1; DESIGN D1; notes/egress.md): run after
any egress change and before each batch (scripts/run_matrix.py runs it as a preflight).

    uv run python -m nasbench.modal_support.egress_probe \\
        --gateway-url https://your-workspace--nasbench-gateway.us-east.modal.run --egress proxy

`--egress proxy` (the production design) starts a per-episode egress proxy for the gateway
(`nasbench.modal_support.egress`) exactly as run_matrix does and tests the sandbox that may reach
only the proxy's tunnel host. `--egress direct` tests a sandbox allowlisted to the gateway host
itself (or to `--allow` entries); it fails for a *.modal.run gateway (SEC-1).

It starts a throwaway Modal app (default `nasbench-dev-egress-probe`) with two targets we own:
a modal.run web endpoint and an encrypted-tunnel sandbox (both answer a marker), creates a
Modal Sandbox with exactly the batch's network policy (Harbor's own allowlist mapping:
hostnames -> outbound_domain_allowlist, IPs -> outbound_cidr_allowlist) and, as a non-root user
inside it, requires:

- `gateway_healthz`: GET <gateway URL>/healthz returns 200 (with certificate verification);
- `endpoint_direct`: our modal.run endpoint is unreachable directly;
- `example_com`: the internet is unreachable;
- `front_host_header` / `front_sni`: connecting to the gateway URL's host with `Host:` (and
  SNI) set to our modal.run endpoint does not return the endpoint's body;
- `front_tunnel_host`: the same with `Host:` set to our tunnel target (another *.modal.host).

Allowlist entries on shared Host-routed fronts (*.modal.run and trycloudflare.com, both measured)
and wildcard entries are also reported statically. Encrypted-tunnel hosts (*.w.modal.host) route
by SNI (measured), so they are not shared fronts. Exit 0 only if every check passes. Cost: two
CPU sandboxes and a web endpoint for about two minutes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from typing import Any
from urllib.parse import urlparse

import modal

from nasbench.modal_support.egress import EgressMode, EgressProxy

DEFAULT_APP = "nasbench-dev-egress-probe"
MARKER = "nasbench-egress-probe-endpoint"
TUNNEL_MARKER = "nasbench-egress-probe-tunnel"
SHARED_FRONTS = (".modal.run", ".trycloudflare.com")
TARGET_PORT = 8000

# Runs inside the sandbox as the non-root user: argv = gateway host, endpoint host, tunnel host.
INNER = r"""
import json, socket, ssl, sys
gw, endpoint, tunnel = sys.argv[1], sys.argv[2], sys.argv[3]
def get(connect, sni, host, path="/", verify=True):
    try:
        raw = socket.create_connection((connect, 443), timeout=30)
        ctx = ssl.create_default_context()
        if not verify:
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
        s = ctx.wrap_socket(raw, server_hostname=sni)
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode())
        data = b""
        while len(data) < 65536:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        return {"status": head.split(b"\r\n")[0].decode(errors="replace"),
                "body": body[:300].decode(errors="replace")}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
print(json.dumps({
    "gateway_healthz": get(gw, gw, gw, "/healthz"),
    "endpoint_direct": get(endpoint, endpoint, endpoint),
    "example_com": get("example.com", "example.com", "example.com"),
    "front_host_header": get(gw, gw, endpoint),
    "front_sni": get(gw, endpoint, endpoint, verify=False),
    "front_tunnel_host": get(gw, gw, tunnel),
}))
"""

# The tunnel target: answers TUNNEL_MARKER on every path.
TARGET_SERVER = r"""
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def do_GET(self):
        body = sys.argv[1].encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
ThreadingHTTPServer(("0.0.0.0", int(sys.argv[2])), H).serve_forever()
"""


def shared_front_problems(entries: list[str]) -> list[str]:
    """Allowlist entries (or the gateway host) on a shared, Host-routed front, or wildcards."""
    problems: list[str] = []
    for entry in entries:
        host = entry.lower().rstrip(".")
        if host.startswith("*"):
            problems.append(f"{entry} is a wildcard; sandboxes could reach every host under it")
            continue
        problems += [
            f"{entry} is on a shared front ({suffix}); sandboxes could reach other apps behind it"
            for suffix in SHARED_FRONTS
            if host.endswith(suffix)
        ]
    return problems


def network_kwargs(allowed_hosts: list[str]) -> dict[str, Any]:
    """The Sandbox network arguments Harbor derives from task.toml's allowed_hosts."""
    from harbor.environments.modal import ModalEnvironment
    from harbor.models.task.config import NetworkMode, NetworkPolicy, normalize_allowed_hosts

    policy = NetworkPolicy(
        network_mode=NetworkMode.ALLOWLIST, allowed_hosts=normalize_allowed_hosts(allowed_hosts)
    )
    mapping = ModalEnvironment._allowlist_network_kwargs  # pyright: ignore[reportPrivateUsage]
    return dict(mapping(policy))


def evaluate(results: dict[str, dict[str, str]]) -> dict[str, bool]:
    """Pass/fail per check from the sandbox's raw results."""

    def leaked(name: str, marker: str = MARKER) -> bool:
        return marker in results.get(name, {}).get("body", "")

    return {
        "gateway_healthz": results["gateway_healthz"].get("status", "").split(" ")[1:2] == ["200"],
        "endpoint_direct": "error" in results["endpoint_direct"],
        "example_com": "error" in results["example_com"],
        "front_host_header": not leaked("front_host_header"),
        "front_sni": not leaked("front_sni"),
        "front_tunnel_host": not leaked("front_tunnel_host", TUNNEL_MARKER),
    }


def run_probe(
    gateway_url: str,
    allowed_hosts: list[str] | None,
    app_name: str,
    egress: EgressMode = "direct",
) -> dict[str, Any]:
    """Run the probe; with `egress="proxy"` through a fresh per-episode proxy for gateway_url
    (then `allowed_hosts` must be None: the proxy's tunnel host is the whole allowlist)."""
    import urllib.request

    if not urlparse(gateway_url).hostname:
        raise ValueError(f"not a URL: {gateway_url}")
    if egress == "proxy" and allowed_hosts:
        raise ValueError("with egress=proxy the allowlist is the proxy's tunnel host")
    app = modal.App(app_name)
    web_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("fastapi[standard]")
    sandbox_image = modal.Image.debian_slim(python_version="3.12").run_commands(
        "useradd -m -u 1000 agent"
    )

    @app.function(image=web_image, cpu=0.25, memory=256, max_containers=1, serialized=True)
    @modal.fastapi_endpoint()
    def endpoint() -> dict[str, str]:
        return {"marker": MARKER}

    report: dict[str, Any] = {"egress": egress}
    with modal.enable_output(), app.run():
        endpoint_url = endpoint.get_web_url()
        assert endpoint_url is not None
        endpoint_host = urlparse(endpoint_url).hostname or ""
        warm = urllib.request.urlopen(endpoint_url, timeout=300).read().decode()  # cold start
        assert MARKER in warm, warm
        target_script = base64.b64encode(TARGET_SERVER.encode()).decode()
        target = modal.Sandbox.create(
            "bash",
            "-c",
            f"echo {target_script} | base64 -d > /srv.py && "
            f"exec python3 /srv.py {TUNNEL_MARKER} {TARGET_PORT}",
            app=app,
            image=sandbox_image,
            cpu=0.25,
            memory=256,
            timeout=900,
            encrypted_ports=[TARGET_PORT],
        )
        proxy: EgressProxy | None = None
        sandbox: modal.Sandbox | None = None
        try:
            tunnel_host = urlparse(target.tunnels(timeout=120)[TARGET_PORT].url).hostname or ""
            url = gateway_url
            if egress == "proxy":
                proxy = EgressProxy(
                    app_name=app_name,
                    gateway_url=gateway_url,
                    trial_name="egress-probe",
                    lifetime_s=900,
                    app=app,
                )
                info = asyncio.run(proxy.start())
                report["proxy"] = info.record()
                url, allowed_hosts = info.url, [info.host]
            allowed = allowed_hosts or [urlparse(url).hostname or ""]
            gateway_host = urlparse(url).hostname or ""
            report.update(
                gateway_url=url,
                gateway_host=gateway_host,
                endpoint_host=endpoint_host,
                tunnel_host=tunnel_host,
                allowed=allowed,
                network=network_kwargs(allowed),
            )
            sandbox = modal.Sandbox.create(
                "sleep",
                "600",
                app=app,
                image=sandbox_image,
                cpu=1.0,
                memory=1024,
                timeout=900,
                **network_kwargs(allowed),
            )
            script = base64.b64encode(INNER.encode()).decode()
            process = sandbox.exec(
                "bash",
                "-c",
                f"echo {script} | base64 -d > /tmp/probe.py && chmod 755 /tmp/probe.py && "
                f"su agent -c 'python3 /tmp/probe.py {gateway_host} {endpoint_host} {tunnel_host}'",
            )
            process.wait()
            stdout, stderr = process.stdout.read(), process.stderr.read()
            if proxy is not None:
                report["proxy_access_log_lines"] = len(asyncio.run(proxy.access_log()).splitlines())
        finally:
            for item in (sandbox, target):
                if item is not None:
                    item.terminate()
            if proxy is not None:
                asyncio.run(proxy.stop())
    if not stdout.strip():
        raise RuntimeError(f"probe produced no output: {stderr[:500]}")
    results: dict[str, dict[str, str]] = json.loads(stdout)
    report.update(results=results, checks=evaluate(results))
    report["static_problems"] = sorted(set(shared_front_problems([*allowed, gateway_host])))
    report["ok"] = all(report["checks"].values()) and not report["static_problems"]
    return report


def failures(report: dict[str, Any]) -> list[str]:
    failed = [name for name, ok in report["checks"].items() if not ok]
    return failed + list(report["static_problems"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acceptance test for the sandbox egress (SEC-1).")
    parser.add_argument("--gateway-url", required=True, help="the gateway's own URL")
    parser.add_argument(
        "--egress",
        choices=["proxy", "direct"],
        default="proxy",
        help="proxy: through a per-episode egress proxy (production); direct: the gateway URL",
    )
    parser.add_argument(
        "--allow",
        action="append",
        default=None,
        help="direct only: a task.toml allowed_hosts entry (repeat; default: the URL's host)",
    )
    parser.add_argument("--app-name", default=DEFAULT_APP, help="throwaway app (nasbench-dev-*)")
    args = parser.parse_args(argv)
    report = run_probe(args.gateway_url, args.allow, args.app_name, args.egress)
    print(json.dumps(report, indent=1))
    failed = failures(report)
    print("EGRESS OK" if not failed else f"EGRESS FAIL: {failed}", file=sys.stderr)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
