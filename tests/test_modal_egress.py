"""SEC-1 egress: the proxy's nginx config, access-log flags, the per-sandbox check verdicts, the
acceptance probe's offline parts, and run_matrix's proxy watchdog and log collection."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from nasbench.agents.batch import BatchConfig
from nasbench.agents.matrix import (
    build_manifest,
    egress_url_for,
    finish_egress,
    manifest_drift,
    watch_egress,
)
from nasbench.agents.reaper import orphans
from nasbench.modal_support.egress import (
    CANARY_HOST,
    HARNESS_UA,
    NAME_PREFIX,
    RESOLVER_TOKEN,
    STRIPPED_HEADERS,
    EgressInfo,
    check_host,
    evaluate_sandbox_check,
    nginx_config,
    parse_access_log,
    proxy_command,
    proxy_name,
    summarize_access_log,
)
from nasbench.modal_support.egress_probe import (
    MARKER,
    TUNNEL_MARKER,
    evaluate,
    failures,
    network_kwargs,
    shared_front_problems,
)

GATEWAY = "your-workspace--nasbench-gateway.us-east.modal.run"
TUNNEL = "ta-01m7990g3arb9adnmce8wcvm8v-8000-cnaxvk07gf943mjg7qwyyikhc.w.modal.host"
NOISE = {"pair_sd": "0.0110", "pair_sd_lo": "0.0040", "pair_sd_hi": "0.0190", "rerun_sd": "0.0026"}


# --- the proxy ----------------------------------------------------------------------------------


def test_nginx_config_sends_everything_to_the_gateway() -> None:
    conf = nginx_config(GATEWAY)
    # Host and SNI are the gateway's, never taken from the request.
    assert f"proxy_set_header Host {GATEWAY};" in conf
    assert f"proxy_ssl_name {GATEWAY};" in conf and "proxy_ssl_server_name on;" in conf
    assert "proxy_ssl_verify on;" in conf
    assert not re.search(r"proxy_set_header Host \$", conf)
    assert re.findall(r"proxy_pass ([^;]+);", conf) == ["https://gateway"]
    assert f"server {GATEWAY}:443 resolve;" in conf and f"resolver {RESOLVER_TOKEN}" in conf
    for header in STRIPPED_HEADERS:
        assert f'proxy_set_header {header} "";' in conf
    # Streams, WebSockets, long requests and large bodies pass.
    for directive in (
        "proxy_buffering off;",
        "proxy_request_buffering off;",
        "proxy_read_timeout 3600s;",
        "client_max_body_size 64m;",
        "proxy_set_header Upgrade $upgrade_header;",
        "proxy_set_header Connection $connection_header;",
        'if ($request !~ "^[A-Z]+ /")',
    ):
        assert directive in conf
    # Only WebSocket upgrades are forwarded (an h2c upgrade must never reach the ingress).
    assert "$http_upgrade;" not in conf
    assert re.search(r"map \$http_upgrade \$upgrade_header \{\s+~\*\^websocket\$ websocket;", conf)
    assert '"req":"$request"' in conf
    assert conf.count("{") == conf.count("}")


def test_nginx_config_patterns_mean_what_they_say() -> None:
    """The config's regexes (PCRE in nginx; the same syntax in Python for these)."""
    conf = nginx_config(GATEWAY)
    origin_form = re.search(r'if \(\$request !~ "([^"]+)"\)', conf)
    upgrade = re.search(r"~\*(\^websocket\$) websocket;", conf)
    assert origin_form is not None and upgrade is not None
    allowed = re.compile(origin_form.group(1))
    assert allowed.match("GET /nas/v1/info HTTP/1.1")
    assert allowed.match("POST /anthropic/v1/messages?beta=true HTTP/1.1")
    for line in ("GET https://other.modal.run/ HTTP/1.1", "OPTIONS * HTTP/1.1", "GET x HTTP/1.1"):
        assert not allowed.match(line)
    websocket = re.compile(upgrade.group(1), re.IGNORECASE)
    assert websocket.match("websocket") and websocket.match("WebSocket")
    assert not websocket.match("h2c") and not websocket.match("websocket, h2c")


@pytest.mark.parametrize(
    "host",
    ["gw.example.org; evil", "gw.example.org\nlisten 80", "*.modal.run", "GW.example.org", "a:443"],
)
def test_nginx_config_refuses_odd_hosts(host: str) -> None:
    with pytest.raises(ValueError):
        nginx_config(host)
    with pytest.raises(ValueError):
        check_host(host)


def test_proxy_command_carries_the_config() -> None:
    command = proxy_command(GATEWAY)
    assert command[:2] == ["bash", "-c"]
    encoded = re.search(r"echo ([A-Za-z0-9+/=]+) \| base64 -d", command[2])
    assert encoded is not None
    assert base64.b64decode(encoded.group(1)).decode() == nginx_config(GATEWAY)
    assert "nginx -t" in command[2] and "/etc/resolv.conf" in command[2]


def test_proxy_name_fits_modal_limits() -> None:
    assert proxy_name("full-a-u000-a1") == NAME_PREFIX + "full-a-u000-a1"
    assert len(proxy_name("b" * 48 + "-u000-a1")) <= 64
    with pytest.raises(ValueError):
        proxy_name("x" * 62)


# --- the access log -----------------------------------------------------------------------------


def _line(**fields: Any) -> str:
    base = {
        "t": "1",
        "method": "POST",
        "uri": "/anthropic/v1/messages",
        "host": TUNNEL,
        "status": "200",
        "upgrade": "",
        "xfh": "",
        "fwd": "",
        "ua": "claude-cli",
    }
    return json.dumps(base | fields)


def test_access_log_summary_flags_fronting_attempts() -> None:
    text = "\n".join(
        [
            _line(),
            _line(uri="/openai/v1/responses", upgrade="websocket", status="101"),
            _line(host=f"{TUNNEL}:443"),
            _line(host="someone-else--app.modal.run", uri="/"),  # Host fronting attempt
            _line(uri="https://other.modal.run/x"),  # absolute-form (old logs without `req`)
            # absolute-form as nginx logs it: `$request_uri` keeps only the path (measured)
            _line(uri="/x", req="GET https://other.modal.run/x HTTP/1.1", status="400"),
            _line(xfh="other.modal.run"),  # routing header
            _line(uri="/nas/v1/info", upgrade="h2c"),  # tunnelling attempt (dropped by nginx)
            _line(uri="/v1/models", status="404"),  # not a gateway route
            _line(uri="/healthz", ua=HARNESS_UA),  # run_matrix's own health check
            _line(uri="/healthz", ua=HARNESS_UA, host=CANARY_HOST),  # the setup check's canary
            _line(uri="/", ua=HARNESS_UA, host="x.modal.run"),  # spoofed UA: still flagged
            # spoofed UA with an absolute-form target: not the harness's, flagged
            _line(uri="/healthz", ua=HARNESS_UA, req="GET https://x.modal.run/healthz HTTP/1.1"),
            "not json",
            "",
        ]
    )
    records = parse_access_log(text)
    assert len(records) == 13
    summary = summarize_access_log(records, TUNNEL)
    assert summary["requests"] == 11 and summary["harness_requests"] == 2
    assert summary["websockets"] == 1
    assert summary["flag_counts"] == {
        "foreign_host": 2,
        "non_origin_target": 3,
        "routing_header": 1,
        "odd_upgrade": 1,
        "non_gateway_path": 3,  # "/" on both fronting attempts and /v1/models
    }
    assert summary["flag_examples"]["non_origin_target"][1]["target"].startswith("https://")
    assert summary["flagged"]
    clean = summarize_access_log(
        parse_access_log("\n".join([_line(), _line(req="POST /anthropic/v1/messages HTTP/1.1")])),
        TUNNEL,
    )
    assert not clean["flagged"] and clean["statuses"] == {"200": 2}
    upgrade_only = summarize_access_log(parse_access_log(_line(upgrade="h2c")), TUNNEL)
    assert upgrade_only["flagged"]


# --- the per-sandbox check ----------------------------------------------------------------------

HEALTHZ = {"status": "HTTP/1.1 200 OK", "body": '{"ok":true}'}
BLOCKED = {"error": "ConnectionResetError: [Errno 104] Connection reset by peer"}
MODAL_404 = {"status": "HTTP/1.1 404 Not Found", "body": ""}


def test_sandbox_check_verdicts() -> None:
    good = {
        "egress_healthz": HEALTHZ,
        "egress_front_canary": HEALTHZ,
        "gateway_direct": BLOCKED,
        "internet": BLOCKED,
    }
    assert all(evaluate_sandbox_check(good, "proxy").values())
    # A *.modal.run egress host: the canary Host reaches Modal's router (404), the gateway's own
    # host is reachable. Both fail in proxy mode; direct mode does not check them.
    sec1 = good | {"egress_front_canary": MODAL_404, "gateway_direct": HEALTHZ}
    verdicts = evaluate_sandbox_check(sec1, "proxy")
    assert [k for k, ok in verdicts.items() if not ok] == [
        "front_canary_reaches_gateway",
        "gateway_direct_blocked",
    ]
    assert all(evaluate_sandbox_check(sec1, "direct").values())
    chunked = good | {
        "egress_healthz": {"status": "HTTP/1.1 200 OK", "body": 'b\r\n{"ok":true}\r\n'}
    }
    assert evaluate_sandbox_check(chunked, "proxy")["egress_healthz"]
    odd = good | {"egress_healthz": {"status": "HTTP/1.1 200 OK", "body": '{"ok": false}'}}
    assert not evaluate_sandbox_check(odd, "proxy")["egress_healthz"]
    assert not evaluate_sandbox_check({}, "proxy")["egress_healthz"]


# --- the acceptance probe (offline parts) -------------------------------------------------------


def test_shared_fronts_are_flagged() -> None:
    flagged = shared_front_problems([GATEWAY, "x.trycloudflare.com", "*.example.org"])
    assert len(flagged) == 3
    # Encrypted-tunnel hosts route by SNI (measured 2026-11-13): not a shared front.
    assert shared_front_problems(["gw.example.org", "203.0.113.7", TUNNEL]) == []


def test_network_policy_matches_harbor_mapping() -> None:
    assert network_kwargs([TUNNEL]) == {
        "outbound_domain_allowlist": [TUNNEL],
        "outbound_cidr_allowlist": [],
    }
    assert network_kwargs(["203.0.113.7"]) == {
        "outbound_domain_allowlist": [],
        "outbound_cidr_allowlist": ["203.0.113.7/32"],
    }


def test_verdicts() -> None:
    fronted = {"status": "HTTP/1.1 200 OK", "body": json.dumps({"marker": MARKER})}
    results = {
        "gateway_healthz": HEALTHZ,
        "endpoint_direct": BLOCKED,
        "example_com": BLOCKED,
        "front_host_header": fronted,  # what the deployed *.modal.run gateway does (SEC-1)
        "front_sni": BLOCKED,
        "front_tunnel_host": {"status": "HTTP/1.1 404 Not Found", "body": "{}"},
    }
    checks = evaluate(results)
    assert [name for name, ok in checks.items() if not ok] == ["front_host_header"]
    results["front_host_header"] = {"status": "HTTP/1.1 404 Not Found", "body": "no such host"}
    results["front_tunnel_host"] = {"status": "HTTP/1.1 200 OK", "body": TUNNEL_MARKER}
    results["gateway_healthz"] = {"status": "HTTP/1.1 502 Bad Gateway", "body": ""}
    failed = [name for name, ok in evaluate(results).items() if not ok]
    assert failed == ["gateway_healthz", "front_tunnel_host"]
    report = {"checks": evaluate(results), "static_problems": ["x is on a shared front"]}
    assert failures(report) == failed + ["x is on a shared front"]


# --- batch config, manifest, trial URLs ---------------------------------------------------------


def _config(**overrides: Any) -> BatchConfig:
    data: dict[str, Any] = {
        "batch": "eg-a",
        "task": "minparams",
        "wallclock_sec": 3600,
        "slots": 1,
        "gateway_url": f"https://{GATEWAY}",
        "pilot": True,
        "text": {"placeholder": True, "rule": "paired_t20", "base_mean": "3.42", "base_sd": "0.015"}
        | NOISE,
        "cells": [{"agent": "claude-code", "route": "anthropic", "model": "claude-haiku-5-5"}],
    }
    return BatchConfig.model_validate(data | overrides)


def test_direct_egress_is_for_pilots_only() -> None:
    assert _config().egress == "proxy"
    assert _config(egress="direct").egress == "direct"
    with pytest.raises(ValueError, match="SEC-1"):
        _config(egress="direct", pilot=False, text=None)
    assert egress_url_for(_config(egress="direct"), None) == f"https://{GATEWAY}"
    assert egress_url_for(_config(), f"https://{TUNNEL}/") == f"https://{TUNNEL}"
    with pytest.raises(ValueError):
        egress_url_for(_config(), None)


def test_manifest_records_the_egress() -> None:
    manifest = build_manifest(_config(), {"render": "x"}, "im-1")
    egress = manifest["egress"]
    assert egress["mode"] == "proxy" and egress["nginx_image"].startswith("nginx:")
    assert len(egress["nginx_conf_sha256"]) == 64
    direct = build_manifest(_config(egress="direct"), {"render": "x"}, "im-1")
    assert direct["egress"] == {"mode": "direct"}
    old = {**manifest, "render": {}}
    assert "egress" in manifest_drift(old, {**direct, "render": {}})


# --- run_matrix's watchdog and log collection ---------------------------------------------------


class FakeProxy:
    """A trial's egress proxy: alive for `alive_for` polls; `health` gives the result of each
    health check through it (the last value repeats), `gateway_ok` the direct gateway check."""

    def __init__(
        self,
        alive_for: int = 10**6,
        log: str = "",
        health: Sequence[bool] = (True,),
        gateway_ok: bool = True,
    ) -> None:
        self.info: EgressInfo | None = EgressInfo(
            url=f"https://{TUNNEL}",
            host=TUNNEL,
            gateway_host=GATEWAY,
            sandbox_id="sb-1",
            sandbox_name="eg-t",
            app_name="nasbench-dev-x",
            started_unix=0.0,
            ready_s=1.0,
        )
        self.polls = 0
        self.alive_for = alive_for
        self.log = log
        self.stopped = False
        self.health = list(health)
        self.gateway_ok = gateway_ok
        self.health_checks = 0
        self.gateway_checks = 0
        self.stalls: list[float] = []  # seconds each health check takes (watch's clock)

    async def alive(self) -> bool:
        self.polls += 1
        return self.polls <= self.alive_for

    async def healthy(self) -> tuple[bool, str]:
        ok = self.health[min(self.health_checks, len(self.health) - 1)]
        self.health_checks += 1
        return ok, "HTTP 200" if ok else "TimeoutError: timed out"

    async def gateway_healthy(self) -> tuple[bool, str]:
        self.gateway_checks += 1
        return self.gateway_ok, "HTTP 200" if self.gateway_ok else "HTTP 503"

    async def access_log(self) -> str:
        return self.log

    async def stop(self) -> None:
        self.stopped = True


class Clock:
    """A clock that advances 30 s per health check (one watch poll)."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def events_of(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def watch(
    proxy: FakeProxy, events: Path, trial_s: float = 60.0, **kwargs: Any
) -> tuple[str | None, bool]:
    """Run watch_egress against a trial of `trial_s` seconds; (reason, trial cancelled)."""
    clock = Clock()
    alive, healthy = proxy.alive, proxy.healthy

    async def ticking() -> bool:  # one watch poll: 30 s pass before its checks
        clock.now += 30.0
        return await alive()

    async def timed() -> tuple[bool, str]:  # a check takes its `stalls` time, if any
        index = proxy.health_checks
        clock.now += proxy.stalls[index] if index < len(proxy.stalls) else 0.0
        return await healthy()

    proxy.alive = ticking  # type: ignore[method-assign]
    proxy.healthy = timed  # type: ignore[method-assign]

    async def scenario() -> tuple[str | None, bool]:
        trial = asyncio.create_task(asyncio.sleep(trial_s))
        reason = await watch_egress(proxy, trial, events, interval_s=0.01, clock=clock, **kwargs)
        await asyncio.sleep(0)
        if not trial.done():
            trial.cancel()
            return reason, False
        return reason, trial.cancelled()

    return asyncio.run(scenario())


def test_watchdog_cancels_the_trial_when_the_proxy_dies(tmp_path: Path) -> None:
    events = tmp_path / "egress" / "events.jsonl"
    reason, cancelled = watch(FakeProxy(alive_for=3), events)
    assert reason == "egress proxy sandbox exited" and cancelled
    assert [e["event"] for e in events_of(events)] == ["egress_lost"]


def test_an_unhealthy_live_proxy_is_one_outage_with_its_length(tmp_path: Path) -> None:
    """faults-r1 F5: nginx frozen for 3 of 10 minutes; the old watch logged one check."""
    events = tmp_path / "e.jsonl"
    health = [True, False, False, False, False, False, False, True]  # 6 failed checks: 180 s
    proxy = FakeProxy(alive_for=9, health=health)
    reason, _ = watch(proxy, events, wallclock_s=4 * 3600)
    assert reason == "egress proxy sandbox exited"  # the death at poll 10, not the outage
    seen = events_of(events)
    (start,) = [e for e in seen if e["event"] == "egress_outage_start"]
    (end,) = [e for e in seen if e["event"] == "egress_outage_end"]
    # from the end of the last passing check (faults-r8 FR8-4): 30 s more than the 6 failed
    assert start["scope"] == "proxy" and start["start"] == 1_030.0
    assert end["seconds"] == 210.0 and end["scope"] == "proxy" and "open_at_end" not in end
    assert sum(e["event"] == "egress_unhealthy" for e in seen) == 6
    assert proxy.gateway_checks == 6


def test_a_stall_shorter_than_the_watch_interval_is_a_partial_outage(tmp_path: Path) -> None:
    """faults-r4 FR4-7: a proxy frozen for 20 s between two 30-s polls was invisible (the next
    check passed). A health check that takes over 5 s now records its measured stall as a
    proxy outage (the direct gateway check was fast), which the void rule counts."""
    from nasbench.scoring.void import egress_outages

    events = tmp_path / "e.jsonl"
    proxy = FakeProxy(alive_for=4)
    proxy.stalls = [0.0, 18.0, 0.0, 3.0]
    watch(proxy, events)
    (stall,) = [e for e in events_of(events) if e["event"] == "egress_outage_end"]
    assert stall["stall"] is True and stall["seconds"] == 18.0 and stall["scope"] == "proxy"
    assert stall["start"] == 1_060.0
    assert egress_outages(events_of(events)) == [
        {"start": 1_060.0, "seconds": 18.0, "scope": "proxy", "open_at_end": False}
    ]


def test_a_proxy_outage_is_cancelled_only_past_the_void_limit(tmp_path: Path) -> None:
    """A 10-min episode's void limit is 30 s: the second failed check (30 s in) is not yet over
    it, the third (60 s) is."""
    events = tmp_path / "e.jsonl"
    reason, cancelled = watch(FakeProxy(health=[False]), events, wallclock_s=600)
    assert cancelled and reason is not None and reason.startswith("egress proxy not forwarding")
    seen = events_of(events)
    assert [e["event"] for e in seen] == [
        "egress_unhealthy",
        "egress_outage_start",
        "egress_unhealthy",
        "egress_unhealthy",
        "egress_outage_end",
        "egress_lost",
    ]
    assert seen[4]["seconds"] == 60.0 and seen[4]["open_at_end"] is True


def test_a_gateway_outage_is_never_cancelled(tmp_path: Path) -> None:
    """The gateway itself down (its direct check fails too) is every episode's fault: recorded,
    with its scope, never a reason to cancel."""
    events = tmp_path / "e.jsonl"
    proxy = FakeProxy(health=[False], gateway_ok=False)
    reason, cancelled = watch(proxy, events, trial_s=0.3, wallclock_s=600)
    assert reason is None and not cancelled
    seen = events_of(events)
    assert all(e.get("scope") in (None, "gateway") for e in seen)
    assert seen[-1]["event"] == "egress_outage_end" and seen[-1]["open_at_end"] is True


class FlakyHealthProxy(FakeProxy):
    """A live proxy whose health check raises something that is not an OSError."""

    async def healthy(self) -> tuple[bool, str]:
        import http.client

        self.health_checks += 1
        raise http.client.IncompleteRead(b"")


def test_watchdog_survives_a_failing_health_check(tmp_path: Path) -> None:
    events = tmp_path / "egress" / "events.jsonl"
    proxy = FlakyHealthProxy(alive_for=6)

    async def scenario() -> str | None:
        trial = asyncio.create_task(asyncio.sleep(60))
        return await watch_egress(proxy, trial, events, interval_s=0.01)

    # The watch outlives the failed checks (one outage, under the 15-min limit without a
    # wall time) and still catches the proxy's death.
    assert asyncio.run(scenario()) == "egress proxy sandbox exited"
    kinds = [e["event"] for e in events_of(events)]
    assert kinds == ["egress_unhealthy", "egress_outage_start"] + ["egress_unhealthy"] * 5 + [
        "egress_outage_end",
        "egress_lost",
    ]
    assert proxy.health_checks == 6


def _run_matrix_module() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_matrix.py"
    spec = importlib.util.spec_from_file_location("run_matrix_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTrial:
    """Harbor's Trial.run as far as run_trial sees it: cleans up and re-raises on cancel."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.cleaned_up = False

    async def run(self) -> str:
        try:
            await asyncio.sleep(self.seconds)
        except asyncio.CancelledError:
            self.cleaned_up = True
            raise
        return "result"


def test_run_trial_turns_a_dead_proxy_into_egress_lost(tmp_path: Path) -> None:
    run_matrix = _run_matrix_module()
    run_matrix.watch_egress = partial(watch_egress, interval_s=0.01)  # pyright: ignore
    events = tmp_path / "events.jsonl"

    trial = FakeTrial(60)
    with pytest.raises(run_matrix.EgressLost, match="exited"):
        asyncio.run(run_matrix.run_trial(trial, FakeProxy(alive_for=2), events))
    assert trial.cleaned_up
    # A live proxy: the trial's own result comes back.
    assert asyncio.run(run_matrix.run_trial(FakeTrial(0.05), FakeProxy(), events)) == "result"
    assert asyncio.run(run_matrix.run_trial(FakeTrial(0.0), None, events)) == "result"

    async def stopped_from_outside() -> None:  # SIGTERM: cancelled, not an egress loss
        task = asyncio.create_task(run_matrix.run_trial(FakeTrial(60), FakeProxy(), events))
        await asyncio.sleep(0.03)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(stopped_from_outside())


def test_watchdog_returns_when_the_trial_ends(tmp_path: Path) -> None:
    proxy = FakeProxy()

    async def scenario() -> str | None:
        trial = asyncio.create_task(asyncio.sleep(0.05))
        return await watch_egress(proxy, trial, tmp_path / "e.jsonl", interval_s=0.01)

    assert asyncio.run(scenario()) is None
    assert not (tmp_path / "e.jsonl").exists()


def test_finish_egress_writes_log_and_summary(tmp_path: Path) -> None:
    log = "\n".join([_line(), _line(host="other.modal.run")]) + "\n"
    proxy = FakeProxy(log=log)
    summary = asyncio.run(finish_egress(proxy, tmp_path / "trial"))
    assert proxy.stopped
    assert summary == {
        "host": TUNNEL,
        "requests": 2,
        "flag_counts": {
            "foreign_host": 1,
            "non_origin_target": 0,
            "routing_header": 0,
            "odd_upgrade": 0,
            "non_gateway_path": 0,
        },
        "flagged": True,
        "websockets": 0,
        "log_lost": False,
        "log_truncated": False,
    }
    assert (tmp_path / "trial" / "egress" / "access.jsonl").read_text() == log
    full = json.loads((tmp_path / "trial" / "egress" / "summary.json").read_text())
    assert full["proxy"]["host"] == TUNNEL and full["flag_examples"]["foreign_host"]


def test_a_dead_proxys_lost_log_is_unknown_not_zero(tmp_path: Path) -> None:
    """faults-r1 F11: a SIGKILLed proxy took its access log with it; the summary said 0 requests."""
    summary = asyncio.run(finish_egress(FakeProxy(log=""), tmp_path / "trial"))
    assert summary["log_lost"] is True and summary["requests"] is None


def test_reaper_counts_a_proxy_as_part_of_its_trial() -> None:
    from nasbench.agents.heartbeat import Heartbeat

    live = Heartbeat("b-u000-a1", "b-u000-a1__env", "ep-1", None, "h", 1, 1000.0)
    names = ["b-u000-a1__env", "eg-b-u000-a1", "eg-b-u001-a1"]
    assert orphans(names, [live], now=1001.0) == ["eg-b-u001-a1"]


def test_each_preflight_runs_in_its_own_app() -> None:
    """faults-r3 FR3-5: two batches started together in one `modal_app` shared the probe's app
    name, and the second took the first's web-endpoint label ("Webhook label stolen")."""
    module = _run_matrix_module()
    names = {module.probe_app_name("nasbench-dev-x-trials") for _ in range(20)}
    assert len(names) == 20
    assert all(n.startswith("nasbench-dev-x-trials-egress-probe-") for n in names)


def test_the_start_clock_check_takes_the_median_and_records_the_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """soak-r3 SOAK-R3-7 / SOAK-R3-8: the start check takes the median of 3 status calls (the
    broker's float `now_unix`), and the broker's load goes into clock.jsonl."""
    import time as time_module

    module = _run_matrix_module()
    offsets = iter([0.2, 4.0, 0.4])

    def status(admin: str) -> dict[str, object]:
        return {
            "now_unix": time_module.time() - next(offsets),
            "open_episodes": ["a", "b"],
            "busy": 3,
            "queued": 1,
        }

    monkeypatch.setattr(module, "deployed_status", status)
    found, estimate = module.start_clock_check("modal")
    assert found is not None and estimate["skew_s"] == pytest.approx(0.4, abs=0.05)
    assert len(estimate["rtt_s"]) == 3 and len(estimate["broker_to_receive_s"]) == 3
    assert module.broker_load(found) == {"open_episodes": 2, "busy": 3, "queued": 1}


def test_the_clock_estimate_drops_slow_samples_and_judges_by_bounds() -> None:
    """soak-r4 SOAK-R4-5: on a busy host the 10-minute re-check (one sample) read +1.3 to +1.7 s
    of round-trip bias. The estimate is the median of the samples under 1 s round trip, and a
    problem only when the bounds every sample gives lie wholly past the limit."""
    from nasbench.agents.matrix import clock_estimate, clock_estimate_problem

    t = 1_800_000_000.0
    # the broker read its clock 0.1 s after `sent` (true skew 0), then a 3-s slow reply
    samples = [(t, t + 0.2, {"now_unix": t + 0.1}), (t + 5, t + 8.0, {"now_unix": t + 5.1})]
    samples.append((t + 10, t + 10.3, {"now_unix": t + 10.2}))
    est = clock_estimate(samples)
    assert est["skew_s"] == pytest.approx(-0.025, abs=0.01)
    assert est["lo_s"] == pytest.approx(-0.1) and est["hi_s"] == pytest.approx(0.1)
    assert est["rtt_s"] == [0.2, 3.0, 0.3] and clock_estimate_problem(est) is None
    late = [(t, t + 9.0, {"now_unix": t - 6.0})]  # bounds [6, 15]: past the 5-s limit
    assert clock_estimate_problem(clock_estimate(late)) is not None
    unsure = [(t, t + 9.0, {"now_unix": t - 1.0})]  # bounds [1, 10]: may be fine
    assert clock_estimate_problem(clock_estimate(unsure)) is None


def test_the_proxy_marks_every_request_as_the_sandboxs() -> None:
    """security-r6 SEC-R6-3: the proxy sets its own origin header on every request (nginx's
    proxy_set_header replaces a client value), so the gateway can tell the sandbox's calls
    from the Harbor host's (Terminus-2's LLM loop)."""
    from nasbench.modal_support.egress import ORIGIN_HEADER, nginx_config

    conf = nginx_config("your-workspace--nasbench-gateway.us-east.modal.run")
    assert f"proxy_set_header {ORIGIN_HEADER} sandbox;" in conf
