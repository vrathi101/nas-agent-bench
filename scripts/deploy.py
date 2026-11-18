"""Deploy (or inspect) the Modal app "nasbench": gpu_job, mock_job, Broker, gateway.

    uv run python scripts/deploy.py            # checks, deploy, health check
    uv run python scripts/deploy.py --status   # health check only, no deploy

A deploy restarts the broker container and the gateway. It is refused while any episode is
open, any job is queued or running, admin slots are reserved, or an episode closed less than
SETTLE_S ago (its batch may still be collecting the gateway log and billing look-ups; faults-r1
F4), unless --force (notes/modal_ops.md); from a working tree
with uncommitted changes under nasbench/ or data/, unless --allow-dirty (the deploy is tagged
with the commit, `modal app history nasbench`); and with a Modal client >= 1.7, which cannot
deploy the Python 3.10 GPU image. The real provider keys (ANTHROPIC_API_KEY, OPENAI_API_KEY,
OPENROUTER_API_KEY) must be in the environment; they become a Modal
Secret on the gateway only and are never printed.

After a deploy the script waits until the broker reports hashes of its running code equal to the
local checkout (so an old container cannot pass the check), then prints the health summary: the
gateway, the broker (epoch, ticks, scheduler staleness), the task limits it enforces (the mincap
cap must equal FROZEN_PROTOCOL.json's once calibration is frozen) and the deployed commit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import modal
import modal.exception

from nasbench.modal_support.names import APP_NAME, BROKER_CLASS, GATEWAY_FUNCTION
from nasbench.modal_support.provenance import code_hashes, drift

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "results" / "calibration" / "FROZEN_PROTOCOL.json"
HEALTH_TIMEOUT_S = 300.0
# run_matrix waits FAIRNESS_SETTLE_S (120 s) after its last episode before it collects the
# gateway logs, and a cut call's billing look-up takes up to about a minute.
SETTLE_S = 180.0
POLL_S = 5.0
MODAL_MAX = (1, 7)  # Modal 1.7+ refuses Python 3.10 images (the recorded GPU environment)
TRACKED = ("nasbench", "data")  # what reaches the containers
DESCRIPTION = "Deploy (or inspect) the Modal app nasbench."


class DeployError(RuntimeError):
    """The deployed app is not in the expected state."""


def provider_key_problems() -> list[str]:
    from nasbench.modal_app import PROVIDER_KEYS

    problems: list[str] = []
    for name in PROVIDER_KEYS:
        value = os.environ.get(name, "")
        if not value:
            problems.append(f"{name} is not set")
        elif "://" in value:
            problems.append(f"{name} is an unresolved secret reference, not a key")
    return problems


def modal_version_problem(version: str = modal.__version__) -> str | None:
    parts = tuple(int(p) for p in version.split(".")[:2] if p.isdigit())
    if parts >= MODAL_MAX:
        return (
            f"modal {version} cannot deploy the Python 3.10 GPU image (needs < "
            f"{'.'.join(map(str, MODAL_MAX))}; see notes/modal_ops.md section 2)"
        )
    return None


def git_state(repo: Path = REPO) -> tuple[str, bool]:
    """(short commit, whether nasbench/ or data/ have uncommitted changes)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    return git("rev-parse", "--short=12", "HEAD"), bool(
        git("status", "--porcelain", "--", *TRACKED)
    )


def deploy_tag(commit: str, dirty: bool) -> str:
    """Modal deployment tag: the commit, `-dirty` if uncommitted changes were deployed (Modal
    tags allow only alphanumerics, '-', '.', '_', at most 50 characters)."""
    return commit + ("-dirty" if dirty else "")


def broker_status(timeout_s: float = 0.0) -> dict[str, Any] | None:
    """The deployed broker's admin status, or None if the app is not deployed. Transient Modal
    errors and a broker being replaced (503) are retried until `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            broker = modal.Cls.from_name(APP_NAME, BROKER_CLASS)()
            envelope = broker.admin_op.remote("status", {})
        except modal.exception.NotFoundError:
            return None
        except modal.exception.Error:
            if time.monotonic() >= deadline:
                raise
        else:
            if envelope.get("ok"):
                return dict(envelope["result"])
            if envelope.get("status") != 503 or time.monotonic() >= deadline:
                raise DeployError(f"broker status failed: {envelope}")
        time.sleep(POLL_S)


def recently_closed(now: float, settle_s: float = SETTLE_S) -> list[str]:
    """Episodes closed less than `settle_s` ago (empty if the app is not deployed)."""
    try:
        broker = modal.Cls.from_name(APP_NAME, BROKER_CLASS)()
        envelope = broker.admin_op.remote("list", {"active_only": False})
    except modal.exception.NotFoundError:
        return []
    if not envelope.get("ok"):
        raise DeployError(f"broker list failed: {envelope}")
    return closed_within(envelope["result"].get("episodes") or [], now, settle_s)


def closed_within(episodes: list[dict[str, Any]], now: float, settle_s: float) -> list[str]:
    out: list[str] = []
    for episode in episodes:
        closed = episode.get("closed_utc")
        if not isinstance(closed, str):
            continue
        at = datetime.fromisoformat(closed.replace("Z", "+00:00")).timestamp()
        if now - at < settle_s:
            out.append(f"{episode.get('episode_id')} ({now - at:.0f} s ago)")
    return out


def busy_reasons(status: dict[str, Any], recent: list[str]) -> list[str]:
    """Why a redeploy now would cut live or settling work (empty: safe)."""
    reasons: list[str] = []
    if status["open_episodes"]:
        reasons.append(f"open episodes {status['open_episodes']}")
    if status["busy"] or status["queued"]:
        reasons.append(f"{status['busy']} jobs running, {status['queued']} queued")
    if status.get("admin_slots"):
        reasons.append(f"admin_slots {status['admin_slots']}")
    if recent:
        reasons.append(f"episodes closed less than {SETTLE_S:.0f} s ago: {', '.join(recent)}")
    return reasons


def wait_for_code(local: dict[str, str], timeout_s: float) -> dict[str, Any]:
    """Status of a broker running exactly `local` (an old container still answering, or one
    that has not restarted yet, reports other hashes)."""
    deadline = time.monotonic() + timeout_s
    while True:
        status = broker_status(timeout_s=max(0.0, deadline - time.monotonic()))
        if status is None:
            raise DeployError(f"app {APP_NAME} is not deployed")
        differs = drift(status.get("service", {}).get("code"), local)
        if not differs:
            return status
        if time.monotonic() >= deadline:
            raise DeployError(f"broker still runs other code after {timeout_s:.0f}s: {differs}")
        time.sleep(POLL_S)


def gateway_url() -> str | None:
    try:
        return modal.Function.from_name(APP_NAME, GATEWAY_FUNCTION).get_web_url()
    except modal.exception.NotFoundError:
        return None


def wait_healthy(url: str, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last = "no response"
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{url}/healthz", timeout=30)
            if response.status_code == 200:
                return dict(response.json())
            last = f"HTTP {response.status_code}"
        except httpx.HTTPError as exc:
            last = type(exc).__name__
        time.sleep(POLL_S)
    raise TimeoutError(f"gateway {url} not healthy after {timeout_s:.0f}s ({last})")


def protocol_cap(path: Path = PROTOCOL) -> int | None:
    """The frozen V2 cap, or None before calibration is frozen."""
    if not path.exists():
        return None
    return int(json.loads(path.read_text())["v2"]["cap"]["params"])


def status_problems(status: dict[str, Any], cap: int | None) -> list[str]:
    """What is wrong with a running deployment: a stalled scheduler, a deposed broker, or a
    mincap limit that is not the frozen protocol's cap."""
    problems: list[str] = []
    service = status.get("service", {})
    if service.get("scheduler_stale"):
        problems.append(f"scheduler is stale (last tick {service.get('last_tick_utc')})")
    if not status.get("leader", {}).get("is_leader"):
        problems.append("the answering broker is not the leader")
    mincap = status.get("tasks", {}).get("mincap", {})
    if cap is not None and (mincap.get("max_params"), mincap.get("inclusive")) != (cap, True):
        problems.append(
            f"broker mincap limit {mincap} != frozen protocol cap {cap:,} (redeploy after freeze)"
        )
    return problems


def report(status: dict[str, Any] | None = None, local: dict[str, str] | None = None) -> int:
    local = code_hashes() if local is None else local
    status = broker_status(timeout_s=HEALTH_TIMEOUT_S) if status is None else status
    if status is None:
        print(f"app {APP_NAME} is not deployed")
        return 1
    url = gateway_url()
    health = wait_healthy(url, HEALTH_TIMEOUT_S) if url else None
    service = status.get("service", {})
    tasks = status.get("tasks", {})
    differs = drift(service.get("code"), local)
    print(f"gateway   {url}  healthz={json.dumps(health)}")
    print(
        f"broker    epoch {service.get('epoch')} leader={status['leader']['is_leader']} "
        f"ticks={service.get('ticks')} last_tick={service.get('last_tick_utc')} "
        f"stale={service.get('scheduler_stale')} events={status['n_events']} "
        f"segment={service.get('segment')}"
    )
    print(
        f"capacity  {status['capacity']} GPUs, admin_slots {status['admin_slots']}, "
        f"reserved {status['reserved_slots']}, busy {status['busy']}, queued {status['queued']}"
    )
    print(
        "limits    "
        + ", ".join(
            f"{name} {'<=' if t['inclusive'] else '<'} {t['max_params']:,}"
            for name, t in sorted(tasks.items())
        )
    )
    print(f"code      {'= local checkout' if not differs else f'DIFFERS from local: {differs}'}")
    for name, digest in sorted((service.get("code") or {}).items()):
        print(f"          {name:<14}{digest[:16]}")
    print(f"episodes  open: {', '.join(status['open_episodes']) or 'none'}")
    recent = recently_closed(time.time())
    print(f"          closed in the last {SETTLE_S:.0f} s: {', '.join(recent) or 'none'}")
    reasons = busy_reasons(status, recent)
    print(f"redeploy  {'NOT safe: ' + '; '.join(reasons) if reasons else 'safe (idle)'}")
    print(f"egress    {egress_mode()}")
    problems = status_problems(status, protocol_cap())
    for problem in problems:
        print(f"PROBLEM   {problem}", file=sys.stderr)
    return 1 if problems else 0


def egress_mode() -> str:
    """How agent sandboxes reach this gateway: the batches' default egress mode (SEC-1)."""
    from nasbench.agents.batch import BatchConfig

    mode = BatchConfig.model_fields["egress"].default
    if mode == "proxy":
        return (
            "proxy (batch default): each agent sandbox reaches the gateway only through its own "
            "egress proxy, whose tunnel host is its whole allowlist (notes/egress.md); "
            "run_matrix probes it before every batch"
        )
    return f"{mode} (batch default)"


def deploy(force: bool, allow_dirty: bool) -> int:
    problems = provider_key_problems()
    if (version := modal_version_problem()) is not None:
        problems.append(version)
    commit, dirty = git_state()
    if dirty and not allow_dirty:
        problems.append(
            f"uncommitted changes under {', '.join(TRACKED)} (commit, or --allow-dirty)"
        )
    if problems:
        print("refusing to deploy: " + "; ".join(problems), file=sys.stderr)
        return 2
    status = broker_status()
    if status is not None:
        reasons = busy_reasons(status, recently_closed(time.time()))
        if reasons and not force:
            print(f"refusing to redeploy: {'; '.join(reasons)} (use --force)", file=sys.stderr)
            return 2
    from nasbench.modal_app import app, broker_env

    tag = deploy_tag(commit, dirty)
    local = code_hashes()
    with modal.enable_output():
        app.deploy(name=APP_NAME, tag=tag)
    print(f"deployed {APP_NAME}: app id {app.app_id}, tag {tag}, broker env {broker_env()}")
    try:
        status = wait_for_code(local, HEALTH_TIMEOUT_S)
    except DeployError as exc:
        print(f"PROBLEM   {exc}", file=sys.stderr)
        return 1
    return report(status, local)


def main() -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--status", action="store_true", help="only report health; no deploy")
    parser.add_argument("--force", action="store_true", help="redeploy despite live work")
    parser.add_argument(
        "--allow-dirty", action="store_true", help="deploy uncommitted nasbench/ or data/ changes"
    )
    args = parser.parse_args()
    return report() if args.status else deploy(args.force, args.allow_dirty)


if __name__ == "__main__":
    sys.exit(main())
