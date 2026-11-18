"""The dev server's HTTP contract (what the gateway's /nas relay mirrors) and a live smoke run."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nasbench.broker.devserver import create_app
from nasbench.broker.testing import Harness, toy_spec

SMALL = toy_spec(d_model=256, name="small")


@pytest.fixture
def setup() -> tuple[Harness, TestClient, str, str]:
    h = Harness()
    ep, key = h.episode(slots=2)
    client = TestClient(create_app(h.broker, admin_hosts=frozenset({"testclient"})))
    return h, client, ep, key


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_agent_ops_over_http(setup: tuple[Harness, TestClient, str, str]) -> None:
    h, client, ep, key = setup
    info = client.post("/nas/v1/info", headers=auth(key))
    assert info.status_code == 200 and info.json()["episode_id"] == ep
    assert client.post("/nas/v1/info", headers=auth(key), content=b"").status_code == 200
    sub = client.post("/nas/v1/submit", headers=auth(key), json={"specs": [SMALL], "seeds": [0]})
    assert sub.status_code == 200
    job_id = sub.json()["jobs"][0]["job_id"]
    h.run(300)
    job = client.post("/nas/v1/job", headers=auth(key), json={"job_id": job_id}).json()
    assert job["status"] == "done"


def test_errors_map_to_status_and_message(setup: tuple[Harness, TestClient, str, str]) -> None:
    _, client, _, key = setup
    bad = client.post("/nas/v1/submit", headers=auth(key), json={"specs": [SMALL], "seeds": ["1"]})
    assert bad.status_code == 400 and set(bad.json()) == {"error"}
    missing = client.post("/nas/v1/job", headers=auth(key), json={"job_id": "j-deadbeef"})
    assert missing.status_code == 404 and missing.json() == {"error": "unknown job id j-deadbeef"}
    assert client.post("/nas/v1/nope", headers=auth(key)).status_code == 404
    garbage = client.post("/nas/v1/info", headers=auth(key), content=b"{not json")
    assert garbage.status_code == 400
    nan = client.post("/nas/v1/wait", headers=auth(key), content=b'{"timeout": NaN}')
    assert nan.status_code == 400


def test_auth_is_required_and_revocation_applies(
    setup: tuple[Harness, TestClient, str, str],
) -> None:
    h, client, ep, key = setup
    for headers in ({}, {"Authorization": key}, auth("nbk_" + "0" * 32), {"x-api-key": key}):
        assert client.post("/nas/v1/info", headers=headers).status_code == 401
    h.admin("close_episode", episode_id=ep)
    assert client.post("/nas/v1/info", headers=auth(key)).status_code == 401


def test_body_size_limit(setup: tuple[Harness, TestClient, str, str]) -> None:
    _, client, _, key = setup
    huge = json.dumps({"spec": {"description": "x" * (2 << 20)}}).encode()
    response = client.post("/nas/v1/validate", headers=auth(key), content=huge)
    assert response.status_code == 413


def test_admin_is_local_only(setup: tuple[Harness, TestClient, str, str]) -> None:
    h, _, _, key = setup
    remote = TestClient(create_app(h.broker))  # TestClient's peer is "testclient", not loopback
    assert remote.post("/admin/status").status_code == 403
    assert remote.post("/admin/status", headers=auth(key)).status_code == 403


def test_admin_ops_over_http(setup: tuple[Harness, TestClient, str, str]) -> None:
    _, client, _, _ = setup
    status = client.post("/admin/status")
    assert status.status_code == 200 and status.json()["capacity"] == 16  # D10 (2026-11-16)
    created = client.post(
        "/admin/create_episode",
        json={
            "task": "mincap",
            "wallclock_sec": 600,
            "slots": 1,
            "model": "m",
            "route": "gemini",
            "effort": "high",
            "idempotency_key": "http",
        },
    )
    assert created.status_code == 200 and created.json()["agent_key"].startswith("nbk_")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def post(url: str, payload: dict[str, Any], key: str | None = None) -> Any:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, json.dumps(payload).encode(), headers, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def test_devserver_process_smoke() -> None:
    """`python -m nasbench.broker.devserver` with the real validator runs jobs end to end."""
    pytest.importorskip("nasbench.task.spec")
    port = free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nasbench.broker.devserver",
            "--port",
            str(port),
            "--speed",
            "1000",
            "--episode",
            "minparams:600:2",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().split()
        key = line[line.index("key") + 1]
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{base}/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.05)
        spec = toy_spec(d_model=256)
        job_id = post(f"{base}/nas/v1/submit", {"specs": [spec], "seeds": [0]}, key)["jobs"][0][
            "job_id"
        ]
        done = post(f"{base}/nas/v1/wait", {"job_ids": [job_id], "timeout": 10}, key)
        assert done["finished"][0]["status"] == "done"
        assert done["finished"][0]["delta_ref"] is not None  # synthetic baseline references
        assert post(f"{base}/nas/v1/baseline", {}, key)["references"][0]["n"] == 10
    finally:
        proc.terminate()
        proc.wait(timeout=10)
