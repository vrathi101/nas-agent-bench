"""Continuation primitives: segment wrapper, exit reasons, backoff, fallback text, heartbeats."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from nasbench.agents import continuation as co
from nasbench.agents.heartbeat import HeartbeatWriter, read_all
from nasbench.cli import nas


def test_wrap_segment() -> None:
    command = co.wrap_segment(
        "claude -p < /tmp/p.txt", 3599, "/logs/agent/claude-code.txt", "/work"
    )
    assert command == (
        "cd /work && setsid -w timeout -s INT -k 60 3599 claude -p < /tmp/p.txt "
        ">> /logs/agent/claude-code.txt 2>&1"
    )
    assert " timeout -s INT -k 60 1 " in co.wrap_segment("x", -5, "/o", "/w")


def test_describe_exit() -> None:
    assert co.describe_exit(1) == "exit code 1"
    assert co.describe_exit(0) == "exit code 0"
    assert co.describe_exit(124) == "it was stopped by the harness"
    assert co.describe_exit(137) == "killed by SIGKILL"  # resumed only with time left
    assert co.describe_exit(143) == "killed by SIGTERM"
    assert co.describe_exit(144) == "exit code 144"  # Gemini CLI after an API error
    assert co.describe_exit(None) == "the harness lost contact with it"


def test_idle_backoff_matches_design() -> None:
    assert [co.idle_backoff_s(k) for k in range(7)] == [0, 60, 120, 240, 480, 540, 540]
    assert [co.idle_backoff_s(k) for k in range(7)] == [nas.backoff_seconds(k) for k in range(7)]


def test_quick_exit_counter() -> None:
    counter = co.QuickExitCounter(quick_s=30)
    assert [counter.update(d) for d in (5, 10, 400, 2)] == [1, 2, 0, 1]


def test_fallback_text_mirrors_the_cli_renderer() -> None:
    now, deadline = 1_794_500_000.0, 1_794_500_000.0 + 3 * 3600 + 7 * 60 + 30
    prefix = co.resume_prefix("Codex", "exit code 1")
    ours = co.fallback_continuation_text(prefix, deadline, now)
    theirs = nas.render_continuation(now=now, deadline=deadline, status=None, new=0, prefix=prefix)
    assert ours == theirs
    assert "3h07m remain" in ours


def test_segment_record_appends_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "nas" / "segments.jsonl"
    record = co.SegmentRecord(0, False, 10.0, 25.5, 1, 999.0, "instruction")
    record.append_to(path)
    record.append_to(path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["return_code"] == 1
    assert record.duration_s == 15.5


def test_heartbeat_writer(tmp_path: Path) -> None:
    async def scenario() -> None:
        writer = HeartbeatWriter("trial-1", "trial-1__env", directory=tmp_path)
        writer.start()
        await asyncio.sleep(0.05)
        writer.update(episode_id="ep-1", deadline_unix=123.0)
        (live,) = read_all(tmp_path)
        assert (live.episode_id, live.closed) == ("ep-1", False)
        await writer.stop(closed=True)

    asyncio.run(scenario())
    (record,) = read_all(tmp_path)
    assert record.closed and record.sandbox_name == "trial-1__env"
    (tmp_path / "junk.json").write_text("{not json")
    assert len(read_all(tmp_path)) == 1


def test_host_fallback_waits_on_jobs_and_reads_llm_seconds() -> None:
    """The fallbacks (when `nas hook` fails in the sandbox) use the hook's rules from the host:
    the episode's LLM seconds and a backoff that ends when a job finishes (fairness-r1 F3)."""
    import asyncio
    import json

    import httpx

    seen: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append((request.url.path, payload))
        assert request.headers["authorization"] == "Bearer nbk_k"
        if request.url.path.endswith("/llm_seconds"):
            return httpx.Response(200, json={"llm_seconds": 12.5})
        return httpx.Response(200, json={"finished": [{"job_id": "j-1"}], "pending": []})

    host = co.HostNas("https://proxy.example", "nbk_k", httpx.MockTransport(handler))
    assert asyncio.run(host.llm_seconds(100.0)) == 12.5
    waited, woke = asyncio.run(host.backoff_wait(240.0))
    assert woke and waited < 5
    assert seen == [
        ("/nas/v1/llm_seconds", {"since": 100.0}),
        ("/nas/v1/wait", {"all": False, "timeout": 55}),
    ]

    def down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    broken = co.HostNas("https://proxy.example", "nbk_k", httpx.MockTransport(down))
    assert asyncio.run(broken.llm_seconds(0.0)) is None
    _, woke = asyncio.run(broken.backoff_wait(60.0, sleep=fake_sleep))
    assert not woke and len(slept) == 1 and 59 < slept[0] <= 60


def test_host_nas_reads_last_llm_failed_and_the_brokers_seconds_left() -> None:
    """fairness-r3 FR3-2 / FR3-10: the host fallbacks read the gateway's outage answer, and the
    native loop asks the broker's clock before it resumes a CLI near the deadline."""
    import asyncio
    import json

    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        json.loads(request.content)
        if request.url.path.endswith("/llm_seconds"):
            return httpx.Response(200, json={"llm_seconds": 2.0, "last_llm_failed": True})
        return httpx.Response(200, json={"seconds_left": 95.5})

    host = co.HostNas("https://proxy.example", "nbk_k", httpx.MockTransport(handler))
    assert asyncio.run(host.llm_status(1.0)) == (2.0, True)
    assert asyncio.run(host.seconds_left()) == 95.5

    def down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    broken = co.HostNas("https://proxy.example", "nbk_k", httpx.MockTransport(down))
    assert asyncio.run(broken.llm_status(1.0)) == (None, None)
    assert asyncio.run(broken.seconds_left()) is None
    assert co.error_exit(None) and co.error_exit(1) and co.error_exit(137)
    assert not any(co.error_exit(c) for c in (0, 124, 130, 143))
    assert "after failed model calls" in co.resume_prefix("Codex", "exit code 1", True)
