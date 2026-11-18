"""Episode admin clients, including the HTTP client against the broker devserver in-process."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from nasbench.agents.admin import (
    EpisodeRequest,
    FakeEpisodeAdmin,
    HttpEpisodeAdmin,
    make_admin,
)
from nasbench.broker.devserver import create_app
from nasbench.broker.testing import Harness


def _request(key: str = "trial-abc", slots: int = 2) -> EpisodeRequest:
    return EpisodeRequest(
        task="minparams",
        wallclock_sec=3600,
        slots=slots,
        label="claude-code:anthropic/claude-haiku-5-5",
        model="claude-haiku-5-5",
        route="anthropic",
        effort="high",
        idempotency_key=key,
        meta={"agent": "claude-code"},
    )


def test_http_admin_against_the_devserver() -> None:
    harness = Harness()
    transport = httpx.ASGITransport(app=create_app(harness.broker))
    admin = HttpEpisodeAdmin("http://devserver", transport=transport)

    async def scenario() -> None:
        first = await admin.create_episode(_request())
        assert first.agent_key.startswith("nbk_")
        assert first.deadline_unix == pytest.approx(harness.clock() + 3600)
        assert "agent_key" not in repr(first) and first.agent_key not in repr(first)
        # A retried setup (same trial name) gets the same episode with a fresh key.
        again = await admin.create_episode(_request())
        assert again.episode_id == first.episode_id and again.agent_key != first.agent_key
        # admission control: 16 GPUs (D10 since 2026-11-16; 2 + 15 > 16)
        with pytest.raises(RuntimeError, match="HTTP 409"):
            await admin.create_episode(_request("trial-big", slots=15))
        closed = await admin.close_episode(first.episode_id, "deadline")
        assert closed["episode_id"] == first.episode_id
        await admin.close_episode(first.episode_id, "deadline")  # idempotent

    asyncio.run(scenario())


def test_fake_admin_is_idempotent() -> None:
    admin = FakeEpisodeAdmin()

    async def scenario() -> None:
        first = await admin.create_episode(_request())
        assert (await admin.create_episode(_request())).episode_id == first.episode_id
        assert (await admin.create_episode(_request("other"))).episode_id != first.episode_id
        await admin.close_episode(first.episode_id, "deadline")
        await admin.close_episode(first.episode_id, "error")
        assert admin.closed == {first.episode_id: "deadline"}

    asyncio.run(scenario())


def test_make_admin() -> None:
    assert isinstance(make_admin("fake"), FakeEpisodeAdmin)
    assert isinstance(make_admin("http://127.0.0.1:8790"), HttpEpisodeAdmin)
    with pytest.raises(ValueError, match="unknown admin"):
        make_admin("ssh://box")


def test_the_orphan_scan_covers_the_apps_of_recent_heartbeats() -> None:
    """soak-r3 SOAK-R3-9: orphans were looked for only in nasbench-agents, so dev and pilot
    batches (their own nasbench-dev-* apps) had no coverage."""
    import time

    from nasbench.agents.heartbeat import Heartbeat
    from nasbench.agents.reaper import ORPHAN_APP_HORIZON_S, orphan_apps

    now = time.time()

    def beat(app: str | None, age: float) -> Heartbeat:
        return Heartbeat(
            trial_name="t",
            sandbox_name="t__env",
            episode_id=None,
            deadline_unix=None,
            host="h",
            pid=1,
            updated_unix=now - age,
            sandbox_app=app,
        )

    records = [
        beat("nasbench-dev-harden-r3-trials", 60.0),
        beat("nasbench-agents", 10.0),
        beat("nasbench-dev-old-trials", ORPHAN_APP_HORIZON_S + 1),
        beat(None, 5.0),
    ]
    assert orphan_apps("nasbench-agents", records, now) == [
        "nasbench-agents",
        "nasbench-dev-harden-r3-trials",
    ]
