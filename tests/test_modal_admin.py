"""ModalEpisodeAdmin (Harbor's `make_admin("modal")`) against an in-process broker."""

from __future__ import annotations

import asyncio
from typing import Any

import modal.exception
import pytest

from nasbench.agents.admin import EpisodeRequest
from nasbench.agents.admin_modal import ModalEpisodeAdmin
from nasbench.broker.testing import Harness


class BrokerRemote:
    """Stands in for `Broker().admin_op.remote`; can fail the first N calls transiently."""

    def __init__(self, failures: int = 0) -> None:
        self.harness = Harness()
        self.failures = failures
        self.calls: list[str] = []

    async def aio(self, op: str, payload: dict[str, Any]) -> Any:
        self.calls.append(op)
        if self.failures:
            self.failures -= 1
            raise modal.exception.ConnectionError("api unavailable")
        return await asyncio.to_thread(self.harness.broker.admin_op, op, payload)


def _request(slots: int = 2) -> EpisodeRequest:
    return EpisodeRequest(
        task="minparams",
        wallclock_sec=3600,
        slots=slots,
        label="codex:openai/gpt-6-luna",
        model="gpt-6-luna",
        route="openai",
        effort="high",
        idempotency_key="trial-1",
    )


async def test_create_retry_and_close() -> None:
    remote = BrokerRemote()
    admin = ModalEpisodeAdmin(remote, backoff_s=0)
    first = await admin.create_episode(_request())
    again = await admin.create_episode(_request())  # a retried setup: same episode, new key
    assert again.episode_id == first.episode_id and again.agent_key != first.agent_key
    assert first.agent_key.startswith("nbk_") and first.deadline_unix > 0
    closed = await admin.close_episode(first.episode_id, "deadline")
    assert closed["episode_id"] == first.episode_id and closed["close_reason"] == "deadline"
    assert (await admin.close_episode(first.episode_id, "deadline"))["status"] == "closed"


async def test_refusals_raise_with_the_broker_message() -> None:
    admin = ModalEpisodeAdmin(BrokerRemote(), backoff_s=0)
    with pytest.raises(RuntimeError, match=r"admin create_episode failed \(409\): admission"):
        await admin.create_episode(_request(slots=64))
    with pytest.raises(RuntimeError, match=r"\(404\)"):
        await admin.close_episode("ep-missing", "error")


async def test_transient_modal_errors_are_retried() -> None:
    remote = BrokerRemote(failures=2)
    admin = ModalEpisodeAdmin(remote, backoff_s=0)
    episode = await admin.create_episode(_request())
    assert episode.episode_id and remote.calls == ["create_episode"] * 3

    always_down = BrokerRemote(failures=100)
    with pytest.raises(modal.exception.ConnectionError):
        await ModalEpisodeAdmin(always_down, backoff_s=0).close_episode("ep-1", "error")


async def test_a_broker_being_replaced_is_waited_out() -> None:
    """A deposed broker answers 503 (INFRA-5); create/close are idempotent, so they are retried
    until the new broker answers, and give up with the broker's message after the wait."""
    remote = BrokerRemote()
    replies: list[dict[str, Any]] = [
        {"ok": False, "status": 503, "error": "broker is being replaced; retry"}
    ] * 2

    class Replacing:
        async def aio(self, op: str, payload: dict[str, Any]) -> Any:
            if replies:
                return replies.pop()
            return await remote.aio(op, payload)

    admin = ModalEpisodeAdmin(Replacing(), backoff_s=0)
    episode = await admin.create_episode(_request())
    assert episode.episode_id and not replies and remote.calls == ["create_episode"]

    class Down:
        async def aio(self, op: str, payload: dict[str, Any]) -> Any:
            return {"ok": False, "status": 503, "error": "broker is being replaced; retry"}

    with pytest.raises(RuntimeError, match=r"\(503\): broker is being replaced"):
        await ModalEpisodeAdmin(Down(), backoff_s=0, replacing_wait_s=0).close_episode("e", "error")
