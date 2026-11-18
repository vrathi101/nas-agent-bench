"""EpisodeAdmin over Modal RPC to the deployed broker (`Broker.admin_op` on app "nasbench").

`make_admin("modal")` builds `ModalEpisodeAdmin()`. Calls are async (`.remote.aio`), so many
trials can share one instance. Both ops are idempotent on the broker side (create by
idempotency key with key rotation, close by episode id), so transient Modal API errors are
retried a few times, and a broker being replaced (503 during a redeploy or a restart) is retried
for up to REPLACING_WAIT_S; a refused op raises RuntimeError with the broker's status and message.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Protocol

import modal
import modal.exception

from nasbench.agents.admin import AdminError, Episode, EpisodeRequest
from nasbench.modal_support.names import APP_NAME, BROKER_CLASS

ATTEMPTS = 4
BACKOFF_S = 2.0
REPLACING_WAIT_S = 120.0  # a deposed broker drains and a new one starts in about 20-60 s
TRANSIENT = (
    modal.exception.ConnectionError,
    modal.exception.InternalFailure,
    modal.exception.ServiceError,
    modal.exception.TimeoutError,
)


class AdminRemote(Protocol):
    """`Broker().admin_op.remote` (only its async form is used)."""

    async def aio(self, op: str, payload: dict[str, Any]) -> Any: ...


class ModalEpisodeAdmin:
    def __init__(
        self,
        remote: AdminRemote | None = None,
        *,
        backoff_s: float = BACKOFF_S,
        replacing_wait_s: float = REPLACING_WAIT_S,
    ) -> None:
        self._remote = remote if remote is not None else _deployed_admin_op()
        self._backoff_s = backoff_s
        self._replacing_wait_s = replacing_wait_s

    async def create_episode(self, request: EpisodeRequest) -> Episode:
        response = await self._call("create_episode", request.payload())
        return Episode.from_response(response, request.key_split)

    async def close_episode(self, episode_id: str, reason: str) -> dict[str, Any]:
        return await self._call("close_episode", {"episode_id": episode_id, "reason": reason})

    async def _call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        deadline = time.monotonic() + self._replacing_wait_s
        envelope = await self._send(op, payload)
        while _replacing(envelope) and time.monotonic() < deadline:
            await asyncio.sleep(self._backoff_s)
            envelope = await self._send(op, payload)
        if not isinstance(envelope, dict):
            raise RuntimeError(f"admin {op}: broker returned {type(envelope).__name__}")
        if not envelope.get("ok"):
            status, error = envelope.get("status"), envelope.get("error")
            code = status if isinstance(status, int) else None
            raise AdminError(f"admin {op} failed ({status}): {error}", code)
        return dict(envelope["result"])

    async def _send(self, op: str, payload: dict[str, Any]) -> Any:
        for attempt in range(ATTEMPTS - 1):
            try:
                return await self._remote.aio(op, payload)
            except TRANSIENT:
                await asyncio.sleep(self._backoff_s * 2**attempt)
        return await self._remote.aio(op, payload)


def _replacing(envelope: Any) -> bool:
    """The broker answered "being replaced; retry" (a deposed container, nasbench.modal_support
    .service.DEPOSED)."""
    return isinstance(envelope, dict) and not envelope.get("ok") and envelope.get("status") == 503


def _deployed_admin_op() -> AdminRemote:
    return modal.Cls.from_name(APP_NAME, BROKER_CLASS)().admin_op.remote
