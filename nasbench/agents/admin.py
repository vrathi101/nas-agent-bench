"""Host-side episode administration for the Harbor agents.

An agent creates its episode in `setup()` (idempotent by trial name) and closes it exactly once
when its run ends for any reason. Three implementations:

- `HttpEpisodeAdmin`: the broker devserver's `/admin/<op>` routes (local development).
- `FakeEpisodeAdmin`: in-memory, for unit tests and offline plumbing runs (no broker).
- the Modal-RPC implementation in `nasbench.agents.admin_modal` (deployed broker).

`make_admin(spec)` picks one from a short string so Harbor agent kwargs can select it.
"""

from __future__ import annotations

import importlib
import os
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

import httpx

ADMIN_TOKEN_ENV = "NASBENCH_ADMIN_TOKEN"


class AdminError(RuntimeError):
    """The broker refused an admin op; `status` is its HTTP-style code (404: unknown episode)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class EpisodeRequest:
    """Arguments of the broker's `create_episode` admin op (DESIGN section 5).

    `rotate_key` is always set: a repeated idempotency key (a retried setup) returns the same open
    episode with a fresh key, since the broker never re-issues an old one. `key_split` asks for
    two keys (the common track; hardening key split): a sandbox key for the nas routes only and
    an LLM-only key for the Harbor host's model calls. It is sent only when set, so a combined
    request is the same payload as before the split.
    """

    task: str
    wallclock_sec: int
    slots: int
    label: str
    model: str
    route: str
    effort: str
    idempotency_key: str
    meta: dict[str, Any] = field(default_factory=lambda: {})
    key_split: bool = False

    def payload(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "wallclock_sec": self.wallclock_sec,
            "slots": self.slots,
            "label": self.label,
            "model": self.model,
            "route": self.route,
            "effort": self.effort,
            "meta": self.meta,
            "idempotency_key": self.idempotency_key,
            "rotate_key": True,
            **({"key_split": True} if self.key_split else {}),
        }


@dataclass(frozen=True)
class Episode:
    """What the agent needs from a created episode. Both keys are secrets: never log them.

    `agent_key` goes to the sandbox (`/etc/nas/env`): a combined key, or with split keys the
    nas-only one. `llm_key` (split keys only, else None) is the LLM-only key of the Harbor host's
    model calls: it stays in the host process's memory and is never written into the sandbox,
    a file or a log (hardening key split)."""

    episode_id: str
    agent_key: str = field(repr=False)
    deadline_utc: datetime
    llm_key: str | None = field(default=None, repr=False)

    @property
    def deadline_unix(self) -> float:
        return self.deadline_utc.timestamp()

    @classmethod
    def from_response(cls, response: dict[str, Any], key_split: bool = False) -> Episode:
        """The episode from a create_episode answer; with `key_split` it must carry both keys
        (an answer without the LLM-only key, e.g. from a broker that predates the split, is an
        error: the harness never falls back to giving the sandbox a model key)."""
        if not response.get("agent_key"):
            raise RuntimeError(f"episode {response.get('episode_id')} came back without a key")
        if key_split and not response.get("llm_key"):
            raise RuntimeError(
                f"episode {response.get('episode_id')} came back without its LLM-only key "
                "(split keys requested; is the deployed broker older than the key split?)"
            )
        deadline = datetime.fromisoformat(str(response["deadline_utc"]).replace("Z", "+00:00"))
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=UTC)
        return cls(
            episode_id=str(response["episode_id"]),
            agent_key=str(response["agent_key"]),
            deadline_utc=deadline.astimezone(UTC),
            llm_key=str(response["llm_key"]) if key_split else None,
        )


class EpisodeAdmin(Protocol):
    """Admin operations the Harbor host needs. Implementations must be safe to call concurrently."""

    async def create_episode(self, request: EpisodeRequest) -> Episode:
        """Create (or, for a repeated idempotency key, return) the episode."""
        ...

    async def close_episode(self, episode_id: str, reason: str) -> dict[str, Any]:
        """Lock the final, cancel the episode's jobs and revoke its keys. Idempotent."""
        ...


class HttpEpisodeAdmin:
    """Client for the broker devserver (`nasbench.broker.devserver`): `POST {base_url}/admin/<op>`.

    The devserver accepts loopback clients only; a bearer token from `$NASBENCH_ADMIN_TOKEN` is
    sent when set (for a devserver behind an authenticating proxy).
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._base_url = base_url.rstrip("/")
        self._token = token if token is not None else os.environ.get(ADMIN_TOKEN_ENV)
        self._timeout_s = timeout_s
        self._transport = transport  # tests serve the devserver app in-process

    async def _call(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        async with httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport) as client:
            response = await client.post(
                f"{self._base_url}/admin/{op}", json=payload, headers=headers
            )
        if response.status_code >= 400:
            raise AdminError(
                f"admin {op} failed: HTTP {response.status_code} {response.text[:500]}",
                response.status_code,
            )
        body = response.json()
        if not isinstance(body, dict):
            raise RuntimeError(f"admin {op} returned {type(body).__name__}, expected an object")
        return dict(body)  # pyright: ignore[reportUnknownArgumentType]

    async def create_episode(self, request: EpisodeRequest) -> Episode:
        response = await self._call("create_episode", request.payload())
        return Episode.from_response(response, request.key_split)

    async def close_episode(self, episode_id: str, reason: str) -> dict[str, Any]:
        return await self._call("close_episode", {"episode_id": episode_id, "reason": reason})


class FakeEpisodeAdmin:
    """In-memory admin: deadline = creation time + wallclock. For tests and offline plumbing."""

    def __init__(self) -> None:
        self.episodes: dict[str, Episode] = {}
        self.closed: dict[str, str] = {}
        self._by_key: dict[str, str] = {}

    async def create_episode(self, request: EpisodeRequest) -> Episode:
        existing = self._by_key.get(request.idempotency_key)
        if existing is not None:
            return self.episodes[existing]
        episode = Episode(
            episode_id=f"ep-fake-{len(self.episodes) + 1:04d}",
            agent_key=f"nbk_{secrets.token_hex(16)}",
            deadline_utc=datetime.now(UTC) + timedelta(seconds=request.wallclock_sec),
            llm_key=f"nbk_{secrets.token_hex(16)}" if request.key_split else None,
        )
        self.episodes[episode.episode_id] = episode
        self._by_key[request.idempotency_key] = episode.episode_id
        return episode

    async def close_episode(self, episode_id: str, reason: str) -> dict[str, Any]:
        self.closed.setdefault(episode_id, reason)
        return {"episode_id": episode_id, "closed": True, "final": None}


def make_admin(spec: str) -> EpisodeAdmin:
    """`"fake"`, `"modal"` (deployed broker) or an `http(s)://` devserver base URL."""
    if spec == "fake":
        return FakeEpisodeAdmin()
    if spec == "modal":
        # Imported lazily: it needs Modal credentials and the deployed app.
        admin_modal = importlib.import_module("nasbench.agents.admin_modal")
        return admin_modal.ModalEpisodeAdmin()
    if spec.startswith(("http://", "https://")):
        return HttpEpisodeAdmin(spec)
    raise ValueError(f"unknown admin spec {spec!r}: use 'fake', 'modal' or an http(s) URL")
