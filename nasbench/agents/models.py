"""Model names, gateway routes and context limits for the nasbench agents.

A cell's Harbor model name is `<route>/<model>`: the route says which gateway upstream serves it
and `<model>` is the exact id the client sends (and the episode key is bound to), e.g.
`anthropic/claude-opus-5-5`, `openai/gpt-6-astra`, `openrouter/google/gemini-4-carbon`,
`gemini/gemini-4-carbon`. Every model's limits, prices and adapters are in the roster
(`nasbench/roster.toml`).
"""

from __future__ import annotations

from dataclasses import dataclass

from nasbench.roster import ROUTES, Entry, RosterError, Route, roster

__all__ = ["ROUTES", "ModelLimits", "ModelRef", "Route", "model_limits", "roster_entry"]


@dataclass(frozen=True)
class ModelRef:
    route: Route
    model: str

    @classmethod
    def parse(cls, harbor_model_name: str) -> ModelRef:
        route, sep, model = harbor_model_name.partition("/")
        if not sep or not model:
            raise ValueError(f"model name {harbor_model_name!r} must look like <route>/<model>")
        if route not in ROUTES:
            raise ValueError(
                f"unknown route {route!r} in {harbor_model_name!r}; use one of {ROUTES}"
            )
        return cls(route=route, model=model)  # pyright: ignore[reportArgumentType]

    def __str__(self) -> str:
        return f"{self.route}/{self.model}"


@dataclass(frozen=True)
class ModelLimits:
    """A model's prompt limit (the documented input limit, else the context window) and its
    output limit, from the roster."""

    max_input_tokens: int
    max_output_tokens: int


def roster_entry(model: str) -> Entry:
    """The roster entry for a client model id (ValueError if the roster has none)."""
    try:
        return roster().get(model)
    except RosterError as exc:
        raise ValueError(f"{exc}; add it to nasbench/roster.toml") from None


def model_limits(model: str) -> ModelLimits:
    entry = roster_entry(model)
    return ModelLimits(entry.input_limit, entry.max_output)
