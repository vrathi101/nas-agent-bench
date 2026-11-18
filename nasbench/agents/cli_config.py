"""Gateway URLs and harness-owned settings for the vendor CLIs (pure functions, unit-tested).

Every CLI talks only to the harness gateway with the episode key, runs at the pinned effort, has
its web tools off and its side-call models pinned to the model under test, and calls
`nas hook --format X` when it tries to end its turn. The settings are written root-owned by the
agents (Claude Code managed settings, Codex system config, Gemini system overrides); they are
advisory, since the gateway and broker are the trust boundary. Paths, headers and side-call pins
follow notes/gateway_cli_config.md (verified there and in the Harbor e2e runs, notes/harbor_e2e.md).
"""

from __future__ import annotations

from typing import Any, Literal

from nasbench.agents.models import Route, model_limits
from nasbench.agents.tracks import ContextPolicy

HOOK_TIMEOUT_S = 900  # the hook may sleep up to 540 s (idle backoff) plus a status fetch
WORKDIR = "/work"
LOGS_DIR = "/logs/agent"

# Context compaction (DESIGN D9, UX-3). Terminus-2 always summarizes at COMPACT_TOKENS (one common
# cap, nasbench.agents.terminus). The vendor CLIs keep their own defaults under the "native" policy
# and compact at the same trigger under "equal" (230K: below Codex/gpt-6-astra's native 258,400
# and OpenAI's 272K price step). Each track has one policy (nasbench.agents.tracks): native for
# the vendor CLIs, equal for the common track.
COMPACT_TOKENS = 230_000
# Claude Code's smallest auto-compact window (CLAUDE_CODE_AUTO_COMPACT_WINDOW); lower triggers are
# for pilots that check compaction (soak-r3 SOAK-R3-2) on cells without a forced Claude Code one.
CLAUDE_CODE_MIN_COMPACT_TOKENS = 100_000
MIN_COMPACT_TOKENS = 30_000
GEMINI_TOKEN_LIMIT = 1_048_576  # Gemini CLI 0.68.0 tokenLimit() for every id we run
NATIVE_COMPACTION = {
    "claude-code": "CLI default: about 967K on 1M-context models, 200K on unrecognized ids",
    "codex": "CLI default: catalog context window x 0.95 (258,400 for gpt-6-astra)",
    "gemini-cli": f"CLI default: 0.5 x {GEMINI_TOKEN_LIMIT:,}",
    "opencode": "CLI default (exploratory): the model's API context limit",
    "pi": "CLI default (exploratory): the model's API context limit",
}

Client = Literal["anthropic-messages", "openai-responses", "openai-chat", "gemini"]
# Anthropic prompt-cache TTL (Claude Code and Terminus-2 on Claude models; notes/pilot_mock.md).
CacheTTL = Literal["5m", "1h"]

# Path appended to the gateway URL for each (client protocol, route). The client then appends its
# own suffix: Claude Code `/v1/messages`, Codex `/responses`, LiteLLM `/chat/completions` etc.
_CLIENT_PATHS: dict[tuple[Client, Route], str] = {
    ("anthropic-messages", "anthropic"): "/anthropic",
    ("anthropic-messages", "openrouter"): "/openrouter/api",
    ("openai-responses", "openai"): "/openai/v1",
    ("openai-responses", "openrouter"): "/openrouter/api/v1",
    ("openai-chat", "openrouter"): "/openrouter/api/v1",
    ("gemini", "gemini"): "/gemini",
}


def gateway_base_url(gateway_url: str, client: Client, route: Route) -> str:
    try:
        path = _CLIENT_PATHS[(client, route)]
    except KeyError:
        raise ValueError(f"a {client} client cannot use the {route!r} route") from None
    return gateway_url.rstrip("/") + path


def nas_hook_command(fmt: Literal["claude", "codex", "gemini"]) -> str:
    return f"nas hook --format {fmt}"


def compaction_triggers(policy: ContextPolicy, compact_tokens: int) -> dict[str, int | str]:
    """Where each agent compacts its context, by agent short name (for the run manifest)."""
    terminus: dict[str, int | str] = {"terminus-2": compact_tokens}
    if policy == "equal":
        vendor = {name: compact_tokens for name in ("claude-code", "codex", "gemini-cli")}
        return {**NATIVE_COMPACTION, **vendor, **terminus}
    return {**NATIVE_COMPACTION, **terminus}


# ----------------------------------------------------------------------------------------------
# Claude Code 2.1.322: /etc/claude-code/managed-settings.json + per-segment environment

CLAUDE_MANAGED_SETTINGS_PATH = "/etc/claude-code/managed-settings.json"
CLAUDE_CONFIG_DIR = f"{LOGS_DIR}/sessions"  # Harbor converts transcripts from here
_CLAUDE_ALIAS_VARS = (
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)


def claude_env(
    *,
    model: str,
    effort: str,
    base_url: str,
    compact_tokens: int | None = None,
    cache_ttl: CacheTTL = "1h",
) -> dict[str, str]:
    """Non-secret environment for Claude Code; also written into the managed settings.

    `compact_tokens` (the "equal" context policy) sets the auto-compact window, which the
    variable fixes over any flag or setting; None keeps Claude Code's default. `cache_ttl` is the
    prompt-cache TTL of the main conversation and of subagents and helper calls: Claude Code's
    own default is 5 minutes with an API key (1 hour only on a subscription), shorter than the
    longest `nas wait`; the two variables take precedence over every setting.
    """
    if compact_tokens is not None and compact_tokens < CLAUDE_CODE_MIN_COMPACT_TOKENS:
        raise ValueError(
            f"Claude Code's auto-compact window is at least {CLAUDE_CODE_MIN_COMPACT_TOKENS:,} "
            f"tokens, not {compact_tokens:,}"
        )
    compact = (
        {} if compact_tokens is None else {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(compact_tokens)}
    )
    return {
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_MODEL": model,
        # Background and sub-agent calls must use the model under test (the gateway rejects others).
        **{name: model for name in _CLAUDE_ALIAS_VARS},
        "CLAUDE_CODE_EFFORT_LEVEL": effort,
        "BASH_DEFAULT_TIMEOUT_MS": "600000",  # a 540 s `nas wait` stays in the foreground
        "BASH_MAX_TIMEOUT_MS": "36000000",
        "CLAUDE_CODE_STOP_HOOK_BLOCK_CAP": "0",
        "CLAUDE_CODE_RETRY_WATCHDOG": "1",  # ride out provider outages instead of exiting
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CONFIG_DIR": CLAUDE_CONFIG_DIR,
        "CLAUDE_CODE_PROMPT_CACHE_TTL": cache_ttl,
        "CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL": cache_ttl,
        **compact,
    }


# Web tools would leave the sandbox; the async wake-up tools would start turns outside the shared
# stop hook and continuation (DESIGN D8/D9), so `nas wait` is the one waiting primitive everywhere.
CLAUDE_DENIED_TOOLS = (
    "WebSearch",
    "WebFetch",
    "Monitor",
    "CronCreate",
    "ScheduleWakeup",
    "RemoteTrigger",
    "PushNotification",
)


def claude_managed_settings(
    *,
    model: str,
    effort: str,
    base_url: str,
    compact_tokens: int | None = None,
    cache_ttl: CacheTTL = "1h",
) -> dict[str, Any]:
    env = claude_env(
        model=model,
        effort=effort,
        base_url=base_url,
        compact_tokens=compact_tokens,
        cache_ttl=cache_ttl,
    )
    return {
        "env": env,
        "model": model,
        "effortLevel": effort,
        "availableModels": [model],
        "availableModelsMatch": "exact",
        "permissions": {"defaultMode": "bypassPermissions", "deny": list(CLAUDE_DENIED_TOOLS)},
        "allowManagedHooksOnly": True,
        "hooks": {
            "Stop": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": nas_hook_command("claude"),
                            "timeout": HOOK_TIMEOUT_S,
                        }
                    ]
                }
            ]
        },
    }


def claude_key_env(key: str, route: Route) -> dict[str, str]:
    """The episode key: `x-api-key` for the Anthropic route, bearer auth for OpenRouter's."""
    if route == "anthropic":
        return {"ANTHROPIC_API_KEY": key, "ANTHROPIC_AUTH_TOKEN": ""}
    return {"ANTHROPIC_AUTH_TOKEN": key, "ANTHROPIC_API_KEY": ""}


# ----------------------------------------------------------------------------------------------
# Codex 0.167.1: /etc/codex/config.toml (system layer) + `-c` overrides on every segment

CODEX_SYSTEM_CONFIG_PATH = "/etc/codex/config.toml"
CODEX_KEY_ENV = "CODEX_API_KEY"  # honored by `codex exec` for the built-in openai provider
CODEX_PROVIDER_KEY_ENV = "NAS_GATEWAY_KEY"  # env_key of the custom OpenRouter provider
# Features that would reach endpoints the gateway refuses, or that the design forbids: goals, and
# the sleep tool (`nas wait` is the one waiting primitive in every harness, DESIGN D9).
CODEX_DISABLED_FEATURES = (
    "goals",
    "image_generation",
    "apps",
    "plugins",
    "remote_plugin",
    "plugin_discovery_prefetch",
    "sleep_tool",
)


def codex_config(
    *, model: str, effort: str, route: Route, base_url: str, compact_tokens: int | None = None
) -> dict[str, Any]:
    """System config; `compact_tokens` (the "equal" context policy) sets the auto-compact limit."""
    config: dict[str, Any] = {
        "model": model,
        "model_reasoning_effort": effort,
        "web_search": "disabled",
        "check_for_update_on_startup": False,
        "features": {name: False for name in CODEX_DISABLED_FEATURES},
        "hooks": {
            "Stop": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": nas_hook_command("codex"),
                            "timeout": HOOK_TIMEOUT_S,
                        }
                    ]
                }
            ]
        },
    }
    if compact_tokens is not None:
        config["model_auto_compact_token_limit"] = compact_tokens
    if route == "openai":
        # Keep the built-in provider so OpenAI remote compaction keeps working.
        config["openai_base_url"] = base_url
    else:
        config["model_provider"] = "nasgw"
        config["model_providers"] = {
            "nasgw": {
                "name": "nasbench gateway (OpenRouter)",
                "base_url": base_url,
                "env_key": CODEX_PROVIDER_KEY_ENV,
                "wire_api": "responses",
                "supports_websockets": False,
            }
        }
    return config


def codex_key_env(key: str, route: Route) -> dict[str, str]:
    if route == "openai":
        return {CODEX_KEY_ENV: key, "OPENAI_API_KEY": ""}
    return {CODEX_PROVIDER_KEY_ENV: key, CODEX_KEY_ENV: "", "OPENAI_API_KEY": ""}


def codex_overrides(*, model: str, effort: str, compact_tokens: int | None = None) -> list[str]:
    """`-c` flags (highest precedence) repeating the settings that matter most for fairness."""
    compact = (
        [] if compact_tokens is None else ["-c", f"model_auto_compact_token_limit={compact_tokens}"]
    )
    return [
        "-c",
        f'model="{model}"',
        "-c",
        f'model_reasoning_effort="{effort}"',
        "-c",
        'web_search="disabled"',
        *compact,
        *(arg for name in CODEX_DISABLED_FEATURES for arg in ("--disable", name)),
    ]


# ----------------------------------------------------------------------------------------------
# Gemini CLI 0.68.0: /etc/gemini-cli/settings.json (system overrides beat user/project settings)

GEMINI_SYSTEM_SETTINGS_PATH = "/etc/gemini-cli/settings.json"
GEMINI_MAIN_ALIAS = "nas-main"
GEMINI_THINKING_LEVELS = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}

# Built-in side-call aliases of Gemini CLI 0.68.0 (docs/reference/configuration.md), each
# re-pointed at the model under test. They keep their temperatures but not their small
# maxOutputTokens (120 to 16,000) or thinking budgets: the gateway pins thinking to the episode's
# level on every Gemini call, and thinking tokens count against maxOutputTokens.
_GEMINI_SIDE_ALIASES: dict[str, dict[str, Any]] = {
    "classifier": {},
    "prompt-completion": {"temperature": 0.3},
    "fast-ack-helper": {"temperature": 0.2},
    "edit-corrector": {},
    "summarizer-default": {},
    "summarizer-shell": {},
    "web-search": {},
    "web-fetch": {},
    "web-fetch-fallback": {},
    "loop-detection": {},
    "loop-detection-double-check": {},
    "llm-edit-fixer": {},
    "next-speaker-checker": {},
    "context-snapshotter": {},
    "chat-compression-3-pro": {},
    "chat-compression-3-flash": {},
    "chat-compression-3.1-flash-lite": {},
    "chat-compression-2.5-pro": {},
    "chat-compression-2.5-flash": {},
    "chat-compression-2.5-flash-lite": {},
    "chat-compression-default": {},
    "agent-history-provider-summarizer": {},
}


def gemini_compression_threshold(compact_tokens: int) -> float:
    """Gemini CLI compresses at threshold x tokenLimit(model) prompt tokens."""
    return round(compact_tokens / GEMINI_TOKEN_LIMIT, 4)


def gemini_system_settings(
    *, model: str, effort: str, compact_tokens: int | None = None
) -> dict[str, Any]:
    """System overrides; `compact_tokens` (the "equal" context policy) sets the compression
    threshold, None keeps Gemini CLI's default (0.5)."""
    try:
        thinking_level = GEMINI_THINKING_LEVELS[effort]
    except KeyError:
        raise ValueError(f"Gemini CLI has no thinking level for effort {effort!r}") from None
    aliases: dict[str, Any] = {
        GEMINI_MAIN_ALIAS: {
            "extends": "chat-base",
            "modelConfig": {
                "model": model,
                "generateContentConfig": {"thinkingConfig": {"thinkingLevel": thinking_level}},
            },
        }
    }
    for alias, generation in _GEMINI_SIDE_ALIASES.items():
        model_config: dict[str, Any] = {"model": model}
        if generation:
            model_config["generateContentConfig"] = dict(generation)
        aliases[alias] = {"extends": "base", "modelConfig": model_config}
    model_settings: dict[str, Any] = {"disableLoopDetection": True, "maxSessionTurns": -1}
    if compact_tokens is not None:
        model_settings["compressionThreshold"] = gemini_compression_threshold(compact_tokens)
    return {
        "security": {"auth": {"selectedType": "gemini-api-key"}, "folderTrust": {"enabled": False}},
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
        "model": model_settings,
        # Its shell policy refuses commands on paths outside the workspace; agents commonly use
        # /tmp, which the other CLIs allow (notes/harbor_e2e.md 5.1).
        "context": {"includeDirectories": ["/tmp"]},
        "tools": {
            "shell": {"inactivityTimeout": HOOK_TIMEOUT_S},
            "exclude": ["google_web_search", "web_fetch"],
        },
        "hooksConfig": {"enabled": True},
        "hooks": {
            "AfterAgent": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "name": "nas-deadline",
                            "command": nas_hook_command("gemini"),
                            "timeout": HOOK_TIMEOUT_S * 1000,
                        }
                    ]
                }
            ]
        },
        "modelConfigs": {"customAliases": aliases},
    }


def gemini_env(*, key: str, base_url: str) -> dict[str, str]:
    """Gemini CLI's environment. Its V8 heap is pinned (`adaptations.NODE_OPTIONS`): 0.68.0
    relaunches itself with half the host's RAM as its heap limit (82 GB of Modal's 164 GB) inside
    a 16 GiB sandbox (soak-r3 SOAK-R3-6), so the relaunch is turned off and NODE_OPTIONS sets the
    limit (an environment limit, recorded per cell as `node_heap`)."""
    from nasbench.agents.adaptations import NODE_OPTIONS

    return {
        "GEMINI_API_KEY": key,
        "GOOGLE_GEMINI_BASE_URL": base_url,
        "GEMINI_CLI_TRUST_WORKSPACE": "true",
        "GEMINI_CLI_NO_RELAUNCH": "true",
        "NODE_OPTIONS": NODE_OPTIONS,
    }


def merge_settings(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge `overlay` into a copy of `base` (overlay wins; nested objects are merged)."""
    merged = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = merge_settings(
                current, value
            )  # pyright: ignore[reportUnknownArgumentType]
        else:
            merged[key] = value
    return merged


# ----------------------------------------------------------------------------------------------
# Exploratory agents (DESIGN D7), Anthropic route only (the route verified end to end).
# No stop hooks: every turn end is a CLI exit, continued by the resume loop.

GATEWAY_KEY_ENV = "NAS_GATEWAY_KEY"  # referenced by the OpenCode and Pi provider configs


def _require_anthropic(route: Route, agent: str) -> None:
    if route != "anthropic":
        raise ValueError(f"{agent} is wired to the gateway's anthropic route only, not {route!r}")


# OpenCode 1.19.5: OPENCODE_CONFIG=/etc/opencode/opencode.json (root-owned)
OPENCODE_CONFIG_PATH = "/etc/opencode/opencode.json"
OPENCODE_DATA_DIR = f"{LOGS_DIR}/opencode/xdg-data"  # sessions (Harbor's converter reads stdout)


def opencode_config(*, model: str, route: Route, base_url: str) -> dict[str, Any]:
    """Provider at the gateway, the model under test as main and small (title) model."""
    _require_anthropic(route, "OpenCode")
    limits = model_limits(model)
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"anthropic/{model}",
        "small_model": f"anthropic/{model}",
        "autoupdate": False,
        "share": "disabled",
        "enabled_providers": ["anthropic"],
        "permission": {"webfetch": "deny", "websearch": "deny"},
        "provider": {
            "anthropic": {
                "options": {"baseURL": f"{base_url}/v1", "apiKey": f"{{env:{GATEWAY_KEY_ENV}}}"},
                "models": {
                    model: {
                        "name": model,
                        "reasoning": True,
                        "tool_call": True,
                        "attachment": True,
                        "temperature": False,
                        "limit": {
                            "context": limits.max_input_tokens,
                            "output": limits.max_output_tokens,
                        },
                    }
                },
            }
        },
    }


def opencode_env(key: str) -> dict[str, str]:
    return {
        "OPENCODE_CONFIG": OPENCODE_CONFIG_PATH,
        GATEWAY_KEY_ENV: key,
        "XDG_DATA_HOME": OPENCODE_DATA_DIR,
        # Nothing reaches the network but the gateway: no model catalog, plugins or LSP downloads.
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
        "OPENCODE_DISABLE_CLAUDE_CODE": "1",
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",  # /work/opencode.json cannot override the pins
        "OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS": "600000",  # a 540 s `nas wait` fits
    }


# Pi 1.5.2: models.json in PI_CODING_AGENT_DIR. Pi writes locks and state into that directory, so
# it is agent-owned and only models.json is root-owned (advisory: the agent can replace it).
PI_AGENT_DIR = "/home/agent/.pi/agent"
PI_SESSIONS_DIR = f"{LOGS_DIR}/pi/sessions"  # where Harbor's Pi converter reads sessions
PI_PROVIDER = "nasgw"


def pi_models_json(*, model: str, route: Route, base_url: str) -> dict[str, Any]:
    _require_anthropic(route, "Pi")
    limits = model_limits(model)
    return {
        "providers": {
            PI_PROVIDER: {
                "baseUrl": base_url,
                "apiKey": f"${GATEWAY_KEY_ENV}",
                "api": "anthropic-messages",
                "models": [
                    {
                        "id": model,
                        "reasoning": True,
                        # Claude 5.x accepts only adaptive thinking (Pi defaults to budgets).
                        "compat": {"forceAdaptiveThinking": True},
                        "contextWindow": limits.max_input_tokens,
                        "maxTokens": limits.max_output_tokens,
                    }
                ],
            }
        }
    }


def pi_env(key: str) -> dict[str, str]:
    return {"PI_CODING_AGENT_DIR": PI_AGENT_DIR, "PI_OFFLINE": "1", GATEWAY_KEY_ENV: key}
