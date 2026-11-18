"""CLI settings generation, gateway routes, model refs and batch configs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import toml
import tomllib
from pydantic import ValidationError

from nasbench.agents import cli_config as cc
from nasbench.agents.adaptations import HARNESS_NOTE_TOKENS
from nasbench.agents.batch import (
    AGENT_IMPORT_PATHS,
    RETIRED_TEXT_FIELDS,
    BatchConfig,
    ProtocolTextError,
    TaskText,
    resolve_text,
)
from nasbench.agents.episode import NasOptions
from nasbench.agents.models import ModelLimits, ModelRef, model_limits
from nasbench.agents.terminus import TERMINUS_CONTEXT_CAP, terminus_model_info
from nasbench.agents.tracks import AGENT_TRACKS, TRACK_CONTEXT_POLICY, track_of
from nasbench.gateway.policy import provider_order
from nasbench.gateway.pricing import PRICES
from nasbench.roster import roster
from nasbench.scoring import timing

# Calibrated noise facts of TASK.md (TaskText requires them).
NOISE = {"pair_sd": "0.0110", "pair_sd_lo": "0.0040", "pair_sd_hi": "0.0190", "rerun_sd": "0.0026"}

GW = "https://gw.example.modal.run"


def test_gateway_routes() -> None:
    assert cc.gateway_base_url(GW, "anthropic-messages", "anthropic") == f"{GW}/anthropic"
    assert cc.gateway_base_url(GW + "/", "anthropic-messages", "openrouter") == (
        f"{GW}/openrouter/api"
    )
    assert cc.gateway_base_url(GW, "openai-responses", "openai") == f"{GW}/openai/v1"
    assert cc.gateway_base_url(GW, "gemini", "gemini") == f"{GW}/gemini"
    with pytest.raises(ValueError, match="cannot use"):
        cc.gateway_base_url(GW, "gemini", "openai")


def test_model_ref() -> None:
    ref = ModelRef.parse("openrouter/google/gemini-4-carbon")
    assert (ref.route, ref.model, str(ref)) == (
        "openrouter",
        "google/gemini-4-carbon",
        "openrouter/google/gemini-4-carbon",
    )
    for bad in ("claude-opus-5-5", "bedrock/claude", "anthropic/"):
        with pytest.raises(ValueError):
            ModelRef.parse(bad)
    assert model_limits("gpt-6-astra").max_input_tokens == 922_000
    with pytest.raises(ValueError, match="add it"):
        model_limits("some-unknown-model")


def test_other_lab_model_limits() -> None:
    """The roster's window and reply limit of each pinned endpoint (OpenRouter /endpoints); the
    common track compacts at min(230K, 85% of the window) and caps replies so a prompt at the
    context limit still leaves room for one."""
    assert model_limits("x-ai/grok-4.7") == ModelLimits(500_000, 450_000)
    assert model_limits("moonshotai/kimi-k3.1-pro") == ModelLimits(1_048_576, 943_718)
    nemotron = model_limits("nvidia/nemotron-3-ultra-550b-a55b")
    assert nemotron == ModelLimits(262_144, 16_384)
    info = terminus_model_info(ModelRef("openrouter", "nvidia/nemotron-3-ultra-550b-a55b"))
    # 85% of 262,144 = 222,822, lowered so that 8K + 3 output caps (16,384) + 2 observations
    # (15,000 each since the 2026-11-16 integration) + the harness notes (365) fit (the
    # pre-compaction notice, 2026-11-16), plus the 8,000 free tokens below which Terminus-2 acts
    assert info["max_input_tokens"] == 262_144 - 8_000 - 3 * 16_384 - 30_000 - 365 + 8_000
    assert info["max_output_tokens"] == 16_384
    # The output cap is the room a prompt at 85% of the window leaves (fairness-r1 F1); the
    # trigger then moves earlier so the notice turn and the summary call fit with a full cap.
    qwen = terminus_model_info(ModelRef("openrouter", "qwen/qwen3.8-27b"))
    cap = 262_144 - 230_822
    assert qwen == {**qwen, "max_input_tokens": 137_813, "max_output_tokens": cap}
    o3 = terminus_model_info(ModelRef("openai", "o3"))  # 200K window
    assert (o3["max_input_tokens"], o3["max_output_tokens"]) == (103_635, 22_000)


def test_openrouter_models_have_a_provider_pin_and_a_price() -> None:
    """Every OpenRouter model an agent may run has a gateway provider pin (else every call is a
    400) and a list price (the cost of a call whose billed usage never arrives)."""
    openrouter = [e for e in roster() if "openrouter" in e.routes and e.state != "excluded"]
    assert len(openrouter) >= 80
    for entry in openrouter:
        assert provider_order(entry.id) == list(entry.provider), entry.id
        assert entry.id in PRICES, entry.id


def _only_hook(settings: dict[str, Any], event: str) -> dict[str, Any]:
    (group,) = settings["hooks"][event]
    (hook,) = group["hooks"]
    return hook


def test_claude_managed_settings() -> None:
    settings = cc.claude_managed_settings(
        model="claude-opus-5-5", effort="high", base_url=f"{GW}/anthropic"
    )
    env = settings["env"]
    assert env["ANTHROPIC_BASE_URL"] == f"{GW}/anthropic"
    for name in ("ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL", "ANTHROPIC_MODEL"):
        assert env[name] == "claude-opus-5-5"
    assert env["CLAUDE_CODE_STOP_HOOK_BLOCK_CAP"] == "0"
    assert env["BASH_DEFAULT_TIMEOUT_MS"] == "600000"
    assert env["BASH_MAX_TIMEOUT_MS"] == "36000000"
    assert env["CLAUDE_CODE_EFFORT_LEVEL"] == "high"
    assert env["DISABLE_AUTOUPDATER"] == env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    # Web tools, and the wake-up tools that would start turns outside the shared stop hook.
    assert set(settings["permissions"]["deny"]) == {
        "WebSearch",
        "WebFetch",
        "Monitor",
        "CronCreate",
        "ScheduleWakeup",
        "RemoteTrigger",
        "PushNotification",
    }
    assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env  # native compaction by default
    assert settings["availableModels"] == ["claude-opus-5-5"]
    assert settings["allowManagedHooksOnly"] is True
    hook = _only_hook(settings, "Stop")
    assert hook == {"type": "command", "command": "nas hook --format claude", "timeout": 900}
    # The key never goes into the root-owned file; it is passed per segment.
    assert "nbk_" not in str(settings)
    assert cc.claude_key_env("nbk_x", "anthropic") == {
        "ANTHROPIC_API_KEY": "nbk_x",
        "ANTHROPIC_AUTH_TOKEN": "",
    }
    assert cc.claude_key_env("nbk_x", "openrouter")["ANTHROPIC_AUTH_TOKEN"] == "nbk_x"


def test_codex_config_roundtrips_as_toml() -> None:
    config = cc.codex_config(
        model="gpt-6-astra", effort="high", route="openai", base_url=f"{GW}/openai/v1"
    )
    parsed = tomllib.loads(toml.dumps(config))
    assert parsed["openai_base_url"] == f"{GW}/openai/v1"
    assert "model_provider" not in parsed  # built-in provider keeps remote compaction
    assert parsed["web_search"] == "disabled"
    assert parsed["model_reasoning_effort"] == "high"
    assert parsed["features"]["goals"] is False
    hook = _only_hook(parsed, "Stop")
    assert hook == {"type": "command", "command": "nas hook --format codex", "timeout": 900}
    assert cc.codex_key_env("nbk_x", "openai")["CODEX_API_KEY"] == "nbk_x"


def test_codex_openrouter_provider() -> None:
    config = cc.codex_config(
        model="anthropic/claude-fable-5.2",
        effort="high",
        route="openrouter",
        base_url=f"{GW}/openrouter/api/v1",
    )
    provider = config["model_providers"][config["model_provider"]]
    assert provider["base_url"] == f"{GW}/openrouter/api/v1"
    assert provider["wire_api"] == "responses"
    assert cc.codex_key_env("nbk_x", "openrouter")[provider["env_key"]] == "nbk_x"


def test_codex_overrides_repeat_pins() -> None:
    args = cc.codex_overrides(model="gpt-6-luna", effort="high")
    assert args[:4] == ["-c", 'model="gpt-6-luna"', "-c", 'model_reasoning_effort="high"']
    assert "goals" in args and "--disable" in args
    assert args[args.index("sleep_tool") - 1] == "--disable"  # `nas wait` is the waiting tool
    assert not any("auto_compact" in arg for arg in args)  # native compaction by default


def test_equal_context_policy_sets_every_cli_trigger() -> None:
    """UX-3: under "equal" every harness compacts at about 230K prompt tokens."""
    t = cc.COMPACT_TOKENS
    assert t == 230_000
    env = cc.claude_env(model="claude-opus-5-5", effort="high", base_url=GW, compact_tokens=t)
    assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "230000"
    settings = cc.claude_managed_settings(
        model="claude-opus-5-5", effort="high", base_url=GW, compact_tokens=t
    )
    assert settings["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "230000"

    args = cc.codex_overrides(model="gpt-6-astra", effort="high", compact_tokens=t)
    assert args[args.index("model_auto_compact_token_limit=230000") - 1] == "-c"
    config = cc.codex_config(
        model="gpt-6-astra", effort="high", route="openai", base_url=GW, compact_tokens=t
    )
    assert tomllib.loads(toml.dumps(config))["model_auto_compact_token_limit"] == 230_000

    gemini = cc.gemini_system_settings(model="gemini-4-carbon", effort="high", compact_tokens=t)
    threshold = gemini["model"]["compressionThreshold"]
    assert threshold == 0.2193  # Gemini CLI compresses at threshold x 1,048,576 tokens
    assert abs(threshold * cc.GEMINI_TOKEN_LIMIT - t) < 0.001 * t
    native = cc.gemini_system_settings(model="gemini-4-carbon", effort="high")
    assert "compressionThreshold" not in native["model"]

    assert TERMINUS_CONTEXT_CAP - 8_000 == t
    assert cc.compaction_triggers("equal", t) == {
        "claude-code": t,
        "codex": t,
        "gemini-cli": t,
        "terminus-2": t,
        "opencode": cc.NATIVE_COMPACTION["opencode"],
        "pi": cc.NATIVE_COMPACTION["pi"],
    }
    native_triggers = cc.compaction_triggers("native", t)
    assert native_triggers["terminus-2"] == t and isinstance(native_triggers["codex"], str)


def test_nas_options_apply_the_trigger_only_under_equal() -> None:
    base = {
        "nas_task": "minparams",
        "nas_wallclock_sec": 60,
        "nas_gateway_url": GW,
        "nas_gateway_host": "real-gw.example.modal.run",
    }
    assert NasOptions.model_validate({**base, "nas_admin": "fake"}).cli_compact_tokens is None
    equal = NasOptions.model_validate(
        {**base, "nas_admin": "fake", "nas_context_policy": "equal", "nas_compact_tokens": 150_000}
    )
    assert equal.cli_compact_tokens == 150_000
    # soak-r3 SOAK-R3-2: pilots that check compaction go down to 30K; Claude Code itself refuses
    # an auto-compact window under its 100K minimum.
    low = NasOptions.model_validate({**base, "nas_admin": "fake", "nas_compact_tokens": 40_000})
    assert low.nas_compact_tokens == 40_000
    with pytest.raises(ValidationError):
        NasOptions.model_validate({**base, "nas_admin": "fake", "nas_compact_tokens": 20_000})
    with pytest.raises(ValueError, match="at least 100,000"):
        cc.claude_env(model="claude-haiku-5-5", effort="high", base_url=GW, compact_tokens=40_000)


def test_terminus_gets_one_context_policy_for_every_model() -> None:
    """UX-3 common track: every roster model summarizes at 230K, or at 85% of a smaller window;
    the context limit Terminus-2 sees never exceeds the model's prompt limit, and the output cap
    always fits the window."""
    models = [e for e in roster() if e.state != "excluded" and "gemini" not in e.routes[:1]]
    caps: set[int] = set()
    for entry in models:
        route = entry.routes[0]
        if route == "gemini":
            continue
        info = terminus_model_info(ModelRef(route, entry.id))
        compact_at = info["max_input_tokens"] - 8_000
        cap = info["max_output_tokens"]
        base = min(230_000, int(0.85 * entry.context))
        # the pre-compaction notice's window rule (adaptations.PRECOMPACT_RULE, 2026-11-16),
        # and the summary call's prompt within the model's prompt limit (precompact-fix RC-2)
        need = base + 8_000 + 3 * cap + 2 * 15_000 + HARNESS_NOTE_TOKENS
        lower = max(0, need - entry.context, need - cap - entry.input_limit)
        assert compact_at == base - lower, entry.id
        assert compact_at + 8_000 + 3 * cap + 30_000 + HARNESS_NOTE_TOKENS <= entry.context
        assert compact_at + 8_000 + 2 * cap + 30_000 + HARNESS_NOTE_TOKENS <= entry.input_limit
        assert info["max_input_tokens"] <= entry.input_limit, entry.id
        assert 0 < cap <= 32_768, entry.id
        room = entry.context - info["max_input_tokens"] - cap
        assert room >= 15_000, entry.id  # one more observation (30,000 bytes) fits
        caps.add(info["max_input_tokens"])
    assert TERMINUS_CONTEXT_CAP == 238_000 and TERMINUS_CONTEXT_CAP in caps
    # The agents keep the real API limits (OpenCode and Pi use them).
    assert model_limits("claude-opus-5-5").max_input_tokens == 1_000_000
    smaller = terminus_model_info(ModelRef("openai", "gpt-6-astra"), compact_tokens=100_000)
    assert smaller["max_input_tokens"] == 108_000


def test_gemini_system_settings() -> None:
    settings = cc.gemini_system_settings(model="gemini-4-carbon", effort="high")
    assert settings["model"]["disableLoopDetection"] is True
    assert settings["tools"]["shell"]["inactivityTimeout"] == 900
    assert set(settings["tools"]["exclude"]) == {"google_web_search", "web_fetch"}
    assert settings["general"]["enableAutoUpdate"] is False
    assert _only_hook(settings, "AfterAgent")["timeout"] == 900_000
    aliases = settings["modelConfigs"]["customAliases"]
    main = aliases[cc.GEMINI_MAIN_ALIAS]["modelConfig"]
    assert main["model"] == "gemini-4-carbon"
    assert main["generateContentConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"
    side = [name for name in aliases if name != cc.GEMINI_MAIN_ALIAS]
    assert {"classifier", "loop-detection", "next-speaker-checker"} <= set(side)
    assert all(aliases[name]["modelConfig"]["model"] == "gemini-4-carbon" for name in side)
    # The gateway pins thinking on every call: no side call may cap its output below that.
    for name in side:
        generation = aliases[name]["modelConfig"].get("generateContentConfig", {})
        assert "maxOutputTokens" not in generation and "thinkingConfig" not in generation
    assert settings["context"]["includeDirectories"] == ["/tmp"]
    with pytest.raises(ValueError, match="thinking level"):
        cc.gemini_system_settings(model="gemini-4-carbon", effort="max")


def test_merge_settings_is_deep_and_non_destructive() -> None:
    base = {"tools": {"exclude": ["x"], "keep": 1}, "ui": {"theme": "dark"}}
    merged = cc.merge_settings(base, {"tools": {"exclude": ["y"]}, "model": {"a": 1}})
    assert merged == {
        "tools": {"exclude": ["y"], "keep": 1},
        "ui": {"theme": "dark"},
        "model": {"a": 1},
    }
    assert base["tools"]["exclude"] == ["x"]


PLACEHOLDER = {"placeholder": True, "rule": "paired_t20", "base_mean": "3.42", "base_sd": "0.015"}
CAP_TEXT = {
    "cap_params": "10,033,536",
    "cap_name": "plain_d192",
    "cap_desc": "8 layers, d_model 192, 3 heads, GELU FFN 768",
    "cap_ref_seeds": "0-9",
    "cap_mean": "3.6100",
    "cap_sd": "0.0150",
}


def _batch(**overrides: Any) -> dict[str, Any]:
    """A pilot batch with placeholder numbers."""
    config: dict[str, Any] = {
        "batch": "pilot-a",
        "task": "minparams",
        "pilot": True,
        "wallclock_sec": 2700,
        "slots": 2,
        "gateway_url": GW,
        "text": {**PLACEHOLDER, **NOISE},
        "cells": [{"agent": "codex", "route": "openai", "model": "gpt-6-luna"}],
    }
    config.update(overrides)
    return config


def _scored(**overrides: Any) -> dict[str, Any]:
    """A scored batch: no [text], TASK.md's numbers come from the frozen protocol."""
    config = _batch(batch="full-a", pilot=False, **overrides)
    if "text" not in overrides:
        del config["text"]
    return config


def protocol_doc(**agent_text: Any) -> dict[str, Any]:
    """The parts of FROZEN_PROTOCOL.json that rendering reads."""
    text = {
        "rule": "welch20v50",
        "n_scoring_seeds": 20,
        "ref_seeds": "0-49",
        "base_mean": "3.4200",
        "base_sd": "0.0150",
        **NOISE,
        **CAP_TEXT,
        **agent_text,
    }
    return {
        "format": "nasbench.protocol.v1",
        "agent_text": text,
        "est_seconds_coefficients": timing.pinned_now(),
    }


def test_task_text_retires_the_noise_facts_and_caps() -> None:
    """Upstream alignment (2026-11-15): TASK.md states no noise numbers, no compute cap and no
    job limit. The retired fields are still accepted (the frozen protocol and older batch files
    carry them) and dropped, so they reach neither TASK.md nor a manifest."""
    base = {"rule": "paired_t20", "base_mean": "3.42", "base_sd": "0.015"}
    retired = {**base, **NOISE, "job_limit_min": 22, "est_cap_min": 15, "flops_cap": "2"}
    text = TaskText.model_validate(retired)
    assert text == TaskText.model_validate({"rule": "paired_t20"})
    assert not set(text.model_dump()) & set(RETIRED_TEXT_FIELDS)
    assert set(RETIRED_TEXT_FIELDS) >= {*NOISE, "base_mean", "job_limit_min", "flops_cap"}
    with pytest.raises(ValidationError, match="not_a_field"):
        TaskText.model_validate({"rule": "paired_t20", "not_a_field": 1})


def test_batch_config() -> None:
    config = BatchConfig.model_validate(_batch())
    assert config.gateway_host == "gw.example.modal.run"
    assert config.concurrency == 8  # 16 GPUs (D10 since 2026-11-16) / 2 slots
    assert config.cells[0].harbor_model == "openai/gpt-6-luna"
    assert config.cells[0].slug == "codex__openai__gpt-6-luna__high"
    assert BatchConfig.model_validate(_batch(slots=4, max_concurrent=3)).concurrency == 3
    assert BatchConfig.model_validate(_batch(slots=16)).concurrency == 1


def test_mock_batches_use_the_mock_pool_not_the_gpu_cap() -> None:
    """A 4-slot mock batch ran one episode at a time (4 GPUs // 4, D10 until 2026-11-16); mock
    episodes draw from the broker's 16-slot mock pool instead (notes/pilot_mock.md, issue 8)."""
    gpu = BatchConfig.model_validate(_batch(slots=4))
    mock = BatchConfig.model_validate(_batch(slots=4, executor="mock"))
    assert (gpu.pool_slots, gpu.concurrency) == (16, 4)
    assert (mock.pool_slots, mock.concurrency) == (16, 4)
    assert BatchConfig.model_validate(_batch(slots=1, executor="mock")).concurrency == 16
    capped = BatchConfig.model_validate(_batch(slots=4, executor="mock", max_concurrent=2))
    assert capped.concurrency == 2
    # The deployed broker's pools (admin status) win: the mock pool for mock batches, the GPU
    # pool less its admin slots for GPU batches, which never pass the D10 cap.
    assert mock.deployed_concurrency({"mock_capacity": 8}) == 2
    assert mock.deployed_concurrency({"mock_capacity": 2}) == 1
    assert mock.deployed_concurrency(None) == 4
    assert gpu.deployed_concurrency({"mock_capacity": 64, "capacity": 8}) == 2
    assert gpu.deployed_concurrency({"capacity": 16, "admin_slots": 4}) == 3
    assert gpu.deployed_concurrency({"capacity": 64}) == 4
    assert gpu.deployed_concurrency(None) == 4


def test_mock_pool_matches_the_broker_default() -> None:
    from nasbench.agents.batch import MOCK_POOL_SLOTS
    from nasbench.broker.base import BrokerConfig

    assert BrokerConfig().mock_capacity == MOCK_POOL_SLOTS


def test_claude_code_prompt_cache_ttl() -> None:
    """Claude Code's default TTL with an API key is 5 minutes, shorter than the longest
    `nas wait`; the harness sets the main-conversation and subagent TTLs explicitly."""
    env = cc.claude_env(model="claude-opus-5-5", effort="high", base_url=GW)
    assert env["CLAUDE_CODE_PROMPT_CACHE_TTL"] == "1h"
    assert env["CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL"] == "1h"
    settings = cc.claude_managed_settings(
        model="claude-opus-5-5", effort="high", base_url=GW, cache_ttl="5m"
    )
    assert settings["env"]["CLAUDE_CODE_PROMPT_CACHE_TTL"] == "5m"
    assert settings["env"]["CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL"] == "5m"


@pytest.mark.parametrize(
    "overrides",
    [
        {"gateway_url": "http://gw.example"},
        {"gateway_url": f"{GW}/nas"},
        {"slots": 17},  # DESIGN D10: 16 H100s at once in total (4 until 2026-11-16)
        {"cells": [{"agent": "aider", "route": "openai", "model": "x"}]},
        {"task": "mincap"},  # needs the cap_* text fields
        {"surprise": 1},
        {"context_policy": "default"},
        {"compact_tokens": 20_000},
        {"anthropic_cache_ttl": "24h"},
    ],
)
def test_batch_config_rejects(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        BatchConfig.model_validate(_batch(**overrides))


MIXED_CELLS = [
    {"agent": "claude-code", "route": "anthropic", "model": "claude-haiku-5-5"},
    {"agent": "terminus-2", "route": "anthropic", "model": "claude-haiku-5-5"},
    {"agent": "pi", "route": "openrouter", "model": "google/gemini-3.8-flash"},
]


def test_a_pilot_may_compact_low_without_a_forced_claude_code_cell() -> None:
    """soak-r3 SOAK-R3-2: the summarization check runs Terminus-2 cells at about 40K; scored
    batches keep 100K or more, and a Claude Code cell forced to "equal" needs its 100K."""
    terminus = [{"agent": "terminus-2", "route": "openai", "model": "gpt-6-luna"}]
    config = BatchConfig.model_validate(
        _batch(compact_tokens=40_000, cells=terminus + MIXED_CELLS[:1])
    )
    assert config.compact_tokens == 40_000  # Claude Code native: its own trigger
    with pytest.raises(ValidationError, match="pilots only"):
        BatchConfig.model_validate(_scored(compact_tokens=40_000, cells=terminus))
    with pytest.raises(ValidationError, match="Claude Code"):
        BatchConfig.model_validate(
            _batch(compact_tokens=40_000, context_policy="equal", cells=MIXED_CELLS[:1])
        )


def test_context_policy_follows_the_track() -> None:
    """UX-3: vendor CLIs keep their own compaction, the common track compacts at 230K."""
    config = BatchConfig.model_validate(_scored(cells=MIXED_CELLS[:2]))
    claude, terminus = config.cells
    assert config.policy_for(claude) == "native" and config.policy_for(terminus) == "equal"
    assert config.track_policies() == {"native": "native", "common": "equal"}
    assert config.compact_tokens == 230_000
    assert {track_of(a) for a in AGENT_TRACKS} == {"native", "common", "exploratory"}
    assert set(AGENT_TRACKS) == set(AGENT_IMPORT_PATHS)  # every agent has a track
    assert TRACK_CONTEXT_POLICY == {
        "native": "native",
        "common": "equal",
        "exploratory": "native",
        "cross": "native",
    }
    # fairness-r2 FR2-7: a vendor CLI with another lab's model is its own track, not native
    assert track_of("claude-code", "claude-haiku-5-5") == "native"
    assert track_of("claude-code", "anthropic/claude-fable-5.2") == "native"  # Anthropic's
    assert track_of("claude-code", "google/gemini-3.8-flash") == "cross"
    assert track_of("codex", "deepseek/deepseek-v4-flash") == "cross"
    assert track_of("terminus-2", "google/gemini-3.8-flash") == "common"
    assert track_of("claude-code", "not-in-roster") == "native"
    # restating a track's own policy is allowed; anything else only in a pilot
    assert BatchConfig.model_validate(_scored(cells=MIXED_CELLS[:1], context_policy="native"))
    with pytest.raises(ValidationError, match="one policy per track"):
        BatchConfig.model_validate(_scored(cells=MIXED_CELLS[:2], context_policy="equal"))
    with pytest.raises(ValidationError, match="one policy per track"):
        BatchConfig.model_validate(_scored(cells=MIXED_CELLS[:1], context_policy="equal"))
    pilot = BatchConfig.model_validate(_batch(cells=MIXED_CELLS[:2], context_policy="equal"))
    assert {pilot.policy_for(c) for c in pilot.cells} == {"equal"}


def test_batch_must_say_whether_it_is_a_pilot() -> None:
    config = _batch()
    del config["pilot"]
    with pytest.raises(ValidationError, match="pilot"):
        BatchConfig.model_validate(config)


def test_scored_batches_take_task_text_from_the_protocol(tmp_path: Path) -> None:
    """STAT-6 / QUAL-4: no hand-typed numbers in a scored batch; pilots mark placeholders."""
    with pytest.raises(ValidationError, match="FROZEN_PROTOCOL"):
        BatchConfig.model_validate(_scored(text={**PLACEHOLDER, **NOISE}))
    with pytest.raises(ValidationError, match="placeholder = true"):
        BatchConfig.model_validate(_batch(text={**PLACEHOLDER, **NOISE, "placeholder": False}))
    scored = BatchConfig.model_validate(_scored())
    missing = tmp_path / "FROZEN_PROTOCOL.json"
    with pytest.raises(ProtocolTextError, match="does not exist"):
        resolve_text(scored, missing)
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol_doc()))
    text = resolve_text(scored, path)
    assert text.source == "frozen_protocol" and text.text.rule == "welch20v50"
    assert text.protocol_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert text.text.cap_name is None  # minparams agents never see the V2 cap
    assert text.est_seconds_coefficients == timing.pinned_now()
    assert "pair_sd" not in text.manifest()["values"]  # retired: never rendered (2026-11-15)
    mincap = BatchConfig.model_validate(_scored(task="mincap"))
    assert resolve_text(mincap, path).text.cap_params == "10,033,536"
    # a pilot's placeholders win, and say so
    pilot = resolve_text(BatchConfig.model_validate(_batch()), path)
    assert pilot.source == "placeholder" and pilot.protocol_sha256 is None
    # a pilot without [text] uses the protocol too
    no_text = _batch()
    del no_text["text"]
    assert resolve_text(BatchConfig.model_validate(no_text), path).source == "frozen_protocol"
    old = protocol_doc()
    del old["agent_text"]
    path.write_text(json.dumps(old))
    with pytest.raises(ProtocolTextError, match="re-freeze"):
        resolve_text(scored, path)
    path.write_text(json.dumps(protocol_doc(cap_sd=None)))  # retired: not needed any more
    assert resolve_text(mincap, path).text.cap_params == "10,033,536"
    path.write_text(json.dumps(protocol_doc(cap_desc=None)))
    with pytest.raises(ProtocolTextError, match="incomplete"):
        resolve_text(mincap, path)
