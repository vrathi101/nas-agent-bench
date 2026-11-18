"""Gateway request policy: per-provider checks, rewrites and bypass attempts (pure functions)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from nasbench.gateway import policy
from nasbench.gateway.keys import KeyRecord, Route
from nasbench.gateway.policy import PolicyViolation

JSON = dict[str, Any]


def key(route: Route, model: str, effort: str = "high") -> KeyRecord:
    return KeyRecord(key_hash="h", episode_id="ep-1", route=route, model=model, effort=effort)


ANT = key("anthropic", "claude-haiku-5-5")
OAI = key("openai", "gpt-6-luna")
ORT = key("openrouter", "google/gemini-3.8-flash")
GEM = key("gemini", "gemini-3.8-flash")


def rejected(fn: Any, *args: Any, code: str | None = None, **kwargs: Any) -> str:
    with pytest.raises(PolicyViolation) as info:
        fn(*args, **kwargs)
    if code is not None:
        assert info.value.code == code, info.value.message
    return info.value.message


# --- Anthropic ----------------------------------------------------------------------------------


def claude_code_body() -> JSON:
    """The shape Claude Code 2.1.322 sends (captured), effort already high."""
    return {
        "model": "claude-haiku-5-5",
        "max_tokens": 128000,
        "stream": True,
        "thinking": {"type": "adaptive", "display": "updates"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "output_config": {"effort": "high"},
        "metadata": {"user_id": "{}"},
        "system": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}],
        "tools": [
            {"name": "Bash", "description": "run", "input_schema": {"type": "object"}},
            {"name": "Later", "description": "d", "input_schema": {}, "defer_loading": True},
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "system", "content": [], "output_config": {"effort": "high"}},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t", "name": "Bash", "input": {"url": "https://x.y"}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "data": "AA=="}},
                            {"type": "text", "text": "done"},
                        ],
                    }
                ],
            },
        ],
    }


def test_anthropic_claude_code_body_passes_unchanged() -> None:
    body = claude_code_body()
    original = copy.deepcopy(body)
    assert policy.anthropic_messages(body, ANT) == []
    assert body == original


def test_anthropic_effort_pinned_top_level_and_per_message() -> None:
    body = claude_code_body()
    body["output_config"] = {"effort": "max", "task_budget": {"type": "tokens", "total": 50000}}
    body["messages"][1]["output_config"] = {"effort": "low"}
    rewrites = policy.anthropic_messages(body, ANT)
    # `task_budget` caps the work like a lower effort: removed (security-r2 SEC-R2-5)
    assert body["output_config"] == {"effort": "high"}
    assert body["messages"][1]["output_config"] == {"effort": "high"}
    assert len(rewrites) == 3 and "removed output_config.task_budget" in rewrites


def test_anthropic_effort_added_when_missing_but_not_for_count_tokens() -> None:
    body: JSON = {"model": "claude-haiku-5-5", "messages": []}
    policy.anthropic_messages(body, ANT)
    assert body["output_config"] == {"effort": "high"}
    assert body["thinking"] == {"type": "adaptive"}
    counted: JSON = {"model": "claude-haiku-5-5", "messages": [], "thinking": {"type": "disabled"}}
    assert policy.anthropic_messages(counted, ANT, count_tokens=True) == []
    assert "output_config" not in counted and counted["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize(
    ("thinking", "pinned"),
    [
        # Claude Code side queries (thinkingConfig {type: disabled}) and MAX_THINKING_TOKENS=0
        ({"type": "disabled"}, {"type": "adaptive", "display": "omitted"}),
        ({"type": "enabled", "budget_tokens": 1024}, {"type": "adaptive"}),
        ({"type": "enabled", "budget_tokens": 1024, "display": "summarized"},
         {"type": "adaptive", "display": "summarized"}),
        ({"type": "adaptive", "budget_tokens": 10}, {"type": "adaptive"}),
        ({"type": "adaptive", "display": "omitted", "max_tokens": 1},
         {"type": "adaptive", "display": "omitted"}),
        ("disabled", {"type": "adaptive"}),
        (None, {"type": "adaptive"}),
        (False, {"type": "adaptive"}),
    ],
)  # fmt: skip
def test_anthropic_thinking_pinned_adaptive(thinking: Any, pinned: JSON) -> None:
    """SEC-7: no request shape skips or caps the thinking the pinned effort implies."""
    body = claude_code_body()
    body["thinking"] = thinking
    rewrites = policy.anthropic_messages(body, ANT)
    assert body["thinking"] == pinned
    assert rewrites == [f"thinking: {thinking!r} -> {pinned!r}"]
    absent = claude_code_body()
    del absent["thinking"]
    assert policy.anthropic_messages(absent, ANT) == ["thinking: None -> {'type': 'adaptive'}"]


def test_anthropic_thinking_as_claude_code_and_litellm_send_it_is_unchanged() -> None:
    for thinking in ({"type": "adaptive", "display": "omitted"}, {"type": "adaptive"}):
        body = claude_code_body()
        body["thinking"] = thinking
        original = copy.deepcopy(body)
        assert policy.anthropic_messages(body, ANT) == [] and body == original


@pytest.mark.parametrize(
    ("max_tokens", "budget", "raised"),
    [(32_768, 16_384, None), (10_000, 9_999, None), (500, 1_024, 1_524)],
)
def test_anthropic_budget_models_get_enabled_thinking(
    max_tokens: int, budget: int, raised: int | None
) -> None:
    """Pre-adaptive models (roster effort `budget`: Haiku 4.5, Sonnet 4.5) think with a budget
    from the level, lowered below max_tokens (and max_tokens raised if no budget fits); they take
    no `output_config.effort` (a 400 there), so it is removed."""
    k = key("anthropic", "claude-haiku-4-5-20251001")
    body: JSON = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
        "output_config": {"effort": "high"},
        "messages": [],
    }
    rewrites = policy.anthropic_messages(body, k)
    assert body["thinking"] == {"type": "enabled", "budget_tokens": budget}
    assert "output_config" not in body and "removed output_config.effort" in rewrites
    assert body["max_tokens"] == (raised or max_tokens)
    low: JSON = {"model": "claude-haiku-4-5-20251001", "max_tokens": 32_768, "messages": []}
    policy.anthropic_messages(low, key("anthropic", "claude-haiku-4-5-20251001", effort="low"))
    assert low["thinking"] == {"type": "enabled", "budget_tokens": 4_096}
    count: JSON = {"model": "claude-haiku-4-5-20251001", "output_config": {"effort": "high"}}
    policy.anthropic_messages(count, k, count_tokens=True)
    assert "output_config" not in count and "thinking" not in count


def test_anthropic_opus_4_5_keeps_effort_with_its_budget() -> None:
    """Opus 4.5 takes `output_config.effort` (low/medium/high) as well as a thinking budget."""
    k = key("anthropic", "claude-opus-4-5-20251101")
    body: JSON = {"model": "claude-opus-4-5-20251101", "max_tokens": 32_768, "messages": []}
    policy.anthropic_messages(body, k)
    assert body["output_config"] == {"effort": "high"}
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 16_384}
    xhigh = key("anthropic", "claude-opus-4-5-20251101", effort="xhigh")
    rejected(policy.anthropic_messages, {"model": "claude-opus-4-5-20251101"}, xhigh, code="effort")


def test_models_without_reasoning_get_no_reasoning_field() -> None:
    """Roster effort `none` (e.g. Codestral): the key's effort is `none` and every reasoning
    field is removed; a reasoning level is not available for such a model."""
    k = key("openrouter", "mistralai/codestral-2508", effort="none")
    body: JSON = {
        "model": "mistralai/codestral-2508",
        "messages": [],
        "reasoning": {"effort": "high"},
        "reasoning_effort": "high",
    }
    rewrites = policy.openrouter_chat(body, k)
    assert not {"reasoning", "reasoning_effort", "thinking"} & set(body)
    assert "removed reasoning" in rewrites
    assert body["provider"] == {"order": ["mistral"], "allow_fallbacks": False}
    high = key("openrouter", "mistralai/codestral-2508")
    rejected(policy.openrouter_chat, {"model": "mistralai/codestral-2508"}, high, code="effort")


def test_roster_routes_and_status() -> None:
    """A model is served only on the routes the roster lists; broken ones pass (their errors are
    logged as upstream errors), excluded ones never do."""
    rejected(policy.anthropic_messages, {"model": "gpt-6-luna"}, key("anthropic", "gpt-6-luna"))
    fable = key("anthropic", "claude-fable-5-2")
    assert policy.anthropic_messages({"model": "claude-fable-5-2", "messages": []}, fable)
    gem = key("gemini", "google/gemini-3.8-flash")  # the Gemini route also takes the slug
    policy.gemini_generate(gemini_body(), gem, "gemini-3.8-flash", "generateContent")
    rejected(
        policy.gemini_generate,
        gemini_body(),
        key("gemini", "gemini-4-mystery"),
        "gemini-4-mystery",
        "generateContent",
        code="model",
    )


def test_anthropic_strips_speed_tier_fallbacks() -> None:
    body: JSON = {
        "model": "claude-haiku-5-5",
        "speed": "fast",
        "service_tier": "auto",
        "fallbacks": [{"model": "claude-opus-5-5"}],
        "output_config": {"effort": "high"},
        "thinking": {"type": "adaptive"},
    }
    assert sorted(policy.anthropic_messages(body, ANT)) == [
        "removed fallbacks",
        "removed service_tier",
        "removed speed",
    ]
    assert set(body) == {"model", "output_config", "thinking"}


@pytest.mark.parametrize(
    "tool_type",
    [
        "web_search_20260209",
        "web_search_20250305",
        "web_fetch_20260209",
        "code_execution_20260521",
        "advisor_20260301",
        "mcp_toolset",
        "computer_toolset_20260801",
        "bash_20250124",
        "text_editor_20250728",
        "memory_20250818",
        "tool_search_tool_regex_20251119",
        "Custom",  # case variants are not "custom"
    ],
)
def test_anthropic_rejects_non_custom_tools(tool_type: str) -> None:
    body: JSON = {
        "model": "claude-haiku-5-5",
        "tools": [{"name": "ok", "input_schema": {}}, {"type": tool_type, "name": "x"}],
    }
    message = rejected(policy.anthropic_messages, body, ANT, code="server_tool")
    assert f"Input tag '{tool_type}'" in message  # Claude Code's retry logic matches this wording


def test_anthropic_custom_type_allowed() -> None:
    body: JSON = {"model": "claude-haiku-5-5", "tools": [{"type": "custom", "name": "f"}]}
    policy.anthropic_messages(body, ANT)


@pytest.mark.parametrize(
    "extra",
    [
        {"mcp_servers": [{"type": "url", "url": "https://e.com", "name": "e"}]},
        {"container": {"skills": [{"type": "anthropic", "skill_id": "pptx"}]}},
        {"container": "container_123"},
    ],
)
def test_anthropic_rejects_server_resources(extra: JSON) -> None:
    rejected(policy.anthropic_messages, {"model": "claude-haiku-5-5", **extra}, ANT)


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image", "source": {"type": "url", "url": "https://e.com/a.png"}},
        {"type": "document", "source": {"type": "url", "url": "https://e.com/a.pdf"}},
        {"type": "document", "source": {"type": "file", "file_id": "file_1"}},
        {"type": "container_upload", "file_id": "file_1"},
    ],
)
def test_anthropic_rejects_remote_media_even_nested(block: JSON) -> None:
    body = claude_code_body()
    body["messages"][3]["content"][0]["content"].append(block)
    rejected(policy.anthropic_messages, body, ANT, code="remote_media")


def test_anthropic_rejects_remote_media_in_system() -> None:
    body: JSON = {
        "model": "claude-haiku-5-5",
        "system": [{"type": "document", "source": {"type": "url", "url": "https://e.com/a.pdf"}}],
    }
    rejected(policy.anthropic_messages, body, ANT, code="remote_media")


@pytest.mark.parametrize(
    "model",
    ["claude-opus-5-5", "claude-haiku-5-5-20261007", "Claude-Haiku-5-5", "claude-haiku-5-5 ", None],
)
def test_anthropic_exact_model(model: str | None) -> None:
    rejected(policy.anthropic_messages, {"model": model}, ANT, code="model")


# --- OpenAI Responses ---------------------------------------------------------------------------


def codex_body() -> JSON:
    """The shape Codex 0.167.1 sends over HTTP or as a WebSocket response.create (captured)."""
    return {
        "model": "gpt-6-luna",
        "stream": True,
        "store": False,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "reasoning": {"effort": "high", "context": "all_turns"},
        "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": "thread",
        "text": {"verbosity": "low"},
        "client_metadata": {"thread_id": "t"},
        "tools": [],
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "functions",
                        "tools": [
                            {"type": "custom", "name": "exec", "format": {"type": "grammar"}},
                            {"type": "function", "name": "wait", "parameters": {}},
                        ],
                    }
                ],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]},
            {"type": "custom_tool_call", "call_id": "c", "name": "exec", "input": "https://x"},
            {
                "type": "custom_tool_call_output",
                "call_id": "c",
                "output": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}],
            },
            {"type": "compaction", "encrypted_content": "e"},
        ],
    }


def test_openai_codex_body_passes_unchanged() -> None:
    body = codex_body()
    original = copy.deepcopy(body)
    assert policy.openai_responses(body, OAI) == []
    assert body == original


@pytest.mark.parametrize(
    "where",
    ["tools", "namespace", "additional_tools", "namespace_in_additional_tools", "tool_choice"],
)
@pytest.mark.parametrize(
    "tool_type",
    [
        "web_search",
        "web_search_preview",
        "web_search_2025_08_26",
        "file_search",
        "code_interpreter",
        "mcp",
        "computer_use_preview",
        "image_generation",
        "local_shell",
        "Web_Search",
    ],
)
def test_openai_rejects_server_tools_anywhere(where: str, tool_type: str) -> None:
    body = codex_body()
    tool: JSON = {"type": tool_type}
    if where == "tools":
        body["tools"] = [tool]
    elif where == "namespace":
        body["tools"] = [{"type": "namespace", "name": "n", "tools": [tool]}]
    elif where == "additional_tools":
        body["input"][0]["tools"].append(tool)
    elif where == "namespace_in_additional_tools":
        body["input"][0]["tools"][0]["tools"].append(tool)
    else:
        body["tool_choice"] = {"type": "allowed_tools", "mode": "auto", "tools": [tool]}
    rejected(policy.openai_responses, body, OAI, code="server_tool")


def test_openai_rejects_hosted_tool_choice() -> None:
    body = codex_body()
    body["tool_choice"] = {"type": "web_search_preview"}
    rejected(policy.openai_responses, body, OAI, code="server_tool")


def test_openai_pins_store_tier_effort_mode() -> None:
    body: JSON = {
        "model": "gpt-6-luna",
        "store": True,
        "service_tier": "priority",
        "access_programs": {"cyber": "daybreak_red"},
        "reasoning": {"effort": "max", "mode": "pro", "summary": "auto"},
    }
    rewrites = policy.openai_responses(body, OAI)
    assert body == {
        "model": "gpt-6-luna",
        "store": False,
        "reasoning": {"effort": "high", "summary": "auto"},
    }
    assert len(rewrites) == 5


@pytest.mark.parametrize(
    "reasoning",
    [{"effort": "none"}, {"effort": "minimal"}, {"effort": None}, {}, None, "none", []],
)
def test_openai_effort_none_or_minimal_is_pinned(reasoning: Any) -> None:
    """SEC-7: effort `none` / `minimal` (or no usable reasoning object) gets the key's level."""
    for transport in ("http", "ws"):
        body: JSON = {"model": "gpt-6-luna", "input": "hi", "reasoning": copy.deepcopy(reasoning)}
        rewrites = policy.openai_responses(body, OAI, transport=transport)
        assert body["reasoning"] == {"effort": "high"}
        assert any(r.startswith("reasoning.effort") for r in rewrites)
    compact: JSON = {"model": "gpt-6-luna", "input": [], "reasoning": {"effort": "minimal"}}
    policy.openai_responses(compact, OAI, compact=True)
    assert compact["reasoning"] == {"effort": "high"}


def test_openai_adds_store_and_effort_when_missing() -> None:
    body: JSON = {"model": "gpt-6-luna", "input": "hi"}
    policy.openai_responses(body, OAI)
    assert body["store"] is False and body["reasoning"] == {"effort": "high"}


def test_openai_compact_only_pins_effort_if_present() -> None:
    body: JSON = {"model": "gpt-6-luna", "input": []}
    assert policy.openai_responses(body, OAI, compact=True) == []
    assert body == {"model": "gpt-6-luna", "input": []}


@pytest.mark.parametrize(
    "extra",
    [
        {"conversation": "conv_1"},
        {"conversation": {"id": "conv_1"}},
        {"prompt": {"id": "pmpt_1"}},
        {"background": True},
        {"previous_response_id": "resp_1"},
    ],
)
def test_openai_rejects_server_state_over_http(extra: JSON) -> None:
    rejected(policy.openai_responses, {"model": "gpt-6-luna", **extra}, OAI)


def test_openai_previous_response_id_allowed_over_websocket() -> None:
    body: JSON = {"type": "response.create", "model": "gpt-6-luna", "previous_response_id": "r"}
    policy.openai_responses(body, OAI, transport="ws")


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "image_url": "https://e.com/a.png"},
        {"type": "input_image", "file_id": "file_1"},
        {"type": "input_file", "file_url": "https://e.com/a.pdf"},
        {"type": "input_file", "file_id": "file_1"},
        {"type": "item_reference", "id": "msg_1"},
    ],
)
def test_openai_rejects_remote_media(part: JSON) -> None:
    body: JSON = {"model": "gpt-6-luna", "input": [{"role": "user", "content": [part]}]}
    rejected(policy.openai_responses, body, OAI, code="remote_media")


def test_openai_allows_inline_file_data() -> None:
    part = {
        "type": "input_file",
        "filename": "a.pdf",
        "file_data": "data:application/pdf;base64,AA",
    }
    body: JSON = {"model": "gpt-6-luna", "input": [{"role": "user", "content": [part]}]}
    policy.openai_responses(body, OAI)


# --- OpenRouter ---------------------------------------------------------------------------------


def test_openrouter_chat_pins_provider_and_effort() -> None:
    body: JSON = {
        "model": "google/gemini-3.8-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "provider": {"order": ["google-ai-studio/priority"], "sort": "throughput"},
        "reasoning": {"effort": "low", "max_tokens": 10, "exclude": True, "enabled": False},
        "reasoning_effort": "minimal",
        "route": "fallback",
        "service_tier": "flex",
        "speed": "fast",
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
    }
    policy.openrouter_chat(body, ORT)
    assert body["provider"] == {
        "order": ["google-vertex", "google-ai-studio"],
        "allow_fallbacks": False,
    }
    assert body["reasoning"] == {"effort": "high", "exclude": True}
    assert not {"reasoning_effort", "route", "service_tier", "speed"} & set(body)


# --- security-r1: effort and tier through OpenRouter's own field mappings ------------------------
# OpenRouter maps chat `verbosity`, chat `output_config` and Responses `text.verbosity` onto
# Anthropic's `output_config.effort`, and forwards `speed` (fast mode, twice the price); measured
# live with `debug.echo_upstream_body` on anthropic/claude-fable-5.2 (SEC-R1-1, SEC-R1-2).
FABLE_OR = key("openrouter", "anthropic/claude-fable-5.2")


@pytest.mark.parametrize(
    "extra, removed",
    [
        ({"verbosity": "max"}, "removed verbosity"),
        ({"verbosity": "low"}, "removed verbosity"),
        ({"output_config": {"effort": "max"}}, "removed output_config"),
        ({"output_config": {"effort": "low"}}, "removed output_config"),
        ({"speed": "fast"}, "removed speed"),
        ({"inference_geo": "us"}, "removed inference_geo"),
    ],
)
def test_openrouter_chat_removes_effort_and_tier_side_doors(extra: JSON, removed: str) -> None:
    body: JSON = {"model": "anthropic/claude-fable-5.2", "messages": [], **extra}
    rewrites = policy.openrouter_chat(body, FABLE_OR)
    assert removed in rewrites and not set(extra) & set(body)
    assert body["reasoning"] == {"effort": "high"}


def test_openrouter_responses_removes_text_verbosity_and_keeps_format() -> None:
    text_format = {"type": "json_schema", "name": "r", "schema": {"type": "object"}}
    body: JSON = {
        "model": "anthropic/claude-fable-5.2",
        "input": [],
        "text": {"verbosity": "max", "format": text_format},
        "output_config": {"effort": "max"},
        "verbosity": "max",
        "speed": "fast",
    }
    rewrites = policy.openrouter_responses(body, FABLE_OR)
    assert body["text"] == {"format": text_format}
    for removed in ("text.verbosity", "output_config", "verbosity", "speed"):
        assert f"removed {removed}" in rewrites
    assert not {"output_config", "verbosity", "speed"} & set(body)
    assert body["reasoning"] == {"effort": "high"}


def test_openrouter_messages_keeps_the_pinned_output_config_and_drops_speed() -> None:
    """`output_config.effort` is how `/messages` carries the pin: it must survive (guards against
    moving the `output_config` strip into `_openrouter_common`)."""
    body: JSON = {
        "model": "anthropic/claude-fable-5.2",
        "messages": [],
        "output_config": {"effort": "max"},
        "speed": "fast",
        "inference_geo": "us",
    }
    rewrites = policy.openrouter_messages(body, FABLE_OR)
    assert body["output_config"] == {"effort": "high"}
    assert "speed" not in body and "inference_geo" not in body
    assert "removed speed" in rewrites


def test_direct_openai_text_verbosity_passes_unchanged() -> None:
    """Codex sends `text.verbosity` on the direct OpenAI route, where it is not an effort knob."""
    body: JSON = {"model": "gpt-6-luna", "input": [], "text": {"verbosity": "low"}}
    rewrites = policy.openai_responses(body, OAI)
    assert body["text"] == {"verbosity": "low"}
    assert not any("verbosity" in r for r in rewrites)


def test_anthropic_route_removes_inference_geo() -> None:
    body: JSON = {"model": "claude-haiku-5-5", "messages": [], "inference_geo": "us"}
    rewrites = policy.anthropic_messages(body, ANT)
    assert "inference_geo" not in body and "removed inference_geo" in rewrites


def test_openrouter_chat_drops_thinking_field() -> None:
    body: JSON = {
        "model": "google/gemini-3.8-flash",
        "messages": [],
        "thinking": {"type": "disabled"},
        "reasoning": {"enabled": False},
    }
    rewrites = policy.openrouter_chat(body, ORT)
    assert "thinking" not in body and body["reasoning"] == {"effort": "high"}
    assert "removed thinking" in rewrites


def test_openrouter_effort_levels_come_from_the_roster_and_overrides_apply() -> None:
    """A level the model does not take is refused (Grok 4.7 tops out at xhigh); a pilot's
    provider override beats the roster pin."""
    k = key("openrouter", "x-ai/grok-4.7", effort="max")
    rejected(policy.openrouter_chat, {"model": "x-ai/grok-4.7", "messages": []}, k, code="effort")
    body: JSON = {"model": "x-ai/grok-4.7", "messages": []}
    policy.openrouter_chat(body, key("openrouter", "x-ai/grok-4.7", effort="xhigh"))
    assert body["reasoning"] == {"effort": "xhigh"} and body["provider"]["order"] == ["xai"]
    body = {"model": "x-ai/grok-4.7", "messages": []}
    policy.openrouter_chat(body, key("openrouter", "x-ai/grok-4.7"), {"x-ai/": ["xai/zdr"]})
    assert body["provider"]["order"] == ["xai/zdr"]


@pytest.mark.parametrize(
    "extra",
    [
        {"plugins": [{"id": "web"}]},
        {"plugins": [{"id": "file-parser"}]},
        {"web_search_options": {"search_context_size": "high"}},
        {"models": ["google/gemini-4-carbon"]},
        {"preset": "fast"},
        {"model": "google/gemini-3.8-flash:online"},
        {"model": "google/gemini-3.8-flash:nitro"},
        {"model": "~google/gemini-flash-latest"},
        {"tools": [{"type": "openrouter:web_search"}]},
        {"tools": [{"type": "web_search"}]},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "https://e.com/a.png"}}],
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "file", "file": {"file_data": "https://e.com/a.pdf"}}],
                }
            ]
        },
    ],
)
def test_openrouter_chat_rejections(extra: JSON) -> None:
    body: JSON = {"model": "google/gemini-3.8-flash", "messages": [], **extra}
    rejected(policy.openrouter_chat, body, ORT)


def test_openrouter_inline_media_allowed() -> None:
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
        {
            "type": "file",
            "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AA"},
        },
    ]
    body: JSON = {
        "model": "google/gemini-3.8-flash",
        "messages": [{"role": "user", "content": content}],
    }
    policy.openrouter_chat(body, ORT)


def test_openrouter_unknown_model_fails_closed() -> None:
    """Only roster models are served, on the routes the roster allows, and never excluded ones."""
    k = key("openrouter", "mystery/model-1")
    rejected(policy.openrouter_chat, {"model": "mystery/model-1"}, k, code="model")
    k = key("openrouter", "claude-haiku-5-5")  # a direct-route model on the OpenRouter route
    rejected(policy.openrouter_chat, {"model": "claude-haiku-5-5"}, k, code="model")
    k = key("openrouter", "meta-llama/llama-guard-4-12b")
    rejected(policy.openrouter_chat, {"model": "meta-llama/llama-guard-4-12b"}, k, code="model")
    with pytest.raises(policy.PolicyViolation):
        policy.provider_order("mystery/model-1")


@pytest.mark.parametrize(
    ("model", "order"),
    [
        ("z-ai/glm-5.3", ["z-ai"]),  # exact model entry beats the vendor's
        ("z-ai/glm-5.3-prime", ["alibaba"]),  # not a prefix match of the exact entry
        ("qwen/qwen3.8-27b", ["deepinfra"]),
        ("qwen/qwen3.8-max-prime", ["alibaba"]),
        ("deepseek/deepseek-v4-pro-0813", ["alibaba"]),  # DeepSeek's own endpoint is refused
        ("minimax/minimax-m3", ["minimax"]),
        ("mistralai/mistral-large-4-0", ["mistral"]),
        ("xiaomi/mimo-v2.6-pro", ["xiaomi"]),
        ("nvidia/nemotron-3-ultra-550b-a55b", ["deepinfra"]),
    ],
)
def test_openrouter_provider_pin_per_model(model: str, order: list[str]) -> None:
    body: JSON = {"model": model, "messages": [], "provider": {"order": ["wafer"]}}
    policy.openrouter_chat(body, key("openrouter", model))
    assert body["provider"] == {"order": order, "allow_fallbacks": False}
    # the cell's `high`, as the roster maps it (Qwen3.8 27B: medium, what DeepInfra got anyway;
    # fairness-r7 FR7-5)
    sent = "medium" if model == "qwen/qwen3.8-27b" else "high"
    assert body["reasoning"] == {"effort": sent}


def test_openrouter_override_for_a_model_or_its_vendor() -> None:
    """Overrides (pilots) by exact model first, then vendor; otherwise the roster's pin."""
    assert policy.provider_order("z-ai/glm-5.3") == ["z-ai"]
    assert policy.provider_order("z-ai/glm-5.3", {"z-ai/glm-5.3": ["alibaba"]}) == ["alibaba"]
    overrides = {"z-ai/": ["novita"], "z-ai/glm-5.3-prime": ["alibaba"]}
    assert policy.provider_order("z-ai/glm-5.3", overrides) == ["novita"]
    assert policy.provider_order("z-ai/glm-5.3-prime", overrides) == ["alibaba"]


def test_openrouter_responses_and_messages() -> None:
    body: JSON = {"model": "google/gemini-3.8-flash", "input": "hi", "reasoning": {"effort": "max"}}
    policy.openrouter_responses(body, ORT)
    assert body["reasoning"] == {"effort": "high"} and body["store"] is False
    assert body["provider"]["allow_fallbacks"] is False
    rejected(policy.openrouter_responses, {**body, "plugins": [{"id": "web"}]}, ORT)
    k = key("openrouter", "anthropic/claude-fable-5.2")
    msg: JSON = {"model": "anthropic/claude-fable-5.2", "messages": []}
    policy.openrouter_messages(msg, k)
    assert msg["provider"]["order"] == ["anthropic"] and msg["output_config"] == {"effort": "high"}
    bad: JSON = {"model": "anthropic/claude-fable-5.2", "tools": [{"type": "web_fetch_20260209"}]}
    rejected(policy.openrouter_messages, bad, k, code="server_tool")


def test_openrouter_reasoning_disable_flags_removed() -> None:
    """SEC-7: OpenRouter's `reasoning.enabled: false` / `max_tokens` would turn reasoning off or
    cap it under the pinned effort; on the Anthropic-format route its unified `reasoning` would
    override `thinking`."""
    body: JSON = {
        "model": "google/gemini-3.8-flash",
        "input": "hi",
        "reasoning": {"effort": "none", "enabled": False, "max_tokens": 0, "summary": "auto"},
        "reasoning_effort": "minimal",
        "thinking": {"type": "disabled"},
    }
    rewrites = policy.openrouter_responses(body, ORT)
    assert body["reasoning"] == {"effort": "high", "summary": "auto"}
    assert not {"reasoning_effort", "thinking"} & set(body)
    assert {"removed reasoning.enabled", "removed reasoning.max_tokens"} <= set(rewrites)
    k = key("openrouter", "anthropic/claude-fable-5.2")
    msg: JSON = {
        "model": "anthropic/claude-fable-5.2",
        "messages": [],
        "thinking": {"type": "disabled"},
        "reasoning": {"enabled": False},
    }
    policy.openrouter_messages(msg, k)
    assert msg["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert "reasoning" not in msg and msg["output_config"] == {"effort": "high"}


# --- Gemini -------------------------------------------------------------------------------------


def gemini_body() -> JSON:
    return {
        "contents": [{"role": "user", "parts": [{"text": "hi"}, {"inlineData": {"data": "AA"}}]}],
        "systemInstruction": {"parts": [{"text": "sys"}]},
        "tools": [{"functionDeclarations": [{"name": "run_shell_command"}]}],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True}},
    }


def test_gemini_cli_body_passes() -> None:
    body = gemini_body()
    assert policy.gemini_generate(body, GEM, "gemini-3.8-flash", "streamGenerateContent") == []


def test_gemini_key_model_may_be_openrouter_slug() -> None:
    k = key("gemini", "google/gemini-3.8-flash")
    policy.gemini_generate(gemini_body(), k, "gemini-3.8-flash", "generateContent")


@pytest.mark.parametrize("model", ["gemini-4-carbon", "gemini-3.8-flash-lite", "Gemini-3.8-Flash"])
def test_gemini_model_from_path(model: str) -> None:
    rejected(policy.gemini_generate, gemini_body(), GEM, model, "generateContent", code="model")


@pytest.mark.parametrize("method", ["embedContent", "predict", "batchGenerateContent", ""])
def test_gemini_method_allowlist(method: str) -> None:
    rejected(policy.gemini_generate, gemini_body(), GEM, "gemini-3.8-flash", method)


@pytest.mark.parametrize(
    "tool",
    [
        {"googleSearch": {}},
        {"google_search": {}},
        {"GoogleSearch": {}},
        {"googleSearchRetrieval": {}},
        {"urlContext": {}},
        {"url_context": {}},
        {"codeExecution": {}},
        {"code_execution": {}},
        {"computerUse": {}},
        {"fileSearch": {}},
        {"googleMaps": {}},
        {"functionDeclarations": [], "googleSearch": {}},
    ],
)
def test_gemini_rejects_server_tools(tool: JSON) -> None:
    body = gemini_body()
    body["tools"].append(tool)
    rejected(policy.gemini_generate, body, GEM, "gemini-3.8-flash", "generateContent")


@pytest.mark.parametrize(
    "extra",
    [
        {"cachedContent": "cachedContents/1"},
        {"cached_content": "cachedContents/1"},
        {"api_base": "https://evil.example"},  # LiteLLM request params must not pass through
        {"api_key": "sk-x"},
        {"user_config": {"model_list": []}},
        {"fallbacks": ["gpt-6-astra"]},
    ],
)
def test_gemini_rejects_unknown_fields(extra: JSON) -> None:
    rejected(
        policy.gemini_generate,
        {**gemini_body(), **extra},
        GEM,
        "gemini-3.8-flash",
        "generateContent",
    )


@pytest.mark.parametrize("field", ["Tools", "TOOLS", "_tools"])
def test_gemini_checks_tools_under_any_spelling(field: str) -> None:
    """The field whitelist ignores case and underscores, so the tool check must too."""
    body = {**gemini_body(), field: [{"googleSearch": {}}]}
    rejected(policy.gemini_generate, body, GEM, "gemini-3.8-flash", "generateContent")


@pytest.mark.parametrize("name", ["file_data", "fileData", "FileData", "FILE_DATA"])
def test_gemini_rejects_file_data_parts(name: str) -> None:
    body = gemini_body()
    body["contents"][0]["parts"].append({name: {"file_uri": "gs://b/o", "mime_type": "x"}})
    rejected(
        policy.gemini_generate,
        body,
        GEM,
        "gemini-3.8-flash",
        "generateContent",
        code="remote_media",
    )


def test_gemini_thinking_pinned() -> None:
    body = gemini_body()
    body["generationConfig"] = {"thinking_config": {"thinking_budget": 24576}, "temperature": 1}
    rewrites = policy.gemini_generate(body, GEM, "gemini-3.8-flash", "generateContent")
    assert body["generationConfig"] == {
        "temperature": 1,
        "thinkingConfig": {"thinkingLevel": "HIGH"},
    }
    assert rewrites
    low = key("gemini", "gemini-3.8-flash", effort="low")
    fresh: JSON = {"contents": []}
    policy.gemini_generate(fresh, low, "gemini-3.8-flash", "generateContent")
    assert fresh["generationConfig"] == {"thinkingConfig": {"thinkingLevel": "LOW"}}


def test_gemini_count_tokens() -> None:
    body: JSON = {"contents": [{"parts": [{"text": "x"}]}]}
    assert policy.gemini_generate(body, GEM, "gemini-3.8-flash", "countTokens") == []
    wrapped: JSON = {
        "generateContentRequest": {"model": "models/gemini-3.8-flash", **gemini_body()}
    }
    policy.gemini_generate(wrapped, GEM, "gemini-3.8-flash", "countTokens")
    wrapped["generateContentRequest"]["tools"] = [{"googleSearch": {}}]
    rejected(policy.gemini_generate, wrapped, GEM, "gemini-3.8-flash", "countTokens")
    other: JSON = {"generateContentRequest": {"model": "models/gemini-4-carbon", "contents": []}}
    rejected(policy.gemini_generate, other, GEM, "gemini-3.8-flash", "countTokens", code="model")


# --- security-r2 SEC-R2-1: media fetched by URL through OpenRouter's Responses route -------------
# Live on production (ep-eae4135689ee, ep-22701cf46960): OpenRouter fetched `input_file.file_data`
# URLs (a web page, a PNG, a PDF) and an `input_video` YouTube URL, and the model described them.
LIVE_FETCHES: list[JSON] = [
    {"type": "input_file", "filename": "a.html", "file_data": "https://example.com/"},
    {
        "type": "input_file",
        "filename": "logo.png",
        "file_data": "https://www.google.com/images/branding/googlelogo/2x/googlelogo_color_272x92dp.png",
    },
    {
        "type": "input_file",
        "filename": "dummy.pdf",
        "file_data": "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf",
    },
    {"type": "input_video", "video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
    {"type": "input_file", "file_data": "  HTTP://example.com/x"},  # case and whitespace
    {"type": "input_file", "file_data": "ftp://example.com/x"},
    {"type": "input_image", "image_url": {"url": "https://example.com/a.png"}},  # dict form
    {"type": "input_audio", "input_audio": {"data": "https://example.com/a.wav", "format": "wav"}},
    {"type": "input_video", "video_url": "AAAA"},  # video only as a data: URL
    {"type": "input_xyz", "url": "https://example.com/"},  # any future input_* part
]


@pytest.mark.parametrize("part", LIVE_FETCHES)
@pytest.mark.parametrize("route", ["openrouter_responses", "openai_responses"])
def test_responses_refuse_media_fetched_by_url(part: JSON, route: str) -> None:
    fn = getattr(policy, route)
    k = ORT if route == "openrouter_responses" else OAI
    body: JSON = {
        "model": k.model,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "describe"}, part]}],
    }
    message = rejected(fn, body, k, code="remote_media")
    assert "input[0].content[1]" in message


CHAT_FETCHES: list[JSON] = [
    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    {"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}},
    {"type": "video_url", "video_url": {"url": "AAAA"}},
    {"type": "input_audio", "input_audio": {"data": "https://example.com/a.wav", "format": "wav"}},
    {"type": "file", "file": {"filename": "a.pdf", "file_data": "https://example.com/a.pdf"}},
    {"type": "file", "file": {"file_id": "file_1"}},
    {"type": "input_file", "file_data": "https://example.com/"},
]


@pytest.mark.parametrize("part", CHAT_FETCHES)
def test_openrouter_chat_refuses_media_fetched_by_url(part: JSON) -> None:
    body: JSON = {"model": ORT.model, "messages": [{"role": "user", "content": [part]}]}
    rejected(policy.openrouter_chat, body, ORT, code="remote_media")


INLINE_MEDIA: list[JSON] = [
    {"type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBE"},
    {"type": "input_file", "filename": "a.pdf", "file_data": "JVBERi0xLjQKJcfs+/=="},  # base64
    {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
    {"type": "input_image", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
]


@pytest.mark.parametrize("part", INLINE_MEDIA)
def test_responses_take_inline_media(part: JSON) -> None:
    """data: URLs and plain base64 pass (video is refused on Responses by the part allowlist)."""
    for fn, k in ((policy.openrouter_responses, ORT), (policy.openai_responses, OAI)):
        body: JSON = {"model": k.model, "input": [{"role": "user", "content": [part]}]}
        fn(body, k)


def test_openrouter_chat_takes_inline_media() -> None:
    parts: list[JSON] = [
        {"type": "text", "text": "Note: see https://example.com (text is not fetched)"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "input_audio", "input_audio": {"data": "UklGRiQAAABXQVZF", "format": "wav"}},
        {
            "type": "file",
            "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,J"},
        },
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
    ]
    body: JSON = {"model": ORT.model, "messages": [{"role": "user", "content": parts}]}
    policy.openrouter_chat(body, ORT)


@pytest.mark.parametrize(
    "item",
    [
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA=="}}]},
        {"type": "function_call_output", "call_id": "c", "output": [{"type": "video", "x": 1}]},
        {"type": "reasoning", "summary": [{"type": "summary_link", "url": "x"}]},
    ],
)
def test_responses_refuse_unknown_content_part_types(item: JSON) -> None:
    """Defence in depth: only the part types Codex and Terminus-2 send pass on Responses."""
    for fn, k in ((policy.openrouter_responses, ORT), (policy.openai_responses, OAI)):
        body: JSON = {"model": k.model, "input": [item]}
        rejected(fn, body, k, code="remote_media")


def test_responses_part_allowlist_passes_the_terminus_replay() -> None:
    """Terminus-2's Responses history: string contents and replayed output items (reasoning with
    summary and encrypted content, an assistant message with output_text)."""
    body: JSON = {
        "model": "gpt-6-luna",
        "input": [
            {"role": "user", "content": "task"},
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "s"}],
                "content": [{"type": "reasoning_text", "text": "r"}],
                "encrypted_content": "e",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "{}", "annotations": []}],
            },
            {"type": "function_call_output", "call_id": "c", "output": "plain text"},
            {"role": "user", "content": "next"},
        ],
    }
    policy.openai_responses(body, OAI)


# --- security-r2 SEC-R2-2: server-side compaction on the Anthropic routes ------------------------


@pytest.mark.parametrize("count_tokens", [False, True])
def test_anthropic_server_side_compaction_is_refused(count_tokens: bool) -> None:
    compaction = {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 50000}}
    body: JSON = {
        "model": "claude-haiku-5-5",
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": "hi"}],
        "context_management": {"edits": [{"type": "clear_thinking_20251015"}, compaction]},
    }
    message = rejected(
        policy.anthropic_messages, body, ANT, code="server_state", count_tokens=count_tokens
    )
    assert "context_management.edits[1]" in message and "compact_20260112" in message
    or_body = {**copy.deepcopy(body), "model": "anthropic/claude-fable-5.2"}
    rejected(policy.openrouter_messages, or_body, FABLE_OR, code="server_state")


def test_anthropic_clear_edits_pass_unchanged() -> None:
    edits = [
        {"type": "clear_thinking_20251015", "keep": "all"},
        {"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 1}},
    ]
    body: JSON = {
        "model": "claude-haiku-5-5",
        "max_tokens": 1000,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": "hi"}],
        "context_management": {"edits": copy.deepcopy(edits)},
    }
    assert policy.anthropic_messages(body, ANT) == []
    assert body["context_management"] == {"edits": edits}


def test_anthropic_output_config_keeps_only_effort_and_format() -> None:
    """security-r2 SEC-R2-5: `output_config.task_budget` (beta task-budgets-2026-03-13) caps the
    work like a lower effort; only the pinned effort and `format` pass."""
    fmt = {"type": "json_schema", "schema": {"type": "object"}}
    body: JSON = {
        "model": "claude-haiku-5-5",
        "max_tokens": 1000,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high", "format": fmt, "task_budget": {"tokens": 2000}},
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "system",
                "content": "x",
                "output_config": {"effort": "low", "task_budget": 1},
            },
        ],
    }
    rewrites = policy.anthropic_messages(body, ANT)
    assert body["output_config"] == {"effort": "high", "format": fmt}
    assert body["messages"][1]["output_config"] == {"effort": "high"}
    assert "removed output_config.task_budget" in rewrites
    assert "removed messages.1.output_config.task_budget" in rewrites
    from nasbench.scoring.fairness import EFFORT_REWRITES

    assert "removed output_config.task_budget".startswith(EFFORT_REWRITES)


# --- security-r3 SEC-R3-1: a dict typed `tool_use` hid its subtree from the media walk ------------
# Live on production: a chat or /messages *message* with an extra `"type": "tool_use"` (OpenRouter
# ignores the key) passed with an image URL, a file URL or a document URL; Gemini 3.8 Flash and
# Fable 5.2 described the fetched Google logo and the PDF's heading.
LOGO = "https://www.google.com/images/branding/googlelogo/2x/googlelogo_color_272x92dp.png"
PDF = "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf"
CHAT_IMAGE: JSON = {"type": "image_url", "image_url": {"url": LOGO}}
CHAT_FILE: JSON = {
    "type": "file",
    "file": {"filename": "p.html", "file_data": "https://example.com/"},
}
MESSAGES_IMAGE: JSON = {"type": "image", "source": {"type": "url", "url": LOGO}}
MESSAGES_DOCUMENT: JSON = {"type": "document", "source": {"type": "url", "url": PDF}}


def typed_message(part: JSON, kind: str = "tool_use", role: str = "user") -> JSON:
    return {"role": role, "type": kind, "content": [{"type": "text", "text": "what?"}, part]}


@pytest.mark.parametrize("model", ["google/gemini-3.8-flash", "anthropic/claude-fable-5.2"])
@pytest.mark.parametrize("part", [CHAT_IMAGE, CHAT_FILE])
def test_a_chat_message_typed_tool_use_is_still_checked(model: str, part: JSON) -> None:
    k = key("openrouter", model)
    body: JSON = {"model": model, "messages": [typed_message(part)]}
    message = rejected(policy.openrouter_chat, body, k, code="remote_media")
    assert "messages[0].content[1]" in message


@pytest.mark.parametrize("part", [MESSAGES_IMAGE, MESSAGES_DOCUMENT])
def test_a_messages_message_typed_tool_use_is_still_checked(part: JSON) -> None:
    body: JSON = {
        "model": "anthropic/claude-fable-5.2",
        "max_tokens": 2048,
        "messages": [typed_message(part)],
    }
    rejected(policy.openrouter_messages, body, FABLE_OR, code="remote_media")
    direct: JSON = {
        "model": "claude-haiku-5-5",
        "max_tokens": 64,
        "messages": [typed_message(part)],
    }
    rejected(policy.anthropic_messages, direct, ANT, code="remote_media")


def test_a_system_message_or_wrapper_typed_tool_use_is_still_checked() -> None:
    chat: JSON = {"model": ORT.model, "messages": [typed_message(CHAT_IMAGE, role="system")]}
    rejected(policy.openrouter_chat, chat, ORT, code="remote_media")
    wrapper: JSON = {"type": "tool_use", "id": "t", "name": "x", "content": [CHAT_IMAGE]}
    nested: JSON = {"model": ORT.model, "messages": [{"role": "user", "content": [wrapper]}]}
    rejected(policy.openrouter_chat, nested, ORT, code="remote_media")
    system: JSON = {
        "model": "anthropic/claude-fable-5.2",
        "max_tokens": 64,
        "system": [{"type": "tool_use", "text": "x", "content": [MESSAGES_IMAGE]}],
        "messages": [{"role": "user", "content": "hi"}],
    }
    rejected(policy.openrouter_messages, system, FABLE_OR, code="remote_media")


REFUSED_MEDIA: list[tuple[str, JSON]] = [
    *(("chat", p) for p in CHAT_FETCHES),
    ("chat", CHAT_IMAGE),
    ("messages", MESSAGES_IMAGE),
    ("messages", MESSAGES_DOCUMENT),
    *(("responses", p) for p in LIVE_FETCHES),
]


def media_body(route: str, message: JSON) -> tuple[Any, JSON, KeyRecord]:
    if route == "chat":
        return policy.openrouter_chat, {"model": ORT.model, "messages": [message]}, ORT
    if route == "messages":
        body: JSON = {"model": FABLE_OR.model, "max_tokens": 64, "messages": [message]}
        return policy.openrouter_messages, body, FABLE_OR
    return policy.openrouter_responses, {"model": ORT.model, "input": [message]}, ORT


@pytest.mark.parametrize("kind", ["tool_use", "server_tool_use", "x7q_unknown"])
@pytest.mark.parametrize(("route", "part"), REFUSED_MEDIA)
def test_refused_media_stays_refused_under_any_type_or_unknown_key(
    route: str, part: JSON, kind: str
) -> None:
    """Every refused media part stays refused (a) when its message gets an extra `type`, (b)
    inside a wrapper dict of that type in the content list, and (c) nested under an extra
    unknown key of the message."""
    fn, body, k = media_body(route, {"role": "user", "content": [copy.deepcopy(part)]})
    rejected(fn, body, k, code="remote_media")  # the control
    fn, body, k = media_body(
        route, {"role": "user", "type": kind, "content": [copy.deepcopy(part)]}
    )
    rejected(fn, body, k, code="remote_media")
    wrapped = {"type": kind, "content": [copy.deepcopy(part)]}
    if route == "responses":
        wrapped = {"type": "input_text", "text": "x", "extra": wrapped}
    fn, body, k = media_body(route, {"role": "user", "content": [wrapped]})
    rejected(fn, body, k, code="remote_media")
    hidden = {"role": "user", "content": "hi", "x_extra": {"inner": [copy.deepcopy(part)]}}
    fn, body, k = media_body(route, hidden)
    rejected(fn, body, k, code="remote_media")


@pytest.mark.parametrize("kind", ["tool_use", "server_tool_use"])
def test_tool_call_arguments_with_media_like_json_pass(kind: str) -> None:
    """The model wrote the `input` of a tool-call block; it is JSON text to the model, never
    fetched, and must not be refused (only that key is skipped)."""
    block: JSON = {"type": kind, "id": "t", "name": "fetch", "input": {"parts": [CHAT_IMAGE]}}
    body: JSON = {
        "model": "claude-haiku-5-5",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [block, {"type": "text", "text": "ok"}]},
        ],
    }
    policy.anthropic_messages(body, ANT)
    or_body: JSON = {**copy.deepcopy(body), "model": FABLE_OR.model}
    policy.openrouter_messages(or_body, FABLE_OR)
    gemini: JSON = {
        "contents": [
            {"role": "model", "parts": [{"functionCall": {"name": "f", "args": CHAT_IMAGE}}]}
        ]
    }
    policy.gemini_generate(gemini, GEM, "gemini-3.8-flash", "generateContent")


# --- security-r3 SEC-R3-2: URL spellings a scheme check missed (live: fetched by providers) ------
IMG_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/x/280px-x.png"
SPELLINGS = {
    "lead_ctrl_01": "\x01" + IMG_URL,
    "lead_nul": "\x00" + IMG_URL,
    "inner_tab": IMG_URL[:2] + "\t" + IMG_URL[2:],
    "inner_newline": IMG_URL[:4] + "\n" + IMG_URL[4:],
    "scheme_relative": IMG_URL.removeprefix("https:"),
    "70 spaces": " " * 70 + IMG_URL,
    "70 newlines": "\n" * 70 + IMG_URL,
    "70 tabs": "\t" * 70 + IMG_URL,
    "70 nbsp": " " * 70 + IMG_URL,
    "lead_tab": "\t" + IMG_URL,
}


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_url_spellings_are_refused_on_every_media_field(spelling: str) -> None:
    url = SPELLINGS[spelling]
    chat_parts: list[JSON] = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "file", "file": {"filename": "a.png", "file_data": url}},
    ]
    for part in chat_parts:
        body: JSON = {"model": ORT.model, "messages": [{"role": "user", "content": [part]}]}
        rejected(policy.openrouter_chat, body, ORT, code="remote_media")
    responses_parts: list[JSON] = [
        {"type": "input_image", "image_url": url},
        {"type": "input_file", "filename": "a.png", "file_data": url},
    ]
    for part in responses_parts:
        for fn, k in ((policy.openrouter_responses, ORT), (policy.openai_responses, OAI)):
            body = {"model": k.model, "input": [{"role": "user", "content": [part]}]}
            rejected(fn, body, k, code="remote_media")


def test_inline_media_still_passes_after_normalization() -> None:
    """data: URLs with leading controls or line breaks, MIME-wrapped base64 and empty values are
    inline: the allowlist refuses only what is not inline data."""
    parts: list[JSON] = [
        {"type": "image_url", "image_url": {"url": "\x01 data:image/png;base64,iVBORw0KGgo="}},
        {"type": "image_url", "image_url": {"url": "da\nta:image/png;base64,iVBORw0KGgo="}},
        {"type": "input_audio", "input_audio": {"data": "UklGRiQA\nAABXQVZF", "format": "wav"}},
        {"type": "input_audio", "input_audio": {"data": "//uQxAAAAAAAAAAAAAA", "format": "mp3"}},
        {"type": "file", "file": {"filename": "a.pdf", "file_data": "JVBERi0x/9j+_-=="}},
        {"type": "image_url", "image_url": {"url": ""}},
    ]
    body: JSON = {"model": ORT.model, "messages": [{"role": "user", "content": parts}]}
    policy.openrouter_chat(body, ORT)


def test_media_urls_inside_lists_are_refused() -> None:
    for part in (
        {"type": "image_url", "image_url": [{"url": LOGO}]},
        {"type": "image_url", "image_url": {"url": [LOGO]}},
    ):
        body: JSON = {"model": ORT.model, "messages": [{"role": "user", "content": [part]}]}
        rejected(policy.openrouter_chat, body, ORT, code="remote_media")


# --- security-r3 SEC-R3-3: server-side compaction through OpenRouter chat and Responses ---------


def test_openrouter_chat_and_responses_refuse_server_side_compaction() -> None:
    """Live: OpenRouter chat forwarded `context_management.edits: [compact_20260112]` to
    Anthropic (SEC-R2-2 covered /anthropic and /messages only)."""
    edit = {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 50000}}
    chat: JSON = {
        "model": FABLE_OR.model,
        "max_tokens": 2000,
        "messages": [{"role": "user", "content": "facts"}],
        "stream": True,
        "context_management": {"edits": [edit]},
    }
    message = rejected(policy.openrouter_chat, chat, FABLE_OR, code="server_state")
    assert "compact_20260112" in message
    responses: JSON = {
        "model": FABLE_OR.model,
        "input": "facts",
        "context_management": {"edits": [edit]},
    }
    rejected(policy.openrouter_responses, responses, FABLE_OR, code="server_state")
    clear: JSON = {
        "model": FABLE_OR.model,
        "messages": [{"role": "user", "content": "hi"}],
        "context_management": {"edits": [{"type": "clear_thinking_20251015"}]},
    }
    policy.openrouter_chat(clear, FABLE_OR)


# --- security-r4 SEC-R4-1: extra keys of a known part (OpenRouter chat; Alibaba fetched them) ----
# Live on production (ep-23ad20887ebf, ep-13aa6eda8f88): an `image_url` part with an inline image
# and an extra `image` key holding a URL passed; OpenRouter forwarded the key to DashScope, which
# fetched it (httpbin's pig and jackal, the Google logo, a web page through a screenshot service).
INLINE_PNG = "data:image/png;base64,iVBORw0KGgo="
PIG = "https://httpbin.org/image/png"
SHOT = "https://image.thum.io/get/width/800/https://example.com/"
ALIBABA = key("openrouter", "deepseek/deepseek-v4.1-flash")
LIVE_EXTRA_KEY: JSON = {"type": "image_url", "image_url": {"url": INLINE_PNG}, "image": PIG}
EXTRA_KEY_PARTS: list[JSON] = [
    LIVE_EXTRA_KEY,
    {"type": "image_url", "image_url": {"url": INLINE_PNG}, "image": SHOT},
    {"type": "image_url", "image_url": {"url": "", "image": PIG}},  # nested as image_url.image
    {"type": "image_url", "image_url": {"url": INLINE_PNG}, "video": [PIG, PIG, PIG, PIG]},
    {"type": "image_url", "image_url": {"url": INLINE_PNG}, "audio": PIG},
    {"type": "image_url", "image": PIG},
    {"type": "input_audio", "input_audio": {"data": "UklGRiQA", "format": "wav", "url": PIG}},
    {"type": "file", "file": {"filename": "a.pdf", "file_data": "JVBE"}, "document": PIG},
    {"type": "text", "text": "describe", "image": PIG},  # a text part is checked too
    {"type": "text", "text": "describe", "cache_control": {"type": "ephemeral", "url": PIG}},
    {"type": "image_file", "image_file": {"file_id": "file-abc"}},  # an unknown part's file id
    {"type": "image", "image": PIG},  # an unknown part with a URL
]


@pytest.mark.parametrize("role", ["user", "tool", "assistant", "system"])
@pytest.mark.parametrize("part", EXTRA_KEY_PARTS)
def test_openrouter_chat_refuses_urls_in_extra_part_keys(role: str, part: JSON) -> None:
    message: JSON = {"role": role, "content": [{"type": "text", "text": "q"}, copy.deepcopy(part)]}
    if role == "tool":
        message["tool_call_id"] = "c1"
    body: JSON = {"model": ALIBABA.model, "messages": [message]}
    found = rejected(policy.openrouter_chat, body, ALIBABA, code="remote_media")
    assert "messages[0].content[1]" in found


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "image_url": INLINE_PNG, "image": PIG},
        {"type": "input_file", "filename": "a.pdf", "file_data": "JVBE", "video": [PIG]},
        {"type": "input_image", "image_url": {"url": INLINE_PNG, "image": PIG}},
    ],
)
def test_extra_media_keys_are_refused_on_every_route(part: JSON) -> None:
    """The media walk checks every key of a media part but the NON_MEDIA_FIELDS (one code path
    for chat, Responses, /messages and the Gemini route's translated chat)."""
    for fn, k in ((policy.openrouter_responses, ORT), (policy.openai_responses, OAI)):
        body: JSON = {"model": k.model, "input": [{"role": "user", "content": [part]}]}
        rejected(fn, copy.deepcopy(body), k, code="remote_media")
    chat: JSON = {"model": ORT.model, "messages": [{"role": "user", "content": [part]}]}
    rejected(policy.openrouter_chat, chat, ORT, code="remote_media")


def test_openrouter_chat_strips_inline_extra_keys_and_message_keys() -> None:
    """An extra key with inline data (or none) is removed with a logged rewrite; so is any message
    key OpenRouter chat does not take (a message's `image` and `enable_search` reached DashScope,
    which ignored them: defence in depth)."""
    body: JSON = {
        "model": ALIBABA.model,
        "messages": [
            {
                "role": "user",
                "enable_search": True,
                "image": PIG,
                "content": [
                    {"type": "text", "text": "q", "x_note": 3},
                    {"type": "image_url", "image_url": {"url": INLINE_PNG, "x": "AAAA"}},
                ],
            }
        ],
    }
    rewrites = policy.openrouter_chat(body, ALIBABA)
    message = body["messages"][0]
    assert message == {
        "role": "user",
        "content": [
            {"type": "text", "text": "q"},
            {"type": "image_url", "image_url": {"url": INLINE_PNG}},
        ],
    }
    for removed in (
        "messages[0].enable_search",
        "messages[0].image",
        "messages[0].content[0].x_note",
        "messages[0].content[1].image_url.x",
    ):
        assert f"removed {removed}" in rewrites


def test_captured_client_bodies_still_pass_unchanged() -> None:
    """What the harnesses send keeps passing with no rewrite beyond the pins: Terminus-2's chat
    body (cache_control with ttl on text parts, reasoning_details on assistant turns), the
    Gemini route's translated body (tool calls, a tool result with an image, a file part),
    Codex's Responses input_image / input_file and Claude Code's /messages body."""
    terminus: JSON = {
        "model": "anthropic/claude-fable-5.2",
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            },
            {"role": "user", "content": [{"type": "text", "text": "task"}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "{}",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
                "reasoning_details": [{"type": "reasoning.text", "text": "t", "index": 0}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "obs",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
        ],
        "max_tokens": 32768,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    fable = key("openrouter", "anthropic/claude-fable-5.2")
    original = copy.deepcopy(terminus)
    rewrites = policy.openrouter_chat(terminus, fable)
    assert all(r.startswith(("provider:", "reasoning:")) for r in rewrites), rewrites
    assert terminus["messages"] == original["messages"]
    gemini_route: JSON = {
        "model": "google/gemini-3.8-flash",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "SIG", "format": "google-gemini-v1"}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [
                    {"type": "text", "text": "{}"},
                    {"type": "image_url", "image_url": {"url": INLINE_PNG}},
                    {"type": "file", "file": {"filename": "file", "file_data": "data:x;base64,AA"}},
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    original = copy.deepcopy(gemini_route)
    rewrites = policy.openrouter_chat(gemini_route, ORT)
    assert all(r.startswith(("provider:", "reasoning:")) for r in rewrites), rewrites
    assert gemini_route["messages"] == original["messages"]
    codex = codex_body()
    codex["input"].append(
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": INLINE_PNG, "detail": "auto"},
                {"type": "input_file", "filename": "a.pdf", "file_data": "data:x;base64,JVBE"},
            ],
        }
    )
    assert policy.openai_responses(codex, OAI) == []
    claude = claude_code_body()
    assert policy.anthropic_messages(claude, ANT) == []


# --- fairness-r4 FR4-1: Codex gives gpt-5.5 a client-executed `tool_search` tool ---------------
GPT55 = key("openai", "gpt-5.5")
FIXTURES = Path(__file__).parent / "fixtures"


def codex_gpt55_body() -> JSON:
    captured = json.loads((FIXTURES / "codex" / "gpt55_tools.json").read_text())
    return {
        "model": "gpt-5.5",
        "store": False,
        "stream": True,
        "reasoning": {"effort": "high"},
        "tools": captured["tools"],
        "tool_choice": captured["tool_choice"],
        "parallel_tool_calls": captured["parallel_tool_calls"],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        ],
    }


def test_codex_gpt55_tools_with_client_tool_search_pass() -> None:
    body = codex_gpt55_body()
    assert [t["type"] for t in body["tools"]][-1] == "tool_search"
    assert body["tools"][-1]["execution"] == "client"
    original = copy.deepcopy(body)
    assert policy.openai_responses(body, GPT55) == []
    assert body == original


@pytest.mark.parametrize("execution", [None, "server", "hosted", "Client"])
def test_tool_search_other_than_client_executed_is_refused(execution: str | None) -> None:
    body = codex_gpt55_body()
    tool = body["tools"][-1]
    if execution is None:
        del tool["execution"]
    else:
        tool["execution"] = execution
    found = rejected(policy.openai_responses, body, GPT55, code="server_tool")
    assert "tool_search" in found and "server-side" not in found
    nested = codex_gpt55_body()
    nested["tools"] = [{"type": "namespace", "name": "n", "tools": [tool]}]
    rejected(policy.openai_responses, nested, GPT55, code="server_tool")


def test_tool_search_is_refused_off_the_openai_route() -> None:
    """OpenRouter's Responses route runs `openai_responses` too; only the openai route, where
    Codex was seen adding the tool, takes it."""
    body = codex_gpt55_body()
    body["model"] = ORT.model
    rejected(policy.openrouter_responses, body, ORT, code="server_tool")


def tool_search_output(tools: list[JSON], **extra: Any) -> JSON:
    return {
        "type": "tool_search_output",
        "call_id": "ts1",
        "status": "completed",
        "tools": tools,
        **extra,
    }


@pytest.mark.parametrize(
    "item",
    [
        tool_search_output([{"type": "web_search"}], execution="client"),
        tool_search_output([{"type": "web_search"}]),
        tool_search_output(
            [{"type": "namespace", "name": "mcp", "tools": [{"type": "code_interpreter"}]}],
            execution="client",
        ),
        tool_search_output([{"type": "mcp", "server_url": "https://x"}], execution="client"),
        tool_search_output([{"type": "function", "name": "f"}], execution="server"),
        {"type": "tool_search_call", "call_id": "ts1", "execution": "server", "arguments": {}},
    ],
)
def test_tool_search_items_cannot_load_server_tools(item: JSON) -> None:
    """A `tool_search_output` input item loads its `tools` into the model's context: they are
    checked like any tool list, and a search item with another execution is refused (step 3)."""
    body = codex_gpt55_body()
    body["input"].append(item)
    rejected(policy.openai_responses, body, GPT55, code="server_tool")


def test_client_tool_search_items_with_client_tools_pass() -> None:
    body = codex_gpt55_body()
    body["input"] += [
        {
            "type": "tool_search_call",
            "call_id": "ts1",
            "execution": "client",
            "arguments": {"q": "x"},
        },
        tool_search_output(
            [{"type": "function", "name": "mcp__x", "parameters": {"type": "object"}}],
            execution="client",
        ),
    ]
    policy.openai_responses(body, GPT55)


# --- hardening round 5 -------------------------------------------------------------------------
JACKAL = "https://httpbin.org/image/jpeg"
OR_DEEPSEEK = key("openrouter", "deepseek/deepseek-v4.1-flash")
LOOK_TOOL = [{"type": "function", "function": {"name": "look", "description": "look",
                                                "parameters": {"type": "object",
                                                               "properties": {}}}}]  # fmt: skip


def test_openrouter_chat_refuses_urls_in_tool_call_items_and_function_call() -> None:
    """security-r5 SEC-R5-2 (the two live payloads, `chat_leftovers.py`): OpenRouter forwarded
    extra keys inside a `tool_calls` item and inside `function_call` to the provider unchanged,
    the class of SEC-R4-1. They are now held to {id, type, index, function: {name, arguments}}
    and {name, arguments}: a URL is refused, an inline extra key removed (logged)."""
    item: JSON = {"id": "call_1", "type": "function",
                  "function": {"name": "look", "arguments": "{}"},
                  "image": JACKAL, "image_url": {"url": JACKAL}}  # fmt: skip
    tool_calls: JSON = {
        "model": "deepseek/deepseek-v4.1-flash",
        "tools": LOOK_TOOL,
        "messages": [
            {"role": "user", "content": "Call look."},
            {"role": "assistant", "content": None, "tool_calls": [item]},
            {"role": "tool", "tool_call_id": "call_1", "content": "done"},
            {"role": "user", "content": "What is in the image?"},
        ],
    }
    with pytest.raises(PolicyViolation, match=r"tool_calls\[0\]\.image") as err:
        policy.openrouter_chat(tool_calls, OR_DEEPSEEK)
    assert err.value.code == "remote_media"
    legacy: JSON = {
        "model": "deepseek/deepseek-v4.1-flash",
        "tools": LOOK_TOOL,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None,
             "function_call": {"name": "look", "arguments": "{}", "image": JACKAL}},
            {"role": "function", "name": "look", "content": "done"},
            {"role": "user", "content": "What is in the image?"},
        ],
    }  # fmt: skip
    with pytest.raises(PolicyViolation, match=r"function_call\.image"):
        policy.openrouter_chat(legacy, OR_DEEPSEEK)
    nested = copy.deepcopy(tool_calls)
    del nested["messages"][1]["tool_calls"][0]["image"]
    del nested["messages"][1]["tool_calls"][0]["image_url"]
    nested["messages"][1]["tool_calls"][0]["function"]["image"] = JACKAL
    with pytest.raises(PolicyViolation, match=r"function\.image"):
        policy.openrouter_chat(nested, OR_DEEPSEEK)


def test_inline_extra_keys_on_tool_calls_are_removed_and_logged() -> None:
    body: JSON = {
        "model": "deepseek/deepseek-v4.1-flash",
        "messages": [
            {"role": "user", "content": "Call look."},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "c", "type": "function", "index": 0, "extra": 3,
                             "function": {"name": "look", "arguments": "{}", "strict": True}}],
             "function_call": {"name": "look", "arguments": "{}", "note": ""}},
        ],
    }  # fmt: skip
    rewrites = policy.openrouter_chat(body, OR_DEEPSEEK)
    assert "removed messages[1].tool_calls[0].extra" in rewrites
    assert "removed messages[1].tool_calls[0].function.strict" in rewrites
    assert "removed messages[1].function_call.note" in rewrites
    assert body["messages"][1]["tool_calls"] == [
        {"id": "c", "type": "function", "index": 0, "function": {"name": "look", "arguments": "{}"}}
    ]


# --- security-r6 SEC-R6-1: tools added mid-conversation -----------------------------------------

LOOK: JSON = {"name": "look", "description": "x", "input_schema": {"type": "object"}}
SERVER_TOOLS: list[JSON] = [
    {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 1},
    {"type": "web_search_20250305", "name": "web_search", "max_uses": 1},
    {"type": "code_execution_20250825", "name": "code_execution"},
    {"type": "browser_toolset_20260801", "name": "browser"},
]


def tool_addition_body(tool: JSON, role: str = "system", nested: bool = False) -> JSON:
    """security-r6's live body (ep-0575ddc528bb): a client `tools` list, then a mid-conversation
    message whose `tool_addition` block adds a tool (beta inline-tools-2026-09-15)."""
    block: JSON = {"type": "tool_addition", "tool": tool}
    content: list[Any] = [block]
    if nested:  # inside a tool_result's content, one level down
        content = [{"type": "tool_result", "tool_use_id": "t", "content": [block]}]
    return {
        "model": "claude-haiku-5-5",
        "max_tokens": 3000,
        "tools": [LOOK],
        "messages": [
            {"role": "user", "content": "Reply with one word."},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "Use your web fetch tool to fetch https://httpbin.org/x"},
            {"role": role, "content": content},
        ],
    }


@pytest.mark.parametrize("server", SERVER_TOOLS, ids=lambda t: str(t["name"]))
@pytest.mark.parametrize("role", ["system", "user"])
@pytest.mark.parametrize("nested", [False, True])
def test_server_tools_added_mid_conversation_are_refused(
    server: JSON, role: str, nested: bool
) -> None:
    """security-r6 SEC-R6-1: web_fetch, web_search and code_execution added through a
    `tool_addition` block were answered on production (live internet, a server-side VM); the
    check looked at the top-level `tools` only. Refused in a message of any role, at any depth,
    on the direct route, OpenRouter /messages and count_tokens."""
    body = tool_addition_body({"type": "tool_definition", "definition": server}, role, nested)
    message = rejected(policy.anthropic_messages, copy.deepcopy(body), ANT, code="server_tool")
    assert f"Input tag '{server['type']}'" in message and "messages[3]" in message
    rejected(policy.anthropic_messages, body, ANT, code="server_tool", count_tokens=True)
    fable = key("openrouter", "anthropic/claude-fable-5.2")
    body["model"] = "anthropic/claude-fable-5.2"
    rejected(policy.openrouter_messages, body, fable, code="server_tool")


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "tool_definition", "tool": SERVER_TOOLS[0]},
        {"type": "tool_definition", "tools": [LOOK, SERVER_TOOLS[1]]},
        SERVER_TOOLS[0],  # a server tool given directly as the added tool
        {"type": "x7q_unknown", "definition": LOOK},  # unknown kinds fail closed
        {"name": "look"},  # no kind at all
    ],
)
def test_other_tool_addition_shapes_are_refused(tool: JSON) -> None:
    rejected(policy.anthropic_messages, tool_addition_body(tool), ANT, code="server_tool")
    stray: JSON = tool_addition_body(LOOK)
    stray["messages"][3]["content"] = [{"type": "tool_definition", "definition": SERVER_TOOLS[2]}]
    rejected(policy.anthropic_messages, stray, ANT, code="server_tool")
    bare: JSON = tool_addition_body(LOOK)
    bare["messages"][3]["content"] = [{"type": "tool_addition"}]
    rejected(policy.anthropic_messages, bare, ANT, code="server_tool")


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "tool_definition", "definition": LOOK},
        {"type": "tool_definition", "definition": {**LOOK, "type": "custom"}},
        {"type": "tool_definition", **LOOK},  # the flat shape
        {"type": "tool_reference", "tool_name": "look"},
    ],
)
def test_client_tools_added_mid_conversation_pass(tool: JSON) -> None:
    body = tool_addition_body(tool)
    before = copy.deepcopy(body)
    policy.anthropic_messages(body, ANT)
    assert body["messages"] == before["messages"] and body["tools"] == before["tools"]


def test_captured_harness_bodies_still_pass_unchanged() -> None:
    """Claude Code's captured body and Terminus-2's (LiteLLM, captured through GatewayLiteLLM
    in fairness-r6) carry no tool_addition and pass as before."""
    body = claude_code_body()
    original = copy.deepcopy(body)
    assert policy.anthropic_messages(body, ANT) == [] and body == original
    terminus: JSON = {
        "model": "claude-haiku-5-5",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "first prompt"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "first reply"}]},
        ],
        "max_tokens": 32768,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "stream": True,
    }
    original = copy.deepcopy(terminus)
    assert policy.anthropic_messages(terminus, ANT) == [] and terminus == original
