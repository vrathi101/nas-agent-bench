"""The model roster (nasbench/roster.toml): loading, validation, coverage and the facts that earlier
pilots verified (notes/pilot_diverse.md, notes/roster_v2.md)."""

from __future__ import annotations

from collections import Counter

import pytest
from pydantic import ValidationError

from nasbench.agents.adaptations import (
    cache_ttl,
    cell_adaptations,
    common_limits,
    reply_mode,
    reply_tool_choice,
)
from nasbench.agents.batch import Cell
from nasbench.gateway.pricing import Usage, call_cost, price_of
from nasbench.roster import (
    DEFAULT_BUDGET_TOKENS,
    Price,
    RosterError,
    parse,
    roster,
)

ENTRY = """
[[model]]
id = "lab/model-1"
lab = "Lab"
family = "m"
routes = ["openrouter"]
released = "2026-11-01"
tier = "mid"
price = { input = 1.0, cache_read = 0.1, cache_write = 1.0, output = 4.0 }
context = 200_000
max_output = 64_000
effort = "reasoning_effort"
levels = ["low", "high"]
provider = ["lab"]
status = "usable"
"""


def doc(entry: str = ENTRY) -> bytes:
    return f"schema = 2\n{entry}".encode()


def test_checked_in_roster_loads() -> None:
    r = roster()
    assert len(r) >= 110 and len(r.usable()) >= 100
    assert len({e.id for e in r}) == len(r)
    for entry in r:
        assert entry.status.split(":")[0] in ("usable", "broken", "excluded")
        if entry.state == "excluded":
            assert entry.reason, entry.id
            continue
        assert entry.price is not None and entry.context > 0 and entry.max_output > 0
        assert entry.levels and entry.released and entry.family, entry.id
        if "openrouter" in entry.routes:
            assert entry.provider, entry.id


def test_coverage_by_lab() -> None:
    """The lineup asked for (notes/roster_v2.md): ~15 Anthropic, ~10 Google text models, ~15
    OpenAI, 5-10 per major other lab, a few from the smaller ones."""
    labs = Counter(e.lab for e in roster() if e.state != "excluded")
    assert labs["Anthropic"] >= 15 and labs["OpenAI"] >= 15 and labs["Google"] >= 10
    for lab in ("DeepSeek", "Moonshot AI", "Zhipu AI", "Alibaba Qwen", "xAI", "Mistral"):
        assert 5 <= labs[lab] <= 10, lab
    for lab in ("Xiaomi", "MiniMax", "NVIDIA", "StepFun", "Tencent", "ByteDance Seed"):
        assert labs[lab] >= 3, lab
    assert labs["Amazon"] >= 3 and labs["Cohere"] >= 3
    muse = [e for e in roster() if e.id.startswith("meta/muse-") and e.state != "excluded"]
    llama = [e for e in roster() if e.id.startswith("meta-llama/llama-4")]
    assert len(muse) >= 5 and len(llama) == 2
    for absent in ("-pro", ":batch", "nano-banana", "omni"):
        assert not any(
            absent in e.id for e in roster() if e.state != "excluded" and e.lab == "OpenAI"
        ), absent


def test_pilot_verified_pins_and_prices_are_kept() -> None:
    """notes/pilot_diverse.md section 1 (every pilot call billed exactly these list prices)."""
    expected = {
        "x-ai/grok-4.7": (("xai",), Price(2.0, 0.5, 2.0, 6.0, 200_000, 2.0, 2.0)),
        "moonshotai/kimi-k3.1-pro": (("moonshotai",), Price(2.0, 0.2, 2.0, 10.0)),
        "moonshotai/kimi-k3": (("moonshotai",), Price(3.0, 0.3, 3.0, 15.0)),
        "deepseek/deepseek-v4-pro-0813": (("alibaba",), Price(1.122, 0.1122, 1.122, 3.366)),
        "deepseek/deepseek-v4.1-flash": (("alibaba",), Price(0.21, 0.0042, 0.21, 0.84)),
        "qwen/qwen3.8-max-prime": (("alibaba",), Price(4.0, 0.5, 4.0, 12.0)),
        "qwen/qwen3.8-27b": (("deepinfra",), Price(0.15, 0.0375, 0.15, 1.875)),
        "z-ai/glm-5.3-prime": (("alibaba",), Price(2.8, 0.56, 2.8, 8.8)),
        "z-ai/glm-5.3": (("z-ai",), Price(1.4, 0.26, 1.4, 4.4)),
        "minimax/minimax-m3": (("minimax",), Price(0.3, 0.06, 0.3, 1.2)),
        "mistralai/mistral-large-4-0": (("mistral",), Price(0.7, 0.07, 0.7, 2.1)),
        "xiaomi/mimo-v2.6-pro": (("xiaomi",), Price(0.435, 0.0036, 0.435, 0.87)),
        "nvidia/nemotron-3-ultra-550b-a55b": (("deepinfra",), Price(0.5, 0.1, 0.5, 2.2)),
        "google/gemini-4-argon": (("google-vertex", "google-ai-studio"), None),
    }
    for model, (pin, price) in expected.items():
        entry = roster().get(model)
        assert entry.provider == pin, model
        if price is not None:
            assert entry.price == price, model
    assert roster().get("qwen/qwen3.8-27b").effort == "on_off"
    assert reply_mode("google/gemini-4-carbon") == reply_mode("google/gemini-4-hydrogen") == "reply"
    assert reply_mode("mistralai/mistral-large-4-0") == "respond"
    assert reply_mode("google/gemini-2.5-pro") == reply_mode("claude-opus-5-5") == "text"


def test_reply_adapters_follow_the_format_decision() -> None:
    """notes/format_adapters.md: Gemini 4, Gemini 3.5 Flash Lite, 3.6 Flash and 3.7 Flash
    `reply_tool` (3.5 Flash and 3.8 Flash went back to text once the reasoning state is sent back,
    section 12; 3.1 Pro, 3 Flash Preview and 2.5 Pro text), Mistral Large 4 and Nemotron 3 Nano
    `respond_tool`; every other model replies in text, every Claude model included (Sonnet 5.5's
    `reply_tool_auto` and `respond_tool_auto` cut its thinking, sections 9 and 11)."""
    adapted = {e.id: e.adapters[0] for e in roster() if e.adapters}
    gemini = {
        "google/gemini-4-carbon",
        "google/gemini-4-argon",
        "google/gemini-4-hydrogen",
        "google/gemini-3.7-flash",
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash-lite",
    }
    assert adapted == {
        **{model: "reply_tool" for model in gemini},
        "mistralai/mistral-large-4-0": "respond_tool",
        "nvidia/nemotron-3-nano-30b-a3b": "respond_tool",
    }
    for model in adapted:  # each adapter's evidence is in its notes
        assert "notes/format_adapters.md" in roster().get(model).notes, model
    assert not any(e.adapters for e in roster() if e.lab == "Anthropic")
    assert (reply_mode("claude-sonnet-5-5"), reply_tool_choice("claude-sonnet-5-5")) == (
        "text",
        None,
    )
    assert reply_tool_choice("google/gemini-3.7-flash") == "required"
    assert reply_mode("google/gemini-3.8-flash") == reply_mode("google/gemini-3.5-flash") == "text"
    assert (
        reply_mode("nvidia/nemotron-3-nano-30b-a3b"),
        reply_tool_choice("nvidia/nemotron-3-nano-30b-a3b"),
    ) == ("respond", "required")
    assert reply_tool_choice("claude-haiku-5-5") is None
    assert reply_mode("claude-haiku-5-5") == "text"
    facts = cell_adaptations("terminus-2", "anthropic", "claude-sonnet-5-5", "high", 230_000)
    assert (facts["reply_mode"], facts["reply_tool_choice"], facts["adapters"]) == (
        "text",
        None,
        [],
    )
    facts = cell_adaptations("terminus-2", "openrouter", "x-ai/grok-4.7", "high", 230_000)
    assert (facts["reply_mode"], facts["reply_tool_choice"]) == ("text", None)


CLAUDE = ENTRY.replace('id = "lab/model-1"', 'id = "lab/claude-1"').replace(
    'lab = "Lab"', 'lab = "Anthropic"'
)


@pytest.mark.parametrize("adapter", ["reply_tool", "respond_tool"])
def test_a_claude_model_cannot_force_a_tool_call(adapter: str) -> None:
    """Anthropic answers a forced tool_choice with thinking on with a 400, or turns thinking
    off (notes/gateway_cli_config.md)."""
    forced = CLAUDE.replace('status = "usable"', f'adapters = ["{adapter}"]\nstatus = "usable"')
    with pytest.raises(RosterError, match="cannot force a tool call"):
        parse(doc(forced))
    auto = CLAUDE.replace('status = "usable"', 'adapters = ["reply_tool_auto"]\nstatus = "usable"')
    assert parse(doc(auto)).get("lab/claude-1").adapters == ("reply_tool_auto",)
    other_lab = ENTRY.replace('status = "usable"', f'adapters = ["{adapter}"]\nstatus = "usable"')
    assert parse(doc(other_lab)).get("lab/model-1").adapters == (adapter,)


def test_gemini_ids_resolve_on_both_routes() -> None:
    r = roster()
    carbon = r.get("google/gemini-4-carbon")
    assert r.get("gemini-4-carbon", "gemini") is carbon is r.get("google/gemini-4-carbon", "gemini")
    assert r.find("gemini-4-carbon", "openrouter") is None
    assert r.find("google/gemini-4-carbon", "anthropic") is None
    assert price_of("gemini-4-carbon") is carbon.price
    assert carbon.route_id("gemini") == "gemini-4-carbon"


def test_effort_mapping() -> None:
    r = roster()
    assert r.get("claude-opus-5-5").wire_effort("max") == "max"
    haiku45 = r.get("claude-haiku-4-5-20251001")
    assert haiku45.effort == "budget" and not haiku45.effort_param
    assert haiku45.thinking_budget("high") == DEFAULT_BUDGET_TOKENS["high"] == 16_384
    assert r.get("claude-opus-4-5-20251101").effort_param
    assert r.get("mistralai/codestral-2508").wire_effort("none") is None
    with pytest.raises(RosterError, match="not available"):
        r.get("x-ai/grok-4.7").wire_effort("max")


def test_common_track_context_policy() -> None:
    """Compact at 230K, or at 85% of a smaller window, minus whatever lets the free tokens, three
    output caps, two observations and the harness notes fit in the window, and the summary
    call's prompt in the model's prompt limit (recorded per cell in the manifest; fairness-r1
    F1: 170K + 8K + 22K filled o3's 200K window; fairness-r3 FR3-3: an observation is up to
    30,000 bytes, 15K tokens at 2 bytes per token since the 2026-11-16 integration (10K at 3
    before); 2026-11-16, the pre-compaction notice: the turn that passes the trigger, the notice
    turn and the summary call each need a full output cap; precompact-fix RC-2: the prompt
    limit)."""
    from nasbench.agents.adaptations import (
        HARNESS_NOTE_TOKENS,
        OBSERVATION_TOKENS,
        SUMMARY_FREE_TOKENS,
    )
    from nasbench.roster import roster

    assert common_limits("claude-opus-5-5", 230_000).compact_at == 230_000
    o3 = common_limits("o3", 230_000)
    assert (o3.compact_at, o3.max_input_tokens, o3.max_output_tokens) == (95_635, 103_635, 22_000)
    assert OBSERVATION_TOKENS == 15_000 and HARNESS_NOTE_TOKENS == 365
    glm5 = common_limits("z-ai/glm-5", 230_000)  # 202,752-token window, cap 22,413
    assert glm5.compact_at == 202_752 - 8_000 - 3 * 22_413 - 2 * OBSERVATION_TOKENS - 365
    facts = cell_adaptations("terminus-2", "openai", "o3", "high", 230_000)
    assert facts["compact_at"] == 95_635 and facts["max_output_tokens"] == 22_000
    assert facts["observation_bytes"] == 30_000
    assert common_limits("meta/muse-glimmer-30b", 230_000).compact_at == 57_724
    # every window of 357K and up keeps 230K, except where the prompt limit binds: the five
    # 400K GPT-5.x models document 272K for the prompt, which the summary call's prompt must fit
    # (precompact-fix RC-2: 230,000 - (230,000 + 8,000 + 2 x 32,768 + 2 x 15,000 + 365 - 272,000))
    for model in ("gpt-5", "gpt-5.1", "gpt-5.2", "gpt-5.3-codex", "gpt-5.4-mini"):
        limits = common_limits(model, 230_000)
        assert (limits.compact_at, limits.max_input_tokens) == (168_099, 176_099), model
        assert common_limits(model, 30_000).compact_at == 30_000
    assert common_limits("gpt-6-astra", 230_000).compact_at == 230_000  # 922K prompt limit
    # o3's API default drops earlier-turn reasoning (fairness-r8 FR8-3): not counted
    assert facts["compact_unit"] == (
        "provider prompt tokens (resent reasoning not counted: the provider drops it)"
    )
    luna = cell_adaptations("terminus-2", "openai", "gpt-6-luna", "high", 230_000)
    assert luna["compact_unit"] == "provider prompt tokens incl. resent reasoning"
    for entry in roster():
        if not entry.usable or entry.context <= 0:
            continue
        for trigger in (230_000, 30_000):  # production, and the pilots' smallest
            limits = common_limits(entry.id, trigger)
            cap = limits.max_output_tokens
            # the notice turn's call: the turn that passed the trigger added an observation and
            # a reply, the notice turn adds the notes and one more observation
            notice_call = limits.compact_at + 2 * OBSERVATION_TOKENS + cap + HARNESS_NOTE_TOKENS
            assert notice_call + cap <= entry.context, entry.id
            # the summary call: also the notice turn's reply and the summary prompt
            summary_call = notice_call + cap + SUMMARY_FREE_TOKENS
            assert summary_call + cap <= entry.context, entry.id
            # both prompts (without their output cap) fit the model's prompt limit (RC-2)
            assert notice_call <= entry.input_limit, entry.id
            assert summary_call <= entry.input_limit, entry.id
            assert limits.max_input_tokens == limits.compact_at + SUMMARY_FREE_TOKENS
    facts = cell_adaptations("claude-code", "anthropic", "claude-sonnet-4-5-20250929", "high", 1)
    assert facts["thinking_budget"] == 16_384 and facts["effort_wire"] == "high"


# compact_at at 230K by (window, output cap) after the 2026-11-16 integration (an observation
# counts 15K tokens, the restart note's new text 365 note tokens): every usable model of
# notes/hardening.md "Integration for the OpenAI run", 10,030 below the precompact-fix values.
COMPACT_AT_230K = {
    "meta/muse-glimmer-30b": 57_724,  # 131,072, cap 11,661 (was 67,754)
    "cohere/command-a-plus": 91_235,  # 192,000, cap 20,800 (101,265)
    "minimax/minimax-m2.7": 93_767,  # 196,608, cap 21,492 (103,797)
    "o3": 95_635,  # 200,000, cap 22,000 (105,665)
    "claude-haiku-4-5-20251001": 95_635,
    "z-ai/glm-5.1": 97_148,  # 202,752, cap 22,413 (107,178)
    "cohere/command-a": 193_059,  # 256,000, cap 8,192 (203,089)
    "x-ai/grok-build-0.1": 126_435,  # 256,000, cap 30,400 (136,465)
    "nvidia/nemotron-3-super-120b-a12b": 174_627,  # 262,144, cap 16,384 (184,657)
    "moonshotai/kimi-k2.6": 129_813,  # 262,144, cap 31,322 (139,843)
    "amazon/nova-pro-v1": 230_000,  # 300,000, cap 5,120 (unchanged)
    "gpt-5.4-mini": 168_099,  # 400,000 with a 272K prompt limit, cap 32,768 (178,129)
    "x-ai/grok-4.7": 230_000,  # 500,000 (unchanged)
    "gpt-6-astra": 230_000,  # 1,050,000 with 922K prompts (unchanged)
}


def test_compact_at_after_the_integration() -> None:
    """The 2026-11-16 change (precompact-fix RC-3 item 2): an observation counts
    15K tokens, so 41 usable models compact 10,030 tokens earlier (10K for the observations, 30
    for the longer restart note); none changes at the pilots' 30K."""
    for model, compact_at in COMPACT_AT_230K.items():
        assert common_limits(model, 230_000).compact_at == compact_at, model
        assert common_limits(model, 30_000).compact_at == 30_000, model


def test_cache_ttl_limited_where_the_endpoint_refuses_it() -> None:
    """Amazon Bedrock refuses `cache_control.ttl` (Opus 4.1 via OpenRouter)."""
    assert cache_ttl("anthropic/claude-opus-4.1", "1h") == "5m"
    assert cache_ttl("anthropic/claude-fable-5.2", "1h") == "1h"
    assert cache_ttl("claude-opus-5-5", "5m") == "5m"


def test_cells_are_checked_against_the_roster() -> None:
    Cell(agent="terminus-2", route="openrouter", model="mistralai/codestral-2508", effort="none")
    bad = [
        {"agent": "terminus-2", "route": "openrouter", "model": "x-ai/grok-4.7", "effort": "max"},
        {"agent": "terminus-2", "route": "openrouter", "model": "mistralai/codestral-2508"},
        {"agent": "codex", "route": "anthropic", "model": "claude-opus-5-5"},
        {"agent": "gemini-cli", "route": "openrouter", "model": "google/gemini-4-carbon"},
        {"agent": "terminus-2", "route": "openrouter", "model": "meta-llama/llama-guard-4-12b"},
        {"agent": "terminus-2", "route": "anthropic", "model": "unknown-model"},
    ]
    for cell in bad:
        with pytest.raises(ValidationError):
            Cell.model_validate(cell)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (('status = "usable"', 'status = "broken"'), "status"),
        (('status = "usable"', 'status = "usable:fine"'), "status"),
        (('routes = ["openrouter"]', 'routes = ["bedrock"]'), "routes"),
        (('provider = ["lab"]\n', ""), "provider pin"),
        (('effort = "reasoning_effort"', 'effort = "none"'), "none"),
        (('levels = ["low", "high"]', 'levels = ["turbo"]'), "levels"),
        (('tier = "mid"', 'tier = "huge"'), "tier"),
        (("context = 200_000\n", ""), "missing"),
        (('lab = "Lab"', 'lab = "Lab"\ncolour = "red"'), "unknown fields"),
        (('routes = ["openrouter"]', 'routes = ["openrouter", "gemini"]'), "google"),
        (('effort = "reasoning_effort"', 'effort = "on_off"'), "on_off"),
        (('status = "usable"', 'adapters = ["xml_tool"]\nstatus = "usable"'), "adapters"),
        (
            ('status = "usable"', 'adapters = ["reply_tool", "respond_tool"]\nstatus = "usable"'),
            "adapters",
        ),
    ],
)
def test_validation(change: tuple[str, str], message: str) -> None:
    assert parse(doc()).get("lab/model-1").usable
    with pytest.raises(RosterError, match=message):
        parse(doc(ENTRY.replace(*change)))


def test_duplicates_and_schema() -> None:
    with pytest.raises(RosterError, match="duplicate"):
        parse(doc(ENTRY + ENTRY))
    with pytest.raises(RosterError, match="schema"):
        parse(ENTRY.encode())
    excluded = '[[model]]\nid = "lab/guard"\nlab = "Lab"\nroutes = ["openrouter"]\n'
    assert parse(doc(excluded + 'status = "excluded:a guard model"\n')).get("lab/guard").reason


def test_claude_may_carry_the_strict_respond_tool_with_auto() -> None:
    """`respond_tool_auto` (tool_choice auto, strict schema) is the other adapter a Claude model
    may carry (notes/format_adapters.md 11)."""
    auto = CLAUDE.replace(
        'status = "usable"', 'adapters = ["respond_tool_auto"]\nstatus = "usable"'
    )
    assert parse(doc(auto)).get("lab/claude-1").adapters == ("respond_tool_auto",)


def test_dated_price_changes_apply_on_their_dates() -> None:
    """The gateway prices a call at the rate in effect on its date (notes/roster_mock/openai.md
    5: gpt-5.6-sol's promotion until 2026-11-30 was logged at the base price, about 26% above
    the bill). An undated row only labels a cost-table column; the long-context rule stays."""
    nov, dec = 1_794_614_400.0, 1_796_169_600.0  # 2026-11-14, 2026-12-02 (UTC)
    sol = roster().get("gpt-5.6-sol")
    promo = sol.price_at(nov)
    assert promo is not None and (promo.input, promo.output) == (3.2, 13.4)
    assert promo.long_context_threshold == 272_000
    assert sol.price_at(dec) == sol.price and sol.price_at(None) == sol.price
    carbon = roster().get("google/gemini-4-carbon")
    assert carbon.price_at(nov) == carbon.price
    later = carbon.price_at(dec)
    assert later is not None and later.input == 4.0
    usage = Usage(input_tokens=100_000, output_tokens=100_000)  # below the long-context step
    assert call_cost("gpt-5.6-sol", usage, nov) == (pytest.approx(0.32 + 1.34), "list")
    assert call_cost("gpt-5.6-sol", usage, dec) == (pytest.approx(0.4 + 2.0), "list")
    undated = ENTRY.replace(
        "context = 200_000",
        'price_changes = [{ label = "maybe", input = 9.0, cache_read = 1.0, cache_write = 9.0, '
        "output = 9.0 }]\ncontext = 200_000",
    )
    entry = parse(doc(undated)).get("lab/model-1")
    assert entry.price_at(nov) == entry.price
    for bad, message in (
        ('until = "soon"', "date"),
        ("from = 2026-12-01, until = 2026-11-01", "before"),
        ("when = 2026-12-01", "unknown"),
    ):
        row = (
            f"price_changes = [{{ label = 'x', {bad}, input = 1.0, cache_read = 1.0, "
            "cache_write = 1.0, output = 1.0 }]\ncontext = 200_000"
        )
        with pytest.raises(RosterError, match=message):
            parse(doc(ENTRY.replace("context = 200_000", row)))
