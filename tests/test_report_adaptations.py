"""Per-cell facts the report prints (hardening round 6): the effort a provider really gets
(fairness-r6 FR6-1), what the output cap bounds (FR6-2), the reasoning context, provider-stripped
thinking and OpenRouter thinking budgets (FR6-5), the prompt cache (FR6-6), and the echo and cap
checks of scripts/roster_check.py."""

from __future__ import annotations

import pytest

from nasbench.agents.adaptations import cell_adaptations, effort_rung
from nasbench.gateway.echo import cap_scope_of, echo_verdict, forwarded_reasoning
from nasbench.roster import roster
from nasbench.scoring.report import adaptation_text, effort_label, rung_label


def text(route: str, model: str, agent: str = "terminus-2") -> str:
    facts = cell_adaptations(agent, route, model, "high", 230_000)
    return adaptation_text(facts, "high") or ""


def test_reasoning_context_stripped_thinking_and_openrouter_budgets_are_printed() -> None:
    """fairness-r6 FR6-5: gpt-5.5, gpt-5.3-codex and gpt-6-luna all read '4 known
    interactions' (no adaptation), Opus 4.1's stripped thinking and the OpenRouter budgets of
    Opus 4.1 and Gemini 2.5 Pro did not show at all."""
    cells = {
        "gpt-5.5": text("openai", "gpt-5.5"),
        "gpt-5.3-codex": text("openai", "gpt-5.3-codex"),
        "gpt-6-luna": text("openai", "gpt-6-luna"),
        "opus-4.1": text("openrouter", "anthropic/claude-opus-4.1"),
        "gemini-2.5-pro": text("openrouter", "google/gemini-2.5-pro"),
    }
    assert len(set(cells.values())) == 5, cells
    assert "reasoning context all_turns" in cells["gpt-5.5"]
    assert "not the API default" in cells["gpt-5.5"]
    assert "reasoning context all_turns" in cells["gpt-6-luna"]
    assert "earlier reasoning dropped (API)" in cells["gpt-5.3-codex"]
    assert "thinking stripped by provider" in cells["opus-4.1"]
    assert "thinking budget 17,600 (OpenRouter" in cells["opus-4.1"]  # 0.8 x 22,000
    assert "thinking budget 26,214 (OpenRouter" in cells["gemini-2.5-pro"]  # 0.8 x 32,768
    haiku = text("anthropic", "claude-haiku-4-5-20251001")
    assert "thinking budget 16,384" in haiku and "OpenRouter" not in haiku


def test_a_clamped_effort_is_recorded_as_sent() -> None:
    """fairness-r6 FR6-1: OpenRouter forwards `high` as medium to Nemotron 3 Super (DeepInfra)
    and Qwen3.8 2.4T (Alibaba); the roster's effort_map makes the gateway send medium, the
    manifest record it and the report rank and name it."""
    facts = cell_adaptations("terminus-2", "openrouter", "qwen/qwen3.8-2.4t-a95b", "high", 230_000)
    assert facts["effort_wire"] == "medium"
    assert "effort sent medium" in (adaptation_text(facts, "high") or "")
    assert effort_rung("qwen/qwen3.8-2.4t-a95b", "high") == {
        "effort_rank": "2 of 3",
        "effort_above": ["xhigh"],
        "effort_lowest": False,
        "effort_ranked_as": "medium",
    }
    nemotron = effort_rung("nvidia/nemotron-3-super-120b-a12b", "high")
    assert nemotron["effort_rank"] == "2 of 2" and nemotron["effort_above"] == []
    row = {"agent": "terminus-2", "model": "qwen/qwen3.8-2.4t-a95b", "effort": "high"}
    assert effort_label(row) == "medium (pinned high)"
    assert rung_label(row) == "medium (pinned high) 2/3"
    assert rung_label({**row, **effort_rung("qwen/qwen3.8-2.4t-a95b", "high")}) == (
        "medium (pinned high) 2/3"
    )
    plain = {"agent": "terminus-2", "model": "google/gemini-3.8-flash", "effort": "high"}
    assert effort_label(plain) == "high" and rung_label(plain) == "high 3/3"


def test_the_output_cap_scope_is_recorded_and_printed() -> None:
    """fairness-r6 FR6-2: on xAI, Novita, SiliconFlow and Alibaba (Qwen3.8 2.4T) the cap bounds
    the visible reply only; Nova 2 Lite on Bedrock gets no cap at all."""
    reply = {e.id for e in roster() if e.cap_scope == "reply"}
    assert reply == {
        "x-ai/grok-4.20", "x-ai/grok-4.3", "x-ai/grok-4.5", "x-ai/grok-4.6", "x-ai/grok-4.7",
        "x-ai/grok-build-0.1", "moonshotai/kimi-k2-thinking", "moonshotai/kimi-k2.5",
        "qwen/qwen3.8-2.4t-a95b",
    }  # fmt: skip
    assert {e.id for e in roster() if e.cap_scope == "none"} == {"amazon/nova-2-lite-v1"}
    grok = cell_adaptations("terminus-2", "openrouter", "x-ai/grok-4.7", "high", 230_000)
    assert grok["output_cap_scope"] == "reply" and grok["cap_scope"] == "reply"
    assert "cap excludes reasoning" in text("openrouter", "x-ai/grok-4.7")
    assert "no output cap" in text("openrouter", "amazon/nova-2-lite-v1")
    assert "cap excludes" not in text("openrouter", "google/gemini-3.8-flash")


def test_the_prompt_cache_is_recorded_per_cell() -> None:
    """fairness-r6 FR6-6: only Claude cells get explicit breakpoints (with their TTL); the
    others cache implicitly or not at all, and their manifest no longer claims a cache TTL."""
    claude = cell_adaptations("terminus-2", "anthropic", "claude-haiku-5-5", "high", 230_000)
    assert claude["prompt_cache"] == "explicit breakpoints (ttl 1h)"
    bedrock = cell_adaptations(
        "terminus-2", "openrouter", "anthropic/claude-opus-4.1", "high", 230_000
    )
    assert bedrock["prompt_cache"] == "explicit breakpoints (ttl 5m)"
    flash = cell_adaptations("terminus-2", "openrouter", "google/gemini-3.8-flash", "high", 230_000)
    assert flash["prompt_cache"].startswith("provider implicit") and "cache_ttl_max" not in flash
    plus = cell_adaptations("terminus-2", "openrouter", "qwen/qwen3.6-plus", "high", 230_000)
    assert plus["prompt_cache"] == "none" and "no prompt cache" in adaptation_text(plus, "high")  # type: ignore[operator]


# --- the echo check (fairness-r6 FR6-1) and the cap check (FR6-2) -------------------------------


@pytest.mark.parametrize(
    ("upstream", "effort", "on"),
    [
        ({"reasoning": {"enabled": True, "effort": "medium"}}, "medium", True),
        ({"reasoning_effort": "high", "thinking": {"type": "enabled"}}, "high", True),
        ({"output_config": {"effort": "high"}, "thinking": {"type": "adaptive"}}, "high", True),
        ({"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}, "high", True),
        ({"generationConfig": {"thinkingConfig": {"thinkingBudget": 26214}}}, None, True),
        ({"reasoning": {"enabled": True}}, None, True),
        ({"inferenceConfig": {}}, None, None),
    ],
)
def test_the_forwarded_reasoning_is_read_from_every_provider_shape(
    upstream: dict[str, object], effort: str | None, on: bool | None
) -> None:
    found = forwarded_reasoning(upstream)
    assert found["effort"] == effort and found["on"] is on


def test_the_echo_check_fails_on_a_clamped_effort() -> None:
    entries = {e.id: e for e in roster()}
    ultra = entries["nvidia/nemotron-3-ultra-550b-a55b"]
    ok, detail = echo_verdict(ultra, "high", {"reasoning": {"enabled": True, "effort": "high"}})
    assert ok is True and detail["forwarded_effort"] == "high"
    clamped, detail = echo_verdict(
        ultra, "high", {"reasoning": {"enabled": True, "effort": "medium"}}
    )
    assert clamped is False and detail["expected_effort"] == "high"
    super_ = entries["nvidia/nemotron-3-super-120b-a12b"]  # effort_map high -> medium
    assert echo_verdict(super_, "high", {"reasoning": {"effort": "medium"}})[0] is True
    lightning = entries["nvidia/nemotron-3.5-lightning"]  # on_off: {enabled: true} matches
    assert echo_verdict(lightning, "high", {"reasoning": {"enabled": True}})[0] is True
    nova = entries["amazon/nova-2-lite-v1"]
    assert echo_verdict(nova, "high", {"inferenceConfig": {}})[0] is None  # not visible


@pytest.mark.parametrize(
    ("completion", "reasoning", "finish", "scope"),
    [
        (512, 400, "length", "reply+reasoning"),
        (530, 20, "length", "reply+reasoning"),  # Muse Spark: 2-4% over, respects the cap
        (2765, 2253, "length", "reply"),  # Kimi K2 Thinking on Novita
        (1244, 729, "length", "reply"),  # Qwen3.8 2.4T on Alibaba
        (19911, 3, "stop", "none"),  # Nova 2 Lite on Bedrock
        (300, 100, "stop", "reply+reasoning"),
    ],
)
def test_the_cap_check_classifies_the_scope(
    completion: int, reasoning: int, finish: str, scope: str
) -> None:
    assert cap_scope_of(512, completion, reasoning, finish) == scope


def _roster_check() -> object:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "roster_check.py"
    spec = importlib.util.spec_from_file_location("roster_check_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_roster_check_echo_fails_when_the_provider_gets_another_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fairness-r6 FR6-1's regression guard: the echo check sends the cell's request through
    this checkout's policy and fails when the effort the provider received differs from the
    roster's wire effort (a fake OpenRouter echoes `medium` for Nemotron 3 Ultra's `high`)."""
    import asyncio
    import json

    import httpx

    script: object = _roster_check()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    sent: list[dict[str, object]] = []

    def handler(effort: str, sampling: dict[str, float] | None = None) -> object:
        def answer(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            sent.append(body)
            echo = {"reasoning": {"enabled": True, "effort": effort}, "max_tokens": 16384}
            # what OpenRouter adds for DeepInfra (fairness-r7 FR7-2; the roster's value)
            echo |= {"temperature": 1.0, "top_p": 0.95} if sampling is None else sampling
            event = {"provider": "DeepInfra", "debug": {"echo_upstream_body": echo}}
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(event)}\n\n".encode(),
            )  # fmt: skip

        return answer

    ultra = next(e for e in roster() if e.id == "nvidia/nemotron-3-ultra-550b-a55b")

    async def run(effort: str, sampling: dict[str, float] | None = None) -> object:
        transport = httpx.MockTransport(handler(effort, sampling))  # type: ignore[arg-type]
        async with httpx.AsyncClient(transport=transport) as http:
            return await script.check_echo(http, ultra)  # type: ignore[attr-defined]

    good = asyncio.run(run("high"))
    assert good.ok and good.detail["upstream_reasoning"]["reasoning"]["effort"] == "high"  # type: ignore[attr-defined]
    assert good.detail["upstream_sampling"] == {"temperature": 1.0, "top_p": 0.95}  # type: ignore[attr-defined]
    assert good.detail["sent_sampling"] == {} and good.detail["provider"] == "DeepInfra"  # type: ignore[attr-defined]
    bad = asyncio.run(run("medium"))
    assert not bad.ok and "forwarded effort 'medium'" in bad.error  # type: ignore[attr-defined]
    # fairness-r7 FR7-2: sampling other than the roster's fails the check
    other = asyncio.run(run("high", {"temperature": 0.6}))
    assert not other.ok and "upstream sampling {'temperature': 0.6}" in other.error  # type: ignore[attr-defined]
    assert sent[0]["debug"] == {"echo_upstream_body": True}
    assert sent[0]["reasoning"] == {"effort": "high"}  # the policy pinned the cell's effort
