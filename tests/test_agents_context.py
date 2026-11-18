"""Terminus-2's context size in provider prompt tokens (fairness-r1 F1): the anchor on the last
answered call, the per-cell ratio for appended messages, the fallback after a summarization or
an unwind, and the checker staying clean at the provider-token trigger."""

from __future__ import annotations

from typing import Any

from nasbench.agents.terminus import ContextCounter
from nasbench.scoring.fairness import Thresholds, _compaction_flags  # pyright: ignore

Message = dict[str, Any]


def litellm_count(messages: list[Message]) -> int:
    """A stand-in tokenizer: one token per 4 characters of content."""
    return sum(len(str(m.get("content", ""))) // 4 for m in messages)


def msg(role: str, chars: int, **extra: Any) -> Message:
    return {"role": role, "content": "x" * chars, **extra}


def test_the_count_is_anchored_on_the_providers_usage() -> None:
    counter = ContextCounter(litellm_count, resend_state=True)
    history = [msg("system", 4_000), msg("user", 4_000)]  # 2,000 LiteLLM tokens
    assert counter.total(history) == 2_000  # nothing measured yet: ratio 1
    history.append(msg("assistant", 400))
    # Claude 5.x: the provider counted 1.486x the LiteLLM tokens, and 900 output tokens.
    counter.observe(history, prompt_tokens=2_972, output_tokens=900, reasoning_tokens=800)
    assert counter.ratio is not None and round(counter.ratio, 3) == 1.486
    assert counter.total(history) == 2_972 + 900  # the anchor itself
    history.append(msg("user", 4_000))  # an observation appended since: 1,000 LiteLLM tokens
    assert counter.total(history) == 2_972 + 900 + 1_486


def test_a_summarization_and_an_unwind_fall_back_to_the_ratio_and_kept_reasoning() -> None:
    counter = ContextCounter(litellm_count, resend_state=True)
    history = [msg("system", 4_000), msg("user", 4_000), msg("assistant", 400)]
    counter.observe(history, prompt_tokens=2_972, output_tokens=900, reasoning_tokens=800)
    reply = history[-1]
    # Unwinding pops messages below the anchor: the whole history times the ratio, plus the
    # reasoning resent with the kept reply.
    unwound = history[:2]
    assert counter.total(unwound) == 2_972
    kept = [history[0], reply]
    assert counter.total(kept) == round(1.486 * 1_100) + 800
    # A summarization replaces the messages: no anchor applies; nothing to resend for new ones.
    summary = [history[0], msg("user", 2_000)]
    assert counter.total(summary) == round(1.486 * 1_500)
    # Routes that do not resend reasoning state do not count it.
    plain = ContextCounter(litellm_count, resend_state=False)
    plain.observe(history, prompt_tokens=2_972, output_tokens=900, reasoning_tokens=800)
    assert plain.total(kept) == round(1.486 * 1_100)


def test_a_ratio_below_one_is_not_used_to_shrink_the_count() -> None:
    counter = ContextCounter(litellm_count, resend_state=False)
    history = [msg("user", 4_000), msg("assistant", 40)]
    counter.observe(history, prompt_tokens=980, output_tokens=10)  # Command A+: 0.98x
    assert counter.ratio == 1.0


def test_the_checker_is_clean_at_the_provider_token_trigger() -> None:
    """With the trigger in provider tokens, a Claude 5.x episode's largest prompt is about the
    trigger plus one observation, under the checker's (compact_at + 8K) x 1.05; counted with
    LiteLLM's tokenizer it would have reached about 342K before compacting."""
    t = Thresholds()
    at_trigger = {"compact_trigger": 230_000, "compactions": 0, "max_prompt_tokens": 241_000}
    assert _compaction_flags(at_trigger, "terminus-2", t) == []
    litellm_trigger = {**at_trigger, "max_prompt_tokens": 341_900}
    assert _compaction_flags(litellm_trigger, "terminus-2", t) != []
    compacted = {**at_trigger, "compactions": 1}
    assert _compaction_flags(compacted, "terminus-2", t) == []
