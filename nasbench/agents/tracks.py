"""Which comparison track each agent belongs to, and the context policy each track uses (UX-3).

- native: the vendor CLIs, each with its own model family (Claude Code, Codex, Gemini CLI). They
  keep their own compaction ("native"): how a vendor's CLI manages context is part of what that
  track measures.
- common: one scaffold for every model (Terminus-2, and any other non-vendor scaffold that joins
  the track). Everything but the model is held equal, compaction included ("equal": summarize at
  the common `compact_tokens`, default 230K).
- exploratory: other Harbor agents (OpenCode, Pi). The harness cannot set their compaction
  trigger, so they keep their own ("native"); they are outside the headline comparisons.
- cross: a vendor CLI with another lab's model (Claude Code or Codex through OpenRouter, keyed
  on the roster's `lab`; fairness-r2 FR2-7). The CLI keeps its own compaction and its own
  assumptions about a model it does not know; reported apart, outside the native tables and
  the harness effects.

Reasoning state (the second track rule; notes/roster_v2.md, "Reasoning state"): what each track
does with the provider state that comes back with a reply (Anthropic thinking blocks with their
signatures, OpenAI encrypted reasoning items, OpenRouter `reasoning_details` such as Gemini's
thought signatures):
- native: the CLI's own handling (Claude Code keeps thinking blocks and sends clear_thinking
  keep: all; Codex keeps encrypted reasoning and sends `reasoning.context: "all_turns"` for
  GPT-6.x and GPT-5.6 only, nothing for gpt-5.5 and older, whose earlier-turn reasoning only its
  exec tool loop keeps; the gateway restores Gemini CLI's signatures);
- common: "resend" -- every reply's state is kept with it in the history and sent back unchanged
  (Anthropic blocks in the order the API returned them) on every route that returns it
  (`terminus_llm`, item 5), and the provider is asked to keep it where the API has a switch:
  Anthropic clear_thinking keep: all on the anthropic route, OpenAI `reasoning.context:
  "all_turns"` for the roster's `reasoning_context` models (GPT-6.x, 5.6, 5.5, 5.4, 5.4-mini;
  hardening round 4, fairness-r4 FR4-3 / FR4-4). On gpt-5.3-codex and older there is no switch
  (all_turns is a 400) and earlier-turn reasoning is dropped: a reported track difference.
  Some OpenRouter providers discard the resent state (the prompt is the same with and without
  it; fairness-r7 FR7-1): roster `state_kept`, reported per cell (`state_kept_by_provider`);
- exploratory: the agent's own.

Credentials (the third track rule; hardening key split, 2026-11-15, notes/hardening.md "Key
split"): which episode keys exist and where they live.
- common: "split". Terminus-2's LLM loop runs in the Harbor host, so the sandbox needs only the
  nas routes: its key (`/etc/nas/env`) has scope "nas" and is refused (403, logged) on every
  model route; the host's model calls use a second key of scope "llm" (refused on /nas), kept
  in the host process's memory only. A scaffold joins the common track only with its LLM loop
  outside the sandbox.
- native, exploratory, cross: "combined". The CLI calls the model from inside the sandbox, so
  the sandbox holds one key for both (as before the split; out of scope of the split, recorded
  per cell as `credentials`): an agent script there can call the model with it.

Stdlib only: scoring and the agents share it.
"""

from __future__ import annotations

from typing import Literal

Track = Literal["native", "common", "exploratory", "cross"]
ContextPolicy = Literal["native", "equal"]

AGENT_TRACKS: dict[str, Track] = {
    "claude-code": "native",
    "codex": "native",
    "gemini-cli": "native",
    "terminus-2": "common",
    "opencode": "exploratory",
    "pi": "exploratory",
}
# The lab whose models each vendor CLI is native to (roster `lab`).
NATIVE_LABS: dict[str, str] = {
    "claude-code": "Anthropic",
    "codex": "OpenAI",
    "gemini-cli": "Google",
}
TRACK_CONTEXT_POLICY: dict[Track, ContextPolicy] = {
    "native": "native",
    "common": "equal",
    "exploratory": "native",
    "cross": "native",
}
ReasoningStatePolicy = Literal["native", "resend"]
TRACK_REASONING_STATE: dict[Track, ReasoningStatePolicy] = {
    "native": "native",
    "common": "resend",
    "exploratory": "native",
    "cross": "native",
}


KeyMode = Literal["split", "combined"]
TRACK_KEYS: dict[Track, KeyMode] = {
    "native": "combined",
    "common": "split",
    "exploratory": "combined",
    "cross": "combined",
}
KEY_MODE_TEXT: dict[KeyMode, str] = {
    "split": (
        "split: the sandbox's key (/etc/nas/env) is accepted only on the nas routes and refused "
        "(403, logged as a violation) on every model route; the Harbor host's model calls use a "
        "second, LLM-only key bound to the same episode, model, effort and route policy, held in "
        "the host process's memory and never written into the sandbox (hardening key split, "
        "2026-11-15)"
    ),
    "combined": (
        "combined: one episode key in the sandbox for the nas routes and the CLI's model calls, "
        "so agent scripts can call the episode's model with it too (the rule before the key "
        "split)"
    ),
}


def key_mode(agent: str) -> KeyMode:
    """The cell's credentials (by the agent's track; module docstring)."""
    return TRACK_KEYS[AGENT_TRACKS.get(agent, "exploratory")]


def track_of(agent: str, model: str | None = None) -> Track:
    """The cell's track: the agent's, except a vendor CLI with a model of another lab (by the
    roster; `model` given) is "cross". Unknown agents are exploratory; a model outside the roster
    keeps the agent's track."""
    track = AGENT_TRACKS.get(agent, "exploratory")
    lab = NATIVE_LABS.get(agent)
    if track != "native" or lab is None or model is None:
        return track
    from nasbench.roster import roster

    entry = roster().find(model)
    return "cross" if entry is not None and entry.lab != lab else track
