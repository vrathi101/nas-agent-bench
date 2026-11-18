"""Every way the harness treats a model, a family or a track differently, in one place.

Harness fixes may make a model work correctly (protocol, formats, provider, limits) but must not
coach it or change its task. The per-model facts (reply adapter, effort mapping, provider pin,
context window, output limit) live in the roster (`nasbench/roster.toml`); this module turns
them into what each agent does and records it per cell in each batch manifest
(`matrix.build_manifest`, key `harness`). report.py reads the manifests of the reported batches
and lists every cell that differs from the default in its "Adaptations and known interactions"
section, with an `adaptations` column in cells.csv and episodes.csv (`report.adaptation_text`;
fairness-r2 FR2-3; notes/roster_v2.md, "Harness adaptations"). Known harness-model
interactions (roster `interactions`, AGENT_INTERACTIONS, ROUTE_INTERACTIONS) are reported the
same way, never adapted. Changes to agent-facing text are listed in AGENT_FACING_CHANGES, also
recorded in the manifest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from nasbench.agents.models import roster_entry
from nasbench.agents.tracks import KEY_MODE_TEXT, key_mode, track_of
from nasbench.roster import MIN_BUDGET_TOKENS, Adapter, CacheTTL

# How a model's Terminus-2 replies travel: "text" (the message text, upstream's way), "reply"
# (one declared `reply(text)` tool whose `text` is the reply) or "respond" (`respond(analysis,
# plan, commands, task_complete)`, serialized back to Terminus-2's JSON). The harness sends the
# same prompt and JSON protocol to every model; some providers add their own hidden prompt (roster
# `prompt_overhead`, recorded per cell as `provider_prompt_overhead`; fairness-r8 FR8-1). The
# roster's `adapters` field says which models need which transport, and with which tool_choice
# (notes/format_adapters.md has the evidence and the rule):
# - `reply_tool`: Gemini 4, Gemini 3.6 and 3.7 Flash and 3.5 Flash Lite (Gemini 4 otherwise
#   answers with malformed native function calls, notes/pilot_mock.md 8; 3.5 Flash Lite reasons on
#   few later calls in text even with the reasoning state sent back, 3.7 Flash writes imagined
#   episodes on its first turns; notes/format_adapters.md 12). Gemini 3.5 and 3.8 Flash reply in
#   text since the reasoning state goes back; 3.1 Pro, 3 Flash Preview and 2.5 Pro stay on text;
# - `reply_tool_auto`: the same tool with "auto" (no tool call = the message text), the only
#   adapter a Claude model may carry (a forced tool call on Claude is a 400 or turns thinking off).
#   No roster model carries it: on Sonnet 5.5 it fixed the XML tool-call text but cut thinking
#   (notes/format_adapters.md 9), so every Claude model replies in text;
# - `respond_tool`: Mistral Large 4 (otherwise an invented `bash` tool, notes/pilot_diverse.md 1)
#   and Nemotron 3 Nano (otherwise spec JSON, invented tool calls, empty replies);
# - `respond_tool_auto`: the `respond` tool with "auto" and a strict schema (the provider holds
#   the arguments to it), the other adapter a Claude model may carry (notes/format_adapters.md 11).
ReplyMode = Literal["text", "reply", "respond"]
ToolChoice = Literal["required", "auto"]
_TRANSPORTS: dict[Adapter, tuple[ReplyMode, ToolChoice]] = {
    "reply_tool": ("reply", "required"),
    "reply_tool_auto": ("reply", "auto"),
    "respond_tool": ("respond", "required"),
    "respond_tool_auto": ("respond", "auto"),
}

# Terminus-2's JSON parser: a third auto-fix after upstream's two (notes/format_adapters.md). A
# reply whose JSON strings hold raw control characters (newlines, tabs) is loaded leniently; the
# model then sees upstream's warning "AUTO-CORRECTED: <this> - please fix this in future
# responses", as for upstream's own fixes.
RAW_CONTROL_FIX = "Accepted raw control characters (newlines, tabs) inside JSON strings"
TERMINUS_AUTO_FIXES: tuple[str, ...] = (
    "Fixed incomplete JSON by adding missing closing brace",  # upstream
    "Extracted JSON from mixed content",  # upstream
    RAW_CONTROL_FIX,
)

# The common track's output cap per Terminus-2 call (notes/pilot_gpu.md 5.2): the same for every
# model, or lower where the model's own limit or a small window requires it (`common_limits`). It
# covers reasoning and reply, except on the endpoints whose roster `cap_scope` says it bounds the
# reply only or nothing (fairness-r6 FR6-2; recorded per cell as `output_cap_scope`).
TERMINUS_MAX_OUTPUT_TOKENS = 32_768
# Terminus-2 summarizes once fewer than this many tokens of its context limit are free
# (Terminus2Options.proactive_summarization_threshold, default).
SUMMARY_FREE_TOKENS = 8_000
# Terminus-2 cuts each turn's pane output (all commands of one reply) to this many bytes, keeping
# the first and last halves (`NasTerminus2._limit_output_length`; upstream's 10,000 cut the middle
# third out of docs/CLI.md, fairness-r3 FR3-3). 30,000 is Claude Code's default Bash output limit.
TERMINUS_OBSERVATION_BYTES = 30_000
# Room kept for one more observation (pane output, at most TERMINUS_OBSERVATION_BYTES) on top of
# the trigger, the free tokens and the output cap, so the last turn before a summarization and
# the summarization calls fit in the window (fairness-r1 F1: 170K + 8K + 22K filled a 200K
# window; 3K until fairness-r3 FR3-3 raised the cap from 10,000 bytes). 15K tokens: 30,000 bytes
# at 2 bytes per token, the bound used for every other harness text, and a typical bound for a
# 30-KB numeric training log (13.7-15K o200k tokens; precompact-fix RC-3), not a worst case:
# dense numeric or ID tables reach about 1.6 bytes per token in o200k (18.5K per 30 KB),
# base64/hex 17-22K, and digit-splitting tokenizers about 1 byte per token (30K) (round 9:
# fairness-r9 FR9-4, soak-r9 SOAK-R9-2, security-r9 SEC-R9-6; raising it is an open question,
# RC-3). It was 10K (3 bytes
# per token, typical text) until 2026-11-16 (notes/hardening.md
# "Integration for the OpenAI run"): with 10K, two such logs around the trigger pushed a GPT-5.x
# summary prompt past its 272K prompt limit. The summarization calls' runtime bound
# (`terminus.NasTerminus2._summary_room`, at 2 bytes per token) still cuts their output room
# when a tokenizer that splits digits goes lower (a reply cut there is kept), or, past a model's
# prompt limit, does not send the call.
OBSERVATION_TOKENS = 15_000

# The pre-compaction notice (2026-11-16; notes/hardening.md "Pre-compaction
# notice and terminal restart"): the first time Terminus-2's counted context passes compact_at in
# a compaction cycle it does not summarize yet; this text goes at the top of the next user message
# (the observation of the model's last turn) and the model takes exactly one more normal turn
# (its commands run as usual); at the next check upstream's summarization runs whatever the count.
# One notice per cycle, reset after every summarization (a failed one included); a summarization
# after a context-length error gets none. The same text for every model.
PRECOMPACT_NOTICE = (
    "Context notice: your context is about to be compacted. After this turn you will be asked to "
    "summarize your work, and your conversation history will then be replaced by that summary. "
    "Use this turn to save anything you will want later (plan, results, candidate specs, job IDs, "
    "open questions) to files under /work, for example /work/NOTES.md. Jobs keep running and the "
    "deadline is unchanged."
)
# The notice turn's own observation (the output of the commands the model ran to save its work,
# cut to TERMINUS_OBSERVATION_BYTES, with upstream's warnings or the continuation text), which
# upstream's summarization would drop (soak-r4 SOAK-R4-3), goes at the top of the handoff after
# this label (precompact-fix PCP-1, option (b): the continuing agent sees it; the summary and
# answers steps do not, so the window rule needs no room for it). The same for every model.
PRECOMPACT_OUTPUT_LABEL = (
    "Output of the commands the previous agent ran in its last turn, after the context notice "
    "(it did not see this output before handing off):"
)
# The note at the top of the next user message after the harness restarted the agent's ended
# terminal (TERMINAL_ENDED_POLICY "restart"; security-r8 SEC-R8-3 policy (b)).
# True wherever the end is seen (a failed send, a pane poll, after the reply's last command,
# before a turn: precompact review F4): the rest of the reply is dropped only when the end came
# before it was sent; "after your last command" was false for an end during a reply.
TERMINAL_RESTART_NOTE = (
    "Note: the terminal session ended (for example after exit, tmux kill-server or killing all "
    "your processes) and a new terminal was started. Any commands of your last reply that had "
    "not been sent when it ended were not run. Files are kept; processes started from the old "
    "terminal may have stopped. Jobs submitted with nas are not affected."
)
# What happens when the agent ends its own terminal on the common track (its tmux server or
# session is gone: `tmux kill-server`, `exit` in the top shell, `kill -9 -1` as the agent user),
# the single switch of security-r8 SEC-R8-3: "restart" (policy (b), the track rule since
# 2026-11-16) starts a new tmux session set up exactly as the first one (same user, working
# directory, environment, pane size, history limit; the pane log is appended to), drops the
# unexecuted rest of the reply that was running (recorded, never sent) and puts
# TERMINAL_RESTART_NOTE at the top of the next user message, at most TERMINAL_RESTART_MAX times
# per episode; the next end (or a restart that fails) falls back to "end". "end" (policy (a),
# hardening round 8, bit for bit): the loop stops, the episode stays open and closes at its
# deadline as "terminal_ended", a normal close (`void.NORMAL_CLOSE`).
TerminalEndedPolicy = Literal["restart", "end"]
TERMINAL_ENDED_POLICY: TerminalEndedPolicy = "restart"
TERMINAL_RESTART_MAX = 25
# Tokens a turn's user message can carry beyond its observation: the notice and a restart note
# with their separators, at a worst case of 2 bytes per token (English text).
HARNESS_NOTE_TOKENS = math.ceil(
    len(f"{PRECOMPACT_NOTICE}\n\n{TERMINAL_RESTART_NOTE}\n\n".encode()) / 2
)
# The pre-compaction window rule (`common_limits`): with the notice, the summary call comes after
# two full turns past the last check below the trigger, each with an observation and a reply of up
# to the output cap: the turn whose history passes compact_at (prompt <= compact_at + one
# observation), the notice turn (its prompt adds that turn's reply, the notes and one more
# observation) and the summary call (its prompt adds the notice turn's reply and the summary
# prompt with TASK.md, at most the free tokens; it needs one more output cap): compact_at + the
# free tokens + 3 x the output cap + 2 observations + HARNESS_NOTE_TOKENS <= the window.
PRECOMPACT_OUTPUT_CAPS = 3
PRECOMPACT_OBSERVATIONS = 2
# Every summarization call (summary, questions, answers; after the notice or after a
# context-length error) asks for at most min(the output cap, window - a bound of its prompt):
# the answers call's prompt adds the model's own summary and questions, each up to the cap, which
# no trigger below the window could leave room for. The bound is the provider-anchored history
# count (`terminus.ContextCounter`; for the answers call the summary call's reported prompt and
# output tokens) plus every text the harness adds at 2 bytes per token plus this per-message
# allowance.
SUMMARY_MESSAGE_TOKENS = 64
# A summarization call whose output room (window - its prompt bound) is below this is not sent
# (a context-length error, as a room of 0; precompact review F8): the gateway pins a thinking
# budget of at least MIN_BUDGET_TOKENS (1,024) on the budget-mode Claude 4.x models below
# max_tokens (raising max_tokens past a smaller room), so a smaller room would leave a reply
# that is all thinking, or overflow the window. The same floor for every model.
SUMMARY_MIN_ROOM_TOKENS = max(MIN_BUDGET_TOKENS + 1_024, 4_096)
PRECOMPACT_RULE = (
    "notice, one turn, then summarize: the first time the counted context passes compact_at in a "
    "compaction cycle the harness does not summarize yet; the pre-compaction notice goes at the "
    "top of the next user message (the observation of the model's last turn) and the model takes "
    "exactly one more normal turn (its commands run as usual); a notice-turn reply that does not "
    "parse gets one more turn (the notice again, then upstream's parse-error message) when the "
    "summary call after it keeps a full output cap, and a second one counts as the turn; at the "
    "next check the harness summarizes whatever the count (upstream's three subagent calls, "
    "unchanged), and the notice turn's own observation goes at the top of the handoff. One "
    "notice per cycle, reset after every summarization, a failed one included; a summarization "
    "after a context-length error gets no notice. compact_at is lowered where needed so that "
    "compact_at + 8K (the summary prompt with TASK.md) + 3 x the output cap + 2 observations "
    "(15K each: 30,000 bytes at 2 bytes per token) + the harness notes fit in the window, and "
    "the summary call's prompt (all of that but its own output cap) in the model's prompt limit "
    "(roster max_input: 272K for the five 400K GPT-5.x models): the turn that passes the "
    "trigger, the notice turn and the summary call each with a full output cap; every "
    "summarization call asks for at most min(the output cap, window - a bound of its prompt at "
    "2 bytes per token) output tokens and is not sent when that bound passes the prompt limit, "
    "so none can exceed the window or the prompt limit (the answers call's prompt adds the "
    "model's own summary and questions); a reply cut at a room the window cut below the cap is "
    "kept, and a room under SUMMARY_MIN_ROOM_TOKENS counts as none (the call is not sent). An "
    "observation counts 15K tokens (2 bytes per token, a typical bound for a 30-KB numeric log "
    "in o200k, not a worst case: denser output is covered by the runtime room bound; 10K until "
    "the 2026-11-16 integration)"
)


def terminal_ended_rule(policy: TerminalEndedPolicy = TERMINAL_ENDED_POLICY) -> str:
    """The common track's rule for an agent that ends its own terminal, as recorded in every
    manifest (`harness.terminus_terminal_ended`; security-r8 SEC-R8-3)."""
    if policy == "end":
        return (
            "end (policy (a), security-r8 SEC-R8-3): the agent loop stops, the episode stays open "
            "and closes at its deadline as 'terminal_ended', a normal close"
        )
    return (
        f"restart (policy (b), 2026-11-16): a new tmux session set up exactly as the first (same "
        f"user, working directory, environment, pane size, history limit; the pane log appended "
        f"to); the unexecuted rest of the running reply is dropped (recorded, never sent) and the "
        f"next user message starts with: {TERMINAL_RESTART_NOTE!r}; at most "
        f"{TERMINAL_RESTART_MAX} restarts per episode, then (or when a restart fails) policy (a): "
        "the loop stops and the episode closes at its deadline as 'terminal_ended', a normal close"
    )


# A Terminus-2 reply with an empty `commands` array (and no task_complete) waits like one empty
# command of this duration (notes/roster_mock/west.md H2; the prompt says so).
EMPTY_REPLY_WAIT_S = 60.0
# The common track's reasoning-state rule (`tracks.TRACK_REASONING_STATE`; terminus_llm item 5),
# as recorded in every manifest.
REASONING_STATE_RULE = (
    "resend: each reply's provider reasoning state (OpenRouter reasoning_details, Anthropic "
    "signed thinking blocks, in the order the API returned them when thinking and text "
    "interleave, OpenAI reasoning items with encrypted_content) is kept with the reply in the "
    "history and sent back unchanged on every later call; the provider is asked to keep it where "
    "the API has a switch: Anthropic clear_thinking_20251015 keep: all on the anthropic route "
    "(as Claude Code sends it) and OpenAI reasoning.context all_turns for the roster's "
    "reasoning_context models (gpt-6.x, 5.6, 5.5, 5.4, 5.4-mini); a request whose state the "
    "provider refuses (400) is sent once more with it (a transient refusal is not the state's "
    "fault), an Anthropic refusal naming one message drops that message's state only, else the "
    "request goes once without any state, and after 3 such refusals in a row (an answered call "
    "with state resets the count) no state is sent; one call is sent with the state again after "
    "2 min, then 4, 8, ... min (capped at 60 min) while those are refused, and the state is "
    "back on when one is answered; every reply's state is kept in the history while it is off, "
    "so the retry and every call after it send the whole chain (hardening round 4: fairness-r4 "
    "FR4-2, FR4-3, FR4-4; faults-r4 FR4-2; round 5: faults-r5 FR5-3); some OpenRouter providers "
    "discard the resent state (DeepSeek on Alibaba and DeepInfra, Kimi K2.5 on SiliconFlow, "
    "Seed, Tencent, Nemotron, Command A+, Step 3.7 Flash, Qwen3.7 Max: the prompt is the same "
    "with and without it): roster state_kept, reported per cell (state_kept_by_provider; "
    "hardening round 7: fairness-r7 FR7-1)"
)

# The continuation's idle backoff (DESIGN 8 and 9.2, amended 2026-11-14 after fairness-r1 F3 and
# soak-r3 SOAK-R3-1), as recorded in every manifest: one definition of an idle stop for every
# harness, computed by the same code in the sandbox, independent of model latency, and a backoff
# that never keeps a slot idle after its job ends; plus the outage rule (fairness-r3 FR3-2).
IDLE_RULE = (
    "k consecutive idle stops wait min(540, 60 * 2^(k-1)) s (never past T-120 s) as `nas wait` "
    "long-polls on the episode's jobs: a job finishing ends the wait and resets k. A stop is "
    "idle when, since the previous continuation, the agent did under 30 s of work outside model "
    "calls: wall time minus the episode's LLM seconds (the gateway's llm_seconds), computed by "
    "`nas hook` in the sandbox for every harness (the CLI hooks, the resume renderer and "
    "Terminus-2's renderer; on Terminus-2 the host's own overhead, 2-s pane polls and sandbox "
    "exec round trips, counts as work); if the LLM seconds are unavailable, wall time alone "
    "decides. Outage rule: a CLI exit with an error (any code but 0, 124, 130, 143) or a stop "
    "right after a failed model call waits a fixed 30 s (job long-polls) without the backoff "
    "note and leaves k as it was; Terminus-2's host waits the same 30 s after each failed "
    "attempt (9 tries over about 25 s). The hook's state (k) and its log live in the sandbox, "
    "where the agent user can change them: advisory, never an input to the void rule; the host "
    "keeps its own record (`nas/` in the trial's host directory; hardening round 7, "
    "security-r7 SEC-R7-4)"
)
# Each harness's own retry policy for failed model calls (recorded per cell; fairness-r3 FR3-2):
# with the outage rule every harness answers again within about a minute of a provider outage's
# end, but the policies differ in what they retry in-session.
RETRY_POLICIES: dict[str, str] = {
    "claude-code": (
        "CLAUDE_CODE_RETRY_WATCHDOG=1: 5xx retried in the session up to about 300 times, "
        "min(0.5 * 2^(n-1), 32) s apart plus up to 25% jitter (about 32-40 s at the cap); on the "
        "anthropic route the gateway relays an Anthropic 529 to Claude Code as a 503 api_error "
        "(x-should-retry kept), so 529s follow the same schedule: Claude Code 2.1.322 retries a "
        "529 up to 300 s apart, a constant (faults-r4 FR4-3: it came back up to ~5 min after an "
        "outage ended); 429 retried as its retry-after says"
    ),
    "codex": (
        "4 request retries and 5 stream retries (about 6 s in all), then the CLI exits and the "
        "resume path restarts it after the outage rule's 30 s"
    ),
    "gemini-cli": (
        "Gemini CLI 0.68.0: 10 attempts, 5 s doubling to 30 s (with jitter), then exit 144 and "
        "the outage rule's 30 s before the resume; a 400 is not retried (exit 144), so the "
        "gateway's Gemini route resends a request whose restored thought signatures the provider "
        "refused (400) once without them before answering (faults-r4 FR4-1)"
    ),
    "terminus-2": (
        "9 tries per attempt (upstream's 3 around Harbor's tenacity 3, 4-s waits; about 25 s), "
        "then the host waits 30 s and tries again until the deadline; a refused reasoning state "
        "is retried with it once, then without it; after 3 blamed refusals in a row no state is "
        "sent, one call is sent with the state again after 2 min, then 4, 8, ... min (capped at "
        "60 min), and the state is back on when it is answered (REASONING_STATE_RULE); a 429's "
        "retry-after is not read (the same fixed schedule on every route); one no-event watchdog "
        "(1,800 s) and client read timeout (1,830 s) on every route (fairness-r8 FR8-2)"
    ),
}
# What the gateway does differently for one (harness, route) so that the harness works like the
# others (recorded per cell as `gateway_adaptations`; making it work, never coaching).
GATEWAY_ADAPTATIONS: dict[tuple[str, str], tuple[str, ...]] = {
    ("claude-code", "anthropic"): (
        "an upstream 529 (overloaded) reaches Claude Code's own requests (User-Agent "
        "claude-cli/) as a 503 api_error, in the JSON body and the in-band SSE event, with "
        "x-should-retry: true; the call record keeps the 529 (a provider fault for the void "
        "rule): Claude Code then retries on its 5xx schedule (cap 32 s) instead of up to 300 s "
        "apart (faults-r4 FR4-3)",
    ),
    ("gemini-cli", "gemini"): (
        "reasoning_state: a request whose translation restored thought signatures and that the "
        "provider refuses with a 400 before any content went out is resent once without the "
        "restored reasoning_details (logged as the rewrite 'state: refused, resent without'; "
        "the checker counts them, `state_resent`): Gemini CLI does not retry a 400, it exited "
        "144 and was resumed 30 s later on each (faults-r4 FR4-1)",
    ),
}
# Codex 0.167.1's request shape per model (captured through the devserver, fairness-r4
# codex_models.txt): the CLI's own per-model defaults, reported per cell, never equalized
# (fairness-r4 FR4-6). reasoning.context all_turns, text.verbosity low, no parallel tool calls
# and inline tool namespaces for GPT-6.x and GPT-5.6; GPT-5.5 a client tool_search tool; older
# models a reasoning summary and the multi_agent_v1 namespace.
CODEX_REQUEST_SHAPES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("gpt-6", "gpt-5.6-sol", "gpt-5.6-terra"),
        "reasoning.context all_turns; text.verbosity low; parallel_tool_calls false; tools as "
        "inline namespaces (collaboration, functions)",
    ),
    (
        ("gpt-5.6-luna",),
        "reasoning.context all_turns; text.verbosity low; parallel_tool_calls false; tools as an "
        "inline namespace (functions only)",
    ),
    (
        ("gpt-5.5",),
        "no reasoning.context (API default: earlier turns' reasoning dropped; current-turn "
        "reasoning kept in its exec tool loop); text.verbosity low; parallel_tool_calls true; "
        "tools custom + function + a client-executed tool_search",
    ),
    (
        ("gpt-5", "o3"),
        "no reasoning.context; reasoning.summary auto; no verbosity; parallel_tool_calls true; "
        "tools function + the multi_agent_v1 namespace",
    ),
)


def codex_request_shape(model: str) -> str | None:
    """Codex's captured request shape for `model` (first matching prefix; None: not captured)."""
    for prefixes, shape in CODEX_REQUEST_SHAPES:
        if model.startswith(prefixes):
            return shape
    return None


# The LLM transport each harness uses on each route (soak-r4 SOAK-R4-1; recorded per cell).
TRANSPORTS: dict[tuple[str, str], str] = {
    ("codex", "openai"): (
        "ws, falls back to https: the Responses WebSocket; after a socket reset (OpenAI closes "
        "each after 60 min) Codex resends its whole history on the new socket, and above about "
        "215K tokens (2 MiB) Modal's web ingress drops it, so Codex retries 5 times (about 10 s) "
        "and stays on HTTPS for the rest of the session (the checker's transport_fallback)"
    ),
}

# Output caps and subagents per harness on the native track (fairness-r3 FR3-6; recorded per
# cell). The common track's cap is `common_limits` (`max_output_tokens`).
NATIVE_OUTPUT_CAPS: dict[str, str] = {
    "claude-code": "128,000 tokens per call (Claude Code's own cap for the model; captured)",
    "codex": "none set: the model's maximum",
    "gemini-cli": "none set: 65,536 on the gemini route (the translation's maximum)",
}
SUBAGENTS: dict[str, str] = {
    "claude-code": "Task subagents (same model; concurrent calls)",
    "codex": "multi_agent (the CLI's own; same model)",
    "gemini-cli": "the CLI's own subagents where 0.68.0 offers them (same model)",
    "terminus-2": "none",
}
# Gemini CLI 0.68.0 relaunches itself with half the host's RAM (82 GB of Modal's 164 GB) as its
# V8 heap limit inside a 16 GiB sandbox (soak-r3 SOAK-R3-6): the harness turns the relaunch off
# (GEMINI_CLI_NO_RELAUNCH) and pins the heap (`cli_config.gemini_env`), an environment limit,
# not coaching. Claude Code and Codex do not size a heap from the host.
NODE_HEAP_MB = 8192
NODE_OPTIONS = f"--max-old-space-size={NODE_HEAP_MB}"
NODE_CLIS = frozenset({"gemini-cli"})


# The User-Agent prefixes of each harness's LLM clients, as the gateway logs them (security-r2
# SEC-R2-4): an abandoned LLM call (499, 408, client disconnect) counts as harness lost time only
# from these; any other client (an agent script) is the agent's own. Measured in the proxy and
# gateway logs: `claude-cli/2.1.322 (external, sdk-cli)`, `codex_exec/0.167.1 (...)` over HTTP
# and `codex_cli_rs/` over the WebSocket, `GeminiCLI-tui/0.68.0/...`; Terminus-2's host loop
# sends `nasbench-terminus/1` (terminus_llm.HARNESS_USER_AGENT; litellm's own before
# 2026-11-14). Spoofable: a self-aware agent could forge one, so the fairness checker flags
# harness-UA aborts for review (detected, not prevented). Agents not listed keep the old rule.
# Since the key split (2026-11-15) the common track does not need them: a call with the episode's
# LLM-only key is the harness's by construction and the sandbox's key never reaches a model
# (`logs.harness_client`); Terminus-2's prefixes still decide records logged before the split.
HARNESS_USER_AGENTS: dict[str, tuple[str, ...]] = {
    "claude-code": ("claude-cli/",),
    "codex": ("codex_cli_rs/", "codex_exec/"),
    "gemini-cli": ("GeminiCLI",),
    "terminus-2": ("nasbench-terminus/", "litellm/"),
}


def harness_user_agents(agent: str) -> tuple[str, ...] | None:
    """The cell's harness User-Agent prefixes (None: unknown, every abort is the harness's)."""
    return HARNESS_USER_AGENTS.get(agent)


# Agent-facing text changes since the first pilots (each changes TASK.md, CLI.md or the `nas`
# CLI that every agent sees, and so the manifest's render hashes, or text that Terminus-2 shows
# every model).
AGENT_FACING_CHANGES: tuple[str, ...] = (
    "2026-11-13: `nas final` requires --predicted-delta and --pass-prob when it registers a new "
    "final; registering the current final's spec again without them keeps its prediction and "
    "note (TASK.md, docs/CLI.md, nas help; notes/pilot_gpu.md 5.3, 9.2)",
    "2026-11-13: docs/CLI.md's example session is marked illustrative: its numbers are not the "
    "task's (notes/pilot_gpu.md 5.6)",
    "2026-11-13: Terminus-2's JSON parser accepts raw control characters (newlines, tabs) inside "
    "JSON strings, a third auto-fix after upstream's two; when it fires every model sees "
    f"upstream's warning 'AUTO-CORRECTED: {RAW_CONTROL_FIX} - please fix this in future "
    "responses' (notes/format_adapters.md)",
    "2026-11-13: docs/CLI.md's example session shows times, time left and slot counts as "
    "placeholders and registers a final named my_spec.json (no longer a docs/examples spec); "
    "CLI.md says `nas validate --json` prints a list with one report per file "
    "(notes/roster_mock/cn2.md, cn1.md)",
    "2026-11-13: Terminus-2's prompt: an empty commands array is the same as one empty command "
    "with a duration of 60 seconds (it now waits; notes/roster_mock/west.md H2)",
    "2026-11-13: Terminus-2 stores a reply with no text in the history as '(empty reply)' "
    "(some providers refuse an empty assistant message, and every later call then failed; "
    "notes/roster_v2.md 5.2)",
    "2026-11-13: `nas` interrupted by C-c prints 'nas: interrupted; submitted jobs keep running' "
    "and exits 130 instead of a Python traceback; `nas wait --timeout N` returns within N s, "
    "overhead included (notes/roster_mock/cn1.md, anthropic.md 5)",
    "2026-11-14: the continuation's backoff note says why the message was delayed under the new "
    "idle rule ('... K times in a row with under 30 s of work outside model calls in between', "
    "or for Terminus-2 '... without running a command in between'), and a backoff ends early "
    "when a job finishes (IDLE_RULE; notes/hardening.md round 1, fairness-r1 F3)",
    "2026-11-14: `nas` says how long it retried before 'gateway unreachable' ('gave up after N "
    "retries over S s'), and `nas wait` re-polls through a failed poll instead of giving up "
    "(notes/hardening.md round 1, faults-r1 F4)",
    "2026-11-14: Terminus-2's backoff note is the shared '... K times in a row with under 30 s "
    "of work outside model calls in between' text, under the one idle rule every harness now "
    "uses (it said '... without running a command in between'; notes/hardening.md round 3, "
    "soak-r3 SOAK-R3-1)",
    "2026-11-14: after a CLI exits with an error, or after a failed model call, the "
    "continuation says '<CLI> exited (<reason>) after failed model calls and was restarted in "
    "the same session.' (or the plain resume prefix for an error exit without failed calls) "
    "and never carries the backoff note, which was false after a crash; a CLI killed by "
    "SIGKILL mid-episode is described as 'killed by SIGKILL', not 'it was stopped by the "
    "harness' (notes/hardening.md round 3, fairness-r3 FR3-2)",
    "2026-11-14: Terminus-2 shows each turn's pane output up to 30,000 bytes (upstream's cut was "
    "10,000: one `cat docs/CLI.md` lost its middle third), with upstream's '[... output limited "
    "to 30000 bytes; N interior bytes omitted ...]' marker past that (notes/hardening.md round "
    "3, fairness-r3 FR3-3); until 2026-11-15 an output past 30,000 bytes was cut twice and the "
    "marker the model saw said about 70 bytes were omitted where kilobytes were (soak-r6 "
    "SOAK-R6-1, next entry)",
    "2026-11-14: docs/CLI.md's example session shows every result as a placeholder (dev losses, "
    "means, sd, deltas, steps, run counts, GPU, wall and estimated job times: `<dev>`, `<mean>`, "
    "`<sd>`, `<d_ref>`, `<delta>`, `<step>`, `<n>`, `<s>`, `<M>m<SS>s`); only what `nas "
    "validate` prints for docs/examples/syntax_tour.json (its real parameter counts and FLOPs) "
    "stays: Step 3.7 Flash cited the example's made-up syntax_tour losses as that spec's results "
    "(notes/roster_v2.md issue 11; fairness-r4)",
    "2026-11-14: `nas final` refused with 'final is locked' adds whether the spec asked for is "
    "the registered final ('...; this spec is the registered final (...)', '...; this spec is "
    "not the registered final (...)' or '...; no final spec is registered'): a request retried "
    "through a gateway stop near the deadline may have registered before the lock "
    "(notes/hardening.md round 4, faults-r4 FR4-5)",
    "2026-11-14: docs/CLI.md's example `nas final` and `nasbench_client.final` show their "
    "prediction inputs as placeholders too (`--predicted-delta <X> --pass-prob <P>`, "
    "`predicted_delta=<X>, pass_prob=<P>`; were 0.15 / 0.01 and 0.004 / 0.6): a number there "
    "could anchor an agent's own prediction (notes/hardening.md round 5, fairness-r5 FR5-6)",
    "2026-11-15: Terminus-2's cut pane output states the bytes really omitted: the cut keeps "
    "the first and last 14,950 bytes (was 15,000) so the text with its marker fits in 30,000 "
    "and upstream's second cut of the same observation changes nothing, and the continuation "
    "text is added before the one cut. Before, the second cut removed the first marker and "
    "wrote '[... output limited to 30000 bytes; 70 interior bytes omitted ...]' (69-71) where "
    "0.6-6.7 KB were omitted: 5 of 10 cells in soak-r6-4h on a docs-reading turn "
    "(notes/hardening.md round 6, soak-r6 SOAK-R6-1)",
    "2026-11-15: upstream alignment (notes/hardening.md 'Upstream "
    "alignment'): the architecture rules are upstream's (the 12 approved edits, params < "
    "27,144,960 for the minparams final, n_heads dividing d_model); every cap the harness had "
    "added is gone (FLOPs <= 2x, estimated time <= 15 min, loop <= 64, applications <= 128, "
    "hidden <= 16,384, d_model 32-1,024, head dim >= 8, residual scale |x| <= 10), and `nas "
    "validate` shows FLOPs and the estimated job time as information without a cap; there is "
    "no job time limit but the deadline (the 22-minute limit is gone). TASK.md (both tasks): "
    "the Noise section and every noise number are deleted (agents judge noise from the 50 "
    "baseline reference runs, which stay); the compute cap and the 22-minute limit are "
    "replaced by 'Within your <hours> and <slots> GPU slots there are no compute limits other "
    "than the deadline and the GPU's 80 GB memory ...'; the pass rule (rules/*.md) adds 'In "
    "plain words, roughly: your final's average held-out loss over 20 fresh trainings must not "
    "be more than 0.01 worse than the baseline's average over 50 (paired rule: on the same 20 "
    "seeds), with a 95% confidence margin'; a charged scoring failure reads 'non-finite loss, "
    "out of memory, or not finishing within 24 hours'; the spec rules say any positive "
    "integer for loop, hidden and d_model. New for every model: `nas metrics JOB [--out FILE] "
    "[--every N]` (training loss, pre-clip gradient norm, lr, step time and tokens/s every 10 "
    "steps; evaluations; peak GPU memory; parameters per module and tensor; timings; "
    "per-conversation dev losses at the best checkpoint), `nas submit --checkpoints` and `nas "
    "checkpoint JOB [--which best|final] --out FILE` (20 GB of checkpoints per episode), "
    "`nasbench_client.metrics` / `.checkpoint`, a storage line in `nas info`, memory and "
    "checkpoints in `nas show`; docs/SPEC.md (generated) and docs/CLI.md follow",
    "2026-11-16: ranked final candidates (notes/hardening.md 'Ranked finals'): in minparams the "
    "agent may register up to 3 ranked final candidates (`nas final SPEC.json --rank 1|2|3 ...`; "
    "without --rank the spec replaces "
    "the whole list; `nas final --clear-rank N`; `--show` lists them; `nasbench_client.final("
    "spec, rank=...)` and `.clear_final(rank)`), each with its own predictions; each is tested "
    "at one-sided 0.05/k for k candidates and the smallest passing one scores. TASK.md "
    "(minparams) Scoring: item 1 explains the list, 2 'trains each of your candidates on the "
    "same 20 fresh seeds', 3 'Pass rule, for each candidate', a new item 4 'More candidates make "
    "the bar stricter for each of them: with k candidates, every one is tested at confidence 1 - "
    "0.05/k instead of 95% (97.5% for two candidates, about 98.3% for three) ...', item 5 'Your "
    "score is the parameter count of the SMALLEST candidate that passes ...; a candidate with a "
    "scoring run that fails for a reason that is not a harness infrastructure fault ... does not "
    "pass; your other candidates still count', and the predictions paragraph says every "
    "candidate needs them; the rule texts (rules/*.md) add 'With k ranked final candidates, each "
    "is tested at 1 - 0.05/k instead of 95% ...'; TASK.md (mincap) says it scores exactly one "
    "final; docs/CLI.md's `nas final` section, footer line and Python lines follow. With several "
    "candidates the footer's last part is `finals: 1) <P> <hash> <R> runs, 2) ...` (shortened to "
    "fit), `nas info` lists them one per line, and the continuation message says 'Final "
    "candidates: k ranked candidates, each tested at one-sided alpha A; the smallest that passes "
    "counts: rank 1: ...'; with one final every text is as before",
    "2026-11-16 (review of ranked finals, key ranked-review): TASK.md (minparams) item 4 now says "
    "'with k candidates registered at the deadline' and adds 'A candidate that would pass on its "
    "own can therefore fail when you register others with it.'",
    "2026-11-16 (post-e2e defaults, key defaults; notes/hardening.md 'Post-e2e defaults'): "
    "TASK.md (both tasks) drops 'Run candidates on those seeds for paired comparisons, or run the "
    "baseline (mincap: the references) on other seeds yourself' (the same-seed pairing "
    "correlation is about 0 and reference seeds 1-2 sit high, which made every e2e-3h agent "
    "optimistic; notes/e2e_3h.md Review R4.2) and says instead that `nas show`, `nas jobs` and "
    "`nas specs` compare a run 'in two ways: with the baseline run on the same seed (`d_ref`) and "
    "with the mean of all of them (`d_refmean`). You can also run the baseline on other seeds "
    "yourself.'; its `nas show` / `nas specs` lines name the mean too. No other advice. `nas jobs` "
    "and `nas wait` add a `d_refmean` column (best dev minus the mean best dev of all primary "
    "reference runs, up to a --stop-at job's stop); `nas show` adds a 'reference mean (<n> "
    "<name> runs): mean best dev <x>; delta <d> (vs the mean)' line, marks the paired delta "
    "'(same seed)' and adds `ref_mean` / `d_mean` curve columns; `nas specs` adds a `d_refmean` "
    "column and a legend line; JSON adds `delta_ref_mean` (jobs, job, wait, ledger, specs) and "
    "`reference_mean`. `nas metrics` on a reference run returns every training statistic once "
    "the references are rerun with the current trainer (same seeds; numbers within rerun noise). "
    "docs: CLI.md's example session moved to docs/examples/cli_session.md and SPEC.md's invalid-"
    "spec example and syntax-tour JSON to docs/examples/spec_examples.md (both shipped to every "
    "task, pointed to by the docs), so CLI.md + SPEC.md are about 23.3 KB, under 25,000 bytes "
    "(were 29.9 KB, at Terminus-2's 30,000-byte observation cut)",
    "2026-11-16: pre-compaction notice (notes/hardening.md 'Pre-compaction "
    "notice and terminal restart'): the first time Terminus-2's context passes its compaction "
    f"trigger in a cycle, the next user message starts with '{PRECOMPACT_NOTICE}' and the model "
    "takes one more normal turn before the summarization (upstream's, unchanged); TASK.md (both "
    "tasks), Practical notes: 'Your context may be compacted over these hours, so keep "
    "/work/NOTES.md current' became 'Your context may be compacted over these hours (on some "
    "harnesses after a notice), so keep /work/NOTES.md current', true on every track and on "
    "Terminus-2's reactive path, which gives no notice (precompact review F7; the build's 'Your "
    "context is compacted when it grows large; one turn before, a notice lets you save what you "
    "need. Keep /work/NOTES.md current' was false there and reached the pc-pilot and pc-fix "
    "pilots only)",
    "2026-11-16: terminal restart (security-r8 SEC-R8-3 policy (b), TERMINAL_ENDED_POLICY "
    "'restart'): after the agent ends its own Terminus-2 terminal (exit in the top shell, tmux "
    "kill-server, kill -9 -1) a new terminal is started, the rest of that reply's commands are "
    f"not sent, and the next user message starts with '{TERMINAL_RESTART_NOTE}' (at most "
    f"{TERMINAL_RESTART_MAX} times per episode; before, the episode's loop ended there)",
    "2026-11-16 (review of the pre-compaction notice, key precompact-fix): the output of the "
    "commands Terminus-2 ran in its notice turn goes at the top of the handoff after the "
    f"summarization, after '{PRECOMPACT_OUTPUT_LABEL}' (upstream's summarization dropped it, "
    "soak-r4 SOAK-R4-3); a notice-turn reply that does not parse gets one more turn: the next "
    "user message is the notice again, then upstream's parse-error message",
    "2026-11-16 (integration for the OpenAI run, key integrate; notes/hardening.md 'Integration "
    "for the OpenAI run'): the restart note says 'Note: the terminal session ended (for example "
    "after exit, tmux kill-server or killing all your processes) and a new terminal was started. "
    "Any commands of your last reply that had not been sent when it ended were not run. ...' "
    "(was '... ended after your last command ...', false for an end in the middle of a reply; "
    "precompact review F4); TASK.md (both tasks), Practical notes, adds a list "
    "after the detached-scripts note: '- Keep your terminal alive. This one "
    "terminal (a tmux session) is how you run every command. Do not run:' `exit` or `logout` in "
    "the top-level shell, `tmux kill-server`, `tmux kill-session` or anything else that closes "
    "the session, `kill -9 -1`, `pkill -u agent`, `killall -u agent` or anything else that kills "
    "all of your processes, then 'If the terminal ends, the harness starts a new one, but you "
    "lose that turn and processes you started may have stopped (killing all your processes also "
    "stops detached scripts).' (the sandbox's agent user is `agent` on every track); with one "
    "slot TASK.md says '1 H100 GPU slot', 'There is 1 GPU slot', 'Within your <hours> and 1 GPU "
    "slot' and 'Keep the slot busy' (it said '1 ... slots'); TASK.md (minparams) Scoring states "
    "the 1 - 0.05/k level once, in item 4, which now carries the rule's quantile ('...; in the "
    "rule of item 3, t is then the one-sided (1 - 0.05/k) quantile, with the same degrees of "
    "freedom)', paired rule: '1.729 becomes 2.093 for two candidates and 2.294 for three ...'), "
    "and the rule texts (rules/*.md) no longer end with 'With k ranked final candidates, each is "
    "tested at 1 - 0.05/k instead of 95% ...'",
    "2026-11-16 (hardening round 9, key harden-r9; notes/hardening.md round 9; fairness-r9 "
    "FR9-2, security-r9 SEC-R9-2): TASK.md (minparams Scoring item 5, mincap item 4) lists the "
    "charged scoring failures as '(non-finite loss, a GPU error that repeats when rerun, out of "
    "memory, or training not finished within 23.5 hours)' (was '(non-finite loss, out of "
    "memory, or not finishing within 24 hours)': the code charges the trainer's backstop at "
    "23.5 h, and an illegal memory access that the automatic rerun reproduces is now charged); "
    "`nas show` of an ended job that asked for checkpoints and has none says 'checkpoints: "
    "requested, none saved (<status>)' (it said 'saved when the job ends'; soak-r9 SOAK-R9-6)",
    "2026-11-16 (head-dimension fix, key headdim-fix; recorded by key freeze; notes/hardening.md "
    "'Head-dimension rule' 6): the trainer the sandbox ships as /work/reference/train.py "
    "compiles with inductor's matmul shape padding off (`options={'shape_padding': False}`; its "
    "docstring says 'torch.compile (default mode, inductor's matmul shape padding off)' and a "
    "comment says the padded attention-score kernel broke for many head dims in torch 2.7); "
    "TASK.md, the docs and the CLI are unchanged",
    "2026-11-17 (C-c ends nas by SIGINT, key ctrlc-build, in harness v1.1; "
    "notes/ctrlc_fix.md): `nas` interrupted by C-c still prints 'nas: "
    "interrupted; submitted jobs keep running' (same text, no traceback) and then ends by "
    "SIGINT, as a program that does not catch C-c does, instead of exiting with status 130, so "
    "one C-c stops a shell loop or `;` list around it (`for i in 1 2 3; do nas wait; done`, "
    "`nas wait; nas info`); bash shows an empty line after the message and $? is 130 as before. "
    "Until then bash ran the loop's next `nas wait` after each C-c: gpt-5.3-codex lost 1,706 s "
    "and 1,417 s of control in openai-10h-w2 (episode voided, runs/openai-10h-w2/VOID.json). "
    "TASK.md, the docs and `nasbench_client` are unchanged; no counted episode of "
    "openai-10h-w1 or -w2 sent C-c to a nas command",
)


# Known interactions of a harness with every model (reported per cell, never adapted).
AGENT_INTERACTIONS: dict[str, tuple[str, ...]] = {
    "claude-code": (
        "Claude Code's built-in Bash instructions point to Monitor for waiting, which this "
        "harness denies, and it blocks a foreground `sleep`: `nas wait` or run_in_background "
        "are the ways to wait here (fairness-r2 FR2-8; the checker counts `sleep_blocked`)",
    ),
    "codex": (
        "Codex polls running commands every 30 s or less (234 calls/h measured in soak-r2-2h, "
        "290-365 in soak-r4-4h), so it reaches its compaction trigger sooner in wall time: about "
        "3 compactions in a 4-h episode, while the common track's 230K trigger fired at most "
        "about once in 4 h (none in soak-r4-4h; soak-r4 SOAK-R4-2); its compaction summary is "
        "encrypted (soak-r2 SOAK-R2-2)",
    ),
    "gemini-cli": (
        "Gemini CLI 0.68.0 checks its compression trigger only when a turn starts (the first "
        "prompt or a continuation after the AfterAgent hook), so within one long agentic turn "
        "its prompt grows past the trigger (harden-r3 pilot hr3-summ: trigger 30K, prompts to "
        "173K, first compression 37 min in at its first turn end); headless stream-json "
        "output carries no compression event, so the checker does not count it",
    ),
    "terminus-2": (
        "Terminus-2 cuts each turn's combined pane output (all commands of one reply) to 30,000 "
        "bytes: it keeps the first and last 14,950 bytes and shows '[... output limited to 30000 "
        "bytes; N interior bytes omitted ...]' (upstream _limit_output_length at "
        "TERMINUS_OBSERVATION_BYTES, every call site: commands, the timeout template, the "
        "initial state and the in-flight step; one cut per observation). Before 2026-11-15 "
        "upstream cut such an observation a second time, which removed the marker and said "
        "about 70 bytes were omitted where 0.6-6.7 KB were (soak-r6 SOAK-R6-1; all 5 cut "
        "observations in soak-r6-4h). Its prompt does not say so. One cat shows "
        "docs/CLI.md (15.6 KB), docs/SPEC.md (10.6 KB), reference/data.py (13.4 KB), train.py "
        "(17.5 KB) and spec.py (27.7 KB) whole; catting several files in one turn past 30 KB "
        "loses the middle. Before 2026-11-14 (fairness-r3 FR3-3) the cut was upstream's 10,000 "
        "bytes: in the pilots 66 of the 96 trajectories that read CLI.md saw a cut copy (nas "
        "jobs..final, the job statuses and nasbench_client lost) and 7 ever saw the `nas "
        "final` section. The native CLIs read whole files: Claude Code Read and Bash up to "
        "30,000 characters, Gemini CLI read_file, Codex up to its model-chosen "
        "max_output_tokens",
        "Terminus-2 runs on the host and calls `nas hook --render-terminus` through sandbox "
        "execs; its 2-s pane polls and exec round trips count as work under the idle rule, as "
        "a CLI's own tool overhead does (soak-r3 SOAK-R3-1)",
        "Terminus-2's proactive summarization (upstream) replaces the history with the summary "
        "and the answers to its questions, and the pending observation or continuation of the "
        "turn before it is not carried over by upstream: only the current 40-line pane screen "
        "survives, in the questions step's prompt, which stays in the history (soak-r4 "
        "SOAK-R4-3). Since 2026-11-16 that turn is the pre-compaction notice turn, and its "
        "observation (the output of the commands the model ran to save its work) goes at the top "
        "of the handoff (precompact-fix PCP-1 option (b)); the summary and answers steps see the "
        "commands it sent, not their output. A summarization after a context-length error "
        "(upstream's reactive path) still drops the pending observation",
        "Terminus-2's summarization (upstream) asks the model's questions in an answers step "
        "that sends them with the Terminus-JSON history, and puts the reply into the handoff "
        "verbatim, never running any command in it: a model that keeps to the JSON format "
        "answers with a plan to look the answers up (analysis under 1,000 characters plus "
        "commands), and the next agent gets unrun commands instead of answers. Measured over "
        "every summarization on disk (hr3-summ, faults-r4/r5/r6 compaction batches, soak-r5, "
        "soak-r6): commands only Muse Glimmer 11/11, gpt-6-luna 1/1, DeepSeek V4.1 Flash 1/2, "
        "Gemini 3.7 Flash 1/4, Gemini 3.8 Flash 2/19, Claude Opus/Haiku 5.5 0/2 (prose); 3 more "
        "Gemini replies answered in the JSON analysis and appended commands. The summary step "
        "itself mostly comes back as prose. Counted per episode (`summary_answers_unanswered`; "
        "soak-r6 SOAK-R6-2); not adapted (an open decision: one neutral sentence on the answers "
        "request for every model)",
    ),
}
# Known interactions of a harness on one route.
ROUTE_INTERACTIONS: dict[tuple[str, str], tuple[str, ...]] = {
    ("terminus-2", "openai"): (
        "OpenAI reasoning.context (fairness-r4 FR4-4, measured): Codex sends all_turns only for "
        "GPT-6.x and GPT-5.6, where the API default already counts every resent reasoning item "
        "(input tokens identical); for gpt-5.5 and older Codex sends none, and its exec tool loop "
        "keeps current-turn reasoning while each `exec resume` starts a new turn. On gpt-5.5, "
        "5.4 and 5.4-mini the default drops the resent items and all_turns keeps them: "
        "Terminus-2 sends all_turns for those and the GPT-6.x / 5.6 models (roster "
        "reasoning_context). On gpt-5.3-codex, 5.2, 5.1, 5 and o3 there is no switch (all_turns "
        "is a 400) and Terminus-2, which starts a user turn on every call, sees no earlier "
        "reasoning: a track difference against Codex's tool loop. GPT-6.x (fairness-r5 FR5-3, "
        "paired chains of 8 calls, all_turns vs the API default): later-call reasoning x1.23 "
        "[0.91, 1.64] gpt-6-astra, x0.96 [0.81, 1.13] gpt-6.1-sol, x1.22 [1.06, 1.40] gpt-6-luna, "
        "pooled x1.13 [0.98, 1.29] over 28 chain pairs; prompts x1.00-1.03; every reply usable "
        "either way: the common track keeps all_turns (same wire shape as Codex)",
    ),
    ("codex", "openai"): (
        "Modal web endpoints drop WebSocket messages over 2 MiB (measured: 2,097,152 B passes, "
        "2,097,200 B fails, also when fragmented). After a socket reset Codex resends the full "
        "history on the new socket, so above about 215K tokens (about 9.8 B/token) the resend "
        "fails; Codex retries 5 times (about 10 s) and stays on HTTPS for the rest of the "
        "session (soak-r4 SOAK-R4-1; about 16% per hourly recycle, ~41% per 4-h episode; "
        "slower first tokens and the whole history uploaded on every call after it)",
        "Codex 0.167.1 gives gpt-5.5 a client-executed tool_search tool (refused by the gateway "
        "before 2026-11-14, fairness-r4 FR4-1), GPT-6.x and 5.6 inline tool namespaces, and "
        "older models the multi_agent_v1 namespace (its own per-model defaults)",
        "OpenAI closes each Responses WebSocket after 60 min ('connection limit reached'); "
        "Codex reconnects at once (counted as a provider recycle, not a failed call; soak-r4 "
        "SOAK-R4-7)",
    ),
}


def cache_ttl(model: str, requested: CacheTTL) -> CacheTTL:
    """The Anthropic prompt-cache TTL an agent uses for `model`: the batch's, unless the pinned
    endpoint accepts only the 5-minute default (roster `cache_ttl`)."""
    return "5m" if "5m" in (requested, roster_entry(model).cache_ttl) else "1h"


def reply_mode(model: str) -> ReplyMode:
    """How the model's Terminus-2 replies travel (roster `adapters`; "text" without one)."""
    adapters = roster_entry(model).adapters
    return _TRANSPORTS[adapters[0]][0] if adapters else "text"


def reply_tool_choice(model: str) -> ToolChoice | None:
    """The tool_choice sent with the model's reply tool (None: no tool, text replies)."""
    adapters = roster_entry(model).adapters
    return _TRANSPORTS[adapters[0]][1] if adapters else None


@dataclass(frozen=True)
class CommonLimits:
    """The common track's context policy for one model (UX-3).

    `compact_at`: where Terminus-2 gives the pre-compaction notice (and one turn later
    summarizes), in provider prompt tokens (`terminus.ContextCounter`): min(compact_tokens, 85%
    of the window), lowered where needed so that compact_at + the free tokens +
    PRECOMPACT_OUTPUT_CAPS output caps + PRECOMPACT_OBSERVATIONS observations +
    HARNESS_NOTE_TOKENS fit in the window and the summary call's prompt (the same less one
    output cap) in the model's prompt limit (`RosterEntry.input_limit`; PRECOMPACT_RULE: the
    turn that passes the trigger, the notice turn and the summary call each with a full output
    cap; amended 2026-11-16, it was one cap and one observation since fairness-r1 F1 and
    fairness-r3 FR3-3; the prompt limit since precompact-fix RC-2). `max_input_tokens`:
    the context limit LiteLLM reports to Terminus-2 (compact_at + the free tokens below which it
    acts). `max_output_tokens`: the per-call output cap, min(TERMINUS_MAX_OUTPUT_TOKENS, the
    model's limit, the room a prompt at 85% of the window leaves), unchanged by the notice."""

    compact_at: int
    max_input_tokens: int
    max_output_tokens: int


def common_limits(
    model: str, compact_tokens: int, free_tokens: int = SUMMARY_FREE_TOKENS
) -> CommonLimits:
    entry = roster_entry(model)
    compact_at = entry.compact_at(compact_tokens)
    room = entry.context - (compact_at + free_tokens)
    cap = min(TERMINUS_MAX_OUTPUT_TOKENS, entry.max_output, room)
    if cap <= 0:
        raise ValueError(f"{model}: no output room in a {entry.context:,}-token window")
    # The notice turn and the summary call must fit too (PRECOMPACT_RULE): compact earlier
    # rather than cut the cap. The summary call's prompt (everything but its own output cap)
    # must also fit the model's documented prompt limit (precompact-fix RC-2: 272K for the five
    # 400K GPT-5.x models, which the provider enforces below the window).
    need = (
        compact_at
        + free_tokens
        + PRECOMPACT_OUTPUT_CAPS * cap
        + PRECOMPACT_OBSERVATIONS * OBSERVATION_TOKENS
        + HARNESS_NOTE_TOKENS
    )
    need_in = need - cap
    compact_at -= max(0, need - entry.context, need_in - entry.input_limit)
    if compact_at <= 0:
        raise ValueError(f"{model}: no room for the pre-compaction notice in its window")
    return CommonLimits(compact_at, compact_at + free_tokens, cap)


def roster_facts(model: str) -> dict[str, Any]:
    """The roster facts a cell runs under (recorded in the manifest)."""
    entry = roster_entry(model)
    return {
        "status": entry.status,
        "effort_mode": entry.effort,
        "effort_levels": list(entry.levels),
        "provider_pin": list(entry.provider),
        "context": entry.context,
        "max_output": entry.max_output,
        "adapters": list(entry.adapters),
        "cache_ttl_max": entry.cache_ttl,
        "precision": entry.precision,
        "cap_scope": entry.cap_scope,
        # fairness-r7 FR7-1 / FR7-2 (None: not measured)
        "state_kept": entry.state_kept,
        "upstream_sampling": (
            dict(entry.upstream_sampling) if entry.upstream_sampling is not None else None
        ),
        "prompt_overhead": entry.prompt_overhead,  # fairness-r8 FR8-1 (None: not measured)
        "roster_interactions": list(entry.interactions),
    }


def effort_rung(model: str, effort: str) -> dict[str, Any]:
    """Where `effort` sits on the model's own ladder of levels (fairness-r1 F4: `high` is the top
    level for some models, one or two below it for others, and the lowest for a few): its rank
    ("3 of 5"), the levels above it, and whether it is the lowest of several. Empty if the model
    does not offer the level."""
    entry = roster_entry(model)
    levels = list(entry.levels)
    if effort not in levels:
        return {}
    # Every level is ranked on the ladder of distinct levels sent (fairness-r7 FR7-6: a clamped
    # level was ranked on that ladder and the others on the full one, so medium read "2 of 4"
    # and high, sent as medium, "2 of 3" on Qwen3.8 2.4T); a level the provider clamps (roster
    # `effort_map`, e.g. `high` sent as medium: fairness-r6 FR6-1) is ranked as the level sent.
    sent = entry.effort_map.get(effort, effort)
    ladder = list(dict.fromkeys(entry.effort_map.get(level, level) for level in levels))
    out: dict[str, Any] = {}
    if sent != effort:
        out["effort_ranked_as"] = sent
    i = ladder.index(sent)
    return {
        "effort_rank": f"{i + 1} of {len(ladder)}",
        "effort_above": ladder[i + 1 :],
        "effort_lowest": i == 0 and len(ladder) > 1,
        **out,
    }


# OpenAI models whose API default drops resent earlier-turn reasoning, so `reasoning.context:
# all_turns` changes what they see (fairness-r4 FR4-4, measured: later reasoning x0.21-0.53
# without it); on GPT-6.x and 5.6 the default already counts every resent item.
ALL_TURNS_NOT_DEFAULT = frozenset({"gpt-5.5", "gpt-5.4", "gpt-5.4-mini"})

# OpenAI models whose API default already counts every resent reasoning item (fairness-r4 FR4-4).
DEFAULT_KEEPS_RESENT = ("gpt-6", "gpt-5.6")

StateRetention = Literal["kept", "dropped", "signature"]


def state_retention(entry: Any, route: str) -> StateRetention | None:
    """Whether the resent reasoning state reaches the model on a Terminus-2 cell, one value
    per cell for the checker, ContextCounter, `compact_unit` and the report (fairness-r8 FR8-3):
    the anthropic route keeps it (clear_thinking keep: all); the openai route keeps it with
    `reasoning.context: all_turns` or where the API default counts resent items (GPT-6.x, 5.6),
    else drops it (gpt-5.3-codex and older: the API default drops earlier-turn reasoning);
    OpenRouter as the roster's `state_kept` says, a Claude model that strips earlier thinking
    by default included as "dropped" (None: unmeasured, e.g. Fable 5.1)."""
    if route == "anthropic":
        return "kept"
    if route == "openai":
        keeps = entry.reasoning_context == "all_turns" or str(entry.id).startswith(
            DEFAULT_KEEPS_RESENT
        )
        return "kept" if keeps else "dropped"
    if route != "openrouter" or entry.effort == "none":
        return None
    if entry.lab == "Anthropic" and entry.family and not _keeps_thinking_by_default(entry):
        return "dropped"
    return entry.state_kept


def compact_unit_text(retention: StateRetention | None) -> str:
    """The unit of a Terminus-2 cell's compaction trigger (`terminus.ContextCounter`): resent
    reasoning is left out where the provider drops it or keeps only thought signatures."""
    if retention == "dropped":
        return "provider prompt tokens (resent reasoning not counted: the provider drops it)"
    if retention == "signature":
        return "provider prompt tokens (thought signatures resent; reasoning not counted)"
    return "provider prompt tokens incl. resent reasoning"


# OpenRouter's thinking budget for `budget`-effort models (pre-adaptive Claude, Gemini 2.5): this
# share of the request's max_tokens per effort (OpenRouter's documented mapping, confirmed at
# high by the effort echo; fairness-r6 FR6-5).
OPENROUTER_EFFORT_SHARE: dict[str, float] = {"low": 0.2, "medium": 0.5, "high": 0.8}


# Claude models whose Messages API default keeps earlier turns' thinking blocks (Opus 4.5 and
# later; measured by fairness-r4 for Opus 4.5 and the 5.5 models, Anthropic's docs for the rest):
# the others (Haiku 4.5, Sonnet 4.5, Opus 4.1) strip them unless the request says keep: all.
_STRIPS_THINKING_BY_DEFAULT = ("claude-haiku-4-5", "claude-sonnet-4-5", "anthropic/claude-opus-4.1")


def _keeps_thinking_by_default(entry: Any) -> bool:
    return not str(entry.id).startswith(_STRIPS_THINKING_BY_DEFAULT)


# What Claude Code 2.1.322 sends with the same models, for the record next to Terminus-2's
# (fairness-r5 FR5-4): its thinking request differs, with no measured effect, so it is recorded
# and not equalized.
CLAUDE_CODE_THINKING_REQUEST = (
    'thinking {type: adaptive, display: "updates"}, max_tokens 128000, Claude Code\'s betas'
)
THINKING_REQUEST_MEASURED = (
    "on Claude Code's own later contexts, its request and Terminus-2's (no display, max_tokens "
    "32,768) gave the same thinking: Opus 5.5 x0.95 [0.81, 1.10] (12 contexts), Haiku 5.5 x1.01 "
    "[0.83, 1.24] (60); display alone x1.02 [0.88, 1.18] (Haiku 5.5; fairness-r5 FR5-4, "
    "scratch/fairness-r5/cc_thinking_replay.py)"
)


def terminus_thinking_request(mode: str, budget: int | None, max_tokens: int) -> str:
    """Terminus-2's Anthropic thinking request on the anthropic route (LiteLLM's), with what
    Claude Code sends and the measured comparison (fairness-r5 FR5-4)."""
    if mode == "adaptive":
        sent = "thinking {type: adaptive} (API-default display)"
    elif mode == "budget":
        sent = f"thinking {{type: enabled, budget_tokens: {budget:,}}}" if budget else "thinking"
    else:
        sent = "no thinking"
    return (
        f"{sent}, max_tokens {max_tokens:,}, the context-management beta (LiteLLM's); Claude "
        f"Code sends {CLAUDE_CODE_THINKING_REQUEST}; {THINKING_REQUEST_MEASURED}"
    )


# What Terminus-2 sends as sampling (fairness-r7 FR7-2): no temperature, top_p or any other
# sampling parameter on any route (Terminus2Options.temperature is None).
SAMPLING_NONE_SENT = "none sent (API default)"


def provider_sampling(entry: Any, route: str) -> dict[str, float] | str:
    """The sampling a Terminus-2 cell runs at (fairness-r7 FR7-2): Terminus-2 sends none; on
    the anthropic and openai routes the API default applies (SAMPLING_NONE_SENT); over
    OpenRouter, what OpenRouter adds for the pinned provider (roster `upstream_sampling`: {}
    when it adds nothing), or "not measured"."""
    if route != "openrouter":
        return SAMPLING_NONE_SENT
    measured = entry.sampling
    return "not measured" if measured is None else dict(measured)


def cell_adaptations(
    agent: str,
    route: str,
    model: str,
    effort: str,
    compact_tokens: int,
    batch_cache_ttl: CacheTTL = "1h",
) -> dict[str, Any]:
    """What the harness does differently for one (agent, route, model, effort) cell;
    `batch_cache_ttl` is the batch's Anthropic prompt-cache TTL (`anthropic_cache_ttl`)."""
    entry = roster_entry(model)
    facts: dict[str, Any] = {**roster_facts(model), "effort_wire": entry.wire_effort(effort)}
    facts |= effort_rung(model, effort)
    # Which keys the cell runs with (hardening key split): split on the common track, combined
    # (the sandbox can call the model) elsewhere.
    facts["credentials"] = KEY_MODE_TEXT[key_mode(agent)]
    facts["interactions"] = [
        *entry.interactions_for(agent),
        *AGENT_INTERACTIONS.get(agent, ()),
        *ROUTE_INTERACTIONS.get((agent, route), ()),
    ]
    if track_of(agent, model) == "cross":
        facts["cross_pair"] = (
            f"{agent} with a {entry.lab} model: the CLI's own context window and output cap "
            "for a model it does not know (not set by the harness; not measured)"
        )
    if entry.effort == "budget" and route == "anthropic":
        facts["thinking_budget"] = entry.thinking_budget(effort)
    elif entry.effort == "budget":
        # Not pinned on this route (fairness-r3 FR3-5, open): OpenRouter turns the effort into a
        # share of the request's max_tokens, so the budget depends on the harness's max_tokens.
        facts["thinking_budget_route"] = (
            f"{route}: effort {entry.wire_effort(effort)!r}, budget set by the provider from the "
            "request's max_tokens (the roster's "
            f"{entry.thinking_budget(effort):,} applies on the anthropic route only)"
        )
    if agent in RETRY_POLICIES:
        facts["retry_policy"] = RETRY_POLICIES[agent]
    if (agent, route) in GATEWAY_ADAPTATIONS:
        facts["gateway_adaptations"] = list(GATEWAY_ADAPTATIONS[(agent, route)])
    facts["transport"] = TRANSPORTS.get((agent, route), "https")
    if agent == "codex" and (shape := codex_request_shape(model)) is not None:
        facts["request_shape"] = shape
    if agent in SUBAGENTS:
        facts["subagents"] = SUBAGENTS[agent]
    if agent in NODE_CLIS:
        facts["node_heap"] = (
            f"NODE_OPTIONS={NODE_OPTIONS} and GEMINI_CLI_NO_RELAUNCH: the CLI's V8 heap pinned to "
            f"{NODE_HEAP_MB:,} MB in the 16 GiB sandbox (it relaunched itself with half the "
            "host's 164 GB; soak-r3 SOAK-R3-6)"
        )
    if agent == "terminus-2":
        limits = common_limits(model, compact_tokens)
        mode = reply_mode(model)
        name = model.lower()
        is_claude = "anthropic" in name or "claude" in name  # terminus_llm.is_anthropic_model
        out = {
            **facts,
            "reply_mode": mode,
            "reply_tool_choice": reply_tool_choice(model),
            "compact_at": limits.compact_at,
            "compact_unit": compact_unit_text(state_retention(entry, route)),
            # fairness-r8 FR8-3: one reading per cell (checker, ContextCounter, report)
            "state_retention": state_retention(entry, route) or "unmeasured",
            "max_output_tokens": limits.max_output_tokens,
            "observation_bytes": TERMINUS_OBSERVATION_BYTES,
            "streaming": True,
        }
        # What the output cap bounds on this endpoint (fairness-r6 FR6-2): the reply and its
        # reasoning, the reply only (the reasoning runs unbounded), or nothing.
        out["output_cap_scope"] = entry.cap_scope
        # Prompt caching (fairness-r6 FR6-6): Terminus-2 marks explicit breakpoints only for
        # Claude models (Harbor's rule); every other endpoint caches implicitly, or not at all.
        caches = entry.price is not None and entry.price.cache_read < entry.price.input
        if is_claude:
            # The batch's TTL, lowered where the endpoint needs it (fairness-r7 FR7-7: this was
            # 1h whatever the batch ran).
            ttl = cache_ttl(model, batch_cache_ttl)
            out["prompt_cache"] = f"explicit breakpoints (ttl {ttl})"
        else:
            out.pop("cache_ttl_max", None)
            out["prompt_cache"] = "provider implicit (no breakpoints)" if caches else "none"
        if route == "openrouter" and entry.effort == "budget":
            # fairness-r6 FR6-5: OpenRouter sets the provider's thinking budget from the
            # effort's share of max_tokens (debug.echo_upstream_body, scratch/fairness-r6/
            # effort_echo.jsonl: Opus 4.1 17,600 = 0.8 x 22,000, Gemini 2.5 Pro 26,214 = 0.8 x
            # 32,768); `roster_check.py --checks echo` re-measures it.
            wire = entry.wire_effort(effort) or ""
            if wire in OPENROUTER_EFFORT_SHARE:
                share = OPENROUTER_EFFORT_SHARE[wire]
                out["thinking_budget_provider"] = int(share * limits.max_output_tokens)
                # What the cap leaves for the reply (fairness-r7 FR7-8: 4.4K-6.6K at high).
                out["reply_room"] = limits.max_output_tokens - out["thinking_budget_provider"]
        if route == "openai":
            out["reasoning_context"] = (
                entry.reasoning_context
                or "api_default: the provider drops earlier-turn reasoning; Terminus-2 starts a "
                "user turn per call; no API switch"
            )
            if entry.reasoning_context and entry.id in ALL_TURNS_NOT_DEFAULT:
                out["reasoning_context_vs_default"] = (
                    "the API default drops earlier-turn reasoning on this model; all_turns keeps "
                    "it (fairness-r4 FR4-4)"
                )
        # fairness-r7 FR7-2: Terminus-2 sends no sampling parameter; what the cell runs at.
        out["provider_sampling"] = provider_sampling(entry, route)
        # fairness-r8 FR8-1: prompt tokens the provider adds to every call (a hidden system
        # prompt); Terminus-2 sends no system message.
        out["provider_prompt_overhead"] = (
            entry.prompt_overhead if entry.prompt_overhead is not None else "unmeasured"
        )
        if route == "openrouter" and isinstance(entry.upstream_sampling, dict):
            if served := entry.upstream_sampling.get("served_by"):
                out["provider_sampling_served_by"] = served
        if route == "anthropic":
            out["thinking_kept"] = "clear_thinking keep:all (as Claude Code)"
            budget = entry.thinking_budget(effort) if entry.effort == "budget" else None
            out["thinking_request"] = terminus_thinking_request(
                entry.effort, budget, limits.max_output_tokens
            )
            if budget is not None:  # fairness-r7 FR7-8
                out["reply_room"] = limits.max_output_tokens - min(
                    budget, limits.max_output_tokens - 1
                )
        elif entry.lab == "Anthropic" and entry.family and not _keeps_thinking_by_default(entry):
            out["thinking_kept"] = False
            out["state_kept_by_provider"] = False
        elif entry.lab == "Anthropic" and route == "openrouter":
            # fairness-r6 FR6-10: what OpenRouter sends Anthropic for these cells (debug echo).
            out["thinking_kept"] = (
                "the API default keeps earlier thinking (post-4.5 models; a state echo measured "
                "+12 input tokens with the blocks resent)"
            )
        if route == "openrouter" and entry.effort != "none" and "state_kept_by_provider" not in out:
            # Whether the pinned provider keeps the reasoning state Terminus-2 resends
            # (fairness-r7 FR7-1, roster `state_kept`): True, False, "signature" (Gemini's
            # thought signatures) or "unmeasured"; Claude models on OpenRouter too since
            # fairness-r8 FR8-3 (Fable 5.1: unmeasured).
            kept = state_retention(entry, route)
            out["state_kept_by_provider"] = (
                True
                if kept == "kept"
                else False if kept == "dropped" else kept if kept is not None else "unmeasured"
            )
        if route == "openrouter" and entry.lab == "Anthropic":
            if entry.effort == "budget":
                sent = (
                    f"thinking {{type: enabled, budget_tokens: "
                    f"{out.get('thinking_budget_provider', '?'):,}}}"
                    if isinstance(out.get("thinking_budget_provider"), int)
                    else "thinking enabled with a budget"
                )
            else:
                sent = (
                    "thinking {type: adaptive, display: summarized}, output_config effort "
                    f"{entry.wire_effort(effort)}"
                )
            out["thinking_request"] = (
                f"OpenRouter sends {sent}, max_tokens {limits.max_output_tokens:,} (the cell's "
                "cap; debug.echo_upstream_body, fairness-r6 FR6-10)"
            )
        if mode == "respond":
            out["summary_mode"] = (
                "text: summarization calls go without the respond tool (fairness-r3 FR3-7)"
            )
        return out
    if agent in NATIVE_OUTPUT_CAPS:
        facts["output_cap"] = NATIVE_OUTPUT_CAPS[agent]
    if route == "gemini":
        facts["gemini_route"] = (
            "the gateway translates generateContent to OpenRouter chat and back; thought "
            "signatures go to the CLI and are restored on the next call"
        )
    return facts
