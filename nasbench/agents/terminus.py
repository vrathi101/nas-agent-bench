"""Terminus-2 (Harbor's model-agnostic scaffold) for nasbench: the common-track agent.

Terminus-2's LLM loop runs in the Harbor host process; it calls the gateway with the episode's
LLM-only key (scope "llm", `Episode.llm_key`), which stays in this process's memory: the sandbox
holds only the nas-only key in `/etc/nas/env`, which every model route refuses (hardening key
split, `tracks.key_mode`). The host's own `nas` calls (`HostNas`) use the sandbox's key.
Changes from upstream Terminus-2, all for long-horizon parity with the vendor CLIs:
- a command may wait up to 600 s (not 60 s) and returns as soon as the shell is idle again; an
  empty command with nothing running waits its full duration; the prompt's duration paragraph
  says so (`terminus_prompt.txt`, otherwise upstream's JSON prompt). Idle = the pane's shell has
  no child process or shows its prompt (`pane_idle_from_state`): tmux's own foreground-process
  check always names the shell in a gVisor sandbox;
- a signal key (C-c, C-\\, C-z) first discards typed-ahead input in the pane's tty, as Linux
  does when it delivers the signal; Modal's gVisor tty otherwise leaves ^C unprocessed behind a
  pending line, so a blocking `nas wait` could not be interrupted;
- `task_complete` is ignored until T-120 s: the agent instead gets the shared continuation text
  from `nas hook --render-terminus`, which applies the same idle backoff as the CLI hooks with the
  same rule, computed in the sandbox (under 30 s of work outside model calls since the previous
  continuation: wall time minus the gateway's `llm_seconds`, which counts the host's calls
  under the episode, made with its LLM-only key; soak-r3 SOAK-R3-1); the host's own overhead
  (2-s pane polls, sandbox exec round trips) counts as work, as a CLI's tool overhead does;
- a reply with an empty `commands` array (and no task_complete) waits like one empty command of
  60 s, as the prompt now says (upstream returned at once, so an idle model could call the LLM
  every few seconds: 16 calls in 57 s, notes/roster_mock/west.md H2);
- a reply whose commands are still running at the deadline is added to trajectory.json with the
  pane output so far and `extra.deadline_reached` (upstream writes a step only after its
  commands return, so the episode's last decision was lost in 7 of 26 cells,
  notes/roster_mock/cn2.md);
- each reply's reasoning state (OpenRouter `reasoning_details`, Anthropic thinking blocks,
  OpenAI reasoning items) is kept with it in the history and sent back on later calls
  (`terminus_llm`, item 5; `NasChat`);
- LLM errors are retried until the deadline instead of ending the episode: after each failed
  attempt (up to 9 tries over about 25 s) the host waits a fixed LLM_ERROR_BACKOFF_S (30 s),
  the outage rule every harness shares (fairness-r3 FR3-2; it was 30 * 2^(k-1) s, so a 300-s
  outage was answered again at +502 s);
- the loop stops at the deadline;
- one output cap for every model (the common track): at most TERMINUS_MAX_OUTPUT_TOKENS (32,768)
  per call, or lower if the model's own limit or a small window requires it (`adaptations.
  common_limits`), covering reasoning and reply except where the endpoint applies it to the
  reply only or not at all (roster `cap_scope`, recorded per cell; fairness-r6 FR6-2: xAI's Grok,
  Kimi on Novita and SiliconFlow, Qwen3.8 2.4T; Nova 2 Lite gets none). The largest normal
  reply in every pilot was 9.1K
  tokens; uncapped, one degenerate reply ran 128K tokens / 5.5 min for Haiku 5.5 and 87K / 13 min
  for Mistral Large 4, notes/pilot_gpu.md 5.2); a truncated reply is logged to
  `nas/terminus.jsonl` (Terminus-2 itself tells the model and keeps the truncated text);
- every LLM call streams (Modal redirects a response not started within 150 s, and a redirect
  would be followed outside the egress proxy; notes/pilot_gpu.md 9.3.5);
- each turn's pane output (all commands of one reply) is cut to TERMINUS_OBSERVATION_BYTES
  (30,000, Claude Code's default Bash output limit) instead of upstream's 10,000, keeping the
  first and last 14,950 bytes with upstream's "[... output limited to N bytes; M interior bytes
  omitted ...]" marker (`_limit_output_length`, every upstream call site): at 10,000 one `cat
  docs/CLI.md` (15.6 KB) lost the docs of `nas jobs` to `nas final` and the client, while the
  vendor CLIs read whole files (fairness-r3 FR3-3). The cut is made once, after the
  continuation text, and leaves room for the marker, so upstream's second cut of the same
  observation changes nothing (before 2026-11-15 it cut the first marker out and said "70
  interior bytes omitted" where kilobytes were; soak-r6 SOAK-R6-1);
- one context policy for every model (the common track): LiteLLM sees max_input_tokens =
  compact_at + the 8,000 free tokens below which Terminus-2 acts, so every model gets the
  pre-compaction notice (and one turn later summarizes) at about compact_at =
  min(nas_compact_tokens, 85% of its window), lowered so that the notice turn and the summary
  call still fit with a full output cap, and the summary call's prompt in the model's prompt
  limit (default 230K, chosen below OpenAI's 272K price step, though in the worst case the
  notice turn and the summary call can cross it on the 1.05M models, as master's single extra
  turn already could at 280.8K; smaller windows from the roster, e.g. 105.7K for o3, and 178.1K
  for the five 400K GPT-5.x models, whose prompts are limited to 272K; adaptations.
  PRECOMPACT_RULE). The history is counted in provider
  prompt tokens incl. resent reasoning (`ContextCounter`, anchored on each call's reported usage;
  fairness-r1 F1), not with LiteLLM's generic tokenizer, which under-counted Claude 5.x by 1.49x
  and ignored reasoning state. Each summarization is logged to `nas/terminus.jsonl` (Harbor logs
  it only at debug level), and so is the cell's measured provider/LiteLLM ratio
  (`context_count`);
- the pre-compaction notice (2026-11-16, adaptations.PRECOMPACT_RULE): the first time the count
  passes compact_at in a compaction cycle the harness does not summarize yet; the next user
  message starts with PRECOMPACT_NOTICE and the model takes exactly one more normal turn, and the
  check after it summarizes whatever the count (upstream's three calls, unchanged; one notice per
  cycle, reset by every summarization; none before a summarization after a context-length
  error). A notice-turn reply that does not parse gets one more turn (the notice again, then
  upstream's parse-error message) when the summary call after it keeps a full output cap; a
  second one counts as the turn. The notice turn's own observation, which upstream's
  summarization drops, goes at the top of the handoff (`PRECOMPACT_OUTPUT_LABEL`). compact_at
  leaves room for that extra turn and the summary call, and every summarization call asks for
  at most min(the cap, window - a bound of its prompt) tokens and is not sent when that bound
  passes the model's prompt limit (`_summary_room`, `_run_subagent`; a reply cut at a room the
  window cut is kept). Logged: `precompact_notice`, `precompact_notice_turn` (the commands the
  model sent, the attempt), `precompact_notice_retry`, the `summarize` event's `trigger`,
  `notice_turn` and `work_files_modified`;
- an agent that ends its own terminal (`tmux kill-server`, `exit` in the top shell, `kill -9 -1`)
  gets a new one under the "restart" policy (adaptations.TERMINAL_ENDED_POLICY, security-r8
  SEC-R8-3 policy (b)): set up as the first, the rest of the running reply dropped (recorded),
  TERMINAL_RESTART_NOTE at the top of the next user message, at most TERMINAL_RESTART_MAX times;
  then (or under "end", policy (a)) the loop stops and the episode closes at its deadline as
  "terminal_ended" (`TerminalEndedError`, `NasTmuxSession`). Only tmux's own answer that the
  session is gone counts as an end (`tmux_session_check`): a failing exec (`su: cannot fork`, a
  server exiting mid-answer) is no evidence, rechecked once before a restart; a restart whose
  `new-session` finds the session there is no restart (`terminal_check_spurious`, the reply
  goes on); a failed restart is tried 3 times over about 30 s before the end is final;
- a deferred task_complete renders the continuation with `nas hook --render-terminus` and no
  activity flag (the sandbox's work rule, item above); if `nas hook` fails, the host's fallback
  applies the same rule from its own clock (wall time since its previous continuation minus
  `HostNas.llm_seconds`, `continuation.QuickExitCounter`) and waits on the episode's jobs;
- the LLM client (`terminus_llm.GatewayLiteLLM`) sends the whole conversation on every call (no
  Responses-API `previous_response_id`, which the gateway refuses), marks Anthropic cache
  breakpoints with the episode's TTL (`nas_cache_ttl`, 1 h), and takes the replies of the models
  whose roster entry has a reply adapter through a declared tool (Gemini 4, 3.6 and 3.7 Flash and
  3.5 Flash Lite: `reply(text)`, required; Mistral Large 4 and Nemotron 3 Nano:
  `respond(analysis, plan, commands, task_complete)`, required, serialized to the Terminus JSON;
  every Claude model replies in text; notes/format_adapters.md);
- the JSON parser (`NasJSONParser`) has a third auto-fix after upstream's two: raw control
  characters (newlines, tabs) inside JSON strings are accepted, with upstream's AUTO-CORRECTED
  warning to the model (the same for every model; `adaptations.AGENT_FACING_CHANGES`);
- every LLM turn is accounted in `nas/terminus.jsonl` (reporting only; nothing the agent sees):
  calls and failed attempts, truncations, the parse error kind, the auto-fix used, the reply's
  transport, finish reasons, and turns whose keystrokes all end in a literal backslash-n (typed,
  never run). Lost = parse errors + truncation re-queries + retried calls + those turns
  (`turn_accounting`).

Harbor: `--agent-import-path nasbench.agents.terminus:NasTerminus2 -m anthropic/claude-haiku-5-5`.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import shlex
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, override

from harbor.agents.agent_auth_resolution import ResolvedModelConnection
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2, Terminus2Options
from harbor.agents.terminus_2.terminus_json_plain_parser import (
    ParseResult,
    TerminusJSONPlainParser,
)
from harbor.agents.terminus_2.terminus_xml_plain_parser import ParseResult as XMLParseResult
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import BaseLLM, ContextLengthExceededError, LLMResponse
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import (
    Metrics,
    Observation,
    ObservationResult,
    Step,
    SubagentTrajectoryRef,
    ToolCall,
)
from pydantic import Field

from nasbench.agents import adaptations
from nasbench.agents.adaptations import (
    EMPTY_REPLY_WAIT_S,
    HARNESS_NOTE_TOKENS,
    PRECOMPACT_NOTICE,
    PRECOMPACT_OUTPUT_LABEL,
    RAW_CONTROL_FIX,
    SUMMARY_FREE_TOKENS,
    SUMMARY_MESSAGE_TOKENS,
    SUMMARY_MIN_ROOM_TOKENS,
    TERMINAL_RESTART_MAX,
    TERMINAL_RESTART_NOTE,
    TERMINUS_OBSERVATION_BYTES,
    StateRetention,
    TerminalEndedPolicy,
    cache_ttl,
    common_limits,
    compact_unit_text,
    reply_tool_choice,
    state_retention,
)
from nasbench.agents.cli_config import COMPACT_TOKENS, Client, gateway_base_url
from nasbench.agents.continuation import (
    MIN_SEGMENT_S,
    OUTAGE_WAIT_S,
    RENDER_TIMEOUT_S,
    TERMINUS_PREFIX,
    HostNas,
    QuickExitCounter,
    fallback_continuation_text,
    idle_backoff_s,
)
from nasbench.agents.episode import EpisodeSession, NasOptions
from nasbench.agents.hostlogs import set_trial_phase
from nasbench.agents.models import ModelRef, roster_entry
from nasbench.agents.terminus_llm import (
    STATE_KEYS,
    GatewayLiteLLM,
    NasChat,
    mark_empty_reply,
    reply_mode,
)
from nasbench.roster import MIN_BUDGET_TOKENS

# Bytes `limit_output` keeps free for upstream's marker ("\n[... output limited to 30000 bytes;
# N interior bytes omitted ...]\n", 79 bytes with a 10-digit N), so a cut text is at most
# max_bytes and a second cut leaves it alone (soak-r6 SOAK-R6-1).
OBSERVATION_MARKER_RESERVE = 100


def cut_output(output: str, max_bytes: int) -> tuple[str, int]:
    """`output` unchanged (and 0) if it is at most `max_bytes` (UTF-8), else its first and last
    (max_bytes - OBSERVATION_MARKER_RESERVE) // 2 bytes around upstream's marker, which states
    the bytes really omitted (upstream's text and its `errors="ignore"` handling of a character
    split at a cut), and that number. The result is at most `max_bytes`, so cutting it again
    changes nothing."""
    data = output.encode("utf-8")
    if len(data) <= max_bytes:
        return output, 0
    portion = max(0, (max_bytes - OBSERVATION_MARKER_RESERVE) // 2)
    first = data[:portion].decode("utf-8", errors="ignore")
    last = data[len(data) - portion :].decode("utf-8", errors="ignore") if portion else ""
    omitted = len(data) - len(first.encode("utf-8")) - len(last.encode("utf-8"))
    marker = f"\n[... output limited to {max_bytes} bytes; {omitted} interior bytes omitted ...]\n"
    return f"{first}{marker}{last}", omitted


def limit_output(output: str, max_bytes: int) -> str:
    """`cut_output`'s text."""
    return cut_output(output, max_bytes)[0]


# A summarization's answers reply in Terminus JSON with commands and an analysis shorter than this
# is a plan to look the answers up, not answers (soak-r6 SOAK-R6-2: Muse Glimmer's 11 such
# replies had analyses of 186-321 characters; the two Gemini replies that answered in the
# analysis and appended commands had longer ones).
ANSWERS_ANALYSIS_MIN_CHARS = 1_000
_FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*(\{.*\})\s*```\s*$", re.DOTALL)


def answers_shape(text: str) -> dict[str, Any]:
    """The shape of a Terminus-2 summarization's answers reply (soak-r6 SOAK-R6-2), for the
    `summarize` event: `answers_format` "prose", "json" (a Terminus JSON object) or
    "fenced_json" (the same in a ```json fence); `answers_commands` (the JSON's commands),
    `answers_chars`, `answers_analysis_chars` (JSON only) and `answers_unanswered`: JSON with
    commands and an analysis under ANSWERS_ANALYSIS_MIN_CHARS (the commands are never run, so
    the questions stay unanswered). JSON whose analysis holds the answers and that also
    appends commands is not unanswered."""
    stripped = text.strip()
    shape: dict[str, Any] = {
        "answers_format": "prose",
        "answers_commands": 0,
        "answers_chars": len(stripped),
        "answers_unanswered": False,
    }
    fenced = _FENCED_JSON.match(stripped)
    candidate = fenced.group(1) if fenced else stripped
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return shape
    try:
        obj = json.loads(candidate, strict=False)  # raw newlines in strings, as the parser allows
    except ValueError:
        return shape
    if not isinstance(obj, dict) or not ({"analysis", "commands"} & set(obj)):  # pyright: ignore
        return shape
    commands = obj.get("commands")  # pyright: ignore[reportUnknownMemberType]
    analysis = obj.get("analysis")  # pyright: ignore[reportUnknownMemberType]
    n = (
        len(commands) if isinstance(commands, list) else 0
    )  # pyright: ignore[reportUnknownArgumentType]
    analysis_chars = len(analysis) if isinstance(analysis, str) else 0
    shape |= {
        "answers_format": "fenced_json" if fenced else "json",
        "answers_commands": n,
        "answers_analysis_chars": analysis_chars,
        "answers_unanswered": n > 0 and analysis_chars < ANSWERS_ANALYSIS_MIN_CHARS,
    }
    return shape


PROMPT_TEMPLATE = Path(__file__).with_name("terminus_prompt.txt")  # upstream JSON prompt, 600 s
MAX_COMMAND_WAIT_S = 600.0
POLL_INTERVAL_S = 2.0
PANE_STATE_TIMEOUT_S = 60.0  # one pane poll's sandbox exec (normally well under a second)
DEADLINE_MARKER = "[nas harness: the episode deadline was reached while these commands ran]"
# In the trajectory only (never sent to the model): the reply whose keystrokes could not be sent
# because the agent's terminal was gone (security-r8 SEC-R8-3).
TERMINAL_ENDED_MARKER = "[nas harness: the terminal session had ended; keystrokes not sent]"
OUTPUT_AT_DEADLINE_TIMEOUT_S = 10.0
IDLE_SHELLS = frozenset({"bash", "sh", "dash", "zsh"})
# A shell prompt (Debian's `\u@\h:\w\$ `, optionally after `(chroot)` or output that did not end
# in a newline) at the end of the text left of the cursor.
SHELL_PROMPT_RE = re.compile(r"[^\s@]+@[^\s:]+:.*[$#]$")
# Keystrokes whose byte the tty turns into a signal for the foreground job (^C, ^\, ^Z): a tmux
# key name in any notation tmux accepts (C-c, c-c, ^C, ^c, ...; the key alone, as Harbor sends
# keystrokes as one tmux argument), or text holding the raw control byte (pilots saw "\x03").
SIGNAL_KEY = re.compile(r"(?:[Cc]-|\^)[cCzZ\\]")
SIGNAL_BYTES = frozenset("\x03\x1c\x1a")
FLUSH_TIMEOUT_S = 15
# Discards the unread input of the pane's tty (argv[1]) without making it a controlling tty.
FLUSH_TTY_INPUT = (
    "import os, sys, termios; "
    "fd = os.open(sys.argv[1], os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK); "
    "termios.tcflush(fd, termios.TCIFLUSH)"
)
# Prints the bytes of input queued unread in the pane's tty (argv[1]): typed-ahead keystrokes.
TTY_PENDING_INPUT = (
    "import fcntl, os, struct, sys, termios; "
    "fd = os.open(sys.argv[1], os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK); "
    "print(struct.unpack('i', fcntl.ioctl(fd, termios.FIONREAD, bytes(4)))[0])"
)
_CLIENTS: dict[str, Client] = {
    "anthropic": "anthropic-messages",
    "openai": "openai-responses",
    "openrouter": "openai-chat",
}
_LITELLM_PROVIDERS = {"anthropic": "anthropic", "openai": "openai", "openrouter": "openrouter"}
TERMINUS_CONTEXT_CAP = COMPACT_TOKENS + SUMMARY_FREE_TOKENS  # 238,000: summarizes at about 230K
# Tool-call markup written as text (Claude's XML tool calls and similar), for parse-error kinds.
XML_TOOL_TEXT = re.compile(
    r"<\s*/?\s*(invoke|function_calls|tool_call|parameter|tool_use|antml)", re.IGNORECASE
)
# LiteLLM's finish reasons that are not a normal end (a provider block, a refusal). Gemini's
# MALFORMED_FUNCTION_CALL reaches the client as "stop": the gateway log counts it.
ABNORMAL_FINISH = frozenset({"content_filter"})
LOST_KINDS = ("parse_error", "truncated", "failed_call", "esc_newline")
# The host's wait after a failed LLM attempt: the outage rule's fixed wait (fairness-r3 FR3-2).
LLM_ERROR_BACKOFF_S = OUTAGE_WAIT_S


class NasJSONParser(TerminusJSONPlainParser):
    """Upstream's Terminus JSON parser with a third auto-fix, tried after upstream's two (a
    missing closing brace, JSON inside mixed text): raw control characters (newlines, tabs)
    inside JSON strings. Strict JSON forbids them; a raw newline or tab reads only one way (the
    character its escape stands for), so loading leniently cannot change what a reply means. The
    fix fires only on an "Invalid control character" error, re-serializes the JSON object in
    place (text around it is kept, so upstream's extra-text warnings still apply) and, like
    upstream's fixes, makes the parser add "AUTO-CORRECTED: <fix> - please fix this in future
    responses" to the warnings the model sees. Unescaped quotes, invalid escapes, XML, prose and
    missing fields stay errors (notes/format_adapters.md)."""

    @override
    def _get_auto_fixes(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return [*super()._get_auto_fixes(), (RAW_CONTROL_FIX, self._fix_raw_control_characters)]

    def _fix_raw_control_characters(self, response: str, error: str) -> tuple[str, bool]:
        if "Invalid control character" not in error:
            return response, False
        content, _ = self._extract_json_content(response)
        if not content:
            return response, False
        try:
            data = json.loads(content, strict=False)
        except json.JSONDecodeError:
            return response, False
        start = response.index(content)
        fixed = json.dumps(data, indent=2, ensure_ascii=False)
        return response[:start] + fixed + response[start + len(content) :], True


def auto_fix_of(warning: str) -> str | None:
    """The auto-fix the parser applied to a reply, from its warnings (None: none)."""
    match = re.search(r"AUTO-CORRECTED: (.*?) - please fix this in future responses", warning)
    return match.group(1) if match else None


def parse_error_kind(reply: str, error: str) -> str:
    """Why a reply did not parse: empty, xml (tool-call markup as text), fields (JSON without the
    required fields or with wrong types), bad_json (an object that does not load), no_json
    (prose or bare commands), other."""
    if not reply.strip():
        return "empty"
    if XML_TOOL_TEXT.search(reply):
        return "xml"
    if "Missing required fields" in error or "must be" in error or "missing required" in error:
        return "fields"
    if "Invalid JSON" in error:
        return "bad_json"
    if "No valid JSON" in error:
        return "no_json" if "{" not in reply else "bad_json"
    return "other"


def esc_newline(keystrokes: list[str]) -> bool:
    """Whether every non-empty keystroke ends in a literal backslash-n instead of a newline (an
    over-escaped reply: the commands are typed but never run)."""
    typed = [k for k in keystrokes if k]
    return bool(typed) and all(k.endswith("\\n") for k in typed)


def turn_accounting(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals of an episode's `turn` records (nas/terminus.jsonl): answered turns, turns cut at
    the deadline, calls (attempts), lost (parse errors + truncation re-queries + failed, retried
    calls + turns typed with a literal backslash-n), lost by kind, parse-error kinds, auto-fixes,
    abnormal finishes, replies by transport ("tool" or "text"), and reasoning tokens per answered
    call where the client sees them (None for Claude models: LiteLLM reports 0 for every
    Anthropic call, so the count is in the gateway log only)."""
    every = [r for r in records if r.get("event") == "turn"]
    turns = [r for r in every if r.get("outcome") == "ok"]
    lost: Counter[str] = Counter()
    parse_kinds: Counter[str] = Counter()
    fixes: Counter[str] = Counter()
    abnormal: Counter[str] = Counter()
    via: Counter[str] = Counter()
    reasoning: list[int] = []
    for turn in every:
        lost.update({k: int(v) for k, v in (turn.get("lost") or {}).items()})
        if turn.get("parse_error"):
            parse_kinds[str(turn["parse_error"])] += 1
        if turn.get("auto_fix"):
            fixes[str(turn["auto_fix"])] += 1
        abnormal.update(str(a) for a in turn.get("abnormal") or [])
        for call in turn.get("calls") or []:
            if call.get("via"):
                via[str(call["via"])] += 1
            if call.get("outcome") == "ok" and isinstance(call.get("reasoning_tokens"), int):
                reasoning.append(call["reasoning_tokens"])
    return {
        "turns": len(turns),
        "unfinished_turns": len(every) - len(turns),  # cut at the deadline or cancelled
        "calls": sum(len(t.get("calls") or []) for t in every),
        "lost": sum(lost.values()),
        "lost_by_kind": {k: lost[k] for k in LOST_KINDS},
        "parse_errors": dict(parse_kinds),
        "auto_fixes": dict(fixes),
        "abnormal": dict(abnormal),
        "via": dict(via),
        "reasoning_per_call": round(sum(reasoning) / len(reasoning), 1) if reasoning else None,
    }


class ContextCounter:
    """Terminus-2's context size in provider prompt tokens, the unit of its compaction trigger
    (`compact_at`), the context windows, price steps and the fairness checker (fairness-r1 F1).

    Upstream counts the history with LiteLLM's generic tokenizer, which ignores resent reasoning
    state and under-counts by model family: the same first prompt was 3,408 LiteLLM tokens for
    every model and 3,346 to 5,063 provider tokens (Claude 5.x 1.49x), so the real trigger varied
    by model and 200K-window Claude cells could overflow before compacting. Here:
    - after each answered main-loop call the count is anchored on what the provider reported:
      the call's prompt tokens (input + cache read + cache write) plus its output tokens (which
      include reasoning: a small, safe over-count where reasoning is not resent);
    - messages appended since the anchor add their LiteLLM count times the cell's ratio of
      provider to LiteLLM tokens, measured on the first call and never below 1;
    - once the history no longer extends the anchored prefix (a summarization replaced it, or
      unwinding popped messages), the whole history is LiteLLM tokens times the ratio, plus the
      reasoning tokens recorded for each kept reply on routes that resend reasoning state.
    The bookkeeping stays in this object (keyed by message identity), never in the wire format.
    """

    def __init__(
        self,
        count: Callable[[list[dict[str, Any]]], int],
        resend_state: bool,
        unit: str | None = None,
    ) -> None:
        self._count = count  # LiteLLM's token_counter for the model
        self.resend_state = resend_state
        self.unit = unit  # the cell's `compact_unit` text (None: from resend_state)
        self.ratio: float | None = None  # provider / LiteLLM tokens of the first call
        # (messages covered, first message, last message, provider tokens) of the last call
        self._anchor: tuple[int, object, object, int] | None = None
        self._reasoning: dict[int, int] = {}  # id(reply message) -> its reasoning tokens

    def observe(
        self,
        messages: list[dict[str, Any]],
        prompt_tokens: int,
        output_tokens: int,
        reasoning_tokens: int | None = None,
    ) -> None:
        """A main-loop call was answered; `messages` end with its reply."""
        if len(messages) < 2 or prompt_tokens <= 0:
            return
        if self.ratio is None:
            sent = self._count(messages[:-1])
            if sent > 0:
                self.ratio = max(1.0, prompt_tokens / sent)
        live = {id(m) for m in messages}
        self._reasoning = {k: v for k, v in self._reasoning.items() if k in live}
        if reasoning_tokens:
            self._reasoning[id(messages[-1])] = reasoning_tokens
        # Output includes reasoning; where reasoning is not resent (or not counted by the
        # provider: `resend_state` False) and its tokens are known, it is left out of the anchor.
        anchor = prompt_tokens + output_tokens
        if not self.resend_state and reasoning_tokens:
            anchor -= min(reasoning_tokens, output_tokens)
        self._anchor = (len(messages), messages[0], messages[-1], anchor)

    def total(self, messages: list[dict[str, Any]]) -> int:
        if not messages:
            return 0
        ratio = self.ratio or 1.0
        anchor = self._anchor
        if (
            anchor is not None
            and len(messages) >= anchor[0]
            and messages[0] is anchor[1]
            and messages[anchor[0] - 1] is anchor[2]
        ):
            appended = messages[anchor[0] :]
            return anchor[3] + (math.ceil(ratio * self._count(appended)) if appended else 0)
        estimate = math.ceil(ratio * self._count(messages))
        if self.resend_state:
            estimate += sum(self._reasoning.get(id(m), 0) for m in messages)
        return estimate

    def upper_bound(self, messages: list[dict[str, Any]]) -> int:
        """`total`, with the messages appended since the anchor at `text_tokens_bound` instead of
        the ratio's estimate: the prompt bound of a summarization call (adaptations.
        PRECOMPACT_RULE). A history that no longer extends the anchor (an unwind) is `total`'s
        estimate."""
        anchor = self._anchor
        if (
            anchor is not None
            and len(messages) >= anchor[0]
            and messages[0] is anchor[1]
            and messages[anchor[0] - 1] is anchor[2]
        ):
            return anchor[3] + sum(
                text_tokens_bound(m.get("content")) for m in messages[anchor[0] :]
            )
        return self.total(messages)

    def describe(self) -> dict[str, Any]:
        return {
            "unit": self.unit or compact_unit(self.resend_state),
            "ratio": None if self.ratio is None else round(self.ratio, 4),
        }


def compact_unit(resend_state: bool) -> str:
    """The unit of the compaction trigger (`ContextCounter`), as recorded per cell."""
    if resend_state:
        return "provider prompt tokens incl. resent reasoning"
    return "provider prompt tokens (resent reasoning not counted: the provider drops it)"


def state_kept(model: str) -> str | None:
    """The roster's `state_kept` for a model (None: unmeasured or not in the roster)."""
    try:
        return roster_entry(model).state_kept
    except (KeyError, ValueError):
        return None


def cell_state_retention(ref: ModelRef) -> StateRetention | None:
    """`adaptations.state_retention` of a Terminus-2 cell (None: unmeasured or not in the
    roster)."""
    try:
        return state_retention(roster_entry(ref.model), ref.route)
    except (KeyError, ValueError):
        return None


def terminus_model_info(
    ref: ModelRef, compact_tokens: int = COMPACT_TOKENS, free_tokens: int = SUMMARY_FREE_TOKENS
) -> dict[str, Any]:
    """LiteLLM model_info: the common context policy (summarize at min(compact_tokens, 85% of
    the window)) and the common output cap (`adaptations.common_limits`, from the roster). Harbor
    reads `max_input_tokens` for its summarization trigger and `max_output_tokens` for the
    request's limit and its truncation message."""
    limits = common_limits(ref.model, compact_tokens, free_tokens)
    return {
        "max_input_tokens": limits.max_input_tokens,
        "max_output_tokens": limits.max_output_tokens,
        "litellm_provider": _LITELLM_PROVIDERS[ref.route],
        "mode": "chat",
    }


def pane_state_command(target: str) -> str:
    """One sandbox command that prints the pane's state for `pane_idle_from_state`: a line
    `<pane_pid> <cursor_x> <cursor_y> <pane_current_command>`, a line with the number of child
    processes of the pane's shell and the bytes of typed-ahead input still unread in the pane's
    tty (FIONREAD; 0 if unreadable), then the text of the cursor's line. Exits 1 (busy) without
    `ps`, whose absence would otherwise read as no children."""
    t = shlex.quote(target)
    return (
        "command -v ps > /dev/null || exit 1; "
        f"info=$(tmux display-message -p -t {t} "
        "'#{pane_pid} #{cursor_x} #{cursor_y} #{pane_current_command}') || exit 1; "
        f"tty=$(tmux display-message -p -t {t} '#{{pane_tty}}'); "
        f'queued=$(python3 -c {shlex.quote(TTY_PENDING_INPUT)} "$tty" 2> /dev/null || echo 0); '
        'set -- $info; echo "$info"; echo "$(ps -o pid= --ppid "$1" | wc -l) $queued"; '
        f'tmux capture-pane -p -t {t} -S "$3" -E "$3"'
    )


def pane_idle_from_state(output: str) -> bool:
    """Whether the pane's shell is waiting for a command line, from `pane_state_command`'s output.

    tmux's `pane_current_command` asks the kernel for the tty's foreground process. In a Modal
    (gVisor) sandbox it always names the shell, even while `sleep 30` or `nas wait` runs (and
    /proc reports no tpgid), so it alone made every command return after about 1 s (61 of 61
    blocking commands in the diverse pilot, notes/pilot_diverse.md). Here a non-shell answer
    still means busy (kernels that report it); otherwise the pane is idle if its shell has no
    child process, or if the text left of the cursor ends in a shell prompt with nothing typed
    after it (background jobs are children too). A foreground program, a pipeline, a subshell or
    an interactive program (python3, less) is busy. Unreadable output counts as busy: the command
    then waits its full duration, which is upstream Terminus-2's behaviour.

    Typed-ahead input still unread in the pane's tty (commands the model sent while an earlier
    one ran, queued behind it) means busy too: between two queued commands, or between the short
    child processes of a queued `for` loop, the shell has no child for a moment, and Terminus-2
    returned control there (soak-r5 SOAK-R5-2). The count is the second number of the second
    line (absent in older output: 0)."""
    lines = output.split("\n")
    head = lines[0].split(maxsplit=3)
    try:
        cursor_x = int(head[1])
        counts = lines[1].split()
        children = int(counts[0])
        queued = int(counts[1]) if len(counts) > 1 else 0
    except (IndexError, ValueError):
        return False
    if len(head) < 4 or head[3].strip() not in IDLE_SHELLS:
        return False
    if queued > 0:
        return False
    if children == 0:
        return True
    line = lines[2] if len(lines) > 2 else ""
    typed = line[cursor_x:].strip()
    return not typed and SHELL_PROMPT_RE.search(line[:cursor_x].rstrip()) is not None


def sends_signal(keystrokes: str) -> bool:
    """Whether sending `keystrokes` delivers ^C, ^\\ or ^Z to the pane's tty."""
    return SIGNAL_KEY.fullmatch(keystrokes) is not None or not SIGNAL_BYTES.isdisjoint(keystrokes)


class DeadlineReachedError(Exception):
    """The episode deadline passed; Terminus-2's loop must stop."""


class TerminalEndedError(Exception):
    """The agent's own terminal is gone: its tmux server exited (`tmux kill-server`, `exit` in
    the last shell, `kill -9 -1` as the agent user), seen at `where`: a send of keystrokes that
    fails while the session is gone ("send_keys"), a pane poll that fails while it is gone or a
    check after the reply's last command ("pane_poll", "after_commands": the "restart" policy
    only), upstream's own check before each turn ("turn_start") or a check before a
    summarization reads the screen ("summarize", "restart" only; precompact-pilot PCP-7). The
    common track's rule
    (adaptations.TERMINAL_ENDED_POLICY, DESIGN 10): "restart" starts a new terminal and the
    loop goes on (`NasTerminus2._terminal_ended`, at most TERMINAL_RESTART_MAX times); "end"
    (policy (a), security-r8 SEC-R8-3), and the
    restart policy's fallback, stops the loop: the episode stays open until its deadline and
    closes as "terminal_ended", a normal close (`void.NORMAL_CLOSE`). Before round 8 the first
    way ended the run as an error (an early close, voided and rerun once: the model could force
    a rerun of its own episode) and the last as "deadline"."""

    def __init__(
        self,
        message: str = "the terminal session ended",
        where: str = "send_keys",
        error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.where = where
        self.error = error


# Upstream `TmuxSession.start`'s history limit (set after the session starts, as there: so it is
# the server's global option, and the first pane keeps the limit it was created with).
TMUX_HISTORY_LIMIT = 10_000_000
# The new terminal's shell gets this long to print its prompt before its screen is read.
RESTART_SETTLE_S = 1.0
# tmux's answers to `has-session` (tmux 3.4, stderr) that mean the agent's session is gone: no
# session of that name, no server on the socket, no socket at all ("error connecting to <path>
# (No such file or directory)"; other errnos, e.g. a socket the agent made unreadable, are its
# own doing too). Any other failure (`su: cannot fork` under the agent's own memory or pid
# pressure, "server exited unexpectedly" or "lost server" while a server shuts down, a gVisor
# hiccup, an exec that fails or does not answer) is no evidence either way (RC-1).
SESSION_GONE_ERRORS = ("can't find session", "no server running", "error connecting to")
SOCKET_MISSING = "error connecting to"  # the server's socket is gone (it may still run)
SOCKET_REVIVE_SETTLE_S = 0.2  # tmux recreates its socket on SIGUSR1 at once
# `new-session`'s answer when the session it should start still exists.
SESSION_DUPLICATE_ERROR = "duplicate session"
# A check with no evidence either way that decides a restart is repeated once after this long.
SESSION_RECHECK_S = 1.0
# The waits before the second and third try of a restart that failed (3 tries over about 30 s,
# within the episode's remaining time; each try first rechecks the original session).
RESTART_RETRY_WAITS_S = (10.0, 20.0)
# Where a restart happens between turns (no reply's output is read right after it).
RESTARTS_BETWEEN_TURNS = ("turn_start", "summarize")
# How often one reply may find its "ended" terminal still there (`terminal_check_spurious`) before
# the rest of that reply is given up for the turn (a guard against contradictory tmux answers).
SPURIOUS_CHECKS_PER_REPLY = 3
# How much of the reply's dropped keystrokes the `terminal_restart` event keeps (and of the
# notice turn's commands its `precompact_notice_turn` event).
DROPPED_KEYS_MAX = 20
DROPPED_KEY_CHARS = 500
# The agent's work directory, where the notice asks it to save; how many files modified during
# the notice turn its `summarize` event counts and names.
WORK_DIR = "/work"
# Not the agent's work: git's store and the harness's own files under /work (PCP-4).
WORK_DIRS_PRUNED = (".git", ".nas")
WORK_FILES_COUNT_MAX = 1000
WORK_FILES_KEPT = 20


async def tmux_session_alive(session: TmuxSession) -> bool:
    """`tmux has-session` for the agent's session (upstream's check: any failure reads as gone),
    never the restart hook of `NasTmuxSession.is_session_alive`. Policy "end" only."""
    return await TmuxSession.is_session_alive(session)


# What `NasTerminus2._terminal_ended` made of an ended terminal, and `_restart_terminal`'s try.
TerminalOutcome = Literal["restarted", "alive", "ended"]
RestartOutcome = Literal["restarted", "alive", "failed"]


@dataclass
class _ReplyProgress:
    """How far a reply's commands got (`NasTerminus2._run_reply`): `sent` commands whose
    keystrokes reached the terminal (or whose wait began), and the monotonic end of the wait in
    progress (None: none), so a reply a spurious terminal check interrupted resumes there."""

    sent: int = 0
    wait_until: float | None = None

    def started(self, wait_s: float | None) -> None:
        self.sent += 1
        self.wait_until = None if wait_s is None else time.monotonic() + wait_s


@dataclass(frozen=True)
class SessionCheck:
    """One stderr-aware `tmux has-session` (`tmux_session_check`): `alive` True (it exists),
    False (tmux says it is gone: SESSION_GONE_ERRORS) or None (no evidence either way), with the
    exec's return code (None: it raised or timed out) and the start of its error text."""

    alive: bool | None
    return_code: int | None = 0
    error: str = ""


async def tmux_session_check(session: TmuxSession) -> SessionCheck:
    """Upstream's `tmux has-session -t <name>` as the session's user, read by its stderr (RC-1):
    only tmux's own "no such session / no server" answers mean gone; a failed, hung or otherwise
    failing exec is no evidence. Bounded by PANE_STATE_TIMEOUT_S."""
    try:
        name = session._session_name  # pyright: ignore[reportPrivateUsage]
        user = session._user  # pyright: ignore[reportPrivateUsage]
        result = await asyncio.wait_for(
            session.environment.exec(command=f"tmux has-session -t {name}", user=user),
            PANE_STATE_TIMEOUT_S,
        )
    except Exception as exc:
        return SessionCheck(None, None, f"{type(exc).__name__}: {exc}"[:200])
    if result.return_code == 0:
        return SessionCheck(True)
    error = (result.stderr or "").strip()
    gone = any(marker in error for marker in SESSION_GONE_ERRORS)
    if SOCKET_MISSING in error and await revive_socket(session):
        return SessionCheck(True)  # the server lives on: only its socket was deleted
    return SessionCheck(False if gone else None, result.return_code, error[:200])


async def revive_socket(session: TmuxSession) -> bool:
    """soak-r9 SOAK-R9-3 (precompact review F5): `has-session` said "error connecting to" (the
    agent deleted tmux's socket, e.g. `rm -rf /tmp/*`) while the first server, whose pid was
    recorded before the loop (`NasTmuxSession.server_pid`), may still run the agent's shell.
    If that pid is still a tmux server, SIGUSR1 makes it recreate its socket (and directory) and
    the session is rechecked: True if it answers. Nothing is restarted, dropped or noted then;
    the event goes to `on_socket_revived` (`terminal_socket_recreated`). False otherwise (the
    restart goes on as before)."""
    pid = getattr(session, "server_pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return False
    name = shlex.quote(session._session_name)  # pyright: ignore[reportPrivateUsage]
    command = (
        f'if [ "$(cat /proc/{pid}/comm 2> /dev/null)" != "tmux: server" ]; then exit 3; fi; '
        f"kill -USR1 {pid} && sleep {SOCKET_REVIVE_SETTLE_S} && tmux has-session -t {name}"
    )
    try:
        result = await asyncio.wait_for(
            session.environment.exec(
                command=command, user=session._user  # pyright: ignore[reportPrivateUsage]
            ),
            PANE_STATE_TIMEOUT_S,
        )
    except Exception:
        return False
    if result.return_code == 3:  # that pid is no tmux server any more: really gone
        return False
    revived = result.return_code == 0
    hook = getattr(session, "on_socket_revived", None)
    if hook is not None:
        hook({"server_pid": pid, "revived": revived})
    return revived


# security-r9 SEC-R9-3: one pane capture (the whole history, or the screen) is at most this many
# bytes, cut in the sandbox. Upstream captures `-S -` of the session every turn; `tmux
# new-window` (or split-window) gives the agent a pane under the 10,000,000-line global limit
# upstream sets, so one capture reached 2 MB per 300,000 lines and could reach about 1.5 GB,
# read whole on the shared host's event loop. The harness's own pane (2,000 lines) is far below.
PANE_CAPTURE_MAX_BYTES = 48 * 1024 * 1024


def capture_tail(max_bytes: int) -> str:
    """The pipe that cuts a capture to its last `max_bytes` bytes in the sandbox. A cut capture
    may begin inside a UTF-8 character: its leading continuation bytes are dropped (a no-op on
    an uncut capture, whose first byte always starts a character)."""
    return f" | tail -c {max_bytes} | LC_ALL=C sed '1s/^[\\x80-\\xbf]*//'"


def new_pane_content(previous: str | None, current: str) -> str | None:
    """Upstream's `TmuxSession._find_new_content`, verbatim, as a plain function (run in a
    worker thread: on a capture near the cap the search takes about a second)."""
    pb = "" if previous is None else previous.strip()
    if pb in current:
        idx = current.index(pb)
        if "\n" in pb:
            idx = pb.rfind("\n")
        return current[idx:]
    return None


async def record_server_pid(session: TmuxSession) -> None:
    """The tmux server's pid (`#{pid}`) on a NasTmuxSession, for `revive_socket` (None if the
    exec fails)."""
    if not isinstance(session, NasTmuxSession):
        return
    session.server_pid = None
    try:
        name = shlex.quote(session._session_name)  # pyright: ignore[reportPrivateUsage]
        result = await asyncio.wait_for(
            session.environment.exec(
                command=f"tmux display-message -p -t {name} '#{{pid}}'",
                user=session._user,  # pyright: ignore[reportPrivateUsage]
            ),
            PANE_STATE_TIMEOUT_S,
        )
    except Exception:
        return
    text = (result.stdout or "").strip()
    if result.return_code == 0 and text.isdigit():
        session.server_pid = int(text)


class NasTmuxSession(TmuxSession):
    """Upstream's TmuxSession whose liveness check is the restart point before a turn: upstream's
    loop returns quietly when `is_session_alive()` is False at the top of a turn, so under the
    "restart" policy `on_ended` (`NasTerminus2._restart_before_turn`) first reads tmux's answer
    (`tmux_session_check`: a check with no evidence either way lets the loop go on, the next
    poll or send rechecks) and starts a new terminal only when the session is gone; the loop
    then goes on with the turn (security-r8 SEC-R8-3 policy (b)). Without the hook (the "end"
    policy) it is upstream's check. The harness's other checks use `tmux_session_check`.

    Its captures are bounded (security-r9 SEC-R9-3, both policies): the whole-history capture
    asks tmux for the first pane's own history limit in lines (`history_lines`, read before the
    loop; upstream's `-S -` when unknown) and every capture is cut to PANE_CAPTURE_MAX_BYTES in
    the sandbox (`capture_tail`); byte-identical for the harness's own pane. A result still
    above the cap on the host is cut there too. A cut capture is reported to `on_capture_cut`
    (`pane_capture_truncated` in nas/terminus.jsonl) and that turn falls back to upstream's
    visible-screen output. Upstream's new-content search runs in a worker thread."""

    on_ended: Callable[[], Awaitable[bool]] | None = None
    history_lines: int | None = None
    on_capture_cut: Callable[[dict[str, Any]], None] | None = None
    _capture_cut: bool = False
    # The first server's pid (read before the loop) and the report of a recreated socket
    # (`revive_socket`; soak-r9 SOAK-R9-3).
    server_pid: int | None = None
    on_socket_revived: Callable[[dict[str, Any]], None] | None = None

    @override
    async def is_session_alive(self) -> bool:
        if await super().is_session_alive():
            return True
        hook = self.on_ended
        return hook is not None and await hook()

    @override
    def _tmux_capture_pane(self, capture_entire: bool = False) -> str:
        start = ""
        if capture_entire:
            start = f" -S -{self.history_lines}" if self.history_lines else " -S -"
        name = shlex.quote(self._session_name)
        return f"tmux capture-pane -p{start} -t {name}{capture_tail(PANE_CAPTURE_MAX_BYTES)}"

    @override
    async def capture_pane(self, capture_entire: bool = False) -> str:
        text = await super().capture_pane(capture_entire=capture_entire)
        cap = PANE_CAPTURE_MAX_BYTES
        size = len(text.encode("utf-8", "replace")) if len(text) * 4 >= cap - 4 else 0
        if size >= cap - 4:  # at the cap: the sandbox cut it (or should have)
            if size > cap:  # the host-side backstop
                text = text.encode("utf-8", "replace")[-cap:].decode("utf-8", "ignore")
            if capture_entire:
                self._capture_cut = True
            if self.on_capture_cut is not None:
                self.on_capture_cut({"entire": capture_entire, "bytes": size})
        return text

    @override
    async def _find_new_content(self, current_buffer: str) -> str | None:
        if self._capture_cut:  # a cut capture: upstream's visible-screen path
            self._capture_cut = False
            return None
        previous = self._previous_buffer
        return await asyncio.to_thread(new_pane_content, previous, current_buffer)


def text_tokens_bound(text: Any) -> int:
    """At most this many tokens for a text the harness sends (2 bytes per token, a worst case
    for English text, plus SUMMARY_MESSAGE_TOKENS for the message around it)."""
    data = text if isinstance(text, str) else json.dumps(text, default=str)
    return math.ceil(len(data.encode("utf-8")) / 2) + SUMMARY_MESSAGE_TOKENS


class NasTerminus2Options(Terminus2Options, NasOptions):
    """Terminus-2 options plus the nasbench episode options."""

    nas_direct_llm: bool = Field(
        default=False,
        description="Plumbing tests only: call the provider with host credentials.",
    )


class NasTerminus2(Terminus2):
    options_model = NasTerminus2Options
    MODEL_CONNECTION = None  # credentials come from the episode, never from the host env

    def __init__(self, logs_dir: Path, model_name: str | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("record_terminal_session", False)  # asciinema is not in the image
        super().__init__(logs_dir, model_name, **kwargs)
        self._episode_session: EpisodeSession | None = None
        self._environment: BaseEnvironment | None = None
        self._completion_deferred = False
        self._context_count: ContextCounter | None = None  # `_count_total_tokens`
        self._context_logged = False
        # The fallback's idle rule (when `nas hook` fails): the host's own time of the previous
        # continuation and its streak of quick stops.
        self._host_continued: float | None = None
        self._quick_stops = QuickExitCounter()
        self._turn = 0
        self._calls: list[dict[str, Any]] = []  # LLM attempts not yet in a turn record
        # The current summarization's answers reply, classified (`answers_shape`; soak-r6
        # SOAK-R6-2), for its `summarize` event.
        self._answers_shape: dict[str, Any] | None = None
        # The reply whose commands are running (`_record_inflight_step`), else None.
        self._inflight: dict[str, Any] | None = None
        self._trial_name: str | None = None  # Harbor's trial (the host stall watch's phases)
        # The pre-compaction notice (adaptations.PRECOMPACT_RULE): the check that passed the
        # trigger (its count and trigger), until the next user message carries the notice; the
        # turn that carried it, until the summarization at the next check; notices given; the
        # sandbox clock when the notice turn's commands started (`work_files_modified`).
        self._notice_due: dict[str, Any] | None = None
        self._notice_turn: int | None = None
        self._notices = 0
        self._notice_commands_started: float | None = None
        # A notice-turn reply that did not parse gets one more turn (F2): due at the next check
        # (the parse error's kind and a bound of upstream's parse-error message), then the next
        # user message is the retry turn; used once per cycle.
        self._notice_retry_due: dict[str, Any] | None = None
        self._notice_retry_turn_due = False
        self._notice_retried = False
        # Whether the notice turn's reply parsed (its commands ran), so its observation is
        # carried to the top of the handoff (PCP-1 option (b), `_carry_notice_output`).
        self._notice_reply_parsed = False
        # What the next `summarize` event records about its trigger (None: a context-length
        # error, upstream's reactive path), the summary and questions calls' responses (the
        # answers call's prompt bound) and the summarization calls whose output room was cut.
        self._summary_trigger: dict[str, Any] | None = None
        self._summary_responses: dict[str, LLMResponse] = {}
        # Per call: the output room when the window cut it below the cap, or "input_limit" when
        # the prompt bound passed the model's prompt limit (not sent; RC-2); and the calls whose
        # reply ended at a cut room and was kept (RC-3).
        self._summary_rooms: dict[str, int | str] = {}
        self._summary_cut_kept: list[str] = []
        # An ended terminal (adaptations.TERMINAL_ENDED_POLICY, read once per episode): restarts
        # so far, whether the end was final (logged), whether the next user message carries the
        # restart note, and the keystrokes of the reply that were not sent.
        self._terminal_policy: TerminalEndedPolicy = adaptations.TERMINAL_ENDED_POLICY
        self._terminal_restarts = 0
        self._terminal_gone = False
        self._restart_note_due = False
        self._restart_dropped: list[str] | None = None
        # The first pane's own history limit (`#{history_limit}`, read once before the loop), so
        # a restarted pane gets the same one whether or not the tmux server survived (RC-4).
        self._pane_history_limit: int | None = None
        # The handoff step upstream appends after the turn whose user message (the handoff)
        # carried harness notes: its text and the notes' kinds, until that step is marked
        # (`_apply_handoff_notes`; precompact review RC-7).
        self._handoff_notes: tuple[str, list[str]] | None = None
        # Whether the last look at the pane, after the reply's last send, was a poll that read
        # the shell idle (the terminal was there and that command had finished): the check after
        # the reply's commands is then skipped (precompact review RC-8). A send, a poll that
        # reads busy or fails, and an explicit wait without polls reset it.
        self._pane_seen_idle = False
        # Per summarization call whose room the window cut: the thinking budget the gateway pins
        # for that room on a budget-mode model of the anthropic route (precompact review F8).
        self._summary_budgets: dict[str, int] = {}

    @classmethod
    @override
    def resolve_model_connection_config(
        cls, model_name: str | None, resolve_env: Any, **kwargs: Any
    ) -> ResolvedModelConnection:
        return ResolvedModelConnection()

    @override
    def _get_parser(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        """Upstream's JSON parser plus the raw-control-character auto-fix (`NasJSONParser`)."""
        if self.options.parser_name == "json":
            return NasJSONParser()
        return super()._get_parser()

    @override
    def _get_prompt_template_path(self) -> Path:
        """Upstream's JSON prompt with the duration rules matching our waits (up to 600 s)."""
        if self.options.parser_name == "json":
            return PROMPT_TEMPLATE
        return super()._get_prompt_template_path()

    @classmethod
    @override
    def check_model_credentials(cls, connection: Any, **kwargs: Any) -> None:
        return None

    @property
    def nas_options(self) -> NasTerminus2Options:
        assert isinstance(self.options, NasTerminus2Options)
        return self.options

    @property
    def session(self) -> EpisodeSession:
        if self._episode_session is None:
            raise RuntimeError("setup() has not created the episode")
        return self._episode_session

    @property
    def model_ref(self) -> ModelRef:
        ref = ModelRef.parse(self._model_name)
        if ref.route not in _CLIENTS:
            raise ValueError(f"Terminus-2 supports routes {sorted(_CLIENTS)}, not {ref.route!r}")
        return ref

    def _gateway_llm(self, key: str) -> BaseLLM:
        """LiteLLM pointed at the gateway route, with the episode's LLM-only key (in memory
        only) and the common context cap (`GatewayLiteLLM`: full history on every call, the
        episode's Anthropic cache TTL, a reply tool for models that answer with function
        calls)."""
        options = self.nas_options
        ref = self.model_ref
        if options.collect_rollout_details or options.max_thinking_tokens is not None:
            raise ValueError("collect_rollout_details / max_thinking_tokens are not supported")
        return GatewayLiteLLM(
            cache_ttl=cache_ttl(ref.model, options.nas_cache_ttl),
            reply_mode=reply_mode(ref.model),
            reply_tool_choice=reply_tool_choice(ref.model) or "required",  # used with a tool only
            on_truncation=self._log_truncation,
            on_call=self._record_call,
            on_failed_output=self._log_failed_output,
            model_name=self._model_name,
            api_base=gateway_base_url(options.nas_gateway_url, _CLIENTS[ref.route], ref.route),
            reasoning_effort=options.nas_effort,
            model_info=terminus_model_info(
                ref, options.nas_compact_tokens, options.proactive_summarization_threshold
            ),
            use_responses_api=ref.route == "openai",
            reasoning_context=(
                roster_entry(ref.model).reasoning_context if ref.route == "openai" else None
            ),
            **({} if options.temperature is None else {"temperature": options.temperature}),
            **{**(options.llm_kwargs or {}), "api_key": key},
        )

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        session = EpisodeSession(
            options=self.nas_options,
            model=self.model_ref,
            agent_name=self.name(),
            logs_dir=self.logs_dir,
            logger=self.logger,
        )
        trial_name = (self.session_id or str(self.context_id)).removesuffix("__agent")
        self._trial_name = trial_name
        episode = await session.open(environment, trial_name=trial_name)
        self._episode_session = session
        self._environment = environment
        try:
            if not self.nas_options.nas_direct_llm:
                if episode.llm_key is None:  # never the sandbox's key (hardening key split)
                    raise RuntimeError("the episode has no LLM-only key for Terminus-2")
                self._llm = self._gateway_llm(episode.llm_key)
            await super().setup(environment)
        except BaseException:
            await session.close(environment, "setup_failed")
            raise

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        reason = "error"
        try:
            text = await self.session.write_task(environment, instruction)
            ended = False
            try:
                await asyncio.wait_for(
                    super().run(text, environment, context),
                    timeout=max(1.0, self.session.seconds_left()),
                )
            except (TimeoutError, DeadlineReachedError):
                pass
            except TerminalEndedError:
                ended = True  # the agent ended its own terminal: closed at the deadline
            await self.session.wait_for_deadline()
            reason = "terminal_ended" if ended else "deadline"
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        finally:
            if self._trial_name is not None:
                set_trial_phase(self._trial_name, "agent_close")
            # Each step runs even if a backstop cancellation lands in an earlier one (security-r8
            # SEC-R8-1: a cancellation during the close skipped the client's close and the host
            # records' manifest).
            try:
                await self.session.close(environment, reason)
            finally:
                try:
                    # Before Harbor's download of /logs/agent: one capped pane log in a fresh
                    # root-owned directory (security-r8 SEC-R8-2).
                    await self.session.stage_pane_log(environment)
                finally:
                    try:
                        llm = self._llm
                        if isinstance(llm, GatewayLiteLLM):  # the episode's own client (SOAK-R7-1)
                            await asyncio.shield(llm.aclose())
                    finally:
                        # Upstream has written its trajectories by now (its own `finally`): copy
                        # them to `<trial>/host/` and hash every host-written file, before Harbor
                        # extracts the sandbox's /logs/agent into `<trial>/agent/` (security-r7
                        # SEC-R7-1).
                        self.session.finish_host_records()
                        if self._trial_name is not None:  # Harbor's download and teardown next
                            set_trial_phase(self._trial_name, "harbor_teardown")

    @override
    async def _run_agent_loop(
        self, initial_prompt: str, chat: Chat, original_instruction: str = ""
    ) -> None:
        """Upstream's loop on a `NasChat`, which stores each reply's reasoning state with it
        (`terminus_llm`, module docstring item 5)."""
        nas_chat = chat if isinstance(chat, NasChat) else NasChat.from_chat(chat)
        self._chat = nas_chat
        session = self._session
        hooked = self._terminal_policy == "restart" and session is not None
        if session is not None and type(session) is TmuxSession:
            # Upstream's setup made a plain TmuxSession; the subclass adds the hook of the check
            # before a turn and the bounded captures (same state, same methods otherwise).
            session.__class__ = NasTmuxSession
        if hooked and isinstance(session, NasTmuxSession):
            session.on_ended = self._restart_before_turn
        if session is not None:
            await self._record_pane_history_limit(session)
        if isinstance(session, NasTmuxSession):
            session.history_lines = self._pane_history_limit
            session.on_capture_cut = self._log_capture_cut
            session.on_socket_revived = self._log_socket_revived
            await record_server_pid(session)
        try:
            await super()._run_agent_loop(initial_prompt, nas_chat, original_instruction)
        finally:
            if isinstance(session, NasTmuxSession):
                session.on_ended = None
        # Upstream returns quietly when its check before a turn finds the session gone (the
        # agent's last command ended its terminal): the same rule as a failed send (SEC-R8-3).
        # Under "restart" the hook restarted it unless the end was final (already logged).
        session = self._session
        if (
            session is not None
            and self.session.seconds_left() > 0
            and not await self._terminal_alive(session)
        ):
            if not self._terminal_gone:
                self._terminal_gone = True
                if self._terminal_policy == "end":
                    self._log_terminal_ended("turn_start", None)
                else:  # a session the hook could not be put on (not a TmuxSession)
                    self._log_terminal_ended(
                        "turn_start", None, action="end", reason="no_restart_hook"
                    )
            raise TerminalEndedError("the terminal session ended before a turn", "turn_start")

    @override
    async def _query_llm(  # pyright: ignore[reportIncompatibleVariableOverride]
        self,
        chat: Chat,
        prompt: str,
        original_instruction: str = "",
        session: TmuxSession | None = None,
    ) -> LLMResponse:
        """Upstream's query; a reply cut at the output cap that upstream stored in the history
        (it then asks again) keeps its reasoning state, so the state chain has no gap."""
        self._repair_last_reply(chat)
        return await super()._query_llm(chat, prompt, original_instruction, session)

    def _repair_last_reply(self, chat: Chat) -> None:
        """The cut reply upstream just stored itself: its reasoning state goes with it, and an
        empty one is marked (`mark_empty_reply`), as for every other reply."""
        last = chat.messages[-1] if chat.messages else None
        if not isinstance(last, dict) or last.get("role") != "assistant":
            return
        llm = self._llm
        if isinstance(llm, GatewayLiteLLM) and llm.truncated_state is not None:
            content, state = llm.truncated_state
            llm.truncated_state = None
            if last.get("content") == content and not any(k in last for k in STATE_KEYS):
                last.update(state)
        mark_empty_reply(last)

    @override
    async def _handle_llm_interaction(
        self,
        chat: Chat,
        prompt: str,
        original_instruction: str = "",
        session: TmuxSession | None = None,
    ) -> tuple[list[Command], bool, str, str, str, LLMResponse]:
        failures = 0
        self._turn += 1
        self._inflight = None
        self._apply_handoff_notes()
        notes = self._take_notes()
        if notes:
            prompt = self._with_notes(prompt, notes)
        outcome = "cancelled"
        try:
            while True:
                if self.session.seconds_left() <= 0:
                    outcome = "deadline"
                    raise DeadlineReachedError
                attempt_started = time.time()
                # Written before the attempt, so a host stall or a host that dies mid-call still
                # leaves a trace in the host log (soak-r7 SOAK-R7-2).
                self._log_event(
                    {
                        "event": "llm_call_started",
                        "turn": self._turn,
                        "attempt": failures + 1,
                        "started": round(attempt_started, 3),
                    }
                )
                try:
                    result = await super()._handle_llm_interaction(
                        chat, prompt, original_instruction, session
                    )
                    self._observe_usage(chat, result[-1])
                    break
                except Exception as exc:  # provider outage etc.: back off, never end the episode
                    failures += 1
                    delay = LLM_ERROR_BACKOFF_S
                    # `started`: when this attempt (up to 3 tenacity tries) began, so the void
                    # rule's span of the failed turn is exact (fairness-r2 FR2-1).
                    self._log_event(
                        {
                            "event": "llm_error",
                            "failures": failures,
                            "error": repr(exc),
                            "started": round(attempt_started, 3),
                            "backoff_s": delay,
                        }
                    )
                    if self.session.seconds_left() - delay <= 0:
                        outcome = "deadline"
                        raise DeadlineReachedError from exc
                    await asyncio.sleep(delay)
            outcome = "ok"
        finally:
            if outcome != "ok":
                self._log_turn(outcome, None)
        _, complete, feedback, analysis, plan, response = result
        # Upstream caps each wait at 60 s; re-read the requested durations and cap them at 600 s.
        parsed = self._parser.parse_response(response.content)
        commands = [
            Command(keystrokes=c.keystrokes, duration_sec=min(c.duration, MAX_COMMAND_WAIT_S))
            for c in parsed.commands
        ]
        # "Commands array can be empty if you want to wait without taking action": an empty
        # array is one empty command of EMPTY_REPLY_WAIT_S (it returns early once a running
        # command finishes, like any empty command). A task_complete reply instead gets the
        # continuation text with the shared idle backoff.
        empty_wait = not parsed.error and not commands and not complete
        if empty_wait:
            commands = [Command(keystrokes="", duration_sec=EMPTY_REPLY_WAIT_S)]
        self._log_turn(outcome, response.content, parsed, empty_wait=empty_wait)
        if self._notice_turn == self._turn:
            # What the model did with its notice turn (the checker counts the turns with no
            # commands on each cycle's last attempt; reporting only).
            kind = parse_error_kind(response.content or "", parsed.error) if parsed.error else None
            self._log_event(
                {
                    "event": "precompact_notice_turn",
                    "turn": self._turn,
                    "attempt": 2 if self._notice_retried else 1,
                    "commands": [
                        c.keystrokes[:DROPPED_KEY_CHARS] for c in parsed.commands[:DROPPED_KEYS_MAX]
                    ],
                    "n_commands": len(parsed.commands),
                    "task_complete": bool(complete),
                    "parse_error": kind,
                    "empty_wait": empty_wait,
                }
            )
            self._notice_reply_parsed = not parsed.error
            if parsed.error and not self._notice_retried:
                # Upstream asks again with its parse-error message; the check before that call
                # gives the notice turn once more if the room allows (F2,
                # `_check_proactive_summarization`).
                retry_prompt = (
                    f"Previous response had parsing errors:\n{feedback}\n\nPlease fix these "
                    f"issues and provide a proper {self._get_error_response_type()}."
                )
                self._notice_retry_due = {
                    "parse_error": kind,
                    "prompt_tokens": text_tokens_bound(retry_prompt),
                }
        if complete and self.session.seconds_left() > MIN_SEGMENT_S:
            complete = False
            self._completion_deferred = True
        self._inflight = {
            "timestamp": datetime.now(UTC).isoformat(),
            "response": response,
            "analysis": analysis,
            "plan": plan,
            "commands": commands,
            "complete": complete,
            "turn": self._turn,
        }
        return commands, complete, feedback, analysis, plan, response

    @override
    @override
    def _count_total_tokens(self, chat: Chat) -> int:
        """The history in provider prompt tokens (`ContextCounter`; fairness-r1 F1), the unit of
        the compaction trigger, instead of LiteLLM's generic count."""
        return self._context_counter().total(chat.messages)

    def _context_counter(self) -> ContextCounter:
        if self._context_count is None:
            from litellm.utils import token_counter

            model = self._model_name

            def count(messages: list[dict[str, Any]]) -> int:
                return int(token_counter(model=model, messages=messages))

            # A provider that discards the resent reasoning (fairness-r7 FR7-1), or keeps only
            # thought signatures, does not count it: the anchor leaves it out. One reading per
            # cell (`adaptations.state_retention`; fairness-r8 FR8-3: the openai route's API
            # default drops it for gpt-5.3-codex and older).
            retention = cell_state_retention(self.model_ref)
            dropped = retention in ("dropped", "signature")
            resend = bool(getattr(self._llm, "send_state", False)) and not dropped
            self._context_count = ContextCounter(count, resend, compact_unit_text(retention))
        return self._context_count

    def _observe_usage(self, chat: Chat, response: LLMResponse) -> None:
        """Anchor the context count on the provider's usage of a main-loop call."""
        usage = response.usage
        if usage is None:
            return
        last = self._calls[-1] if self._calls else {}
        reasoning = last.get("reasoning_tokens") if last.get("outcome") != "error" else None
        counter = self._context_counter()
        counter.observe(
            chat.messages,
            int(usage.prompt_tokens or 0),
            int(usage.completion_tokens or 0),
            int(reasoning) if isinstance(reasoning, int | float) else None,
        )
        if not self._context_logged and counter.ratio is not None:
            self._context_logged = True
            self._log_event({"event": "context_count", **counter.describe()})

    @override
    async def _check_proactive_summarization(
        self, chat: Chat, original_instruction: str, session: TmuxSession
    ) -> tuple[str, list[SubagentTrajectoryRef] | None] | None:
        """Upstream's check before each turn, with the pre-compaction notice (adaptations.
        PRECOMPACT_RULE): the first time the count passes the trigger in a compaction cycle the
        harness does not summarize; the next user message starts with the notice (`_take_notes`)
        and the model takes one more normal turn. The check after that notice turn summarizes
        whatever the count (upstream's three calls, unchanged; errors are logged and the loop
        goes on, as upstream's check does), and every summarization starts a new cycle.

        A notice-turn reply that did not parse gets exactly one more turn (F2): the next user
        message is the notice again, then upstream's parse-error message, when the summary call
        after it still has a full output cap (`_notice_retry_fits`); else the summarization runs
        now (logged `skipped` "room"). A second reply that does not parse counts as the turn.

        The notice turn's own observation (its commands' output, cut to
        TERMINUS_OBSERVATION_BYTES, with upstream's warnings or the continuation text), which
        upstream's summarization would drop, goes at the top of the handoff (PCP-1 option (b),
        `_carry_notice_output`)."""
        retry, self._notice_retry_due = self._notice_retry_due, None
        if retry is not None and self._notice_turn is not None:
            event: dict[str, Any] = {
                "event": "precompact_notice_retry",
                "after_turn": self._turn,
                "parse_error": retry["parse_error"],
            }
            if self._notice_retry_fits(chat, int(retry["prompt_tokens"])):
                self._notice_retried = True
                self._notice_turn = None
                self._notice_retry_turn_due = True
                self._log_event(event)
                return None  # before the threshold: no new notice, no new cycle
            self._log_event(event | {"skipped": "room"})
        if self._notice_turn is not None:
            trigger: dict[str, Any] = {"trigger": "notice", "notice_turn": self._notice_turn}
            if self._notice_retried:
                trigger["notice_retried"] = True
            if self._notice_commands_started is not None:
                trigger["work_files_modified"] = await self._work_files_since(
                    self._notice_commands_started
                )
            output = self._notice_output() if self._notice_reply_parsed else None
            if output is not None:
                trigger["notice_output_bytes"] = len(output.encode("utf-8"))
            self._summary_trigger = trigger
            try:
                handoff, refs = await self._summarize(chat, original_instruction, session)
            except Exception as e:
                self.logger.error(f"Error in proactively summarizing: {e}")
                return None
            if output is not None and refs is not None:
                handoff = self._carry_notice_output(handoff, output)
            return handoff, refs
        context_limit = self._llm.get_model_context_limit()
        current_tokens = self._count_total_tokens(chat)
        threshold = self.options.proactive_summarization_threshold
        if context_limit - current_tokens < threshold:
            self._notice_due = {
                "context_tokens": current_tokens,
                "compact_at": context_limit - threshold,
            }
        return None

    def _take_notes(self) -> list[str]:
        """The harness notes the next user message starts with: the restart note after the
        harness restarted an ended terminal, then the pre-compaction notice when the last check
        passed the trigger (this turn is then the notice turn, logged `precompact_notice` with
        the count that passed the trigger), or the notice again on the retry turn after a notice
        turn whose reply did not parse (F2; not a new notice: upstream's parse-error message
        follows it)."""
        notes: list[str] = []
        if self._restart_note_due:
            self._restart_note_due = False
            notes.append(TERMINAL_RESTART_NOTE)
        if self._notice_retry_turn_due:
            self._notice_retry_turn_due = False
            self._notice_turn = self._turn
            self._notice_commands_started = None
            notes.append(PRECOMPACT_NOTICE)
        due, self._notice_due = self._notice_due, None
        if due is not None:
            self._notice_turn = self._turn
            self._notices += 1
            self._notice_commands_started = None
            event = {"event": "precompact_notice", "turn": self._turn, "notice": self._notices}
            self._log_event(event | due)
            notes.append(PRECOMPACT_NOTICE)
        return notes

    def _with_notes(self, prompt: str, notes: list[str]) -> str:
        """`prompt` with `notes` at its top, each its own paragraph: where upstream puts its own
        harness notes ("Previous response had warnings: ..." leads the observation). The
        trajectory shows them: the step whose observation (or user message) was `prompt` gets
        the same text, or the handoff step upstream adds after this turn's call (marked when it
        exists, `_apply_handoff_notes`; the last step then gets only the commands a restart
        dropped from its reply, RC-7)."""
        text = "\n\n".join([*notes, prompt])
        kinds = [
            "precompact_notice" if n == PRECOMPACT_NOTICE else "terminal_restart" for n in notes
        ]
        extra: dict[str, Any] = {"nas_notes": kinds}
        dropped, self._restart_dropped = self._restart_dropped, None
        if dropped:
            extra["commands_not_sent"] = dropped
        step = self._trajectory_steps[-1] if self._trajectory_steps else None
        if self._pending_handoff_prompt == prompt:
            # A summarization replaced this turn's observation: upstream's handoff step, added
            # after this turn's call, shows the notes; the reply whose commands a restart dropped
            # (the last step) is marked with those only (RC-7).
            self._pending_handoff_prompt = text
            self._handoff_notes = (text, kinds)
            if step is not None and dropped:
                step.extra = {**(step.extra or {}), "commands_not_sent": dropped}
            return text
        if step is not None:
            results = step.observation.results if step.observation is not None else []
            for result in results:
                if result.content == prompt:
                    result.content = text
                    step.extra = {**(step.extra or {}), **extra}
                    return text
            if step.source == "user" and step.message == prompt:
                step.message = text
                step.extra = {**(step.extra or {}), **extra}
                return text
        self._trajectory_steps.append(  # not expected: the notes as a step of their own
            Step(
                step_id=len(self._trajectory_steps) + 1,
                timestamp=datetime.now(UTC).isoformat(),
                source="system",
                message="\n\n".join(notes),
                extra=extra,
            )
        )
        return text

    def _apply_handoff_notes(self) -> None:
        """Mark upstream's handoff step (the user step with the handoff text, appended after the
        call of the turn it led) with the harness notes it carries (`extra.nas_notes`; RC-7).
        Run before each turn and before each trajectory dump."""
        pending = self._handoff_notes
        if pending is None:
            return
        text, kinds = pending
        for step in reversed(self._trajectory_steps):
            if step.source == "user" and step.message == text:
                step.extra = {**(step.extra or {}), "nas_notes": kinds}
                self._handoff_notes = None
                return

    @override
    def _dump_trajectory_with_continuation_index(self, continuation_index: int) -> None:
        """Upstream's dump, with a pending handoff step marked first (`_apply_handoff_notes`)."""
        self._apply_handoff_notes()
        super()._dump_trajectory_with_continuation_index(continuation_index)

    def _notice_retry_fits(self, chat: Chat, prompt_tokens: int) -> bool:
        """Whether a notice-turn retry keeps the summary call after it whole (F2): the counted
        context (the notice turn's call and its unparsed reply, anchored on the provider's
        usage) + upstream's parse-error message (`prompt_tokens`, at 2 bytes per token) + the
        harness notes + one output cap for the retry reply + the summary prompt
        (SUMMARY_FREE_TOKENS) + one output cap for the summary fit in the window, and the
        summary call's prompt in the model's prompt limit. So no compact_at moves for the retry
        (adaptations.PRECOMPACT_RULE); True when the roster has no window for the model."""
        window = self._window()
        if window is None:
            return True
        cap = self._llm.get_model_output_limit() or 0
        prompt = (
            self._count_total_tokens(chat)
            + prompt_tokens
            + HARNESS_NOTE_TOKENS
            + cap
            + SUMMARY_FREE_TOKENS
        )
        limit = self._input_limit()
        return prompt + cap <= window and (limit is None or prompt <= limit)

    def _notice_output(self) -> str | None:
        """The notice turn's observation as upstream would send it next (the last trajectory
        step's: upstream records the turn's step, with that observation, before the check that
        summarizes), or None if that step is not there."""
        steps = self._trajectory_steps
        step = steps[-1] if steps else None
        if step is None or step.source != "agent" or step.observation is None:
            return None
        for result in step.observation.results:
            if isinstance(result.content, str) and result.content:
                return result.content
        return None

    def _carry_notice_output(self, handoff: str, output: str) -> str:
        """Upstream's handoff with the notice turn's observation at its top (PCP-1 option (b),
        2026-11-16; adaptations.PRECOMPACT_OUTPUT_LABEL): upstream's summarization drops the
        pending observation, so without this the model never saw whether the commands it ran
        to save its work succeeded (soak-r4 SOAK-R4-3). After the summarization the history is
        small, so the window rule needs no room for it."""
        return f"{PRECOMPACT_OUTPUT_LABEL}\n{output}\n\n{handoff}"

    async def _sandbox_clock(self) -> float | None:
        """The sandbox's time (unix seconds; None if the exec fails)."""
        environment = self._environment or getattr(self._session, "environment", None)
        if environment is None:
            return None
        try:
            result = await asyncio.wait_for(environment.exec("date +%s.%N"), PANE_STATE_TIMEOUT_S)
            return float((result.stdout or "").strip()) if result.return_code == 0 else None
        except Exception:
            return None

    async def _work_files_since(self, since: float) -> dict[str, Any] | None:
        """Files under WORK_DIR (not .git, not the harness's own .nas; precompact-pilot PCP-4)
        modified since `since` by the sandbox's clock: what the notice turn wrote, and whatever
        the agent's own background processes wrote meanwhile (reporting only; None if the exec
        fails)."""
        environment = self._environment or getattr(self._session, "environment", None)
        if environment is None:
            return None
        work = shlex.quote(WORK_DIR)
        pruned = " -o ".join(f"-path {shlex.quote(f'{WORK_DIR}/{d}')}" for d in WORK_DIRS_PRUNED)
        command = (
            f"find {work} -xdev \\( {pruned} \\) -prune -o -type f "
            f"-newermt @{since:.3f} -print 2> /dev/null | head -n {WORK_FILES_COUNT_MAX}"
        )
        try:
            result = await asyncio.wait_for(environment.exec(command), PANE_STATE_TIMEOUT_S)
        except Exception:
            return None
        files = [line for line in (result.stdout or "").splitlines() if line]
        return {"count": len(files), "files": files[:WORK_FILES_KEPT]}

    async def _summarize(
        self, chat: Chat, original_instruction: str, session: TmuxSession
    ) -> tuple[str, list[SubagentTrajectoryRef] | None]:
        """Every summarization (proactive or after a context-length error), for the per-episode
        compaction count, with its outcome ("ok"; "error" and the error when it raised:
        upstream then falls back to a short summary or none; "cancelled" when the deadline cut
        it; soak-r3 SOAK-R3-2). Its calls go
        out in text mode for `respond`-tool models (`GatewayLiteLLM.summarizing`; fairness-r3
        FR3-7): the summary prompts ask for prose, which the forced `respond(analysis, plan,
        commands, task_complete)` schema would turn into Terminus JSON."""
        if self._terminal_policy == "restart" and self.session.seconds_left() > 0:
            # The questions step shows the terminal's screen: a terminal that ended since the
            # last check (a background kill during the notice turn's last wait or the LLM call)
            # is restarted first, so it is the new terminal's screen, not an empty capture, and
            # the handoff carries the restart note (precompact-pilot PCP-7).
            check = await self._session_check(session)
            if check.alive is False:
                await self._terminal_ended(session, "summarize", check.error)
        tokens = self._count_total_tokens(chat)
        before = len(self._calls)
        # After the pre-compaction notice turn (`_check_proactive_summarization`), else upstream's
        # reactive path after a context-length error, which gets no notice.
        trigger, self._summary_trigger = self._summary_trigger, None
        if trigger is None:
            trigger = {"trigger": "context_length_error", "in_notice_turn": self._notice_turn}
        self._summary_responses = {}
        self._summary_rooms = {}
        self._summary_cut_kept = []
        self._summary_budgets = {}
        llm = self._llm
        if isinstance(llm, GatewayLiteLLM):
            llm.summarizing = True
        outcome, error = "error", None
        self._answers_shape = None
        try:
            result = await super()._summarize(chat, original_instruction, session)
            outcome = "ok"
            return result
        except asyncio.CancelledError:
            outcome = "cancelled"  # the deadline, not a failed summarization (harden-r3 pilot)
            raise
        except Exception as exc:
            error = repr(exc)[:500]
            raise
        finally:
            if isinstance(llm, GatewayLiteLLM):
                llm.summarizing = False
                llm.output_room = None
            # One notice per compaction cycle: every summarization, failed or reactive, starts a
            # new cycle (adaptations.PRECOMPACT_RULE), with its one retry (F2).
            self._notice_due = None
            self._notice_turn = None
            self._notice_commands_started = None
            self._notice_retry_due = None
            self._notice_retry_turn_due = False
            self._notice_retried = False
            self._notice_reply_parsed = False
            # The summarization's own calls are not turns of the task conversation.
            calls = self._calls[before:]
            del self._calls[before:]
            event: dict[str, Any] = {
                "event": "summarize",
                "prompt_tokens": tokens,
                "outcome": outcome,
                "calls": calls,
                **trigger,
            }
            if self._summary_rooms:  # calls whose output room the window cut below the cap
                event["output_room"] = dict(self._summary_rooms)
            if self._summary_cut_kept:  # replies cut at that room, kept (RC-3)
                event["cut_kept"] = list(self._summary_cut_kept)
            if self._summary_budgets:  # the thinking budget pinned at a cut room (F8)
                event["output_room_thinking_budget"] = dict(self._summary_budgets)
            if self._answers_shape is not None:
                event |= self._answers_shape
            if error is not None:
                event["error"] = error
            self._log_event(event)

    @override
    async def _run_subagent(
        self,
        prompt: str,
        message_history: list[dict[str, Any]],
        steps: list[Step],
        session_id: str,
        agent_name: str,
        filename_suffix: str,
        summary_text: str,
        subagent_name_for_logging: str = "subagent",
    ) -> tuple[LLMResponse, SubagentTrajectoryRef]:
        """Upstream's subagent call, unchanged; the answers step's reply is classified for the
        `summarize` event (`answers_shape`; soak-r6 SOAK-R6-2): upstream puts it into the handoff
        verbatim and never runs any command in it, so a reply that is Terminus JSON with a plan
        to look the answers up leaves the questions unanswered. Reporting only.

        Each call asks for at most min(the output cap, window - a bound of its prompt) tokens
        (adaptations.PRECOMPACT_RULE; `_summary_room`), so no summarization call can exceed the
        window: the answers call's prompt adds the model's own summary and questions, each up to
        the cap. A prompt that leaves no room is not sent (a context-length error), nor is one
        whose bound passes the model's documented prompt limit (roster `max_input`, e.g. 272K
        for the 400K GPT-5.x models: the provider would refuse it; RC-2; recorded
        "input_limit"), nor one whose room is under SUMMARY_MIN_ROOM_TOKENS (or the cap, if
        smaller): the gateway's thinking budget on the budget-mode Claude 4.x models would take
        all of it or push max_tokens past it (precompact review F8). A reply cut at a room the
        window cut below the cap is kept as it is (the summary or the answers so far; RC-3), not
        a failed summarization."""
        llm = self._llm
        bound = self._summary_prompt_bound(prompt, message_history, filename_suffix)
        window, limit = self._window(), self._input_limit()
        cut = False
        if isinstance(llm, GatewayLiteLLM):
            if limit is not None and bound > limit:
                self._summary_rooms[filename_suffix] = "input_limit"
                raise ContextLengthExceededError(
                    f"the {filename_suffix} call's prompt bound ({bound:,} tokens) passes the "
                    f"model's prompt limit ({limit:,})"
                )
            room = None if window is None else window - bound
            cap = llm.get_model_output_limit()
            floor = SUMMARY_MIN_ROOM_TOKENS if cap is None else min(cap, SUMMARY_MIN_ROOM_TOKENS)
            if room is not None and room < floor:
                self._summary_rooms[filename_suffix] = room
                raise ContextLengthExceededError(
                    f"the {filename_suffix} call's prompt leaves {max(room, 0):,} tokens of output "
                    f"room in the window (under {floor:,})"
                )
            if room is not None and (cap is None or room < cap):
                self._summary_rooms[filename_suffix] = room
                llm.output_room = room
                cut = True
                budget = self._pinned_budget(room)
                if budget is not None:
                    self._summary_budgets[filename_suffix] = budget
        before = len(self._calls)
        try:
            response, ref = await super()._run_subagent(
                prompt,
                message_history,
                steps,
                session_id,
                agent_name,
                filename_suffix,
                summary_text,
                subagent_name_for_logging,
            )
        finally:
            if isinstance(llm, GatewayLiteLLM):
                llm.output_room = None
        if cut and any(c.get("cut_kept") for c in self._calls[before:]):
            self._summary_cut_kept.append(filename_suffix)
        self._summary_responses[filename_suffix] = response
        if filename_suffix == "answers":
            self._answers_shape = answers_shape(response.content or "")
        return response, ref

    def _pinned_budget(self, room: int) -> int | None:
        """The thinking budget the gateway pins on a call of `room` max_tokens for a budget-mode
        model on the anthropic route (`gateway.policy._anthropic_budget`: the level's budget,
        lowered to room - 1, at least MIN_BUDGET_TOKENS, when it does not fit); None for every
        other model (precompact review F8: recorded, `output_room_thinking_budget`)."""
        ref = self.model_ref
        try:
            entry = roster_entry(ref.model)
        except (KeyError, ValueError):
            return None
        if ref.route != "anthropic" or entry.effort != "budget":
            return None
        budget = entry.thinking_budget(self.nas_options.nas_effort)
        return budget if budget < room else max(MIN_BUDGET_TOKENS, room - 1)

    def _window(self) -> int | None:
        """The model's context window (roster; None: not in the roster, no room rule)."""
        try:
            return roster_entry(self.model_ref.model).context
        except (KeyError, ValueError):
            return None

    def _input_limit(self) -> int | None:
        """The model's documented prompt limit (roster `max_input`, else its window; None: not
        in the roster). RC-2: 272K for gpt-5, 5.1, 5.2, 5.3-codex and 5.4-mini (400K window)."""
        try:
            return roster_entry(self.model_ref.model).input_limit
        except (KeyError, ValueError):
            return None

    def _summary_prompt_bound(
        self, prompt: str, history: Sequence[dict[str, Any]], suffix: str
    ) -> int:
        """A bound of a summarization call's prompt in provider tokens. The answers call
        (upstream: the history, the summary prompt and the summary's text, then the questions)
        is bounded by the summary call's reported prompt tokens, the summary's text (the smaller
        of its output tokens and `text_tokens_bound` of its content: upstream resends the text
        only, never the reasoning, which output tokens include; fairness-r9 FR9-5) plus
        SUMMARY_MESSAGE_TOKENS, and its own prompt; every other call by the provider-anchored
        history count (`ContextCounter.upper_bound`) plus its prompt; texts at
        `text_tokens_bound`."""
        summary = self._summary_responses.get("summary")
        usage = summary.usage if summary is not None else None
        if (
            suffix == "answers"
            and summary is not None
            and usage is not None
            and usage.prompt_tokens
        ):
            text = text_tokens_bound(summary.content)
            output = int(usage.completion_tokens) if usage.completion_tokens else text
            used = int(usage.prompt_tokens) + min(output, text)
            used += SUMMARY_MESSAGE_TOKENS  # the summary as an assistant message
        else:
            used = self._context_counter().upper_bound(list(history)) if history else 0
        return used + text_tokens_bound(prompt)

    def _summary_room(
        self, prompt: str, history: Sequence[dict[str, Any]], suffix: str
    ) -> int | None:
        """The window minus `_summary_prompt_bound` (None: no window known)."""
        window = self._window()
        if window is None:
            return None
        return window - self._summary_prompt_bound(prompt, history, suffix)

    @override
    def _limit_output_length(self, output: str, max_bytes: int = TERMINUS_OBSERVATION_BYTES) -> str:
        """Upstream's cut at TERMINUS_OBSERVATION_BYTES for every call site (module docstring;
        fairness-r3 FR3-3), made idempotent: `limit_output` keeps OBSERVATION_MARKER_RESERVE
        bytes for the marker, so the result is at most `max_bytes` and upstream's second call on
        the same text (its loop cuts the observation `_execute_commands` already cut) changes
        nothing. Upstream's cut kept 15,000 + the marker + 15,000 bytes, which the second call
        cut again: it removed the first marker and wrote '70 interior bytes omitted' where
        kilobytes were (soak-r6 SOAK-R6-1). Each cut is logged (`observation_cut`)."""
        limited, omitted = cut_output(output, max_bytes)
        if omitted and self._episode_session is not None:
            raw = len(output.encode("utf-8"))
            kept = len(limited.encode("utf-8"))  # with the marker
            event = {"raw_bytes": raw, "kept_bytes": kept, "omitted_bytes": omitted}
            self._log_event({"event": "observation_cut", **event})
        return limited

    @override
    async def _execute_commands(
        self, commands: list[Command], session: TmuxSession
    ) -> tuple[bool, str]:
        try:
            result = await self._run_commands(commands, session)
        except asyncio.CancelledError:
            # The deadline (run()'s wait_for) cancelled the loop while this reply's commands
            # ran: upstream writes a step only after its commands return, so record it here,
            # before upstream's final trajectory dump.
            await self._record_inflight_step(session)
            raise
        except TerminalEndedError:
            await self._record_inflight_step(session, TERMINAL_ENDED_MARKER, "terminal_ended")
            raise
        self._inflight = None  # upstream records this step itself
        return result

    async def _record_inflight_step(
        self,
        session: TmuxSession,
        marker: str = DEADLINE_MARKER,
        flag: str = "deadline_reached",
    ) -> None:
        """Add the reply whose commands were still running at the deadline (or whose keystrokes
        could not be sent because the terminal had ended: `flag` "terminal_ended") to the
        trajectory: its message, reasoning, commands (as upstream's tool calls) and the pane
        output so far, marked `flag`. Logged to nas/terminus.jsonl too."""
        inflight, self._inflight = self._inflight, None
        if inflight is None:
            return
        try:
            output = await asyncio.wait_for(
                session.get_incremental_output(), OUTPUT_AT_DEADLINE_TIMEOUT_S
            )
        except Exception as exc:  # the sandbox may already be going away
            output = f"(pane output unavailable: {type(exc).__name__})"
        observation = f"{marker}\n{self._limit_output_length(output)}"
        response: LLMResponse = inflight["response"]
        commands: list[Command] = inflight["commands"]
        episode = len(self._trajectory_steps)
        calls = [
            ToolCall(
                tool_call_id=f"call_deadline_{episode}_{i + 1}",
                function_name="bash_command",
                arguments={"keystrokes": c.keystrokes, "duration": c.duration_sec},
            )
            for i, c in enumerate(commands)
        ]
        message = "\n".join(
            part
            for part in (
                f"Analysis: {inflight['analysis']}" if inflight["analysis"] else "",
                f"Plan: {inflight['plan']}" if inflight["plan"] else "",
            )
            if part
        )
        usage = response.usage
        try:
            self._trajectory_steps.append(
                Step(
                    step_id=len(self._trajectory_steps) + 1,
                    timestamp=inflight["timestamp"],
                    source="agent",
                    model_name=response.model_name or self._model_name,
                    message=message,
                    reasoning_content=response.reasoning_content,
                    tool_calls=calls or None,
                    observation=Observation(results=[ObservationResult(content=observation)]),
                    metrics=Metrics(
                        prompt_tokens=usage.prompt_tokens if usage else None,
                        completion_tokens=usage.completion_tokens if usage else None,
                        cached_tokens=(usage.cache_tokens or None) if usage else None,
                        cost_usd=(usage.cost_usd or None) if usage else None,
                    ),
                    extra={flag: True, "nas_turn": inflight["turn"]},
                )
            )
        except Exception as exc:  # never let the record break the close
            self.logger.warning("could not record the in-flight step: %s", exc)
            return
        event = "deadline_inflight" if flag == "deadline_reached" else f"{flag}_inflight"
        self._log_event({"event": event, "turn": inflight["turn"], "commands": len(commands)})

    async def _run_commands(
        self, commands: list[Command], session: TmuxSession
    ) -> tuple[bool, str]:
        if self._notice_turn == self._turn and self._notice_commands_started is None:
            self._notice_commands_started = await self._sandbox_clock()
        progress = _ReplyProgress()
        self._pane_seen_idle = False
        spurious = 0
        while True:
            try:
                await self._run_reply(commands, session, progress)
                break
            except TerminalEndedError as ended:
                # The agent ended its own terminal: restarted (the rest of the reply is dropped
                # and the next user message carries the restart note), else the loop ends
                # (SEC-R8-3); or the session was there after all (RC-1: logged
                # `terminal_check_spurious`), and the reply goes on where it was.
                outcome = await self._terminal_ended(
                    session, ended.where, ended.error, commands, progress.sent
                )
                if outcome == "ended":
                    raise
                if outcome == "restarted":
                    break
                spurious += 1
                if spurious >= SPURIOUS_CHECKS_PER_REPLY:
                    break  # contradictory answers: the turn ends here; the next one rechecks
        output = await session.get_incremental_output()
        if self._completion_deferred:
            self._completion_deferred = False
            output = f"{await self._continuation_text()}\n\n{output}"
        # One cut, after the continuation (which sits in the kept first half): the loop's own
        # cut of this observation then changes nothing (soak-r6 SOAK-R6-1).
        return False, self._limit_output_length(output)

    async def _run_reply(
        self, commands: list[Command], session: TmuxSession, progress: _ReplyProgress
    ) -> None:
        """The reply's commands from `progress.sent` on (a resumed reply first finishes the wait
        a spurious terminal check interrupted); under "restart", then the check after its last
        command, unless the last look at the pane was a poll that read the shell idle (the
        terminal was there after that command finished; RC-8): it runs for a last command that
        waits 1 s or less (no poll follows), a wait that ran out while the pane was busy, and an
        explicit wait without polls."""
        if progress.wait_until is not None:
            remaining, progress.wait_until = progress.wait_until - time.monotonic(), None
            if remaining > 0:
                await self._wait_until_idle(session, remaining)
        while progress.sent < len(commands):
            command = commands[progress.sent]
            if sends_signal(command.keystrokes):
                await self._flush_pane_input(session)
            if command.keystrokes:
                self._pane_seen_idle = False
                await self._send_keys(session, command.keystrokes)
                progress.started(command.duration_sec)
                await self._wait_until_idle(session, command.duration_sec)
            elif await self._pane_idle(session):
                # An explicit wait with nothing running (e.g. while GPU jobs train) waits the
                # full duration; returning early would turn it into an LLM call every few
                # seconds.
                progress.started(None)
                await asyncio.sleep(command.duration_sec)
                self._pane_seen_idle = False  # nothing watched the pane during the wait
            else:  # waiting again for a command that has not finished
                progress.started(command.duration_sec)
                await self._wait_until_idle(session, command.duration_sec)
            progress.wait_until = None
        # Under "restart", a terminal the reply's last command ended (no later send or pane poll
        # saw it) is restarted now, so this turn's observation is the new terminal's; tmux's
        # answer goes in the `terminal_ended` event (precompact review F5).
        if self._terminal_policy == "restart" and not self._pane_seen_idle:
            check = await self._session_check(session)
            if check.alive is False:
                raise TerminalEndedError(
                    "the terminal session ended", "after_commands", check.error
                )

    async def _send_keys(self, session: TmuxSession, keystrokes: str) -> None:
        """Upstream's send; a failure while the agent's tmux session is gone is the agent's own
        ended terminal (`TerminalEndedError`; security-r8 SEC-R8-3, handled by `_run_commands`),
        any other failure propagates as before (an infra error: the sandbox or tmux broke; under
        "restart" also a check with no evidence either way, RC-1)."""
        try:
            await session.send_keys(keystrokes, block=False, min_timeout_sec=0.0)
        except RuntimeError as exc:
            if await self._terminal_alive(session):
                raise
            error = f"{type(exc).__name__}: {exc}"[:300]
            raise TerminalEndedError("the terminal session ended", "send_keys", error) from exc

    async def _session_check(self, session: TmuxSession) -> SessionCheck:
        """`tmux_session_check`, repeated once after SESSION_RECHECK_S when it gives no evidence
        either way (a check that decides a restart; RC-1: a transient `su: cannot fork`, or
        "server exited unexpectedly" while a killed server shuts down)."""
        check = await tmux_session_check(session)
        if check.alive is None:
            await asyncio.sleep(SESSION_RECHECK_S)
            check = await tmux_session_check(session)
        return check

    async def _session_state(self, session: TmuxSession) -> bool | None:
        """The agent's session: True (it exists), False (tmux says it is gone), None (no
        evidence either way, after one recheck): `_session_check`."""
        return (await self._session_check(session)).alive

    async def _terminal_alive(self, session: TmuxSession) -> bool:
        """Whether the agent's tmux session may still exist. Under "restart" only tmux's own
        answer that it is gone is False (`_session_state`; RC-1). Under "end" (policy (a) bit
        for bit) upstream's check: any failing `has-session` is False, an exec that raises or
        does not answer is True."""
        if self._terminal_policy == "restart":
            return await self._session_state(session) is not False
        try:
            return bool(await asyncio.wait_for(tmux_session_alive(session), PANE_STATE_TIMEOUT_S))
        except Exception:
            return True

    def _log_terminal_ended(self, where: str, error: str | None, **extra: Any) -> None:
        """One `terminal_ended` event in nas/terminus.jsonl (the checker flags it per episode);
        under the "restart" policy with its `action` ("restart", or "end" and the `reason`)."""
        if self._episode_session is None:
            return
        event: dict[str, Any] = {"event": "terminal_ended", "turn": self._turn, "where": where}
        if error is not None:
            event["error"] = error
        self._log_event(event | extra)

    def _log_spurious(self, where: str, error: str | None, detail: str) -> None:
        """A check that read the agent's terminal as ended while it was still there (RC-1):
        `terminal_check_spurious` (no restart, no dropped command, no note; the checker counts
        them)."""
        if self._episode_session is None:
            return
        event: dict[str, Any] = {
            "event": "terminal_check_spurious",
            "turn": self._turn,
            "where": where,
            "detail": detail[:300],
        }
        if error is not None:
            event["error"] = error
        self._log_event(event)

    async def _restart_before_turn(self) -> bool:
        """`NasTmuxSession.on_ended`: upstream's check before a turn failed. tmux's answer is
        read first (`_session_check`): no evidence either way, or the session there after all,
        lets the turn go on (the next poll or send rechecks; the latter logged
        `terminal_check_spurious`); a session that is gone (a kill that landed after the last
        reply's commands, or during the LLM call of a reply that did not parse) is restarted.
        True when the turn goes on."""
        session = self._session
        if session is None or self._terminal_gone or self.session.seconds_left() <= 0:
            return False  # (a final end already logged, e.g. before a summarization: PCP-7)
        check = await self._session_check(session)
        if check.alive is not False:
            detail = "tmux answers" if check.alive else f"no evidence either way: {check.error}"
            self._log_spurious("turn_start", None, f"upstream's check failed; {detail}")
            return True
        return await self._terminal_ended(session, "turn_start", check.error) != "ended"

    async def _terminal_ended(
        self,
        session: TmuxSession,
        where: str,
        error: str | None,
        commands: Sequence[Command] = (),
        sent: int = 0,
    ) -> TerminalOutcome:
        """The agent ended its own terminal (`where` it was seen; `commands[sent:]`: the rest of
        the running reply, not sent). Policy "end" (adaptations.TERMINAL_ENDED_POLICY; security-r8
        SEC-R8-3 policy (a)): logged as before, "ended" (the loop ends). Policy "restart": a new
        terminal (`_restart_terminal`), the rest of the reply dropped (recorded in the
        `terminal_restart` event and the trajectory, never sent), the restart note at the top of
        the next user message, "restarted"; a session that turns out to be there after all
        (`new-session`: "duplicate session", or tmux answering again; RC-1) is "alive": logged
        `terminal_check_spurious`, nothing dropped, no note, no restart counted, the reply goes
        on. After TERMINAL_RESTART_MAX restarts, or when every try of the restart fails while
        the session stays gone, the end is final: logged with its reason, "ended"."""
        if self._terminal_policy == "end":
            self._terminal_gone = True
            self._log_terminal_ended(where, error)
            return "ended"
        # Commands not sent: the reply's rest, its empty waits left out (RC-7).
        dropped = [c.keystrokes for c in commands[sent:] if c.keystrokes]
        if self._terminal_restarts >= TERMINAL_RESTART_MAX:
            self._terminal_gone = True
            self._log_terminal_ended(
                where, error, action="end", reason="restart_cap", restarts=self._terminal_restarts
            )
            return "ended"
        started = time.monotonic()
        outcome, detail = await self._restart_terminal(session)
        if outcome == "alive":
            self._log_spurious(where, error, detail or "")
            return "alive"
        if outcome == "failed":
            self._terminal_gone = True
            self._log_terminal_ended(
                where,
                error,
                action="end",
                reason="restart_failed",
                restart_error=detail,
                restarts=self._terminal_restarts,
            )
            return "ended"
        self._terminal_restarts += 1
        self._log_terminal_ended(where, error, action="restart", restarts=self._terminal_restarts)
        self._log_event(
            {
                "event": "terminal_restart",
                "turn": self._turn,
                "where": where,
                "restart": self._terminal_restarts,
                "seconds": round(time.monotonic() - started, 2),
                "commands_sent": sent,
                "commands_dropped": len(dropped),
                "dropped": [k[:DROPPED_KEY_CHARS] for k in dropped[:DROPPED_KEYS_MAX]],
                "history_limit": self._pane_history_limit,
                **({"retried": detail} if detail else {}),
            }
        )
        if where in RESTARTS_BETWEEN_TURNS:
            # No output follows now: the new pane's whole buffer is the baseline of the next
            # turn's output, which is then shown whole, not cut to the 40-line screen upstream
            # shows on its first capture (precompact review F6). A restart inside a reply leaves
            # no baseline, so that turn's observation is the new terminal's screen.
            session._previous_buffer = await self._pane_buffer(session)  # pyright: ignore
        self._restart_note_due = True
        # Across restarts before the next user message (e.g. one in the reply, one before the
        # next turn), every dropped command is kept (RC-7).
        self._restart_dropped = [*(self._restart_dropped or []), *dropped] or None
        return "restarted"

    async def _record_pane_history_limit(self, session: TmuxSession) -> None:
        """The first pane's own `#{history_limit}` (read once, before the loop; None if the exec
        fails): upstream sets the 10,000,000-line global option only after the first session
        starts, so the first pane keeps the limit it was created with (tmux's default, 2,000
        lines, unless a config says otherwise) and a restart gives the new pane that one too
        (RC-4)."""
        if self._pane_history_limit is not None:
            return
        try:
            name = session._session_name  # pyright: ignore[reportPrivateUsage]
            command = f"tmux display-message -p -t {shlex.quote(name)} '#{{history_limit}}'"
            result = await asyncio.wait_for(
                session.environment.exec(
                    command=command, user=session._user  # pyright: ignore[reportPrivateUsage]
                ),
                PANE_STATE_TIMEOUT_S,
            )
            text = (result.stdout or "").strip()
            if result.return_code == 0 and text.isdigit():
                self._pane_history_limit = int(text)
        except Exception:
            pass

    async def _restart_terminal(self, session: TmuxSession) -> tuple[RestartOutcome, str | None]:
        """A new tmux session set up as upstream's `TmuxSession.start` set up the first: the same
        command (TERM, SHELL, the session's environment, pane size and name, `bash --login`, the
        pane log piped), run as the same user in the sandbox's default working directory, as the
        first was; the new pane gets the first pane's own history limit (set as the global
        option in the same tmux call, before `new-session`; RC-4) and the global option is then
        upstream's 10,000,000, as after the first start. The pane log is appended to (`cat >>`,
        the first used `cat >`), so the old terminal's log is kept. The agent gains nothing it
        did not have: the same user, environment and network policy. Every exec is bounded.

        ("restarted", how many tries when more than one), ("alive", why) when the session turns
        out to be there (`new-session` says "duplicate session", or tmux answers again: RC-1),
        or ("failed", why) after RESTART_RETRY_WAITS_S's tries (3 over about 30 s, within the
        episode's remaining time; each later try first rechecks the original session) while the
        session stays gone. A try that fails without evidence that the session is gone is
        retried; if that evidence never comes the outcome is "alive" (the next poll or send
        rechecks)."""
        command = session._tmux_start_session  # pyright: ignore[reportPrivateUsage]
        path = session._logging_path  # pyright: ignore[reportPrivateUsage]
        user = session._user  # pyright: ignore[reportPrivateUsage]
        piped = f"'cat > {path}'"
        if piped not in command or "tmux new-session " not in command:
            return "failed", "unexpected tmux start command"
        command = command.replace(piped, f"'cat >> {path}'")
        if self._pane_history_limit is not None:
            command = command.replace(
                "tmux new-session ",
                f"tmux set-option -g history-limit {self._pane_history_limit} \\; new-session ",
                1,
            )
        environment = session.environment
        failure = "no try ran"
        tries = 0
        for wait in (0.0, *RESTART_RETRY_WAITS_S):
            if wait:
                if self.session.seconds_left() <= wait:
                    break
                await asyncio.sleep(wait)
                check = await self._session_check(session)
                if check.alive:
                    return "alive", f"the session answered before try {tries + 1}: {failure}"
            tries += 1
            try:
                result = await asyncio.wait_for(
                    environment.exec(command=command, user=user), PANE_STATE_TIMEOUT_S
                )
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"[:300]
                continue
            if result.return_code != 0:
                stderr = (result.stderr or "").strip()
                if SESSION_DUPLICATE_ERROR in stderr:
                    return "alive", f"tmux new-session: {stderr}"[:300]
                failure = f"tmux new-session failed: {stderr}"[:300]
                if await self._session_state(session):
                    return "alive", failure
                continue
            history = f"tmux set-option -g history-limit {TMUX_HISTORY_LIMIT}"
            try:
                await asyncio.wait_for(
                    environment.exec(command=history, user=user), PANE_STATE_TIMEOUT_S
                )
            except Exception:
                pass  # upstream ignores a failure here too
            await asyncio.sleep(RESTART_SETTLE_S)  # the new shell's prompt
            if await self._session_state(session) is False:
                failure = "the new session ended at once"
                continue
            session._previous_buffer = None  # pyright: ignore[reportPrivateUsage]
            await record_server_pid(session)  # the new server's (soak-r9 SOAK-R9-3)
            return "restarted", (f"{tries} tries: {failure}" if tries > 1 else None)
        if await self._session_state(session) is False:
            return "failed", failure
        return "alive", f"no evidence the session is gone after {tries} failed tries: {failure}"

    async def _pane_buffer(self, session: TmuxSession) -> str | None:
        """The pane's whole buffer (upstream's capture; None if it fails or does not answer)."""
        try:
            return await asyncio.wait_for(
                session.capture_pane(capture_entire=True), PANE_STATE_TIMEOUT_S
            )
        except Exception:
            return None

    async def _flush_pane_input(self, session: TmuxSession) -> None:
        """Discard typed-ahead input in the pane's tty before a signal key (C-c, C-\\, C-z).

        Linux's line discipline turns ^C into SIGINT for the foreground job even while unread
        input is queued (and then flushes that input). The gVisor tty of a Modal sandbox does
        not: with a typed-ahead line pending (commands sent while `nas wait` blocks), ^C, ^\\ and
        ^Z stay in the queue and the job cannot be interrupted; without one they work
        (scratch/diverse/sigint_probe.py). Kimi K3.1 Pro and GLM 5.3 each lost minutes of a
        15-minute episode to this (notes/pilot_diverse.md). Flushing first gives Linux's
        behaviour. A failure is logged and the key is sent anyway."""
        command = (
            f"tty=$(tmux display-message -p -t {self.name()} '#{{pane_tty}}') && "
            f'python3 -c {shlex.quote(FLUSH_TTY_INPUT)} "$tty"'
        )
        try:
            result = await session.environment.exec(command, timeout_sec=FLUSH_TIMEOUT_S)
            if result.return_code != 0:
                self.logger.warning("flushing the pane input failed: %s", result.stderr)
        except Exception as exc:
            self.logger.warning("flushing the pane input failed: %s", exc)

    async def _wait_until_idle(self, session: TmuxSession, duration_s: float) -> None:
        """Wait up to `duration_s`; return early once the pane's shell is idle (`_pane_idle`)."""
        start = time.monotonic()
        await asyncio.sleep(min(duration_s, 1.0))
        while (remaining := duration_s - (time.monotonic() - start)) > 0:
            if await self._pane_idle(session):
                return
            await asyncio.sleep(min(POLL_INTERVAL_S, remaining))

    async def _pane_idle(self, session: TmuxSession) -> bool:
        """Whether the pane's shell is waiting for a command (`pane_idle_from_state`). A poll
        whose sandbox exec does not answer within PANE_STATE_TIMEOUT_S (or fails) reads as busy
        and is logged (`pane_state_error`), so a hung exec cannot hold the loop past the
        command's own duration (faults-r7 FR7-1); under "restart" so does a poll that exits
        non-zero while tmux does not say the session is gone (logged with its return code and
        stderr; RC-1). A poll that reads idle sets `_pane_seen_idle` (RC-8); any other clears it."""
        self._pane_seen_idle = False
        try:
            result = await asyncio.wait_for(
                session.environment.exec(pane_state_command(self.name())), PANE_STATE_TIMEOUT_S
            )
        except Exception as exc:
            if self._episode_session is not None:
                error = f"{type(exc).__name__}: {exc}"[:200]
                self._log_event({"event": "pane_state_error", "turn": self._turn, "error": error})
            return False
        if result.return_code != 0:
            if self._terminal_policy == "end":
                return False  # policy (a) bit for bit: busy
            # The pane is gone? Under the "restart" policy an ended terminal is seen here, not
            # after the command's whole requested duration (TerminalEndedError, `_run_commands`),
            # but only when tmux itself says so (RC-1): a failed exec (`su: cannot fork` under
            # the agent's own memory or pid pressure, a gVisor hiccup) reads busy, as before,
            # and is logged; the next poll rechecks.
            check = await tmux_session_check(session)
            if check.alive is False:
                raise TerminalEndedError("the terminal session ended", "pane_poll", check.error)
            if self._episode_session is not None:
                self._log_event(
                    {
                        "event": "pane_state_error",
                        "turn": self._turn,
                        "return_code": result.return_code,
                        "error": (result.stderr or "").strip()[:200],
                        "session_alive": check.alive,
                    }
                )
            return False
        idle = pane_idle_from_state(result.stdout or "")
        self._pane_seen_idle = idle
        return idle

    async def _continuation_text(self) -> str:
        """Shared template with the Terminus prefix. `nas hook --render-terminus` applies the
        idle backoff with the rule every harness shares, computed in the sandbox from its own
        hook state and clock (under 30 s of work outside model calls since the previous
        continuation; soak-r3 SOAK-R3-1). If it fails, the host applies the same rule from its
        own clock and `HostNas.llm_seconds`, and waits on the episode's jobs."""
        if self._environment is not None:
            try:
                result = await self._environment.exec(
                    "nas hook --render-terminus", timeout_sec=RENDER_TIMEOUT_S
                )
                if result.return_code == 0 and (result.stdout or "").strip():
                    self._quick_stops.reset()  # the hook keeps the streak; the fallback starts over
                    self._host_continued = time.time()
                    return (result.stdout or "").strip()
            except Exception as exc:
                self.logger.warning("nas hook --render-terminus failed: %s", exc)
        nas = HostNas(self.session.options.nas_gateway_url, self.session.episode.agent_key)
        since, now = self._host_continued, time.time()
        if since is None:  # the first stop: there was no previous continuation
            streak = self._quick_stops.update(math.inf)
        else:
            llm_s = await nas.llm_seconds(since)
            streak = self._quick_stops.update((now - since) - (llm_s or 0.0))
        left = self.session.seconds_left() - MIN_SEGMENT_S
        delay = max(0.0, min(idle_backoff_s(streak), left))
        if delay > 0:
            _, woke = await nas.backoff_wait(delay)  # a job finishing ends it early
            if woke:
                self._quick_stops.reset()
        self._host_continued = time.time()
        return fallback_continuation_text(
            TERMINUS_PREFIX, self.session.episode.deadline_unix, time.time()
        )

    def _record_call(self, record: dict[str, Any]) -> None:
        """GatewayLiteLLM's `on_call`: one LLM attempt, logged with the turn it belongs to."""
        self._calls.append(record)

    def _log_turn(
        self,
        outcome: str,
        reply: str | None,
        parsed: ParseResult | XMLParseResult | None = None,
        empty_wait: bool = False,
    ) -> None:
        """One `turn` record per Terminus-2 LLM interaction (reporting only; notes/
        format_adapters.md): every attempt it took (`calls`, from GatewayLiteLLM's `on_call`),
        the parse outcome, and what was lost (`lost`, by kind; `turn_accounting` adds them up)."""
        calls = self._calls[:]
        self._calls.clear()
        if self._episode_session is None:
            return
        failed = sum(
            c.get("outcome") == "error"
            and not str(c.get("error") or "").startswith("ContextLengthExceededError")
            for c in calls
        )
        truncated = sum(c.get("outcome") == "truncated" for c in calls)
        error_kind = None
        if parsed is not None and parsed.error:
            error_kind = parse_error_kind(reply or "", parsed.error)
        escaped = parsed is not None and esc_newline([c.keystrokes for c in parsed.commands])
        llm = self._llm
        mode = llm.reply_mode if isinstance(llm, GatewayLiteLLM) else "text"
        self._log_event(
            {
                "event": "turn",
                "turn": self._turn,
                "outcome": outcome,
                "reply_mode": mode,
                "tool_choice": (
                    llm.reply_tool_choice
                    if isinstance(llm, GatewayLiteLLM) and mode != "text"
                    else None
                ),
                "calls": calls,
                "parse_error": error_kind,
                "auto_fix": auto_fix_of(parsed.warning) if parsed is not None else None,
                "commands": len(parsed.commands) if parsed is not None else 0,
                "empty_wait": empty_wait,
                "esc_newline": escaped,
                "abnormal": [
                    c["finish_reason"] for c in calls if c.get("finish_reason") in ABNORMAL_FINISH
                ],
                "lost": {
                    "parse_error": int(error_kind is not None),
                    "truncated": truncated,
                    "failed_call": failed,
                    "esc_newline": int(escaped),
                },
            }
        )

    def _log_truncation(self, details: dict[str, Any]) -> None:
        """A reply cut at the output cap (Terminus-2 then tells the model and keeps the text)."""
        if self._episode_session is not None:
            self._log_event({"event": "output_truncated", **details})

    def _log_socket_revived(self, details: dict[str, Any]) -> None:
        """A deleted tmux socket recreated by SIGUSR1, or the attempt (soak-r9 SOAK-R9-3)."""
        if self._episode_session is not None:
            self._log_event({"event": "terminal_socket_recreated", "turn": self._turn, **details})

    def _log_capture_cut(self, details: dict[str, Any]) -> None:
        """A pane capture at PANE_CAPTURE_MAX_BYTES (security-r9 SEC-R9-3)."""
        if self._episode_session is not None:
            self._log_event({"event": "pane_capture_truncated", "turn": self._turn, **details})

    def _log_failed_output(self, details: dict[str, Any]) -> None:
        """An attempt that failed after its reply began streaming (an in-band provider error
        midway): its text, which LiteLLM discards and upstream retries (soak-r9 SOAK-R9-1)."""
        if self._episode_session is not None:
            self._log_event({"event": "output_failed_midstream", **details})

    def _log_event(self, record: dict[str, Any]) -> None:
        path = self.session.nas_dir / "terminus.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps({"t": time.time(), **record}) + "\n")
