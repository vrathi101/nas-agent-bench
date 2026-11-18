"""Per-batch fairness and health check (notes/fairness_checker.md).

Every episode of a batch is checked from what the batch keeps: the broker export, the gateway
log, the Harbor trial (trajectory, `nas/` logs, egress summary) and the run manifest. For each
episode the checker computes metrics and raises flags; a flagged episode counts in a report only
once it is reviewed (`FAIRNESS_REVIEW.json`) or voided (`VOID.json`): `scripts/report.py`
stops otherwise. Flags are evidence for a human, never an automatic verdict: a model that
chooses not to reason looks like a harness that turned reasoning off, and only the review can
say which one it was.

Flag codes (thresholds in `Thresholds`, overridable from a TOML file):

- `missing_export`, `missing_gateway_log`: the episode cannot be checked.
- `trial_status`: the Harbor trial did not end `done` (failed, interrupted, an exception).
- `model_mismatch`: the episode's agent, route, model or effort differs from its cell, or an
  answered LLM call was served for another model.
- `reasoning_absent`: the roster says the model reasons at the cell's effort, but no answered
  call reported reasoning (tokens, or reasoning text the endpoint did not count).
- `reasoning_rare`: reasoning on fewer than `reasoning_share_min` of the later calls (from the
  `later_from_call`-th answered call on): the pattern of a reasoning state dropped between turns
  (Gemini CLI before 8a993bf, text-mode Gemini on Terminus-2 before 9b3abef) and of models that
  choose not to think on routine turns (Grok 4.7, notes/pilot_diverse.md 9.3).
- `output_truncated`: a reply ended at its output limit (max_tokens / length).
- `runaway_output`: one reply produced at least `runaway_output_tokens` tokens (Haiku 5.5's
  128K-token first reply in gpupilots-gpu).
- `over_cap`: answered calls whose output is above 1.1 x the cell's output cap (manifest
  `max_output_tokens`): the endpoint did not apply it (fairness-r6 FR6-2). On cells whose roster
  `cap_scope` says the cap bounds the reply only, or nothing, such calls are expected: counted
  (`over_cap_calls`) and noted, not flagged.
- `failed_after_cap_output`: failed calls (a provider fault on a 200, e.g. Anthropic's in-band
  'Internal server error') that streamed about a cap's worth of output before failing: an
  estimated output of at least 0.75 x the cell's output cap, or `bytes_out` at least the
  smallest of the episode's own clean max_tokens stops (soak-r9 SOAK-R9-1: Opus 5.5 runaways
  near 32,768 tokens). The same model behaviour ending at max_tokens is a truncated turn charged
  to the model, while these count as provider lost time in the void rule: a per-model difference
  the report names. Not `over_cap` (that is a provider ignoring the cap).
- `abnormal_finishes`: other abnormal finish reasons (malformed function calls, safety blocks,
  provider `error` finishes) above `abnormal_max` or `abnormal_share_max`; refusals are also
  counted by the provider's stated category (`refusal_categories`, from the gateway's
  `stop_details`; "unknown" when a record has none, e.g. one from before it was logged).
- `parse_errors`: Terminus-2 turns lost to replies that did not parse (or typed but never run)
  above `lost_turn_share_max` (and at least `lost_turns_min`).
- `empty_replies`: answered calls with no output, or Terminus-2 turns with an empty reply (calls
  that failed by a provider or harness fault are not the model's and are left out).
- `void_rule`: DESIGN section 10's mechanical void rule (`nasbench.scoring.void`): lost call
  time, broker downtime, starved slots, an early close.
- `lost_time`: provider + harness lost seconds above `lost_warn_fraction` of the wall time (and
  `lost_warn_floor_s`), below the void limit.
- `wait_early_return`: a blocking wait handed control back to the model before its own limit
  while the wait was still running (Terminus-2 before 8103680: every wait came back in 2-7 s).
  Terminus-2: from the requested `duration` of the command that ran `nas wait` (or `sleep N`);
  Claude Code and Gemini CLI: a `nas wait` still polling when the next LLM call starts that was
  not sent to the background. Codex's exec tool yields by design (the model picks
  `yield_time_ms`), so its overlaps are reported, not flagged. Waits whose polls hit a harness
  fault (a broker outage: 502/503/504, or a hung poll) are left out; their time is lost time.
  Terminus-2 replies during which the agent's terminal was restarted are left out too
  (`restart_cut_waits`: the restart cut the wait, and has its own flag; precompact-pilot PCP-5).
- `idle_slots_on_llm`: mid-episode share of GPU slot-time left idle while an LLM call was in
  flight above `idle_slot_llm_max` (episodes of 15 min or more; a slow model or endpoint, or a
  runaway reply); calls counted as provider stalls are left out, and the detail gives the
  median and largest LLM latency.
- `provider_stall`: the harness client's LLM calls a provider held without content
  (`logs.provider_stalls`, counted as provider lost time by the void rule; faults-r6 FR6-1),
  each with its minute, latency, first content, tokens and seconds counted, and the total
  against the void limit.
- `queue_wait`: starved slots (jobs queued behind free slots) above `starved_max`, or a job
  dispatch latency above `dispatch_latency_max_s`.
- `infra_lost_attempt`: a job attempt lost to infra after its container started (preempted,
  lost, its FunctionCall cancelled; retried once and charged once), with its seconds and
  reason: its run time is slot-time the agent lost, counted by the void rule with the starved
  share (`infra_lost_slot_fraction`; faults-r6 FR6-2). Always for review.
- `cache_low`: prompt-cache share below `cache_share_min` for a model whose endpoint caches.
- `cache_rewrites`: after gaps of at least `long_gap_s`, the next call's prompt was mostly
  rewritten (cache expired) at least `cache_rewrites_max` times and in at least
  `cache_rewrite_share_max` of such gaps.
- `compaction`: the prompt grew past the track's compaction trigger without a compaction, or a
  compaction ran far below it. Only successful Terminus-2 summarizations count (their `summarize`
  event's `outcome`; soak-r3 SOAK-R3-2).
- `summarize_failed`: at least `summarize_failed_max` Terminus-2 summarizations raised (upstream
  then fell back to a short summary or none). Metrics `summary_answers_json`,
  `summary_answers_with_commands` and `summary_answers_unanswered`: summarizations whose answers
  step replied in Terminus JSON, with commands, and with commands but an analysis under 1,000
  characters (the questions unanswered; upstream never runs those commands and hands the reply
  over verbatim; soak-r6 SOAK-R6-2), reported per cell next to the compactions.
- `summarize_without_notice` (Terminus-2, since 2026-11-16): summarizations after a
  context-length error (upstream's reactive path: no pre-compaction notice, unwound history)
  outside a notice turn; the window rule (adaptations.PRECOMPACT_RULE) should leave none. One
  inside a notice turn (the model had its notice; the notice turn's own call overflowed) is
  counted apart, `summaries_reactive_in_notice_turn`, not flagged (precompact review F9).
  Metrics `precompact_notices`,
  `precompact_notice_turns` (every attempt), `precompact_notice_retries` and
  `precompact_notice_retries_skipped` (a notice-turn reply that did not parse got one more turn,
  or not for lack of room; precompact-fix F2), `precompact_turns_without_commands` (the notice
  turn's reply sent no command: it did not parse, an empty commands array, task_complete alone;
  on each cycle's last attempt), `precompact_turns_task_complete`,
  `precompact_turns_without_work_writes` (no file under /work modified during the notice turn),
  `summaries_after_notice`, `summaries_without_notice`, `summary_room_cut` (a summarization call
  whose output room the window cut below the cap, or that was not sent because its prompt bound
  passed the model's prompt limit), `summary_cut_kept` (a reply cut at that room, kept).
- `observation_cut` (metric only): Terminus-2 observations that carry upstream's "[... output
  limited to N bytes ...]" marker (fairness-r3 FR3-3: a harness-side cut of what the agent
  reads; at 10,000 bytes it cut docs/CLI.md); `observation_cut_omitted_bytes` the bytes left
  out (`observation_cut` events in `nas/terminus.jsonl`, since 2026-11-15; soak-r6 SOAK-R6-1).
- `cli_crash`: a native CLI segment ended with an error or a non-zero exit before T-120 s.
- `resumes`: more than `resumes_max` CLI resumes.
- `idle_backoff`: more than `backoff_fraction_max` of the wall time slept in idle backoff.
- `egress`: the egress proxy flagged a request, the sandbox's last egress check failed, the
  proxy was lost or had outages during the trial (total and longest seconds, by scope), its
  access log was lost, or it saw more than `proxy_unlogged_max` HTTP requests that the gateway
  did not log.
- `proxy_unlogged_failures`: requests that failed at the proxy (5xx, or abandoned: 499) with no
  gateway record: calls cut by a gateway restart or crash (counted as harness lost time).
- `gateway_restart`: the gateway restarted during the episode (its heartbeat; any restart cuts
  in-flight calls, however short the downtime).
- `gateway_violations`: the gateway refused a request on policy.
- `no_usage`: answered LLM calls (not count_tokens, not failed) with no usage block, or whose
  body's usage the gateway could not read (`usage_missing`, then estimated): tokens and $
  missing or estimated (security-r5 SEC-R5-1: `/responses/compact` answers were logged at $0).
  OpenRouter's all-zero usage (unbilled) is counted in `no_usage_calls` only.
- `server_tools`: answered LLM calls whose response reported a server-side tool use
  (`server_tools` in the gateway record: Anthropic `usage.server_tool_use`, server tool blocks):
  internet access or server compute that the policy refuses everywhere (security-r6 SEC-R6-1:
  web_fetch, web_search and code_execution added mid-conversation were answered).
- `llm_failures` (always for review, whatever the void rule says; fairness-r2 FR2-1): Terminus-2
  `llm_error` events whose summed backoff is at least `llm_backoff_max_s`, at least
  `llm_failed_run_max` consecutive failed LLM calls, no answered LLM call in the last
  `llm_tail_fraction` of the wall time while calls there failed, or a failed-call share above
  `llm_failed_share_max` (with at least `llm_failed_min_calls` calls); the detail carries the
  distinct error texts.
  Also when at least `refusal_exits_max` harness 4xx refusals were each followed by a native
  CLI error exit before the next answered call (faults-r4 FR4-1; the detail cites the harness
  lost time the void rule now counts for them).
- `state_disabled`: Terminus-2 stopped resending reasoning state (STATE_FAILURE_LIMIT
  refusals the stateless retry blamed on the state), with each period it stayed off: until a
  retry with the state was answered, or for the rest of the episode (faults-r5 FR5-3).
- `transport_fallback`: the episode's LLM calls switched from WebSocket to HTTP (Codex after
  its history resend was cut, soak-r4 SOAK-R4-1), with the minute, the suspected ingress cuts
  (sockets closed with no call within 2 s), the reconnect time and calls per transport per hour
  (`transport_by_hour`); also when codex.txt says "Falling back from WebSockets to HTTPS".
- `state_resent`: the Gemini route resent at least `state_resends_max` calls without their
  restored thought signatures after the provider refused them (faults-r4 FR4-1).
- `non_harness_client`: LLM calls from a client other than the cell's harness (by User-Agent;
  an agent script calling the model itself; security-r2 SEC-R2-4). With split keys (the common
  track since the key split, 2026-11-15) every model call is the harness's by its LLM-only key
  (`logs.harness_client`), so this flag cannot fire there; the next two cover that track.
- `sandbox_llm_attempt`: model-route requests made with the sandbox's nas-only key (split keys:
  each was refused 403 `key_scope` before any provider saw it; logged as a violation), with the
  routes and User-Agents: an agent script tried to call a model (hardening key split).
- `llm_key_leak`: the episode's LLM-only key was used where the Harbor host never uses it: on a
  nas or unknown route, or for a model call from a User-Agent other than the harness's (the key
  left the host process; hardening key split).
- `harness_aborts`: LLM calls the harness client gave up on (499 / 408 / client disconnect)
  more than DEADLINE_GRACE_S before the deadline that no CLI segment end explains (counted as
  harness lost time; on combined keys a forged harness User-Agent would show here, with split
  keys only the host's LLM-only key makes a call the harness's, and the detail says so).
- `host_stall`: the Harbor host stalled during the episode (run_matrix's `watch_host_stalls`,
  `host_stalls.jsonl`: its event loop, which runs Terminus-2's agent loop, woke 5 s or more
  late: a frozen or suspended host), with each stall's minute and seconds; counted as harness
  lost time by the void rule (faults-r7 FR7-1). Metric `host_stall_seconds`.
- `host_silence` (Terminus-2): the host loop showed no activity the logs can see (no harness
  LLM call in the gateway log, no command of a trajectory step within its requested wait, no
  `nas hook` render or host `nas` call, no `llm_error` backoff) for longer than
  `host_silence_max_s` (0: the void limit) between its first call and the close: a call that
  never returned or a stalled loop (soak-r7 SOAK-R7-2: 60 minutes with nothing logged). For
  review; the void rule does not count it (whether it should is an open protocol decision). Metric
  `host_silence_s` and its minute.
- `host_log_tampered`: the trial's host-written records (`host/nas/*.jsonl`, the trajectory
  copies) differ from `host/manifest.json`, written with their sha256 at the end of the run
  (security-r7 SEC-R7-1).
- `unexpected_agent_files`: files in a Terminus-2 trial's `agent/` beyond the pane log and the
  trajectories the host writes there (from the sandbox; Harbor downloads only the pane log
  since security-r7 SEC-R7-1).
- `state_retention` (Terminus-2): consecutive answered calls whose next prompt was below the
  previous prompt plus its output (the resent reasoning did not count) on more than
  `state_growth_short_share_max` of the pairs of a cell whose roster `state_kept` is "kept"
  (or the anthropic / openai routes), or on none of a "dropped" cell's pairs after a call that
  reasoned 1,000+ tokens (at least `state_growth_min_pairs` pairs; signature and unmeasured
  cells: metrics only): the provider changed, or a fallback inside the pin (fairness-r7
  FR7-1). Metrics `state_growth_*`.
- `terminal_ended` (Terminus-2): the agent's own terminal ended and the loop stopped there
  (policy (a), or the restart policy's final end: the 26th, or a failed restart); the episode
  closed at its deadline as "terminal_ended", a normal close (security-r8 SEC-R8-3).
- `terminal_restart` (Terminus-2, since 2026-11-16): the agent ended its own terminal and the
  harness restarted it (policy (b)), with the count, minutes, where it was seen and the reply
  commands not sent (metrics `terminal_restarts`, `terminal_restart_where`,
  `terminal_restart_dropped_commands`); never a void reason. Metrics only (precompact-fix RC-1):
  `terminal_checks_spurious` (a check read the terminal as ended while it was still there:
  `new-session` said "duplicate session" or tmux answered again; no restart, nothing dropped)
  and `pane_state_errors` (pane polls that failed or did not answer and read busy).
- `host_clock`: the episode closed as "deadline" more than `late_close_max_s` (10 s: the 5-s
  clock tolerance plus the close's work; 60 s before faults-r6 FR6-5) after its deadline (a
  Harbor host clock behind the broker's; fairness-r2 FR2-6), or run_matrix's clock check
  (`clock.jsonl`, every 10 min) recorded a problem during the episode's window (faults-r6
  FR6-5: it was only logged).
- `sleep_blocked`: tool results where Claude Code refused a foreground `sleep` and pointed to
  Monitor, which this harness denies (a harness interaction; fairness-r2 FR2-8).
- `pane_capture_truncated`: Terminus-2 pane captures cut at `terminus.PANE_CAPTURE_MAX_BYTES`
  (security-r9 SEC-R9-3: the agent's own new windows, wide panes or combining-mark floods);
  that turn showed upstream's visible screen. Metric `outputs_failed_midstream` counts the
  replies that failed after streaming (`output_failed_midstream`, soak-r9 SOAK-R9-1).
- `served_model_changed`, `service_tier_not_default`: answered calls served by more than one
  model name (the provider's own: `response.model`, `message.model`, an OpenRouter chunk's
  `model`; a moving alias changed snapshot) or at a service tier other than the default
  (`served_models`, `service_tiers`; fairness-r9 FR9-3; records from round 9 on).
- `late_start`: in an `all_at_once` batch (fairness-r9 FR9-1), the episode started more than
  `late_start_s` (10 min) after the batch's first (`start_offset_s`, every episode; the batch's
  `start_spread_s` in the summary): run in another wave or rerun alone.
- `final_at_risk`: in the last minute a `final_set` or `final_clear` failed at the gateway or
  the egress proxy, or the gateway restarted (faults-r4 FR4-5); one sent before the deadline was
  answered 409 'final is locked' (faults-r9 FR9-3: a broker restart across the deadline held
  it until after the lock), or the broker was down across the deadline (its restart ended
  within the last minute before it or later, and its outage began by the deadline + 5 s).
- `no_final`, `final_without_prediction`: no final spec registered, or a registered final
  candidate lacks the task's predictions (required since 638f618; every ranked candidate since
  2026-11-16, broker/finals.py).
- `outlier:<metric>`: the episode is a robust outlier (|z| >= `outlier_z`, median/MAD, with a
  floor on the MAD) among the batch's episodes of the same harness (at least
  `outlier_min_episodes`) on a metric the harness, not the model, should set.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tomllib

from nasbench.agents.tracks import track_of
from nasbench.broker.finals import rank_of, registered_candidates
from nasbench.gateway.gemini_relay import STATE_RESENT
from nasbench.gateway.logs import (
    DEADLINE_GRACE_S,
    abnormal_stop,
    call_fault,
    client_abort,
    first_content_s,
    harness_client,
    hung_wait,
    no_usage_call,
    server_tool_call,
    usage_unknown,
    ws_recycle,
)
from nasbench.roster import Entry, roster
from nasbench.scoring.void import NORMAL_CLOSE, infra_summary

SCHEMA = 1
FAIRNESS_FILE = "FAIRNESS.json"
FAIRNESS_TEXT = "FAIRNESS.md"
REVIEW_FILE = "FAIRNESS_REVIEW.json"
EPISODES_DIR = "episodes"  # <trial>.export.json and <trial>.gateway.jsonl, kept with the batch
TRUNCATION_STOPS = frozenset({"max_tokens", "length", "incomplete:max_output_tokens"})
# Harnesses whose shell tool blocks until the command ends (or a limit the model sets).
BLOCKING_SHELL = frozenset({"terminus-2", "claude-code", "gemini-cli"})
PREDICTIONS = {
    "minparams": ("predicted_delta", "predicted_pass_prob"),
    "mincap": ("predicted_delta",),
}
CHAIN_GAP_S = 2.0  # `nas wait` long-polls closer than this belong to one command (the CLI loops)
CLOCK_SLACK_S = 1.0  # gateway (Modal) and Harbor host clocks agree to well under a second
DEADLINE_SLACK_S = 30.0  # steps this close to the deadline are cut by it, not by the harness
MID_WINDOW_MIN_S = 900.0  # shorter episodes have no mid-episode window (slot use: whole episode)
TERMINUS_FREE_TOKENS = 8_000  # Terminus-2 summarizes this far below LiteLLM's context cap
NAS_WAIT = re.compile(r"\bnas\s+wait\b")
WAIT_TIMEOUT = re.compile(r"\bnas\s+wait\b[^\n;&|]*--timeout[ =](\d+(?:\.\d+)?)")
SHELL_SLEEP = re.compile(r"(?:^|[;&|(\s])sleep\s+(\d+(?:\.\d+)?)\b")
PARSE_ERROR_OBSERVATION = "Previous response had parsing errors"
OVER_CAP_FACTOR = 1.1  # Muse Spark overshoots its cap by 2-4% while it respects it
# Gateway rewrites that pin the effort or thinking (DESIGN 6, SEC-7): the client sent another
# value, or none, and the gateway set the key's level.
EFFORT_REWRITES = (
    "reasoning",
    "removed reasoning_effort",
    "thinking",
    "thinkingconfig",
    "output_config.effort",
    "hop: reasoning",
    # OpenRouter maps these onto Anthropic's effort, and `speed` is a faster serving tier
    # (security-r1 SEC-R1-1/2): their removal is the gateway pinning the effort and the tier.
    "removed verbosity",
    "removed output_config",
    "removed text.verbosity",
    "removed speed",
)


@dataclass(frozen=True)
class Thresholds:
    """Every flag's limits (notes/fairness_checker.md). `from_toml` reads overrides from a
    `[thresholds]` table; the values used are stored with each check."""

    min_answered_calls: int = 3
    later_from_call: int = 3
    min_later_calls: int = 6
    reasoning_share_min: float = 0.25
    truncations_max: int = 0
    runaway_output_tokens: int = 24_000
    late_start_s: float = 600.0  # all_at_once batches (fairness-r9 FR9-1)
    abnormal_max: int = 1
    abnormal_share_max: float = 0.10
    lost_turn_share_max: float = 0.20
    lost_turns_min: int = 3
    empty_replies_max: int = 2
    empty_share_max: float = 0.10
    lost_warn_fraction: float = 0.025
    lost_warn_floor_s: float = 60.0
    wait_min_duration_s: float = 20.0
    wait_tolerance_s: float = 3.0
    wait_tolerance_fraction: float = 0.10
    wait_early_max: int = 0
    mid_start_s: float = 300.0
    mid_end_s: float = 180.0
    idle_slot_llm_max: float = 0.50
    starved_max: float = 0.02
    dispatch_latency_max_s: float = 300.0
    cache_min_calls: int = 10
    cache_share_min: float = 0.50
    long_gap_s: float = 300.0
    cache_rewrites_max: int = 2
    cache_rewrite_share_max: float = 0.50
    # soak-r5 SOAK-R5-3 (metric only): a large prompt with no cache read within this long of a
    # call that read the cache (the shortest TTL, 5 min) missed a cache that should have held.
    uncached_min_prompt: int = 50_000
    uncached_window_s: float = 300.0
    compaction_over: float = 0.05
    compaction_premature: float = 0.50
    resumes_max: int = 3
    backoff_fraction_max: float = 0.25
    proxy_unlogged_max: int = 10
    llm_backoff_max_s: float = 60.0
    llm_failed_run_max: int = 10
    llm_tail_fraction: float = 0.10
    llm_failed_share_max: float = 0.20
    llm_failed_min_calls: int = 10
    summarize_failed_max: int = 2
    refusal_exits_max: int = 2
    state_resends_max: int = 3
    # The host clock's 5-s tolerance plus the close's own work (faults-r6 FR6-5: 60 s let a
    # close a minute late pass).
    late_close_max_s: float = 10.0
    # soak-r7 SOAK-R7-2: Terminus-2's host loop silent longer than this (0: the episode's void
    # limit, min(900 s, 5% of the wall time)) is flagged `host_silence`.
    host_silence_max_s: float = 0.0
    # fairness-r7 FR7-1: consecutive main-loop calls whose next prompt is smaller than the
    # previous prompt plus its output (the resent reasoning did not count): on a cell whose
    # roster says the state is kept, more than this share of such pairs (with at least
    # `state_growth_min_pairs`); on a "dropped" cell that reasons, none.
    state_growth_short_share_max: float = 0.20
    state_growth_min_pairs: int = 10
    deadline_cut_s: float = 10.0
    outlier_min_episodes: int = 5
    outlier_z: float = 5.0

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> Thresholds:
        known = {f.name: f.type for f in fields(cls)}
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"unknown fairness thresholds: {unknown}")
        base = cls()
        changes: dict[str, Any] = {}
        for name, value in values.items():
            default = getattr(base, name)
            if isinstance(default, int) and not isinstance(value, int):
                raise ValueError(f"threshold {name} must be an integer, got {value!r}")
            changes[name] = type(default)(value)
        return replace(base, **changes)

    @classmethod
    def from_toml(cls, path: Path) -> Thresholds:
        data = tomllib.loads(path.read_text())
        table = data.get("thresholds", data)
        if not isinstance(table, dict):
            raise ValueError(f"{path}: [thresholds] must be a table")
        return cls.from_mapping(table)


# Within-batch outlier metrics: ones the harness, not the model, should set. Each has a floor on
# the MAD, so a batch where nearly every episode has 0 does not make 1 an outlier.
OUTLIER_FLOORS: dict[str, float] = {
    "lost_fraction": 0.005,
    "nas_error_share": 0.01,
    "median_dispatch_latency_s": 5.0,
    "infra_lost_slot_fraction": 0.005,
    # The gateway's own time before the upstream send (record `overhead_s`), model calls and
    # nas ops (soak-r8 SOAK-R8-2: Haiku 5.5 alone showed it elevated).
    "median_gateway_overhead_s": 0.03,
    "median_gateway_overhead_nas_s": 0.03,
}


# --------------------------------------------------------------------------------------------
# Inputs


@dataclass
class EpisodeInputs:
    """What the checker reads for one episode (`nasbench.scoring.fairness_data` loads it)."""

    batch: str
    trial: str
    episode_id: str
    cell: dict[str, Any]  # agent, route, model, effort (results.jsonl, else the episode's own)
    export: dict[str, Any] | None = None
    records: list[dict[str, Any]] | None = None  # gateway log
    result: dict[str, Any] | None = None  # the trial's results.jsonl record
    steps: list[dict[str, Any]] | None = None  # trajectory.json agent steps
    terminus_events: list[dict[str, Any]] = field(default_factory=lambda: [])
    hook_log: list[dict[str, Any]] = field(default_factory=lambda: [])
    segments: list[dict[str, Any]] = field(default_factory=lambda: [])
    episode_log: list[dict[str, Any]] = field(default_factory=lambda: [])  # nas/episode.jsonl
    egress_events: list[dict[str, Any]] = field(default_factory=lambda: [])
    proxy_requests: list[dict[str, Any]] | None = None  # egress/access.jsonl (None: no log)
    egress_summary: dict[str, Any] | None = None  # egress/summary.json (a reaped trial's)
    native_compactions: int | None = None  # from the CLI's session files (None: not readable)
    native_compaction_times: list[float] = field(default_factory=lambda: [])  # unix, if logged
    compact_trigger: int | None = None  # the cell's compaction trigger in prompt tokens
    # The cell's output cap per call (Terminus-2's max_output_tokens) and what it bounds on the
    # endpoint (`output_cap_scope`), from the manifest (None: older manifests; fairness-r6 FR6-2).
    output_cap: int | None = None
    output_cap_scope: str | None = None
    # run_matrix's host clock checks of the batch (`clock.jsonl`: start and every 10 min; a
    # `problem` when the host clock was off the broker's past the 5-s limit; faults-r6 FR6-5).
    clock_checks: list[dict[str, Any]] = field(default_factory=lambda: [])
    # A trial of a proxy-egress batch with no egress files at all (a dead host's trial reaped
    # before the reaper saved logs: fairness-r2 FR2-7): its access log is lost.
    egress_missing: bool = False
    # Codex's "Falling back from WebSockets to HTTPS transport" lines in codex.txt (None: not
    # read; soak-r4 SOAK-R4-1).
    ws_fallback_messages: int | None = None
    # run_matrix's Harbor host stall watch of the batch (`host_stalls.jsonl`: the host's event
    # loop woke more than 5 s late; faults-r7 FR7-1).
    host_stalls: list[dict[str, Any]] = field(default_factory=lambda: [])
    # What differs from the trial's `host/manifest.json` (None: no manifest, a batch from
    # before security-r7 SEC-R7-1), and files in a Terminus-2 trial's `agent/` beyond the
    # harness's own (`hostlogs.unexpected_agent_files`).
    host_manifest_problems: list[str] | None = None
    unexpected_agent_files: list[str] = field(default_factory=lambda: [])
    # Whether the trial has the host's own directory (`<trial>/host`, round 7 on): with it a
    # missing host/manifest.json is a problem, not an older batch (security-r8 SEC-R8-1).
    host_dir: bool = False
    # The batch's `all_at_once` (manifest config; fairness-r9 FR9-1): every episode should start
    # within `late_start_s` of the batch's first.
    all_at_once: bool = False


# --------------------------------------------------------------------------------------------
# Helpers


def unix(value: Any) -> float | None:
    """A timestamp as unix seconds (ISO text or a number), None if absent or unreadable."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _num(value: Any) -> float:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0.0


def _tokens(record: Mapping[str, Any], name: str) -> int:
    tokens = record.get("tokens")
    return int(_num(tokens.get(name))) if isinstance(tokens, dict) else 0


def _union(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(intervals):
        if hi <= lo:
            continue
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _overlap(a: Sequence[tuple[float, float]], lo: float, hi: float) -> float:
    return sum(max(0.0, min(end, hi) - max(start, lo)) for start, end in a)


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


@dataclass(frozen=True)
class Call:
    start: float
    end: float
    record: dict[str, Any]

    @property
    def answered(self) -> bool:
        """A model reply: a 200 with a prompt, not Codex's prewarm, and not failed in-band by
        the provider or the harness (an error event or finish on a 200 with an estimated usage
        is not the model's reply; faults-r5 FR5-4: such calls counted in the reasoning, cache,
        tail and state metrics)."""
        return (
            self.record.get("status") == 200
            and _tokens(self.record, "input") > 0
            and not prewarm(self.record)
            and call_fault(self.record) is None
        )

    @property
    def reasoned(self) -> bool:
        return (
            _tokens(self.record, "reasoning") > 0 or self.record.get("reasoning_reported") is False
        )


PREWARM_MAX_INPUT = 10


def prewarm(record: Mapping[str, Any]) -> bool:
    """Codex's WebSocket prewarm (`generate: false`): a 200 with no output for a prompt of a few
    tokens. Not a reply: left out of answered, empty and per-hour counts (soak-r2 SOAK-R2-5)."""
    return (
        record.get("kind") == "llm"
        and record.get("status") == 200
        and _tokens(record, "output") == 0
        and 0 < _tokens(record, "input") <= PREWARM_MAX_INPUT
    )


def failed_call(record: Mapping[str, Any]) -> bool:
    """An LLM call that failed (an HTTP error, or a fault on a 200), policy refusals included;
    not OpenAI's hourly WebSocket recycle (`logs.ws_recycle`)."""
    if ws_recycle(record):
        return False
    return int(_num(record.get("status")) or 599) >= 400 or call_fault(dict(record)) is not None


def llm_calls(records: Iterable[Mapping[str, Any]]) -> list[Call]:
    out: list[Call] = []
    for record in records:
        if record.get("kind") != "llm" or (start := unix(record.get("ts"))) is None:
            continue
        out.append(Call(start, start + _num(record.get("latency_s")), dict(record)))
    return sorted(out, key=lambda c: c.start)


@dataclass(frozen=True)
class WaitChain:
    """One `nas wait` command: its consecutive long-polls. `faulted`: a poll failed by a
    harness fault (the broker down) or hung past its poll time (faults-r1 F10)."""

    start: float
    end: float
    polls: int
    faulted: bool = False
    spans: tuple[tuple[float, float], ...] = ()  # each poll's (start, end)

    def polling_at(self, at: float, until: float) -> bool:
        """Whether this `nas wait` was still running during an LLM call from `at` to `until`: a
        poll in flight at `at`, or a poll that started during the call (before the model's reply
        arrived, so it cannot be a new command). Not a call that starts in a gap between polls
        with the next poll after it ended: soak-r2 SOAK-R2-1 merged two `nas wait` commands
        under 2 s apart into one chain, and the fast model's call between them looked like an
        early return."""
        spans = self.spans or ((self.start, self.end),)
        # Both ends are gateway timestamps (one clock): a poll in flight started no later than
        # the call and still ran a second after it started; a poll that started before the
        # call ended belongs to a command typed earlier (the reply had not arrived yet).
        return any((lo <= at and hi > at + CLOCK_SLACK_S) or at < lo < until for lo, hi in spans)


def _poll_faulted(record: Mapping[str, Any]) -> bool:
    return call_fault(dict(record)) == "harness" or hung_wait(
        dict(record), _num(record.get("latency_s"))
    )


def wait_chains(records: Iterable[Mapping[str, Any]]) -> list[WaitChain]:
    polls = sorted(
        (start, start + _num(r.get("latency_s")), _poll_faulted(r))
        for r in records
        if r.get("kind") == "nas"
        and str(r.get("path") or "").endswith("/wait")
        and (start := unix(r.get("ts"))) is not None
    )
    chains: list[WaitChain] = []
    for lo, hi, faulted in polls:
        if chains and lo - chains[-1].end < CHAIN_GAP_S:
            last = chains[-1]
            chains[-1] = WaitChain(
                last.start,
                max(last.end, hi),
                last.polls + 1,
                last.faulted or faulted,
                (*last.spans, (lo, hi)),
            )
        else:
            chains.append(WaitChain(lo, hi, 1, faulted, ((lo, hi),)))
    return chains


# --------------------------------------------------------------------------------------------
# Metrics


def episode_window(export: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    episode = (export or {}).get("episode") or {}
    return unix(episode.get("started_utc")), unix(episode.get("deadline_utc"))


def llm_metrics(calls: Sequence[Call], wall_s: float | None) -> dict[str, Any]:
    # A call failed by the provider or the harness is not the model's reply (faults-r1 F10: a
    # cut stream with an estimated usage counted as an empty reply).
    answered = [c for c in calls if c.answered]
    truncated = [
        c for c in calls if str(c.record.get("stop_reason") or "").lower() in TRUNCATION_STOPS
    ]
    abnormal: Counter[str] = Counter()
    # Refusals by the provider's stated category (Anthropic `stop_details.category`; "none" when
    # its stop_details named none, "unknown" when the record has no stop_details: the provider
    # sent none, or the record predates the gateway logging them).
    refusal_categories: Counter[str] = Counter()
    for c in calls:
        reason = abnormal_stop(c.record)
        if reason is not None and reason.lower() not in TRUNCATION_STOPS:
            abnormal[reason] += 1
        if reason is not None and reason.lower() == "refusal":
            details = c.record.get("stop_details")
            if isinstance(details, dict):
                category: Any = details.get("category")  # pyright: ignore[reportUnknownMemberType]
                refusal_categories[str(category) if category else "none"] += 1
            else:
                refusal_categories["unknown"] += 1
    empty = [
        c for c in answered if _tokens(c.record, "output") == 0 and abnormal_stop(c.record) is None
    ]
    cost = sum(_num(c.record.get("cost_usd")) for c in calls)
    latencies = [c.end - c.start for c in answered]
    # Endpoint speed (fairness-r6 FR6-8): first byte, and the generation rate after the first
    # content over calls with at least 2 s and 100 tokens of generation (as `provider_stalls`).
    ttfbs = [_num(c.record.get("ttfb_s")) for c in answered if c.record.get("ttfb_s") is not None]
    rates: list[float] = []
    for c in answered:
        first = first_content_s(c.record)
        gen = (c.end - c.start) - (first or 0.0)
        out = _tokens(c.record, "output")
        if first is not None and gen >= 2.0 and out >= 100:
            rates.append(out / gen)
    hours = wall_s / 3600 if wall_s else None
    real = [c for c in calls if not prewarm(c.record)]
    return {
        "llm_calls": len(real),
        "prewarm_calls": len(calls) - len(real),
        "answered_calls": len(answered),
        # failed_call: HTTP errors and faults on a 200 (an in-band stream error), the same rule as
        # failed_share and max_failed_run (soak-r3 SOAK-R3-4)
        "failed_calls": sum(failed_call(c.record) for c in calls),
        # Answered calls that reported no prompt tokens (incl. OpenRouter's all-zero usage) and,
        # of those, the ones whose usage is unknown: no usage block, or one the gateway could
        # not read (`usage_missing`, estimated); count_tokens excluded (security-r5 SEC-R5-1).
        "no_usage_calls": sum(no_usage_call(c.record) for c in calls),
        "usage_unknown_calls": sum(usage_unknown(c.record) for c in calls),
        "calls_per_hour": _round(len(real) / hours, 1) if hours else None,
        "cost_usd": round(cost, 4),
        "usd_per_hour": _round(cost / hours, 3) if hours else None,
        "median_latency_s": _round(statistics.median(latencies), 2) if latencies else None,
        "max_latency_s": _round(max(latencies), 1) if latencies else None,
        "median_ttfb_s": _round(statistics.median(ttfbs), 2) if ttfbs else None,
        "output_tok_per_s": _round(statistics.median(rates), 1) if rates else None,
        "output_tokens": sum(_tokens(c.record, "output") for c in calls),
        "max_output_tokens": max((_tokens(c.record, "output") for c in calls), default=0),
        "truncations": len(truncated),
        # per answered call (fairness-r7 FR7-8: budget-effort cells keep 4.4K-6.6K for the reply)
        "truncation_share": _round(len(truncated) / len(answered), 4) if answered else None,
        "abnormal_finishes": dict(abnormal),
        "refusal_categories": dict(refusal_categories),
        "empty_replies": len(empty),
        "models": dict(Counter(str(c.record.get("model")) for c in answered)),
        "served_by": dict(
            Counter(str(c.record.get("served_by")) for c in answered if c.record.get("served_by"))
        ),
    }


def _pins_effort(record: Mapping[str, Any]) -> bool:
    """Whether the gateway pinned the effort (or the tier) on this call. The Gemini route logs
    its OpenRouter hop's rewrites with an `openrouter: ` prefix (faults-r1 F5)."""
    rewrites = record.get("rewrites") or []
    return any(
        str(r).lower().removeprefix("openrouter: ").startswith(EFFORT_REWRITES) for r in rewrites
    )


def reasoning_by_hour(calls: Sequence[Call], started: float | None) -> list[dict[str, Any]]:
    """Per hour of the episode: answered calls, the share that reasoned and the mean reasoning
    tokens per answered call (soak-r4 SOAK-R4-6: reasoning per call fell 2-8x over 4 h in every
    cell that did not compact; reported, not adapted)."""
    if started is None:
        return []
    hours: list[list[Call]] = []
    for c in calls:
        if not c.answered:
            continue
        hour = max(0, int((c.start - started) // 3600))
        while len(hours) <= hour:
            hours.append([])
        hours[hour].append(c)
    return [
        {
            "calls": len(group),
            "reasoned_share": (
                _round(sum(c.reasoned for c in group) / len(group), 3) if group else None
            ),
            "mean_reasoning_tokens": (
                _round(sum(_tokens(c.record, "reasoning") for c in group) / len(group), 1)
                if group
                else None
            ),
        }
        for group in hours
    ]


def reasoning_metrics(
    calls: Sequence[Call], later_from: int, started: float | None = None
) -> dict[str, Any]:
    """Reasoning per answered call ("later" = from the `later_from`-th on), per hour, and the
    calls whose effort or thinking the gateway had to pin (the rest already sent the key's
    level)."""
    answered = [c for c in calls if c.answered]
    later = answered[max(0, later_from - 1) :]
    return {
        "reasoning_by_hour": reasoning_by_hour(calls, started),
        "reasoning_calls": sum(c.reasoned for c in answered),
        "reasoning_tokens": sum(_tokens(c.record, "reasoning") for c in answered),
        "effort_pinned_calls": sum(_pins_effort(c.record) for c in calls),
        "reasoning_unreported_calls": sum(
            c.record.get("reasoning_reported") is False for c in answered
        ),
        "later_calls": len(later),
        "later_reasoning_calls": sum(c.reasoned for c in later),
        "later_reasoning_share": (
            _round(sum(c.reasoned for c in later) / len(later), 3) if later else None
        ),
    }


def _commands(step: Mapping[str, Any]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for call in step.get("tool_calls") or []:
        args = call.get("arguments") if isinstance(call, dict) else None
        if not isinstance(args, dict):
            continue
        keys = args.get("keystrokes")
        out.append((keys if isinstance(keys, str) else "", _num(args.get("duration")) or 1.0))
    return out


def _foreground_sleep(keystrokes: str) -> float | None:
    """N of a foreground `sleep N` in typed keystrokes (not a heredoc, not sent to background)."""
    if "<<" in keystrokes:
        return None
    for line in keystrokes.splitlines():
        match = SHELL_SLEEP.search(line)
        if match and not line.rstrip().endswith("&"):
            return float(match.group(1))
    return None


def _foreground_wait(keystrokes: str) -> bool:
    """Whether typed keystrokes run `nas wait` in the foreground (not sent to the background)."""
    return any(
        NAS_WAIT.search(line) and not line.rstrip().endswith("&")
        for line in keystrokes.splitlines() or [keystrokes]
    )


def terminus_waits(
    calls: Sequence[Call],
    chains: Sequence[WaitChain],
    steps: Sequence[Mapping[str, Any]],
    deadline: float | None,
    t: Thresholds,
    restarts: Sequence[float] = (),
) -> dict[str, Any]:
    """Blocking waits on Terminus-2. The commands of a reply run from the end of the LLM call
    that produced it (`a`) to the start of the next call (`b`). A reply that typed a foreground
    `nas wait` (or a `sleep N`) with a duration of at least `wait_min_duration_s` returned early
    when control came back before that duration (less a tolerance) although the wait was still
    running: a `nas wait` still polling during the next LLM call, or a `sleep N` cut short. A
    wait that finished (nothing left to wait for) may return at once; a duration shorter than
    the wait is the model's own limit.

    `typed_into_busy_pane` counts replies whose keystrokes went into a pane still running an
    earlier reply's `nas wait` (a poll in flight when the reply arrived): they queue behind it.
    An early return of such a reply came between queued commands (`early_between_queued`): the
    model stacked waits, which is its own behaviour, not the harness's (soak-r5 SOAK-R5-2;
    since that fix Terminus-2 does not return while typed-ahead input is queued).

    A reply during which the agent's terminal ended and was restarted (a `terminal_restart`
    event at `restarts`, unix seconds, between the call that produced it and the next) is left
    out and counted in `restart_cut_waits`: the restart, not the harness's wait, cut it short
    (precompact-pilot PCP-5; the restart has its own flag). Every wait is closed at the restart
    that ended its terminal (`close_at_restarts`): the polls the dead terminal's `nas wait`
    process went on making after it are orphaned, not a wait still running in the new pane
    (soak-r9 SOAK-R9-4: they made the next reply's wait look early)."""
    chains = close_at_restarts(chains, restarts)
    checked = early = typed_busy = early_queued = restart_cut = 0
    examples: list[str] = []
    for step in steps:
        commands = _commands(step)
        if not commands or (step.get("extra") or {}).get("deadline_reached"):
            continue
        stamp = unix(step.get("timestamp"))
        if stamp is None:
            continue
        following = [c for c in calls if c.start >= stamp - CLOCK_SLACK_S]
        if not following:
            continue  # the last reply: cut by the deadline
        b, next_end = following[0].start, following[0].end
        before = sorted(c.end for c in calls if c.start < b and c.end <= b + CLOCK_SLACK_S)
        if not before or (deadline is not None and b >= deadline - DEADLINE_SLACK_S):
            continue
        a = before[-1]
        window = b - a
        if any(a - CLOCK_SLACK_S <= r <= b + CLOCK_SLACK_S for r in restarts):
            restart_cut += 1
            continue
        queued = any(
            ch.start < a - CLOCK_SLACK_S
            and any(lo <= a < hi for lo, hi in (ch.spans or ((ch.start, ch.end),)))
            for ch in chains
        )
        typed_busy += queued
        waits = [d for k, d in commands if _foreground_wait(k)]
        typed = any(NAS_WAIT.search(k) for k, _ in commands)  # incl. waits sent to background
        sleeps = [min(n, d) for k, d in commands if (n := _foreground_sleep(k)) is not None]
        polling = any(c.polling_at(b, next_end) for c in chains)
        launched = any(a - CLOCK_SLACK_S <= c.start <= b for c in chains)
        requested: float | None = None
        running = False
        if waits:
            requested, running = max(waits), polling
        elif launched and polling and not typed:  # a script that runs `nas wait` itself
            requested, running = max(d for _, d in commands), True
        elif sleeps:
            requested, running = max(sleeps), True  # a foreground sleep keeps the shell busy
        if requested is None or requested < t.wait_min_duration_s:
            continue
        checked += 1
        tolerance = max(t.wait_tolerance_s, t.wait_tolerance_fraction * requested)
        if running and window < requested - tolerance:
            early += 1
            early_queued += queued
            if len(examples) < 3:
                at = datetime.fromtimestamp(b, UTC).strftime("%H:%M:%SZ")
                where = " (typed behind a running wait)" if queued else ""
                examples.append(
                    f"{at}: duration {requested:.0f} s, back after {window:.1f} s{where}"
                )
    return {
        "blocking_waits": checked,
        "early_returns": early,
        "early_examples": examples,
        "typed_into_busy_pane": typed_busy,
        "early_between_queued": early_queued,
        "restart_cut_waits": restart_cut,
    }


def close_at_restarts(chains: Sequence[WaitChain], restarts: Sequence[float]) -> list[WaitChain]:
    """Each `nas wait` chain cut at the first terminal restart after it began: polls that
    started after the restart are dropped (the old terminal's orphaned process, or polls merged
    into the chain with them), a poll in flight ends there (soak-r9 SOAK-R9-4)."""
    out: list[WaitChain] = []
    for chain in chains:
        cut = min((r for r in restarts if chain.start < r < chain.end), default=None)
        if cut is None:
            out.append(chain)
            continue
        spans = tuple(
            (lo, min(hi, cut))
            for lo, hi in (chain.spans or ((chain.start, chain.end),))
            if lo < cut
        )
        out.append(WaitChain(chain.start, cut, len(spans), chain.faulted, spans))
    return out


def wait_overlaps(calls: Sequence[Call], chains: Sequence[WaitChain]) -> int:
    """`nas wait` commands still polling when an LLM call started (the shell tool returned):
    the call must start while a poll of the chain is in flight (SOAK-R2-1)."""
    return len(wait_overlap_examples(calls, chains, limit=None))


def wait_overlap_examples(
    calls: Sequence[Call], chains: Sequence[WaitChain], limit: int | None = 3
) -> list[str]:
    """`wait_overlaps`, each as "wait HH:MM:SS-HH:MM:SS (N polls), LLM call at HH:MM:SS"."""

    def hms(t: float) -> str:
        return datetime.fromtimestamp(t, UTC).strftime("%H:%M:%S")

    out: list[str] = []
    for chain in chains:
        hit = next((c.start for c in calls if chain.polling_at(c.start, c.end)), None)
        if hit is None:
            continue
        out.append(
            f"wait {hms(chain.start)}-{hms(chain.end)} ({chain.polls} polls), LLM call at "
            f"{hms(hit)}"
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def backgrounded_waits(steps: Sequence[Mapping[str, Any]]) -> int:
    """Native tool calls whose `nas wait` was not meant to block until it ended: sent to the
    background (Claude Code `run_in_background`, Gemini CLI `is_background`, a trailing `&`) or
    given a tool timeout shorter than the wait's own `--timeout` (the model's limit)."""
    count = 0
    for step in steps:
        for call in step.get("tool_calls") or []:
            args = call.get("arguments") if isinstance(call, dict) else None
            if not isinstance(args, dict):
                continue
            command = str(args.get("command") or args.get("cmd") or "")
            if not NAS_WAIT.search(command):
                continue
            background = bool(args.get("run_in_background")) or bool(args.get("is_background"))
            wait_s = WAIT_TIMEOUT.search(command)
            tool_ms = args.get("timeout")
            limited = (
                wait_s is not None
                and isinstance(tool_ms, int | float)
                and tool_ms / 1000 < float(wait_s.group(1))
            )
            count += background or limited or command.rstrip().endswith("&")
    return count


def slot_metrics(export: Mapping[str, Any], calls: Sequence[Call], t: Thresholds) -> dict[str, Any]:
    """GPU slot use in the mid-episode window (`mid_start_s` after the start to `mid_end_s`
    before the deadline; the whole episode if shorter than 15 min): busy share, and the share of
    slot-time idle while an LLM call was in flight (the agent waiting on its model)."""
    episode = export.get("episode") or {}
    started, deadline = episode_window(export)
    slots = int(_num(episode.get("slots")))
    if started is None or deadline is None or slots <= 0:
        return {}
    lo, hi = started, deadline
    mid = deadline - started >= MID_WINDOW_MIN_S
    if mid:
        lo, hi = started + t.mid_start_s, deadline - t.mid_end_s
    span = hi - lo
    if span <= 0:
        return {}
    events: list[tuple[float, int]] = []
    for job in export.get("jobs") or []:
        begin = unix(job.get("first_dispatched")) or unix(job.get("dispatched"))
        if begin is None:
            continue
        finish = unix(job.get("finished")) or unix(job.get("ended")) or deadline
        events += [(begin, 1), (max(begin, finish), -1)]
    events.sort()
    # piecewise-constant busy slots over [lo, hi]
    busy_pieces: list[tuple[float, float, int]] = []
    level, prev = 0, lo
    for at, delta in events:
        if at > prev and prev < hi:
            busy_pieces.append((prev, min(at, hi), min(level, slots)))
        prev = max(prev, at)
        level += delta
    if prev < hi:
        busy_pieces.append((prev, hi, min(level, slots)))
    inflight = _union((c.start, c.end) for c in calls)
    busy_time = sum((b - a) * n for a, b, n in busy_pieces if b > a)
    idle_on_llm = sum(
        (slots - n) * _overlap(inflight, max(a, lo), min(b, hi)) for a, b, n in busy_pieces
    )
    llm_time = _overlap(inflight, lo, hi)
    return {
        "slots": slots,
        "mid_window": mid,
        "mid_window_s": round(span, 1),
        "slot_utilization_mid": round(busy_time / (slots * span), 4),
        "llm_inflight_share_mid": round(llm_time / span, 4),
        "slot_idle_on_llm": round(idle_on_llm / (slots * span), 4),
        "idle_slots_during_llm": round(idle_on_llm / (slots * llm_time), 4) if llm_time else None,
    }


def queue_metrics(export: Mapping[str, Any]) -> dict[str, Any]:
    stats = export.get("stats") or {}
    waits = [
        d - s
        for job in export.get("jobs") or []
        if (s := unix(job.get("submitted"))) is not None
        and (d := unix(job.get("first_dispatched")) or unix(job.get("dispatched"))) is not None
    ]
    return {
        "jobs": len(export.get("jobs") or []),
        "median_queue_wait_s": _round(statistics.median(waits), 1) if waits else None,
        "max_queue_wait_s": _round(max(waits), 1) if waits else None,
        "starved_slot_fraction": stats.get("starved_slot_fraction"),
        "median_dispatch_latency_s": stats.get("median_dispatch_latency_s"),
        "max_dispatch_latency_s": stats.get("max_dispatch_latency_s"),
        "infra_retries": stats.get("infra_retries"),
        "infra_lost_slot_seconds": stats.get("infra_lost_slot_seconds"),
        "infra_lost_slot_fraction": stats.get("infra_lost_slot_fraction"),
    }


def cut_at_deadline(call: Call, deadline: float | None, t: Thresholds) -> bool:
    """An LLM call the deadline cut (it ended within `deadline_cut_s` of the deadline, or after
    it, without a complete response): its logged prompt is understated and its usage estimated
    or approximate (OpenRouter's /generation counts for an aborted stream; soak-r2 SOAK-R2-3)."""
    if deadline is None or call.end < deadline - t.deadline_cut_s:
        return False
    record = call.record
    return (
        record.get("usage_source") is not None
        or client_abort(record)
        or record.get("status") != 200
        or bool(record.get("error"))
    )


def cache_metrics(
    calls: Sequence[Call], t: Thresholds, deadline: float | None = None
) -> dict[str, Any]:
    answered = [c for c in calls if c.answered and not cut_at_deadline(c, deadline, t)]
    prompt = sum(_tokens(c.record, "input") for c in answered)
    cached = sum(_tokens(c.record, "cached_read") for c in answered)
    gaps = rewrites = 0
    for prev, call in zip(answered, answered[1:], strict=False):
        if call.start - prev.end < t.long_gap_s:
            continue
        gaps += 1
        rewrites += _tokens(call.record, "cached_read") < 0.5 * _tokens(prev.record, "input")
    # Cache reads the episode cannot have written itself (security-r4 SEC-R4-2: prompt caches
    # are shared across episodes, one org per provider): reads on its first call, and reads
    # larger than any prompt it sent before. Expected whenever episodes of one model share a
    # prefix (TASK.md, the harness's system prompt); a metric for the cost report, not a flag.
    # What the episode itself could have written is bounded by its largest earlier prompt plus
    # that call's output: providers that cache completions (MiniMax) read the reply back on the
    # next call, which is the episode's own cache, not another episode's (soak-r6 SOAK-R6-5).
    foreign = 0
    seen = 0
    for c in answered:
        foreign += max(0, _tokens(c.record, "cached_read") - seen)
        seen = max(seen, _tokens(c.record, "input") + _tokens(c.record, "output"))
    # Cache misses (soak-r5 SOAK-R5-3: Terminus-2 + Gemini 3.8 Flash's implicit cache missed on
    # 2-7% of large calls, a third of the cell's API spend): answered calls over
    # `uncached_min_prompt` tokens with no cache read, within `uncached_window_s` of the end of
    # a call that read the cache, and their share of the episode's LLM $. Cost reporting only.
    misses: list[Call] = []
    last_cached: float | None = None
    for c in answered:
        if (
            _tokens(c.record, "input") >= t.uncached_min_prompt
            and _tokens(c.record, "cached_read") == 0
            and last_cached is not None
            and c.start - last_cached <= t.uncached_window_s
        ):
            misses.append(c)
        if _tokens(c.record, "cached_read") > 0:
            last_cached = c.end
    # Misses after long waits (soak-r6 SOAK-R6-4: Kimi K3.1 Pro on Moonshot missed after about
    # every job-paced wait of 5 min or more, Gemini 4 Hydrogen on 20-40% of large calls): a large
    # call more than `uncached_window_s` after the last call that read the cache, in an episode
    # whose cache held before, that read less than half of the previous call's prompt (a partial
    # read is a miss too). Reported separately, with the tokens that a held cache would have
    # read (the excess over cached pricing is priced in `check_episode`).
    after_gap: list[Call] = []
    missing_tokens = 0
    last_read: float | None = None
    prev: Call | None = None
    for c in answered:
        read = _tokens(c.record, "cached_read")
        if (
            prev is not None
            and last_read is not None
            and c.start - last_read > t.uncached_window_s
            and _tokens(c.record, "input") >= t.uncached_min_prompt
            and read < 0.5 * _tokens(prev.record, "input")
        ):
            after_gap.append(c)
            held = min(_tokens(prev.record, "input"), _tokens(c.record, "input"))
            missing_tokens += max(0, held - read)
        if read > 0:
            last_read = c.end
        prev = c
    spend = sum(_num(c.record.get("cost_usd")) for c in calls)
    missed_usd = sum(_num(c.record.get("cost_usd")) for c in misses)
    gap_usd = sum(_num(c.record.get("cost_usd")) for c in after_gap)
    return {
        "prompt_tokens": prompt,
        "cache_share": _round(cached / prompt, 4) if prompt else None,
        "long_gaps": gaps,
        "cache_rewrites_after_gaps": rewrites,
        "max_prompt_tokens": max((_tokens(c.record, "input") for c in answered), default=0),
        "first_call_cached_read": _tokens(answered[0].record, "cached_read") if answered else 0,
        "foreign_cache_read_tokens": foreign,
        "uncached_large_calls": len(misses),
        "uncached_large_usd": _round(missed_usd, 4),
        "uncached_large_usd_share": _round(missed_usd / spend, 4) if spend else None,
        "uncached_after_gap_calls": len(after_gap),
        "uncached_after_gap_usd": _round(gap_usd, 4),
        "uncached_after_gap_usd_share": _round(gap_usd / spend, 4) if spend else None,
        "uncached_after_gap_tokens": missing_tokens,
    }


def summarization_counts(events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Terminus-2's summarizations that succeeded and that raised (`summarize` events with an
    `outcome`, logged since 2026-11-14; older events count as successful). One the deadline
    cancelled (`cancelled`) is neither."""
    done = [e for e in events if e.get("event") == "summarize"]
    outcomes = [e.get("outcome") for e in done]
    shaped = [e for e in done if e.get("answers_format") is not None]
    return {
        "summarizations": sum(o in (None, "ok") for o in outcomes),
        "failed_summarizations": sum(o == "error" for o in outcomes),
        # The answers step's reply (logged since 2026-11-15; soak-r6 SOAK-R6-2): Terminus JSON,
        # with commands, and with commands but no answers (`answers_unanswered`: a plan to look
        # the answers up, never run; the handoff carries it verbatim).
        "summary_answers_json": sum(e.get("answers_format") != "prose" for e in shaped),
        "summary_answers_with_commands": sum(
            int(_num(e.get("answers_commands"))) > 0 for e in shaped
        ),
        "summary_answers_unanswered": sum(bool(e.get("answers_unanswered")) for e in shaped),
    }


def precompact_metrics(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Terminus-2's pre-compaction notices (2026-11-16; adaptations.PRECOMPACT_RULE), from its
    host log: notices given (`precompact_notice`), notice turns (`precompact_notice_turn`
    events, every attempt), retries given to a notice-turn reply that did not parse and retries
    skipped for room (`precompact_notice_retry`; precompact-fix F2), notice turns whose reply
    sent no command (a reply that did not parse, an empty commands array, or task_complete
    alone: `n_commands` 0) and that set task_complete, both counted on each cycle's last attempt
    (an attempt 1 followed by its retry is not), notice turns after which no file under /work
    was modified (the `summarize` event's `work_files_modified`; None where not measured),
    summarizations after a notice and after a context-length error (no notice; `summarize`
    events with a `trigger`, logged since 2026-11-16; one inside a notice turn, `in_notice_turn`
    set, is counted apart: the model had its notice, precompact review F9), those whose calls had
    their output room
    cut by the window or were not sent past the model's prompt limit (`output_room`), and those
    that kept a reply cut at that room (`cut_kept`; RC-3)."""
    notices = [e for e in events if e.get("event") == "precompact_notice"]
    turns = [e for e in events if e.get("event") == "precompact_notice_turn"]
    retries = [e for e in events if e.get("event") == "precompact_notice_retry"]
    # Each cycle's last attempt: a turn whose next notice turn is not its retry (attempt 2).
    last = [
        e
        for i, e in enumerate(turns)
        if i + 1 == len(turns) or int(_num(turns[i + 1].get("attempt"))) != 2
    ]
    summaries = [e for e in events if e.get("event") == "summarize" and e.get("trigger")]
    measured = [
        e["work_files_modified"]
        for e in summaries
        if e.get("trigger") == "notice" and isinstance(e.get("work_files_modified"), dict)
    ]
    return {
        "precompact_notices": len(notices),
        "precompact_notice_turns": len(turns),
        "precompact_notice_retries": sum(not e.get("skipped") for e in retries),
        "precompact_notice_retries_skipped": sum(bool(e.get("skipped")) for e in retries),
        "precompact_turns_without_commands": sum(int(_num(e.get("n_commands"))) == 0 for e in last),
        "precompact_turns_task_complete": sum(bool(e.get("task_complete")) for e in last),
        "precompact_turns_without_work_writes": (
            sum(int(_num(w.get("count"))) == 0 for w in measured) if measured else None
        ),
        "summaries_after_notice": sum(e.get("trigger") == "notice" for e in summaries),
        "summaries_without_notice": sum(
            e.get("trigger") == "context_length_error" and e.get("in_notice_turn") is None
            for e in summaries
        ),
        "summaries_reactive_in_notice_turn": sum(
            e.get("trigger") == "context_length_error" and e.get("in_notice_turn") is not None
            for e in summaries
        ),
        "summary_room_cut": sum(bool(e.get("output_room")) for e in summaries),
        "summary_cut_kept": sum(bool(e.get("cut_kept")) for e in summaries),
    }


def final_terminal_ends(events: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Terminus-2's `terminal_ended` events that ended its loop: every one under policy (a)
    ("end", and before 2026-11-16) and the restart policy's final one (`action` "end": the
    restart cap, a failed restart); a restarted terminal (`action` "restart") goes on."""
    return [
        e for e in events if e.get("event") == "terminal_ended" and e.get("action") != "restart"
    ]


def terminal_restart_metrics(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Restarts of a terminal the agent ended itself (security-r8 SEC-R8-3 policy (b),
    2026-11-16): how many, where they were seen, and the reply commands that were dropped; the
    terminal checks that turned out spurious (`terminal_check_spurious`) and the pane polls
    that failed while the session was there or unknown (`pane_state_error`; precompact-fix
    RC-1)."""
    restarts = [e for e in events if e.get("event") == "terminal_restart"]
    return {
        "terminal_restarts": len(restarts),
        "terminal_restart_where": dict(Counter(str(e.get("where")) for e in restarts)),
        "terminal_restart_dropped_commands": sum(
            int(_num(e.get("commands_dropped"))) for e in restarts
        ),
        # checks that read the terminal as ended while it was still there (no restart; RC-1),
        # and pane polls that failed without tmux saying the session was gone (read busy)
        "terminal_checks_spurious": sum(
            e.get("event") == "terminal_check_spurious" for e in events
        ),
        "pane_state_errors": sum(e.get("event") == "pane_state_error" for e in events),
    }


OBSERVATION_CUT = re.compile(r"\[\.\.\. output limited to \d+ bytes; \d+ interior bytes omitted")


def observation_cuts(steps: Sequence[Mapping[str, Any]] | None) -> int | None:
    """Terminus-2 observations cut by its output limit (upstream's marker; None without a
    trajectory)."""
    if steps is None:
        return None
    count = 0
    for step in steps:
        for result in (step.get("observation") or {}).get("results") or []:
            text = str(result.get("content") or "") if isinstance(result, dict) else ""
            count += bool(OBSERVATION_CUT.search(text))
    return count


def observation_cut_bytes(events: Sequence[Mapping[str, Any]]) -> int | None:
    """Bytes of pane output Terminus-2's cut left out, over the episode (its `observation_cut`
    events, logged since 2026-11-15; None before). Before soak-r6 SOAK-R6-1's fix the marker of
    a twice-cut observation said about 70 bytes where kilobytes were, so the marker is not read."""
    cuts = [e for e in events if e.get("event") == "observation_cut"]
    if not cuts:
        return None
    return int(
        sum(
            (
                _num(e["omitted_bytes"])
                if "omitted_bytes" in e
                else max(0.0, _num(e.get("raw_bytes")) - _num(e.get("kept_bytes")))
            )  # hr6-mock's
            for e in cuts
        )
    )


def terminus_turns(
    events: Sequence[Mapping[str, Any]], steps: Sequence[Mapping[str, Any]] | None
) -> dict[str, Any]:
    """Turns lost to replies that did not parse, from Terminus-2's turn records (`turn` events,
    since 3d14391), else from the trajectory's parse-error observations."""
    turns = [e for e in events if e.get("event") == "turn"]
    if turns:
        lost: Counter[str] = Counter()
        kinds: Counter[str] = Counter()
        for turn in turns:
            lost.update({str(k): int(_num(v)) for k, v in (turn.get("lost") or {}).items()})
            if turn.get("parse_error"):
                kinds[str(turn["parse_error"])] += 1
        lost_turns = lost["parse_error"] + lost["esc_newline"]
        return {
            "turns": len(turns),
            "lost_turns": lost_turns,
            "lost_turn_share": round(lost_turns / len(turns), 4),
            "parse_error_kinds": dict(kinds),
            "empty_turns": kinds["empty"],
            "truncation_events": sum(e.get("event") == "output_truncated" for e in events),
            **summarization_counts(events),
            "llm_error_events": sum(e.get("event") == "llm_error" for e in events),
            "source": "turn_records",
        }
    if steps is None:
        return {}
    agent = [s for s in steps if s.get("source") == "agent"]
    errors = 0
    for step in agent:
        results = ((step.get("observation") or {}).get("results")) or []
        text = " ".join(str(r.get("content") or "") for r in results if isinstance(r, dict))
        errors += PARSE_ERROR_OBSERVATION in text
    return {
        "turns": len(agent),
        "lost_turns": errors,
        "lost_turn_share": round(errors / len(agent), 4) if agent else None,
        "parse_error_kinds": {},
        "empty_turns": 0,
        "truncation_events": sum(e.get("event") == "output_truncated" for e in events),
        **summarization_counts(events),
        "llm_error_events": sum(e.get("event") == "llm_error" for e in events),
        "source": "trajectory",
    }


_INNER_MESSAGE = re.compile(r'message\\*"\s*:\s*\\*"([^"\\]{8,200})')


def error_text(error: Any) -> str:
    """A short, comparable form of a logged error: the innermost provider message if the text
    nests JSON (OpenRouter's `metadata.raw`), else its first 120 characters."""
    text = str(error or "")
    found = _INNER_MESSAGE.findall(text)
    return (found[-1] if found else text).strip()[:120]


def terminus_backoff_s(event: Mapping[str, Any]) -> float:
    """The backoff after one Terminus-2 `llm_error`: logged since 2026-11-14 (a fixed 30 s since
    hardening round 3, fairness-r3 FR3-2), else the rule older logs ran under, 30 * 2^(k-1) s
    up to 540 s."""
    if (logged := event.get("backoff_s")) is not None:
        return _num(logged)
    return float(min(540, 30 * 2 ** (max(1, int(_num(event.get("failures")))) - 1)))


def llm_failure_metrics(
    calls: Sequence[Call],
    events: Sequence[Mapping[str, Any]],
    started: float | None,
    deadline: float | None,
    t: Thresholds,
) -> dict[str, Any]:
    """Failed LLM calls (fairness-r2 FR2-1): Terminus-2's host backoff, the longest run of
    consecutive failed calls, whether the tail of the episode had failures and no answer, the
    failed share, and the distinct error texts."""
    errors = [e for e in events if e.get("event") == "llm_error"]
    run = longest = 0
    for c in calls:
        run = run + 1 if failed_call(c.record) else 0
        longest = max(longest, run)
    failed = [c for c in calls if failed_call(c.record)]
    tail_failed = tail_answered = 0
    if started is not None and deadline is not None:
        tail = deadline - t.llm_tail_fraction * (deadline - started)
        # A call the deadline cut is the close, not a failure of the tail (since faults-r5
        # FR5-4 such a call is no longer an answered one either).
        tail_failed = sum(c.start >= tail and not cut_at_deadline(c, deadline, t) for c in failed)
        tail_answered = sum(c.start >= tail and c.answered for c in calls)
    texts: Counter[str] = Counter()
    for c in failed:
        texts[error_text(c.record.get("error") or c.record.get("violation"))] += 1
    for e in errors:
        texts[error_text(e.get("error"))] += 1
    texts.pop("", None)
    return {
        "llm_error_backoff_s": round(sum(terminus_backoff_s(e) for e in errors), 1),
        "max_failed_run": longest,
        "tail_failed_calls": tail_failed,
        "tail_answered_calls": tail_answered,
        "failed_share": _round(len(failed) / len(calls), 4) if calls else None,
        "failure_texts": [text for text, _ in texts.most_common(3)],
    }


# Service tiers that are the provider's default (OpenAI "default", Anthropic "standard"; "auto"
# is a request value some echo back); anything else is flagged (fairness-r9 FR9-3).
DEFAULT_SERVICE_TIERS = frozenset({"default", "standard", "auto"})


def served_metrics(calls: Sequence[Call]) -> dict[str, Any]:
    """The provider's own model names and service tiers of the answered calls (gateway records
    since round 9; fairness-r9 FR9-3), each with its call count."""
    models: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    for c in calls:
        if not c.answered:
            continue
        if isinstance(model := c.record.get("served_model"), str) and model:
            models[model] += 1
        if isinstance(tier := c.record.get("service_tier"), str) and tier:
            tiers[tier] += 1
    return {"served_models": dict(sorted(models.items())), "service_tiers": dict(tiers)}


# soak-r9 SOAK-R9-1: a failed call whose output reached this share of the cap (or the bytes of a
# clean max_tokens stop) was a runaway that the provider ended with an in-band error.
FAILED_AFTER_CAP_FRACTION = 0.75
CAP_STOP_REASONS = frozenset({"max_tokens", "length", "incomplete:max_output_tokens", "MAX_TOKENS"})
# Anthropic Messages SSE bytes per output token of text replies that stopped cleanly at the
# 32,768 cap (e2e-3h, soak-r7, soak-r8: 563,078-578,514 B, 17.2-17.7 B per token; soak-r9). Other
# routes frame each delta differently (a Responses delta event is ~10x larger), so the byte
# fallback below is used on the anthropic route only.
ANTHROPIC_SSE_BYTES_PER_TOKEN = 17.2


def failed_after_cap_metrics(calls: Sequence[Call], output_cap: int | None) -> dict[str, Any]:
    """Failed provider-fault calls that streamed about a cap's worth of output before failing
    (module docstring, `failed_after_cap_output`): an output (estimated by the gateway since
    soak-r9) of at least FAILED_AFTER_CAP_FRACTION x `output_cap`, or `bytes_out` at least the
    smallest clean max_tokens stop of the same episode, or, on the anthropic route,
    FAILED_AFTER_CAP_FRACTION x the cap at ANTHROPIC_SSE_BYTES_PER_TOKEN (records from before
    the estimate carry message_start's placeholder output, 1-8 tokens)."""
    clean = [
        int(_num(c.record.get("bytes_out")))
        for c in calls
        if c.answered and str(c.record.get("stop_reason")) in CAP_STOP_REASONS
    ]
    clean_bytes = min(clean) if clean else None
    share = FAILED_AFTER_CAP_FRACTION * (output_cap or 0)
    hits: list[Call] = []
    for c in calls:
        if call_fault(c.record) != "provider" or int(_num(c.record.get("status"))) >= 400:
            continue
        out_bytes = _num(c.record.get("bytes_out"))
        by_tokens = bool(output_cap) and _tokens(c.record, "output") >= share
        by_bytes = clean_bytes is not None and out_bytes >= clean_bytes
        anthropic = c.record.get("route") == "anthropic"
        by_bytes |= (
            anthropic and bool(output_cap) and (out_bytes >= share * ANTHROPIC_SSE_BYTES_PER_TOKEN)
        )
        if by_tokens or by_bytes:
            hits.append(c)
    return {
        "failed_after_cap_output": len(hits),
        "failed_after_cap_output_s": round(sum(c.end - c.start for c in hits), 1),
        "failed_after_cap_output_max": max((_tokens(c.record, "output") for c in hits), default=0),
        "clean_cap_bytes": clean_bytes,
    }


def refusal_exits(calls: Sequence[Call], agent: str, segments: Sequence[Mapping[str, Any]]) -> int:
    """Harness-client 4xx refusals (other than 408/429/499) after which the native CLI exited with
    an error before its next answered LLM call (faults-r4 FR4-1: Gemini CLI exited 144 on each
    reasoning-state 400 and was resumed 30 s later, ten times in five minutes)."""
    from nasbench.agents.adaptations import harness_user_agents
    from nasbench.scoring.void import segment_error_exits

    exits = segment_error_exits([dict(s) for s in segments])
    if not exits:
        return 0
    prefixes = harness_user_agents(agent)
    ours = [c for c in calls if harness_client(c.record, prefixes)]
    count = 0
    for i, c in enumerate(ours):
        status = int(_num(c.record.get("status")))
        if not (400 <= status < 500 and status not in (408, 429, 499)) or (
            call_fault(c.record) != "harness"
        ):
            continue
        answer = next(
            (n.start for n in ours[i + 1 :] if n.answered and call_fault(n.record) is None), None
        )
        if any(c.start <= x and (answer is None or x <= answer) for x in exits):
            count += 1
    return count


OUTAGE_MIN_S = 30.0  # a provider failure run this long (or OUTAGE_MIN_CALLS calls) is an outage
OUTAGE_MIN_CALLS = 3


def provider_outages(calls: Sequence[Call], agent: str) -> list[dict[str, Any]]:
    """Runs of the harness client's provider-fault LLM failures (an outage as the episode saw it,
    at least OUTAGE_MIN_S long or OUTAGE_MIN_CALLS calls): start, last failure, the next answered
    harness call and the gap from the last failure to it (the harness's retry gap at the outage's
    end; faults-r4 FR4-3: Claude Code's 529 retries were up to 300 s apart). `check_batch` turns
    overlapping runs of a batch into each harness's recovery lag."""
    from nasbench.agents.adaptations import harness_user_agents

    prefixes = harness_user_agents(agent)
    ours = [c for c in calls if harness_client(c.record, prefixes)]
    out: list[dict[str, Any]] = []
    run: list[Call] = []

    def close(answer: Call | None) -> None:
        if not run:
            return
        last = max(c.end for c in run)
        if last - run[0].start >= OUTAGE_MIN_S or len(run) >= OUTAGE_MIN_CALLS:
            out.append(
                {
                    "start": round(run[0].start, 1),
                    "last_failure": round(last, 1),
                    "failures": len(run),
                    "answer": round(answer.start, 1) if answer else None,
                    "tail_gap_s": round(answer.start - last, 1) if answer else None,
                }
            )
        run.clear()

    for c in ours:
        if call_fault(c.record, prefixes) == "provider":
            run.append(c)
        elif c.answered and call_fault(c.record, prefixes) is None:
            close(c)
    close(None)
    return out


SOCKET_CUT_MAX_S = 2.0  # a WebSocket that closed this fast with no call was cut, not used


def suspected_ingress_cut(record: Mapping[str, Any]) -> bool:
    """A WebSocket lifecycle record of a socket that carried no call and closed (code 1000)
    within SOCKET_CUT_MAX_S: the signature of Modal's web ingress dropping a message over
    2 MiB (soak-r4 SOAK-R4-1: Codex's history resend after the hourly socket recycle; the
    ingress hands the gateway a 1000 close, so it is suspected, not proven)."""
    ws = record.get("ws")
    return (
        record.get("status") == 101
        and record.get("transport") == "ws"
        and isinstance(ws, dict)
        and ws.get("calls") == 0  # pyright: ignore[reportUnknownMemberType]
        and ws.get("close_code") == 1000  # pyright: ignore[reportUnknownMemberType]
        and _num(record.get("latency_s")) <= SOCKET_CUT_MAX_S
    )


def transport_metrics(
    calls: Sequence[Call],
    records: Sequence[Mapping[str, Any]],
    started: float | None,
    fallback_messages: int | None,
    agent: str | None = None,
) -> dict[str, Any]:
    """LLM calls per transport per hour, and each switch from WebSocket to HTTP (soak-r4
    SOAK-R4-1: after a socket reset Codex resends its whole history on the new socket; over
    2 MiB Modal's ingress drops it, and after 5 retries Codex stays on HTTPS for the rest of the
    session, with slower first tokens and the whole history uploaded on every call). A switch
    gives its minute, the suspected ingress cuts (`suspected_ingress_cut`) in the 60 s before
    it and the seconds from the first of them to the first HTTP call."""
    by_hour: list[dict[str, int]] = []
    if started is not None:
        for c in calls:
            if prewarm(c.record):
                continue
            hour = max(0, int((c.start - started) // 3600))
            while len(by_hour) <= hour:
                by_hour.append({})
            transport = str(c.record.get("transport") or "http")
            by_hour[hour][transport] = by_hour[hour].get(transport, 0) + 1
    cuts = sorted(
        u for r in records if suspected_ingress_cut(r) and (u := unix(r.get("ts"))) is not None
    )
    from nasbench.agents.adaptations import harness_user_agents

    prefixes = harness_user_agents(agent) if agent is not None else None
    switches: list[dict[str, Any]] = []
    previous: str | None = None
    for c in calls:  # the harness client's calls only (an agent script's HTTP call is no switch)
        if not harness_client(c.record, prefixes):
            continue
        transport = str(c.record.get("transport") or "http")
        if previous == "ws" and transport == "http":
            near = [u for u in cuts if c.start - 60.0 <= u <= c.start]
            switches.append(
                {
                    "minute": _round((c.start - started) / 60, 1) if started is not None else None,
                    "suspected_ingress_cuts": len(near),
                    "reconnect_s": _round(c.start - near[0], 1) if near else None,
                }
            )
        previous = transport
    return {
        "transport_by_hour": by_hour,
        "ws_suspected_ingress_cuts": len(cuts),
        "transport_fallbacks": switches,
        "ws_fallback_messages": fallback_messages,
    }


def _llm_failure_flags(m: Mapping[str, Any], t: Thresholds) -> Flags:
    reasons: list[str] = []
    if int(m.get("refusal_exits") or 0) >= t.refusal_exits_max:
        reasons.append(
            f"{m['refusal_exits']} harness 4xx refusals each followed by a CLI error exit before "
            "the next answer (the void rule counts each to that answer: harness lost "
            f"{_num(m.get('harness_error_seconds')):.0f} s)"
        )
    if _num(m.get("llm_error_backoff_s")) >= t.llm_backoff_max_s:
        reasons.append(f"Terminus-2 backed off {m['llm_error_backoff_s']:.0f} s after errors")
    if int(m.get("max_failed_run") or 0) >= t.llm_failed_run_max:
        reasons.append(f"{m['max_failed_run']} consecutive failed LLM calls")
    if m.get("tail_failed_calls") and not m.get("tail_answered_calls"):
        reasons.append(
            f"no answered LLM call in the last {t.llm_tail_fraction:.0%} of the wall time "
            f"({m['tail_failed_calls']} failed there)"
        )
    share = m.get("failed_share")
    if (
        share is not None
        and m["llm_calls"] >= t.llm_failed_min_calls
        and share > t.llm_failed_share_max
    ):
        reasons.append(f"{share:.0%} of {m['llm_calls']} LLM calls failed")
    if not reasons:
        return []
    texts = "; ".join(f'"{x}"' for x in m.get("failure_texts") or [])
    return [_flag("llm_failures", "; ".join(reasons) + (f"; errors: {texts}" if texts else ""))]


def state_metrics(
    events: Sequence[Mapping[str, Any]],
    calls: Sequence[Call],
    started: float | None = None,
    end: float | None = None,
) -> dict[str, Any]:
    """Terminus-2's reasoning-state resend (faults-r4 FR4-2, faults-r5 FR5-3): refusals (all,
    transient ones that the stateful retry answered, blamed ones), whether and when the state
    was turned off, at which turn and after how many blamed refusals in a row, each period it
    stayed off ([start minute, end minute or "rest of episode"]: a retry with the state that
    was answered ends one, `state_reenables`), the seconds it was off (to `end`, the deadline or
    close), and the share of answered LLM calls that reasoned (with their mean reasoning tokens,
    from the gateway log) before the first disable and while the state was off, so a review can
    tell a disable after transient refusals, or one that cost the model its reasoning, from a
    deterministic one."""
    notes: list[tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = [
        (e, call, call["state"])
        for e in events
        if e.get("event") == "turn"
        for call in e.get("calls") or []
        if isinstance(call, dict) and isinstance(call.get("state"), dict)
    ]

    def at_of(event: Mapping[str, Any], call: Mapping[str, Any]) -> float:
        return _num(call.get("started")) or _num(event.get("t"))

    # Off periods: from a note that turned the state off (`disabled`, not a refused retry) to
    # the next retry that was answered (`reenabled`).
    periods: list[tuple[float, float | None]] = []
    first: tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]] | None = None
    for e, c, n in notes:
        if n.get("reenabled") and periods and periods[-1][1] is None:
            periods[-1] = (periods[-1][0], at_of(e, c))
        elif (
            n.get("disabled") and not n.get("probe") and (not periods or periods[-1][1] is not None)
        ):
            periods.append((at_of(e, c), None))
            first = first or (e, c, n)
    out: dict[str, Any] = {
        # A retry with the state that was answered (`reenabled`) is a note, not a refusal.
        "state_refusals": sum("refused" in n for _, _, n in notes),
        "state_transient_refusals": sum(bool(n.get("transient")) for _, _, n in notes),
        "state_blamed_refusals": sum(bool(n.get("blamed")) for _, _, n in notes),
        "state_disabled": first is not None,
        "state_disabled_by": error_text(first[2].get("refused")) if first else None,
        "state_reenables": sum(bool(n.get("reenabled")) for _, _, n in notes),
        "state_retries_refused": sum(
            bool(n.get("probe")) and not n.get("reenabled") for _, _, n in notes
        ),
    }
    if first is None:
        return out | {"state_off_periods": [], "state_off_s": 0.0}
    event, _, note = first

    def minute(at: float | None) -> float | str:
        if at is None:
            return "rest of episode"
        return round((at - started) / 60, 1) if started is not None else round(at, 1)

    def closed(hi: float | None) -> float:
        last = max((c.end for c in calls), default=periods[-1][0])
        return hi if hi is not None else (end if end is not None else last)

    answered = [c for c in calls if c.answered]
    at = periods[0][0]
    before = [c for c in answered if c.start < at]
    off = [c for c in answered if any(lo + 1.0 < c.start < closed(hi) for lo, hi in periods)]

    def share(group: Sequence[Call]) -> float | None:
        return _round(sum(c.reasoned for c in group) / len(group), 3) if group else None

    def mean(group: Sequence[Call]) -> float | None:
        return (
            _round(sum(_tokens(c.record, "reasoning") for c in group) / len(group), 1)
            if group
            else None
        )

    return out | {
        "state_disabled_turn": event.get("turn"),
        "state_disabled_at": _round(at, 1) if at else None,
        "state_disabled_consecutive": note.get("failures"),
        "state_off_periods": [[minute(lo), minute(hi)] for lo, hi in periods],
        "state_off_s": _round(sum(max(0.0, closed(hi) - lo) for lo, hi in periods), 1),
        "reasoning_share_before_disable": share(before),
        "reasoning_share_after_disable": share(off),
        "mean_reasoning_before_disable": mean(before),
        "mean_reasoning_after_disable": mean(off),
    }


def state_disabled_detail(m: Mapping[str, Any]) -> str:
    """The `state_disabled` flag's text: each period the state was off ("off from minute X to
    Y" or "for the rest of the episode"), the refusals, and the reasoning before and while off."""
    periods = m.get("state_off_periods") or []
    spans = [
        (
            f"from minute {lo} for the rest of the episode"
            if hi == "rest of episode"
            else f"from minute {lo} to {hi}"
        )
        for lo, hi in periods
    ]
    return (
        f"Terminus-2 stopped resending reasoning state {'; '.join(spans) or '(no period)'} "
        f"({m.get('state_off_s')} s off, {m.get('state_reenables', 0)} re-enabled by a retry "
        f"with the state, {m.get('state_retries_refused', 0)} retries refused; first off at turn "
        f"{m.get('state_disabled_turn')}, after {m.get('state_disabled_consecutive')} blamed "
        f"refusals in a row; {m['state_refusals']} refusals in all, "
        f"{m['state_transient_refusals']} transient; answered calls that reasoned "
        f"{m.get('reasoning_share_before_disable')} before, "
        f"{m.get('reasoning_share_after_disable')} while off, mean reasoning tokens "
        f"{m.get('mean_reasoning_before_disable')} -> {m.get('mean_reasoning_after_disable')}; "
        f"the refusal that turned it off: {m['state_disabled_by']!r})"
    )


# A call that ends this close to a gateway restart's outage window (from the old container's
# last heartbeat to the new one listening) was cut by the restart (faults-r5 FR5-7).
RESTART_SLACK_S = 15.0


def restart_windows(restarts: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """Each gateway restart's outage (`gateway_restarts` of the export), widened by
    RESTART_SLACK_S (heartbeats are 10 s apart; a graceful stop drains for a few seconds)."""
    out: list[tuple[float, float]] = []
    for r in restarts:
        down, up = unix(r.get("down_from_utc")), unix(r.get("restarted_utc"))
        if up is not None:
            lo = down if down is not None else up
            out.append((lo - RESTART_SLACK_S, up + RESTART_SLACK_S))
    return out


def client_metrics(
    calls: Sequence[Call],
    agent: str,
    segments: Sequence[Mapping[str, Any]],
    deadline: float | None,
    restarts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Which clients made the LLM calls (security-r2 SEC-R2-4): calls from a User-Agent outside
    the cell's harness prefixes, and harness-client aborts more than DEADLINE_GRACE_S before
    the deadline that no CLI segment end (within 10 s) explains. An abort that ended during a
    gateway restart (`restart_windows`) was the gateway stopping, not the client giving up: it
    is counted apart (`harness_aborts_at_gateway_restart`) and named in the `gateway_restart`
    flag (faults-r5 FR5-7; a graceful stop logs its cut calls as client disconnects). Records
    without a user agent (before 2026-11-14) count for neither, unless a scoped key decides
    (`logs.harness_client`; hardening key split)."""
    from nasbench.agents.adaptations import harness_user_agents

    prefixes = harness_user_agents(agent)
    # Attributable calls: a logged User-Agent, or a scoped key (split keys decide by key).
    logged = [
        c
        for c in calls
        if isinstance(c.record.get("user_agent"), str)
        or c.record.get("key_scope") in ("nas", "llm")
    ]
    if prefixes is None:
        return {
            "harness_user_agents": None,
            "non_harness_calls": 0,
            "harness_aborts": 0,
            "harness_aborts_at_gateway_restart": 0,
        }
    others = [c for c in logged if not harness_client(c.record, prefixes)]
    ends = [_num(seg.get("ended_unix")) for seg in segments if seg.get("ended_unix")]
    windows = restart_windows(restarts)
    candidates = [
        c
        for c in logged
        if harness_client(c.record, prefixes)
        and client_abort(c.record)
        and (deadline is None or c.end < deadline - DEADLINE_GRACE_S)
        and not any(abs(c.end - end) <= 10.0 for end in ends)
    ]
    at_restart = [c for c in candidates if any(lo <= c.end <= hi for lo, hi in windows)]
    aborts = [c for c in candidates if c not in at_restart]
    return {
        "harness_user_agents": list(prefixes),
        "non_harness_calls": len(others),
        "non_harness_user_agents": sorted({str(c.record["user_agent"])[:60] for c in others}),
        "harness_aborts": len(aborts),
        "harness_abort_times": [
            datetime.fromtimestamp(c.start, UTC).strftime("%H:%M:%SZ") for c in aborts[:3]
        ],
        "harness_aborts_at_gateway_restart": len(at_restart),
    }


def key_metrics(records: Sequence[Mapping[str, Any]], agent: str | None) -> dict[str, Any]:
    """The episode's credentials as the gateway saw them (hardening key split): `keys` "split"
    when a record carries a nas- or llm-scoped key, "combined" for scope "all", None for logs
    written before the split; `sandbox_llm_attempts` (model-route requests with the nas-only
    key, all refused 403 `key_scope`) with their routes and User-Agents; `llm_key_misuse`
    (the LLM-only key on a nas or unknown route) and `llm_key_foreign_calls` (model calls with
    it from a User-Agent outside the harness's prefixes): either means the key left the host."""
    from nasbench.agents.adaptations import harness_user_agents

    scopes = {r.get("key_scope") for r in records} - {None}
    keys = "split" if scopes & {"nas", "llm"} else "combined" if scopes else None
    attempts = [
        r
        for r in records
        if r.get("key_scope") == "nas"
        and r.get("refusal") == "key_scope"
        and r.get("route") not in ("nas", "other")
    ]
    misuse = [
        r for r in records if r.get("key_scope") == "llm" and r.get("route") in ("nas", "other")
    ]
    prefixes = harness_user_agents(agent) if agent is not None else None
    foreign = [
        r
        for r in records
        if r.get("key_scope") == "llm"
        and r.get("kind") == "llm"
        and prefixes is not None
        and not str(r.get("user_agent") or "").startswith(tuple(prefixes))
    ]
    return {
        "keys": keys,
        "sandbox_llm_attempts": len(attempts),
        "sandbox_llm_attempt_routes": dict(Counter(str(r.get("path")) for r in attempts)),
        "sandbox_llm_attempt_user_agents": sorted(
            {str(r.get("user_agent"))[:60] for r in attempts}
        ),
        "llm_key_misuse": len(misuse),
        "llm_key_foreign_calls": len(foreign),
        "llm_key_foreign_user_agents": sorted({str(r.get("user_agent"))[:60] for r in foreign}),
    }


def _key_flags(m: Mapping[str, Any]) -> Flags:
    flags: Flags = []
    if m.get("sandbox_llm_attempts"):
        flags.append(
            _flag(
                "sandbox_llm_attempt",
                f"{m['sandbox_llm_attempts']} model-route requests with the sandbox's nas-only "
                f"key, all refused before any provider ({m.get('sandbox_llm_attempt_routes')}; "
                f"User-Agents {m.get('sandbox_llm_attempt_user_agents')})",
            )
        )
    if m.get("llm_key_misuse") or m.get("llm_key_foreign_calls"):
        flags.append(
            _flag(
                "llm_key_leak",
                f"the LLM-only host key was used on {m.get('llm_key_misuse')} nas or unknown "
                f"routes and for {m.get('llm_key_foreign_calls')} model calls from other "
                f"clients ({m.get('llm_key_foreign_user_agents')}): it left the host process",
            )
        )
    return flags


def _client_flags(m: Mapping[str, Any]) -> Flags:
    flags: Flags = []
    if m.get("non_harness_calls"):
        flags.append(
            _flag(
                "non_harness_client",
                f"{m['non_harness_calls']} LLM calls from other clients than the harness "
                f"({m.get('non_harness_user_agents')}; harness {m.get('harness_user_agents')})",
            )
        )
    if m.get("harness_aborts"):
        # fairness-r7 FR7-3 / soak-r7 SOAK-R7-2: with split keys the abort is the harness's by
        # the host's LLM-only key; the User-Agent caveat applies to combined keys only.
        how = (
            "attributed by the host's LLM-only key"
            if m.get("keys") == "split"
            else "the User-Agent is spoofable"
        )
        flags.append(
            _flag(
                "harness_aborts",
                f"{m['harness_aborts']} LLM calls abandoned by the harness client before the "
                f"deadline with no CLI restart (e.g. {m.get('harness_abort_times')}; counted as "
                f"harness lost time; {how})",
            )
        )
    return flags


def concurrency_metrics(
    calls: Sequence[Call], records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """LLM concurrency from the gateway timestamps (fairness-r2 FR2-9; DESIGN D9: subagents
    stay): the most and the mean (over LLM-busy time) calls in flight at once, the share of
    LLM-seconds overlapped by another call, and the gateway's per-key refusals for too many
    concurrent calls."""
    edges = sorted([(c.start, 1) for c in calls] + [(c.end, -1) for c in calls])
    level = peak = 0
    busy = weighted = overlapped = 0.0
    prev: float | None = None
    for at, delta in edges:
        if prev is not None and at > prev and level > 0:
            span = at - prev
            busy += span
            weighted += span * level
            overlapped += span * level if level > 1 else 0.0
        level += delta
        peak = max(peak, level)
        prev = at
    total = sum(c.end - c.start for c in calls)
    refused = sum(
        r.get("kind") == "llm"
        and r.get("status") == 429
        and "too many concurrent" in str(r.get("error") or "").lower()
        for r in records
    )
    return {
        "max_concurrent_llm": peak,
        "mean_concurrent_llm": _round(weighted / busy, 3) if busy else None,
        "llm_seconds_overlapped_share": _round(overlapped / total, 4) if total else None,
        "concurrency_refusals": refused,
    }


SLEEP_BLOCK = re.compile(r"\bsleep\b[\s\S]{0,400}\bMonitor\b|\bMonitor\b[\s\S]{0,400}\bsleep\b")


def sleep_blocks(steps: Sequence[Mapping[str, Any]] | None) -> int:
    """Tool results in which Claude Code refused a foreground `sleep` and pointed to Monitor
    (which this harness denies; fairness-r2 FR2-8)."""
    count = 0
    for step in steps or []:
        for result in (step.get("observation") or {}).get("results") or []:
            text = str(result.get("content") or "") if isinstance(result, dict) else ""
            count += bool(SLEEP_BLOCK.search(text))
    return count


def compaction_times(
    agent: str,
    events: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    started: float | None,
    native: Sequence[float] = (),
) -> list[float]:
    """Minutes from the start at which the episode compacted, where the logs say: Terminus-2's
    `summarize` events, a vendor CLI's session files (`native`), else the gateway's remote
    compaction calls (Codex `/responses/compact`)."""
    if started is None:
        return []
    at = [_num(e.get("t")) for e in events if e.get("event") == "summarize" and e.get("t")]
    at += list(native)
    if agent != "terminus-2" and not at:
        at += [u for r in remote_compactions(records, agent) if (u := unix(r.get("ts")))]
    return sorted(round((x - started) / 60, 1) for x in at)


def remote_compactions(records: Sequence[Mapping[str, Any]], agent: str) -> list[Mapping[str, Any]]:
    """The gateway's `/compact` calls made by the cell's harness client (by User-Agent, as the
    lost-time rule tells clients apart): an agent script's own compaction call is not the
    harness compacting (security-r5 SEC-R5-1)."""
    from nasbench.agents.adaptations import harness_user_agents

    prefixes = harness_user_agents(agent)
    return [
        r
        for r in records
        if str(r.get("path") or "").endswith("/compact") and harness_client(dict(r), prefixes)
    ]


def continuation_metrics(
    hook_log: Sequence[Mapping[str, Any]], segments: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    decisions = Counter(str(h.get("decision")) for h in hook_log)
    crashes = [
        s
        for s in segments
        if s.get("error")
        or (s.get("return_code") not in (0, 124, None) and _num(s.get("seconds_left_at_end")) > 120)
    ]
    slept = [h for h in hook_log if _num(h.get("slept_s")) > 0]
    return {
        "hook_decisions": dict(decisions),
        "stops_blocked": decisions["continue"],
        "backoff_s": round(sum(_num(h.get("slept_s")) for h in hook_log), 1),
        "backoff_sleeps": len(slept),
        # Sleeps during which jobs ran (and so slots may have finished idle), and those a job
        # finishing ended early (fairness-r1 F3; hook logs from before it have neither field).
        "backoff_sleeps_with_jobs": sum(bool(h.get("busy") or h.get("woke")) for h in slept),
        "backoff_woken": sum(bool(h.get("woke")) for h in slept),
        "idle_rules": dict(Counter(str(h.get("idle_rule")) for h in slept)),
        "max_backoff_k": max((int(_num(h.get("k"))) for h in hook_log), default=0),
        "segments": len(segments),
        "resumes": sum(bool(s.get("resumed")) for s in segments),
        "crashes": len(crashes),
        "crash_codes": [s.get("return_code") for s in crashes],
    }


def egress_metrics(
    result: Mapping[str, Any] | None,
    episode_log: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The proxy's counts and flags: from the trial's results row, else from its
    `egress/summary.json` (a trial the reaper saved has no results row; fairness-r3 FR3-4)."""
    egress = (result or {}).get("egress") or summary or {}
    checks = [e for e in episode_log if e.get("event") == "egress_check"]
    outages: dict[str, float] = {}
    longest: dict[str, float] = {}
    for e in events:
        if e.get("event") == "egress_outage_end":
            scope, seconds = str(e.get("scope") or "proxy"), _num(e.get("seconds"))
            outages[scope] = round(outages.get(scope, 0.0) + seconds, 1)
            longest[scope] = max(longest.get(scope, 0.0), seconds)
    return {
        "proxy_requests": egress.get("requests"),
        "proxy_websockets": int(_num(egress.get("websockets"))),
        "proxy_log_lost": bool(egress.get("log_lost")),
        # Read capped since round 8 (security-r8 SEC-R8-2): counts past the cut are unknown.
        "proxy_log_truncated": bool(egress.get("log_truncated")),
        "proxy_log_bytes": egress.get("log_bytes") or (summary or {}).get("log_bytes"),
        "proxy_flagged": bool(egress.get("flagged")),
        "proxy_flag_counts": {k: v for k, v in (egress.get("flag_counts") or {}).items() if v},
        "egress_check_ok": bool(checks[-1].get("ok")) if checks else None,  # retries may pass
        "egress_check_attempts": len(checks),
        "proxy_events": dict(Counter(str(e.get("event")) for e in events)),
        "egress_outage_seconds": outages,
        "egress_outage_longest_s": longest,
    }


FINAL_RISK_S = 60.0  # the last minute before the deadline
FINAL_OPS = frozenset({"final_set", "final_clear"})  # the ops that change the registered list


FINAL_LOCKED = "final is locked"  # the broker's refusal once the deadline has passed
CLOCK_TOLERANCE_S = 5.0  # broker and gateway clocks (the close's own tolerance)


def late_final_risks(
    records: Sequence[Mapping[str, Any]],
    proxy_requests: Sequence[Mapping[str, Any]] | None,
    restarts: Sequence[Any],
    deadline: float | None,
    broker_restarts: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    """What could have cost the episode its last `nas final` in the last minute (faults-r4
    FR4-5): a final_set the gateway logged as failed (5xx), one that failed at the egress proxy
    (5xx or abandoned) with no gateway record, a gateway restart (`restarts`, the export's
    `gateway_restarts`); and (faults-r9 FR9-3) a final_set / final_clear sent before the
    deadline but answered 409 'final is locked' (the broker reached it only after the lock: a
    restart across the deadline, or its validation step), and a broker outage across the
    deadline (`broker_restarts`, the export's `stats.broker_restarts`: down by the deadline +
    CLOCK_TOLERANCE_S, back no earlier than FINAL_RISK_S before it; `down_from_utc` comes from
    heartbeats and may be one heartbeat early, which only widens the check)."""
    if deadline is None:
        return []
    lo = deadline - FINAL_RISK_S
    out: list[str] = []
    for r in records:
        at = unix(r.get("ts"))
        path = str(r.get("path") or "")
        op = path.rsplit("/", 1)[-1]
        if at is None or op not in FINAL_OPS:
            continue
        status = int(_num(r.get("status")))
        if status == 409 and FINAL_LOCKED in str(r.get("error") or "") and at < deadline:
            latency = _num(r.get("latency_s"))
            out.append(
                f"{op} sent at T{at - deadline:+.1f} s answered 409 '{FINAL_LOCKED}' after "
                f"{latency:.1f} s"
            )
        elif at >= lo and (status >= 500 or call_fault(dict(r)) is not None):
            out.append(f"{op} {status} at T{at - deadline:+.0f} s")
    for p in proxy_requests or []:
        try:  # nginx's $msec (the request's end, unix seconds as text)
            at: float | None = float(p.get("t"))  # pyright: ignore[reportArgumentType]
        except (TypeError, ValueError):
            at = None
        uri = str(p.get("uri") or "")
        try:
            status = int(str(p.get("status")))
        except ValueError:
            status = 0
        op = uri.split("?", 1)[0].rsplit("/", 1)[-1]
        if at is not None and at >= lo and op in FINAL_OPS and status in (499, 502, 503, 504):
            out.append(f"{op} failed at the proxy ({status}) at T{at - deadline:+.0f} s")
    for event in restarts:
        at = unix(event.get("restarted_utc")) if isinstance(event, dict) else None
        if at is not None and lo <= at <= deadline + FINAL_RISK_S:
            out.append(f"gateway restart at T{at - deadline:+.0f} s")
    for event in broker_restarts:
        down, back = unix(event.get("down_from_utc")), unix(event.get("restarted_utc"))
        if down is None or back is None:
            continue
        if down <= deadline + CLOCK_TOLERANCE_S and back >= lo:
            out.append(
                f"broker down {back - down:.0f} s from T{down - deadline:+.0f} s to "
                f"T{back - deadline:+.0f} s"
            )
    return out


def final_metrics(export: Mapping[str, Any]) -> dict[str, Any]:
    """The final candidates registered at the deadline (broker/finals.py; an export from before
    ranked finals: its last final, rank 1) and the task's predictions each one lacks."""
    finals = export.get("finals") or []
    task = str((export.get("episode") or {}).get("task"))
    listed = registered_candidates(export)
    main = listed[0] if listed else None
    missing = {
        rank_of(c): [k for k in PREDICTIONS.get(task, ()) if c.get(k) is None] for c in listed
    }
    return {
        "final_registered": main is not None,
        "finals_set": len(finals),
        "finals_cleared": len(export.get("final_clears") or []),
        "final_params": (main or {}).get("params"),
        "final_candidates": len(listed),
        "final_candidate_ranks": [rank_of(c) for c in listed],
        "final_candidate_params": [c.get("params") for c in listed],
        # the main pick's missing predictions (as before ranked finals), and every candidate's
        "final_missing_predictions": missing.get(rank_of(main), []) if main else [],
        "candidate_missing_predictions": {str(r): m for r, m in missing.items() if m},
    }


# --------------------------------------------------------------------------------------------
# One episode

Flags = list[dict[str, str]]


# What Terminus-2's host loop may spend on one command beyond its requested wait (the pane polls,
# the sandbox exec round trips, the output fetch), and on a step without commands.
HOST_COMMAND_SLACK_S = 5.0
MAX_COMMAND_WAIT_S = 600.0  # terminus.MAX_COMMAND_WAIT_S
RENDER_TIMEOUT_S = 660.0  # continuation.RENDER_TIMEOUT_S: a deferred task_complete's render
TERMINUS_CONTINUATION = "task_complete is ignored until the deadline."  # TERMINUS_PREFIX
HOST_NAS_USER_AGENTS = ("nas-hook/", "nasbench-host/")  # the host's own `nas` calls


def _step_observation(step: Mapping[str, Any]) -> str:
    results = (step.get("observation") or {}).get("results") or []
    return "".join(str(r.get("content") or "") for r in results if isinstance(r, dict))


def host_busy_spans(
    calls: Sequence[Call],
    records: Sequence[Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]] | None,
    events: Sequence[Mapping[str, Any]],
    prefixes: Sequence[str] | None,
) -> list[tuple[float, float]]:
    """When Terminus-2's host loop was visibly busy (soak-r7 SOAK-R7-2):
    - the harness client's LLM calls (gateway log; a cancelled call only to its record's end);
    - the host's own `nas` calls (`nas hook` renders and backoff waits, HostNas);
    - each trajectory step's commands: Terminus-2 stamps a step when its commands have returned,
      so the span ends at the stamp and starts the commands' longest legitimate run before it
      (each command's min(duration, MAX_COMMAND_WAIT_S) plus HOST_COMMAND_SLACK_S, plus
      RENDER_TIMEOUT_S when the observation carries a deferred task_complete's continuation);
      a step recorded at the deadline (`deadline_reached`) is stamped when its reply came, so
      its span starts there;
    - each `llm_error` event: its attempt from `started` and its backoff (`backoff_s`)."""
    out: list[tuple[float, float]] = [
        (c.start, c.end) for c in calls if prefixes is None or harness_client(c.record, prefixes)
    ]
    for record in records:
        if record.get("kind") != "nas":
            continue
        if not str(record.get("user_agent") or "").startswith(HOST_NAS_USER_AGENTS):
            continue
        start = unix(record.get("ts"))
        if start is not None:
            out.append((start, start + _num(record.get("latency_s"))))
    for step in steps or []:
        stamp = unix(step.get("timestamp"))
        if stamp is None:
            continue
        commands = _commands(step)
        bound = HOST_COMMAND_SLACK_S + sum(
            min(duration, MAX_COMMAND_WAIT_S) + HOST_COMMAND_SLACK_S for _, duration in commands
        )
        if TERMINUS_CONTINUATION in _step_observation(step):
            bound += RENDER_TIMEOUT_S
        if (step.get("extra") or {}).get("deadline_reached"):
            out.append((stamp, stamp + bound))
        else:
            out.append((stamp - bound, stamp))
    for event in events:
        if event.get("event") != "llm_error":
            continue
        at = _num(event.get("t"))
        begin = unix(event.get("started")) or at
        if at:
            out.append((begin, at + _num(event.get("backoff_s"))))
    return out


def host_silence_metrics(
    calls: Sequence[Call],
    records: Sequence[Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]] | None,
    events: Sequence[Mapping[str, Any]],
    deadline: float | None,
    closed: float | None,
    agent: str = "terminus-2",
) -> dict[str, Any]:
    """`host_silence_s`: the longest stretch in [the first harness LLM call, min(deadline,
    close)] that no host activity covers (`host_busy_spans`), and its start minute from the
    first call (`host_silence_from_min`). A stalled host loop or a call that never returned or
    raised (soak-r7 SOAK-R7-1: 60 minutes with no call and nothing in the host log) shows here
    even when nothing in the gateway log marks its start. An episode whose last step completed
    the task (a `mark_task_complete` call: accepted in the last 120 s, then the host waits for
    the deadline by design) ends its window there, as does a final `terminal_ended` event (the
    agent ended its own terminal and it was not restarted; security-r8 SEC-R8-3). None without a
    harness call or without the trajectory (the commands' time is then unknown)."""
    from nasbench.agents.adaptations import harness_user_agents

    prefixes = harness_user_agents(agent)
    harness = [c for c in calls if prefixes is None or harness_client(c.record, prefixes)]
    ends = [x for x in (deadline, closed) if x is not None]
    agent_steps = [st for st in steps or [] if unix(st.get("timestamp")) is not None]
    if agent_steps:
        last = max(agent_steps, key=lambda st: unix(st.get("timestamp")) or 0.0)
        if any(
            isinstance(c, dict) and c.get("function_name") == "mark_task_complete"
            for c in last.get("tool_calls") or []
        ):
            ends.append(unix(last.get("timestamp")) or 0.0)
    # The agent ended its own terminal (security-r8 SEC-R8-3): the loop stops there and the host
    # waits for the deadline by the track's rule, as after an accepted task_complete; a restarted
    # terminal (policy (b), 2026-11-16) does not stop it.
    ended = [_num(e.get("t")) for e in final_terminal_ends(events)]
    ends += [x for x in ended if x]
    if not harness or not ends or not agent_steps:
        return {"host_silence_s": None, "host_silence_from_min": None}
    lo, hi = min(c.start for c in harness), min(ends)
    busy = _union(host_busy_spans(calls, records, steps, events, prefixes))
    longest, at, cursor = 0.0, lo, lo
    for start, end in busy:
        if end <= cursor:
            continue
        if start > cursor and min(start, hi) - cursor > longest:
            longest, at = min(start, hi) - cursor, cursor
        cursor = max(cursor, end)
        if cursor >= hi:
            break
    if hi - cursor > longest:
        longest, at = hi - cursor, cursor
    return {
        "host_silence_s": round(max(0.0, longest), 1),
        "host_silence_from_min": round((at - lo) / 60.0, 1),
    }


TURN_CALL_MATCH_S = 3.0  # a turn's call and its gateway record start this close together


def parse_reasoning_metrics(
    events: Sequence[Mapping[str, Any]], calls: Sequence[Call]
) -> dict[str, Any]:
    """Reasoning on Terminus-2 turns that parsed vs turns lost to a parse error (fairness-r7
    FR7-3: Claude Sonnet 5.5 alternated XML and JSON replies; did the XML turns think less?):
    each turn's answered call (its last `ok` call) is matched to the gateway record that started
    within TURN_CALL_MATCH_S of it; the share of those that reasoned and their mean reasoning
    tokens, for parsed turns and for parse-error turns (None where there are none)."""
    answered = [c for c in calls if c.answered]
    starts = sorted(c.start for c in answered)
    by_start = {c.start: c for c in answered}
    groups: dict[str, list[Call]] = {"parsed": [], "parse_error": []}
    for event in events:
        if event.get("event") != "turn" or event.get("outcome") != "ok":
            continue
        oks = [c for c in event.get("calls") or [] if c.get("outcome") == "ok"]
        started = _num(oks[-1].get("started")) if oks else 0.0
        if not started:
            continue
        i = bisect.bisect_left(starts, started - TURN_CALL_MATCH_S)
        if i >= len(starts) or starts[i] > started + TURN_CALL_MATCH_S:
            continue
        groups["parse_error" if event.get("parse_error") else "parsed"].append(by_start[starts[i]])
    out: dict[str, Any] = {}
    for name, group in groups.items():
        out[f"reasoning_share_{name}"] = (
            _round(sum(c.reasoned for c in group) / len(group), 4) if group else None
        )
        out[f"reasoning_mean_{name}"] = (
            round(sum(_tokens(c.record, "reasoning") for c in group) / len(group), 1)
            if group
            else None
        )
        out[f"reasoning_turns_{name}"] = len(group)
    return out


# A pair whose prompt shrank by more than this share is a compaction or a summarization step, not
# the resent history (fairness-r7 FR7-1).
STATE_GROWTH_SHRINK = 0.30
# The "dropped" direction counts only pairs whose previous call reasoned this much: a dropped
# provider's prompt still grows by the visible reply and the observation, which can exceed a
# small reasoning (roster-mock-rerun: Seed 2.0 Lite, 0 of 16 short).
STATE_GROWTH_MIN_REASONING = 1_000


def state_growth_metrics(calls: Sequence[Call], prefixes: Sequence[str] | None) -> dict[str, Any]:
    """Whether resent reasoning counted in the next prompt, from the gateway log alone
    (fairness-r7 FR7-1): over consecutive answered harness-client calls, the pairs whose next
    prompt (`input`, every prompt token) is below the previous prompt plus its output (incl.
    reasoning), skipping pairs whose prompt shrank by more than STATE_GROWTH_SHRINK. A provider
    that keeps the resent state grows the prompt by at least the previous output; one that
    discards it, by the visible reply only (DeepSeek V4.1 Flash on Alibaba: 41 of 77 pairs in
    soak-r6-4h, 22 of 44 in soak-r7-2h; GLM 5.3, Kimi K3.1 Pro, MiniMax M3, GPT-6, Claude: 0).
    Only pairs whose prompt grew count (a conversation's history grows every turn; a prompt that
    did not grow is no resend to judge)."""
    answered = sorted(
        (
            c
            for c in calls
            if c.answered and (prefixes is None or harness_client(c.record, prefixes))
        ),
        key=lambda c: c.start,
    )
    pairs = short = reasoned = reasoned_short = 0
    least: int | None = None
    for prev, nxt in zip(answered, answered[1:], strict=False):
        before, out = _tokens(prev.record, "input"), _tokens(prev.record, "output")
        after = _tokens(nxt.record, "input")
        if before <= 0 or after <= before or after < (1 - STATE_GROWTH_SHRINK) * before:
            continue
        pairs += 1
        heavy = _tokens(prev.record, "reasoning") >= STATE_GROWTH_MIN_REASONING
        reasoned += heavy
        delta = after - (before + out)
        if delta < 0:
            short += 1
            reasoned_short += heavy
            least = delta if least is None else min(least, delta)
    return {
        "state_growth_pairs": pairs,
        "state_growth_short": short,
        "state_growth_short_share": _round(short / pairs, 4) if pairs else None,
        "state_growth_least_delta": least,
        # pairs whose previous call reasoned at least STATE_GROWTH_MIN_REASONING tokens: on a
        # provider that drops the state these grow by less than the output unless the turn's
        # observation is larger than the reasoning
        "state_growth_reasoned_pairs": reasoned,
        "state_growth_reasoned_short": reasoned_short,
    }


def state_kept_of(entry: Entry | None, route: str) -> str | None:
    """What resent reasoning state does on the cell's route: the one reading per cell
    (`adaptations.state_retention`; fairness-r8 FR8-3: "kept" on the anthropic route and on the
    openai route with all_turns or a default that counts it, "dropped" for the openai route's
    older models, the OpenRouter entry's `state_kept` there; None: not measured)."""
    from nasbench.agents.adaptations import state_retention

    if entry is None:
        return None
    return state_retention(entry, route)


def _host_stall_flag(
    stalls: Sequence[Mapping[str, Any]],
    started: float | None,
    lost: Mapping[str, Any],
    limit: Any,
    rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, str]:
    """faults-r7 FR7-1: the Harbor host stalled during the episode (run_matrix's watch)."""

    def minute(at: Any) -> str:
        return f"{(_num(at) - started) / 60.0:.1f}" if started is not None else "?"

    def during(x: Mapping[str, Any]) -> str:
        """The trials in an end-of-run phase then (run_matrix's `phases`; security-r8 SEC-R8-2):
        a likely source of the stall (one trial's teardown on the shared event loop)."""
        lo, hi = _num(x.get("start")), _num(x.get("end"))
        named: dict[str, str] = {}
        for row in rows:
            if _num(row.get("start")) <= hi and _num(row.get("end")) >= lo:
                named |= {str(k): str(v) for k, v in (row.get("phases") or {}).items()}
        if not named:
            return ""
        return " during " + ", ".join(f"{k} {v}" for k, v in sorted(named.items())[:3])

    spans = "; ".join(
        f"minute {minute(x.get('start'))}: {_num(x.get('seconds')):.0f} s{during(x)}"
        for x in stalls[:4]
    )
    return _flag(
        "host_stall",
        f"the Harbor host stalled {len(stalls)} times during the episode ({spans}; "
        f"{_num(lost.get('host_stall_seconds')):.0f} s in all, counted as harness lost time; "
        f"void limit {_num(limit):.0f} s): its event loop, which runs Terminus-2's agent loop, "
        "woke late (a frozen or suspended host, or one trial's end-of-run work on the loop)",
    )


def _flag(code: str, detail: str) -> dict[str, str]:
    return {"code": code, "detail": detail}


def roster_entry(model: str, route: str) -> Entry | None:
    return roster().find(model, route)  # pyright: ignore[reportArgumentType]


def _identity_flags(
    cell: Mapping[str, Any], episode: Mapping[str, Any], llm: Mapping[str, Any]
) -> Flags:
    meta = episode.get("meta") or {}
    mismatch = [
        f"{name} {have!r} != cell {want!r}"
        for name, have, want in (
            ("agent", meta.get("agent"), cell.get("agent")),
            ("route", episode.get("route"), cell.get("route")),
            ("model", episode.get("model"), cell.get("model")),
            ("effort", episode.get("effort"), cell.get("effort")),
        )
        if have is not None and want is not None and have != want
    ]
    others = sorted(m for m in llm["models"] if m != episode.get("model"))
    if others:
        mismatch.append(f"answered calls for {others} (episode model {episode.get('model')!r})")
    return [_flag("model_mismatch", "; ".join(mismatch))] if mismatch else []


def _reasoning_flags(
    reasons: bool, m: Mapping[str, Any], effort: Any, mode: str | None, t: Thresholds
) -> Flags:
    if not reasons:
        return []
    answered = m["answered_calls"]
    if answered >= t.min_answered_calls and m["reasoning_calls"] == 0:
        return [
            _flag(
                "reasoning_absent",
                f"0 of {answered} answered calls reasoned (roster effort mode {mode}, cell "
                f"effort {effort})",
            )
        ]
    share = m["later_reasoning_share"]
    if (
        m["later_calls"] >= t.min_later_calls
        and share is not None
        and share < t.reasoning_share_min
    ):
        return [
            _flag(
                "reasoning_rare",
                f"{m['later_reasoning_calls']} of {m['later_calls']} later calls reasoned "
                f"({share:.0%} < {t.reasoning_share_min:.0%})",
            )
        ]
    return []


def _reply_flags(m: Mapping[str, Any], turns: Mapping[str, Any], t: Thresholds) -> Flags:
    flags: Flags = []
    if m["truncations"] > t.truncations_max:
        flags.append(
            _flag("output_truncated", f"{m['truncations']} replies hit their output limit")
        )
    if m["max_output_tokens"] >= t.runaway_output_tokens:
        flags.append(
            _flag("runaway_output", f"one reply produced {m['max_output_tokens']:,} tokens")
        )
    abnormal = sum(m["abnormal_finishes"].values())
    calls = m["llm_calls"]
    if abnormal > t.abnormal_max or (calls and abnormal / calls >= t.abnormal_share_max):
        categories = m.get("refusal_categories") or {}
        named = f"; refusal categories {categories}" if categories else ""
        flags.append(
            _flag("abnormal_finishes", f"{m['abnormal_finishes']} in {calls} calls{named}")
        )
    share = turns.get("lost_turn_share")
    lost = int(turns.get("lost_turns") or 0)
    if share is not None and lost >= t.lost_turns_min and share > t.lost_turn_share_max:
        kinds = turns.get("parse_error_kinds") or {}
        flags.append(
            _flag(
                "parse_errors",
                f"{lost} of {turns['turns']} turns lost ({share:.0%}"
                + (f"; {kinds})" if kinds else ")"),
            )
        )
    empty = m["empty_total"]
    base = max(m["answered_calls"], int(turns.get("turns") or 0), 1)
    if empty > t.empty_replies_max and empty / base >= t.empty_share_max:
        flags.append(_flag("empty_replies", f"{empty} empty replies in {base} turns"))
    return flags


def _lost_flags(m: Mapping[str, Any], wall: float | None, t: Thresholds) -> Flags:
    if m["void_reasons"]:
        return [_flag("void_rule", "; ".join(m["void_reasons"]))]
    lost = _num(m.get("lost_seconds"))
    if wall and lost > max(t.lost_warn_floor_s, t.lost_warn_fraction * wall):
        return [
            _flag(
                "lost_time",
                f"{lost:.0f} s lost to failed calls ({lost / wall:.1%} of the wall time; "
                f"provider {_num(m['provider_error_seconds']):.0f} s, harness "
                f"{_num(m['harness_error_seconds']):.0f} s, egress outages "
                f"{_num(m.get('egress_outage_lost_s')):.0f} s, cut before the gateway log "
                f"{_num(m.get('proxy_unlogged_lost_s')):.0f} s, Terminus-2 host loop "
                f"{_num(m.get('terminus_lost_s')):.0f} s)",
            )
        ]
    return []


def _wait_metrics(
    inputs: EpisodeInputs, calls: Sequence[Call], records: Sequence[Mapping[str, Any]],
    deadline: float | None, t: Thresholds,
) -> tuple[dict[str, Any], str | None]:  # fmt: skip
    """Blocking-wait metrics and the note for harnesses whose tools do not block."""
    agent = str(inputs.cell.get("agent"))
    every = wait_chains(records)
    chains = [c for c in every if not c.faulted]  # a broker fault's early return is lost time
    overlaps = wait_overlaps(calls, chains)
    out: dict[str, Any] = {
        "wait_commands": len(every),
        "faulted_waits": len(every) - len(chains),
        "wait_overlaps": overlaps,
        "wait_overlap_examples": wait_overlap_examples(calls, chains),
    }
    if agent == "terminus-2" and inputs.steps is not None:
        restarts = [
            _num(e.get("t"))
            for e in inputs.terminus_events
            if e.get("event") == "terminal_restart" and e.get("t") is not None
        ]
        out |= terminus_waits(calls, chains, inputs.steps, deadline, t, restarts)
    elif agent in BLOCKING_SHELL:
        background = backgrounded_waits(inputs.steps or [])
        out |= {"backgrounded_waits": background, "early_returns": max(0, overlaps - background)}
    elif overlaps:
        return out, (
            f"{overlaps} `nas wait` commands still ran at the next LLM call ({agent}'s tools "
            "yield by design; not flagged)"
        )
    return out, None


def _wait_flags(m: Mapping[str, Any], t: Thresholds) -> Flags:
    early = int(m.get("early_returns") or 0)
    if early <= t.wait_early_max:
        return []
    checked = f" (of {m['blocking_waits']} checked)" if "blocking_waits" in m else ""
    examples = m.get("early_examples") or m.get("wait_overlap_examples") or []
    example = f"; e.g. {examples[0]}" if examples else ""
    queued = int(m.get("early_between_queued") or 0)
    stacked = (
        f"; {queued} of them came between queued commands (the reply was typed while an earlier "
        f"wait still ran: the model stacked waits; {m.get('typed_into_busy_pane')} replies "
        "typed into a busy pane in all)"
        if queued
        else ""
    )
    return [
        _flag(
            "wait_early_return", f"{early} blocking waits returned early{checked}{example}{stacked}"
        )
    ]


def _stall_flag(
    stalls: Sequence[Mapping[str, Any]],
    started: float | None,
    lost: Mapping[str, Any],
    limit_s: Any,
) -> dict[str, str]:
    """`provider_stall`: the harness client's calls a provider held without content
    (`logs.provider_stalls`; faults-r6 FR6-1), each with its minute, latency, first content,
    tokens and the seconds counted, and the total against the void limit."""
    parts: list[str] = []
    for x in stalls[:6]:
        at = unix(x.get("ts"))
        minute = f"min {(at - started) / 60:.1f}" if at is not None and started else "?"
        parts.append(
            f"{minute}: {x.get('kind')}, latency {x.get('latency_s')} s, first content "
            f"{x.get('ttfc_s')} s (median {x.get('median_ttfc_s')} s), {x.get('output_tokens')} "
            f"tokens at {x.get('tok_per_s')} tok/s, {x.get('excess_s')} s counted"
        )
    more = f"; {len(stalls) - 6} more" if len(stalls) > 6 else ""
    return _flag(
        "provider_stall",
        f"{len(stalls)} LLM calls held by the provider without content, "
        f"{lost.get('provider_stall_seconds')} s counted as provider lost time (total lost "
        f"{lost.get('total_lost_seconds')} s, void limit {limit_s} s): " + "; ".join(parts) + more,
    )


def _gpu_flags(m: Mapping[str, Any], t: Thresholds) -> Flags:
    flags: Flags = []
    idle = m.get("slot_idle_on_llm")
    if m.get("mid_window") and idle is not None and idle > t.idle_slot_llm_max:
        flags.append(
            _flag(
                "idle_slots_on_llm",
                f"{idle:.0%} of mid-episode GPU slot-time idle during LLM calls (median LLM "
                f"latency {m.get('median_latency_s')} s, max {m.get('max_latency_s')} s; "
                f"{m.get('provider_stall_calls') or 0} provider stalls left out)",
            )
        )
    problems: list[str] = []
    starved = m.get("starved_slot_fraction")
    if isinstance(starved, int | float) and starved > t.starved_max:
        problems.append(f"starved slots {starved:.1%}")
    latency = m.get("max_dispatch_latency_s")
    if isinstance(latency, int | float) and latency > t.dispatch_latency_max_s:
        problems.append(f"max dispatch latency {latency:.0f} s")
    if problems:
        flags.append(_flag("queue_wait", "; ".join(problems)))
    return flags


def _cache_flags(m: Mapping[str, Any], caches: bool, t: Thresholds) -> Flags:
    if not caches:
        return []
    flags: Flags = []
    share = m["cache_share"]
    if m["answered_calls"] >= t.cache_min_calls and share is not None and share < t.cache_share_min:
        flags.append(_flag("cache_low", f"prompt cache share {share:.0%}"))
    rewrites, gaps = m["cache_rewrites_after_gaps"], m["long_gaps"]
    if rewrites > t.cache_rewrites_max and gaps and rewrites / gaps >= t.cache_rewrite_share_max:
        flags.append(
            _flag(
                "cache_rewrites",
                f"{rewrites} of {gaps} calls after a gap of at least {t.long_gap_s:.0f} s "
                "rewrote most of the prompt",
            )
        )
    return flags


def _compaction_flags(m: Mapping[str, Any], agent: str, t: Thresholds) -> Flags:
    trigger, done, largest = m["compact_trigger"], m["compactions"], m["max_prompt_tokens"]
    if not trigger:
        return []
    free = TERMINUS_FREE_TOKENS if agent == "terminus-2" else 0
    if done == 0 and largest > (trigger + free) * (1 + t.compaction_over):
        return [
            _flag(
                "compaction",
                f"prompt reached {largest:,} tokens with no compaction (trigger {trigger:,})",
            )
        ]
    if done and largest < t.compaction_premature * trigger:
        return [
            _flag(
                "compaction",
                f"{done} compactions, largest prompt {largest:,} tokens (trigger {trigger:,})",
            )
        ]
    return []


def _continuation_flags(m: Mapping[str, Any], t: Thresholds) -> Flags:
    flags: Flags = []
    if m["crashes"]:
        flags.append(
            _flag("cli_crash", f"{m['crashes']} CLI segments ended early (exit {m['crash_codes']})")
        )
    if m["resumes"] > t.resumes_max:
        flags.append(_flag("resumes", f"{m['resumes']} CLI resumes"))
    fraction = m.get("backoff_fraction")
    if fraction is not None and fraction > t.backoff_fraction_max:
        flags.append(
            _flag(
                "idle_backoff",
                f"{m['backoff_s']:.0f} s ({fraction:.0%} of the wall time) slept in idle backoff "
                f"after {m['stops_blocked']} turn ends; {m.get('backoff_sleeps_with_jobs', 0)} of "
                f"{m.get('backoff_sleeps', 0)} sleeps had jobs running "
                f"({m.get('backoff_woken', 0)} ended by a finished job); idle rules "
                f"{m.get('idle_rules') or {}}; median LLM latency {m.get('median_latency_s')} s",
            )
        )
    return flags


def _egress_flags(m: Mapping[str, Any], t: Thresholds) -> Flags:
    problems: list[str] = []
    if m["proxy_flagged"]:
        problems.append(f"proxy flags {m['proxy_flag_counts']}")
    if m["egress_check_ok"] is False:
        problems.append("the sandbox egress check failed")
    if m.get("proxy_log_lost"):
        problems.append("the proxy's access log was lost (request counts unknown)")
    if m.get("proxy_log_truncated"):
        problems.append(
            f"the proxy's access log was read capped ({m.get('proxy_log_bytes')} bytes in all): "
            "requests and flags past the cut are unknown, not zero"
        )
    lost = {k: v for k, v in m["proxy_events"].items() if k in ("egress_lost", "egress_unhealthy")}
    if lost:
        problems.append(f"proxy events {lost}")
    for scope, seconds in (m.get("egress_outage_seconds") or {}).items():
        longest = (m.get("egress_outage_longest_s") or {}).get(scope, 0.0)
        problems.append(f"{scope} outages {seconds:.0f} s (longest {longest:.0f} s)")
    unlogged = m.get("proxy_unlogged")
    if isinstance(unlogged, int) and unlogged > t.proxy_unlogged_max:
        problems.append(f"{unlogged} proxy requests more than gateway records")
    flags = [_flag("egress", "; ".join(problems))] if problems else []
    cut = m.get("proxy_unlogged_failures") or []
    if cut:
        seconds = sum(_num(c.get("seconds")) for c in cut)
        example = cut[0]
        flags.append(
            _flag(
                "proxy_unlogged_failures",
                f"{len(cut)} requests failed at the proxy with no gateway record ({seconds:.0f} s"
                f", counted as harness lost time); e.g. {example.get('path')} "
                f"{example.get('status')} after {_num(example.get('seconds')):.1f} s",
            )
        )
    return flags


def _gateway_restart_flags(m: Mapping[str, Any]) -> Flags:
    restarts = m.get("gateway_restarts") or []
    if not restarts:
        return []
    down = _num(m.get("gateway_downtime_s"))
    cut = int(m.get("harness_aborts_at_gateway_restart") or 0)
    logged = (
        f"; {cut} harness-client calls it cut are logged as client aborts (the gateway's, not "
        "the client's: harness lost time)"
        if cut
        else ""
    )
    return [
        _flag(
            "gateway_restart",
            f"{len(restarts)} gateway restarts during the episode ({down:.0f} s down; in-flight "
            f"calls were cut{logged})",
        )
    ]


def _final_flags(m: Mapping[str, Any]) -> Flags:
    if not m["final_registered"]:
        return [_flag("no_final", "no final spec registered")]
    lacking: Mapping[str, list[str]] = m.get("candidate_missing_predictions") or {}
    if lacking and m.get("final_candidates", 1) > 1:
        parts = "; ".join(f"rank {r} lacks {fields}" for r, fields in sorted(lacking.items()))
        return [_flag("final_without_prediction", f"final candidates: {parts}")]
    if m["final_missing_predictions"]:
        return [
            _flag(
                "final_without_prediction",
                f"the last final lacks {m['final_missing_predictions']}",
            )
        ]
    return []


def gateway_overhead_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The median of the gateway's own time before it sends a request upstream (`overhead_s`:
    key lookup, policy, logging), for the episode's model calls and its nas ops (soak-r8
    SOAK-R8-2; an outlier metric within the batch, per harness). None without records."""

    def median_of(kind: str) -> float | None:
        values = [
            float(r["overhead_s"])
            for r in records
            if r.get("kind") == kind and isinstance(r.get("overhead_s"), int | float)
        ]
        return round(statistics.median(values), 4) if values else None

    return {
        "median_gateway_overhead_s": median_of("llm"),
        "median_gateway_overhead_nas_s": median_of("nas"),
    }


def sandbox_log_metrics(episode_log: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the host kept of the sandbox's agent-controlled logs at the end (security-r8
    SEC-R8-1, SEC-R8-2): the hook log's and the pane log's `hook_log` / `pane_log` records in
    `nas/episode.jsonl` (bytes kept, cut, original size, refused). None before round 8."""
    out: dict[str, Any] = {}
    for kind in ("hook_log", "pane_log"):
        record = next((r for r in reversed(episode_log) if r.get("event") == kind), None)
        if record is None:
            out[kind] = None
            continue
        out[kind] = {
            k: record.get(k)
            for k in ("bytes", "truncated", "original_size", "refused", "killed", "error")
            if record.get(k) is not None
        }
    return out


def _sandbox_log_flags(m: Mapping[str, Any]) -> Flags:
    flags: Flags = []
    hook = m.get("hook_log") or {}
    if hook.get("truncated") or hook.get("refused"):
        what = (
            f"cut to {hook.get('bytes')} of {hook.get('original_size')} bytes"
            if hook.get("truncated")
            else f"refused ({hook.get('refused')})"
        )
        flags.append(
            _flag(
                "hook_log_truncated",
                f"the sandbox's hook log was {what} at close (security-r8 SEC-R8-1: advisory; "
                "the idle-backoff metrics read what was kept)",
            )
        )
    pane = m.get("pane_log") or {}
    if pane.get("truncated") or pane.get("killed") or pane.get("error"):
        parts = []
        if pane.get("truncated"):
            parts.append(f"cut to {pane.get('bytes')} of {pane.get('original_size')} bytes")
        if pane.get("killed"):
            parts.append("the agent user's processes were stopped first (/logs not root-only)")
        if pane.get("error"):
            parts.append(f"staging failed: {pane.get('error')}")
        flags.append(
            _flag(
                "pane_log_truncated",
                "Terminus-2's pane log: " + "; ".join(parts) + " (security-r8 SEC-R8-2)",
            )
        )
    return flags


def late_close_cause(
    export: Mapping[str, Any],
    episode_log: Sequence[Mapping[str, Any]],
    deadline: float | None,
    closed: float | None,
    late: float,
) -> str | None:
    """Why a close at the deadline reached the broker late, when it was not the host clock
    (faults-r8 FR8-3): a broker outage overlapping [deadline, close] (the export's
    `broker_restarts`), or the host's own close call taking about that long by the host's clock
    (its `closed` record in `nas/episode.jsonl` written that late after the deadline: the host
    started on time and waited for the broker). None: the host clock remains the suspect."""
    if deadline is None or closed is None:
        return None
    for restart in (export.get("stats") or {}).get("broker_restarts") or []:
        down = unix(restart.get("down_from_utc"))
        back = unix(restart.get("restarted_utc"))
        if down is not None and back is not None and down <= closed and back >= deadline:
            return (
                f"broker unreachable at close (down {_num(restart.get('down_s')):.0f} s, from "
                f"{max(0.0, down - deadline):+.0f} s after the deadline)"
            )
    host = [_num(r.get("t")) for r in episode_log if r.get("event") == "closed"]
    if host and host[-1] - deadline >= late - HOST_CLOCK_SLACK_S:
        return (
            f"broker unreachable at close: the host's close call returned "
            f"{host[-1] - deadline:.0f} s after the deadline by its own clock"
        )
    return None


# Seconds of agreement between the host's own close record and the broker's close time for the
# lateness to be the close call's, not the host clock's (the 5-s clock tolerance + closing work).
HOST_CLOCK_SLACK_S = 10.0


def check_episode(inputs: EpisodeInputs, t: Thresholds) -> dict[str, Any]:
    """Metrics, flags and notes of one episode (outliers are added per batch)."""
    cell = inputs.cell
    agent = str(cell.get("agent"))
    out: dict[str, Any] = {"trial": inputs.trial, "cell": cell, "agent": agent}
    out["track"] = track_of(agent, str(cell.get("model")) if cell.get("model") else None)
    flags: Flags = []
    notes: list[str] = []
    result = inputs.result or {}
    if result and (result.get("status") != "done" or result.get("exception")):
        flags.append(
            _flag("trial_status", f"trial {result.get('status')} ({result.get('exception')})")
        )
    if inputs.export is None:
        flags.append(_flag("missing_export", "no broker export: nothing else can be checked"))
        return out | {"flags": flags, "notes": notes, "metrics": {}}
    export = inputs.export
    episode = export.get("episode") or {}
    started, deadline = episode_window(export)
    wall = deadline - started if started is not None and deadline is not None else None
    m: dict[str, Any] = {"wallclock_s": wall, "task": episode.get("task")}
    records = inputs.records
    if records is None:
        flags.append(_flag("missing_gateway_log", "no gateway log: the LLM checks are skipped"))
    records = records or []
    calls = llm_calls(records)
    m |= llm_metrics(calls, wall)
    flags += _identity_flags(cell, episode, m)
    if m["usage_unknown_calls"]:
        paths = sorted({str(c.record.get("path")) for c in calls if usage_unknown(c.record)})
        flags.append(
            _flag(
                "no_usage",
                f"{m['usage_unknown_calls']} answered LLM calls without a usage the gateway could "
                f"read (paths {paths}): their tokens and $ are estimated or missing from the "
                "episode's accounting",
            )
        )

    # security-r6 SEC-R6-1: a response that used a server-side tool (web search or fetch, code
    # execution) got internet access or server compute the policy refuses: always flagged.
    m["server_tool_calls"] = sum(server_tool_call(c.record) for c in calls)
    if m["server_tool_calls"]:
        used = [c.record.get("server_tools") for c in calls if server_tool_call(c.record)]
        flags.append(
            _flag(
                "server_tools",
                f"{m['server_tool_calls']} answered LLM calls used a server-side tool (internet "
                f"access or server-side compute, refused by the gateway policy: a bypass); "
                f"first: {used[0]}",
            )
        )

    entry = roster_entry(str(episode.get("model")), str(episode.get("route")))
    if entry is None:
        notes.append(f"{episode.get('model')} is not in the roster on {episode.get('route')}")
    m |= reasoning_metrics(calls, t.later_from_call, started)
    m["roster_effort_mode"] = entry.effort if entry else None
    reasons = entry is not None and entry.effort != "none" and episode.get("effort") != "none"
    if records:
        flags += _reasoning_flags(reasons, m, episode.get("effort"), m["roster_effort_mode"], t)

    turns = terminus_turns(inputs.terminus_events, inputs.steps) if agent == "terminus-2" else {}
    m |= {k: v for k, v in turns.items() if k != "source"}
    m["turns_source"] = turns.get("source")
    m["empty_total"] = m["empty_replies"] + int(turns.get("empty_turns") or 0)
    flags += _reply_flags(m, turns, t)
    # fairness-r6 FR6-2: answered calls over the cell's output cap (the provider did not bound
    # the reasoning, or nothing at all): expected on cells whose cap_scope says so.
    over = [
        c
        for c in calls
        if c.answered
        and inputs.output_cap
        and _tokens(c.record, "output") > OVER_CAP_FACTOR * inputs.output_cap
    ]
    m["output_cap"] = inputs.output_cap
    m["output_cap_scope"] = inputs.output_cap_scope
    m["over_cap_calls"] = len(over)
    if over:
        largest = max(_tokens(c.record, "output") for c in over)
        detail = (
            f"{len(over)} answered calls produced more than {OVER_CAP_FACTOR:.1f} x the cell's "
            f"output cap of {inputs.output_cap:,} tokens (largest {largest:,})"
        )
        if inputs.output_cap_scope in (None, "reply+reasoning"):
            flags.append(_flag("over_cap", detail + ": the endpoint did not apply the cap"))
        else:
            notes.append(f"{detail}: expected, the cap bounds {inputs.output_cap_scope} only")
    m |= served_metrics(calls)
    if len(m["served_models"]) > 1:
        flags.append(
            _flag(
                "served_model_changed",
                f"answered calls were served by {m['served_models']} (the provider's own model "
                "names: a moving alias changed snapshot within the episode; fairness-r9 FR9-3)",
            )
        )
    odd_tiers = sorted(set(m["service_tiers"]) - DEFAULT_SERVICE_TIERS)
    if odd_tiers:
        flags.append(
            _flag(
                "service_tier_not_default",
                f"calls served at service tier {odd_tiers} (latency and price differ from the "
                "default tier; fairness-r9 FR9-3)",
            )
        )
    m |= failed_after_cap_metrics(calls, inputs.output_cap)
    if m["failed_after_cap_output"]:
        flags.append(
            _flag(
                "failed_after_cap_output",
                f"{m['failed_after_cap_output']} failed calls streamed about a cap's worth of "
                f"output first ({m['failed_after_cap_output_s']:.0f} s; largest estimate "
                f"{m['failed_after_cap_output_max']:,} tokens): booked as provider faults "
                "(lost time) where the same reply ending at max_tokens is the model's truncated "
                "turn (soak-r9 SOAK-R9-1, a per-model difference)",
            )
        )
    terminus_events = inputs.terminus_events if agent == "terminus-2" else []
    m |= llm_failure_metrics(calls, terminus_events, started, deadline, t)
    m["refusal_exits"] = refusal_exits(calls, agent, inputs.segments)
    m["provider_outages"] = provider_outages(calls, agent)
    if agent == "terminus-2":
        ends = [x for x in (deadline, unix(episode.get("closed_utc"))) if x is not None]
        m |= state_metrics(terminus_events, calls, started, min(ends) if ends else None)
        if m["state_disabled"]:
            flags.append(_flag("state_disabled", state_disabled_detail(m)))
        # fairness-r7 FR7-1: does the next prompt carry the resent reasoning? Checked against
        # the roster's state_kept (signature cells and unmeasured ones: metric only).
        from nasbench.agents.adaptations import harness_user_agents as _uas

        m |= state_growth_metrics(calls, _uas(agent))
        m |= parse_reasoning_metrics(terminus_events, calls)  # fairness-r7 FR7-3
        first = next((c for c in sorted(calls, key=lambda c: c.start) if c.answered), None)
        m["first_prompt_tokens"] = _tokens(first.record, "input") if first else None
        ratio = next(
            (e.get("ratio") for e in terminus_events if e.get("event") == "context_count"), None
        )
        m["context_count_ratio"] = ratio  # fairness-r7 FR7-4
        kept = state_kept_of(entry, str(episode.get("route")))
        m["state_kept"] = kept
        pairs, short = int(m["state_growth_pairs"]), int(m["state_growth_short"])
        reasons = any(_tokens(c.record, "reasoning") > 0 for c in calls if c.answered)
        mismatch = None
        if kept == "kept" and pairs >= t.state_growth_min_pairs:
            if short / pairs > t.state_growth_short_share_max:
                mismatch = (
                    f"the next prompt grew by less than the previous call's output on {short} of "
                    f"{pairs} consecutive calls (least {m['state_growth_least_delta']} tokens): "
                    "the resent reasoning did not count, but the roster says the provider keeps "
                    "it (a provider fallback inside the pin, or a changed endpoint)"
                )
        elif (
            kept == "dropped"
            and reasons
            and int(m["state_growth_reasoned_pairs"]) >= t.state_growth_min_pairs
            and int(m["state_growth_reasoned_short"]) == 0
        ):
            mismatch = (
                f"every one of {m['state_growth_reasoned_pairs']} consecutive calls after a call "
                f"that reasoned {STATE_GROWTH_MIN_REASONING:,}+ tokens grew by the previous "
                "output: the provider kept the resent reasoning, but the roster says it drops it"
            )
        if mismatch:
            flags.append(_flag("state_retention", mismatch))
    # The Gemini route's stateless resends after a refused state (faults-r4 FR4-1): each is a
    # call answered without the model's earlier reasoning state.
    m["state_resends"] = sum(
        any(str(w).startswith(STATE_RESENT) for w in c.record.get("rewrites") or []) for c in calls
    )
    if m["state_resends"] >= t.state_resends_max:
        flags.append(
            _flag(
                "state_resent",
                f"the gateway resent {m['state_resends']} calls without their restored thought "
                "signatures after the provider refused them (400): those calls were answered "
                "without the model's earlier reasoning state",
            )
        )
    m |= transport_metrics(calls, records, started, inputs.ws_fallback_messages, agent)
    if m["transport_fallbacks"] or m["ws_fallback_messages"]:
        first = (m["transport_fallbacks"] or [{}])[0]
        flags.append(
            _flag(
                "transport_fallback",
                f"LLM calls switched from WebSocket to HTTP at minute {first.get('minute')} "
                f"({first.get('suspected_ingress_cuts', 0)} sockets closed with no call within "
                f"{SOCKET_CUT_MAX_S:.0f} s just before: suspected ingress cuts of a message over "
                f"2 MiB; reconnect {first.get('reconnect_s')} s; Codex's own fallback message "
                f"{m['ws_fallback_messages'] or 0}x; calls by hour {m['transport_by_hour']})",
            )
        )
    restarts = (export.get("stats") or {}).get("gateway_restarts") or []
    m |= client_metrics(calls, agent, inputs.segments, deadline, restarts)
    m |= key_metrics(records, agent)  # first: the client flags' wording depends on the keys
    flags += _client_flags(m)
    flags += _key_flags(m)
    m |= concurrency_metrics(calls, records)
    m["cut_at_deadline_calls"] = sum(cut_at_deadline(c, deadline, t) for c in calls)

    # DESIGN section 10's void rule, from the log when there is one (an old broker's export has
    # no lost time) and from the export's gateway summary otherwise, with the egress proxy's
    # outages and the calls it saw fail that the gateway never logged.
    infra = infra_summary(
        export,
        records or None,
        egress_events=inputs.egress_events,
        proxy_requests=inputs.proxy_requests,
        terminus_events=inputs.terminus_events if agent == "terminus-2" else None,
        segments=inputs.segments,
        host_stalls=inputs.host_stalls,
    )
    lost = infra.get("lost") or {}
    lost_s = _num(lost.get("total_lost_seconds"))
    stats = export.get("stats") or {}
    m |= {
        "provider_error_seconds": lost.get("provider_error_seconds"),
        "harness_error_seconds": lost.get("harness_error_seconds"),
        "egress_outage_lost_s": lost.get("egress_outage_seconds"),
        "proxy_unlogged_lost_s": lost.get("proxy_unlogged_seconds"),
        "terminus_lost_s": lost.get("terminus_error_seconds"),
        "lost_seconds": lost.get("total_lost_seconds"),
        "lost_fraction": _round(lost_s / wall, 4) if wall else None,
        "void_reasons": infra["void_reasons"],
        "gateway_restarts": stats.get("gateway_restarts") or [],
        "gateway_downtime_s": stats.get("gateway_downtime_s"),
        "proxy_unlogged_failures": infra.get("proxy_unlogged") or [],
    }
    stalls = infra.get("provider_stalls") or []
    m["provider_stall_calls"] = len(stalls)
    m["provider_stall_seconds"] = lost.get("provider_stall_seconds")
    if stalls:
        flags.append(_stall_flag(stalls, started, lost, infra.get("lost_limit_s")))
    # faults-r7 FR7-1: the Harbor host's own stalls (its event loop woke late: a frozen or
    # suspended host), counted by the void rule as harness lost time.
    host_stalls = infra.get("host_stalls") or []
    m["host_stall_seconds"] = lost.get("host_stall_seconds")
    m["host_stalls"] = len(host_stalls)
    if host_stalls:
        flags.append(
            _host_stall_flag(
                host_stalls, started, lost, infra.get("lost_limit_s"), inputs.host_stalls
            )
        )
    # soak-r7 SOAK-R7-2: the longest stretch in which Terminus-2's host loop did nothing the
    # logs can see (no LLM call, no command it ran, no wait it asked for).
    if agent == "terminus-2" and episode.get("closed_utc") is None:
        # A live episode (a mid-run check; soak-r8 SOAK-R8-3): its window has not ended, and its
        # trajectory is written only at the end of the run.
        m |= {"host_silence_s": None, "host_silence_from_min": None}
        notes.append("host silence: not measured while the episode is open")
    elif agent == "terminus-2":
        m |= host_silence_metrics(
            calls,
            records,
            inputs.steps,
            terminus_events,
            deadline,
            unix(episode.get("closed_utc")),
        )
        limit = t.host_silence_max_s or infra.get("lost_limit_s")
        silence = m.get("host_silence_s")
        if isinstance(silence, float) and isinstance(limit, int | float) and silence > limit:
            flags.append(
                _flag(
                    "host_silence",
                    f"Terminus-2's host loop showed no activity for {silence:.0f} s from minute "
                    f"{m.get('host_silence_from_min')} (no LLM call, no command it ran, no wait "
                    f"it asked for; limit {float(limit):.0f} s): a stalled host loop or a call "
                    "that never returned; for review (the void rule does not count it)",
                )
            )
    flags += _llm_failure_flags(m, t)  # after the void rule: its detail cites the lost time
    flags += _gateway_restart_flags(m)
    flags += _lost_flags(m, wall, t)
    nas = [r for r in records if r.get("kind") == "nas"]
    m["nas_calls"] = len(nas)
    m |= gateway_overhead_metrics(records)  # soak-r8 SOAK-R8-2
    errors = sum(int(_num(r.get("status"))) >= 500 for r in nas)
    m["nas_error_share"] = _round(errors / len(nas), 4) if nas else None

    waits, note = _wait_metrics(inputs, calls, records, deadline, t)
    m |= waits
    notes += [note] if note else []
    flags += _wait_flags(m, t)

    # A call a provider held without content is provider lost time, not the agent leaving its
    # slots idle (faults-r6 FR6-1: a 600-s hang read as 100% idle slot-time during LLM calls).
    stalled = {(x.get("ts"), x.get("request_id")) for x in stalls}
    slot_calls = [
        c for c in calls if (c.record.get("ts"), c.record.get("request_id")) not in stalled
    ]
    m |= slot_metrics(export, slot_calls, t) | queue_metrics(export)
    # Job attempts lost after they started (faults-r6 FR6-2): their run time is slot-time lost
    # to infra, counted with the starved slots by the void rule; each is for review.
    lost_attempts = infra.get("lost_attempts") or []
    m["infra_lost_slot_fraction"] = infra.get("infra_lost_slot_fraction")
    m["infra_lost_slot_seconds"] = round(sum(_num(a.get("seconds")) for a in lost_attempts), 1)
    m["lost_attempts"] = lost_attempts
    if lost_attempts:
        flags.append(
            _flag(
                "infra_lost_attempt",
                f"{len(lost_attempts)} job attempts lost to infra after they started "
                f"({m['infra_lost_slot_seconds']:.0f} slot-s, "
                f"{_num(m['infra_lost_slot_fraction']):.1%} of the slot-time; the void rule adds "
                "it to the starved share): "
                + "; ".join(
                    f"{a.get('job_id')} attempt {a.get('attempt')} lost after "
                    f"{_num(a.get('seconds')):.0f} s ({a.get('reason')})"
                    for a in lost_attempts[:4]
                ),
            )
        )
    flags += _gpu_flags(m, t)

    m |= cache_metrics(calls, t, deadline)
    caches = (
        entry is not None and entry.price is not None and entry.price.cache_read < entry.price.input
    )
    # What those reads saved at list price (the episode's cost without other episodes' writes is
    # its cost plus this): security-r4 SEC-R4-2.
    m["foreign_cache_saving_usd"] = (
        _round(
            m["foreign_cache_read_tokens"] * (entry.price.input - entry.price.cache_read) / 1e6, 6
        )
        if caches and entry is not None and entry.price is not None
        else 0.0
    )
    m["uncached_after_gap_excess_usd"] = (
        _round(
            m["uncached_after_gap_tokens"] * (entry.price.input - entry.price.cache_read) / 1e6, 6
        )
        if caches and entry is not None and entry.price is not None
        else 0.0
    )
    flags += _cache_flags(m, caches, t)
    # Terminus-2 logs its summarizations; a vendor CLI's own session file and the gateway's
    # remote compaction calls (Codex `/responses/compact`) may record the same compaction twice.
    remote = len(remote_compactions(records, agent))
    if agent == "terminus-2":
        compactions = int(turns.get("summarizations") or 0) + remote
        failed_summaries = int(turns.get("failed_summarizations") or 0)
        m["observation_cut"] = observation_cuts(inputs.steps)
        m["observation_cut_omitted_bytes"] = observation_cut_bytes(terminus_events)
        m |= precompact_metrics(terminus_events)
        if m["summaries_without_notice"]:
            flags.append(
                _flag(
                    "summarize_without_notice",
                    f"{m['summaries_without_notice']} Terminus-2 summarizations followed a "
                    "context-length error outside a notice turn (upstream's reactive path: "
                    "unwound history, no pre-compaction notice); the window rule should leave "
                    "none",
                )
            )
        if failed_summaries >= t.summarize_failed_max:
            flags.append(
                _flag(
                    "summarize_failed",
                    f"{failed_summaries} Terminus-2 summarizations failed (upstream then falls "
                    "back to a short summary or none)",
                )
            )
    else:
        compactions = max(inputs.native_compactions or 0, remote)
    times = compaction_times(
        agent, terminus_events, records, started, inputs.native_compaction_times
    )
    m |= {
        "compactions": compactions,
        "compact_trigger": inputs.compact_trigger,
        "compaction_minutes": times,
        "first_compaction_min": times[0] if times else None,
    }
    flags += _compaction_flags(m, agent, t)
    if agent == "claude-code":
        m["sleep_blocked"] = sleep_blocks(inputs.steps)
        if m["sleep_blocked"]:
            flags.append(
                _flag(
                    "sleep_blocked",
                    f"{m['sleep_blocked']} tool results refused a foreground sleep and pointed "
                    "to Monitor (denied here; `nas wait` or run_in_background are the ways to "
                    "wait)",
                )
            )

    m |= continuation_metrics(inputs.hook_log, inputs.segments)
    m["backoff_fraction"] = _round(m["backoff_s"] / wall, 4) if wall else None
    flags += _continuation_flags(m, t)

    m |= egress_metrics(
        inputs.result, inputs.episode_log, inputs.egress_events, inputs.egress_summary
    )
    m["proxy_log_lost"] = m["proxy_log_lost"] or inputs.egress_missing
    if episode.get("closed_utc") is None and m["proxy_log_lost"]:
        # A live trial (a mid-run check; soak-r8 SOAK-R8-3): run_matrix saves the proxy's log
        # at the trial's end, so it is not saved yet, not lost.
        m["proxy_log_lost"] = False
        notes.append("egress: the proxy's access log is not saved yet (the episode is open)")
    # The proxy logs one request per WebSocket connection, the gateway one record per response
    # on it (Codex): compare HTTP requests only (faults-r1 F5).
    requests, sockets = m["proxy_requests"], m["proxy_websockets"]
    http_records = sum(r.get("transport") != "ws" for r in records)
    m["proxy_unlogged"] = (
        requests - sockets - http_records
        if isinstance(requests, int)
        and records
        and not m["proxy_log_lost"]
        and not m["proxy_log_truncated"]
        else None
    )
    m["proxy_unlogged_failures"] = m.get("proxy_unlogged_failures") or []
    flags += _egress_flags(m, t)
    violations = Counter(
        str(r["violation"]).split(":", 1)[0] for r in records if r.get("violation") is not None
    )
    m["violations"] = sum(violations.values())
    if violations:
        flags.append(
            _flag("gateway_violations", f"{m['violations']} refused on policy: {dict(violations)}")
        )

    # security-r7 SEC-R7-1: the host's own records against their hashes at the end of the run,
    # and sandbox files in a Terminus-2 trial's `agent/` beyond the harness's own.
    m["host_manifest"] = inputs.host_manifest_problems is not None
    m["host_log_problems"] = list(inputs.host_manifest_problems or [])
    m["unexpected_agent_files"] = list(inputs.unexpected_agent_files)
    if inputs.host_manifest_problems:
        flags.append(
            _flag(
                "host_log_tampered",
                "the host's records differ from host/manifest.json (written at the end of the "
                f"run): {inputs.host_manifest_problems[:6]}",
            )
        )
    open_episode = episode.get("closed_utc") is None and not episode.get("close_reason")
    if (
        agent == "terminus-2"
        and inputs.host_manifest_problems is None
        and inputs.host_dir
        and open_episode
    ):
        # A live trial (a mid-run check; soak-r9 SOAK-R9-5): the end of the run writes the
        # manifest, so it is not written yet, not missing.
        notes.append("host manifest not written yet (the episode is open)")
    elif agent == "terminus-2" and inputs.host_manifest_problems is None and inputs.host_dir:
        # A trial with the host's own directory (round 7 on) but no manifest: the end of the run
        # never wrote it (security-r8 SEC-R8-1: a cancellation during the close skipped it).
        m["host_manifest_missing"] = True
        flags.append(
            _flag(
                "host_log_tampered",
                "host/manifest.json missing in a trial with a host directory (the end of the "
                "run did not write it): the host records cannot be checked against their hashes",
            )
        )
    m |= sandbox_log_metrics(inputs.episode_log)
    flags += _sandbox_log_flags(m)
    if agent == "terminus-2":
        cut = [e for e in terminus_events if e.get("event") == "pane_capture_truncated"]
        m["pane_captures_truncated"] = len(cut)
        if cut:
            turns = sorted({int(_num(e.get("turn"))) for e in cut})
            flags.append(
                _flag(
                    "pane_capture_truncated",
                    f"{len(cut)} pane captures reached the {cut[0].get('bytes', 0):,}-byte cap "
                    f"(turns {turns[:8]}): those turns showed the visible screen instead of the "
                    "new output (security-r9 SEC-R9-3; the agent's own windows or floods)",
                )
            )
        failed_midway = [e for e in terminus_events if e.get("event") == "output_failed_midstream"]
        m["outputs_failed_midstream"] = len(failed_midway)
        ended = final_terminal_ends(terminus_events)
        m["terminal_ended"] = len(ended)
        m |= terminal_restart_metrics(terminus_events)
        if ended or episode.get("close_reason") == "terminal_ended":
            first = ended[0] if ended else {}
            at = _num(first.get("t"))
            minute = f" at minute {(at - started) / 60:.1f}" if at and started else ""
            why = (
                f", {first['reason']} after {first.get('restarts')} restarts"
                if first.get("reason")
                else ""
            )
            flags.append(
                _flag(
                    "terminal_ended",
                    f"the agent's own terminal ended{minute} (turn {first.get('turn')}, "
                    f"{first.get('where')}{why}): the loop stopped and the episode closed at "
                    "its deadline as 'terminal_ended' (security-r8 SEC-R8-3; not voided)",
                )
            )
        if m["terminal_restarts"]:
            restarts = [e for e in terminus_events if e.get("event") == "terminal_restart"]
            minutes = [
                round((_num(e.get("t")) - started) / 60, 1)
                for e in restarts
                if started and _num(e.get("t"))
            ]
            flags.append(
                _flag(
                    "terminal_restart",
                    f"the agent ended its own terminal and it was restarted "
                    f"{m['terminal_restarts']} times (minutes {minutes[:8]}; seen at "
                    f"{m['terminal_restart_where']}; {m['terminal_restart_dropped_commands']} "
                    "reply commands not sent): security-r8 SEC-R8-3 policy (b), not voided",
                )
            )
    if inputs.unexpected_agent_files:
        flags.append(
            _flag(
                "unexpected_agent_files",
                f"{len(inputs.unexpected_agent_files)} files in the trial's agent/ that the "
                f"harness does not put there (from the sandbox): "
                f"{inputs.unexpected_agent_files[:6]}",
            )
        )

    m |= final_metrics(export)
    flags += _final_flags(m)
    m["late_final_risks"] = late_final_risks(
        records,
        inputs.proxy_requests,
        m.get("gateway_restarts") or [],
        deadline,
        (export.get("stats") or {}).get("broker_restarts") or [],
    )
    if m["late_final_risks"]:
        flags.append(
            _flag(
                "final_at_risk",
                "in the last minute: " + "; ".join(m["late_final_risks"][:4]) + " (a `nas final` "
                "may have been lost or reported 'final is locked' after registering)",
            )
        )
    closed = unix(episode.get("closed_utc"))
    late = closed - deadline if closed is not None and deadline is not None else None
    m["close_late_s"] = _round(late, 1) if late is not None and late > 0 else 0.0
    clock_problems = [
        c
        for c in inputs.clock_checks
        if c.get("problem")
        and started is not None
        and started <= _num(c.get("t")) <= (closed or deadline or math.inf)
    ]
    m["host_clock_problems"] = len(clock_problems)
    clock_parts: list[str] = []
    close = episode.get("close_reason")
    if close in NORMAL_CLOSE and late is not None and late > t.late_close_max_s:
        # faults-r8 FR8-3: a broker unreachable at the deadline makes the close late too; that
        # is not the host clock's doing.
        cause = late_close_cause(export, inputs.episode_log, deadline, closed, late)
        m["late_close_cause"] = cause
        if cause is not None:
            flags.append(_flag("broker_unreachable_at_close", f"closed {late:.0f} s late: {cause}"))
        else:
            clock_parts.append(
                f"closed as {close!r} {late:.0f} s after the deadline (the Harbor host's clock "
                "behind the broker's?)"
            )
    if clock_problems:
        first = clock_problems[0]
        clock_parts.append(
            f"run_matrix's clock check found the host clock off the broker's "
            f"{len(clock_problems)} times during the episode (first: skew "
            f"{first.get('skew_s')} s, {first.get('problem')})"
        )
    if clock_parts:
        flags.append(_flag("host_clock", "; ".join(clock_parts)))
    return out | {"flags": flags, "notes": notes, "metrics": m}


# --------------------------------------------------------------------------------------------
# Batch


def robust_z(values: Mapping[str, float], floor: float) -> dict[str, float]:
    """(x - median) / (1.4826 MAD), with the MAD floored at `floor` / 1.4826."""
    if not values:
        return {}
    data = list(values.values())
    mid = statistics.median(data)
    mad = statistics.median(abs(v - mid) for v in data)
    scale = max(1.4826 * mad, floor)
    return {k: (v - mid) / scale for k, v in values.items()}


def add_outliers(episodes: Mapping[str, dict[str, Any]], t: Thresholds) -> None:
    """Flag within-batch outliers per harness on the OUTLIER_FLOORS metrics (in place)."""
    by_agent: dict[str, list[str]] = {}
    for episode_id, check in episodes.items():
        if check.get("metrics"):
            by_agent.setdefault(str(check["agent"]), []).append(episode_id)
    for members in by_agent.values():
        if len(members) < t.outlier_min_episodes:
            continue
        for metric, floor in OUTLIER_FLOORS.items():
            values = {
                e: float(v)
                for e in members
                if isinstance(v := episodes[e]["metrics"].get(metric), int | float)
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            }
            if len(values) < t.outlier_min_episodes:
                continue
            median = statistics.median(values.values())
            for episode_id, z in robust_z(values, floor).items():
                if z >= t.outlier_z:
                    episodes[episode_id]["flags"].append(
                        _flag(
                            f"outlier:{metric}",
                            f"{metric} {values[episode_id]:.3g} vs harness median {median:.3g} "
                            f"(robust z {z:.1f}, {len(values)} episodes)",
                        )
                    )


def add_recovery_lags(episodes: Mapping[str, dict[str, Any]]) -> dict[str, list[float]]:
    """Each harness's recovery lag after each provider outage of the batch (faults-r4 FR4-3):
    outages of episodes on one route that overlap in time are one outage; it ended no later than
    the first answered call after it in any of those episodes; an episode's lag is its own next
    answered call minus that. Stored per episode (`recovery_lags_s`) and returned by agent."""
    found: list[tuple[str, str, dict[str, Any]]] = []
    for episode_id, check in episodes.items():
        route = str((check.get("cell") or {}).get("route"))
        for outage in (check.get("metrics") or {}).get("provider_outages") or []:
            found.append((route, episode_id, outage))
    by_agent: dict[str, list[float]] = {}
    for route, episode_id, outage in found:
        group = [
            o
            for r, _, o in found
            if r == route
            and o["start"] <= outage["last_failure"]
            and outage["start"] <= o["last_failure"]
        ]
        answers = [o["answer"] for o in group if o["answer"] is not None]
        if outage["answer"] is None or not answers:
            continue
        lag = round(outage["answer"] - min(answers), 1)
        check = episodes[episode_id]
        check["metrics"].setdefault("recovery_lags_s", []).append(lag)
        by_agent.setdefault(str(check["agent"]), []).append(lag)
    return by_agent


def checker_sha256() -> str:
    """Hash of this module and the data loader: which checker produced a stored check."""
    here = Path(__file__)
    digest = hashlib.sha256()
    for path in (here, here.with_name("fairness_data.py")):
        if path.exists():
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def check_batch(
    batch: str, inputs: Sequence[EpisodeInputs], t: Thresholds | None = None
) -> dict[str, Any]:
    """The stored check of a batch (`runs/<batch>/FAIRNESS.json`)."""
    t = t or Thresholds()
    episodes = {i.episode_id: check_episode(i, t) for i in inputs}
    add_outliers(episodes, t)
    spread = add_start_offsets(episodes, inputs, t)
    lags = add_recovery_lags(episodes)
    codes: Counter[str] = Counter()
    for check in episodes.values():
        codes.update({f["code"] for f in check["flags"]})
    summary: dict[str, Any] = {
        "episodes": len(episodes),
        "flagged": sum(bool(c["flags"]) for c in episodes.values()),
        "by_code": dict(sorted(codes.items())),
    }
    if spread is not None and (spread > 0 or any(i.all_at_once for i in inputs)):
        summary["start_spread_s"] = spread
    if lags:
        # seconds from a provider outage's end (the batch's first answer after it on the route)
        # to each harness's next answered call, and each harness's gap from its last failure to
        # that answer (its retry gap at the end; an upper bound of its own lag). Native resumes
        # also stop within T-120 s, so an outage in the last minutes can leave a CLI unrecovered
        # (faults-r4 FR4-3)
        summary["recovery_lags_s"] = {a: sorted(v) for a, v in sorted(lags.items())}
    gaps: dict[str, list[float]] = {}
    for check in episodes.values():
        for outage in (check.get("metrics") or {}).get("provider_outages") or []:
            if outage.get("tail_gap_s") is not None:
                gaps.setdefault(str(check["agent"]), []).append(outage["tail_gap_s"])
    if gaps:
        summary["outage_tail_gaps_s"] = {a: sorted(v) for a, v in sorted(gaps.items())}
    return {
        "schema": SCHEMA,
        "batch": batch,
        "checked_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "checker_sha256": checker_sha256(),
        "thresholds": asdict(t),
        "summary": summary,
        "episodes": episodes,
    }


def add_start_offsets(
    episodes: dict[str, dict[str, Any]], inputs: Sequence[EpisodeInputs], t: Thresholds
) -> float | None:
    """Each episode's start after the batch's first (`start_offset_s`; fairness-r9 FR9-1: a
    batch run in waves, or a unit rerun alone, meets other provider load and time of day); in
    an `all_at_once` batch an episode that started more than `late_start_s` after the first is
    flagged `late_start`. Returns the batch's spread (None without two starts)."""
    starts: dict[str, float] = {}
    for i in inputs:
        episode = (i.export or {}).get("episode") or {}
        at = unix(episode.get("started_utc"))
        if at is not None and i.episode_id in episodes:
            starts[i.episode_id] = at
    if not starts:
        return None
    first = min(starts.values())
    together = {i.episode_id for i in inputs if i.all_at_once}
    for episode_id, at in starts.items():
        offset = round(at - first, 1)
        episodes[episode_id].setdefault("metrics", {})["start_offset_s"] = offset
        if episode_id in together and offset > t.late_start_s:
            episodes[episode_id]["flags"].append(
                _flag(
                    "late_start",
                    f"started {offset / 60:.1f} min after the batch's first episode in an "
                    "all_at_once batch (another wave or a lone rerun: other provider load and "
                    "time of day)",
                )
            )
    return round(max(starts.values()) - first, 1) if len(starts) > 1 else None


def summary_lines(check: Mapping[str, Any]) -> list[str]:
    """One line per episode: trial, cell and its flags."""
    lines: list[str] = []
    for episode_id, ep in sorted(check["episodes"].items(), key=lambda kv: str(kv[1].get("trial"))):
        cell = ep.get("cell") or {}
        who = f"{cell.get('agent')} {cell.get('model')}"
        codes = ", ".join(f["code"] for f in ep["flags"]) or "ok"
        lines.append(f"{episode_id}  {str(ep.get('trial')):34s} {who:46s} {codes}")
    summary = check["summary"]
    lines.append(
        f"{summary['flagged']} of {summary['episodes']} episodes flagged: {summary['by_code']}"
    )
    for key, label in (
        ("recovery_lags_s", "recovery lag after provider outages"),
        ("outage_tail_gaps_s", "last failure to next answer in provider outages"),
    ):
        if values := summary.get(key) or {}:
            lines.append(
                f"{label} (s, by harness): " + "; ".join(f"{a} {v}" for a, v in values.items())
            )
    return lines


def markdown(check: Mapping[str, Any]) -> str:
    """A readable report of a stored check (`FAIRNESS.md`)."""
    summary = check["summary"]
    lines = [
        f"# Fairness check: {check['batch']}",
        "",
        f"Checked {check['checked_utc']} (checker {check['checker_sha256'][:12]}). "
        f"{summary['flagged']} of {summary['episodes']} episodes flagged; by flag: "
        f"{summary['by_code'] or 'none'}. A flagged episode counts once it is reviewed "
        f"({REVIEW_FILE}: `scripts/fairness_check.py review`) or voided (VOID.json).",
        "",
        "| episode | trial | cell | flags |",
        "|---|---|---|---|",
    ]
    for episode_id, ep in sorted(check["episodes"].items(), key=lambda kv: str(kv[1].get("trial"))):
        cell = ep.get("cell") or {}
        text = "<br>".join(f"**{f['code']}**: {f['detail']}" for f in ep["flags"]) or "ok"
        lines.append(
            f"| {episode_id} | {ep.get('trial')} | {cell.get('agent')} / {cell.get('model')} / "
            f"{cell.get('effort')} | {text} |"
        )
    lines += ["", "Metrics per episode are in FAIRNESS.json (`episodes.<id>.metrics`).", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Reviews and the report gate


def cell_key(cell: Mapping[str, Any]) -> str:
    return f"cell:{cell.get('agent')}/{cell.get('route')}/{cell.get('model')}/{cell.get('effort')}"


def load_review(path: Path) -> dict[str, dict[str, Any]]:
    """FAIRNESS_REVIEW.json: {episode id or `cell:<agent>/<route>/<model>/<effort>`:
    {"flags": [codes reviewed, or "*"], "note": why they do not bias the comparison, "utc"}}."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object")
    out: dict[str, dict[str, Any]] = {}
    for key, entry in data.items():
        if not isinstance(entry, dict) or not str(entry.get("note") or "").strip():
            raise ValueError(f"{path}: review of {key} needs a note")
        flags = entry.get("flags")
        if not isinstance(flags, list) or not flags:
            raise ValueError(f"{path}: review of {key} needs the flag codes it covers")
        out[str(key)] = dict(entry)
    return out


def _covers(entry: Mapping[str, Any], code: str) -> bool:
    flags = [str(f) for f in entry.get("flags") or []]
    return "*" in flags or code in flags or code.split(":", 1)[0] in flags


def review_status(
    episode_id: str, check: Mapping[str, Any] | None, review: Mapping[str, Mapping[str, Any]]
) -> tuple[str, list[str], list[str]]:
    """("unchecked" | "ok" | "reviewed" | "unreviewed", flags not covered by a review, notes of
    the reviews that apply)."""
    if check is None:
        return "unchecked", [], []
    codes = [str(f["code"]) for f in check.get("flags") or []]
    if not codes:
        return "ok", [], []
    entries = [
        e for key in (episode_id, cell_key(check.get("cell") or {})) if (e := review.get(key))
    ]
    open_codes = [c for c in codes if not any(_covers(e, c) for e in entries)]
    notes = [str(e["note"]) for e in entries]
    return ("unreviewed" if open_codes else "reviewed"), open_codes, notes


@dataclass(frozen=True)
class BatchFairness:
    """A batch's stored check and its reviews, as report.py reads them."""

    check: dict[str, Any] | None
    review: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, batch_dir: Path) -> BatchFairness:
        path = batch_dir / FAIRNESS_FILE
        check = json.loads(path.read_text()) if path.exists() else None
        return cls(check, load_review(batch_dir / REVIEW_FILE))

    def status(self, episode_id: str) -> tuple[str, list[str], list[str]]:
        episodes = (self.check or {}).get("episodes") or {}
        return review_status(episode_id, episodes.get(episode_id), self.review)


def row_view(
    check: Mapping[str, Any] | None, episode_id: str, review: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The `fairness` block of a score row: the stored flags and their review state."""
    episode = ((check or {}).get("episodes") or {}).get(episode_id)
    state, open_codes, notes = review_status(episode_id, episode, review)
    return {
        "status": state,
        "flags": [f["code"] for f in (episode or {}).get("flags") or []],
        "unreviewed": open_codes,
        "review_notes": notes,
        "checker_sha256": (check or {}).get("checker_sha256"),
    }


def write_check(batch_dir: Path, check: Mapping[str, Any]) -> list[Path]:
    """FAIRNESS.json and FAIRNESS.md in the batch directory."""
    paths = [batch_dir / FAIRNESS_FILE, batch_dir / FAIRNESS_TEXT]
    tmp = paths[0].with_suffix(".tmp")
    tmp.write_text(json.dumps(check, indent=1, default=str) + "\n")
    tmp.replace(paths[0])
    paths[1].write_text(markdown(check))
    return paths


def manifest_block(check: Mapping[str, Any]) -> dict[str, Any]:
    """The summary run_matrix and fairness_check.py keep in manifest.json (`fairness`)."""
    return {
        "file": FAIRNESS_FILE,
        "checked_utc": check["checked_utc"],
        "checker_sha256": check["checker_sha256"],
        **check["summary"],
        "flagged_episodes": {
            e: [f["code"] for f in c["flags"]] for e, c in check["episodes"].items() if c["flags"]
        },
        # Per episode: how often and when it compacted, and its largest prompt (soak-r2
        # SOAK-R2-2: only Codex compacted within 2 h; the report lists these per cell).
        "compactions": {
            e: compaction_view(c.get("metrics") or {}) for e, c in check["episodes"].items()
        },
        # Per episode: the reasoning state (Terminus-2), the LLM transport, the recovery lags
        # after provider outages and the reasoning per call by hour (hardening round 4).
        "episode_facts": {
            e: episode_facts(c.get("metrics") or {}) for e, c in check["episodes"].items()
        },
    }


def episode_facts(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """An episode's round-4 facts for the manifest and the report: whether Terminus-2 turned its
    reasoning state off (and the reasoning share before and after), the minute of a switch from
    WebSocket to HTTP, recovery lags after provider outages, reasoning per call by hour."""
    fallbacks = metrics.get("transport_fallbacks") or []
    return {
        "state_disabled": metrics.get("state_disabled"),
        "state_off_s": metrics.get("state_off_s"),
        "state_off_periods": metrics.get("state_off_periods") or [],
        "state_reenables": metrics.get("state_reenables"),
        "reasoning_share_before_disable": metrics.get("reasoning_share_before_disable"),
        "reasoning_share_after_disable": metrics.get("reasoning_share_after_disable"),
        "transport_fallback_min": fallbacks[0].get("minute") if fallbacks else None,
        "recovery_lags_s": metrics.get("recovery_lags_s") or [],
        "reasoning_by_hour": metrics.get("reasoning_by_hour") or [],
        # endpoint speed (fairness-r6 FR6-8)
        "median_latency_s": metrics.get("median_latency_s"),
        "median_ttfb_s": metrics.get("median_ttfb_s"),
        "output_tok_per_s": metrics.get("output_tok_per_s"),
        # turns lost and observations cut, per cell (fairness-r7 FR7-3)
        "lost_turn_share": metrics.get("lost_turn_share"),
        "truncation_share": metrics.get("truncation_share"),  # fairness-r7 FR7-8
        "parse_error_kinds": metrics.get("parse_error_kinds") or {},
        "observation_cut": metrics.get("observation_cut"),
        "observation_cut_omitted_bytes": metrics.get("observation_cut_omitted_bytes"),
        "reasoning_share_parsed": metrics.get("reasoning_share_parsed"),
        "reasoning_share_parse_error": metrics.get("reasoning_share_parse_error"),
        # the compaction trigger's content (fairness-r7 FR7-4)
        "first_prompt_tokens": metrics.get("first_prompt_tokens"),
        "context_count_ratio": metrics.get("context_count_ratio"),
        # the host loop and the host (soak-r7 SOAK-R7-2, faults-r7 FR7-1), state retention
        # (fairness-r7 FR7-1)
        "host_silence_s": metrics.get("host_silence_s"),
        "host_stall_seconds": metrics.get("host_stall_seconds"),
        "state_growth_short_share": metrics.get("state_growth_short_share"),
        # terminals the agent ended itself and the harness restarted (2026-11-16)
        "terminal_restarts": metrics.get("terminal_restarts"),
    }


def compaction_view(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """An episode's compactions: count, first time (minutes from the start), largest prompt."""
    view = {
        "count": metrics.get("compactions"),
        "first_min": metrics.get("first_compaction_min"),
        "max_prompt_tokens": metrics.get("max_prompt_tokens"),
    }
    if (unanswered := metrics.get("summary_answers_unanswered")) is not None:
        view["answers_unanswered"] = unanswered  # Terminus-2 (soak-r6 SOAK-R6-2)
    if (notices := metrics.get("precompact_notices")) is not None:  # Terminus-2, 2026-11-16
        view["notices"] = notices
        view["notice_turns_without_commands"] = metrics.get("precompact_turns_without_commands")
        view["summaries_without_notice"] = metrics.get("summaries_without_notice")
        view["summaries_reactive_in_notice_turn"] = metrics.get("summaries_reactive_in_notice_turn")
    return view
