"""Extract token usage (and cost where the CLI reports it) from native coding-agent transcripts.

- Claude Code: `$CLAUDE_CONFIG_DIR/projects/<cwd-slug>/<session>.jsonl`. The `cost-state` record
  (written at session end) has cumulative `totalCostUSD` + per-model `modelUsage`; if it is
  missing (process killed hard) we sum `message.usage` over assistant entries, deduped by message id.
  Cost is Claude Code's client-side list-price estimate; for non-Anthropic models behind a gateway
  it is wrong (`costBasis: "unknown"`), so price those from the gateway instead.
- Codex: `$CODEX_HOME/sessions/YYYY/MM/DD/rollout-*.jsonl`. `event_msg/token_count.info.total_token_usage`
  is cumulative per thread, so take the last one per rollout file. `input_tokens` includes
  `cached_input_tokens`. Codex reports no cost; pass a price table to get one.
- Gemini CLI: `$HOME/.gemini/tmp/<project>/chats/session-*.jsonl`. Each `type == "gemini"` record has
  `tokens` and `model`; records are re-emitted with the same id, so dedupe by id.

Usage: python usage.py {claude,codex,gemini} <config-dir> [--prices prices.json]
prices.json: {"<model>": {"input": usd_per_mtok, "cached_input": ..., "output": ...}}
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

Usage = dict[str, dict[str, float]]  # model -> counter -> value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line truncated by a hard kill
    return rows


def claude_usage(config_dir: Path) -> Usage:
    out: Usage = defaultdict(lambda: defaultdict(float))
    for session in config_dir.glob("projects/*/*.jsonl"):
        rows = _jsonl(session)
        cost_states = [r for r in rows if r.get("type") == "cost-state"]
        if cost_states:
            for model, mu in cost_states[-1]["modelUsage"].items():
                for key in (
                    "inputTokens",
                    "outputTokens",
                    "cacheReadInputTokens",
                    "cacheCreationInputTokens",
                    "costUSD",
                ):
                    out[model][key] += mu.get(key, 0)
            continue
        seen: dict[str, dict[str, Any]] = {}
        for r in rows:
            msg: dict[str, Any] = r.get("message") or {}
            if r.get("type") == "assistant" and msg.get("id") and msg.get("usage"):
                seen[msg["id"]] = msg
        for msg in seen.values():
            u = msg["usage"]
            m = out[msg.get("model", "unknown")]
            m["inputTokens"] += u.get("input_tokens", 0)
            m["outputTokens"] += u.get("output_tokens", 0)
            m["cacheReadInputTokens"] += u.get("cache_read_input_tokens", 0)
            m["cacheCreationInputTokens"] += u.get("cache_creation_input_tokens", 0)
    return out


def codex_usage(codex_home: Path) -> Usage:
    out: Usage = defaultdict(lambda: defaultdict(float))
    for rollout in codex_home.glob("sessions/**/rollout-*.jsonl"):
        model = "unknown"
        last: dict[str, float] | None = None
        for r in _jsonl(rollout):
            if not isinstance(r.get("payload"), dict):
                continue
            p: dict[str, Any] = r["payload"]
            if r.get("type") == "turn_context" and p.get("model"):
                model = str(p["model"])
            if p.get("type") == "token_count" and p.get("info"):
                last = p["info"]["total_token_usage"]
        if last is not None:
            for key, val in last.items():
                out[model][key] += val
    return out


def gemini_usage(home: Path) -> Usage:
    out: Usage = defaultdict(lambda: defaultdict(float))
    for chat in home.glob(".gemini/tmp/*/chats/*.jsonl"):
        latest: dict[str, dict[str, Any]] = {}
        for r in _jsonl(chat):
            if r.get("type") == "gemini" and r.get("tokens") and r.get("model"):
                latest[r["id"]] = r
        for r in latest.values():
            for key, val in r["tokens"].items():
                out[r.get("model", "unknown")][key] += val
    return out


def add_cost(usage: Usage, cli: str, prices: dict[str, dict[str, float]]) -> None:
    """Fill `costUSD` from a price table for CLIs that do not report cost (codex, gemini)."""
    for model, u in usage.items():
        p = prices.get(model)
        if p is None or cli == "claude":
            continue
        if cli == "codex":
            cached = u.get("cached_input_tokens", 0)
            uncached = u.get("input_tokens", 0) - cached
            out_tok = u.get("output_tokens", 0)  # reasoning tokens are included in output_tokens
        else:
            cached = u.get("cached", 0)
            uncached = u.get("input", 0) - cached
            out_tok = u.get("output", 0) + u.get("thoughts", 0)
        u["costUSD"] = (
            uncached * p["input"]
            + cached * p.get("cached_input", p["input"])
            + out_tok * p["output"]
        ) / 1e6


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("cli", choices=["claude", "codex", "gemini"])
    p.add_argument(
        "config_dir", type=Path, help="CLAUDE_CONFIG_DIR, CODEX_HOME, or the HOME used for gemini"
    )
    p.add_argument("--prices", type=Path)
    args = p.parse_args()
    usage = {"claude": claude_usage, "codex": codex_usage, "gemini": gemini_usage}[args.cli](
        args.config_dir
    )
    if args.prices:
        add_cost(usage, args.cli, json.loads(args.prices.read_text()))
    print(json.dumps(usage, indent=2))


if __name__ == "__main__":
    main()
