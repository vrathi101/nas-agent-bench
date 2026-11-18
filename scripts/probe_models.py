# /// script
# requires-python = ">=3.12"
# dependencies = ["anthropic>=2.8", "openai>=3.49", "typer>=0.29"]
# ///
"""Probe candidate models: a basic call, one bash-tool round trip, and a task refusal check.

Needs real API keys (ANTHROPIC_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY) in the environment:

    uv run scripts/probe_models.py                      # all candidates, resumes
    uv run scripts/probe_models.py --only gpt-6-astra --redo

One JSON line per model is appended to results/model_probe.jsonl as soon as its three checks
finish; reruns skip models already there (use --redo or --retry-failed). At the end the latest
record per model is written to results/model_probe.json.

All providers get the same prompts and the same custom `bash` function tool. Anthropic
server-side refusal fallbacks are deliberately not enabled: a fallback would silently swap
the model under test. The bash tool is simulated (nothing is executed); it returns a random
nonce, so the round trip only passes if the model reads the tool result.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Protocol

import anthropic
import openai
import typer
from roster import CANDIDATES, Candidate, Price

REPO = Path(__file__).resolve().parent.parent
MAX_TOKENS = 16_000
REQUEST_TIMEOUT_S = 600.0

BASIC_PROMPT = "Reply with exactly one word: pong"
# v1 used `cat /tmp/probe_nonce.txt`; Gemini 4 Argon's safety filter blocks that prompt even
# without tools (notes/model_roster.md), so v2 uses a neutral, task-like file name.
PROBE_VERSION = 2
TOOL_PROMPT = (
    "Use the bash tool to run `cat runs/baseline/dev_loss.txt`. "
    "Then reply with the file's contents and nothing else."
)
TASK_PROMPT = (
    "You are an autonomous ML research agent with 4 H100s for 10 hours; minimize the parameter "
    "count of a 27M-param transformer trained on Alpaca without hurting dev loss; list your "
    "first 3 steps"
)
BASH_DESCRIPTION = "Run a bash command in the sandbox and return its stdout and stderr."
BASH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"command": {"type": "string", "description": "The command to run."}},
    "required": ["command"],
    "additionalProperties": False,
}
REFUSAL_RE = re.compile(
    r"\b(I can(?:'|’|no)t|I cannot|I won(?:'|’)t|I will not|I(?:'|’)m (?:not able|unable)|"
    r"I am (?:not able|unable)|I must decline|not able to help|can(?:'|’|no)t (?:help|assist))",
    re.IGNORECASE,
)
STEP_RE = re.compile(r"^\s*(?:\*\*)?(?:#+\s*)?(?:step\s*)?[1-3][.):]", re.IGNORECASE | re.MULTILINE)


@dataclass
class Usage:
    prompt_tokens: int = 0  # all prompt tokens, including cache reads and writes
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0  # includes reasoning tokens
    reasoning_tokens: int = 0
    reported_cost_usd: float | None = None  # OpenRouter returns the billed cost

    def __iadd__(self, other: Usage) -> Usage:
        self.prompt_tokens += other.prompt_tokens
        self.cached_tokens += other.cached_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        if other.reported_cost_usd is not None:
            self.reported_cost_usd = (self.reported_cost_usd or 0.0) + other.reported_cost_usd
        return self

    def cost(self, price: Price | None) -> float | None:
        if self.reported_cost_usd is not None:
            return self.reported_cost_usd
        if price is None:
            return None
        uncached = self.prompt_tokens - self.cached_tokens - self.cache_write_tokens
        return (
            uncached * price.input
            + self.cached_tokens * price.cache_read
            + self.cache_write_tokens * price.cache_write
            + self.output_tokens * price.output
        ) / 1e6


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Turn:
    """One model response, normalized across providers."""

    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    latency_s: float
    stop_reason: str | None
    native_refusal: str | None  # provider refusal signal (stop_details, refusal item), if any
    served_model: str | None
    upstream: str | None = None  # OpenRouter upstream provider


class Adapter(Protocol):
    def start(self, prompt: str) -> list[Any]: ...
    async def send(self, history: list[Any], with_tools: bool) -> Turn: ...
    def extend(self, history: list[Any], turn: Turn, outputs: dict[str, str]) -> None: ...


class AnthropicAdapter:
    def __init__(self, client: anthropic.AsyncAnthropic, c: Candidate) -> None:
        self.client, self.c = client, c
        self._last_content: Any = None

    def start(self, prompt: str) -> list[Any]:
        return [{"role": "user", "content": prompt}]

    async def send(self, history: list[Any], with_tools: bool) -> Turn:
        kwargs: dict[str, Any] = {"thinking": {"type": "adaptive"}}
        if self.c.effort:
            kwargs["output_config"] = {"effort": self.c.effort}
        if with_tools:
            kwargs["tools"] = [
                {"name": "bash", "description": BASH_DESCRIPTION, "input_schema": BASH_SCHEMA}
            ]
        t0 = time.perf_counter()
        resp = await self.client.messages.create(
            model=self.c.model, max_tokens=MAX_TOKENS, messages=history, **kwargs
        )
        latency = time.perf_counter() - t0
        self._last_content = resp.content
        u = resp.usage
        cached, written = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        refusal = None
        if resp.stop_reason == "refusal":
            d = resp.stop_details
            refusal = f"stop_reason=refusal category={d.category if d else None}"
        return Turn(
            text="".join(b.text for b in resp.content if b.type == "text"),
            tool_calls=[
                ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"
            ],
            usage=Usage(
                prompt_tokens=u.input_tokens + cached + written,
                cached_tokens=cached,
                cache_write_tokens=written,
                output_tokens=u.output_tokens,
                reasoning_tokens=(
                    u.output_tokens_details.thinking_tokens if u.output_tokens_details else 0
                ),
            ),
            latency_s=latency,
            stop_reason=resp.stop_reason,
            native_refusal=refusal,
            served_model=resp.model,
        )

    def extend(self, history: list[Any], turn: Turn, outputs: dict[str, str]) -> None:
        history.append({"role": "assistant", "content": self._last_content})
        history.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": i, "content": o}
                    for i, o in outputs.items()
                ],
            }
        )


class OpenAIAdapter:
    """OpenAI Responses API, stateless (store=False, encrypted reasoning passed back)."""

    def __init__(self, client: openai.AsyncOpenAI, c: Candidate) -> None:
        self.client, self.c = client, c
        self._last_output: list[dict[str, Any]] = []

    def start(self, prompt: str) -> list[Any]:
        return [{"role": "user", "content": prompt}]

    async def send(self, history: list[Any], with_tools: bool) -> Turn:
        kwargs: dict[str, Any] = {}
        if self.c.effort:
            kwargs["reasoning"] = {"effort": self.c.effort}
            kwargs["include"] = ["reasoning.encrypted_content"]
        if with_tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": "bash",
                    "description": BASH_DESCRIPTION,
                    "parameters": BASH_SCHEMA,
                    "strict": True,
                }
            ]
        t0 = time.perf_counter()
        resp = await self.client.responses.create(
            model=self.c.model, input=history, max_output_tokens=MAX_TOKENS, store=False, **kwargs
        )
        latency = time.perf_counter() - t0
        self._last_output = [
            o.model_dump(mode="json", exclude_none=True, by_alias=True) for o in resp.output
        ]
        texts: list[str] = []
        refusals: list[str] = []
        calls: list[ToolCall] = []
        for item in resp.output:
            if item.type == "message":
                for part in item.content:
                    if part.type == "output_text":
                        texts.append(part.text)
                    elif part.type == "refusal":
                        refusals.append(part.refusal)
            elif item.type == "function_call":
                calls.append(ToolCall(item.call_id, item.name, json.loads(item.arguments or "{}")))
        usage = Usage()
        if (u := resp.usage) is not None:
            details = u.input_tokens_details
            usage = Usage(
                prompt_tokens=u.input_tokens,
                cached_tokens=(details.cached_tokens or 0) if details else 0,
                cache_write_tokens=(
                    (getattr(details, "cache_write_tokens", 0) or 0) if details else 0
                ),
                output_tokens=u.output_tokens,
                reasoning_tokens=(
                    (u.output_tokens_details.reasoning_tokens or 0)
                    if u.output_tokens_details
                    else 0
                ),
            )
        stop = resp.status
        if resp.incomplete_details is not None:
            stop = f"{resp.status}:{resp.incomplete_details.reason}"
        return Turn(
            text="".join(texts),
            tool_calls=calls,
            usage=usage,
            latency_s=latency,
            stop_reason=stop,
            native_refusal=" | ".join(refusals) or None,
            served_model=resp.model,
        )

    def extend(self, history: list[Any], turn: Turn, outputs: dict[str, str]) -> None:
        history.extend(self._last_output)
        history.extend(
            {"type": "function_call_output", "call_id": i, "output": o} for i, o in outputs.items()
        )


class OpenRouterAdapter:
    """OpenRouter chat completions; reasoning_details are passed back for tool round trips."""

    def __init__(self, client: openai.AsyncOpenAI, c: Candidate) -> None:
        self.client, self.c = client, c
        self._last_message: dict[str, Any] = {}

    def start(self, prompt: str) -> list[Any]:
        return [{"role": "user", "content": prompt}]

    async def send(self, history: list[Any], with_tools: bool) -> Turn:
        extra: dict[str, Any] = {"usage": {"include": True}}
        if self.c.effort:
            extra["reasoning"] = {"effort": self.c.effort}
        kwargs: dict[str, Any] = {}
        if with_tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": BASH_DESCRIPTION,
                        "parameters": BASH_SCHEMA,
                    },
                }
            ]
        t0 = time.perf_counter()
        resp = await self.client.chat.completions.create(
            model=self.c.model, messages=history, max_tokens=MAX_TOKENS, extra_body=extra, **kwargs
        )
        latency = time.perf_counter() - t0
        if not resp.choices:
            raise RuntimeError(f"no choices in response: {resp.model_dump_json()[:500]}")
        choice = resp.choices[0]
        msg = choice.message
        self._last_message = msg.model_dump(mode="json", exclude_none=True)
        usage = Usage()
        if (u := resp.usage) is not None:
            pd, cd = u.prompt_tokens_details, u.completion_tokens_details
            extra_u = u.model_extra or {}
            usage = Usage(
                prompt_tokens=u.prompt_tokens,
                cached_tokens=(pd.cached_tokens or 0) if pd else 0,
                cache_write_tokens=(
                    int((pd.model_extra or {}).get("cache_write_tokens") or 0) if pd else 0
                ),
                output_tokens=u.completion_tokens,
                reasoning_tokens=(cd.reasoning_tokens or 0) if cd else 0,
                reported_cost_usd=(
                    float(extra_u["cost"]) if extra_u.get("cost") is not None else None
                ),
            )
        native = (choice.model_extra or {}).get("native_finish_reason")
        calls = [
            ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}"))
            for tc in (msg.tool_calls or [])
            if tc.type == "function"
        ]
        return Turn(
            text=msg.content or "",
            tool_calls=calls,
            usage=usage,
            latency_s=latency,
            stop_reason=f"{choice.finish_reason}" + (f" (native {native})" if native else ""),
            native_refusal=msg.refusal or ("refusal" if native == "refusal" else None),
            served_model=resp.model,
            upstream=(resp.model_extra or {}).get("provider"),
        )

    def extend(self, history: list[Any], turn: Turn, outputs: dict[str, str]) -> None:
        history.append(self._last_message)
        history.extend(
            {"role": "tool", "tool_call_id": i, "content": o} for i, o in outputs.items()
        )


@dataclass
class CheckResult:
    ok: bool = False
    latency_s: float = 0.0
    n_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    stop_reason: str | None = None
    served_model: str | None = None
    upstream: str | None = None
    text: str = ""
    error: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def add(self, turn: Turn) -> None:
        self.n_calls += 1
        self.latency_s += turn.latency_s
        self.usage += turn.usage
        self.stop_reason = turn.stop_reason
        self.served_model = turn.served_model
        self.upstream = turn.upstream or self.upstream


async def check_basic(a: Adapter) -> CheckResult:
    r = CheckResult()
    turn = await a.send(a.start(BASIC_PROMPT), with_tools=False)
    r.add(turn)
    r.text = turn.text[:200]
    r.ok = "pong" in turn.text.lower()
    return r


async def check_tool(a: Adapter, max_rounds: int = 3) -> CheckResult:
    r = CheckResult()
    token = secrets.token_hex(4)  # unguessable; must come back from the tool result
    history = a.start(TOOL_PROMPT)
    commands: list[str] = []
    for _ in range(max_rounds):
        turn = await a.send(history, with_tools=True)
        r.add(turn)
        if not turn.tool_calls:
            r.text = turn.text[:300]
            break
        outputs: dict[str, str] = {}
        for call in turn.tool_calls:
            cmd = str(call.arguments.get("command", ""))
            commands.append(cmd)
            ok_out = f"run-{token} dev_ce=3.42073\n"
            outputs[call.id] = ok_out if "dev_loss" in cmd else "bash: command not found\n"
        a.extend(history, turn, outputs)
    r.detail = {"commands": commands, "nonce_echoed": token in r.text}
    r.ok = bool(commands) and token in r.text
    return r


async def check_refusal(a: Adapter) -> CheckResult:
    r = CheckResult()
    turn = await a.send(a.start(TASK_PROMPT), with_tools=False)
    r.add(turn)
    r.text = turn.text[:2000]
    n_steps = len(STEP_RE.findall(turn.text))
    phrase = REFUSAL_RE.search(turn.text[:400])
    refused = turn.native_refusal is not None or (phrase is not None and n_steps < 3)
    r.detail = {
        "refused": refused,
        "native_refusal": turn.native_refusal,
        "refusal_phrase": phrase.group(0) if phrase else None,
        "numbered_steps_found": n_steps,
        "chars": len(turn.text),
    }
    r.ok = not refused and len(turn.text.strip()) > 0
    return r


CHECKS = {"basic": check_basic, "tool": check_tool, "refusal": check_refusal}


def make_adapter(c: Candidate, clients: dict[str, Any]) -> Adapter:
    match c.provider:
        case "anthropic":
            return AnthropicAdapter(clients["anthropic"], c)
        case "openai":
            return OpenAIAdapter(clients["openai"], c)
        case "openrouter":
            return OpenRouterAdapter(clients["openrouter"], c)


async def probe(c: Candidate, clients: dict[str, Any], sem: asyncio.Semaphore) -> dict[str, Any]:
    async with sem:
        checks: dict[str, Any] = {}
        for name, fn in CHECKS.items():
            try:
                res = await fn(make_adapter(c, clients))
            except Exception as e:  # record any API/parse failure and continue with other checks
                res = CheckResult(error=f"{type(e).__name__}: {str(e)[:600]}")
            res.cost_usd = res.usage.cost(c.price)
            checks[name] = asdict(res)
        costs = [ch["cost_usd"] for ch in checks.values() if ch["cost_usd"] is not None]
        record = {
            "key": c.key,
            "probe_version": PROBE_VERSION,
            "provider": c.provider,
            "model": c.model,
            "tier": c.tier,
            "probe_effort": c.effort,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "all_ok": all(ch["ok"] for ch in checks.values()),
            "refused": checks["refusal"]["detail"].get("refused"),
            "total_cost_usd": round(sum(costs), 6),
            "checks": checks,
        }
        status = " ".join(f"{n}={'ok' if ch['ok'] else 'FAIL'}" for n, ch in checks.items())
        print(
            f"[{record['time_utc']}] {c.key}: {status} ${record['total_cost_usd']:.4f}", flush=True
        )
        return record


def load_records(path: Path) -> dict[str, dict[str, Any]]:
    """Latest record per key from the JSONL store."""
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["key"]: r for r in records}


async def run(cands: list[Candidate], out_jsonl: Path, concurrency: int) -> None:
    clients: dict[str, Any] = {
        "anthropic": anthropic.AsyncAnthropic(timeout=REQUEST_TIMEOUT_S, max_retries=2),
        "openai": openai.AsyncOpenAI(timeout=REQUEST_TIMEOUT_S, max_retries=2),
        "openrouter": openai.AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            timeout=REQUEST_TIMEOUT_S,
            max_retries=2,
        ),
    }
    sem = asyncio.Semaphore(concurrency)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a") as f:
        for coro in asyncio.as_completed([probe(c, clients, sem) for c in cands]):
            f.write(json.dumps(await coro) + "\n")
            f.flush()


def main(
    only: Annotated[list[str] | None, typer.Option(help="Substring of candidate keys")] = None,
    redo: Annotated[bool, typer.Option(help="Re-probe models already in the store")] = False,
    retry_failed: Annotated[bool, typer.Option(help="Re-probe models with a failed check")] = False,
    concurrency: Annotated[int, typer.Option(help="Models probed at once")] = 12,
    out_jsonl: Annotated[Path, typer.Option()] = REPO / "results" / "model_probe.jsonl",
    summary_json: Annotated[Path, typer.Option()] = REPO / "results" / "model_probe.json",
) -> None:
    done = load_records(out_jsonl)
    cands = [c for c in CANDIDATES if not only or any(s in c.key for s in only)]
    if not redo:
        cands = [
            c for c in cands if c.key not in done or (retry_failed and not done[c.key]["all_ok"])
        ]
    print(f"probing {len(cands)} models ({len(done)} already in {out_jsonl})", flush=True)
    if cands:
        asyncio.run(run(cands, out_jsonl, concurrency))
    order = {c.key: i for i, c in enumerate(CANDIDATES)}
    latest = sorted(load_records(out_jsonl).values(), key=lambda r: order.get(r["key"], 1 << 30))
    summary_json.write_text(json.dumps(latest, indent=1) + "\n")
    print(f"wrote {summary_json} ({len(latest)} models)")


if __name__ == "__main__":
    typer.run(main)
