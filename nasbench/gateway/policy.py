"""Request policy for each upstream API format (pure functions over the parsed JSON body).

Every function checks one request body against the episode key, rewrites it in place where the
policy pins a value, and returns the list of rewrites (empty = body unchanged, forward the original
bytes). A request that is not allowed raises `PolicyViolation`; the gateway answers 400 and logs
it. The rules (DESIGN section 6):

- the model must equal the key's model exactly (no aliases, suffixes such as `:online`, lists);
- only client-side tools: Anthropic tools without a type (or `custom`), in `tools` and in
  definitions added mid-conversation (`tool_addition` blocks in any message, at any depth;
  security-r6 SEC-R6-1), OpenAI `function` /
  `custom` / `namespace` (recursively, also inside Codex `additional_tools` input items), and on
  the openai route `tool_search` with `"execution": "client"` (Codex's local search over its own
  deferred tools; the tools a `tool_search_output` loads are checked too; fairness-r4 FR4-1),
  OpenRouter chat `function`, Gemini `functionDeclarations`; everything else (web search/fetch,
  code execution, MCP, computer use, file search, image generation, advisor, ...) is rejected;
- no server-side resources or state: Anthropic `mcp_servers` / `container` and server-side
  compaction (`context_management.edits` of type `compact_*`, whose pass the top-level usage
  leaves out; security-r2 SEC-R2-2; refused on every route that reaches Anthropic: `/anthropic`,
  OpenRouter `/messages`, chat and Responses, security-r3 SEC-R3-3; `clear_thinking_*` /
  `clear_tool_uses_*` pass), OpenAI
  `conversation` / `prompt` / `background` / `item_reference` / stored `previous_response_id`,
  Gemini `cachedContent`, and no media fetched by URL or file id (images and documents must be
  inline data), since a provider fetching a URL is internet access;
- the key's model must be in the model roster (`nasbench/roster.toml`) for the key's route, and
  not excluded; the roster maps the key's effort level to what each model takes
  (`Entry.effort`), and the gateway pins it (Anthropic `output_config.effort`, also on
  mid-conversation system messages; OpenAI and OpenRouter `reasoning.effort`; Gemini
  `thinkingConfig`), and so is every other way to skip or cap the thinking that level implies
  (SEC-7): Anthropic `thinking` is always adaptive (`disabled`, `enabled` with a budget or no
  field at all become `{"type": "adaptive"}`), or for the roster's pre-adaptive `budget` models
  always `enabled` with the level's budget; OpenAI effort `none` / `minimal` become the key's
  level; OpenRouter's `reasoning.enabled` / `reasoning.max_tokens` and top-level `thinking` are
  removed; models without reasoning (effort `none`) get no reasoning field at all;
- `speed`, `service_tier`, `fallbacks`, `inference_geo`, OpenAI `access_programs` and
  `reasoning.mode` are removed (standard tier, default serving), OpenAI `store` is forced to
  false, OpenRouter's provider order is pinned to the roster's `provider` with fallbacks off, and
  OpenRouter `plugins`, `web_search_options`, `models` and `preset` are rejected;
- OpenRouter chat and Responses also lose `verbosity`, `output_config` and `text.verbosity`:
  OpenRouter maps them onto Anthropic's `output_config.effort` (security-r1, measured with
  `debug.echo_upstream_body`: chat `verbosity: max` reached Anthropic as effort `max`), so they
  are another way around the effort pin. They are removed for every OpenRouter model alike; no
  measured harness sends them on these routes. OpenRouter `/messages` keeps the
  `output_config.effort` that `anthropic_messages` pinned.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from nasbench.gateway.keys import KeyRecord
from nasbench.roster import MIN_BUDGET_TOKENS, Entry, RosterError, roster

JSON = dict[str, Any]
Rewrites = list[str]
Transport = Literal["http", "ws"]

# OpenRouter provider pins come from the roster (`provider`, one endpoint family per model, chosen
# as described in notes/roster_v2.md: the first-party provider where this account may use it,
# else a major provider at the model's native precision with prompt caching). A batch may
# override them (`provider_overrides`, by exact model id or `<vendor>/`), e.g. for a pilot.

OPENAI_CLIENT_TOOLS = frozenset({"function", "custom", "namespace"})
GEMINI_METHODS = frozenset({"generateContent", "streamGenerateContent", "countTokens"})
GEMINI_FIELDS = frozenset(
    {"contents", "systeminstruction", "tools", "toolconfig", "generationconfig", "safetysettings"}
)
_GEMINI_THINKING_LEVEL = {"low": "LOW", "medium": "MEDIUM"}  # anything higher maps to HIGH


class PolicyViolation(Exception):
    """A request the gateway refuses. `code` is a short machine label for the logs."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _dict(value: Any) -> JSON | None:
    return value if isinstance(value, dict) else None


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _norm(name: str) -> str:
    """A field name with case and underscores ignored (every spelling a lenient parser takes)."""
    return name.replace("_", "").lower()


def check_model(body: JSON, model: str) -> None:
    if body.get("model") != model:
        raise PolicyViolation(
            "model", f"model {body.get('model')!r} is not allowed; this key is bound to {model!r}"
        )


def roster_entry(key: KeyRecord) -> Entry:
    """The key's model in the roster, on the key's route; unknown or excluded models are refused
    (a broken one is let through: its failures are logged like any upstream error)."""
    entry = roster().find(key.model, key.route)
    if entry is None:
        raise PolicyViolation(
            "model", f"{key.model!r} is not in the model roster for the {key.route} route"
        )
    if entry.state == "excluded":
        raise PolicyViolation("model", f"{key.model!r} is excluded: {entry.reason}")
    return entry


def wire_effort(entry: Entry, level: str) -> str | None:
    """What the model takes for the key's effort level (None: send no reasoning field)."""
    try:
        return entry.wire_effort(level)
    except RosterError as exc:
        raise PolicyViolation("effort", str(exc)) from None


def _reject_fields(body: JSON, fields: Sequence[str], code: str = "server_state") -> None:
    for name in fields:
        if body.get(name) not in (None, [], {}, False):
            raise PolicyViolation(code, f"`{name}` is not allowed through the nasbench gateway")


def _strip(body: JSON, fields: Sequence[str], rewrites: Rewrites, where: str = "") -> None:
    for name in fields:
        if name in body:
            del body[name]
            rewrites.append(f"removed {where}{name}")


def _pin(container: JSON, field: str, value: Any, rewrites: Rewrites, where: str) -> None:
    if container.get(field) != value:
        rewrites.append(f"{where}{field}: {container.get(field)!r} -> {value!r}")
        container[field] = value


# Dict types whose `input` is model-written tool-call arguments (Anthropic `tool_use` and
# `server_tool_use` blocks): JSON the model wrote, never fetched, so the media walk skips it.
TOOL_INPUT_BLOCKS = frozenset({"tool_use", "server_tool_use"})


def _dicts(node: Any) -> Iterator[JSON]:
    """Every dict under `node` (depth first, in document order), whatever its `type`. Only
    model-written tool-call arguments are skipped: the `input` of a `tool_use` /
    `server_tool_use` block and Gemini `functionCall` / `function_call` values. A dict's own
    `type` never hides its subtree (security-r3 SEC-R3-1: a chat or Anthropic *message* typed
    `tool_use`, an extra key OpenRouter ignores, hid its `image_url` and `document` parts from
    the media check, and OpenRouter fetched them). Iterative, like `usage.prompt_chars`: a deeply
    nested body must not raise RecursionError (an unlogged 500; security-r1 SEC-R1-5)."""
    stack: list[Any] = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            yield item
            tool_block = item.get("type") in TOOL_INPUT_BLOCKS
            stack.extend(
                v
                for k, v in reversed(item.items())
                if isinstance(v, dict | list)
                and k not in ("functionCall", "function_call")
                and not (tool_block and k == "input")
            )
        elif isinstance(item, list):
            stack.extend(v for v in reversed(item) if isinstance(v, dict | list))


def _path_to(node: Any, path: str, target: JSON) -> str:
    """The path of `target` (by identity) under `node`, for an error message."""
    stack: list[tuple[Any, str]] = [(node, path)]
    while stack:
        item, where = stack.pop()
        if item is target:
            return where
        if isinstance(item, dict):
            stack.extend((v, f"{where}.{k}") for k, v in item.items() if isinstance(v, dict | list))
        elif isinstance(item, list):
            stack.extend((v, f"{where}[{i}]") for i, v in enumerate(item))
    return path


# What a URL parser ignores (WHATWG URL, followed by Python's urllib and the providers' fetchers):
# leading and trailing C0 control characters and spaces, and tab, CR and LF anywhere.
_URL_STRIP = "".join(chr(c) for c in range(0x21))
_URL_REMOVE = str.maketrans("", "", "\t\r\n")
# Plain base64 (standard or URL-safe alphabet, padding, line breaks removed): inline bytes, never
# a URL (no ':' or '.').
_BASE64 = re.compile(r"[A-Za-z0-9+/_=-]*")
# Media content parts (chat, Responses, OpenRouter): every "input_*" part except text, and these.
MEDIA_PARTS = frozenset(
    {"image_url", "video_url", "audio_url", "file", "audio", "video", "input_audio", "input_video"}
)
# Keys of a media part that never carry media or a reference to it: every other string under a
# media part (any key, nested too) must be inline data (security-r4 SEC-R4-1: an extra `image`
# key with a URL on an OpenRouter chat `image_url` part reached Alibaba's DashScope unchanged,
# which fetched it; the round-2/3 check looked only at the fields `image_url`, `file_data`,
# `video_url`, `audio_url`, `url` and `data`). An exemption list, not a list of media keys, so a
# provider's next media key (`image`, `video`, `audio`, ...) is checked without a change here.
NON_MEDIA_FIELDS = frozenset(
    {
        "type",
        "text",
        "detail",
        "format",
        "filename",
        "media_type",
        "mime_type",
        "cache_control",
        "ttl",
        "id",
        "name",
    }
)
# Media a provider may only take inline: anything else is a fetch (security-r2 SEC-R2-1: an
# OpenRouter `input_video` with a YouTube URL was fetched and described).
INLINE_ONLY_PARTS = frozenset({"input_video", "video_url", "audio_url", "video"})
# Content-part types allowed in Responses message content, tool outputs and reasoning items
# (OpenAI and OpenRouter; checked against the captured Codex 0.167.1 and Terminus-2 bodies).
RESPONSES_PARTS = frozenset(
    {
        "input_text",
        "output_text",
        "refusal",
        "input_image",
        "input_file",
        "summary_text",
        "reasoning_text",
    }
)


def _url_form(value: str) -> str:
    """`value` as a URL parser reads it (`_URL_STRIP`, `_URL_REMOVE`)."""
    return value.strip(_URL_STRIP).translate(_URL_REMOVE)


def _is_data_url(value: Any) -> bool:
    return isinstance(value, str) and _url_form(value)[:5].lower() == "data:"


def _is_inline(value: Any) -> bool:
    """Whether a media field's value is inline data: a `data:` URL or plain base64 (or empty),
    after the normalization a URL parser applies. An allowlist, as the rule says ("media must
    be inline data"): security-r3 SEC-R3-2 found spellings a scheme check missed and URL
    parsers fetch (a leading NUL or other C0 control, more than 64 leading spaces or newlines,
    a tab or newline inside the scheme, a scheme-relative `//host/...`). Values that are not
    strings are checked inside lists and are otherwise not a fetch (a provider refuses them)."""
    if isinstance(value, list):
        return all(_is_inline(v) for v in value)  # pyright: ignore[reportUnknownVariableType]
    if not isinstance(value, str):
        return True
    text = _url_form(value)
    if not text or text[:5].lower() == "data:":
        return True
    return _BASE64.fullmatch(text.translate(str.maketrans("", "", " \f\v"))) is not None


def _media_values(node: JSON) -> Iterator[tuple[str, Any]]:
    """(key, value) of every leaf string or list of strings under a media part whose key is not
    in NON_MEDIA_FIELDS, through nested dicts and lists (e.g. `image_url: {url: ...}`, chat
    `input_audio: {data: ...}`, `file: {file_data: ...}`, and any extra key such as `image` or
    `video: [...]`; security-r4 SEC-R4-1). Dicts under exempt keys (`cache_control`) are walked
    too: only their own exempt keys are skipped."""
    stack: list[JSON] = [node]
    while stack:
        item = stack.pop()
        for name, value in item.items():
            if isinstance(value, dict):
                stack.append(value)  # pyright: ignore[reportUnknownArgumentType]
                continue
            if isinstance(value, list):
                nested = [v for v in value if isinstance(v, dict | list)]  # pyright: ignore
                for inner in nested:  # pyright: ignore[reportUnknownVariableType]
                    stack.append({name: inner})  # a list of lists or dicts: walked as `name`
                value = [v for v in value if not isinstance(v, dict | list)]  # pyright: ignore
                if not value:
                    continue
            if name not in NON_MEDIA_FIELDS and isinstance(value, str | list):
                yield name, value


def _is_media_part(kind: Any) -> bool:
    return isinstance(kind, str) and (
        kind in MEDIA_PARTS or (kind.startswith("input_") and kind != "input_text")
    )


def _references(node: JSON) -> bool:
    """A stored file referenced by id or URL anywhere in the part (`file_id`, `file_url`)."""
    stack: list[JSON] = [node]
    while stack:
        item = stack.pop()
        if item.get("file_id") is not None or item.get("file_url") is not None:
            return True
        stack.extend(v for v in item.values() if isinstance(v, dict))
    return False


def _remote_media(node: JSON) -> str | None:
    """Why a content node makes the provider fetch something by reference, or None if inline.

    Any media part (`MEDIA_PARTS`, or a type starting with `input_` other than `input_text`) is
    refused if it references a stored file (`file_id`, `file_url`) or if any string under it
    whose key is not in NON_MEDIA_FIELDS (also inside nested objects and lists) holds anything
    but inline data (`_is_inline`: a `data:` URL or plain base64 after URL normalization;
    security-r2 SEC-R2-1: OpenRouter Responses fetched `input_file.file_data` URLs, web pages,
    images and PDFs, and an `input_video` URL; security-r3 SEC-R3-2: spellings a scheme check
    missed; security-r4 SEC-R4-1: an extra `image` key, which Alibaba fetched). Video and
    audio-by-URL parts (`INLINE_ONLY_PARTS`) are refused unless their media is a `data:` URL."""
    kind = node.get("type")
    if any(isinstance(v, dict) and _norm(k) == "filedata" for k, v in node.items()):
        return "Gemini fileData parts"
    if kind in ("image", "document"):
        source_type = (_dict(node.get("source")) or {}).get("type")
        return f"{kind} source type {source_type!r}" if source_type in ("url", "file") else None
    if kind in ("container_upload", "item_reference"):
        return f"{kind} blocks"
    if not _is_media_part(kind):
        return None
    if _references(node):
        return f"{kind} by file id or file URL"
    values = list(_media_values(node))
    for name, value in values:
        if not _is_inline(value):
            return f"{kind} with a URL or other non-inline value in `{name}`"
    if kind in INLINE_ONLY_PARTS and not any(_is_data_url(v) for _, v in values):
        return f"{kind} without inline data (a data: URL)"
    return None


def _responses_parts(node: Any, path: str) -> None:
    """Responses input: the content parts of messages, tool outputs and reasoning items must be
    of a known type (`RESPONSES_PARTS`; security-r2 SEC-R2-1, defence in depth: a new part type
    the provider fetches would otherwise pass)."""
    for i, item in enumerate(_list(node)):
        if not isinstance(item, dict):
            continue
        for field in ("content", "output", "summary"):
            parts = item.get(field)  # pyright: ignore[reportUnknownMemberType]
            for j, part in enumerate(_list(parts)):
                kind = part.get("type") if isinstance(part, dict) else None
                if isinstance(part, dict) and kind not in RESPONSES_PARTS:
                    raise PolicyViolation(
                        "remote_media",
                        f"{path}[{i}].{field}[{j}]: content part type {kind!r} is not allowed",
                    )


def _no_remote_media(node: Any, path: str) -> None:
    """Media must be inline data: a provider fetching a URL or stored file is a side channel.
    The path is worked out only for a violation (paths for every node of a large body cost more
    than the check itself)."""
    for item in _dicts(node):
        if (reason := _remote_media(item)) is not None:
            where = _path_to(node, path, item)
            raise PolicyViolation(
                "remote_media", f"{where}: {reason} not allowed; send inline data"
            )


# --- Anthropic Messages -------------------------------------------------------------------------


def _anthropic_tool(tool: Any, where: str) -> None:
    """One Anthropic tool definition: client-side only (no `type`, or `custom`), the same rule
    and message for the top-level `tools` list and for definitions added mid-conversation."""
    kind = tool.get("type") if isinstance(tool, dict) else "?"
    if kind not in (None, "custom"):
        raise PolicyViolation(
            "server_tool",
            f"{where}: Input tag '{kind}' found using 'type' is not permitted: server-side "
            "tools are disabled by the nasbench gateway",
        )


# Mid-conversation tool changes (betas mid-conversation-tool-changes-2026-07-01 and
# inline-tools-2026-09-15): a `tool_addition` block in a message adds a tool, either by
# reference to one already in `tools` (`tool_reference`) or with its full definition
# (`tool_definition`). security-r6 SEC-R6-1: a `tool_definition` of web_fetch, web_search or
# code_execution in a mid-conversation system message was answered with live internet access and
# server-side compute, because only the top-level `tools` list was checked.
INLINE_TOOL_KINDS = frozenset({"tool_definition", "tool_reference"})
# Where a `tool_definition` may carry the definition (the API's `definition`; `tool` / `tools`
# were tried too); without any of them its own fields are the definition (the flat shape).
_DEFINITION_KEYS = ("definition", "tool")


def _inline_definition(node: JSON, where: str) -> None:
    """The definition(s) a `tool_definition` dict carries, held to `_anthropic_tool`'s rule."""
    found = False
    for name in _DEFINITION_KEYS:
        if name in node:
            found = True
            _anthropic_tool(node[name], f"{where}.{name}")
    if "tools" in node:
        found = True
        tools = node["tools"]
        if not isinstance(tools, list):
            _anthropic_tool(tools, f"{where}.tools")
        for i, tool in enumerate(_list(tools)):
            _anthropic_tool(tool, f"{where}.tools.{i}")
    if not found:
        _anthropic_tool({k: v for k, v in node.items() if k != "type"}, where)


def _anthropic_inline_tools(body: JSON) -> None:
    """Every `tool_addition` (and any stray `tool_definition`) anywhere under `system` and
    `messages`, in a message of any role and at any depth: checked by block type, not by
    position (security-r6 SEC-R6-1). A `tool_addition` must add a `tool_reference` (which can
    only name a tool of the checked `tools` list) or a client-side `tool_definition`; anything
    else, an unknown kind included, is refused (fail closed)."""
    for part in ("system", "messages"):
        root = body.get(part)
        for node in _dicts(root):
            kind = node.get("type")
            if kind == "tool_addition":
                tool = node.get("tool")
                tool_kind = tool.get("type") if isinstance(tool, dict) else None
                if tool_kind not in INLINE_TOOL_KINDS:
                    where = _path_to(root, part, node)
                    raise PolicyViolation(
                        "server_tool",
                        f"{where}: a tool_addition must add a tool_reference or a client-side "
                        f"tool_definition (got {str(tool_kind)[:60]!r}): server-side tools are "
                        "disabled by the nasbench gateway",
                    )
                if tool_kind == "tool_definition" and isinstance(tool, dict):
                    where = _path_to(root, part, node) + ".tool"
                    _inline_definition(tool, where)  # pyright: ignore[reportUnknownArgumentType]
            elif kind == "tool_definition":
                _inline_definition(node, _path_to(root, part, node))


def _anthropic_tools(body: JSON) -> None:
    for i, tool in enumerate(_list(body.get("tools"))):
        _anthropic_tool(tool, f"tools.{i}")
    _anthropic_inline_tools(body)


def _anthropic_context_management(body: JSON) -> None:
    """Server-side compaction (`context_management.edits[i].type` "compact_*") is refused: its
    pass is billed in `usage.iterations` and hidden from the top-level usage (security-r2
    SEC-R2-2: a 97K-token compaction logged as 271 input tokens), and it is server-side state.
    Refused rather than stripped: a client that asked for compaction expects compaction blocks
    back. `clear_thinking_*` and `clear_tool_uses_*` edits pass (Claude Code 2.1.322 sends
    `clear_thinking_20251015`)."""
    config = _dict(body.get("context_management"))
    for i, edit in enumerate(_list((config or {}).get("edits"))):
        kind = edit.get("type") if isinstance(edit, dict) else None
        if isinstance(kind, str) and kind.startswith("compact_"):
            raise PolicyViolation(
                "server_state",
                f"context_management.edits[{i}]: server-side compaction ({kind}) is not allowed "
                "through the nasbench gateway",
            )


def _anthropic_thinking(body: JSON, rewrites: Rewrites) -> None:
    """Pin `thinking` to adaptive, the config every client we run sends (Claude Code 2.1.322 on
    main turns, subagents and compaction, and Terminus-2's LiteLLM; captured in
    notes/gateway_cli_config.md). `{"type": "disabled"}` (Claude Code's side queries, or
    MAX_THINKING_TOKENS=0) answers without thinking whatever `output_config.effort` says, and
    `enabled` with a budget caps it, so both would dodge the effort pin. `display` only changes
    what the response shows and is kept; a request that asked for no thinking gets `omitted`.
    Measured on claude-haiku-5-5: a missing field already thinks adaptively, adaptive works with
    forced `tool_choice` and small `max_tokens`, and `enabled` is a 400 on current models."""
    old = body.get("thinking")
    pinned: JSON = {"type": "adaptive"}
    display = old.get("display") if isinstance(old, dict) else None
    if isinstance(display, str):
        pinned["display"] = display
    elif isinstance(old, dict) and old.get("type") == "disabled":
        pinned["display"] = "omitted"
    _pin(body, "thinking", pinned, rewrites, "")


def _anthropic_budget(body: JSON, budget: int, rewrites: Rewrites) -> None:
    """Pin `thinking` to `enabled` with the level's budget, for pre-adaptive models (the roster's
    `budget` effort; adaptive is a 400 there). The API needs MIN_BUDGET_TOKENS <= budget <
    max_tokens, so the budget is lowered to max_tokens - 1, and a max_tokens too small for any
    thinking is raised by the minimum budget (logged): thinking is never off."""
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
        if budget >= max_tokens:
            budget = max(MIN_BUDGET_TOKENS, max_tokens - 1)
        if budget >= max_tokens:
            _pin(body, "max_tokens", max_tokens + budget, rewrites, "")
    _pin(body, "thinking", {"type": "enabled", "budget_tokens": budget}, rewrites, "")


# `output_config` keys that pass on the Anthropic routes: `effort` (pinned) and `format`
# (structured output). Everything else is removed with a logged rewrite, e.g. `task_budget`
# (beta task-budgets-2026-03-13), which caps the work like a lower effort (security-r2 SEC-R2-5);
# the fairness checker counts the removal as an effort pin.
ANTHROPIC_OUTPUT_CONFIG = frozenset({"effort", "format"})


def _anthropic_output_config(config: JSON, rewrites: Rewrites, where: str) -> None:
    _strip(config, [k for k in config if k not in ANTHROPIC_OUTPUT_CONFIG], rewrites, where)


def _anthropic_effort(config: JSON, effort: str | None, rewrites: Rewrites, where: str) -> None:
    """Pin `output_config.effort`, or remove it for a model that takes none (`effort` None)."""
    if effort is None:
        _strip(config, ("effort",), rewrites, where)
    else:
        _pin(config, "effort", effort, rewrites, where)


def anthropic_messages(body: JSON, key: KeyRecord, *, count_tokens: bool = False) -> Rewrites:
    """`/v1/messages` and `/v1/messages/count_tokens` (count_tokens: effort pinned only if set,
    thinking left as sent: nothing is generated)."""
    check_model(body, key.model)
    entry = roster_entry(key)
    level = wire_effort(entry, key.effort)
    # Pre-adaptive models think with a budget and take `output_config.effort` only if the roster
    # says so (Opus 4.5); elsewhere the effort field is a 400.
    budget = entry.effort == "budget"
    effort = level if not budget or entry.effort_param else None
    _reject_fields(body, ("mcp_servers", "container"))
    _anthropic_tools(body)
    _anthropic_context_management(body)
    rewrites: Rewrites = []
    # `inference_geo` selects a priced, non-default serving region (security-r1 SEC-R1-6).
    _strip(body, ("speed", "service_tier", "fallbacks", "inference_geo"), rewrites)
    config = _dict(body.get("output_config"))
    if config is None and not count_tokens and effort is not None:
        config = body["output_config"] = {}
    if config is not None:
        _anthropic_output_config(config, rewrites, "output_config.")
        _anthropic_effort(config, effort, rewrites, "output_config.")
        if not config and effort is None:  # emptied by the strip above
            del body["output_config"]
    if not count_tokens:
        if budget:
            _anthropic_budget(body, entry.thinking_budget(key.effort), rewrites)
        else:
            _anthropic_thinking(body, rewrites)
    for i, message in enumerate(_list(body.get("messages"))):
        # Per-turn effort rides on mid-conversation system messages (beta per-turn-control).
        if isinstance(message, dict) and (mc := _dict(message.get("output_config"))) is not None:
            _anthropic_output_config(mc, rewrites, f"messages.{i}.output_config.")
            if "effort" in mc:
                _anthropic_effort(mc, effort, rewrites, f"messages.{i}.output_config.")
    for part in ("system", "messages"):
        _no_remote_media(body.get(part), part)
    return rewrites


# --- OpenAI Responses ---------------------------------------------------------------------------


# Client-executed tool search (OpenAI route only): Codex 0.167.1 gives gpt-5.5 a `tool_search`
# tool with `"execution": "client"` from its own model metadata (fairness-r4 FR4-1: every gpt-5.5
# request was a 400 without it). With execution "client" the model only emits a
# `tool_search_call`; Codex runs a local BM25 search over its own deferred tools and sends back a
# `tool_search_output` whose `tools` load into the context: the server searches nothing and
# fetches nothing. Any other `execution` (a hosted search) stays refused, and the tools a
# `tool_search_output` loads are checked like every other tool list.
TOOL_SEARCH = "tool_search"
TOOL_SEARCH_ITEMS = frozenset({"tool_search_call", "tool_search_output"})


def _openai_tool_list(tools: Any, path: str, route: str = "openai") -> None:
    for i, tool in enumerate(_list(tools)):
        kind = tool.get("type") if isinstance(tool, dict) else "?"
        if kind == TOOL_SEARCH and route == "openai" and tool.get("execution") == "client":
            continue
        if kind not in OPENAI_CLIENT_TOOLS:
            what = (
                f"tool_search with execution {tool.get('execution')!r} (only client-executed "
                "tool search on the openai route)"
                if kind == TOOL_SEARCH
                else f"tool type {kind!r}"
            )
            raise PolicyViolation(
                "server_tool",
                f"{path}[{i}]: {what} is not allowed (only client-side function, custom and "
                "namespace tools)",
            )
        if kind == "namespace":
            _openai_tool_list(tool.get("tools"), f"{path}[{i}].tools", route)


def _openai_tools(body: JSON, route: str = "openai") -> None:
    _openai_tool_list(body.get("tools"), "tools", route)
    choice = _dict(body.get("tool_choice"))
    if choice is not None:
        if choice.get("type") not in ("function", "custom", "allowed_tools"):
            raise PolicyViolation("server_tool", f"tool_choice type {choice.get('type')!r}")
        _openai_tool_list(choice.get("tools"), "tool_choice.tools", route)
    for i, item in enumerate(_list(body.get("input"))):
        if not isinstance(item, dict):
            continue
        kind = item.get("type")  # pyright: ignore[reportUnknownMemberType]
        if kind == "additional_tools":
            _openai_tool_list(item.get("tools"), f"input[{i}].tools", route)  # pyright: ignore
        elif kind in TOOL_SEARCH_ITEMS:
            # A past client-side search and the tools it loaded (fairness-r4 FR4-1 step 3:
            # without this check a `tool_search_output` could load an unchecked tool).
            execution = item.get("execution", "client")  # pyright: ignore[reportUnknownMemberType]
            if route != "openai" or execution != "client":
                raise PolicyViolation(
                    "server_tool",
                    f"input[{i}]: {kind} with execution {execution!r} is not allowed (only "
                    "client-executed tool search on the openai route)",
                )
            _openai_tool_list(item.get("tools"), f"input[{i}].tools", route)  # pyright: ignore


def openai_responses(
    body: JSON,
    key: KeyRecord,
    *,
    transport: Transport = "http",
    compact: bool = False,
) -> Rewrites:
    """`/v1/responses` (HTTP or WebSocket `response.create`) and `/v1/responses/compact`
    (OpenAI, and OpenRouter's Responses endpoint through `openrouter_responses`).

    `previous_response_id` is allowed only over WebSocket, where with `store=false` it can only
    name a response cached on the same connection; over HTTP it could read a stored response.
    `reasoning.effort` is the roster's value for the key's level; a model without reasoning gets
    no `reasoning` at all.
    """
    check_model(body, key.model)
    effort = wire_effort(roster_entry(key), key.effort)
    _reject_fields(body, ("conversation", "prompt", "background"))
    if transport == "http":
        _reject_fields(body, ("previous_response_id",))
    _openai_tools(body, key.route)
    rewrites: Rewrites = []
    _strip(body, ("service_tier", "access_programs"), rewrites)
    if not compact:
        _pin(body, "store", False, rewrites, "")
    if effort is None:
        _strip(body, ("reasoning",), rewrites)
    else:
        reasoning = _dict(body.get("reasoning"))
        if reasoning is None and not compact:
            reasoning = body["reasoning"] = {}
        if reasoning is not None:
            _pin(reasoning, "effort", effort, rewrites, "reasoning.")
            if reasoning.get("mode", "standard") != "standard":
                _strip(reasoning, ("mode",), rewrites, "reasoning.")
    _no_remote_media(body.get("input"), "input")
    _responses_parts(body.get("input"), "input")
    return rewrites


# --- OpenRouter ---------------------------------------------------------------------------------


def provider_order(model: str, overrides: Mapping[str, Sequence[str]] | None = None) -> list[str]:
    """The pinned provider order: an override for the exact model or its vendor (`<vendor>/`),
    else the model's roster pin."""
    for entry in (model, model.split("/", 1)[0] + "/"):
        if overrides and entry in overrides:
            return list(overrides[entry])
    found = roster().find(model)
    if found is None or not found.provider:
        raise PolicyViolation("provider", f"no OpenRouter provider pin is configured for {model!r}")
    return list(found.provider)


def _openrouter_common(
    body: JSON, model: str, rewrites: Rewrites, overrides: Mapping[str, Sequence[str]] | None
) -> None:
    _reject_fields(body, ("models", "plugins", "web_search_options", "preset"), "openrouter")
    # `speed` is Anthropic's fast mode (twice the price, faster output; security-r1 SEC-R1-2),
    # forwarded by OpenRouter like any unknown top-level field.
    _strip(body, ("speed", "route", "service_tier", "verbosity", "inference_geo"), rewrites)
    _pin(
        body,
        "provider",
        {"order": provider_order(model, overrides), "allow_fallbacks": False},
        rewrites,
        "",
    )


# OpenRouter chat content parts, by type: the keys each part may carry, and for a part's object
# field the keys inside it (security-r4 SEC-R4-1: OpenRouter forwards a known part's extra keys
# unchanged to DeepInfra, Together, Alibaba, MiniMax, StepFun, ByteDance Seed, Xiaomi, Tencent
# and Moonshot, and Alibaba fetched an `image` URL). `cache_control` (with `ttl`) is what
# Terminus-2 puts on text parts (`terminus_llm.add_cache_breakpoints`); the Gemini route's
# translation sends text, `image_url` and `file` parts.
OPENROUTER_CHAT_PARTS: dict[str, dict[str, frozenset[str] | None]] = {
    "text": {"type": None, "text": None, "cache_control": frozenset({"type", "ttl"})},
    "image_url": {
        "type": None,
        "image_url": frozenset({"url", "detail"}),
        "cache_control": frozenset({"type", "ttl"}),
    },
    "input_audio": {"type": None, "input_audio": frozenset({"data", "format"})},
    "file": {"type": None, "file": frozenset({"filename", "file_data"})},
    "video_url": {"type": None, "video_url": frozenset({"url"})},
}
# Message keys OpenRouter chat takes (OpenAI's chat format plus OpenRouter's `reasoning` /
# `reasoning_details`, which Terminus-2 and the Gemini route send back; `cache_control`, which
# LiteLLM moves into the content). Others are removed (a message's `image` and `enable_search`
# reached DashScope, which ignored them; defence in depth, SEC-R4-1).
OPENROUTER_CHAT_MESSAGE_KEYS = frozenset(
    {
        "role",
        "content",
        "name",
        "tool_calls",
        "tool_call_id",
        "function_call",
        "refusal",
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "cache_control",
    }
)

# An assistant message's `tool_calls` items and their `function`, and the legacy `function_call`
# (security-r5 SEC-R5-2: OpenRouter forwarded extra keys inside them to the provider unchanged,
# e.g. an `image` URL on a tool_calls item, the class of SEC-R4-1). The Gemini route's
# translation sends exactly these keys; Terminus-2's history holds no tool calls.
OPENROUTER_CHAT_TOOL_CALL_KEYS = frozenset({"id", "type", "index", "function"})
OPENROUTER_CHAT_FUNCTION_KEYS = frozenset({"name", "arguments"})


def _leaf_strings(value: Any) -> Iterator[Any]:
    """Every string (and non-container leaf) under a JSON value."""
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())  # pyright: ignore[reportUnknownMemberType]
        elif isinstance(item, list):
            stack.extend(item)  # pyright: ignore[reportUnknownArgumentType]
        else:
            yield item


def _strip_unknown_keys(
    container: JSON, allowed: frozenset[str], where: str, rewrites: Rewrites, refuse: bool = True
) -> None:
    """Remove the keys of `container` not in `allowed` (logged). With `refuse`, a key whose value
    holds anything but inline data is refused instead (`remote_media`), so the attempt is a
    logged violation, not a silent strip."""
    for name in [k for k in container if k not in allowed]:
        if refuse and not all(_is_inline(v) for v in _leaf_strings(container[name])):
            raise PolicyViolation(
                "remote_media",
                f"{where}.{name}: a URL or other non-inline value in a key OpenRouter chat does "
                "not take; send inline data in a known field",
            )
        del container[name]
        rewrites.append(f"removed {where}.{name}")


def _openrouter_chat_parts(body: JSON, rewrites: Rewrites) -> None:
    """Every message and content part of an OpenRouter chat request is held to its known keys
    (security-r4 SEC-R4-1): unknown message keys are removed (logged; OPENROUTER_CHAT_MESSAGE_KEYS),
    unknown keys of a known part type (OPENROUTER_CHAT_PARTS) are refused if they hold anything
    but inline data, else removed (logged). A part of a type not listed is left as sent, but any
    key of it outside NON_MEDIA_FIELDS must hold inline data: OpenRouter drops untyped, `image`,
    `IMAGE_URL` and Anthropic-style parts for every provider tested."""
    for i, message in enumerate(_list(body.get("messages"))):
        if not isinstance(message, dict):
            continue
        _strip_unknown_keys(
            message, OPENROUTER_CHAT_MESSAGE_KEYS, f"messages[{i}]", rewrites, refuse=False
        )
        _openrouter_chat_tool_calls(message, f"messages[{i}]", rewrites)  # pyright: ignore
        for j, part in enumerate(_list(message.get("content"))):  # pyright: ignore
            if not isinstance(part, dict):
                continue
            where = f"messages[{i}].content[{j}]"
            fields = OPENROUTER_CHAT_PARTS.get(str(part.get("type")))  # pyright: ignore
            if fields is None:  # an unknown part: no file reference, no key with a URL
                if _references(part):  # pyright: ignore[reportUnknownArgumentType]
                    raise PolicyViolation(
                        "remote_media", f"{where}: a file id or file URL; send inline data"
                    )
                for name in [k for k in part if k not in NON_MEDIA_FIELDS]:  # pyright: ignore
                    if not all(_is_inline(v) for v in _leaf_strings(part[name])):
                        raise PolicyViolation(
                            "remote_media",
                            f"{where}.{name}: a URL or other non-inline value; send inline data",
                        )
                continue
            _strip_unknown_keys(part, frozenset(fields), where, rewrites)  # pyright: ignore
            for name, inner in fields.items():
                value = part.get(name)  # pyright: ignore[reportUnknownMemberType]
                if inner is not None and isinstance(value, dict):
                    _strip_unknown_keys(
                        value, inner, f"{where}.{name}", rewrites
                    )  # pyright: ignore


def _openrouter_chat_tool_calls(message: JSON, where: str, rewrites: Rewrites) -> None:
    """Hold a message's `tool_calls` items to {id, type, index, function: {name, arguments}} and
    its `function_call` to {name, arguments} (security-r5 SEC-R5-2): an unknown key is refused if
    it holds anything but inline data (`remote_media`, a logged violation), else removed
    (logged), as for content parts (SEC-R4-1)."""
    for k, call in enumerate(_list(message.get("tool_calls"))):
        if not isinstance(call, dict):
            continue
        at = f"{where}.tool_calls[{k}]"
        _strip_unknown_keys(call, OPENROUTER_CHAT_TOOL_CALL_KEYS, at, rewrites)  # pyright: ignore
        function = call.get("function")  # pyright: ignore[reportUnknownMemberType]
        if isinstance(function, dict):
            _strip_unknown_keys(
                function,  # pyright: ignore[reportUnknownArgumentType]
                OPENROUTER_CHAT_FUNCTION_KEYS,
                f"{at}.function",
                rewrites,
            )
    if isinstance(legacy := message.get("function_call"), dict):
        _strip_unknown_keys(
            legacy,  # pyright: ignore[reportUnknownArgumentType]
            OPENROUTER_CHAT_FUNCTION_KEYS,
            f"{where}.function_call",
            rewrites,
        )


def openrouter_chat(
    body: JSON, key: KeyRecord, overrides: Mapping[str, Sequence[str]] | None = None
) -> Rewrites:
    """`/api/v1/chat/completions` (also the Gemini route's hop out of LiteLLM)."""
    check_model(body, key.model)
    for i, tool in enumerate(_list(body.get("tools"))):
        kind = tool.get("type") if isinstance(tool, dict) else "?"
        if kind != "function":
            raise PolicyViolation("server_tool", f"tools[{i}]: tool type {kind!r} is not allowed")
    effort = wire_effort(roster_entry(key), key.effort)
    # OpenRouter forwards Anthropic's server-side compaction from chat too (security-r3
    # SEC-R3-3; SEC-R2-2 refused it only on /anthropic and /messages).
    _anthropic_context_management(body)
    rewrites: Rewrites = []
    _openrouter_common(body, key.model, rewrites, overrides)
    # OpenRouter turns these into Anthropic's `output_config.effort` (module docstring).
    _strip(body, ("output_config",), rewrites)
    # `reasoning` is replaced as a whole below (no `enabled: false` / `max_tokens`); these would
    # set reasoning another way (SEC-7).
    _strip(body, ("reasoning_effort", "thinking"), rewrites)
    if effort is None:  # a model without reasoning: nothing to pin
        _strip(body, ("reasoning",), rewrites)
    else:
        old = _dict(body.get("reasoning")) or {}
        pinned: JSON = {"effort": effort}
        if "exclude" in old:
            pinned["exclude"] = old["exclude"]
        _pin(body, "reasoning", pinned, rewrites, "")
    _no_remote_media(body.get("messages"), "messages")
    _openrouter_chat_parts(body, rewrites)
    return rewrites


def openrouter_responses(
    body: JSON, key: KeyRecord, overrides: Mapping[str, Sequence[str]] | None = None
) -> Rewrites:
    rewrites = openai_responses(body, key)
    _anthropic_context_management(body)  # as on chat (security-r3 SEC-R3-3)
    _openrouter_common(body, key.model, rewrites, overrides)
    # OpenRouter turns these into Anthropic's `output_config.effort` (module docstring);
    # `text.format` (structured output) stays.
    _strip(body, ("output_config",), rewrites)
    if (text := _dict(body.get("text"))) is not None:
        _strip(text, ("verbosity",), rewrites, "text.")
    # OpenRouter's own reasoning switches: `enabled: false` turns reasoning off and `max_tokens`
    # caps it, whatever `effort` says (SEC-7).
    reasoning = _dict(body.get("reasoning"))
    if reasoning is not None:
        _strip(reasoning, ("enabled", "max_tokens"), rewrites, "reasoning.")
    _strip(body, ("reasoning_effort", "thinking"), rewrites)
    return rewrites


def openrouter_messages(
    body: JSON, key: KeyRecord, overrides: Mapping[str, Sequence[str]] | None = None
) -> Rewrites:
    rewrites = anthropic_messages(body, key)
    _openrouter_common(body, key.model, rewrites, overrides)
    # OpenRouter's unified `reasoning` would override the pinned `thinking` / effort (SEC-7).
    _strip(body, ("reasoning", "reasoning_effort"), rewrites)
    return rewrites


# --- Gemini (generateContent, served through LiteLLM) -------------------------------------------


def gemini_model_name(model: str) -> str:
    """The Gemini API model id for a key model (`google/gemini-x` or `gemini-x`)."""
    return model.removeprefix("google/")


def _gemini_request(body: JSON, extra_fields: frozenset[str] = frozenset()) -> None:
    for name in body:
        if _norm(name) not in GEMINI_FIELDS | extra_fields:
            raise PolicyViolation("field", f"`{name}` is not allowed through the nasbench gateway")
    # Field names are matched like the whitelist above (any case, underscores ignored).
    for field in [k for k in body if _norm(k) == "tools"]:
        for i, tool in enumerate(_list(body[field])):
            for name in tool if isinstance(tool, dict) else ["?"]:
                if _norm(name) != "functiondeclarations":
                    raise PolicyViolation(
                        "server_tool", f"{field}[{i}].{name}: only functionDeclarations are allowed"
                    )
    for name in body:
        if _norm(name) in ("contents", "systeminstruction"):
            _no_remote_media(body[name], name)


def _gemini_pin_thinking(body: JSON, effort: str) -> Rewrites:
    config = next((body[k] for k in body if _norm(k) == "generationconfig"), None)
    if not isinstance(config, dict):
        config = body["generationConfig"] = {}
    thinking: JSON = {}
    for k in [k for k in config if _norm(k) == "thinkingconfig"]:
        old = config.pop(k)
        thinking = old if isinstance(old, dict) else {}
    pinned: JSON = {k: v for k, v in thinking.items() if _norm(k) == "includethoughts"}
    pinned["thinkingLevel"] = _GEMINI_THINKING_LEVEL.get(effort, "HIGH")
    config["thinkingConfig"] = pinned
    return [] if pinned == thinking else [f"thinkingConfig: {thinking!r} -> {pinned!r}"]


def gemini_generate(body: JSON, key: KeyRecord, model: str, method: str) -> Rewrites:
    """`/v1beta/models/{model}:{method}`; `model` and `method` come from the URL path."""
    native = gemini_model_name(key.model)
    roster_entry(key)
    if model != native:
        raise PolicyViolation(
            "model", f"model {model!r} is not allowed; this key is bound to {native!r}"
        )
    if method not in GEMINI_METHODS:
        raise PolicyViolation("endpoint", f"method {method!r} is not allowed")
    if method != "countTokens":
        _gemini_request(body)
        return _gemini_pin_thinking(body, key.effort)
    for name in body:
        if _norm(name) not in ("contents", "generatecontentrequest"):
            raise PolicyViolation("field", f"`{name}` is not allowed in countTokens")
    _no_remote_media(body.get("contents"), "contents")
    inner = next((v for k, v in body.items() if _norm(k) == "generatecontentrequest"), None)
    if isinstance(inner, dict):
        if inner.get("model") not in (None, native, f"models/{native}"):
            raise PolicyViolation("model", f"model {inner.get('model')!r} is not allowed")
        _gemini_request(inner, frozenset({"model"}))
    return []
