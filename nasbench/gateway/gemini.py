"""The Gemini route: Gemini CLI's generateContent API translated to OpenRouter chat completions.

Gemini CLI speaks only Google's generateContent API, and our Gemini models are served by
OpenRouter. The gateway checks the Gemini request (`policy.gemini_generate`), translates it to an
OpenRouter chat completion (`to_chat`), applies the OpenRouter policy (provider pin, pinned
`reasoning.effort`) and streams OpenRouter's answer back as Gemini events (`GeminiStream`). The
upstream call always streams, so usage, cost and cut calls are handled like every other route.

Thought signatures. Gemini 3+ keeps its reasoning across tool-call turns only if each turn's
thought signature comes back with the history (measured: without them Gemini 4 Carbon reasons on
the first 2-3 calls and then not at all; `notes/pilot_gpu.md` 9.3.1). OpenRouter returns them as
`reasoning.encrypted` items of the assistant message's `reasoning_details`, and accepts them back
on assistant messages. The gateway hands them to Gemini CLI the way Google's own API does: as the
`thoughtSignature` of the response's first non-thought part, which Gemini CLI keeps in its
history and sends back. Our signature is an opaque, compressed, HMAC-protected copy of the
encrypted items and the turn's tool-call ids (`ThoughtSigner`); `to_chat` turns it back into
`reasoning_details` and restores the ids the items refer to. Like Gemini CLI on Google's API, only
the signatures travel back, not the thought summaries (Gemini CLI drops `thought: true` parts from
its history). A signature the gateway did not issue (Gemini CLI's synthetic
`skip_thought_signature_validator`, or one from before a key change) is dropped and noted.

Thought summaries (OpenRouter `reasoning.text`) are streamed to the client as `thought: true`
parts when the request asks for them (`thinkingConfig.includeThoughts`, as Gemini CLI does).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from nasbench.gateway.policy import JSON, PolicyViolation, gemini_model_name

SIGNATURE_PREFIX = "nbs1."
SIGNATURE_MAC_BYTES = 16
MAX_SIGNATURE_CHARS = 4 * 1024 * 1024  # never inflate a hostile blob of unbounded size
# Gemini finish reasons (google.genai FinishReason); OpenRouter passes Google's own reason as
# `native_finish_reason`, which the client then sees unchanged.
_FINISH_REASON = re.compile(r"^[A-Z][A-Z_]{1,40}$")
_CHAT_FINISH = {
    "stop": "STOP",
    "tool_calls": "STOP",
    "function_call": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
}
_SCHEMA_TYPES = {
    "STRING": "string",
    "NUMBER": "number",
    "INTEGER": "integer",
    "BOOLEAN": "boolean",
    "ARRAY": "array",
    "OBJECT": "object",
    "NULL": "null",
}
_GEMINI_ONLY_SCHEMA_KEYS = frozenset({"propertyOrdering", "property_ordering"})
_TOOL_MODES = {"auto": "auto", "validated": "auto", "any": "required", "none": "none"}


def _norm(name: str) -> str:
    return name.replace("_", "").lower()


def _get(obj: Mapping[str, Any], name: str) -> Any:
    """`obj[name]` under any spelling a lenient parser accepts (camelCase, snake_case)."""
    wanted = _norm(name)
    for key, value in obj.items():
        if _norm(key) == wanted:
            return value
    return None


def _dict(value: Any) -> JSON:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


# --- thought signatures ---------------------------------------------------------------------


@dataclass(frozen=True)
class SignaturePayload:
    """What one gateway-issued thought signature carries."""

    reasoning_details: list[JSON]
    tool_call_ids: list[str]


class ThoughtSigner:
    """Encodes a turn's encrypted reasoning items and tool-call ids as an opaque thought
    signature, and decodes only signatures it issued (HMAC with a key derived from the gateway's
    OpenRouter key, so signatures survive a gateway restart but not a key change)."""

    def __init__(self, secret: bytes) -> None:
        self._key = hashlib.sha256(b"nasbench-gemini-thought-signature\0" + secret).digest()

    @classmethod
    def from_upstream_key(cls, key: str) -> ThoughtSigner:
        return cls(key.encode())

    def _mac(self, data: bytes) -> str:
        digest = hmac.new(self._key, data, hashlib.sha256).digest()[:SIGNATURE_MAC_BYTES]
        return base64.urlsafe_b64encode(digest).decode().rstrip("=")

    def encode(self, payload: SignaturePayload) -> str:
        raw = json.dumps(
            {"v": 1, "rd": payload.reasoning_details, "ids": payload.tool_call_ids},
            separators=(",", ":"),
        ).encode()
        body = base64.urlsafe_b64encode(zlib.compress(raw, 6)).decode().rstrip("=")
        return f"{SIGNATURE_PREFIX}{body}.{self._mac(body.encode())}"

    def decode(self, value: Any) -> SignaturePayload | None:
        if not isinstance(value, str) or not value.startswith(SIGNATURE_PREFIX):
            return None
        if len(value) > MAX_SIGNATURE_CHARS:
            return None
        body, _, mac = value[len(SIGNATURE_PREFIX) :].rpartition(".")
        if not body or not hmac.compare_digest(mac, self._mac(body.encode())):
            return None
        try:
            raw = zlib.decompress(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            data = json.loads(raw)
        except (ValueError, zlib.error, binascii.Error):
            return None
        details, ids = _dict(data).get("rd"), _dict(data).get("ids")
        if not isinstance(details, list) or not isinstance(ids, list):
            return None
        return SignaturePayload(
            [
                d for d in details if isinstance(d, dict)
            ],  # pyright: ignore[reportUnknownVariableType]
            [
                str(i) for i in ids
            ],  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        )


def signature_details(details: list[JSON]) -> list[JSON]:
    """The reasoning items that travel back: the encrypted ones (Google's thought signatures).
    Thought summaries stay behind, as with Gemini CLI on Google's API."""
    return [d for d in details if d.get("type") == "reasoning.encrypted"]


# --- request: generateContent -> chat completions --------------------------------------------


@dataclass
class ChatRequest:
    """An OpenRouter chat request translated from a Gemini request."""

    body: JSON
    notes: list[str] = field(default_factory=lambda: [])
    include_thoughts: bool = False
    signatures_restored: int = 0  # turns whose reasoning_details were restored from signatures


def normalize_schema(schema: Any) -> Any:
    """Gemini schemas as JSON Schema: uppercase type names lowercased, Gemini-only keys dropped
    (as LiteLLM's Gemini adapter did). Iterative, so a deep schema cannot raise RecursionError."""
    root: list[Any] = [schema]
    stack: list[tuple[Any, Any]] = [(root, 0)]
    while stack:
        container, index = stack.pop()
        node = container[index]
        if isinstance(node, dict):
            copy: JSON = {}
            for key, value in node.items():  # pyright: ignore[reportUnknownVariableType]
                if key in _GEMINI_ONLY_SCHEMA_KEYS:
                    continue
                if key == "type" and isinstance(value, str):
                    value = _SCHEMA_TYPES.get(value, value)
                copy[str(key)] = value  # pyright: ignore[reportUnknownArgumentType]
            container[index] = copy
            stack.extend((copy, key) for key in copy if key != "type")
        elif isinstance(node, list):
            copy_list: list[Any] = list(node)  # pyright: ignore[reportUnknownArgumentType]
            container[index] = copy_list
            stack.extend((copy_list, i) for i in range(len(copy_list)))
    return root[0]


def _text_of(content: Any) -> str:
    """The text of a system instruction (a Content, a list of parts, or a string)."""
    if isinstance(content, str):
        return content
    parts = _get(content, "parts") if isinstance(content, dict) else content
    if isinstance(parts, dict):
        parts = [parts]
    texts: list[str] = []
    for part in _list(parts):
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict) and isinstance(
            text := _get(part, "text"), str
        ):  # pyright: ignore[reportUnknownArgumentType]
            texts.append(text)
    return "\n".join(texts)


def _media(part: JSON) -> JSON | None:
    inline = _dict(_get(part, "inlineData"))
    data, mime = _get(inline, "data"), _get(inline, "mimeType") or "application/octet-stream"
    if not isinstance(data, str) or not isinstance(mime, str):
        return None
    url = f"data:{mime};base64,{data}"
    if mime.lower().startswith("image/"):
        return {"type": "image_url", "image_url": {"url": url}}
    return {"type": "file", "file": {"filename": "file", "file_data": url}}


@dataclass
class _Pending:
    """A tool call of the latest assistant message, waiting for its result."""

    client_id: str | None
    name: str
    chat_id: str


class _Converter:
    """Gemini `contents` -> chat `messages`, with tool-call ids paired and signatures restored."""

    def __init__(self, signer: ThoughtSigner) -> None:
        self.signer = signer
        self.messages: list[JSON] = []
        self.pending: list[_Pending] = []
        self.used_ids: set[str] = set()
        self.signatures_restored = 0
        self.signatures_dropped = 0
        self.dropped_parts: set[str] = set()

    def _unique(self, candidate: str, fallback: str) -> str:
        chosen = candidate if candidate and candidate not in self.used_ids else fallback
        while chosen in self.used_ids:
            chosen += "_"
        self.used_ids.add(chosen)
        return chosen

    def model(self, index: int, parts: list[Any]) -> None:
        payloads: list[SignaturePayload] = []
        texts: list[str] = []
        calls: list[JSON] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            signature = _get(part, "thoughtSignature")  # pyright: ignore[reportUnknownArgumentType]
            if signature is not None:
                payload = self.signer.decode(signature)
                if payload is None:
                    self.signatures_dropped += 1
                else:
                    payloads.append(payload)
            if _get(part, "thought") is True:  # pyright: ignore[reportUnknownArgumentType]
                continue  # thought summaries never travel back (the signature carries the state)
            call = _get(part, "functionCall")  # pyright: ignore[reportUnknownArgumentType]
            text = _get(part, "text")  # pyright: ignore[reportUnknownArgumentType]
            if isinstance(call, dict):
                calls.append(call)  # pyright: ignore[reportUnknownArgumentType]
            elif isinstance(text, str):
                texts.append(text)
            else:
                self.dropped_parts.update(
                    str(k)
                    for k in part  # pyright: ignore[reportUnknownVariableType]
                    if _norm(str(k))
                    not in (
                        "thoughtsignature",
                        "thought",
                    )  # pyright: ignore[reportUnknownArgumentType]
                )
        details = [d for p in payloads for d in p.reasoning_details]
        signed_ids = [i for p in payloads for i in p.tool_call_ids]
        self.signatures_restored += len(payloads)
        tool_calls: list[JSON] = []
        self.pending = []
        for j, call in enumerate(calls):
            name = str(_get(call, "name") or "")
            client_id = _get(call, "id")
            client_id = client_id if isinstance(client_id, str) and client_id else None
            if len(signed_ids) == len(calls):
                candidate = signed_ids[j]  # the id the turn's encrypted reasoning refers to
            elif client_id is not None:
                candidate = client_id.removeprefix(f"{name}__")  # Gemini CLI prefixes ids
            else:
                candidate = ""
            chat_id = self._unique(candidate, f"call_{index}_{j}")
            args = _get(call, "args")
            tool_calls.append(
                {
                    "id": chat_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(
                            args if isinstance(args, dict) else {}, ensure_ascii=False
                        ),
                    },
                }
            )
            self.pending.append(_Pending(client_id, name, chat_id))
        text = "".join(texts)
        if not tool_calls and not text and not details:
            return  # an empty model turn: chat providers refuse an empty assistant message
        message: JSON = {"role": "assistant", "content": text or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if details:
            message["reasoning_details"] = details
        self.messages.append(message)

    def _claim(self, client_id: Any, name: str) -> str | None:
        """The chat id of the call a function response answers: the call with its id, else the
        first unanswered call of that name, else the first unanswered call."""
        ranked = [
            [p for p in self.pending if client_id is not None and p.client_id == client_id],
            [p for p in self.pending if p.name == name],
            self.pending,
        ]
        for candidates in ranked:
            if candidates:
                self.pending.remove(candidates[0])
                return candidates[0].chat_id
        return None

    def user(self, index: int, parts: list[Any]) -> None:
        content: list[JSON] = []
        for k, part in enumerate(parts):
            if isinstance(part, str):
                content.append({"type": "text", "text": part})
                continue
            if not isinstance(part, dict):
                continue
            response = _get(part, "functionResponse")  # pyright: ignore[reportUnknownArgumentType]
            if isinstance(response, dict):
                self._tool_result(index, k, response)  # pyright: ignore[reportUnknownArgumentType]
                continue
            text = _get(part, "text")  # pyright: ignore[reportUnknownArgumentType]
            if (
                isinstance(text, str) and _get(part, "thought") is not True
            ):  # pyright: ignore[reportUnknownArgumentType]
                content.append({"type": "text", "text": text})
            elif (media := _media(part)) is not None:  # pyright: ignore[reportUnknownArgumentType]
                content.append(media)
            elif _get(part, "thought") is not True:  # pyright: ignore[reportUnknownArgumentType]
                self.dropped_parts.update(
                    str(key) for key in part
                )  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        if not content:
            return
        if all(c["type"] == "text" for c in content):
            self.messages.append({"role": "user", "content": "".join(c["text"] for c in content)})
        else:
            self.messages.append({"role": "user", "content": content})

    def _tool_result(self, index: int, k: int, response: JSON) -> None:
        name = str(_get(response, "name") or "")
        chat_id = self._claim(_get(response, "id"), name) or f"call_orphan_{index}_{k}"
        result = json.dumps(_get(response, "response") or {}, ensure_ascii=False)
        media = [m for p in _list(_get(response, "parts")) if (m := _media(_dict(p))) is not None]
        content: str | list[JSON] = [{"type": "text", "text": result}, *media] if media else result
        self.messages.append({"role": "tool", "tool_call_id": chat_id, "content": content})


def to_chat(body: JSON, key_model: str, signer: ThoughtSigner, stream: bool = True) -> ChatRequest:
    """Translate a checked Gemini generateContent request (`policy.gemini_generate` already ran)
    into an OpenRouter chat request for `google/<model>`; `ChatRequest.notes` lists what was
    dropped or restored (logged as rewrites). The OpenRouter policy runs on the result."""
    config = _dict(_get(body, "generationConfig"))
    chat: JSON = {"model": "google/" + gemini_model_name(key_model)}
    request = ChatRequest(chat)
    converter = _Converter(signer)
    system = _get(body, "systemInstruction")
    if system is not None and (text := _text_of(system)):
        converter.messages.append({"role": "system", "content": text})
    contents = _get(body, "contents")
    if isinstance(contents, dict):
        contents = [contents]
    for index, content in enumerate(_list(contents)):
        if isinstance(content, str):
            converter.user(index, [content])
            continue
        content = _dict(content)
        parts = _get(content, "parts")
        parts = [parts] if isinstance(parts, (dict, str)) else _list(parts)
        if _get(content, "role") == "model":
            converter.model(index, parts)
        else:  # user, or the older "function" / "tool" role of function responses
            converter.user(index, parts)
    chat["messages"] = converter.messages
    request.signatures_restored = converter.signatures_restored
    if converter.signatures_restored:
        request.notes.append(f"thought signatures restored: {converter.signatures_restored}")
    if converter.signatures_dropped:
        request.notes.append(
            f"thought signatures not issued here dropped: {converter.signatures_dropped}"
        )
    if converter.dropped_parts:
        request.notes.append(f"unsupported parts dropped: {sorted(converter.dropped_parts)}")

    tools: list[JSON] = []
    for tool in _list(_get(body, "tools")):
        for decl in _list(_get(_dict(tool), "functionDeclarations")):
            decl = _dict(decl)
            function: JSON = {"name": str(_get(decl, "name") or "")}
            if isinstance(description := _get(decl, "description"), str):
                function["description"] = description
            schema = _get(decl, "parametersJsonSchema") or _get(decl, "parameters")
            function["parameters"] = (
                normalize_schema(schema)
                if isinstance(schema, dict)
                else {"type": "object", "properties": {}}
            )
            tools.append({"type": "function", "function": function})
    if tools:
        chat["tools"] = tools
        calling = _dict(_get(_dict(_get(body, "toolConfig")), "functionCallingConfig"))
        mode = _TOOL_MODES.get(str(_get(calling, "mode") or "AUTO").lower(), "auto")
        allowed = _list(_get(calling, "allowedFunctionNames"))
        if mode == "required" and len(allowed) == 1:
            chat["tool_choice"] = {"type": "function", "function": {"name": str(allowed[0])}}
        elif mode != "auto":
            chat["tool_choice"] = mode

    for gemini_name, chat_name in (
        ("temperature", "temperature"),
        ("topP", "top_p"),
        ("topK", "top_k"),
        ("maxOutputTokens", "max_tokens"),
        ("stopSequences", "stop"),
        ("seed", "seed"),
        ("presencePenalty", "presence_penalty"),
        ("frequencyPenalty", "frequency_penalty"),
    ):
        if (value := _get(config, gemini_name)) is not None:
            chat[chat_name] = value
    candidates = _get(config, "candidateCount")
    if isinstance(candidates, int) and candidates > 1:
        raise PolicyViolation("field", "candidateCount > 1 is not supported by the gemini route")
    mime = _get(config, "responseMimeType")
    schema = _get(config, "responseJsonSchema") or _get(config, "responseSchema")
    if mime == "application/json":
        chat["response_format"] = (
            {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": normalize_schema(schema)},
            }
            if isinstance(schema, dict)
            else {"type": "json_object"}
        )
    ignored = sorted(
        str(k)
        for k in config
        if _norm(str(k))
        not in {
            "temperature",
            "topp",
            "topk",
            "maxoutputtokens",
            "stopsequences",
            "seed",
            "presencepenalty",
            "frequencypenalty",
            "candidatecount",
            "responsemimetype",
            "responsejsonschema",
            "responseschema",
            "thinkingconfig",
        }
    )
    if ignored:
        request.notes.append(f"generationConfig fields not forwarded: {ignored}")
    if _get(body, "safetySettings") is not None:
        request.notes.append("safetySettings not forwarded")
    thinking = _dict(_get(config, "thinkingConfig"))
    request.include_thoughts = _get(thinking, "includeThoughts") is True
    if stream:
        chat["stream"] = True
        chat["stream_options"] = {"include_usage": True}
    return request


def without_reasoning_details(body: JSON) -> JSON:
    """A copy of a translated chat request with no message's `reasoning_details` (the restored
    reasoning state): the Gemini route's one resend after the provider refused the state
    (faults-r4 FR4-1)."""
    out = dict(body)
    out["messages"] = [
        {k: v for k, v in m.items() if k != "reasoning_details"} if isinstance(m, dict) else m
        for m in _list(body.get("messages"))
    ]
    return out


def count_tokens_response(body: JSON) -> JSON:
    """countTokens, answered locally (OpenRouter has no counting endpoint): about 4 characters
    per token of the request's text, the same estimate Gemini CLI makes offline."""
    from nasbench.gateway.usage import estimate_tokens, prompt_chars

    return {"totalTokens": estimate_tokens(prompt_chars(body))}


# --- response: chat completion chunks -> Gemini responses ------------------------------------


@dataclass
class _ToolCall:
    id: str | None = None
    name: str = ""
    arguments: str = ""


class GeminiStream:
    """Turns OpenRouter chat completion chunks into Gemini GenerateContentResponse objects.

    `feed` returns the events to send now (thought summaries as they arrive, if asked for);
    `finish` returns the final event: the answer text and function calls, the thought signature
    on the first of them, the finish reason and usage. Answer text and tool calls are held to the
    end so that the signature rides on the first function call or, without one, on the single
    text part (Gemini CLI merges a later text part into an earlier one, dropping its signature)."""

    def __init__(self, signer: ThoughtSigner, model_version: str, include_thoughts: bool) -> None:
        self.signer = signer
        self.model_version = model_version
        self.include_thoughts = include_thoughts
        self.text: list[str] = []
        self.details: list[JSON] = []
        self.calls: dict[int, _ToolCall] = {}
        self.finish_reason: str | None = None
        self.native_finish_reason: str | None = None
        self.usage: JSON | None = None
        self.response_id: str | None = None
        self.error: JSON | None = None

    def _event(self, parts: list[JSON], final: bool = False) -> JSON:
        candidate: JSON = {"content": {"role": "model", "parts": parts}, "index": 0}
        event: JSON = {"candidates": [candidate], "modelVersion": self.model_version}
        if self.response_id is not None:
            event["responseId"] = self.response_id
        if final:
            candidate["finishReason"] = self.gemini_finish_reason()
            if (usage := self.usage_metadata()) is not None:
                event["usageMetadata"] = usage
        return event

    def feed(self, chunk: JSON) -> list[JSON]:
        if isinstance(chunk.get("error"), dict):
            self.error = chunk["error"]
            return []
        self.response_id = self.response_id or (
            chunk["id"] if isinstance(chunk.get("id"), str) else None
        )
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        thoughts: list[str] = []
        for choice in _list(chunk.get("choices")):
            choice = _dict(choice)
            if isinstance(choice.get("error"), dict):
                self.error = choice["error"]
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
            self.native_finish_reason = (
                choice.get("native_finish_reason") or self.native_finish_reason
            )
            delta = _dict(choice.get("delta"))
            if isinstance(text := delta.get("content"), str):
                self.text.append(text)
            for item in _list(delta.get("reasoning_details")):
                if isinstance(item, dict):
                    self._add_detail(item)  # pyright: ignore[reportUnknownArgumentType]
                    if item.get("type") == "reasoning.text" and isinstance(
                        thought := item.get("text"), str
                    ):
                        thoughts.append(thought)
            for call in _list(delta.get("tool_calls")):
                call = _dict(call)
                index = call.get("index")
                slot = self.calls.setdefault(
                    index if isinstance(index, int) else len(self.calls), _ToolCall()
                )
                slot.id = call.get("id") if isinstance(call.get("id"), str) else slot.id
                function = _dict(call.get("function"))
                slot.name += function.get("name") or ""
                slot.arguments += function.get("arguments") or ""
        thought = "".join(thoughts)
        if self.include_thoughts and thought:
            return [self._event([{"text": thought, "thought": True}])]
        return []

    def _add_detail(self, item: JSON) -> None:
        """Accumulate streamed reasoning items: a delta continues the previous item of the same
        type and index (text, summary or data appended)."""
        last = self.details[-1] if self.details else None
        if last is not None and (last.get("type"), last.get("index")) == (
            item.get("type"),
            item.get("index"),
        ):
            for name, value in item.items():
                if name in ("text", "summary", "data") and isinstance(value, str):
                    last[name] = str(last.get(name) or "") + value
                elif value is not None:
                    last[name] = value
            return
        self.details.append(dict(item))

    def gemini_finish_reason(self) -> str:
        native = self.native_finish_reason
        if isinstance(native, str) and _FINISH_REASON.match(native):
            return native
        return _CHAT_FINISH.get(str(self.finish_reason), "STOP" if self.finish_reason else "OTHER")

    def usage_metadata(self) -> JSON | None:
        if self.usage is None:
            return None
        prompt = int(self.usage.get("prompt_tokens") or 0)
        output = int(self.usage.get("completion_tokens") or 0)
        reasoning = int(
            _dict(self.usage.get("completion_tokens_details")).get("reasoning_tokens") or 0
        )
        cached = int(_dict(self.usage.get("prompt_tokens_details")).get("cached_tokens") or 0)
        metadata: JSON = {
            "promptTokenCount": prompt,
            "candidatesTokenCount": max(0, output - reasoning),
            "totalTokenCount": prompt + output,
        }
        if reasoning:
            metadata["thoughtsTokenCount"] = reasoning
        if cached:
            metadata["cachedContentTokenCount"] = cached
        return metadata

    def finish(self) -> JSON:
        """The final event (call once, after the last chunk)."""
        parts: list[JSON] = []
        text = "".join(self.text)
        if text:
            parts.append({"text": text})
        malformed = False
        for index in sorted(self.calls):
            call = self.calls[index]
            try:
                args = json.loads(call.arguments) if call.arguments.strip() else {}
            except ValueError:
                args = None
            if not isinstance(args, dict) or not call.name:
                malformed = True
                continue
            function_call: JSON = {"name": call.name, "args": args}
            if call.id:
                function_call["id"] = call.id
            parts.append({"functionCall": function_call})
        encrypted = signature_details(self.details)
        if encrypted:
            ids = [c.id or "" for _, c in sorted(self.calls.items())]
            signature = self.signer.encode(SignaturePayload(encrypted, ids))
            # Where Google puts it: the first function call, else the first part. Gemini CLI then
            # sees a signed first call (no synthetic signature) and keeps the signature.
            target = next((p for p in parts if "functionCall" in p), parts[0] if parts else None)
            if target is not None:
                target["thoughtSignature"] = signature
            else:
                parts.append({"text": "", "thoughtSignature": signature})
        if malformed:
            self.native_finish_reason = "MALFORMED_FUNCTION_CALL"
        return self._event(parts, final=True)

    def error_body(self) -> JSON:
        """A Google-style error object for an upstream error reported inside the stream."""
        error = self.error or {}
        code = error.get("code")
        status = code if isinstance(code, int) and 400 <= code < 600 else 502
        message = str(error.get("message") or "upstream error")[:500]
        return gemini_error(status, f"nasbench gateway: upstream error: {message}")


_STATUS_NAMES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    408: "DEADLINE_EXCEEDED",
    429: "RESOURCE_EXHAUSTED",
    499: "CANCELLED",
    500: "INTERNAL",
    502: "UNAVAILABLE",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}


def gemini_error(status: int, message: str) -> JSON:
    """Google's error envelope (Gemini CLI retries 429 and 5xx)."""
    name = _STATUS_NAMES.get(status, "INTERNAL" if status >= 500 else "INVALID_ARGUMENT")
    return {"error": {"code": status, "message": message, "status": name}}
