"""Refusals and the provider-format error bodies the gateway answers with.

Each route answers in its clients' own error format so their retry and recovery logic works
(Claude Code, for example, matches Anthropic error wording to drop a rejected tool and retry).
"""

from __future__ import annotations

import json
from typing import Any, Literal

ErrorStyle = Literal["anthropic", "openai", "gemini", "nas"]

_ANTHROPIC_ERRORS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
}
_GOOGLE_STATUS = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    413: "INVALID_ARGUMENT",
    429: "RESOURCE_EXHAUSTED",
}


class GatewayError(Exception):
    """A refused request: HTTP status, short log code, agent-facing message."""

    def __init__(self, status: int, code: str, message: str, violation: bool = True) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.violation = status, code, message, violation


def error_body(
    style: ErrorStyle, status: int, message: str, code: str
) -> tuple[bytes, dict[str, str]]:
    """An error response in the format the route's clients parse (so their retry logic works)."""
    message = f"nasbench gateway: {message}"
    payload: dict[str, Any]
    if style == "anthropic":
        kind = _ANTHROPIC_ERRORS.get(status, "api_error")
        payload = {"type": "error", "error": {"type": kind, "message": message}}
    elif style == "openai":
        kind = "invalid_request_error" if status < 500 else "server_error"
        payload = {"error": {"message": message, "type": kind, "code": code, "param": None}}
    elif style == "gemini":
        google = _GOOGLE_STATUS.get(status, "UNAVAILABLE")
        payload = {"error": {"code": status, "message": message, "status": google}}
    else:
        payload = {"error": message, "code": code}
    headers = {"content-type": "application/json"}
    if status == 429:
        headers["retry-after"] = "1"
    if status >= 500:
        headers["x-should-retry"] = "true"
    return json.dumps(payload).encode(), headers
