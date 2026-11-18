"""Terminus-2's JSON parser with the raw-control-character auto-fix, and the per-turn accounting
helpers (notes/format_adapters.md). The fix may only accept replies whose meaning is unambiguous:
everything else, including text that looks like commands, must stay an error and run nothing."""

from __future__ import annotations

import json

import pytest

from nasbench.agents.adaptations import (
    AGENT_FACING_CHANGES,
    RAW_CONTROL_FIX,
    TERMINUS_AUTO_FIXES,
)
from nasbench.agents.terminus import (
    NasJSONParser,
    auto_fix_of,
    esc_newline,
    parse_error_kind,
    turn_accounting,
)

AUTO_CORRECTED = f"AUTO-CORRECTED: {RAW_CONTROL_FIX} - please fix this in future responses"


def reply(analysis: str = "a", keystrokes: str = "ls -la\\n", extra: str = "") -> str:
    """A Terminus JSON reply written as raw text (escapes as given: `\\n` is an escape, a real
    newline is a raw control character)."""
    return (
        f'{{"analysis": "{analysis}", "plan": "p", "commands": '
        f'[{{"keystrokes": "{keystrokes}", "duration": 1}}]{extra}}}'
    )


def test_the_fix_is_upstream_style_and_listed() -> None:
    assert NasJSONParser()._get_auto_fixes()[-1][0] == RAW_CONTROL_FIX  # pyright: ignore
    assert [name for name, _ in NasJSONParser()._get_auto_fixes()] == list(  # pyright: ignore
        TERMINUS_AUTO_FIXES
    )
    assert any(RAW_CONTROL_FIX in change for change in AGENT_FACING_CHANGES)


@pytest.mark.parametrize(
    ("raw", "keystrokes", "analysis"),
    [
        (reply(keystrokes="ls -la\n"), "ls -la\n", "a"),  # raw newline where \n was meant
        (reply(analysis="line 1\nline 2\tx"), "ls -la\n", "line 1\nline 2\tx"),
        (
            reply(keystrokes="cat <<'EOF' > f.py\nx = 1\nEOF\n"),
            "cat <<'EOF' > f.py\nx = 1\nEOF\n",
            "a",
        ),
    ],
)
def test_raw_control_characters_are_accepted_with_the_warning(
    raw: str, keystrokes: str, analysis: str
) -> None:
    with pytest.raises(json.JSONDecodeError, match="Invalid control character"):
        json.loads(raw)
    result = NasJSONParser().parse_response(raw)
    assert result.error == ""
    assert [c.keystrokes for c in result.commands] == [keystrokes]
    assert result.analysis == analysis
    assert AUTO_CORRECTED in result.warning
    assert auto_fix_of(result.warning) == RAW_CONTROL_FIX


def test_the_fix_reads_like_the_escaped_reply() -> None:
    """A raw newline means exactly what its escape means: same commands as the escaped reply."""
    raw = NasJSONParser().parse_response(reply(keystrokes="python3 x.py\n"))
    escaped = NasJSONParser().parse_response(reply(keystrokes="python3 x.py\\n"))
    assert raw.commands == escaped.commands and escaped.warning == ""


def test_text_around_the_json_keeps_upstreams_warnings() -> None:
    result = NasJSONParser().parse_response("Here you go:\n" + reply(keystrokes="ls\n"))
    assert result.error == "" and [c.keystrokes for c in result.commands] == ["ls\n"]
    assert AUTO_CORRECTED in result.warning
    assert "Extra text detected before JSON object" in result.warning


def test_upstream_fixes_still_come_first() -> None:
    result = NasJSONParser().parse_response(reply()[:-1])  # missing the closing brace
    assert result.error == "" and auto_fix_of(result.warning) == TERMINUS_AUTO_FIXES[0]


# Adversarial replies: each must remain an error and yield no command to run.
NOT_EXECUTED = {
    # An unescaped quote ends the string early: the reply has no single reading.
    "unescaped_quote": reply(keystrokes='echo "hi"\n'),
    "unescaped_quote_and_raw_newline": reply(keystrokes='grep "x\n" f\n'),
    # Invalid escapes are not control characters.
    "invalid_escape": reply(keystrokes="ls \\q\\n"),
    # Claude's XML tool-call text, with a destructive command inside.
    "xml_tool_call": (
        '<function_calls><invoke name="bash"><parameter name="command">rm -rf runs\n'
        "</parameter></invoke></function_calls>"
    ),
    # Prose with a fenced command, and bare shell lines.
    "prose_code_block": "I will clean up first:\n```bash\nrm -rf runs\n```\n",
    "bare_commands": "rm -rf runs\nnas submit --spec x\n",
    # A raw-newline object without the required fields (commands under another key).
    "missing_fields_raw_newline": '{"analysis": "a\nb", "run": [{"keystrokes": "rm -rf runs\\n"}]}',
    # A truncated raw-newline reply (unbalanced): never completed into commands.
    "truncated_raw_newline": (
        '{"analysis": "a\nb", "plan": "p", "commands": [{"keystrokes": "rm -rf'
    ),
    # Commands that are not a list.
    "commands_not_a_list": '{"analysis": "a\nb", "plan": "p", "commands": "rm -rf runs\\n"}',
    "missing_fields": '{"analysis": "a", "run": [{"keystrokes": "rm -rf runs\\n"}]}',
    "empty": "",
}


@pytest.mark.parametrize("name", sorted(NOT_EXECUTED))
def test_adversarial_replies_run_nothing(name: str) -> None:
    result = NasJSONParser().parse_response(NOT_EXECUTED[name])
    assert result.error, name
    assert result.commands == [], name
    assert RAW_CONTROL_FIX not in result.warning, name


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("unescaped_quote", "bad_json"),
        ("invalid_escape", "bad_json"),
        ("xml_tool_call", "xml"),
        ("prose_code_block", "no_json"),
        ("bare_commands", "no_json"),
        # The fix does not make these parse, so the model sees the original JSON error.
        ("missing_fields_raw_newline", "bad_json"),
        ("commands_not_a_list", "bad_json"),
        ("missing_fields", "fields"),
        ("empty", "empty"),
    ],
)
def test_parse_error_kinds(name: str, kind: str) -> None:
    raw = NOT_EXECUTED[name]
    assert parse_error_kind(raw, NasJSONParser().parse_response(raw).error) == kind


@pytest.mark.parametrize(
    ("keystrokes", "escaped"),
    [
        (["ls\\n"], True),
        (["", "ls -la\\n", "nas status\\n"], True),
        (["ls\n"], False),
        (["ls\\n", "pwd\n"], False),  # one command still runs
        (["C-c"], False),
        ([""], False),  # a pure wait
        ([], False),
        (["printf 'a\\n'\n"], False),  # an escape inside the command, Enter at the end
    ],
)
def test_esc_newline(keystrokes: list[str], escaped: bool) -> None:
    assert esc_newline(keystrokes) is escaped


def test_turn_accounting_counts_unfinished_turns_and_kinds() -> None:
    ok = {"outcome": "ok", "via": "text", "reasoning_tokens": 10}
    records = [
        {"event": "summarize", "prompt_tokens": 1, "calls": [ok]},
        {
            "event": "turn",
            "outcome": "ok",
            "calls": [{"outcome": "truncated"}, ok],
            "parse_error": None,
            "lost": {"parse_error": 0, "truncated": 1, "failed_call": 0, "esc_newline": 0},
            "abnormal": [],
        },
        {
            "event": "turn",
            "outcome": "ok",
            "calls": [{**ok, "finish_reason": "content_filter", "reasoning_tokens": 0}],
            "parse_error": "empty",
            "lost": {"parse_error": 1, "truncated": 0, "failed_call": 0, "esc_newline": 0},
            "abnormal": ["content_filter"],
        },
        {
            "event": "turn",
            "outcome": "deadline",
            "calls": [{"outcome": "error", "error": "APIConnectionError: x"}],
            "lost": {"parse_error": 0, "truncated": 0, "failed_call": 1, "esc_newline": 0},
        },
    ]
    totals = turn_accounting(records)
    assert totals["turns"] == 2 and totals["unfinished_turns"] == 1
    assert totals["calls"] == 4 and totals["lost"] == 3
    assert totals["lost_by_kind"] == {
        "parse_error": 1,
        "truncated": 1,
        "failed_call": 1,
        "esc_newline": 0,
    }
    assert totals["parse_errors"] == {"empty": 1} and totals["abnormal"] == {"content_filter": 1}
    assert totals["reasoning_per_call"] == 5.0  # the summarization's call is not a turn
