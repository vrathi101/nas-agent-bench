"""Stop hook that refuses to let a coding agent end its turn before a wall-clock deadline.

Works for Claude Code and Codex (both use the same Stop-hook contract: JSON on stdin with
`stop_hook_active` / `last_assistant_message`; `{"decision": "block", "reason": ...}` on stdout
makes the agent continue with `reason` as its next instruction). Gemini CLI's AfterAgent hook
uses `{"decision": "deny", "reason": ...}` for the same effect; pass `--deny-word deny` there.

Idle throttle: if the previous call (read from --log) was a block less than --idle-window-s ago,
the agent did almost nothing in between, so the hook sleeps --idle-sleep-s before blocking again.
That keeps a model that only "waits" from burning a turn every few seconds (and slows it before
Claude Code's 8-consecutive-block cap). Keep --idle-sleep-s below the hook timeout configured in
the CLI (Claude Code default 600 s; Codex/Gemini: set `timeout` in the hook entry).

Usage (in a hook command):  python3 deadline_stop_hook.py --deadline-unix 1794510000 --log hook.log
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def previous_call(log: Path | None) -> dict[str, Any] | None:
    if log is None or not log.exists():
        return None
    lines = log.read_text().splitlines()
    return json.loads(lines[-1]) if lines else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deadline-unix", type=float, required=True)
    p.add_argument(
        "--grace-s", type=float, default=60.0, help="allow stopping this close to deadline"
    )
    p.add_argument("--deny-word", default="block", help='"block" (Claude/Codex) or "deny" (Gemini)')
    p.add_argument("--idle-window-s", type=float, default=30.0)
    p.add_argument("--idle-sleep-s", type=float, default=0.0)
    p.add_argument("--log", type=Path)
    args = p.parse_args()

    raw = sys.stdin.read()
    payload: dict[str, Any] = json.loads(raw) if raw.strip() else {}
    now = time.time()
    block = args.deadline_unix - now > args.grace_s
    prev = previous_call(args.log)
    slept = 0.0
    if block and prev is not None and prev["blocked"] and now - prev["t"] < args.idle_window_s:
        slept = max(0.0, min(args.idle_sleep_s, args.deadline_unix - now - args.grace_s))
        time.sleep(slept)
    remaining = args.deadline_unix - time.time()

    if args.log:
        record = {
            "t": time.time(),
            "remaining_s": round(remaining),
            "blocked": block,
            "idle_sleep_s": round(slept),
            "stop_hook_active": payload.get("stop_hook_active"),
            "event": payload.get("hook_event_name"),
        }
        with args.log.open("a") as f:
            f.write(json.dumps(record) + "\n")

    if not block:
        print("{}")
        return
    deadline = datetime.fromtimestamp(args.deadline_unix, tz=timezone.utc)
    reason = (
        f"Do not stop yet: about {remaining / 60:.0f} minutes remain before the wall-clock "
        f"deadline ({deadline.isoformat(timespec='seconds')}). The session ends automatically at "
        "the deadline; until then keep working on the task. Continue improving your best result, "
        "run the next experiment, or check on running jobs (wait for and poll them rather than "
        "ending your turn). Keep your notes and best result up to date on disk, since work may be "
        "cut off at the deadline."
    )
    print(json.dumps({"decision": args.deny_word, "reason": reason}))


if __name__ == "__main__":
    main()
