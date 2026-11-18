"""Drive a Codex thread goal headlessly through `codex app-server` (stdio JSON-RPC).

`codex exec` runs exactly one turn per invocation: a goal created there stays `active` in
$CODEX_HOME/goals_1.sqlite but nothing continues it. The app server is the component that runs
automatic goal continuations (it is what the TUI's `/goal` uses), so this script:

1. starts `codex app-server`, initializes, starts a thread (approval `never`, chosen sandbox);
2. sets the goal with `thread/goal/set` (origin `user`) and starts the first turn;
3. logs every server message to a JSONL file, answers `currentTime/read`, declines approvals;
4. exits when the goal reaches a terminal status, or at the wall-clock deadline interrupts the
   running turn, pauses the goal, and shuts the server down.

The caller provides auth/env (e.g. CODEX_HOME, CODEX_API_KEY) and cwd isolation.
"""

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

JsonObj = dict[str, Any]
TERMINAL_GOAL_STATUSES = {"complete", "blocked", "budgetLimited", "usageLimited", "paused"}


class AppServer:
    """Minimal newline-delimited JSON-RPC client for `codex app-server`."""

    def __init__(self, cmd: list[str], log_path: Path) -> None:
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self.inbox: queue.Queue[JsonObj | None] = queue.Queue()
        self.log = log_path.open("a")
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            msg: JsonObj = json.loads(line)
            self.log.write(json.dumps({"t": time.time(), "dir": "in", "msg": msg}) + "\n")
            self.log.flush()
            self.inbox.put(msg)
        self.inbox.put(None)

    def send(self, msg: JsonObj) -> None:
        assert self.proc.stdin is not None
        self.log.write(json.dumps({"t": time.time(), "dir": "out", "msg": msg}) + "\n")
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: JsonObj) -> int:
        self.next_id += 1
        self.send({"id": self.next_id, "method": method, "params": params})
        return self.next_id

    def call(self, method: str, params: JsonObj, timeout: float = 120.0) -> JsonObj:
        """Send a request and block until its response; other messages are re-queued."""
        req_id = self.request(method, params)
        deferred: list[JsonObj | None] = []
        end = time.time() + timeout
        try:
            while time.time() < end:
                msg = self.inbox.get(timeout=max(0.0, end - time.time()))
                if msg is not None and msg.get("id") == req_id and "method" not in msg:
                    if "error" in msg:
                        raise RuntimeError(f"{method} failed: {msg['error']}")
                    return msg["result"]
                deferred.append(msg)
        finally:
            for m in deferred:
                self.inbox.put(m)
        raise TimeoutError(method)

    def close(self, grace_s: float = 20.0) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=grace_s)
        self.log.close()


def answer_server_request(server: AppServer, msg: JsonObj) -> None:
    method = msg["method"]
    if method == "currentTime/read":
        server.send({"id": msg["id"], "result": {"currentTimeAt": int(time.time())}})
    elif method.endswith("requestApproval") or method in (
        "applyPatchApproval",
        "execCommandApproval",
    ):
        server.send({"id": msg["id"], "result": {"decision": "decline"}})
    else:
        server.send({"id": msg["id"], "error": {"code": -32601, "message": "unsupported"}})


def run(args: argparse.Namespace) -> int:
    objective = (
        Path(args.objective_file).read_text().strip() if args.objective_file else args.objective
    )
    deadline = time.time() + args.deadline_s
    cmd = ["codex", "app-server", "-c", f'model_reasoning_effort="{args.effort}"']
    server = AppServer(cmd, Path(args.log))
    server.call("initialize", {"clientInfo": {"name": "nas-agent-bench", "version": "0.1"}})
    server.send({"method": "initialized"})
    started = server.call(
        "thread/start",
        {"cwd": args.cwd, "model": args.model, "approvalPolicy": "never", "sandbox": args.sandbox},
    )
    thread_id: str = started["thread"]["id"]
    goal_params: JsonObj = {
        "threadId": thread_id,
        "objective": objective,
        "status": "active",
        "origin": "user",
    }
    if args.token_budget:
        goal_params["tokenBudget"] = args.token_budget
    server.call("thread/goal/set", goal_params)
    server.call(
        "turn/start", {"threadId": thread_id, "input": [{"type": "text", "text": args.kickoff}]}
    )

    active_turn: str | None = None
    goal_status = "active"
    usage: JsonObj = {}
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        try:
            msg = server.inbox.get(timeout=min(remaining, 5.0))
        except queue.Empty:
            continue
        if msg is None:
            print("app-server exited", file=sys.stderr)
            break
        method = msg.get("method")
        if method is not None and "id" in msg:
            answer_server_request(server, msg)
            continue
        params: JsonObj = msg.get("params", {})
        if method == "turn/started":
            active_turn = params["turn"]["id"]
        elif method == "turn/completed":
            active_turn = None
        elif method == "thread/tokenUsage/updated":
            usage = params["tokenUsage"]["total"]
        elif method == "thread/goal/updated":
            goal_status = params["goal"]["status"]
            print(f"goal -> {goal_status} ({params['goal']['tokensUsed']} tok)", file=sys.stderr)
        if goal_status in TERMINAL_GOAL_STATUSES and active_turn is None:
            break

    timed_out = time.time() >= deadline
    if timed_out:
        if active_turn is not None:
            server.request("turn/interrupt", {"threadId": thread_id, "turnId": active_turn})
        server.request(
            "thread/goal/set", {"threadId": thread_id, "status": "paused", "origin": "user"}
        )
        time.sleep(5)
    server.close()
    summary = {
        "thread_id": thread_id,
        "goal_status": goal_status,
        "timed_out": timed_out,
        "usage": usage,
    }
    print(json.dumps(summary))
    return 0


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--cwd", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--effort", default="medium")
    p.add_argument("--sandbox", default="danger-full-access")
    p.add_argument("--objective")
    p.add_argument("--objective-file")
    p.add_argument("--kickoff", default="Begin working on the active thread goal.")
    p.add_argument("--deadline-s", type=float, required=True)
    p.add_argument("--token-budget", type=int)
    p.add_argument("--log", required=True)
    args = p.parse_args()
    if not (args.objective or args.objective_file):
        p.error("one of --objective / --objective-file is required")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
