"""Run a vendor's native coding agent (Claude Code, Codex CLI, Gemini CLI) headlessly until a deadline.

Three layers keep the agent working for the whole wall-clock budget and stop it cleanly:
1. a Stop / AfterAgent hook (deadline_stop_hook.py) refuses to let the agent end its turn early;
2. if the CLI still exits early (hook cap, crash, API error) the session is resumed with a
   "continue" prompt (claude --resume / codex exec resume / gemini --resume);
3. at the deadline the CLI's process group gets SIGINT, then SIGKILL after --kill-grace-s.

Each run gets its own HOME and CLI config dir under --run-dir, a minimal environment (only the
keys that CLI needs plus --pass-env names), and stdin=/dev/null. Keep --workdir outside $HOME and
outside any repo that has CLAUDE.md/AGENTS.md/GEMINI.md: the CLIs read those files from parent
directories. The API keys the chosen CLI needs (ANTHROPIC_API_KEY, OPENAI_API_KEY,
OPENROUTER_API_KEY or GEMINI_API_KEY) must be set in the environment.

Example:
  python3 launch.py --cli claude --model claude-haiku-5-5 --workdir /tmp/nb/w1 \
      --run-dir /tmp/nb/r1 --prompt-file task.md --minutes 180
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import usage as usage_lib

HERE = Path(__file__).resolve().parent
HOOK = HERE / "deadline_stop_hook.py"
HOOK_TIMEOUT_S = 600  # must exceed --idle-sleep-s; Claude Code's default command-hook timeout


@dataclass
class Run:
    cli: str
    model: str
    workdir: Path
    run_dir: Path
    prompt: str
    deadline: float
    effort: str | None
    provider: str
    hook_grace_s: float
    idle_sleep_s: float
    kill_grace_s: float
    min_segment_s: float
    gemini_bin: str
    pass_env: list[str]

    @property
    def home(self) -> Path:
        return self.run_dir / "home"


def hook_command(run: Run, deny_word: str) -> str:
    return (
        f"{sys.executable} {HOOK} --deadline-unix {int(run.deadline)} --grace-s {run.hook_grace_s:.0f} "
        f"--idle-sleep-s {run.idle_sleep_s:.0f} --deny-word {deny_word} --log {run.run_dir / 'hook.log'}"
    )


def base_env(run: Run) -> dict[str, str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(run.home),
        "TERM": "dumb",
        "SHELL": "/bin/bash",
        "LANG": "C.UTF-8",
        "USER": os.environ.get("USER", "agent"),
        "AGENT_DEADLINE_UNIX": str(int(run.deadline)),
    }
    for name in run.pass_env:
        env[name] = os.environ[name]
    return env


def setup_claude(run: Run, env: dict[str, str]) -> Path:
    config_dir = run.run_dir / "claude_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "hooks": {"Stop": [{"hooks": [{"type": "command", "command": hook_command(run, "block")}]}]}
    }
    settings_path = run.run_dir / "claude_settings.json"
    settings_path.write_text(json.dumps(settings, indent=2))
    env |= {
        "CLAUDE_CONFIG_DIR": str(config_dir),
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_RETRY_WATCHDOG": "1",
    }
    if run.provider == "openrouter":
        env |= {
            "ANTHROPIC_BASE_URL": "https://openrouter.ai/api",
            "ANTHROPIC_AUTH_TOKEN": os.environ["OPENROUTER_API_KEY"],
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": run.model,  # background calls stay on the model under test
        }
    else:
        env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    return settings_path


def setup_codex(run: Run, env: dict[str, str]) -> None:
    codex_home = run.run_dir / "codex_home"
    codex_home.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if run.provider == "openrouter":
        lines += [
            'model_provider = "openrouter"',
            "[model_providers.openrouter]",
            'name = "OpenRouter"',
            'base_url = "https://openrouter.ai/api/v1"',
            'env_key = "OPENROUTER_API_KEY"',
            'wire_api = "responses"',
            "supports_websockets = false",
        ]
        env["OPENROUTER_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    else:
        env["CODEX_API_KEY"] = os.environ["OPENAI_API_KEY"]  # honored by `codex exec` only
    lines += [
        "[[hooks.Stop]]",
        "[[hooks.Stop.hooks]]",
        'type = "command"',
        f"command = {json.dumps(hook_command(run, 'block'))}",
        f"timeout = {HOOK_TIMEOUT_S}",
    ]
    (codex_home / "config.toml").write_text("\n".join(lines) + "\n")
    env["CODEX_HOME"] = str(codex_home)


def setup_gemini(run: Run, env: dict[str, str]) -> None:
    gemini_dir = run.home / ".gemini"
    gemini_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "security": {"auth": {"selectedType": "gemini-api-key"}, "folderTrust": {"enabled": False}},
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False},
        "privacy": {"usageStatisticsEnabled": False},
        "tools": {"shell": {"inactivityTimeout": 3600}},
        "hooks": {
            "AfterAgent": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "name": "deadline",
                            "command": hook_command(run, "deny"),
                            "timeout": HOOK_TIMEOUT_S * 1000,
                        }
                    ]
                }
            ]
        },
    }
    (gemini_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    # Gemini CLI only speaks the Gemini API: point it at a Gemini-API-compatible proxy (e.g. LiteLLM).
    env["GEMINI_API_KEY"] = os.environ["GEMINI_API_KEY"]
    if "GOOGLE_GEMINI_BASE_URL" in os.environ:
        env["GOOGLE_GEMINI_BASE_URL"] = os.environ["GOOGLE_GEMINI_BASE_URL"]


def build_command(
    run: Run, settings_path: Path | None, session: str | None, message: str
) -> list[str]:
    """First segment when `session` is None for codex; claude/gemini always know their session id."""
    if run.cli == "claude":
        assert session is not None and settings_path is not None
        cmd = ["claude", "-p", message, "--model", run.model, "--dangerously-skip-permissions"]
        cmd += ["--settings", str(settings_path), "--output-format", "stream-json", "--verbose"]
        cmd += ["--resume", session] if session_exists(run, session) else ["--session-id", session]
        return cmd + (["--effort", run.effort] if run.effort else [])
    if run.cli == "codex":
        flags = ["--json", "-m", run.model, "--dangerously-bypass-approvals-and-sandbox"]
        flags += ["--dangerously-bypass-hook-trust", "--skip-git-repo-check"]
        flags += ["-c", f'model_reasoning_effort="{run.effort}"'] if run.effort else []
        if session is None:
            return ["codex", "exec", *flags, "-C", str(run.workdir), message]
        return ["codex", "exec", "resume", *flags, session, message]
    assert session is not None
    cmd = [
        run.gemini_bin,
        "-p",
        message,
        "-m",
        run.model,
        "--approval-mode",
        "yolo",
        "-o",
        "stream-json",
    ]
    return cmd + (
        ["--resume", session] if session_exists(run, session) else ["--session-id", session]
    )


def session_exists(run: Run, session: str) -> bool:
    """True once the CLI has written a transcript for `session`, so it can be resumed."""
    if run.cli == "claude":
        return any((run.run_dir / "claude_config" / "projects").glob(f"*/{session}.jsonl"))
    return any((run.home / ".gemini" / "tmp").glob(f"*/chats/session-*-{session[:8]}*.jsonl"))


def run_segment(
    cmd: list[str], run: Run, env: dict[str, str], index: int
) -> tuple[int | None, bool]:
    """Run one CLI invocation in its own process group; returns (exit code, killed at deadline)."""
    out = (run.run_dir / f"segment_{index:02d}.stdout.jsonl").open("w")
    err = (run.run_dir / f"segment_{index:02d}.stderr.txt").open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=run.workdir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=err,
        start_new_session=True,
    )
    killed = False
    try:
        proc.wait(timeout=max(1.0, run.deadline - time.time()))
    except subprocess.TimeoutExpired:
        killed = True
        os.killpg(
            proc.pid, signal.SIGINT
        )  # Claude Code ends the turn and still writes its result event
        try:
            proc.wait(timeout=run.kill_grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    try:
        os.killpg(
            proc.pid, signal.SIGKILL
        )  # leftovers in the group (detached `setsid` jobs escape this)
    except ProcessLookupError:
        pass
    out.close()
    err.close()
    return proc.returncode, killed


def codex_thread_id(stdout_path: Path) -> str | None:
    for line in stdout_path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started":
            return str(event["thread_id"])
    return None


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--cli", choices=["claude", "codex", "gemini"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--minutes", type=float, required=True, help="wall-clock budget from now")
    p.add_argument("--effort", help="claude --effort / codex model_reasoning_effort")
    p.add_argument("--provider", choices=["native", "openrouter"], default="native")
    p.add_argument(
        "--hook-grace-s",
        type=float,
        default=60.0,
        help="hook lets the agent stop this close to the deadline",
    )
    p.add_argument(
        "--idle-sleep-s",
        type=float,
        default=60.0,
        help="hook pauses this long before re-blocking an agent that stopped again within 30 s",
    )
    p.add_argument(
        "--kill-grace-s", type=float, default=60.0, help="SIGINT -> SIGKILL delay at the deadline"
    )
    p.add_argument(
        "--min-segment-s",
        type=float,
        default=120.0,
        help="do not resume with less time than this left",
    )
    p.add_argument("--gemini-bin", default="gemini")
    p.add_argument(
        "--pass-env", default="", help="comma-separated env var names to pass to the agent"
    )
    args = p.parse_args()

    run = Run(
        cli=args.cli,
        model=args.model,
        workdir=args.workdir.resolve(),
        run_dir=args.run_dir.resolve(),
        prompt=args.prompt_file.read_text(),
        deadline=time.time() + 60 * args.minutes,
        effort=args.effort,
        provider=args.provider,
        hook_grace_s=args.hook_grace_s,
        idle_sleep_s=args.idle_sleep_s,
        kill_grace_s=args.kill_grace_s,
        min_segment_s=args.min_segment_s,
        gemini_bin=args.gemini_bin,
        pass_env=[n for n in args.pass_env.split(",") if n],
    )
    run.workdir.mkdir(parents=True, exist_ok=True)
    run.home.mkdir(parents=True, exist_ok=True)
    env = base_env(run)
    settings_path = None
    if run.cli == "claude":
        settings_path = setup_claude(run, env)
    elif run.cli == "codex":
        setup_codex(run, env)
    else:
        setup_gemini(run, env)

    session: str | None = None if run.cli == "codex" else str(uuid.uuid4())
    log = (run.run_dir / "segments.jsonl").open("a")
    index = 0
    short_streak = 0
    while run.deadline - time.time() > (run.min_segment_s if index else 0):
        if index == 0:
            message = run.prompt
        else:
            minutes_left = (run.deadline - time.time()) / 60
            message = (
                f"Continue working on the task from where you left off. About {minutes_left:.0f} minutes "
                "remain before the wall-clock deadline; the session is stopped automatically then."
            )
        cmd = build_command(run, settings_path, session, message)
        start = time.time()
        rc, killed = run_segment(cmd, run, env, index)
        if run.cli == "codex" and session is None:
            session = codex_thread_id(run.run_dir / f"segment_{index:02d}.stdout.jsonl")
        # A CLI that keeps exiting within a minute (API outage, auth error, hook cap) would make this
        # loop spin; back off exponentially and give up after ~8 short segments in a row.
        short_streak = short_streak + 1 if time.time() - start < 60 else 0
        if short_streak:
            time.sleep(min(300.0, 15.0 * 2**short_streak, max(0.0, run.deadline - time.time())))
        record = {
            "index": index,
            "start": start,
            "end": time.time(),
            "rc": rc,
            "killed_at_deadline": killed,
            "session": session,
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        index += 1
        if killed or short_streak >= 8:
            break
    log.close()

    extract = {
        "claude": usage_lib.claude_usage,
        "codex": usage_lib.codex_usage,
        "gemini": usage_lib.gemini_usage,
    }
    source = {
        "claude": run.run_dir / "claude_config",
        "codex": run.run_dir / "codex_home",
        "gemini": run.home,
    }
    summary = {
        "cli": run.cli,
        "model": run.model,
        "session": session,
        "segments": index,
        "usage": extract[run.cli](source[run.cli]),
    }
    (run.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
