"""C-c in a real interactive bash (tmux, bash 5): `nas` ended by SIGINT stops the `for` loop or
`;` list around it after one C-c, and the message still prints (key ctrlc-build). The control is
bench-openai-v1's behaviour (the message, then exit status 130: `main` returned it), under which
bash ran the rest of the loop or list: gpt-5.3-codex's `for i in {1..N}; do nas wait --timeout
540; done` survived three C-c presses (runs/openai-10h-w2/VOID.json).

Each test runs its own tmux server (socket under a new directory in /tmp, TMUX_TMPDIR), every
tmux call has a timeout, and the server is killed at the end. `nas wait` blocks in a long poll
against the fake gateway of tests/test_cli_commands.py.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nasbench.cli import nas
from tests.test_cli_commands import FakeBroker, make_handler, write_env

pytestmark = pytest.mark.skipif(
    shutil.which("tmux") is None or shutil.which("bash") is None, reason="needs tmux and bash"
)

TMUX_TIMEOUT_S = 10.0
WAIT_S = 15.0
SESSION = "ctrlc"
MESSAGE = nas.INTERRUPTED_MESSAGE
# bench-openai-v1's handler: the same message, then `main` returned 130 (no SIGINT).
OLD_CLI = """#!{python}
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("nas_cli", {path!r})
module = importlib.util.module_from_spec(spec)
sys.modules["nas_cli"] = module
spec.loader.exec_module(module)
os.kill = lambda pid, signum: None
sys.exit(module.main())
"""


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client killed during its poll (what these tests do) is not a server error."""


@dataclass
class Shell:
    """An interactive bash in a private tmux server, with `nas` on its PATH."""

    variant: str  # "fixed" (this checkout's nas.py) or "old" (the control)
    tmux: list[str]
    env: dict[str, str]
    broker: FakeBroker

    def run_tmux(self, *args: str) -> str:
        result = subprocess.run(
            [*self.tmux, *args],
            env=self.env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=TMUX_TIMEOUT_S,
            check=True,
        )
        return result.stdout

    def type_line(self, line: str) -> None:
        self.run_tmux("send-keys", "-t", SESSION, "-l", line)
        self.run_tmux("send-keys", "-t", SESSION, "Enter")

    def ctrl_c(self) -> None:
        self.run_tmux("send-keys", "-t", SESSION, "C-c")

    def lines(self) -> list[str]:
        text = self.run_tmux("capture-pane", "-p", "-J", "-S", "-", "-t", SESSION)
        return [line.rstrip() for line in text.rstrip("\n").splitlines()]

    def polls(self) -> int:
        return sum(op == "wait" for op, _ in self.broker.requests)

    def wait_for(self, check: Callable[[], bool], what: str) -> None:
        end = time.monotonic() + WAIT_S
        while not check():
            if time.monotonic() > end:
                raise AssertionError(f"no {what} within {WAIT_S:g} s:\n" + "\n".join(self.lines()))
            time.sleep(0.05)

    def wait_for_line(self, line: str) -> None:
        self.wait_for(lambda: line in self.lines(), repr(line))

    def wait_for_prompt(self) -> None:
        self.wait_for(lambda: self.lines()[-1:] == ["$"], "prompt")

    def message_lines(self) -> list[int]:
        """Where nas's message is: after the tty's echo of C-c ("^C") on a Linux tty (the
        sandbox's gVisor tty echoes nothing)."""
        lines = self.lines()
        return [i for i, line in enumerate(lines) if line.removeprefix("^C") == MESSAGE]

    def interrupt_after_first_poll(self) -> None:
        """One C-c once `nas wait` is blocked in its long poll; returns when nas has printed its
        message (C-c also discards typed-ahead input, so nothing is typed before that)."""
        self.wait_for(lambda: self.polls() >= 1, "nas wait poll")
        self.ctrl_c()
        self.wait_for(lambda: bool(self.message_lines()), "message")


def write_cli(directory: Path, old: bool) -> None:
    """`nas` as the sandbox installs it (nas.py, one file, run by its shebang), or the old
    handler around it."""
    source = Path(nas.__file__)
    directory.mkdir()
    cli = directory / "nas"
    if old:
        cli.write_text(OLD_CLI.format(python=sys.executable, path=str(source)))
    else:
        body = source.read_text().split("\n", 1)[1]  # nas.py without its `env python3` line
        cli.write_text(f"#!{sys.executable}\n{body}")
    cli.chmod(0o755)


@pytest.fixture(params=["fixed", "old"])
def shell(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Shell]:
    broker = FakeBroker(deadline=time.time() + 3600, wait_cap_s=5.0)
    broker.add_job()  # never finishes: each poll is held until its timeout
    server = QuietServer(("127.0.0.1", 0), make_handler(broker))
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    write_env(tmp_path / "env", f"http://127.0.0.1:{server.server_port}", broker.deadline, tmp_path)
    bin_dir = tmp_path / "bin"
    write_cli(bin_dir, old=request.param == "old")
    socket_dir = tempfile.mkdtemp(prefix="nas-ctrlc-", dir="/tmp")  # short: a socket path limit
    env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE")}
    env["TMUX_TMPDIR"] = socket_dir
    tmux = ["tmux", "-L", SESSION, "-f", "/dev/null"]
    pane_env = [
        f"PATH={bin_dir}:/usr/bin:/bin",
        f"HOME={tmp_path}",
        f"NAS_ENV_FILE={tmp_path / 'env'}",
        "TERM=xterm",
        "PS1=$ ",
    ]
    subprocess.run(
        [*tmux, "new-session", "-d", "-s", SESSION, "-x", "200", "-y", "50", "-c", str(tmp_path)]
        + ["env", "-i", *pane_env, "bash", "--norc", "--noprofile", "-i"],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=TMUX_TIMEOUT_S,
        check=True,
    )
    shell = Shell(request.param, tmux, env, broker)
    try:
        shell.wait_for_prompt()
        yield shell
    finally:
        subprocess.run(
            [*tmux, "kill-server"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=TMUX_TIMEOUT_S,
        )
        for job_id in list(broker.jobs):
            broker.finish(job_id)  # ends the polls the killed clients left behind
        server.shutdown()
        server.server_close()
        shutil.rmtree(socket_dir, ignore_errors=True)


def test_one_c_c_stops_a_foreground_loop_of_nas_wait(shell: Shell) -> None:
    shell.type_line('for i in 1 2 3; do echo "iter $i"; nas wait --timeout 30; done; echo LOOP_END')
    shell.wait_for_line("iter 1")
    shell.interrupt_after_first_poll()
    if shell.variant == "old":  # the control: bash runs the loop's next `nas wait`
        shell.wait_for_line("iter 2")
        shell.wait_for(lambda: shell.polls() >= 2, "the second nas wait's poll")
        return
    shell.wait_for_prompt()
    shell.type_line('echo "rc=$?"')
    shell.wait_for_line("rc=130")
    lines = shell.lines()
    assert len(shell.message_lines()) == 1 and shell.polls() == 1
    assert "iter 2" not in lines and "LOOP_END" not in lines
    assert not any("Traceback" in line for line in lines)


def test_one_c_c_stops_a_semicolon_list(shell: Shell) -> None:
    shell.type_line("nas wait --timeout 30; echo NEXT_COMMAND")
    shell.interrupt_after_first_poll()
    if shell.variant == "old":  # the control: bash runs the rest of the list
        shell.wait_for_line("NEXT_COMMAND")
        return
    shell.wait_for_prompt()
    shell.type_line('echo "rc=$?"')
    shell.wait_for_line("rc=130")
    assert len(shell.message_lines()) == 1 and "NEXT_COMMAND" not in shell.lines()


def test_a_lone_command_reports_status_130_either_way(shell: Shell) -> None:
    """$? is 130 both ways (a shell reports a death by SIGINT as 128 + 2). The one visible
    difference: bash prints an empty line after a foreground job killed by SIGINT."""
    shell.type_line("nas wait --timeout 30")
    shell.interrupt_after_first_poll()
    shell.wait_for_prompt()
    shell.type_line('echo "rc=$?"')
    shell.wait_for_line("rc=130")
    lines = shell.lines()
    [at] = shell.message_lines()
    after = ["", '$ echo "rc=$?"'] if shell.variant == "fixed" else ['$ echo "rc=$?"']
    assert lines[at + 1 : at + 1 + len(after)] == after
