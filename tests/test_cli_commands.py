"""`nas` commands and `nasbench_client` against a fake gateway that speaks the /nas/v1 contract."""

import argparse
import hashlib
import io
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.error
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from nasbench.cli import client, nas

Json = dict[str, Any]
KEY = "nbk_test"
SPEC: Json = {"format": "nas-bench.arch.v1", "d_model": 384, "n_heads": 6, "layers": [], "ffns": {}}
TERMINAL = {"done", "failed", "timeout", "cancelled", "expired", "infra_failed"}


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def curve(steps: int, offset: float = 0.0) -> list[Json]:
    return [
        {
            "step": s,
            "dev_ce": 3.0 - s / 5000 + offset,
            "train_diag_ce": 2.9,
            "train_loss": 2.8,
            "elapsed_s": s / 40,
        }
        for s in range(0, steps + 1, 250)
    ]


@dataclass
class FakeBroker:
    """In-memory stand-in for Broker.agent_op behind the gateway's /nas/v1/<op> relay."""

    deadline: float
    jobs: dict[str, Json] = field(default_factory=dict)
    final: Json | None = None
    requests: list[tuple[str, Json]] = field(default_factory=list)
    # the next requests' failures: an HTTP code (JSON `{"error": "broker restarting"}`), or
    # (code, content type, raw body)
    fail_next: list[int | tuple[int, str, bytes]] = field(default_factory=lambda: [])
    wait_cap_s: float = 55.0  # a long-poll may return before its timeout
    locked: bool = False  # final_set answers 409 "final is locked" (past the deadline)
    seq: int = 0
    changed: threading.Condition = field(default_factory=threading.Condition)

    def add_job(self, seed: int = 0, status: str = "queued", spec: Json = SPEC) -> str:
        with self.changed:
            job_id = f"j-{len(self.jobs) + 1:04d}"
            self.jobs[job_id] = {
                "job_id": job_id,
                "status": status,
                "spec_hash": hashlib.sha256(json.dumps(spec).encode()).hexdigest(),
                "params": 27_144_960,
                "seed": seed,
                "stop_at": 5000,
                "steps_done": 0,
                "tag": None,
                "spec": spec,
            }
            return job_id

    def finish(self, job_id: str, best: float = 2.0) -> None:
        with self.changed:
            self.seq += 1
            job = self.jobs[job_id]
            job.update(status="done", seq=self.seq, steps_done=5000, best_dev_ce=best)
            job.update(best_step=5000, delta_ref=0.004, delta_ref_mean=-0.003, gpu_seconds=130.0)
            job.update(curve=curve(5000))
            self.changed.notify_all()

    def summary(self, job: Json) -> Json:
        return {k: v for k, v in job.items() if k not in ("curve", "spec")}

    def wait(self, payload: Json) -> Json:
        deadline = time.monotonic() + min(payload["timeout"], self.wait_cap_s)
        with self.changed:
            ids = payload.get("job_ids")
            if ids is None:
                ids = [i for i, j in self.jobs.items() if j["status"] not in TERMINAL]
            while True:
                finished = [
                    self.summary(self.jobs[i]) for i in ids if self.jobs[i]["status"] in TERMINAL
                ]
                pending = [i for i in ids if self.jobs[i]["status"] not in TERMINAL]
                done = not pending if payload["all"] else bool(finished)
                left = deadline - time.monotonic()
                if done or not ids or left <= 0:
                    return {"finished": finished, "pending": pending}
                self.changed.wait(left)

    def info(self) -> Json:
        states = [j["status"] for j in self.jobs.values()]
        return {
            "episode_id": "ep-test",
            "task": "minparams",
            "started_utc": iso(self.deadline - 7 * 3600),
            "deadline_utc": iso(self.deadline),
            "now_utc": iso(time.time()),
            "seconds_left": self.deadline - time.time(),
            "slots": 4,
            "running": states.count("running"),
            "dispatched": 0,
            "queued": states.count("queued"),
            "done": states.count("done"),
            "failed": states.count("failed"),
            "gpu_seconds_used": 130.0 * states.count("done"),
            "final": self.final,
            "seed_range": [0, 999],
            "max_steps": 5000,
        }

    def submit(self, payload: Json) -> Json:
        rows: list[Json] = []
        for index, spec in enumerate(payload["specs"]):
            for seed in payload["seeds"]:
                same = [
                    j
                    for j in self.jobs.values()
                    if j["spec"] == spec
                    and j["seed"] == seed
                    and j["stop_at"] == payload.get("stop_at", 5000)
                ]
                if same:
                    rows.append({**self.summary(same[0]), "dedup_of": same[0]["job_id"]})
                    rows[-1]["spec_index"] = index
                    continue
                job_id = self.add_job(seed, spec=spec)
                self.jobs[job_id].update(
                    stop_at=payload.get("stop_at", 5000), tag=payload.get("tag")
                )
                rows.append({**self.summary(self.jobs[job_id]), "spec_index": index})
        return {"jobs": rows}

    def handle(self, op: str, payload: Json) -> tuple[int, Json]:
        jobs = list(self.jobs.values())
        if op == "info":
            return 200, self.info()
        if op == "submit":
            return 200, self.submit(payload)
        if op == "jobs":
            return 200, {"jobs": [self.summary(j) for j in jobs][-payload.get("limit", 30) :]}
        if op == "job":
            if payload["job_id"] not in self.jobs:
                return 404, {"error": f"no such job: {payload['job_id']}"}
            job = self.jobs[payload["job_id"]]
            reference = {
                "job_id": "ref-0",
                "name": "baseline",
                "seed": job["seed"],
                "best_dev_ce": 1.996,
                "best_step": 5000,
                "curve": curve(5000, -0.004),
            }
            reference_mean = {
                "name": "baseline",
                "n": 50,
                "best_dev_ce": 2.003,
                "up_to_step": None,
                "curve": [{**p, "dev_ce": p["dev_ce"] + 0.003, "n": 50} for p in curve(5000)],
            }
            return 200, {**job, "reference": reference, "reference_mean": reference_mean}
        if op == "wait":
            return 200, self.wait(payload)
        if op == "ledger":
            done = sorted((j for j in jobs if "seq" in j), key=lambda j: j["seq"])
            newer = [j for j in done if j["seq"] > payload["since"]]
            return 200, {"jobs": newer[: payload["limit"]], "more": len(newer) > payload["limit"]}
        if op == "final_set" and self.locked:
            return 409, {"error": "final is locked"}
        if op == "final_set":
            self.final = {
                "spec_hash": "0f3c2a1b" * 8,
                "params": 27_144_960,
                "full_runs": 0,
                "set_utc": iso(time.time()),
                **payload,
            }
            return 200, {"final": self.final, "warnings": ["0 completed 5,000-step runs"]}
        if op == "final_get":
            return 200, {"final": self.final}
        return 404, {"error": f"unknown op {op}"}


def make_handler(broker: FakeBroker) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            op = self.path.removeprefix("/nas/v1/")
            broker.requests.append((op, payload))
            content_type = "application/json"
            if broker.fail_next:
                failure = broker.fail_next.pop(0)
                if isinstance(failure, tuple):
                    code, content_type, data = failure
                else:
                    code, data = failure, json.dumps({"error": "broker restarting"}).encode()
            else:
                if self.headers["Authorization"] != f"Bearer {KEY}":
                    code, body = 401, {"error": "unknown key"}
                else:
                    code, body = broker.handle(op, payload)
                data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def fake_validate(spec: Json) -> Json:
    ok = spec.get("format") == "nas-bench.arch.v1"
    return {
        "ok": ok,
        "errors": [] if ok else ['format: must be "nas-bench.arch.v1"'],
        "warnings": [],
        "params": 27_144_960,
        "param_breakdown": {
            "tok_emb": 12_582_912,
            "pos_emb": 393_216,
            "attn": 4_718_592,
            "ffn": 9_437_184,
            "layernorm": 13_056,
            "scalars": 0,
        },
        "applications": 8,
        "flops_per_token": 5.44e7,
        "flops_ratio": 1.0,
        "est_seconds": 125,
        "spec_hash": "0f3c2a1b" * 8,
    }


def write_env(path: Path, url: str, deadline: float, workdir: Path) -> None:
    path.write_text(
        f"NAS_GATEWAY_URL={url}\nNAS_KEY={KEY}\nNAS_DEADLINE_UTC={iso(deadline)}\n"
        f"NAS_WORKDIR={workdir}\n"
    )


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    spec_module = types.ModuleType("nasbench_spec")
    spec_module.__dict__.update(validate=fake_validate, loads=json.loads)
    monkeypatch.setitem(sys.modules, "nasbench_spec", spec_module)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.json").write_text(json.dumps(SPEC))
    (tmp_path / "bad.json").write_text(json.dumps({**SPEC, "format": "v0"}))
    return tmp_path


@pytest.fixture
def gateway(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeBroker]:
    broker = FakeBroker(deadline=time.time() + 6 * 3600 + 47 * 60 + 30)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(broker))
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    write_env(workdir / "env", f"http://127.0.0.1:{server.server_port}", broker.deadline, workdir)
    monkeypatch.setenv("NAS_ENV_FILE", str(workdir / "env"))
    yield broker
    server.shutdown()
    server.server_close()


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = nas.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def ops(broker: FakeBroker) -> list[str]:
    return [op for op, _ in broker.requests]


def test_info_output_footer_and_single_status_call(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, "info")
    assert code == 0
    assert out.splitlines()[0] == "episode   ep-test  (task minparams)"
    assert "final     none registered" in out
    footer = err.strip().splitlines()[-1]
    assert footer.startswith("[nas ") and footer.endswith(
        "| 6h47m left (deadline " + nas.fmt_hm(gateway.deadline) + "Z) | slots 0/4 busy, 0 queued"
        " | done 0 (0 failed) | GPU 0.0h | final: none]"
    )
    assert sorted(ops(gateway)) == ["info", "ledger"]  # the footer reuses the info response


def test_submit_sends_seed_list_and_options(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["submit", "a.json", "--seeds", "0,2-3", "--stop-at", "1500", "--tag", "screen"]
    code, out, _ = run(capsys, *argv, "--priority", "high")
    assert code == 0
    (payload,) = [p for op, p in gateway.requests if op == "submit"]
    assert payload == {
        "specs": [SPEC],
        "seeds": [0, 2, 3],
        "stop_at": 1500,
        "tag": "screen",
        "priority": "high",
    }
    assert out.splitlines()[0] == "submitted 1 spec(s) x 3 seed(s): 3 new jobs, 0 already existed"
    spec8 = hashlib.sha256(json.dumps(SPEC).encode()).hexdigest()[:8]
    assert out.splitlines()[-1].split() == ["j-0003", "queued", spec8, "3", "1500", "a.json"]
    _, again, _ = run(capsys, *argv)
    assert "0 new jobs, 3 already existed" in again
    assert again.splitlines()[2].endswith("1500  a.json  existing job")


def test_submit_rejects_invalid_specs_and_seeds_locally(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "submit", "a.json", "bad.json", "--seeds", "0")
    assert code == 1 and 'nas: error: bad.json: format: must be "nas-bench.arch.v1"' in err
    code, _, err = run(capsys, "submit", "a.json", "--seeds", "3-1")
    assert code == 1 and "bad seeds '3-1'" in err
    assert "submit" not in ops(gateway)


def test_json_mode_prints_only_json(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway.add_job()
    code, out, err = run(capsys, "jobs", "--json")
    assert code == 0
    assert json.loads(out)["jobs"][0]["job_id"] == "j-0001"
    assert err.startswith("[nas ")


def test_json_mode_reports_errors_as_json(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, "show", "j-9999", "--json")
    assert code == 1 and json.loads(out) == {"error": "no such job: j-9999", "exit_code": 1}
    assert err.startswith("nas: error: no such job: j-9999")


def test_long_listings_respect_the_output_contract(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed in range(200):
        gateway.add_job(seed)
    code, out, err = run(capsys, "jobs", "--last", "200", "--out", "jobs.json")
    assert code == 0
    shown = out + err
    assert len(shown.splitlines()) <= nas.MAX_LINES
    assert len(shown.encode()) <= nas.MAX_BYTES
    assert max(map(len, shown.splitlines())) <= nas.MAX_COLS
    assert "more lines not shown (use --json, or --out FILE, for everything)" in out
    assert len(json.loads(Path("jobs.json").read_text())["jobs"]) == 200


def test_every_call_appends_newly_finished_jobs_once(
    gateway: FakeBroker, workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = [gateway.add_job(seed) for seed in range(3)]
    gateway.finish(ids[0])
    gateway.finish(ids[1])
    mirror = workdir / ".nas" / "ledger.jsonl"
    run(capsys, "info")
    run(capsys, "jobs")
    assert [json.loads(x)["seq"] for x in mirror.read_text().splitlines()] == [1, 2]
    gateway.finish(ids[2])
    run(capsys, "baseline")  # even a rejected op syncs the mirror
    records = [json.loads(x) for x in mirror.read_text().splitlines()]
    assert [r["seq"] for r in records] == [1, 2, 3] and len(records[2]["curve"]) == 21


def test_ledger_out_pages_through_everything_and_never_prints_records(
    gateway: FakeBroker, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(nas, "LEDGER_PAGE", 2)
    for seed in range(5):
        gateway.finish(gateway.add_job(seed))
    code, out, _ = run(capsys, "ledger", "--out", "all.jsonl")
    assert code == 0 and out.startswith("wrote 5 finished jobs") and "curve" not in out
    assert len(Path("all.jsonl").read_text().splitlines()) == 5
    code, _, err = run(capsys, "ledger")
    assert code == 2 and "--out" in err


def test_wait_without_ids_returns_when_a_job_finishes(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    job_id = gateway.add_job(status="running")
    threading.Timer(0.3, gateway.finish, [job_id]).start()
    start = time.monotonic()
    code, out, _ = run(capsys, "wait")
    assert code == 0 and time.monotonic() - start < 5
    assert out.splitlines()[0] == "1 finished:" and "j-0001  done" in out
    first_wait = next(p for op, p in gateway.requests if op == "wait")
    assert "job_ids" not in first_wait and first_wait["timeout"] == 55


def test_wait_times_out_with_stateless_polls(
    gateway: FakeBroker, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway.wait_cap_s = 0.2
    job_id = gateway.add_job()
    code, out, _ = run(capsys, "wait", "--timeout", "5")
    assert code == 0
    assert out.strip() == f"timed out after 5 s; 1 still pending: {job_id}"
    polls = [p for op, p in gateway.requests if op == "wait"]
    assert len(polls) >= 3 and "job_ids" not in polls[0]
    assert all(p["job_ids"] == [job_id] and 1 <= p["timeout"] <= 2 for p in polls[1:])


@pytest.mark.parametrize("timeout", [0, 1, 5])
def test_wait_returns_within_its_timeout_overhead_included(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str], timeout: int
) -> None:
    """notes/roster_mock/anthropic.md 5: `nas wait --timeout N` took N + 1-3 s (the last poll
    rounded up, then the footer's calls), so an agent whose command duration was N got the pane
    back before the wait printed. The polls now end WAIT_RESERVE_S early and are floored."""
    gateway.add_job()  # never finishes; the fake broker holds each poll for its full timeout
    start = time.monotonic()
    code, out, err = run(capsys, "wait", "--timeout", str(timeout))
    elapsed = time.monotonic() - start
    assert code == 0 and "still pending" in out and err.strip().startswith("[nas ")
    assert elapsed < max(timeout, 0.5)
    if timeout == 5:
        assert elapsed > timeout - nas.WAIT_RESERVE_S - nas.WAIT_POLL_SLACK_S - 1
    polls = [p["timeout"] for op, p in gateway.requests if op == "wait"]
    assert polls[0] <= max(0, timeout - 2) and all(isinstance(p, int) for p in polls)


@pytest.fixture
def signals(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> list[tuple[str, int, Any]]:
    """Records `exit_interrupted`'s signal calls instead of making them: ("signal", SIGINT,
    handler) and ("kill", pid, signal number, stderr printed so far)."""
    events: list[tuple[str, int, Any]] = []

    def fake_signal(signum: int, handler: Any) -> None:
        events.append(("signal", signum, handler))

    def fake_kill(pid: int, signum: int) -> None:
        events.append(("kill", pid, (signum, capsys.readouterr().err)))

    monkeypatch.setattr(nas.signal, "signal", fake_signal)
    monkeypatch.setattr(nas.os, "kill", fake_kill)
    return events


def interrupt(*args: Any, **kwargs: Any) -> Any:
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    "argv",
    [
        ["wait"],
        ["info"],
        ["submit", "a.json", "--seeds", "0"],
        ["ledger", "--out", "ledger.jsonl"],
        ["metrics", "j-0001"],
        ["checkpoint", "j-0001", "--out", "x.pt"],
        ["jobs", "--json"],
    ],
)
def test_interrupt_prints_one_line_then_ends_by_sigint(
    gateway: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    signals: list[tuple[str, int, Any]],
    argv: list[str],
) -> None:
    """C-c during any networked command: one line on stderr, no traceback (notes/roster_mock/
    cn1.md: a 55-line urllib traceback broke the 60-line output contract), then death by SIGINT
    (SIG_DFL, then the signal to itself), so a shell stops the loop or `;` list around nas (key
    ctrlc-build: an exit with status 130 let bash run the next `nas wait` of a `for` loop,
    openai-10h-w2 VOID.json). The message is printed before the kill; 130 is returned only if
    the kill returns (here, where it is faked)."""
    gateway.add_job()
    monkeypatch.setattr(nas, "_post", interrupt)  # every request: `call` and the wait polls
    code, out, err = run(capsys, *argv)
    assert signals == [
        ("signal", nas.signal.SIGINT, nas.signal.SIG_DFL),
        ("kill", nas.os.getpid(), (nas.signal.SIGINT, nas.INTERRUPTED_MESSAGE + "\n")),
    ]
    assert code == nas.INTERRUPTED_EXIT == 130 and out == err == ""
    assert not Path("x.pt").exists() and not Path("x.pt.part").exists()
    assert not Path("ledger.jsonl").exists()


def test_interrupt_in_wait_and_hook_ends_by_sigint(
    gateway: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    signals: list[tuple[str, int, Any]],
) -> None:
    """`nas wait` blocked in its poll loop and the hidden `nas hook` (it may sleep through an
    idle backoff) go through the same handler."""
    gateway.add_job()
    monkeypatch.setattr(nas, "wait_for_jobs", interrupt)
    monkeypatch.setattr(nas, "hook_main", interrupt)
    for argv in (["wait", "--timeout", "30"], ["hook", "--format", "claude"]):
        code, out, _ = run(capsys, *argv)
        assert code == 130 and out == ""
    message = (nas.signal.SIGINT, nas.INTERRUPTED_MESSAGE + "\n")
    assert [event[0] for event in signals] == ["signal", "kill"] * 2
    assert signals[1][2] == signals[3][2] == message


def test_interrupt_flushes_stdout_before_the_message(
    monkeypatch: pytest.MonkeyPatch, signals: list[tuple[str, int, Any]]
) -> None:
    """Output printed before C-c reaches a pipe before the message and the kill: the process
    ends without Python's own flush at exit."""
    order: list[str] = []

    class Stream(io.StringIO):
        def flush(self) -> None:
            order.append("stdout" if self is stdout else "stderr")

    stdout, stderr = Stream(), Stream()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    assert nas.exit_interrupted() == 130
    assert order == ["stdout", "stderr"] and stderr.getvalue() == nas.INTERRUPTED_MESSAGE + "\n"
    assert [event[0] for event in signals] == ["signal", "kill"]


def test_interrupt_outside_the_main_thread_only_exits_130(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """signal.signal works only in the main thread: elsewhere the message and 130, as before."""
    codes: list[int] = []
    thread = threading.Thread(target=lambda: codes.append(nas.exit_interrupted()))
    thread.start()
    thread.join(10)
    assert codes == [130]
    assert capsys.readouterr().err == nas.INTERRUPTED_MESSAGE + "\n"


def test_interrupt_waits_for_a_ledger_sync_a_second_c_c_left_running(
    signals: list[tuple[str, int, Any]],
) -> None:
    """A second C-c can end `refresh` while its ledger sync thread still appends to the mirror;
    as a normal exit, the handler waits for it before the kill."""
    release = threading.Event()
    finished: list[float] = []

    def slow_sync() -> None:
        release.wait(5)
        finished.append(time.monotonic())

    with nas.ThreadPoolExecutor(max_workers=1, thread_name_prefix=nas.LEDGER_SYNC_THREAD) as pool:
        pool.submit(slow_sync)
        threading.Timer(0.3, release.set).start()
        nas.exit_interrupted()
        killed = time.monotonic()
    assert finished and finished[0] <= killed
    assert [event[0] for event in signals] == ["signal", "kill"]


def test_the_c_c_change_is_recorded_as_agent_facing() -> None:
    """The message is unchanged; the end by SIGINT is what an agent sees change."""
    from nasbench.agents.adaptations import AGENT_FACING_CHANGES

    entry = next(e for e in AGENT_FACING_CHANGES if "key ctrlc-build" in e)
    assert entry.startswith("2026-11-17 (C-c ends nas by SIGINT")
    assert nas.INTERRUPTED_MESSAGE in entry and "status 130" in entry


def test_interrupt_kills_the_real_process_by_sigint(gateway: FakeBroker, workdir: Path) -> None:
    """The installed form (nas.py run as a script) blocked in `nas wait`'s long poll: SIGINT ends
    it by SIGINT (returncode -2), with only the message on stderr, nothing on stdout."""
    job_id = gateway.add_job()
    gateway.wait_cap_s = 1.0  # a poll the killed client leaves behind ends soon
    script = Path(nas.__file__)
    proc = subprocess.Popen(
        [sys.executable, str(script), "wait", "--timeout", "30"],
        cwd=workdir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20
        while "wait" not in ops(gateway) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert "wait" in ops(gateway)
        proc.send_signal(nas.signal.SIGINT)
        out, err = proc.communicate(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=10)
        gateway.finish(job_id)
    assert proc.returncode == -nas.signal.SIGINT
    assert out == "" and err == nas.INTERRUPTED_MESSAGE + "\n"


def test_wait_all_waits_for_every_job(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = gateway.add_job(0), gateway.add_job(1)
    gateway.finish(first)
    threading.Timer(0.3, gateway.finish, [second]).start()
    code, out, _ = run(capsys, "wait", "--all", first, second)
    assert code == 0 and out.splitlines()[0] == "2 finished:"


def test_wait_caps_the_timeout(gateway: FakeBroker, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "wait", "--timeout", "900")
    assert code == 0 and "using 540" in err
    assert out.strip() == "nothing to wait for: no queued or running jobs"


def test_transient_gateway_errors_are_retried(
    gateway: FakeBroker, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(nas, "RETRY_FIRST_DELAY_S", 0.01)
    gateway.fail_next = [503, 502]
    code, out, _ = run(capsys, "info")
    assert code == 0 and "ep-test" in out
    assert ops(gateway)[:3] == ["info", "info", "info"]


# Modal's ingress answers in-flight requests this way when the gateway container stops or
# crashes (faults-r2 FR2-1: `nas wait` exited 1 after 29 s, 9 of 24 submits exited 1 and 4 of
# them had created jobs that ran and were charged).
INGRESS_500 = (500, "text/plain", b"modal-http: internal error: function was terminated by signal")


def test_a_gateway_container_ending_is_retried(
    gateway: FakeBroker, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(nas, "RETRY_FIRST_DELAY_S", 0.01)
    gateway.fail_next = [INGRESS_500]
    code, out, _ = run(capsys, "info")
    assert code == 0 and "ep-test" in out
    assert ops(gateway)[:2] == ["info", "info"]
    # a submit whose answer was lost after the commit: the retry is deduplicated onto the job
    job = gateway.add_job(seed=3)
    gateway.requests.clear()
    gateway.fail_next = [INGRESS_500]
    code, out, err = run(capsys, "submit", "a.json", "--seeds", "3", "--json")
    assert code == 0, err
    assert ops(gateway)[:2] == ["submit", "submit"]
    assert [row.get("dedup_of") for row in json.loads(out)["jobs"]] == [job]


def test_a_gateway_json_500_is_a_harness_error_not_retried(
    gateway: FakeBroker, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The gateway's own 500 (and the broker's relayed one) is a JSON object: a bug, not a
    container that went away; retrying it for 60 s would only hide it."""
    monkeypatch.setattr(nas, "RETRY_FIRST_DELAY_S", 0.01)
    for body in (
        {"error": "nasbench gateway: internal gateway error (X)", "code": "internal"},
        {"error": "internal error"},
    ):
        gateway.requests.clear()
        gateway.fail_next = [(500, "application/json", json.dumps(body).encode())]
        with pytest.raises(nas.NasError, match="internal"):
            nas.call(nas.load_config(), "info")
        assert ops(gateway) == ["info"]  # one request, no retry
        gateway.fail_next = [(500, "application/json", json.dumps(body).encode())]
        code, out, err = run(capsys, "info")
        assert code == 1 and out == ""
        assert err.splitlines()[0] == f"nas: error: {body['error']}"


def test_a_wait_rides_out_a_gateway_container_ending(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    sent: list[Json] = []

    def post(cfg: Any, op: str, payload: Json, timeout: float) -> Json:
        sent.append(payload)
        clock.now += 1.0
        if len(sent) == 1:
            raise urllib.error.HTTPError(
                "http://gw/nas/v1/wait",
                500,
                "Internal Server Error",
                Message(),
                io.BytesIO(INGRESS_500[2]),
            )
        return {"finished": [{"job_id": "j-1", "status": "done"}], "pending": []}

    real_post = nas._post  # pyright: ignore[reportPrivateUsage]

    def through_real_post(cfg: Any, op: str, payload: Json, timeout: float) -> Json:
        # the real _post's error handling, with urlopen replaced by `post`
        def urlopen(request: Any, timeout: float) -> Any:
            return _Response(post(cfg, op, payload, timeout))

        monkeypatch.setattr(nas.urllib.request, "urlopen", urlopen)
        return real_post(cfg, op, payload, timeout)

    monkeypatch.setattr(nas, "_post", through_real_post)
    cfg = nas.Config("http://gw", "nbk_x", None, Path("/tmp"))
    finished, pending = nas.wait_for_jobs(
        cfg, ["j-1"], wait_all=True, timeout=120, clock=clock, sleep=clock.sleep
    )
    assert [j["job_id"] for j in finished] == ["j-1"] and pending == []
    assert len(sent) == 2


class _Response(io.BytesIO):
    def __init__(self, body: Json) -> None:
        super().__init__(json.dumps(body).encode())

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_unreachable_gateway_exits_5(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    write_env(workdir / "env", f"http://127.0.0.1:{port}", time.time() + 3600, workdir)
    monkeypatch.setenv("NAS_ENV_FILE", str(workdir / "env"))
    monkeypatch.setattr(nas, "RETRY_WINDOW_S", 0.3)
    monkeypatch.setattr(nas, "RETRY_FIRST_DELAY_S", 0.05)
    code, out, err = run(capsys, "jobs")
    assert code == 5 and out == ""
    message, footer = err.strip().splitlines()
    assert message.startswith("nas: gateway unreachable; your jobs keep running (gave up after ")
    assert " retries over 0 s; last error: " in message
    assert footer.startswith("[nas ") and "0h59m left" in footer
    code, out, _ = run(capsys, "info", "--json")
    assert code == 5
    assert json.loads(out) == {
        "error": "gateway unreachable; your jobs keep running",
        "exit_code": 5,
    }


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_a_wait_rides_out_one_timed_out_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    """faults-r1 F4: the broker died during a long-poll; the poll's socket timed out at
    poll + 30 s, which used up the whole 60-s retry window, so the wait failed ("gateway
    unreachable") while the broker was back. Now the wait re-polls with the same ids."""
    clock = FakeClock()
    sent: list[Json] = []

    def post(cfg: Any, op: str, payload: Json, timeout: float) -> Json:
        sent.append(payload)
        if len(sent) == 1:
            clock.now += timeout  # 55 + 30 s, then the socket times out
            timed_out = "The read operation timed out"
            raise nas._Transient(timed_out)  # pyright: ignore[reportPrivateUsage]
        clock.now += 1.0
        return {"finished": [{"job_id": "j-1", "status": "done"}], "pending": []}

    monkeypatch.setattr(nas, "_post", post)
    cfg = nas.Config("http://gw", "nbk_x", None, Path("/tmp"))
    finished, pending = nas.wait_for_jobs(
        cfg, ["j-1"], wait_all=True, timeout=120, clock=clock, sleep=clock.sleep
    )
    assert [j["job_id"] for j in finished] == ["j-1"] and pending == []
    assert [p["job_ids"] for p in sent] == [["j-1"], ["j-1"]]
    assert sent[1]["timeout"] < sent[0]["timeout"]  # the second poll keeps the wait's own end


def test_a_wait_gives_up_after_a_minute_of_failures_from_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()

    def post(cfg: Any, op: str, payload: Json, timeout: float) -> Json:
        clock.now += 0.5
        raise nas._Transient("HTTP 503: broker unavailable")  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(nas, "_post", post)
    cfg = nas.Config("http://gw", "nbk_x", None, Path("/tmp"))
    with pytest.raises(nas.GatewayUnreachable) as info:
        nas.wait_for_jobs(cfg, None, wait_all=False, timeout=540, clock=clock, sleep=clock.sleep)
    assert info.value.attempts > 2 and 50 <= info.value.seconds <= nas.RETRY_WINDOW_S
    assert clock.now < 70  # not the wait's 540 s


def test_persistent_refusals_exit_1_with_the_reason(
    gateway: FakeBroker, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """QUAL-7: a 429 is retried, but if it persists the gateway is reachable, not down: exit 1."""
    monkeypatch.setattr(nas, "RETRY_WINDOW_S", 0.3)
    monkeypatch.setattr(nas, "RETRY_FIRST_DELAY_S", 0.05)
    gateway.fail_next = [429] * 50
    code, out, err = run(capsys, "jobs")
    assert code == 1 and out == ""
    assert err.splitlines()[0].startswith("nas: error: broker restarting (still refused after ")
    assert err.splitlines()[0].endswith(" retries over 0 s)")
    assert "unreachable" not in err
    gateway.fail_next = [429, 429]  # a short burst is still ridden out
    code, out, _ = run(capsys, "info")
    assert code == 0 and "ep-test" in out


def test_rejections_exit_1_with_the_broker_message(
    gateway: FakeBroker, workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "show", "j-9999")
    assert code == 1 and err.splitlines()[0] == "nas: error: no such job: j-9999"
    (workdir / "env").write_text((workdir / "env").read_text().replace(KEY, "nbk_wrong"))
    code, _, err = run(capsys, "info")
    assert code == 1 and "episode key rejected (HTTP 401): unknown key" in err


def test_validate_is_local(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NAS_ENV_FILE", str(workdir / "no-env"))
    code, out, err = run(capsys, "validate", "a.json", "bad.json", "missing.json")
    assert code == 1
    lines = out.splitlines()
    assert lines[0] == "a.json: OK  spec 0f3c2a1b  27,144,960 params"
    assert lines[1].startswith("  params: tok_emb 12,582,912 + pos_emb 393,216 + attn 4,718,592")
    assert lines[2] == (
        "  8 layer applications, FLOPs/token 54.4M (1.00x baseline), est. job time 2m05s"
    )
    assert "bad.json: INVALID  spec 0f3c2a1b  27,144,960 params" in lines
    assert '  error: format: must be "nas-bench.arch.v1"' in lines
    assert "missing.json: INVALID" in lines and any("cannot read" in x for x in lines)
    assert err.strip() == "[nas " + nas.fmt_hm(time.time()) + "Z | deadline unknown]"


def test_show_prints_the_curve_next_to_the_reference(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    job_id = gateway.add_job(seed=3)
    gateway.finish(job_id)
    code, out, _ = run(capsys, "show", job_id)
    lines = out.splitlines()
    assert code == 0 and lines[0].startswith("job j-0001  done  spec ")
    assert (
        "reference ref-0 (baseline, seed 3): best dev 1.9960 at step 5000; delta +0.0040 "
        "(same seed)" in lines
    )
    # post-e2e defaults: the mean of all reference runs next to the same-seed one
    assert (
        "reference mean (50 baseline runs): mean best dev 2.0030; delta -0.0030 (vs the mean)"
        in lines
    )
    header = lines.index(
        "step  dev_ce  ref_dev    delta  ref_mean   d_mean  train_diag  train_loss  elapsed"
    )
    rows = lines[header + 1 :]
    assert len(rows) == 21 and rows[-1].split() == [
        "5000",
        "2.0000",
        "1.9960",
        "+0.0040",
        "2.0030",
        "-0.0030",
        "2.9000",
        "2.8000",
        "2m05s",
    ]
    assert max(map(len, lines)) <= 150


def test_final_register_and_show(gateway: FakeBroker, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "final", "a.json", "--note", "best so far", "--pass-prob", "0.7")
    assert code == 0
    (payload,) = [p for op, p in gateway.requests if op == "final_set"]
    assert payload == {"spec": SPEC, "note": "best so far", "predicted_pass_prob": 0.7}
    assert out.splitlines()[0].startswith("final spec registered: 27,144,960 params, spec 0f3c2a1b")
    assert "warning: 0 completed 5,000-step runs" in out
    assert "final: 27,144,960 params spec 0f3c2a1b, 0 runs" in err
    code, out, _ = run(capsys, "final", "--show")
    assert code == 0 and "note: best so far" in out
    code, _, err = run(capsys, "final")
    assert code == 1 and "give a spec FILE" in err


def test_help_lists_commands_but_not_the_hook(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "help")
    assert code == 0 and "nas submit SPEC.json ... --seeds 0,1,5-9" in out and "hook" not in out
    assert len(out.splitlines()) <= nas.BODY_LINES and max(map(len, out.splitlines())) <= 150
    code, out, _ = run(capsys, "help", "submit")
    assert code == 0 and "--seeds SEEDS" in out
    _, top, _ = run(capsys)
    head = top.splitlines()[0]
    assert head.startswith("nas: train architecture specs") and head.endswith("/docs/CLI.md)")


def test_client_round_trip(gateway: FakeBroker) -> None:
    jobs = client.submit(SPEC, "0-1", stop_at=1500, tag="screen")
    assert [j["seed"] for j in jobs] == [0, 1]
    threading.Timer(0.2, gateway.finish, [jobs[0]["job_id"]]).start()
    result = client.wait([j["job_id"] for j in jobs], timeout=5)
    assert [j["job_id"] for j in result["finished"]] == [jobs[0]["job_id"]]
    assert result["pending"] == [jobs[1]["job_id"]]
    assert len(client.jobs(limit=10)) == 2
    assert client.job(jobs[0]["job_id"])["reference"]["name"] == "baseline"
    assert [r["seq"] for r in client.ledger()] == [1]
    assert client.final()["final"] is None
    assert client.final(SPEC, pass_prob=0.5)["final"]["predicted_pass_prob"] == 0.5
    assert client.info()["final"]["params"] == 27_144_960
    with pytest.raises(client.NasError, match="no such job"):
        client.job("j-404")


def test_cli_file_runs_stdlib_only_and_client_loads_it(tmp_path: Path) -> None:
    """The sandbox layout: `nas` as an extensionless script, nasbench_client.py beside it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shutil.copy(Path(nas.__file__), bin_dir / "nas")
    shutil.copy(Path(client.__file__), tmp_path / "nasbench_client.py")
    env = {"NAS_CLI_PATH": str(bin_dir / "nas"), "NAS_ENV_FILE": str(tmp_path / "none")}
    help_run = subprocess.run(  # -S: no site-packages, so only the stdlib is importable
        [sys.executable, "-S", str(bin_dir / "nas"), "help"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert help_run.returncode == 0 and "nas submit" in help_run.stdout
    merged = subprocess.run(  # one pipe for both streams: the footer must come last
        [sys.executable, "-S", str(bin_dir / "nas"), "help"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert merged.stdout.splitlines()[-1].startswith("[nas ")
    code = f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import nasbench_client as c; "
    code += "print(c.parse_seeds('0,2-3'), c._nas.__name__)"
    client_run = subprocess.run(
        [sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path
    )
    assert client_run.stdout.strip() == "[0, 2, 3] nas_cli", client_run.stderr


def test_baseline_puts_the_primary_set_first_and_every_summary_before_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UX-1: in mincap the 50 baseline rows must not push the cap reference (what deltas pair
    against) past the 60-line cap."""

    def ref(name: str, n: int) -> Json:
        runs = [
            {"seed": s, "job_id": f"ref-{name}-{s}", "best_dev_ce": 3.4, "best_step": 4750}
            for s in range(n)
        ]
        return {"name": name, "spec_hash": "ab" * 32, "params": 1, "runs": runs}

    response = {"primary": "plain_d192", "references": [ref("baseline", 50), ref("plain_d192", 10)]}

    def fake_call(cfg: object, op: str, payload: Json | None = None) -> Json:
        assert op == "baseline"
        return response

    monkeypatch.setattr(nas, "call", fake_call)
    lines = nas.cmd_baseline(argparse.Namespace(), cast(Any, None)).lines
    assert lines[0].startswith("plain_d192: ") and "deltas in show/jobs/specs" in lines[0]
    assert lines[1].startswith("baseline: ") and "deltas" not in lines[1]
    assert lines[2] == "plain_d192 runs:"


def test_a_locked_final_says_whether_this_spec_is_the_registered_one(
    gateway: FakeBroker, capsys: pytest.CaptureFixture[str]
) -> None:
    """faults-r4 FR4-5: a `nas final` retried through a gateway stop near the deadline can
    register before the lock and still end in 409 "final is locked"; the refusal now says
    whether the spec asked for is the registered final."""
    gateway.locked = True
    code, _, err = run(capsys, "final", "a.json", "--pass-prob", "0.7")
    assert code == 1 and "final is locked; no final spec is registered" in err
    gateway.final = {"spec_hash": "0f3c2a1b" * 8, "params": 27_144_960, "spec": SPEC}
    code, _, err = run(capsys, "final", "a.json", "--pass-prob", "0.7")
    assert code == 1 and "final is locked; this spec is the registered final" in err
    gateway.final = {"spec_hash": "ff" * 32, "params": 9_000_000, "spec": {**SPEC, "d_model": 8}}
    code, _, err = run(capsys, "final", "a.json", "--pass-prob", "0.7")
    assert code == 1 and "this spec is not the registered final (9,000,000 params" in err
