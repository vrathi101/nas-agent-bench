"""`nas` end to end against the real broker (FakeExecutor, the task's spec validator) behind the
real gateway app, so the /nas/v1 relay's status codes and in-flight caps are the production ones."""

import hashlib
import io
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from nasbench.broker.core import Broker, BrokerConfig
from nasbench.broker.devserver import synthetic_references
from nasbench.broker.executor import FakeExecutor
from nasbench.broker.files import MemoryJobFiles
from nasbench.broker.keys import KeyRegistry
from nasbench.cli import nas
from nasbench.gateway.app import create_app
from nasbench.gateway.devserver import InProcessBroker, RegistryKeyStore
from nasbench.gateway.logs import JsonlLogSink
from nasbench.task.spec import baseline_spec, validate

SMALL = baseline_spec() | {
    "name": "ffn1024",
    "ffns": {f"F{i}": {"hidden": 1024, "act": "gelu"} for i in range(8)},
}


@pytest.fixture
def episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    registry = KeyRegistry()
    files = MemoryJobFiles()
    broker = Broker(
        validate=validate,
        executor=FakeExecutor(speed=4000.0, cold_start_s=0.0, files=files),
        config=BrokerConfig(capacity=2),
        keys=registry,
        files=files,
    )
    synthetic_references(broker, validate, range(4))
    created = broker.admin_op(
        "create_episode",
        {
            "task": "minparams",
            "wallclock_sec": 3600,
            "slots": 2,
            "model": "test-model",
            "route": "anthropic",
            "effort": "high",
            "idempotency_key": "cli-e2e",
        },
    )
    assert created["ok"], created
    broker.start_scheduler(0.02)
    app = create_app(
        RegistryKeyStore(registry), InProcessBroker(broker), {}, JsonlLogSink(tmp_path / "gw")
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    result = created["result"]
    (tmp_path / "env").write_text(
        f"NAS_GATEWAY_URL=http://127.0.0.1:{port}\nNAS_KEY={result['agent_key']}\n"
        f"NAS_DEADLINE_UTC={result['deadline_utc']}\nNAS_WORKDIR={tmp_path}\n"
    )
    monkeypatch.setenv("NAS_ENV_FILE", str(tmp_path / "env"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "small.json").write_text(json.dumps(SMALL))
    (tmp_path / "baseline.json").write_text(json.dumps(baseline_spec()))
    yield tmp_path
    server.should_exit = True
    thread.join(5)
    broker.stop_scheduler()


def nas_ok(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """Run a command, check exit 0 and the output contract, return stdout."""
    code = nas.main(list(argv))
    out, err = capsys.readouterr()
    assert code == 0, err
    shown = (out + err).splitlines()
    assert len(shown) <= nas.MAX_LINES and max(map(len, shown)) <= nas.MAX_COLS
    assert err.splitlines()[-1].startswith("[nas ") and "status unavailable" not in err
    return out


def test_agent_session_against_the_real_broker(
    episode: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    info = nas_ok(capsys, "info")
    assert "(the final must have params < 27,144,960)" in info
    assert nas_ok(capsys, "validate", "small.json").startswith("small.json: OK  spec ")

    submitted = nas_ok(capsys, "submit", "small.json", "baseline.json", "--seeds", "0-1")
    assert "2 new jobs, 2 already existed" in submitted  # the baseline dedups onto references
    finished = nas_ok(capsys, "wait", "--all", "--timeout", "30")
    assert finished.startswith("2 finished:")
    job_id = finished.splitlines()[2].split()[0]

    shown = nas_ok(capsys, "show", job_id)
    assert "reference ref-" in shown and len(shown.splitlines()) >= 21 + 4
    assert "ffn1024" in nas_ok(capsys, "specs")
    assert nas_ok(capsys, "baseline").startswith("baseline: spec ")
    assert "4 runs" in nas_ok(capsys, "baseline")
    assert nas_ok(capsys, "jobs", "--status", "finished").count("done") == 2

    final = nas_ok(
        capsys, "final", "small.json", "--predicted-delta", "-0.002", "--pass-prob", "0.6"
    )
    assert final.startswith("final spec registered: 23,999,232 params, spec ")
    assert "2 completed 5,000-step runs" in nas_ok(capsys, "final", "--show")
    assert nas_ok(capsys, "ledger", "--out", "all.jsonl").startswith("wrote 2 finished jobs")
    assert nas_ok(capsys, "cancel", "--queued").startswith("cancelled 0 job(s)")

    mirror = [json.loads(x) for x in (episode / ".nas" / "ledger.jsonl").read_text().splitlines()]
    assert sorted(r["job_id"] for r in mirror) == sorted(
        json.loads(x)["job_id"] for x in Path("all.jsonl").read_text().splitlines()
    )

    monkeypatch.setattr("sys.stdin", io.StringIO('{"hook_event_name": "Stop"}'))
    state = ["--state-file", str(episode / "hook.json"), "--log-file", str(episode / "hook.log")]
    assert nas.main(["hook", "--format", "claude", *state]) == 0
    reason = json.loads(capsys.readouterr().out)["reason"]
    assert "Status: 0 running, 0 queued (2 of 2 GPU slots idle); 2 jobs finished, 2 since" in reason
    assert "Final spec: 23,999,232 params, spec " in reason


def test_metrics_and_checkpoints_end_to_end(
    episode: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Upstream alignment: `nas metrics` (short on screen, everything with --out/--json),
    `nas submit --checkpoints` and `nas checkpoint` through the real gateway app."""
    submitted = nas_ok(capsys, "submit", "small.json", "--seeds", "7", "--checkpoints")
    job_id = submitted.splitlines()[2].split()[0]
    nas_ok(capsys, "wait", "--all", "--timeout", "30")
    shown = nas_ok(capsys, "metrics", job_id, "--out", "m.json")
    lines = shown.splitlines()
    assert lines[0].startswith(f"job {job_id}  done  spec ") and "(statistics: final)" in lines[0]
    assert any(line.startswith("checkpoints: best (step") for line in lines)
    assert "step statistics: 500 rows of 10 steps each; shown one per 250 steps" in shown
    assert lines[-1] == "full result written to m.json" and lines[-2].split()[0] == "5000"
    assert len(lines) <= 40
    full = json.loads(Path("m.json").read_text())
    assert len(full["step_stats"]) == 500 and full["source"] == "final"
    assert not any("heldout" in key for key in full)
    assert nas.main(["metrics", job_id, "--every", "1000", "--json"]) == 0
    every = json.loads(capsys.readouterr().out)
    assert [r["step"] for r in every["step_stats"]] == [1000, 2000, 3000, 4000, 5000]

    saved = nas_ok(capsys, "checkpoint", job_id, "--out", "best.pt")
    assert saved.startswith(f"wrote the best checkpoint of {job_id} (step ")
    blob = Path("best.pt").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == full["checkpoints"]["best"]["sha256"]
    assert len(blob) > nas.CHECKPOINT_CHUNK  # downloaded in more than one call
    nas_ok(capsys, "checkpoint", job_id, "--which", "final", "--out", "final.pt")
    assert Path("final.pt").stat().st_size == full["checkpoints"]["final"]["bytes"]
    assert "storage   checkpoints 0.01 GB of 20.00 GB (1 jobs saved)" in nas_ok(capsys, "info")

    plain = nas_ok(capsys, "submit", "small.json", "--seeds", "8").splitlines()[2].split()[0]
    nas_ok(capsys, "wait", "--all", "--timeout", "30")
    code = nas.main(["checkpoint", plain, "--out", "x.pt"])
    err = capsys.readouterr().err
    assert code == 1 and "submit with --checkpoints" in err and not Path("x.pt").exists()
    assert nas.main(["checkpoint", plain]) == 2  # --out is required
    capsys.readouterr()

    from nasbench.cli import client  # nasbench_client in the sandbox

    assert client.metrics(job_id, every=2500)["step_stats"][0]["step"] == 2500
    copy = client.checkpoint(job_id, episode / "again.pt")
    assert copy["sha256"] == full["checkpoints"]["best"]["sha256"]
    kept = client.submit(SMALL, "9", checkpoints=True)
    assert kept[0]["status"] == "queued"


def ffn_spec(hidden: int, name: str) -> dict[str, Any]:
    return baseline_spec() | {
        "name": name,
        "ffns": {f"F{i}": {"hidden": hidden, "act": "gelu"} for i in range(8)},
    }


def test_ranked_final_candidates_end_to_end(
    episode: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ranked finals (2026-11-16) through the real gateway app: `nas final --rank`, `--show`,
    `--clear-rank`, the footer, `nas info`, the continuation message and the client."""
    for hidden, name in ((768, "ffn768"), (512, "ffn512")):
        (episode / f"{name}.json").write_text(json.dumps(ffn_spec(hidden, name)))
    params = {n: f"{validate(ffn_spec(h, n))['params']:,}" for h, n in ((768, "a"), (512, "b"))}
    first = nas_ok(
        capsys, "final", "small.json", "--predicted-delta", "-0.002", "--pass-prob", "0.6"
    )
    assert first.startswith("final spec registered: 23,999,232 params, spec ")
    assert "candidates" not in first  # one final reads as before

    code = nas.main(
        ["final", "small.json", "--rank", "2", "--predicted-delta", "0", "--pass-prob", "0.5"]
    )
    _, err = capsys.readouterr()
    assert code == 1 and "already your rank 1 candidate" in err
    second = nas.main(
        ["final", "ffn768.json", "--rank", "2", "--predicted-delta", "0.004", "--pass-prob", "0.4"]
    )
    out, err = capsys.readouterr()
    assert second == 0 and out.startswith(
        f"final candidate rank 2 registered: {params['a']} params"
    )
    assert (
        "your final candidates: 2 ranked candidates, each tested at one-sided alpha 0.025; the "
        "smallest that passes counts" in out
    )
    assert "  rank 1: 23,999,232 params" in out and f"  rank 2: {params['a']} params" in out
    assert "warning: 2 candidates now: each must pass at one-sided alpha 0.025 (was 0.05)" in out
    assert "| finals: 1) 23,999,232 " in err.splitlines()[-1] and f"2) {params['a']}" in err

    nas_ok(capsys, "final", "ffn512.json", "--rank", "3", "--predicted-delta", "0.009",
           "--pass-prob", "0.2")  # fmt: skip
    info = nas_ok(capsys, "info")
    assert (
        "finals    3 ranked candidates, each tested at one-sided alpha 0.0167; the smallest "
        "that passes counts (each must have params < 27,144,960)" in info
    )
    assert f"  rank 3: {params['b']} params" in info
    shown = nas_ok(capsys, "final", "--show")
    assert shown.startswith("final candidates: 3 ranked candidates")
    assert "  your prediction: delta +0.0090, pass probability 0.2" in shown

    monkeypatch.setattr("sys.stdin", io.StringIO('{"hook_event_name": "Stop"}'))
    state = ["--state-file", str(episode / "hook.json"), "--log-file", str(episode / "hook.log")]
    assert nas.main(["hook", "--format", "claude", *state]) == 0
    reason = json.loads(capsys.readouterr().out)["reason"]
    assert "Final candidates: 3 ranked candidates, each tested at one-sided alpha 0.0167" in reason
    assert "rank 1: 23,999,232 params" in reason and f"rank 3: {params['b']} params" in reason

    cleared = nas_ok(capsys, "final", "--clear-rank", "2")
    assert cleared.startswith("rank 2 cleared\nyour final candidates: 2 ranked candidates")
    again = nas_ok(capsys, "final", "--clear-rank", "2")
    assert again.startswith("nothing cleared") and "rank 2 is not registered" in again
    assert nas.main(["final", "--rank", "2"]) == 1  # a rank goes with a spec file
    assert "--rank goes with a spec FILE" in capsys.readouterr().err
    assert nas.main(["final", "small.json", "--rank", "4"]) == 2  # argparse: 1-3 only
    capsys.readouterr()

    whole = nas_ok(capsys, "final", "small.json")  # no rank: the whole list, prediction kept
    assert whole.startswith("final spec registered: 23,999,232 params")
    assert (
        "warning: registered without --rank: this spec is now your only candidate (rank 3 " in whole
    )
    assert "1 candidate now: each must pass at one-sided alpha 0.05 (was 0.025)" in whole

    from nasbench.cli import client

    got = client.final(ffn_spec(768, "x"), rank=2, predicted_delta=0.0, pass_prob=0.5)
    assert [c["rank"] for c in got["candidates"]] == [1, 2] and got["final"]["rank"] == 2
    assert client.final()["candidates"][0]["predicted_pass_prob"] == 0.6
    assert client.clear_final(2)["cleared"] == 2
    with pytest.raises(client.NasError, match="only final candidate"):
        client.clear_final(1)
