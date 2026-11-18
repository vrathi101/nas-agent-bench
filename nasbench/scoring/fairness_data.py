"""What the fairness checker reads for a batch, and how it is collected (nasbench.scoring.fairness).

A batch directory `runs/<batch>/` keeps, per trial, the Harbor trial (`trials/<trial>/`, with the
host's own records in `host/` since security-r7 SEC-R7-1 (`agent/nas` before), the egress proxy's
`egress/access.jsonl` and run_matrix's `egress/events.jsonl`), `results.jsonl` and run_matrix's
batch-wide `clock.jsonl` and `host_stalls.jsonl`. The checker also needs each episode's broker
export and gateway log, which live on Modal; `collect` copies them into
`runs/<batch>/episodes/<trial>.export.json` and `<trial>.gateway.jsonl` (run_matrix does this at
the end of every batch), and the egress files next to them (`<trial>.egress_events.jsonl`,
`<trial>.egress_access.jsonl`), so the stored check and the void rule can be recomputed offline
from that one directory. `load_batch` reads them from there, or from extra data directories with
the same file names (the analysis copies of earlier batches, e.g. `scratch/*/data`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from nasbench.agents.hostlogs import (
    HOST_DIR,
    host_nas_dir,
    manifest_problems,
    trajectory_path,
    unexpected_agent_files,
)
from nasbench.roster import roster
from nasbench.scoring.fairness import (
    EPISODES_DIR,
    EpisodeInputs,
    Thresholds,
    check_batch,
    manifest_block,
    write_check,
)
from nasbench.scoring.void import HOST_STALLS_FILE

ExportFn = Callable[[str], dict[str, Any]]  # episode id -> broker export
LogFn = Callable[[str], bytes | None]  # episode id -> the gateway log (None: none written)
CLAUDE_COMPACT = re.compile(r'"subtype"\s*:\s*"compact_boundary"')
CODEX_COMPACT = re.compile(r'"type"\s*:\s*"compacted"')
DEVSERVER_LOGS = "/tmp/nasbench-gateway-logs"  # nasbench.gateway.devserver's default --log-dir
GEMINI_COMPACT = re.compile(
    r'"type"\s*:\s*"(?:chat_compression|chat_compressed|compression)"', re.I
)


# The checker reads at most this much of a trial's hook log (agent-written; security-r8 SEC-R8-1:
# the host keeps at most 16 MiB of it since round 8, older trials could hold more).
HOOK_LOG_READ_MAX_BYTES = 16 * 1024 * 1024


def jsonl(path: Path, max_bytes: int | None = None) -> list[dict[str, Any]]:
    """The JSON objects of a JSONL file (unreadable lines skipped; [] if the file is absent);
    with `max_bytes`, only that much of the file is read (a cut last line is skipped)."""
    if not path.exists():
        return []
    if max_bytes is None:
        text = path.read_text(errors="replace")
    else:
        with path.open("rb") as handle:
            text = handle.read(max_bytes).decode(errors="replace")
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def results_by_trial(batch_dir: Path) -> dict[str, dict[str, Any]]:
    """The last results.jsonl record of each trial."""
    return {str(r["trial"]): r for r in jsonl(batch_dir / "results.jsonl") if r.get("trial")}


def episode_of(trial_dir: Path) -> tuple[str | None, list[dict[str, Any]]]:
    """The episode id and the host's episode log (`host/nas/episode.jsonl`; `agent/nas/` for
    batches from before security-r7 SEC-R7-1)."""
    log = jsonl(host_nas_dir(trial_dir) / "episode.jsonl")
    episode = next((str(r["episode_id"]) for r in log if r.get("episode_id")), None)
    return episode, log


def find_file(name: str, dirs: Sequence[Path]) -> Path | None:
    return next((d / name for d in dirs if (d / name).exists()), None)


def cell_slug(cell: dict[str, Any]) -> str:
    """`nasbench.agents.batch.Cell.slug` of a cell given as a dict."""
    model = str(cell.get("model")).replace("/", "-").replace(".", "_")
    return f"{cell.get('agent')}__{cell.get('route')}__{model}__{cell.get('effort')}"


def compact_trigger(manifest: dict[str, Any], cell: dict[str, Any]) -> int | None:
    """Where the cell's agent compacts its context, in prompt tokens (None: the CLI's own
    default, not a number the harness sets)."""
    context = manifest.get("context_policy") or {}
    by_cell = context.get("compact_at") or {}
    if isinstance(found := by_cell.get(cell_slug(cell)), int):
        return found
    trigger = (context.get("triggers") or {}).get(str(cell.get("agent")))
    if not isinstance(trigger, int):
        return None
    if cell.get("agent") == "terminus-2":  # older manifests: the window rule from the roster
        entry = roster().find(str(cell.get("model")))
        if entry is not None and entry.context:
            return entry.compact_at(trigger)
    return trigger


def roster_cap_scope(cell: dict[str, Any]) -> str | None:
    """The roster's `cap_scope` of the cell's model (manifests before 2026-11-15 lack it)."""
    entry = roster().find(str(cell.get("model")))
    return entry.cap_scope if entry is not None else None


def cell_fact(manifest: dict[str, Any], cell: dict[str, Any], name: str) -> Any:
    """One fact of the cell's harness block in the manifest (`harness.cells[<slug>][name]`;
    None if absent, e.g. an older manifest)."""
    cells = (manifest.get("harness") or {}).get("cells") or {}
    facts = cells.get(cell_slug(cell)) if isinstance(cells, dict) else None
    return facts.get(name) if isinstance(facts, dict) else None


def native_compactions(agent: str, agent_dir: Path) -> int | None:
    """Compactions a vendor CLI recorded in its own session files (None: none readable)."""
    if agent == "claude-code":
        files, pattern = sorted((agent_dir / "sessions").rglob("*.jsonl")), CLAUDE_COMPACT
    elif agent == "codex":
        files, pattern = sorted((agent_dir / "sessions").rglob("*.jsonl")), CODEX_COMPACT
    elif agent == "gemini-cli":
        files, pattern = [agent_dir / "gemini-cli.trajectory.jsonl"], GEMINI_COMPACT
    else:
        return None
    files = [f for f in files if f.exists()]
    if not files:
        return None
    return sum(len(pattern.findall(f.read_text(errors="replace"))) for f in files)


def native_compaction_times(agent: str, agent_dir: Path) -> list[float]:
    """Unix times of the compactions a vendor CLI recorded with a timestamp in its session files
    (Claude Code `compact_boundary`, Codex `compacted` lines; soak-r2 SOAK-R2-2)."""
    if agent not in ("claude-code", "codex"):
        return []
    pattern = CLAUDE_COMPACT if agent == "claude-code" else CODEX_COMPACT
    out: list[float] = []
    for path in sorted((agent_dir / "sessions").rglob("*.jsonl")):
        for line in path.read_text(errors="replace").splitlines():
            if not pattern.search(line):
                continue
            try:
                stamp = json.loads(line).get("timestamp")
                out.append(datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp())
            except (ValueError, AttributeError):
                continue
    return sorted(out)


CODEX_WS_FALLBACK = "Falling back from WebSockets to HTTPS transport"


def codex_ws_fallbacks(agent: str, agent_dir: Path) -> int | None:
    """How often Codex's output says it fell back from WebSockets to HTTPS (soak-r4 SOAK-R4-1;
    None: not a Codex trial or no output kept)."""
    path = agent_dir / "codex.txt"
    if agent != "codex" or not path.exists():
        return None
    return path.read_text(errors="replace").count(CODEX_WS_FALLBACK)


def agent_steps(trial_dir: Path) -> list[dict[str, Any]] | None:
    """The trajectory's agent steps: the host's copy (`host/trajectory.json`, security-r7
    SEC-R7-1), else `agent/trajectory.json` (batches from before, native CLIs)."""
    path = trajectory_path(trial_dir)
    if not path.exists():
        return None
    try:
        steps = json.loads(path.read_text()).get("steps") or []
    except (json.JSONDecodeError, AttributeError):
        return None
    return [s for s in steps if isinstance(s, dict) and s.get("source") == "agent"]


def load_episode(
    batch: str,
    trial_dir: Path,
    data_dirs: Sequence[Path],
    manifest: dict[str, Any],
    result: dict[str, Any] | None,
) -> EpisodeInputs | None:
    """One trial's inputs (None if no episode was ever created for it)."""
    episode_id, episode_log = episode_of(trial_dir)
    if episode_id is None and result is not None and result.get("episode_id"):
        episode_id = str(result["episode_id"])
    if episode_id is None:
        return None
    trial = trial_dir.name
    export_path = find_file(f"{trial}.export.json", data_dirs)
    log_path = find_file(f"{trial}.gateway.jsonl", data_dirs)
    export = json.loads(export_path.read_text()) if export_path else None
    if isinstance(export, dict) and "result" in export and "episode" not in export:
        export = export["result"]  # a raw admin envelope
    cell = dict((result or {}).get("cell") or {})
    if not cell and isinstance(export, dict):
        episode = export.get("episode") or {}
        cell = {
            "agent": (episode.get("meta") or {}).get("agent"),
            "route": episode.get("route"),
            "model": episode.get("model"),
            "effort": episode.get("effort"),
        }
    agent_dir = trial_dir / "agent"  # the sandbox's synced logs (Harbor's download)
    nas_dir = host_nas_dir(trial_dir)  # the host's own records
    egress_dir = trial_dir / "egress"
    events_path = egress_dir / "events.jsonl"
    if not events_path.exists():
        events_path = find_file(f"{trial}.egress_events.jsonl", data_dirs) or events_path
    access_path: Path | None = egress_dir / "access.jsonl"
    if not access_path.exists():
        access_path = find_file(f"{trial}.egress_access.jsonl", data_dirs)
    proxy_mode = (manifest.get("egress") or {}).get("mode") == "proxy"
    egress_missing = (
        proxy_mode
        and not egress_dir.exists()
        and access_path is None
        and not (result or {}).get("egress")
    )
    return EpisodeInputs(
        batch=batch,
        trial=trial,
        episode_id=episode_id,
        cell=cell,
        export=export if isinstance(export, dict) else None,
        records=jsonl(log_path) if log_path else None,
        result=result,
        steps=agent_steps(trial_dir),
        terminus_events=jsonl(nas_dir / "terminus.jsonl"),
        hook_log=jsonl(nas_dir / "nas-hook-log.jsonl", HOOK_LOG_READ_MAX_BYTES),
        segments=jsonl(nas_dir / "segments.jsonl"),
        episode_log=episode_log,
        egress_events=jsonl(events_path),
        proxy_requests=jsonl(access_path) if access_path is not None else None,
        egress_summary=_json_object(egress_dir / "summary.json"),
        native_compactions=native_compactions(str(cell.get("agent")), agent_dir),
        native_compaction_times=native_compaction_times(str(cell.get("agent")), agent_dir),
        compact_trigger=compact_trigger(manifest, cell),
        output_cap=cell_fact(manifest, cell, "max_output_tokens"),
        output_cap_scope=cell_fact(manifest, cell, "output_cap_scope") or roster_cap_scope(cell),
        egress_missing=egress_missing,
        ws_fallback_messages=codex_ws_fallbacks(str(cell.get("agent")), agent_dir),
        host_manifest_problems=manifest_problems(trial_dir),
        host_dir=(trial_dir / HOST_DIR).is_dir(),
        unexpected_agent_files=(
            unexpected_agent_files(trial_dir) if cell.get("agent") == "terminus-2" else []
        ),
    )


def _json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


def data_dirs_for(batch_dir: Path, extra: Sequence[Path] = ()) -> list[Path]:
    return [batch_dir / EPISODES_DIR, *extra]


def trial_dirs(batch_dir: Path) -> list[Path]:
    trials = batch_dir / "trials"
    return sorted(p for p in trials.iterdir() if p.is_dir()) if trials.exists() else []


def load_batch(batch_dir: Path, extra_data: Sequence[Path] = ()) -> list[EpisodeInputs]:
    """Every episode of a batch, from its trials and results.jsonl."""
    manifest_path = batch_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    results = results_by_trial(batch_dir)
    dirs = data_dirs_for(batch_dir, extra_data)
    clock = jsonl(batch_dir / "clock.jsonl")  # run_matrix's host clock checks (faults-r6 FR6-5)
    stalls = jsonl(batch_dir / HOST_STALLS_FILE)  # run_matrix's host stall watch (faults-r7 FR7-1)
    out: list[EpisodeInputs] = []
    for trial_dir in trial_dirs(batch_dir):
        inputs = load_episode(
            batch_dir.name, trial_dir, dirs, manifest, results.get(trial_dir.name)
        )
        if inputs is not None:
            inputs.clock_checks = clock
            inputs.host_stalls = stalls
            inputs.all_at_once = bool((manifest.get("config") or {}).get("all_at_once"))
            out.append(inputs)
    return out


def collect(
    batch_dir: Path,
    export_of: ExportFn,
    log_of: LogFn,
    *,
    refresh: bool = False,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Copy each episode's broker export and gateway log into `<batch>/episodes/` (only missing
    ones, unless `refresh`). Returns the trials whose files could not be fetched."""
    out_dir = batch_dir / EPISODES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    results = results_by_trial(batch_dir)
    failed: list[str] = []
    for trial_dir in trial_dirs(batch_dir):
        trial = trial_dir.name
        episode_id, _ = episode_of(trial_dir)
        if episode_id is None:
            episode_id = (results.get(trial) or {}).get("episode_id")
        if not episode_id:
            continue
        export_path = out_dir / f"{trial}.export.json"
        log_path = out_dir / f"{trial}.gateway.jsonl"
        for name, copy in (
            ("events.jsonl", f"{trial}.egress_events.jsonl"),
            ("access.jsonl", f"{trial}.egress_access.jsonl"),
        ):
            source = trial_dir / "egress" / name
            if source.exists() and (refresh or not (out_dir / copy).exists()):
                (out_dir / copy).write_bytes(source.read_bytes())
        try:
            if refresh or not export_path.exists():
                export_path.write_text(json.dumps(export_of(str(episode_id)), default=str))
            if refresh or not log_path.exists():
                data = log_of(str(episode_id))
                if data is None:  # not written (yet): the check flags it, a rerun refetches
                    log(f"[fairness] {trial} ({episode_id}): no gateway log")
                else:
                    log_path.write_bytes(data)
        except Exception as exc:  # one episode's failure must not stop the others
            failed.append(trial)
            log(
                f"[fairness] {trial} ({episode_id}): collecting failed: {type(exc).__name__}: {exc}"
            )
    return failed


def modal_log_reader() -> LogFn:
    """Gateway logs from the deployed app's Volume (`<episode>.jsonl`)."""
    import modal

    from nasbench.modal_support.names import GATEWAY_LOGS_VOLUME

    volume = modal.Volume.from_name(GATEWAY_LOGS_VOLUME)

    def read(episode_id: str) -> bytes | None:
        try:
            return b"".join(volume.read_file(f"{episode_id}.jsonl"))
        except FileNotFoundError:
            return None

    return read


def directory_log_reader(directory: Path) -> LogFn:
    """Gateway logs from a local directory (the devserver's `--log-dir`)."""

    def read(episode_id: str) -> bytes | None:
        path = directory / f"{episode_id}.jsonl"
        return path.read_bytes() if path.exists() else None

    return read


def store_manifest_block(batch_dir: Path, check: dict[str, Any]) -> None:
    """Keep the check's summary in manifest.json (`fairness`; not a frozen field)."""
    path = batch_dir / "manifest.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text())
    manifest["fairness"] = manifest_block(check)
    tmp = path.with_suffix(".fairness.tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    tmp.replace(path)


def check_and_store(
    batch_dir: Path,
    *,
    export_of: ExportFn | None = None,
    log_of: LogFn | None = None,
    extra_data: Sequence[Path] = (),
    thresholds: Thresholds | None = None,
    refresh: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Collect what is missing (when `export_of` and `log_of` are given), check every episode
    of the batch, and store the check with it (FAIRNESS.json, FAIRNESS.md, manifest.json)."""
    if export_of is not None and log_of is not None:
        failed = collect(batch_dir, export_of, log_of, refresh=refresh, log=log)
        if failed:
            log(f"[fairness] could not collect {len(failed)} episodes: {failed}")
    check = check_batch(batch_dir.name, load_batch(batch_dir, extra_data), thresholds)
    write_check(batch_dir, check)
    store_manifest_block(batch_dir, check)
    return check
