"""Run a batch of nasbench episodes on Harbor: resumable, one command, systemd-friendly.

    uv run python scripts/run_matrix.py my_batch.toml            # run / resume
    uv run python scripts/run_matrix.py my_batch.toml --dry-run  # show the plan

Per batch (`runs/<batch>/`): takes TASK.md's numbers from the frozen protocol (refuses a scored
batch without one, or whose est_seconds coefficients differ from spec.py's; a pilot may give
placeholders in [text]; STAT-6, STAT-2), renders and leak-scans the task (tasks/<task>), checks
that the deployed app runs this checkout's code (and, for mincap, enforces the cap TASK.md states;
--allow-drift overrides), runs the egress acceptance probe through a fresh egress proxy
(`egress_preflight.jsonl`; refuses to start on failure; notes/egress.md), builds the image on
Modal once, writes manifest.json (hashes of
TASK.md, rule, task.toml, Dockerfile, nas CLI and hook template, build context, agents code and
gateway policy; image id; CLI and Harbor versions; each agent's context compaction trigger
under its track's context policy; git commit; the deployed code hashes; the source of TASK.md's
numbers and the protocol's sha256),
then runs every (cell, replicate) unit as a Harbor trial in randomized balanced blocks, at most
`concurrency` at once so episode slots never exceed the D10 cap of 16 GPUs or the deployed GPU
pool less its admin slots (16 since 2026-11-16, 4 before; mock batches: the deployed broker's
mock pool, 16 slots by default). With `egress = "proxy"` (default)
each trial first gets its own egress proxy sandbox (`eg-<trial>`), whose tunnel host is the
agent sandbox's whole allowlist; the proxy is watched during the trial (if it dies, the trial is
stopped and marked interrupted) and its access log is saved to `trials/<trial>/egress/` with a
summary of fronting attempts (also in results.jsonl). When every unit has run, the batch's
fairness and health check collects each episode's broker export and gateway log into
`episodes/` and writes FAIRNESS.json / FAIRNESS.md (summary in the manifest's `fairness`); a
flagged episode counts in report.py only once reviewed or voided (notes/fairness_checker.md,
scripts/fairness_check.py). state.json records each unit;
restarting resumes: finished units are skipped, units the harness interrupted (crash,
SIGTERM) are rerun once with a new trial name, failed ones only with --rerun-failed (decide from
the logs first; DESIGN section 10). Units whose episode is listed in `runs/<batch>/VOID.json`
(infra failures, decided from the logs before scoring; `scripts/void_check.py --write`) are
rerun once as a new attempt `<batch>-u<NNN>-a<k>` of the same unit; its results.jsonl record
names the voided trial (`rerun_of`), and report.py uses the rerun in its place. The frozen fields
of an existing manifest must not change.

A restart after a crash first reaps the trials the crashed run left open (their episodes closed,
sandboxes and proxies terminated; `reap_lost`) before it plans any rerun.

Start a batch as a transient systemd user unit, not with nohup (DESIGN section 8; SIGTERM on
stop closes the running episodes). A user unit does not see the login shell's environment, so
make sure it can find your Modal credentials (e.g. ~/.modal.toml):
    systemd-run --user --unit nasbench-<batch> --property=KillSignal=SIGTERM \\
        --property=TimeoutStopSec=300 --working-directory=<repo> \\
        --property=StandardOutput=append:<repo>/runs/<batch>.log \\
        --property=StandardError=append:<repo>/runs/<batch>.log \\
        /bin/bash -lc 'exec uv run python scripts/run_matrix.py <batch>.toml'
A reaper running in loop mode (scripts/reaper.py --loop) cleans up after a run_matrix that died
without a restart.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import secrets
import signal
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import modal
from harbor.models.trial.result import TrialResult
from harbor.trial.trial import Trial

from nasbench.agents.admin import make_admin
from nasbench.agents.batch import (
    PROTOCOL_PATH,
    AgentText,
    BatchConfig,
    ProtocolTextError,
    resolve_text,
)
from nasbench.agents.heartbeat import heartbeat_dir
from nasbench.agents.hostlogs import set_trial_phase
from nasbench.agents.matrix import (
    SANDBOX_SLACK_S,
    MatrixState,
    Unit,
    append_result,
    build_manifest,
    clock_estimate,
    clock_estimate_problem,
    deployment_problems,
    episode_id_of,
    finish_egress,
    manifest_drift,
    plan_units,
    scrub_provider_keys,
    trial_config,
    trial_episodes,
    watch_egress,
    watch_host_stalls,
)
from nasbench.agents.reaper import (
    REAP_REASON,
    egress_saver,
    open_episode_finder,
    reap_lost_trials,
    report_lines,
    terminator,
)
from nasbench.agents.render import RenderError, Sources, render
from nasbench.modal_support.egress import LIFETIME_SLACK_S, EgressError, EgressProxy
from nasbench.modal_support.egress_probe import failures, run_probe
from nasbench.modal_support.names import APP_NAME, BROKER_CLASS
from nasbench.modal_support.provenance import code_hashes
from nasbench.scoring import timing
from nasbench.scoring.admin import connect
from nasbench.scoring.fairness import summary_lines
from nasbench.scoring.fairness_data import (
    DEVSERVER_LOGS,
    check_and_store,
    directory_log_reader,
    modal_log_reader,
)
from nasbench.scoring.void import load_void, void_path

log = logging.getLogger("run_matrix")
# Before the fairness check collects the gateway logs: the gateway commits its log Volume every
# few seconds, and a call cut at the deadline is priced by a billing look-up of up to ~1 min.
FAIRNESS_SETTLE_S = 120.0


def build_image(env_dir: Path, app_name: str) -> str:
    """Build (or fetch from Modal's cache) the task image; its id is the run's image digest."""
    image = modal.Image.from_dockerfile(env_dir / "Dockerfile", context_dir=env_dir)
    app = modal.App.lookup(app_name, create_if_missing=True)
    with modal.enable_output():
        image.build(app)
    return image.object_id


def deployed_status(admin: str) -> dict[str, object] | None:
    """The deployed broker's admin status (None for a non-Modal admin, e.g. a devserver)."""
    if admin != "modal":
        return None
    envelope = modal.Cls.from_name(APP_NAME, BROKER_CLASS)().admin_op.remote("status", {})
    if not envelope.get("ok"):
        raise SystemExit(f"broker status failed: {envelope}")
    return dict(envelope["result"])


CLOCK_CHECK_S = 600.0
CLOCK_SAMPLES = 3


def clock_samples(admin: str) -> tuple[dict[str, object] | None, dict[str, object]]:
    """The deployed status and the host clock's skew from CLOCK_SAMPLES status calls
    (`matrix.clock_estimate`: the median of the samples with a round trip under 1 s, and the
    bounds all samples give; soak-r3 SOAK-R3-7, soak-r4 SOAK-R4-5)."""
    status: dict[str, object] | None = None
    samples: list[tuple[float, float, object]] = []
    for _ in range(CLOCK_SAMPLES):
        sent = time.time()
        status = deployed_status(admin)
        if status is None:
            return None, clock_estimate([])
        samples.append((sent, time.time(), status))
    return status, clock_estimate(samples)


def start_clock_check(admin: str) -> tuple[dict[str, object] | None, dict[str, object]]:
    """The deployed status and the host clock estimate at the start (`clock_samples`)."""
    return clock_samples(admin)


def pool_at_start(status: dict[str, object] | None, concurrency: int) -> dict[str, object]:
    """The deployed pool when the batch starts and the episodes it runs at once (manifest
    `pool_at_start`; fairness-r9 FR9-1)."""
    status = status or {}
    episodes = status.get("open_episodes")
    return {
        "capacity": status.get("capacity"),
        "admin_slots": status.get("admin_slots"),
        "reserved_slots": status.get("reserved_slots"),
        "mock_capacity": status.get("mock_capacity"),
        "reserved_mock_slots": status.get("reserved_mock_slots"),
        "open_episodes": len(episodes) if isinstance(episodes, list) else None,  # pyright: ignore
        "concurrency": concurrency,
    }


def broker_load(status: dict[str, object]) -> dict[str, object]:
    """The broker's load in one status: open episodes and jobs in flight / queued (all apps)."""
    episodes = status.get("open_episodes")
    return {
        "open_episodes": len(episodes) if isinstance(episodes, list) else None,  # pyright: ignore
        "busy": status.get("busy"),
        "queued": status.get("queued"),
    }


async def watch_clock(admin: str, batch_dir: Path, interval_s: float = CLOCK_CHECK_S) -> None:
    """Re-check the host clock against the broker's every `interval_s` while trials run
    (fairness-r2 FR2-6): a drift past MAX_CLOCK_SKEW_S is logged and recorded in
    `<batch>/clock.jsonl` (the checker's `host_clock` flag and the void rule's early close show
    its effect on each episode). A failed check is logged, never fatal."""
    if admin != "modal":
        return
    while True:
        await asyncio.sleep(interval_s)
        try:
            status, estimate = await asyncio.to_thread(clock_samples, admin)
        except Exception as exc:
            log.warning("clock check failed: %s: %s", type(exc).__name__, exc)
            continue
        problem = clock_estimate_problem(estimate)
        # The broker's load alongside (soak-r3 SOAK-R3-8: another batch on the same broker
        # slowed mock dispatch 4x): compare slot metrics only within a batch.
        load = broker_load(status or {})
        append_result(batch_dir / "clock.jsonl", {**estimate, "problem": problem, **load})
        if problem is not None:
            log.error("%s", problem)


def write_manifest(path: Path, manifest: dict[str, object], allow_drift: bool) -> None:
    if path.exists():
        old = json.loads(path.read_text())
        drift = manifest_drift(old, manifest)
        if drift and not allow_drift:
            raise SystemExit(f"frozen fields changed since the batch started: {drift}")
        if drift:
            log.warning("continuing despite manifest drift in %s", drift)
            path.with_suffix(f".drift-{len(list(path.parent.glob('*.drift-*')))}.json").write_text(
                json.dumps(manifest, indent=1)
            )
        return
    path.write_text(json.dumps(manifest, indent=1))


class EgressLost(RuntimeError):
    """The trial's egress proxy died: its sandbox can no longer reach the gateway."""


async def run_trial(
    trial: Trial, proxy: EgressProxy | None, events: Path, wallclock_s: float | None = None
) -> TrialResult:
    """trial.run(), cancelled (EgressLost) if the trial's egress proxy dies or stops forwarding
    for longer than the void limit (`watch_egress`)."""
    trial_task = asyncio.create_task(trial.run())
    watch = (
        asyncio.create_task(watch_egress(proxy, trial_task, events, wallclock_s=wallclock_s))
        if proxy
        else None
    )
    try:
        return await trial_task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        lost = watch is not None and watch.done() and not watch.cancelled() and watch.result()
        if lost and (current is None or not current.cancelling()):
            raise EgressLost(str(lost)) from None
        raise
    finally:
        if watch is not None:
            watch.cancel()


async def run_unit(
    config: BatchConfig,
    unit: Unit,
    state: MatrixState,
    batch_dir: Path,
    task_dir: Path,
    gate: asyncio.Semaphore,
) -> None:
    async with gate:
        previous = state.unit(unit)
        rerun_of = None
        if previous.status == "voided":
            voided_trial = previous.voided[-1]
            rerun_of = {
                "trial": voided_trial,
                "episode_id": episode_id_of(batch_dir / "trials" / voided_trial),
            }
        elif previous.status in ("interrupted", "failed") and previous.trials:
            # A rerun of an interrupted (or failed) attempt names it too (fairness-r3 FR3-7).
            earlier = previous.trials[-1]
            rerun_of = {
                "trial": earlier,
                "episode_id": episode_id_of(batch_dir / "trials" / earlier),
                "reason": previous.status,
            }
        attempt = previous.attempts + 1
        trial_name = unit.trial_name(config.batch, attempt)
        state.mark(unit, "running", attempts=attempt, trials=[*previous.trials, trial_name])
        state.save(batch_dir / "state.json")
        log.info("start %s: %s r%d", trial_name, unit.cell.slug, unit.replicate)
        trials_dir = batch_dir / "trials"
        status, exception = "failed", None
        proxy: EgressProxy | None = None
        egress: dict[str, object] | None = None
        try:
            proxy_url = None
            if config.egress == "proxy":
                proxy = EgressProxy(
                    app_name=config.modal_app,
                    gateway_url=config.gateway_url,
                    trial_name=trial_name,
                    lifetime_s=config.wallclock_sec + SANDBOX_SLACK_S + LIFETIME_SLACK_S,
                )
                egress_info = await proxy.start()
                proxy_url = egress_info.url
                log.info(
                    "%s: egress proxy %s ready in %.1f s",
                    trial_name,
                    egress_info.host,
                    egress_info.ready_s,
                )
            trial = await Trial.create(
                trial_config(config, unit, attempt, task_dir, trials_dir, proxy_url)
            )
            events = trials_dir / trial_name / "egress" / "events.jsonl"
            result = await run_trial(trial, proxy, events, config.wallclock_sec)
            set_trial_phase(trial_name, None)
            info = result.exception_info
            status, exception = ("done", None) if info is None else ("failed", info.exception_type)
        except (EgressLost, EgressError) as exc:  # infra: rerun once (DESIGN section 10)
            status, exception = "interrupted", f"{type(exc).__name__}: {exc}"[:500]
            log.error("trial %s: egress proxy failed: %s", trial_name, exc)
        except asyncio.CancelledError:
            status, exception = "interrupted", "CancelledError"
            raise
        except Exception as exc:
            exception = f"{type(exc).__name__}: {exc}"[:500]
            log.exception("trial %s failed", trial_name)
        finally:
            set_trial_phase(trial_name, "egress_finish" if proxy is not None else None)
            if proxy is not None:
                try:
                    summary = await asyncio.shield(finish_egress(proxy, trials_dir / trial_name))
                    if summary["flagged"]:
                        log.warning("%s: egress flags %s", trial_name, summary["flag_counts"])
                    egress = summary
                except Exception as exc:
                    log.error("%s: collecting the egress log failed: %s", trial_name, exc)
            set_trial_phase(trial_name, None)
            state.mark(unit, status, exception=exception)
            state.save(batch_dir / "state.json")
            append_result(
                batch_dir / "results.jsonl",
                {
                    "unit": unit.index,
                    "trial": trial_name,
                    "cell": unit.cell.model_dump(),
                    "replicate": unit.replicate,
                    "status": status,
                    "exception": exception,
                    "episode_id": episode_id_of(trials_dir / trial_name),
                    "egress": egress,
                    "rerun_of": rerun_of,
                },
            )
            log.info("end %s: %s %s", trial_name, status, exception or "")


async def reap_lost(config: BatchConfig, lost: list[str], batch_dir: Path) -> None:
    """Before rerunning trials a crashed run left behind: close their episodes and terminate
    their sandboxes and proxies (waiting until each heartbeat is stale), so the reruns never
    share the GPU pool with the dead episodes' queued and running jobs (faults-r1 F6). An episode
    still open afterwards (its trial died before its heartbeat started) is closed directly; a
    trial whose old process still runs, or whose close failed, stops the batch."""
    admin = make_admin(config.admin)
    log.warning("reaping trials a previous run left open: %s", lost)
    fake = config.admin == "fake"
    verdicts = await reap_lost_trials(
        lost,
        heartbeat_dir(),
        admin,
        terminator(config.modal_app),
        find_open=None if fake else open_episode_finder(partial(_open_episodes, config.admin)),
        save_egress=None if fake else egress_saver(config.modal_app),
    )
    for line in report_lines(verdicts):
        log.warning("reaper: %s", line)
    stuck = [v.record.trial_name for v in verdicts if v.action in ("error", "hung")]
    if stuck:
        raise SystemExit(
            f"could not reap {stuck} (a hung process, or the broker refused the close): look at "
            "scripts/reaper.py --admin ... --dry-run before rerunning"
        )
    if config.admin == "fake":
        return
    episodes = {t: episode_id_of(batch_dir / "trials" / t) for t in lost}
    listed = await _open_episodes(config.admin)
    for trial, episode_id in episodes.items():
        # By the id the trial recorded, or (a host that died before recording it) by the
        # trial name the episode was created with (fairness-r2 FR2-5).
        for e in listed:
            same = e.get("episode_id") == episode_id or trial in (
                (e.get("meta") or {}).get("trial"),
                e.get("idempotency_key"),
            )
            if same and not e.get("closed_utc"):
                log.warning(
                    "closing %s's episode %s (no heartbeat to reap)", trial, e["episode_id"]
                )
                await admin.close_episode(str(e["episode_id"]), REAP_REASON)


async def _open_episodes(target: str) -> list[dict[str, Any]]:
    """The broker's open episodes (admin `list`, active only)."""

    def call() -> list[dict[str, Any]]:
        return list(connect(target).call("list", {"active_only": True}).get("episodes") or [])

    return await asyncio.to_thread(call)


def probe_app_name(modal_app: str) -> str:
    """The egress preflight's ephemeral app: unique per run, so two batches started together in
    one `modal_app` do not take each other's web-endpoint label (faults-r3 FR3-5: "Webhook
    label stolen", the first batch's preflight crashed)."""
    return f"{modal_app}-egress-probe-{secrets.token_hex(3)}"


def egress_preflight(config: BatchConfig, batch_dir: Path) -> None:
    """The full egress acceptance probe through a fresh proxy, once per run_matrix start, in its
    own ephemeral app (`probe_app_name`)."""
    report = run_probe(config.gateway_url, None, probe_app_name(config.modal_app), "proxy")
    path = batch_dir / "egress_preflight.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps({"t": time.time(), **report}, default=str) + "\n")
    failed = failures(report)
    if failed:
        raise SystemExit(f"egress preflight failed: {failed} (details in {path})")
    log.info("egress preflight passed (%s)", path)


def fairness_check(config: BatchConfig, batch_dir: Path) -> None:
    """The batch's fairness and health check (notes/fairness_checker.md): collect each
    episode's export and gateway log into `episodes/`, write FAIRNESS.json / FAIRNESS.md and the
    manifest's `fairness` summary. A failure here is logged; it never fails the batch (rerun
    `scripts/fairness_check.py BATCH --collect`)."""
    try:
        admin = connect(config.admin)
        log_of = (
            modal_log_reader()
            if config.admin == "modal"
            else directory_log_reader(Path(os.environ.get("NASBENCH_GATEWAY_LOGS", DEVSERVER_LOGS)))
        )

        def export_of(episode_id: str) -> dict[str, object]:
            return admin.call("export", {"episode_id": episode_id})

        check = check_and_store(batch_dir, export_of=export_of, log_of=log_of, log=log.warning)
    except Exception:
        log.exception(
            "fairness check failed; rerun scripts/fairness_check.py %s --collect", config.batch
        )
        return
    for line in summary_lines(check):
        log.info("fairness: %s", line)
    if check["summary"]["flagged"]:
        log.warning(
            "fairness: %d flagged episodes must be reviewed or voided before they count "
            "(runs/%s/FAIRNESS.md; scripts/fairness_check.py review)",
            check["summary"]["flagged"],
            config.batch,
        )


def agent_text(config: BatchConfig, protocol: Path) -> AgentText:
    """TASK.md's numbers (STAT-6): the frozen protocol's, whose est_seconds coefficients spec.py
    must hold (STAT-2: the sandbox's `nas validate` and the broker use spec.py), or a pilot's
    placeholders. SystemExit for a scored batch that cannot have them."""
    try:
        text = resolve_text(config, protocol)
    except ProtocolTextError as exc:
        raise SystemExit(f"cannot take TASK.md's numbers from the frozen protocol: {exc}") from None
    if text.source == "placeholder":
        log.warning("PILOT batch: TASK.md uses placeholder numbers from [text], not the protocol")
        return text
    pinned = text.est_seconds_coefficients
    problems = ["no est_seconds_coefficients"] if pinned is None else timing.differences(pinned)
    if problems:
        message = f"spec.py's est_seconds coefficients differ from {protocol}: {problems}"
        if not config.pilot:
            raise SystemExit(message + " (STAT-2: apply them, gen_spec_docs, redeploy)")
        log.warning("pilot batch, continuing: %s", message)
    log.info("TASK.md numbers from %s (sha256 %s)", protocol, text.protocol_sha256)
    return text


async def main_async(args: argparse.Namespace) -> int:
    config = BatchConfig.load(args.config)
    batch_dir = args.runs_dir / config.batch
    batch_dir.mkdir(parents=True, exist_ok=True)
    scrubbed = scrub_provider_keys(os.environ)
    if scrubbed:
        log.info("removed provider keys from the Harbor host environment: %s", scrubbed)

    text = agent_text(config, args.protocol)
    try:
        summary = render(config, batch_dir / "tasks", text.text, Sources(data_dir=args.data_dir))
    except RenderError as exc:
        raise SystemExit(f"cannot render the task: {exc}") from None
    task_dir = Path(summary["task_dir"])
    state = MatrixState.load(batch_dir / "state.json", config.batch)
    lost = state.recover()
    for line in state.apply_voids(
        load_void(void_path(args.runs_dir, config.batch)), trial_episodes(batch_dir)
    ):
        log.warning("%s", line)
    units = plan_units(config)
    todo = [unit for unit in units if state.runnable(unit, args.rerun_failed)]
    log.info(
        "%s: %d units, %d to run, %d at a time",
        config.batch,
        len(units),
        len(todo),
        config.concurrency,
    )
    # The deployed pool, read before anything starts (fairness-r9 FR9-1: also in a dry run).
    status, estimate = start_clock_check(config.admin)
    concurrency = config.deployed_concurrency(status)
    pool = pool_at_start(status, concurrency)
    together = config.all_at_once_problems(status, len(todo)) if config.all_at_once else []
    if args.dry_run:  # writes nothing but the rendered task
        print(f"TASK.md numbers: {text.source} {text.protocol_sha256 or ''}".rstrip())
        print(f"context policy by track: {config.track_policies()}")
        print(f"deployed pool: {pool}")
        for problem in together:
            print(f"all_at_once: {problem}")
        for unit in units:
            mark = "run" if unit in todo else state.unit(unit).status
            print(f"u{unit.index:03d} r{unit.replicate} {unit.cell.slug:60} {mark}")
        return 0
    if together:
        raise SystemExit(
            "all_at_once: the batch cannot start every unit at once (nothing was started):\n- "
            + "\n- ".join(together)
        )
    deployed_code = None
    if status is not None:
        if (problem := clock_estimate_problem(estimate)) is not None:
            raise SystemExit(problem)
        skew = estimate.get("skew_s")
        log.info("host clock %+.1f s from the broker's", skew if isinstance(skew, float) else 0.0)
        append_result(
            batch_dir / "clock.jsonl",
            {**estimate, "problem": None, "at": "start", **broker_load(status)},
        )
        service = status.get("service")
        deployed_code = service.get("code") if isinstance(service, dict) else None
        problems = deployment_problems(status, config, code_hashes(), text.text)
        if problems and not args.allow_drift:
            raise SystemExit("deployment does not match this batch: " + "; ".join(problems))
        for problem in problems:
            log.warning("continuing despite: %s", problem)
    if config.egress == "direct":
        log.warning("egress = 'direct': sandboxes can reach every public Modal app (SEC-1)")
    elif args.skip_egress_preflight:
        log.warning("egress preflight skipped (--skip-egress-preflight)")
    else:
        await asyncio.to_thread(egress_preflight, config, batch_dir)
    image_id = build_image(task_dir / "environment", config.modal_app)
    manifest = build_manifest(config, summary, image_id, deployed_code, text)
    manifest["pool_at_start"] = pool  # this invocation's (a resume overwrites it)
    write_manifest(batch_dir / "manifest.json", manifest, args.allow_drift)
    if lost:
        await reap_lost(config, lost, batch_dir)
    state.save(batch_dir / "state.json")

    if concurrency != config.concurrency:
        which = "mock pool" if config.executor == "mock" else "GPU pool, less its reserved slots"
        log.warning("%d episodes at a time (the deployed %s)", concurrency, which)
    gate = asyncio.Semaphore(concurrency)
    # The host's own stalls (faults-r7 FR7-1), in the trials' event loop, from before the first
    # trial starts: the void rule counts them as harness lost time.
    stall_watch = asyncio.create_task(
        watch_host_stalls(
            batch_dir,
            on_stall=lambda s: log.warning(
                "host stalled %.1f s (event loop woke late; counted as lost time)", s["seconds"]
            ),
        )
    )
    await asyncio.sleep(0)
    tasks = [
        asyncio.create_task(run_unit(config, unit, state, batch_dir, task_dir, gate))
        for unit in todo
    ]
    clock_watch = asyncio.create_task(watch_clock(config.admin, batch_dir))

    stop = asyncio.Event()

    def cancel_all() -> None:
        log.warning("stop requested: cancelling %d trials (episodes are closed)", len(tasks))
        stop.set()
        for task in tasks:
            task.cancel()

    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, cancel_all)
    results = await asyncio.gather(*tasks, return_exceptions=True)
    clock_watch.cancel()
    stall_watch.cancel()
    interrupted = sum(isinstance(r, asyncio.CancelledError) for r in results)
    unfinished = [k for k, s in state.units.items() if s.status != "done"]
    log.info("batch %s: %d interrupted, unfinished units %s", config.batch, interrupted, unfinished)
    if interrupted:
        log.warning("fairness check skipped (interrupted); it runs when the batch completes")
    elif args.skip_fairness_check:
        log.warning("fairness check skipped (--skip-fairness-check)")
    else:
        log.info("fairness check in %.0f s (gateway logs settle)", FAIRNESS_SETTLE_S)
        try:
            await asyncio.wait_for(stop.wait(), FAIRNESS_SETTLE_S)
            log.warning("fairness check skipped (stop requested)")
        except TimeoutError:
            await asyncio.to_thread(fairness_check, config, batch_dir)
    return 1 if interrupted else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a batch of nasbench episodes on Harbor.")
    parser.add_argument("config", type=Path, help="batch config (TOML)")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Sources.data_dir)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROTOCOL_PATH,
        help="FROZEN_PROTOCOL.json (TASK.md's numbers)",
    )
    parser.add_argument("--dry-run", action="store_true", help="render and print the plan")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument(
        "--skip-egress-preflight",
        action="store_true",
        help="skip the egress acceptance probe (every sandbox is still checked at setup)",
    )
    parser.add_argument(
        "--skip-fairness-check",
        action="store_true",
        help="do not run the end-of-batch fairness check (run scripts/fairness_check.py later)",
    )
    parser.add_argument(
        "--allow-drift",
        action="store_true",
        help="accept changed frozen fields and a deployment that differs from this checkout",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
