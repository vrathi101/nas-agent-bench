"""`nasbench_client`: the `nas` operations as Python functions, for an agent's own scripts.

Same config (/etc/nas/env), retries (60 s, then GatewayUnreachable) and errors (NasError) as the
`nas` CLI, whose module this wraps: `nasbench.cli.nas` in the repo, or the installed `nas` script
in the sandbox ($NAS_CLI_PATH, else `nas` on PATH, else /usr/local/bin/nas). Functions return
the gateway's JSON as plain dicts and lists. Unlike the CLI, calls print nothing and do not update
the local ledger mirror (the next `nas` command does).

    import nasbench_client as nas
    jobs = nas.submit([spec_a, spec_b], seeds="0-3", stop_at=1500, tag="screen")
    result = nas.wait([j["job_id"] for j in jobs], wait_all=True, timeout=1800)
"""

import importlib
import importlib.machinery
import importlib.util
import os
import shutil
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

Json = dict[str, Any]


def _import_cli() -> ModuleType:
    try:
        return importlib.import_module("nasbench.cli.nas")
    except ModuleNotFoundError as e:
        if e.name not in ("nasbench", "nasbench.cli", "nasbench.cli.nas"):
            raise
    path = os.environ.get("NAS_CLI_PATH") or shutil.which("nas") or "/usr/local/bin/nas"
    loader = importlib.machinery.SourceFileLoader("nas_cli", path)
    spec = importlib.util.spec_from_loader("nas_cli", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["nas_cli"] = module  # dataclasses look their module up while it executes
    loader.exec_module(module)
    return module


if TYPE_CHECKING:
    from nasbench.cli import nas as _nas
else:
    _nas = _import_cli()

NasError = _nas.NasError
GatewayUnreachable = _nas.GatewayUnreachable
parse_seeds = _nas.parse_seeds


def _call(op: str, payload: Json | None = None) -> Json:
    return _nas.call(_nas.load_config(), op, payload)


def _drop_none(**fields: Any) -> Json:
    return {key: value for key, value in fields.items() if value is not None}


def info() -> Json:
    """Episode status: deadline, seconds_left, slots, running/queued/done counts, final, ..."""
    return _call("info")


def submit(
    specs: Json | Sequence[Json],
    seeds: str | Iterable[int],
    *,
    stop_at: int | None = None,
    note: str | None = None,
    tag: str | None = None,
    priority: str | None = None,
    checkpoints: bool = False,
) -> list[Json]:
    """Queue one job per (spec, seed); seeds as "0,1,5-9" or ints. Returns the job rows.
    `checkpoints=True` keeps each job's best and final weights (see `checkpoint`)."""
    spec_list = [specs] if isinstance(specs, dict) else list(specs)
    seed_list = parse_seeds(seeds) if isinstance(seeds, str) else list(seeds)
    payload: Json = {"specs": spec_list, "seeds": seed_list}
    payload |= _drop_none(stop_at=stop_at, note=note, tag=tag, priority=priority)
    if checkpoints:
        payload["checkpoints"] = True
    return _call("submit", payload)["jobs"]


def wait(
    job_ids: Sequence[str] | None = None, *, wait_all: bool = False, timeout: float = 300
) -> Json:
    """Block until any (or all) of the jobs finish, or `timeout` seconds pass (no 540 s cap here).

    With no job ids, waits on the jobs queued or running now. Returns {"finished": [job rows],
    "pending": [job ids]}.
    """
    finished, pending = _nas.wait_for_jobs(
        _nas.load_config(), job_ids, wait_all=wait_all, timeout=max(0.0, timeout)
    )
    return {"finished": finished, "pending": pending}


def jobs(
    *,
    status: str | None = None,
    tag: str | None = None,
    spec_hash: str | None = None,
    limit: int | None = None,
) -> list[Json]:
    """Job summaries (the newest `limit` matching jobs, oldest first)."""
    payload = _drop_none(status=status, tag=tag, spec_hash=spec_hash, limit=limit)
    return _call("jobs", payload)["jobs"]


def job(job_id: str) -> Json:
    """One job's full record: curve, same-seed reference row, spec."""
    return _call("job", {"job_id": job_id})


def cancel(
    job_ids: Sequence[str] | None = None, *, queued: bool = False, tag: str | None = None
) -> list[str]:
    """Cancel jobs by id, or all queued jobs (optionally of one tag); returns the cancelled ids."""
    payload: Json = {"job_ids": list(job_ids)} if job_ids else {"queued": queued}
    payload |= _drop_none(tag=tag)
    return _call("cancel", payload)["cancelled"]


def ledger(since: int = 0) -> list[Json]:
    """Every finished job with seq > since (full records with curves), oldest first."""
    return list(_nas.fetch_ledger(_nas.load_config(), since))


def metrics(job_id: str, *, every: int | None = None) -> Json:
    """Every training statistic of one job, as `nas metrics --json`: step_stats (one row per 10
    steps: train_loss, grad_norm, grad_norm_max, clipped, lr, step_time_s, tokens_per_s,
    answer_tokens, elapsed_s), curve (dev and train-diagnostic loss every 250 steps), best and
    final losses, timings, memory, params_by_module, params_by_tensor, dev_per_conv (CE sums and
    answer-token counts per dev conversation at the best checkpoint), checkpoints, source, note.
    `every`: one step_stats row per that many steps (a multiple of 10)."""
    return _call("metrics", {"job_id": job_id} | _drop_none(every=every))


def checkpoint(job_id: str, out: str | os.PathLike[str], *, which: str = "best") -> Json:
    """Download a job's saved best or final weights (a state_dict; the job must have been
    submitted with checkpoints=True) to `out`; returns {file, job_id, which, step, bytes,
    sha256}."""
    return _nas.download_checkpoint(_nas.load_config(), job_id, which, Path(out))


def specs(*, sort: str | None = None, top: int | None = None) -> list[Json]:
    """Per-spec aggregates: params, runs, mean best dev, mean paired delta vs the references,
    and the delta to the references' mean."""
    return _call("specs", _drop_none(sort=sort, top=top))["specs"]


def baseline() -> list[Json]:
    """Reference run groups: name, spec_hash, params, mean/sd of best dev, runs."""
    return _call("baseline")["references"]


def final(
    spec: Json | None = None,
    *,
    rank: int | None = None,
    note: str | None = None,
    predicted_delta: float | None = None,
    pass_prob: float | None = None,
) -> Json:
    """Register `spec` as the final ({"final", "candidates", "candidate_alpha", "warnings"}):
    without `rank` it replaces the whole list as your only candidate, with `rank` (1-3, tasks
    with a pass rule) it replaces that rank only. With no spec, get the registered list
    ({"final": the main pick, "candidates": every candidate by rank, "candidate_alpha"})."""
    if spec is None:
        return _call("final_get")
    payload = {"spec": spec} | _drop_none(
        rank=rank, note=note, predicted_delta=predicted_delta, predicted_pass_prob=pass_prob
    )
    return _call("final_set", payload)


def clear_final(rank: int) -> Json:
    """Remove ranked final candidate `rank` (never the only one; a rank that is not registered
    changes nothing): {"cleared", "final", "candidates", "candidate_alpha", "warnings"}."""
    return _call("final_clear", {"rank": rank})
