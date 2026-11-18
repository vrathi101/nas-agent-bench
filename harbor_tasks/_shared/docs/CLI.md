# The `nas` command

`nas` is how you train architectures: every job trains one spec on one seed on a dedicated GPU
owned by the harness. All commands except `validate` and `help` talk to the harness over the
network. `nas help` prints a one-screen overview and `nas help COMMAND` lists one command's
options. In Python, `import nasbench_client` gives the same operations (end of this file).
docs/examples/cli_session.md shows an example session with each command's output format.

## Output rules (the same in every harness)

- Human output is at most 60 lines, 8 KB and 150 columns. Longer output is cut and ends with a
  note; use `--json` or `--out FILE` to get everything.
- `--json` prints only JSON on stdout: the response object (for `nas validate`, a list with one
  report per file, even for one file), or on failure `{"error": "...", "exit_code": N}`.
  `--out FILE` also writes the full result to FILE as JSON. Every command accepts both.
- After every command a one-line status footer goes to **stderr**:

  ```
  [nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots <busy>/<N> busy, <Q> queued | done <D> (<F> failed) | GPU <G>h | final: <P> params spec <hash>, <R> runs]
  ```

  That is: the time now (UTC), time left and the deadline, GPU slots in use and your queue
  length, finished jobs (of which failed), GPU time used, and your registered final spec (its
  parameter count, spec hash and number of completed 5,000-step runs; several candidates:
  `finals: 1) ..., 2) ...`). Less important parts are dropped when the line would exceed 150
  columns. From 60 minutes before the deadline a warning line follows if no final spec is
  registered, and a louder one from 15 minutes:

  ```
  [nas WARNING: no final spec registered, <M> min left. None at the deadline scores as a failure: nas final SPEC.json --predicted-delta X --pass-prob P]
  ```
- Every networked command appends the jobs that finished since the previous call to
  `/work/.nas/ledger.jsonl` (one JSON record per line, the same records as `nas ledger`). Read it
  with your own scripts instead of re-fetching.
- Network trouble: the command retries for 60 seconds, then prints
  `gateway unreachable; your jobs keep running` and exits with code 5. Your jobs run on the
  harness regardless; try again a little later. A request the harness refuses as too many (too
  many calls at once, or polling too fast) is also retried for 60 seconds; if it is still
  refused, the command exits with code 1 and the reason.
- Exit codes: 0 ok, 1 rejected or invalid (the message says why), 2 usage error, 5 gateway
  unreachable.
- Use `nas wait` to wait for jobs. Do not poll in a tight loop: requests are rate-limited, and
  each episode can have at most 8 `nas` requests in flight at once, of which at most 6 `nas wait`.

## Commands

### `nas info`
Episode id and task, time now / started / deadline / left, slots (busy, idle), queue length,
finished and failed jobs, GPU time used, the registered final, the final's parameter limit, and
the checkpoint storage used (of the episode's quota) and the size of the jobs' metrics files.

### `nas validate SPEC.json ...`
Local and instant (no network): the same validator the harness uses. For each file it prints OK
or INVALID, the spec hash (first 8 hex characters), the exact parameter count and breakdown
(token embedding, position embedding, attention, FFN, LayerNorm, learned scalars), the number of
layer applications, dense forward FLOPs per token (as a multiple of the baseline) and the
estimated job time (both information only: there is no compute cap), and every error and
warning. Exit code 1 if any file is
invalid. The task's final-spec parameter limit is checked by `nas final` (it is shown by
`nas info`). With `--json` it prints a JSON list with one report per file, in the order given,
even for a single file; each report is `nasbench_spec.validate`'s with an added `file` key.

### `nas submit SPEC.json ... --seeds LIST [--stop-at N] [--note TEXT] [--tag T] [--priority high] [--checkpoints]`
Queues one job per (spec, seed).
- `--seeds`: seeds 0-999 as a list with ranges, e.g. `0,1,5-9`.
- `--stop-at N`: run only the first N of the 5,000 steps of the same schedule (the learning rate
  schedule is not compressed). Dev CE is measured every 250 steps and at step N.
- `--note` (at most 2 KB) and `--tag` (at most 64 characters from `A-Z a-z 0-9 _ . : / + = -`) are
  stored with the job; filter by tag with `nas jobs --tag` and `nas cancel --queued --tag`.
- `--priority high` puts the jobs ahead of your normal-priority queue.
- `--checkpoints` keeps each job's best-dev and final weights for `nas checkpoint`, within the
  episode's checkpoint storage (20 GB; 8 bytes per parameter per job; `nas info` shows the use).
  An existing (spec, seed, stop-at) without checkpoints is trained again, with them.
- At most 64 jobs per call, 200 queued jobs at a time and 5,000 jobs per episode (cancelled jobs
  count; existing jobs returned for a repeated submit do not). Specs are validated first
  (locally, then by the harness); nothing is queued if any spec is invalid.
- Submitting a (spec, seed, stop-at) that already exists returns the existing job ("existing
  job"), including the free baseline reference runs.

### `nas wait [JOB ...] [--all] [--timeout S]`
Blocks until any of the jobs finishes (with `--all`: all of them), then prints the finished jobs,
one line each. With no JOB it waits on every job that is queued or running when you call it.
`--timeout` defaults to 300 seconds; the maximum is 540. On timeout it prints the jobs still
pending and exits 0. It keeps no state, so several scripts can wait at the same time (at most 6
waits at once per episode, see the output rules).

### `nas jobs [--status S] [--tag T] [--spec HASH] [--last N]`
One line per job: the newest N (default 30, at most 500), oldest first. `--status` takes a job
status (below) or `active` (queued, dispatched, running) or `finished`. `--spec` takes a spec
hash or its first 8 characters. Columns: job id, status, spec hash, params, seed, stop-at, steps
done, best dev CE, two differences for done jobs, GPU time, tag (and a failed job's error):
- `d_ref`: best dev CE minus that of the primary reference run on the same seed (paired);
- `d_refmean`: best dev CE minus the mean best dev CE of all the primary reference runs
  (`nas baseline`; e.g. the 50 baseline runs).

A `--stop-at N` job is compared with the references' best dev up to step N.

### `nas show JOB`
One job: status, spec, params, seed, steps, best and final dev CE, GPU time, queue wait, tag,
note, error, the same-seed primary reference run (`d_ref`), the mean of all primary reference
runs (`d_refmean`), and the dev curve (one row per 250 steps) next to the same-seed reference's
curve (`ref_dev`, `delta`) and the references' mean curve (`ref_mean`, `d_mean`). `train_diag`
is the loss on 256 fixed training conversations with dropout off; `train_loss` is the training
batch loss (with dropout).

### `nas metrics JOB [--out FILE] [--every N]`
Every training statistic of one job (yours, or a reference run): a summary and a sample of the
step table on screen, everything with `--out FILE` or `--json` (one JSON object):
- `step_stats`: one row per 10 steps: `step` (at the window's end), `train_loss` (answer-token
  mean, dropout on), `grad_norm` / `grad_norm_max` (mean / largest norm before clipping),
  `clipped` (steps over the 1.0 clip), `lr`, `step_time_s` (step 0, the compile, excluded),
  `tokens_per_s` (8 x 1,024 positions per step), `answer_tokens`, `elapsed_s`. `--every N` (a
  multiple of 10) keeps one row per N steps, plus the last.
- `curve` (dev and train-diagnostic loss every 250 steps), best and final losses, `timings`,
  `memory` (peak GPU bytes), `params_by_module`, `params_by_tensor`, `checkpoints`.
- `dev_per_conv`: at the best checkpoint, CE `sums` and answer-token `counts` of the 1,000 dev
  conversations, in the order of `reference.data.load_examples(Path("/work/data"), "dev")`.
- `source`: `final`, `live` (still running: up to its last update, at least every 15 s),
  `partial` (ended without a result, e.g. cancelled) or `reference` (a reference run), with a
  `note`.

### `nas checkpoint JOB [--which best|final] --out FILE`
The best-dev (default) or final weights of a finished job submitted with `--checkpoints`, as a
PyTorch state_dict (sha256-checked): `model = reference.model.SpecGPT(reference.spec.parse(spec))`,
then `model.load_state_dict(torch.load(FILE, weights_only=True))`.

### `nas specs [--sort delta|dev|params|n|recent] [--top N]`
One line per spec you ran: params, FLOPs ratio, finished runs, completed 5,000-step runs,
mean best dev CE over those (`mean_dev`), mean paired difference to the primary reference runs
on the same seeds (`mean_d_ref`), how many runs were paired, and `d_refmean` (`mean_dev` minus
the mean best dev CE of all the primary reference runs). Default: sorted by `mean_d_ref`, top 30.

### `nas baseline`
The reference runs (the baseline on the seeds named in TASK.md, plus any other reference spec
your task names): best dev CE and its step per seed, and their mean and sd. The primary
reference is listed first (and marked, if there are several sets): paired differences (`d_ref`,
`mean_d_ref`) are against its run on the same seed, `d_refmean` against the mean of all its
runs. It is the baseline, except in tasks that name a reference model at a parameter cap, where
it is that model.

### `nas cancel JOB ... | --queued [--tag T]`
Cancels the named jobs, or all your queued jobs (optionally only those with one tag). A running
job stops and its GPU time so far is charged; finished jobs are left alone.

### `nas ledger --out FILE.jsonl`
Writes every finished job of your episode (spec, settings, full dev and train curves, timings) to
a file, one JSON record per line. It never prints the records. The reference runs are not
included: `nas baseline` lists them and `nas show` prints their curves.

### `nas final SPEC.json [--rank N] --predicted-delta X [--pass-prob P] [--note TEXT]` | `--show` | `--clear-rank N`
Registers the spec that is scored at the deadline; what is registered at the deadline counts
(up to 1,000 changes). It must be valid and within the task's parameter limit; a warning says if
it has no completed 5,000-step run. A new final needs your prediction: `--predicted-delta` (your
estimate of its mean held-out loss difference to the primary reference, in nats) and, in tasks
with a pass rule, `--pass-prob` (your probability that it passes); without them it is refused.
A spec registered again without them keeps its prediction (and note). They are recorded for
analysis and are not scored. `--show` prints what is registered.

With a pass rule you may register up to 3 ranked candidates (see TASK.md): `--rank N` sets rank
N only (1 is your main pick), no `--rank` replaces the whole list, `--clear-rank N` removes rank
N (not the last one). Each needs a prediction; a spec holds one rank.

### Job statuses
`queued`, `dispatched` (a GPU is starting), `running`, `done`, `failed` (for example a
non-finite loss, or out of the GPU's 80 GB of memory), `timeout` (the 24-hour maximum of a
single job, reached only in an episode longer than a day), `cancelled`, `expired` (stopped at
the deadline), `infra_failed` (a harness problem; not charged).

## Python: `nasbench_client`

Same configuration, retries and errors as `nas`; returns plain dicts and lists; prints nothing.
It does not append to `/work/.nas/ledger.jsonl` (the next `nas` command does).

```python
import nasbench_client as nas

nas.info()                                    # dict, as `nas info --json`
jobs = nas.submit([spec_a, spec_b], seeds="0-3", stop_at=1500, tag="screen", note="why")
# checkpoints=True also keeps each job's best and final weights
result = nas.wait([j["job_id"] for j in jobs], wait_all=True, timeout=3600)
# result == {"finished": [job rows], "pending": [job ids]}; no 540 s cap in Python
nas.jobs(status="finished", tag="screen", limit=100)
nas.job("j-1a2b3c4d")                         # full record with curve and reference
nas.metrics("j-1a2b3c4d")                     # every training statistic, as `nas metrics --json`
nas.checkpoint("j-1a2b3c4d", "best.pt", which="best")  # a job submitted with checkpoints=True
nas.cancel(queued=True, tag="screen")
nas.ledger()                                  # every finished job, full records
nas.specs(sort="delta", top=50)
nas.baseline()
nas.final(spec, note="why", predicted_delta=<X>, pass_prob=<P>)  # rank=N: a ranked candidate
nas.final()["candidates"]  # by rank; nas.clear_final(N) removes one
```

In a foreground command keep waits under 9 minutes (`nas wait` caps itself at 540 s); some tool
environments stop commands that print nothing for longer. Use long `nasbench_client.wait`
timeouts only in scripts started detached (`setsid nohup ... &`).

Errors raise `nasbench_client.NasError` (rejected; the message says why) or
`nasbench_client.GatewayUnreachable` (after 60 s of retries; your jobs keep running). The spec
validator is `import nasbench_spec`: `nasbench_spec.validate(spec)` returns one report, a dict
(`nas validate --json` prints a list of these, one per file, each with a `file` key).
