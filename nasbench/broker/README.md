# nasbench.broker

Pure-Python broker (DESIGN section 5): episodes, jobs, the queue and scheduler, the global GPU
semaphore, finals, references, keys and the event log. Nothing here imports Modal; the Modal
layer supplies an `Executor`, an `EventStore` file on a Volume and `modal.Dict`s as `KV`s.

| module | contents |
|---|---|
| `core.py` | `Broker` (RPC entry points `agent_op`, `admin_op`), `BrokerConfig`, `TaskLimit` |
| `base.py`, `scheduler.py`, `agent_ops.py`, `admin_ops.py` | the parts `Broker` is built from |
| `state.py` | `Episode`, `Job`, `State.apply(event)` (the event reducer) |
| `views.py` | agent views (whitelisted, held-out-free), admin views, aggregates |
| `models.py` | strict pydantic request models, separate for agent and admin ops |
| `executor.py` | `Executor` protocol, `Poll`, `FakeExecutor`, synthetic curves |
| `store.py` | `EventStore` (memory, JSONL), `KV` protocol + `MemoryKV`, leader fences |
| `keys.py` | `nbk_` keys, sha256 hashing, `KeyRegistry` |
| `devserver.py` | FastAPI dev server over a `FakeExecutor` |
| `testing.py` | `ManualClock`, `toy_validate`, `Harness` (for tests) |

## RPC envelope

`Broker.agent_op(episode_id, op, payload)` and `Broker.admin_op(op, payload)` never raise. They
return `{"ok": true, "result": {...}}` or `{"ok": false, "status": <http code>, "error": "<short
message>"}` (400 bad payload / invalid spec, 403 read-only reference, 404 unknown op / job /
episode, 409 deadline passed / closed / admission refused / queue, job or spec-storage limit, 413 too
large, 429 rate limit, 500 "internal error" with the traceback only in the broker log). The HTTP relay (gateway,
devserver) serves `result` with 200, or `{"error": message}` with `status`.

The agent's episode comes only from its key (`KeyRegistry.resolve`, or the gateway's own lookup
of the same records); an agent can never name another episode. Agent ops accept a key of scope
"all" (combined) or "nas" (a split episode's sandbox key), never "llm" (its host key; hardening
key split). Every response passes a
whitelist serializer plus a recursive filter that drops any key containing "heldout".

## Agent ops (`POST /nas/v1/<op>`)

Times are `YYYY-MM-DDTHH:MM:SSZ`. A *job summary* is `{job_id, status, spec_hash, spec_name,
params, seed, stop_at, priority, tag, note, submitted_utc, started_utc, finished_utc, steps_done,
best_dev_ce, best_step, final_dev_ce (last evaluated), delta_ref (done runs: best_dev_ce minus the
best dev CE of the same-seed run of the task's paired reference set, `TaskLimit.reference`:
"baseline" for minparams, the cap model "plain_d192" for mincap; for a `stop_at` < 5,000 run, the
reference's best over its evaluations up to that step), gpu_seconds, queue_wait_s, attempt,
cancel_requested, error, queue_position (queued jobs, in `jobs`)}`. A *full record* adds `{spec,
flops_ratio, est_seconds, final_train_diag_ce, dispatch_latency_s, timings, curve: [{step,
dev_ce, train_diag_ce, train_loss, elapsed_s}]}`.

| op | payload | result |
|---|---|---|
| `info` | `{}` | `{episode_id, task, started_utc, deadline_utc, now_utc, seconds_left, closed, slots, running, dispatched, queued, done, failed, counts{status: n}, gpu_seconds_used, final (final view without spec) \| null, param_limit ("params < 27,144,960"), seed_range [0, 999], max_steps 5000, max_queued 200, max_jobs 5000}` |
| `validate` | `{spec}` | the validator's report + `{param_limit, final_eligible}` |
| `submit` | `{specs: [spec] (1-64), seeds: [int 0-999] (distinct), stop_at? 1-5000 (5000), note? (<= 2048 bytes), tag? ([A-Za-z0-9_.:/+=-]{1,64}), priority? normal\|high}` (specs x seeds <= 64) | `{jobs: [{spec_index, spec_hash, seed, stop_at, job_id, status, dedup_of?}]}`, spec-major. `dedup_of` = the existing job (own queued/dispatched/running/done, or a `ref-*` run of this task) that answers this (spec_hash, seed, stop_at); no new job is created for it. 409 if the new jobs would exceed 200 queued, `max_jobs` (5,000) jobs ever submitted in the episode (cancelled ones included), or `max_spec_bytes` (16 MiB) of distinct spec JSON in the episode |
| `jobs` | `{status? (a status, "active" or "finished"), tag?, spec_hash? (prefix >= 4 hex), since? (seq cursor), limit? (50, <= 500)}` | `{jobs: [summary], total, next_since}`; without `since`: the newest `limit` matches, oldest first |
| `job` | `{job_id}` | full record + `{reference: {job_id, name, seed, best_dev_ce, best_step, final_dev_ce, curve} \| null}` |
| `wait` | `{job_ids? (<= 256), all? (false), timeout? (0-55 s, default 50)}` | `{finished: [summary], pending: [job_id], timed_out}`. Watches `job_ids`, or the episode's active jobs at call time; returns when any (all=false) / all of them are terminal (already-terminal ones count immediately), or at the timeout |
| `cancel` | `{job_ids}` or `{queued: true, tag?}` | `{cancelled: [accepted ids], stopping: [accepted ids still running; their slot frees when the run is gone], skipped: [{job_id, status}]}` |
| `ledger` | `{since? (0), limit? (50, <= 200)}` | `{jobs: [full record + seq], next_since, more}`; `seq` is the episode-local order in which jobs became terminal |
| `specs` | `{sort? (delta\|dev\|params\|n\|recent, default delta), top? (20, <= 500)}` | `{specs: [{spec_hash, name, params, flops_ratio, est_seconds, final_eligible, example_job_id, n_runs (done), n_full (done 5,000-step), seeds, mean_best_dev, sd_best_dev, n_paired, mean_delta, sd_delta, n_truncated, n_active, n_failed}], n_specs, reference (the paired reference set's name, null without runs)}`; means over done 5,000-step runs |
| `baseline` | `{name?}` | `{primary (the task's paired reference set), references: [{name, spec_hash, params, n, mean_best_dev, sd_best_dev, runs: [{job_id, seed, best_dev_ce, best_step, final_dev_ce, curve, stop_at, full}]}]}` |
| `final_set` | `{spec, rank? (1-3), note?, predicted_delta? (-10..10), predicted_pass_prob? (0..1)}` | `{final: the registered candidate's view, candidates, max_candidates, candidate_alpha, warnings: [str]}`; no rank: the spec replaces the whole list (rank 1), a rank: that rank only (ranked final candidates, `finals.py`); 400 if the spec is invalid or over the task limit (V1 `<` 27,144,960; V2 `<=` cap) or the rank is above the episode's `max_candidates` (minparams 3, mincap 1, episodes created before ranked finals 1), 409 for a spec already at another rank, after the deadline / close, or past 1,000 final_set + final_clear calls |
| `final_clear` | `{rank (1-3)}` | `{cleared: rank \| null, final, candidates, max_candidates, candidate_alpha, warnings}`; a rank not registered changes nothing; 409 for the only candidate or after the deadline / close |
| `final_get` | `{}` | `{final: the main pick (lowest rank) {rank, spec_hash, name, params, flops_ratio, set_utc, note, predicted_delta, predicted_pass_prob, full_runs, locked, spec} \| null, candidates: [the same, by rank], max_candidates, candidate_alpha (the task's alpha / k; null without a pass rule)}` (`info` carries the same block without specs) |

Job states: `queued -> dispatched -> running` (first progress with an in-container start time)
`-> done | failed | timeout | cancelled | expired | infra_failed`. A slot (episode and global) is
busy from dispatch until the job is terminal. Dispatch order: `high` before `normal`, FIFO within,
across all episodes, under each episode's `slots` and its pool's capacity: episodes with
`meta.executor == "mock"` use the mock pool (`mock_capacity`, default 16), all others and the admin
reservation the GPU pool (`capacity`). At the deadline,
queued jobs expire at once and running ones are cancelled (`expired`; their partial curve and GPU
seconds are kept); a run that ended before the deadline (or before an agent's cancel) keeps its
result. Infrastructure losses are retried once (`attempt` 2) and then `infra_failed`, which is
never charged; a job whose cancel arrived meanwhile ends as that cancel instead. The watchdog cancels runs older than 2 x `job_timeout_s` as `infra_failed`.

## Admin ops (`admin_op`, operator only; never reachable from agents)

| op | payload | result |
|---|---|---|
| `create_episode` | `{task (minparams\|mincap), wallclock_sec, slots, label?, model, route (anthropic\|openai\|openrouter\|gemini), effort, meta?, idempotency_key, max_inflight? (8), rotate_key?, key_split?}` | `{episode_id, agent_key (shown once; null on an idempotent repeat unless rotate_key), llm_key (key_split only, else null; shown once likewise), started_utc, deadline_utc, existing}`. `key_split` (the common track): `agent_key` has scope "nas" (the sandbox's: nas routes only) and `llm_key` scope "llm" (the Harbor host's model calls only); both are bound to the episode's route, model and effort, rotated together and revoked at close. A repeat whose `key_split` differs is a 409. 409 if the open slots of the episode's pool (+ admin slots for the GPU pool) + `slots` > that pool's capacity |
| `close_episode` | `{episode_id, reason?}` | admin episode view (with `keys`: "split" or "combined"); locks the final, cancels jobs, revokes every key of the episode (idempotent) |
| `export` | `{episode_id}` (also `"admin"`) | `{exported_utc, episode, jobs: [admin job records incl. held-out], finals: [every final_set, with rank, scope and k], final_clears: [{rank, cleared}], candidates: [the registered candidates by rank], admin_actions, stats}` (the deployed service adds `gateway`: the gateway log totals with `records` and `peak` 10-minute rates); `stats` over the episode window (start to the earliest of deadline, close, now): `{median_queue_wait_s, median/max_dispatch_latency_s (started attempts), starved_slot_seconds (per dispatch attempt: dispatch to container start, or to the attempt's end if it never started, beyond the 60-s cold-start allowance), starved_slot_fraction (that over slots x window; DESIGN section 10 voids above 0.05), never_started_attempts, infra_retries, broker_restarts: [{restarted_utc, down_from_utc, down_s, epoch, replayed_events}] (restarts whose outage overlaps the window), broker_downtime_s (summed overlap)}` |
| `list` | `{active_only?}` | `{episodes: [admin episode view]}` |
| `submit` | `{specs, seeds (>= 0), stop_at?, eval_heldout?, init_seed_offset?, tag?, note?, priority?}` | `{jobs: [...], admin_slots}`; runs in the `admin` pseudo-episode within its `admin_slots`; never deduplicated |
| `set_references` | `{task, name ([a-z0-9_]+), runs: [{spec, seed, result: RunResult}]}` | `{task, name, n}`; replaces the set; jobs `ref-<task>-<name>-s<seed>`; `[]` deletes it |
| `set_capacity` | `{gpus, admin_slots?, mock_slots?}` | `status`; `gpus` is the GPU pool (admin slots + GPU episodes), `mock_slots` the mock pool; 409 if either is below the slots its open episodes reserve |
| `status` | `{}` | `{now_utc, capacity, admin_slots, reserved_slots (GPU pool, admin included), mock_capacity, reserved_mock_slots, busy, queued, leader {epoch, is_leader}, n_events, open_episodes}`; the deployed service adds `service`, `tasks` and `spend: {episode_id: {llm_calls, cost_usd, tokens, first_call_utc, last_call_utc, window_s (600), usd_per_hour, tokens_per_min, output_tokens_per_min, calls_per_min, usd_per_hour_avg}}` for open episodes (from the gateway log; monitoring only, SEC-9) |
| `note` | `{episode_id, kind ([a-z0-9_]+), message?, data? (<= 4 KB JSON)}` | `{episode_id, kind, noted}`; only its audit event: it appears in the episode export's `admin_actions` (scripts/watch.py logs spend alerts this way). Never reaches the agent |
| `jobs` / `job` / `wait` / `cancel` | like the agent ops, over any job (`jobs` takes `episode_id?`) | admin views (held-out included) |

## Executor protocol (`executor.py`)

`dispatch(payload) -> handle: str`, `poll(handle) -> Poll`, `cancel(handle)`. The payload is
JSON primitives: `job_id, attempt, dispatch_token, episode_id, spec, spec_hash, params,
est_seconds, seed, stop_at, eval_heldout, init_seed_offset, deadline_unix` (None for admin jobs).
`Poll.state`: `pending` (not started), `running` (`started_unix` measured in the container,
`curve` so far), `finished` (`result` = RunResult; `started_unix`/`ended_unix` from the
container), `gone` (no result: cancelled, lost). The broker classifies `gone` from its own state
(cancel requested -> cancelled/expired; otherwise an infra retry). gpu_seconds = ended - started.

## Persistence and fencing (`store.py`)

- Event log: each state change is one JSON event (`type` + `ts` + fields; types are the keys of
  `State._handlers`). `Broker(...)` replays the store on construction and, if it replayed
  anything, appends `broker_started {epoch, replayed_events, last_event_ts, prev_alive_ts}` (the
  restart and its outage; `prev_alive_ts` is the constructor's, the old broker's last heartbeat).
  Older code cannot replay a log with these events. Runs dispatched without a recorded handle
  (crash between spawn and log) are requeued with a new dispatch token.
- Specs are stored once: `jobs_submitted {episode_id, specs: {content key: spec}, jobs: [record
  with spec_key]}` carries only the specs the episode had not stored yet (content key = sha256 of
  the canonical spec JSON, names included), and all jobs with the same spec share one dict in
  memory. Older events with the spec inline in every record still replay.
- Mirror KV (`mirror=`, e.g. `modal.Dict("nasbench-state")`), written in one `update()` batch per
  scheduler tick, never on the request path: only `dispatch:<job_id>` (the current token while the
  job is in flight; None after a requeue or once it is terminal, so an orphaned run stops at its
  next check). Episode and job records are not mirrored (nothing read them).
- Key registry (`keys=KeyRegistry(modal.Dict("nasbench-keys"))`): sha256(key) -> `{episode_id,
  route, model, effort, max_inflight, scope ("all" | "nas" | "llm"; absent = "all"), revoked,
  expires_utc}`; keys exist only as these hashes (event log, registry, views); written before `create_episode`
  returns (under its own write lock, so ops never wait for a mirror write); `expires_utc` =
  deadline + `key_grace_s`.
- Fencing: `KVLeaderFence(kv, container_id)` claims `leader = {owner, epoch + 1}` at start; the
  scheduler dispatches only while it still holds the claim. Tokens are `e<epoch>-<hex>`.
  `gpu_job` must exit without training unless `kv["dispatch:<job_id>"] == payload["dispatch_token"]`.

## Modal wiring (sketch)

`BrokerConfig.tasks` must follow the frozen protocol once calibration is done:
`tasks_from_protocol(json.load(FROZEN_PROTOCOL.json))` sets mincap's limit to `v2.cap.params` and
its paired reference set to `v2.cap.name` (the set `publish_references` registers).

```python
broker = Broker(validate=nasbench.task.spec.validate, executor=ModalExecutor(...),
                store=JsonlEventStore("/state/events.jsonl"), keys=KeyRegistry(keys_dict),
                mirror=state_dict, fence=KVLeaderFence(state_dict, container_id))
broker.start_scheduler(1.0)          # in @modal.enter(); daemon thread
# @modal.method() agent_op / admin_op delegate to the broker (sync methods, concurrent inputs)
```

## Dev server

```bash
uv run python -m nasbench.broker.devserver --port 8790 --speed 60 --episode minparams:3600:4
```

Prints `episode <id> task <task> deadline <utc> key nbk_...` per `--episode`, registers 10
synthetic reference runs per set (`baseline` for both tasks, plus `plain_d192` for mincap; FakeExecutor
held-out results carry trainer-shaped `heldout_per_conv` arrays), and serves `POST /nas/v1/<op>` (Bearer key) and
`POST /admin/<op>` (loopback only). `--speed` accelerates only the simulated jobs (the broker
clock, deadlines and gpu_seconds stay in real time); `--state FILE.jsonl` persists the event log
across restarts.
