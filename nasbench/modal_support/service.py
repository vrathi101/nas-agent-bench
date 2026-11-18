"""BrokerService: the deployed broker (DESIGN section 5) around `nasbench.broker.core.Broker`.

`BrokerService.build` wires the core broker to Modal-backed parts given as plain objects (so the
whole service runs in tests with in-memory stand-ins):

- leader fencing: `KVLeaderFence` on the state KV claims epoch + 1 at start, after raising the
  KV's epoch to at least the newest event-log segment (KV entries can expire; the log cannot);
- the event log: a `SegmentedEventStore` on the state Volume, committed every few seconds and
  before any op that changed state answers (group commit; 503 if the commit fails);
- the executor: `ModalExecutor` routing each episode's jobs to gpu_job or mock_job (episode
  `meta.executor`, default "gpu"; admin jobs always run on GPUs);
- the mirror and key registry: write-through to the state and key KVs.

The scheduler loop ticks the broker once a second while this container leads. When another
container claims leadership (a redeploy or restart), the loop deposes this one: no more ticks,
event appends fail, every op answers 503 ("retry"; the `nas` CLI retries 503 for 60 s), and
`on_deposed` runs once (in the Modal app: stop fetching inputs, so the container drains and a
fresh one takes over). Only the deployed production app may lead at all (`require_production_app`).
`admin_op` adds what only the deployment knows: `status` gets a `service` block (ticks, commits,
leadership, scheduler staleness, hashes of the running code), the task limits and each open
episode's LLM spend (`spend`: running $ and tokens, rates over the last 10 minutes; SEC-9,
monitoring only), `export` gets the episode's gateway log summary (with peak rates), and
`create_episode` checks `meta.executor` / `meta.mock_factor`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nasbench.broker.common import utc_iso, utc_unix
from nasbench.broker.core import DEFAULT_TASKS, Broker, BrokerConfig, TaskLimit
from nasbench.broker.files import JobFiles
from nasbench.broker.keys import KeyRegistry
from nasbench.broker.state import ADMIN_EPISODE
from nasbench.broker.store import KV, KVLeaderFence
from nasbench.broker.views import gateway_outages
from nasbench.gateway.spend import (
    RATE_WINDOW_S,
    SpendMonitor,
    export_summary,
    export_window,
    read_records,
)
from nasbench.modal_support.eventlog import SegmentedEventStore, segments
from nasbench.modal_support.executor import CallBackend, ModalExecutor, ProgressKV
from nasbench.modal_support.names import (
    GATEWAY_STARTS_KEY,
    JOB_KINDS,
    JOB_TIMEOUT_S,
    MAX_GPU_CONTAINERS,
    MAX_MOCK_CONTAINERS,
    V2_CAP_ENV,
    V2_CAP_NAME_ENV,
    JobKind,
)
from nasbench.modal_support.provenance import code_hashes
from nasbench.task.spec import validate

log = logging.getLogger(__name__)

LEADER_KEY = "leader"
MAX_MOCK_FACTOR = 10.0
STALE_TICK_S = 10.0  # admin status reports scheduler_stale when the last tick is older than this
DEPOSED: dict[str, Any] = {"ok": False, "status": 503, "error": "broker is being replaced; retry"}
NOT_DURABLE: dict[str, Any] = {
    "ok": False,
    "status": 503,
    "error": "broker could not persist the change (state volume commit failed); retry",
}
# The leader's heartbeat in the state KV ({epoch, unix}, written at most every ALIVE_EVERY_S after a
# tick): a restarted broker records it as `prev_alive_ts`, so the export measures the outage from
# the old broker's last sign of life rather than its last event (INFRA-3).
ALIVE_KEY = "alive"
ALIVE_EVERY_S = 10.0
# Ops that change state: their answer waits for the Volume commit (BrokerService._durable).
MUTATING_AGENT_OPS = frozenset({"submit", "cancel", "final_set", "final_clear"})
MUTATING_ADMIN_OPS = frozenset(
    {
        "create_episode",
        "close_episode",
        "submit",
        "cancel",
        "set_references",
        "set_capacity",
        "note",
    }
)
Envelope = dict[str, Any]


def require_production_app(running_app_id: str | None, deployed_app_id: str | None) -> None:
    """Refuse to lead unless this container belongs to the deployed production app.

    The broker's state lives in named Dicts and a Volume shared by every app that uses the same
    names, and a new broker claims leadership on start, deposing the production broker. So
    `modal serve` / `modal run` of modal_app.py, `with app.run()`, or a copy deployed under another
    name must fail in their own container instead. Ephemeral apps are not found by name, and the
    deployed app keeps its id across redeploys.
    """
    if running_app_id is None or running_app_id != deployed_app_id:
        raise RuntimeError(
            f"broker refuses to start in app {running_app_id}: only the deployed production app "
            f"({deployed_app_id}) may lead the shared state; dev apps need their own Dict/Volume "
            "names (notes/modal_ops.md)"
        )


def task_limits(environ: Mapping[str, str]) -> dict[str, TaskLimit]:
    """The broker's task limits: the defaults, with the mincap cap and its reference set from the
    frozen protocol when the deploy passed them (V2_CAP_ENV, V2_CAP_NAME_ENV; see
    modal_app.broker_env). Mincap deltas pair against the cap's reference set, so a cap without
    its name is refused rather than silently paired against the baseline."""
    tasks = dict(DEFAULT_TASKS)
    cap = environ.get(V2_CAP_ENV)
    if cap:
        params = int(cap)
        if params <= 0:
            raise ValueError(f"{V2_CAP_ENV} must be a positive parameter count, got {cap!r}")
        name = environ.get(V2_CAP_NAME_ENV)
        if not name:
            raise ValueError(f"{V2_CAP_ENV} is set but {V2_CAP_NAME_ENV} (its reference) is not")
        tasks["mincap"] = TaskLimit(params, inclusive=True, reference=name)
    return tasks


def check_capacity(payload: Mapping[str, Any]) -> str | None:
    """Why a set_capacity request exceeds what the deployed functions can run, or None: more GPU
    slots than gpu_job's max_containers would queue jobs inside Modal (counted as running and
    charged as starved), and likewise for mock slots and mock_job (INFRA-4)."""
    for field, limit in (("gpus", MAX_GPU_CONTAINERS), ("mock_slots", MAX_MOCK_CONTAINERS)):
        value = payload.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value > limit:
            return f"{field} {value} exceeds the deployed function's max_containers ({limit})"
    return None


def check_meta(meta: object) -> str | None:
    """Why an episode's meta cannot be routed, or None."""
    if not isinstance(meta, dict):
        return None
    kind = meta.get("executor", "gpu")
    if kind not in JOB_KINDS:
        return f"meta.executor must be one of {list(JOB_KINDS)}"
    factor = meta.get("mock_factor", 1.0)
    if not isinstance(factor, int | float) or isinstance(factor, bool):
        return "meta.mock_factor must be a number"
    if not 0 < factor <= MAX_MOCK_FACTOR:
        return f"meta.mock_factor must be in (0, {MAX_MOCK_FACTOR}]"
    return None


class EpisodeRouter:
    """Which job function runs a job: its episode's meta.executor. Meta never changes, so each
    episode is looked up once (via the broker's admin `list`)."""

    def __init__(self) -> None:
        self._broker: Broker | None = None
        self._cache: dict[str, tuple[JobKind, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def bind(self, broker: Broker) -> None:
        self._broker = broker

    def __call__(self, payload: dict[str, Any]) -> tuple[JobKind, dict[str, Any]]:
        episode_id = str(payload["episode_id"])
        if episode_id == ADMIN_EPISODE:
            return "gpu", {}
        with self._lock:
            cached = self._cache.get(episode_id)
        if cached is None:
            cached = self._lookup(episode_id)
            with self._lock:
                self._cache[episode_id] = cached
        return cached

    def _lookup(self, episode_id: str) -> tuple[JobKind, dict[str, Any]]:
        if self._broker is None:
            raise RuntimeError("EpisodeRouter used before bind()")
        envelope = self._broker.admin_op("list", {})
        if not envelope["ok"]:
            raise RuntimeError(f"episode lookup failed: {envelope['error']}")
        for episode in envelope["result"]["episodes"]:
            if episode["episode_id"] == episode_id:
                meta = episode.get("meta") or {}
                if meta.get("executor") == "mock":
                    return "mock", {"mock_factor": float(meta.get("mock_factor", 1.0))}
                return "gpu", {}
        raise RuntimeError(f"unknown episode {episode_id}")


class GatewayLogReader:
    """The gateway's per-episode call records (a Volume this container reloads at most every
    `min_interval_s`): export summaries and the running spend of open episodes (SEC-9)."""

    def __init__(
        self,
        directory: str | Path,
        reload: Callable[[], None],
        min_interval_s: float = 5.0,
        window_s: float = RATE_WINDOW_S,
    ) -> None:
        self.directory = Path(directory)
        self._reload = reload
        self._min_interval_s = min_interval_s
        self._last_reload = float("-inf")
        self._lock = threading.Lock()
        self.monitor = SpendMonitor(self.directory, window_s)

    def _refresh(self) -> None:
        with self._lock:
            if time.monotonic() - self._last_reload >= self._min_interval_s:
                try:
                    self._reload()
                    self._last_reload = time.monotonic()
                except Exception:
                    log.warning("gateway log volume reload failed", exc_info=True)

    def summary(
        self,
        episode_id: str,
        deadline_unix: float | None = None,
        harness_uas: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Totals, record count, peak rates and time lost to failed calls up to `deadline_unix`
        (the earlier of the deadline and the close) of one episode (the export's `gateway`)."""
        self._refresh()
        records = read_records(self.directory, episode_id)
        return export_summary(records, self.monitor.window_s, deadline_unix, harness_uas)

    def spend(self, episode_ids: list[str], now: float) -> dict[str, dict[str, Any]]:
        """Running totals and recent rates per episode (admin status `spend`)."""
        self._refresh()
        return {episode_id: self.monitor.view(episode_id, now) for episode_id in episode_ids}


@dataclass
class LoopStatus:
    owner: str
    epoch: int
    ticks: int = 0
    tick_errors: int = 0
    last_tick_unix: float | None = None
    commits: int = 0
    last_commit_unix: float | None = None
    deposed: bool = False
    started_unix: float | None = None  # when the scheduler loop was built


class BrokerService:
    def __init__(
        self,
        broker: Broker,
        fence: KVLeaderFence,
        store: SegmentedEventStore,
        *,
        owner: str,
        commit: Callable[[], None],
        gateway_logs: GatewayLogReader | None = None,
        on_deposed: Callable[[], None] | None = None,
        alive_kv: KV | None = None,
        tick_s: float = 1.0,
        commit_s: float = 5.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.broker = broker
        self.fence = fence
        self.store = store
        self.status = LoopStatus(owner=owner, epoch=fence.epoch, started_unix=clock())
        self.code = code_hashes()  # of the code this process runs (the deployed package mount)
        self._commit = commit
        self._gateway_logs = gateway_logs
        self._on_deposed = on_deposed
        self._tick_s = tick_s
        self._commit_s = commit_s
        self._clock = clock
        self._committed = 0  # store.appends at the last commit
        self._commit_lock = threading.Lock()  # one Volume commit at a time (group commit)
        self._alive_kv = alive_kv
        self._alive_written: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def build(
        cls,
        *,
        backend: CallBackend,
        state_kv: KV,
        keys_kv: KV,
        progress_kv: ProgressKV,
        state_dir: str | Path,
        owner: str,
        commit: Callable[[], None],
        gateway_logs: GatewayLogReader | None = None,
        config: BrokerConfig | None = None,
        on_deposed: Callable[[], None] | None = None,
        tick_s: float = 1.0,
        commit_s: float = 5.0,
        clock: Callable[[], float] = time.time,
        job_files: JobFiles | None = None,
    ) -> BrokerService:
        events_dir = Path(state_dir) / "events"
        alive = state_kv.get(ALIVE_KEY)  # the previous leader's last heartbeat
        prev_alive_ts = float(alive["unix"]) if isinstance(alive, dict) else None
        _raise_epoch_floor(
            state_kv, max(segments(events_dir), default=0) if events_dir.exists() else 0
        )
        fence = KVLeaderFence(state_kv, owner, LEADER_KEY)
        store = SegmentedEventStore(events_dir, fence.epoch)
        router = EpisodeRouter()
        broker = Broker(
            validate=validate,
            executor=ModalExecutor(backend, progress_kv, router),
            config=config or BrokerConfig(job_timeout_s=JOB_TIMEOUT_S),
            store=store,
            keys=KeyRegistry(keys_kv),
            mirror=state_kv,
            fence=fence,
            clock=clock,
            prev_alive_ts=prev_alive_ts,
            files=job_files,
        )
        router.bind(broker)
        log.info(
            "broker %s leads with epoch %d (%d events replayed)", owner, fence.epoch, _n(broker)
        )
        service = cls(
            broker,
            fence,
            store,
            owner=owner,
            commit=commit,
            gateway_logs=gateway_logs,
            on_deposed=on_deposed,
            alive_kv=state_kv,
            tick_s=tick_s,
            commit_s=commit_s,
            clock=clock,
        )
        service.commit(force=True)  # persist the copied segment right away
        return service

    # ---- scheduler loop -------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="broker-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(30)
        if not self.status.deposed:
            self.commit(force=True)

    def step(self) -> bool:
        """One loop iteration: tick while leading, then commit if due. False once deposed."""
        if self.status.deposed:
            return False
        try:
            leading = self.fence.is_leader()
        except Exception:
            log.warning("leadership check failed; skipping this tick", exc_info=True)
            self.status.tick_errors += 1
            self.commit()  # our own segment: committing it is safe even if we were deposed
            return True
        if not leading:
            self.store.depose()
            self.status.deposed = True
            log.warning("epoch %d was deposed by a newer broker; stopping", self.fence.epoch)
            if self._on_deposed is not None:
                try:
                    self._on_deposed()
                except Exception:
                    log.exception("on_deposed callback failed")
            return False
        try:
            self.broker.tick()
            self.status.ticks += 1
            self.status.last_tick_unix = self._clock()
        except Exception:
            log.exception("broker tick failed")
            self.status.tick_errors += 1
        else:
            self._heartbeat()
        self.commit()
        return True

    def _heartbeat(self) -> None:
        now = self._clock()
        if self._alive_kv is None or (
            self._alive_written is not None and now - self._alive_written < ALIVE_EVERY_S
        ):
            return
        try:
            self._alive_kv.put(ALIVE_KEY, {"epoch": self.fence.epoch, "unix": now})
            self._alive_written = now
        except Exception:
            log.warning("heartbeat write failed", exc_info=True)

    def commit(self, *, force: bool = False) -> None:
        """Commit the state Volume if events were appended (at most every commit_s)."""
        last = self.status.last_commit_unix
        if force or last is None or self._clock() - last >= self._commit_s:
            self._commit_through(self.store.appends, force=force)

    def _commit_through(self, target: int, *, force: bool = False) -> bool:
        """Make the first `target` appends durable (one commit covers every op waiting on it).
        False if the Volume commit failed."""
        with self._commit_lock:
            if self._committed >= target and not force:
                return True
            appends = self.store.appends
            try:
                self._commit()
            except Exception:
                log.warning("state volume commit failed; retrying later", exc_info=True)
                return False
            self._committed = appends
            self.status.commits += 1
            self.status.last_commit_unix = self._clock()
            return True

    def _durable(
        self, op: str, envelope: Envelope, before: int, mutating: frozenset[str]
    ) -> Envelope:
        """INFRA-2: an op that changed state answers only after its events are committed, so a
        broker crash cannot lose a submit, final or episode the caller was told succeeded. A
        failed commit answers 503 (every mutating op is idempotent on retry: submits dedup,
        create_episode has its idempotency key, final_set/final_clear/cancel/close repeat
        harmlessly)."""
        after = self.store.appends
        if not envelope["ok"] or (after == before and op not in mutating):
            return envelope
        if self._commit_through(after):
            return envelope
        return dict(NOT_DURABLE)

    def _loop(self) -> None:
        while not self._stop.wait(self._tick_s):
            try:
                if not self.step():
                    return
            except Exception:  # never let the loop thread die silently (scheduler_stale)
                log.exception("broker loop step failed")
                self.status.tick_errors += 1

    # ---- RPC surface ----------------------------------------------------------------------

    def agent_op(self, episode_id: str, op: str, payload: Any = None) -> Envelope:
        if self.status.deposed:
            return dict(DEPOSED)
        before = self.store.appends
        envelope = self.broker.agent_op(episode_id, op, payload)
        return self._durable(op, envelope, before, MUTATING_AGENT_OPS)

    def admin_op(self, op: str, payload: Any = None) -> Envelope:
        if self.status.deposed:
            return dict(DEPOSED)
        if op == "create_episode" and isinstance(payload, Mapping):
            problem = check_meta(payload.get("meta"))
            if problem is not None:
                return {"ok": False, "status": 400, "error": problem}
        if op == "set_capacity" and isinstance(payload, Mapping):
            problem = check_capacity(payload)
            if problem is not None:
                return {"ok": False, "status": 400, "error": problem}
        before = self.store.appends
        envelope = self._durable(op, self.broker.admin_op(op, payload), before, MUTATING_ADMIN_OPS)
        if not envelope["ok"]:
            return envelope
        result = envelope["result"]
        if op == "status":
            result["service"] = self.describe()
            if self._gateway_logs is not None:
                try:
                    result["spend"] = self._gateway_logs.spend(
                        list(result.get("open_episodes") or []), self._clock()
                    )
                except Exception:  # monitoring must never cost the status answer
                    log.warning("spend summary failed", exc_info=True)
            result.setdefault(
                "tasks",
                {
                    name: {
                        "max_params": limit.max_params,
                        "inclusive": limit.inclusive,
                        "reference": limit.reference,
                    }
                    for name, limit in self.broker.config.tasks.items()
                },
            )
        elif op == "export":
            episode = result["episode"]
            if episode["episode_id"] != ADMIN_EPISODE:
                end, uas = export_window(episode)
                if self._gateway_logs is not None:
                    result["gateway"] = self._gateway_logs.summary(episode["episode_id"], end, uas)
                result.setdefault("stats", {}).update(self._gateway_outages(episode))
        return envelope

    def _gateway_outages(self, episode: Mapping[str, Any]) -> dict[str, Any]:
        """The gateway's restarts and downtime in the episode's window (start to the earliest of
        deadline, close and now), from its start records in the state KV (faults-r1 F3)."""
        start = utc_unix(episode.get("started_utc"))
        ends = [utc_unix(episode.get(k)) for k in ("deadline_utc", "closed_utc")]
        until = min([t for t in ends if t is not None] + [self._clock()])
        try:
            starts = self._alive_kv.get(GATEWAY_STARTS_KEY) if self._alive_kv is not None else None
        except Exception:
            log.warning("reading the gateway's start records failed", exc_info=True)
            return {"gateway_restarts": None, "gateway_downtime_s": None}
        if start is None:
            return {"gateway_restarts": [], "gateway_downtime_s": 0.0}
        return gateway_outages(starts if isinstance(starts, list) else [], start, until)

    def describe(self) -> dict[str, Any]:
        now = self._clock()
        last_tick = self.status.last_tick_unix
        since = last_tick if last_tick is not None else self.status.started_unix
        stale = self.status.deposed or (since is not None and now - since > STALE_TICK_S)
        status = asdict(self.status)
        for name in ("last_tick_unix", "last_commit_unix", "started_unix"):
            status[name.replace("_unix", "_utc")] = utc_iso(status.pop(name))
        return status | {
            "appends": self.store.appends,
            "segment": self.store.path.name,
            "tick_age_s": None if last_tick is None else round(now - last_tick, 1),
            "scheduler_stale": stale,
            "code": dict(self.code),
        }


def _raise_epoch_floor(kv: KV, floor: int) -> None:
    """Make the next leadership claim newer than every event-log segment (the KV entry may have
    expired while the app was idle)."""
    current = kv.get(LEADER_KEY)
    epoch = int(current["epoch"]) if isinstance(current, dict) else 0
    if epoch < floor:
        log.warning(
            "leader epoch %d in the KV is behind the event log (%d); raising it", epoch, floor
        )
        kv.put(LEADER_KEY, {"owner": "event-log-floor", "epoch": floor})


def _n(broker: Broker) -> int:
    envelope = broker.admin_op("status", {})
    return int(envelope["result"]["n_events"]) if envelope["ok"] else -1
