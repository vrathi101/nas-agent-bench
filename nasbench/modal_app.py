"""The deployed Modal app "nasbench" (DESIGN sections 5-6): images, gpu_job, mock_job, the
Broker class and the gateway web server.

    uv run python scripts/deploy.py     # see notes/modal_ops.md; never mid-episode

This module is imported in every container, including the Python 3.10 GPU image, so at import
time it uses only the standard library, `modal` and `nasbench.modal_support.names`; everything
else is imported inside the function bodies. Logic lives in `nasbench/modal_support/`.

Never `modal serve` / `modal run` this module or deploy a copy of it under another name: the
Dicts and Volumes are shared by name, and the broker refuses to lead from any app but the
deployed "nasbench" (notes/modal_ops.md).
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import modal

from nasbench.modal_support.names import (
    APP_NAME,
    BROKER_CLASS,
    BROKER_MAX_INPUTS,
    GATEWAY_LABEL,
    GATEWAY_LOGS_DIR,
    GATEWAY_LOGS_VOLUME,
    JOB_TIMEOUT_S,
    JOBS_DIR,
    JOBS_VOLUME,
    KEYS_DICT,
    MAX_GPU_CONTAINERS,
    MAX_MOCK_CONTAINERS,
    MOCK_CURVES_DIR,
    PROGRESS_DICT,
    STATE_DICT,
    STATE_DIR,
    STATE_VOLUME,
    V2_CAP_ENV,
    V2_CAP_NAME_ENV,
)

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "results" / "calibration" / "FROZEN_PROTOCOL.json"
PROVIDER_KEYS = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"]
GATEWAY_PORT = 8000
VOLUME_V2 = 2
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# GPU jobs: the recorded environment (Python 3.10, torch 2.7.0 + CUDA 12.8, triton 3.3.0, numpy
# 1.26.4, tokenizers 0.22.2; repro/modal_repro.py) plus the data, verified against its pinned
# hashes and pre-tokenized at build time. The task code itself arrives with the `nasbench` package
# mount, and every RunResult records its hash (env.task_code_hash).
_build_dir = "/opt/nasbench-data"
_cache_validation = (
    "from pathlib import Path; from nasbench.task.data import load_examples; "
    'load_examples(Path("/root/data"), "validation")'
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("gcc")  # Triton compiles its CUDA launcher stubs with a host C compiler
    .uv_pip_install("torch==2.7.0", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("triton==3.3.0", "numpy==1.26.4", "tokenizers==0.22.2")
    .env({"OMP_NUM_THREADS": "4"})  # the reference trainer's --cpu-threads 4
    .add_local_dir(REPO / "data", "/root/data", copy=True, ignore=["cache"])
    .add_local_file(REPO / "nasbench/__init__.py", f"{_build_dir}/nasbench/__init__.py", copy=True)
    .add_local_file(
        REPO / "nasbench/task/__init__.py", f"{_build_dir}/nasbench/task/__init__.py", copy=True
    )
    .add_local_file(
        REPO / "nasbench/task/data.py", f"{_build_dir}/nasbench/task/data.py", copy=True
    )
    .run_commands(
        f"cd {_build_dir} && python -m nasbench.task.data verify /root/data --heldout",
        f"cd {_build_dir} && python -m nasbench.task.data cache /root/data",
        f"cd {_build_dir} && python -c '{_cache_validation}'",
    )
)

# Broker, gateway and mock jobs.
service_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi==0.162.5",
        "starlette==1.10.0",
        "uvicorn[standard]==0.54.0",
        "httpx==0.28.1",
        "websockets==15.0.1",
        "pydantic==2.14.3",
    )
    .add_local_dir(
        REPO / "repro/results",
        MOCK_CURVES_DIR,
        ignore=~modal.FilePatternMatcher(
            "*/heldout.json", "*/train/log.jsonl", "*/train/summary.json", "*/train/config.json"
        ),
    )
)

app = modal.App(APP_NAME, tags={"project": "nasbench"})
state_dict = modal.Dict.from_name(STATE_DICT, create_if_missing=True)
keys_dict = modal.Dict.from_name(KEYS_DICT, create_if_missing=True)
progress_dict = modal.Dict.from_name(PROGRESS_DICT, create_if_missing=True)
state_volume = modal.Volume.from_name(STATE_VOLUME, create_if_missing=True, version=VOLUME_V2)
gateway_logs_volume = modal.Volume.from_name(
    GATEWAY_LOGS_VOLUME, create_if_missing=True, version=VOLUME_V2
)
# Per-job files (metrics.json, optional checkpoints): uploaded by the job functions (which do not
# mount it), read by the broker for `nas metrics` / `nas checkpoint` (names.JOBS_VOLUME).
jobs_volume = modal.Volume.from_name(JOBS_VOLUME, create_if_missing=True, version=VOLUME_V2)


def _job_files_root() -> Path:
    """Local disk for an attempt's files before they are uploaded (single-use containers)."""
    return Path(tempfile.mkdtemp(prefix="nasbench-job-files-"))


def _publish_job_files(directory: Path, rel_dir: str) -> dict[str, Any]:
    """Upload an attempt's files to the jobs Volume with the Volume API. The job functions do not
    mount the Volume: a container that mounts it right after other jobs committed to it started
    about 4 s later (notes/hardening.md "Post-e2e defaults"), and every dispatch into a freed slot
    is such a start. Returns the upload's attempts and stalled seconds."""
    from nasbench.modal_support.jobs import upload_directory

    return upload_directory(jobs_volume, directory, rel_dir)


def _provider_secret() -> modal.Secret:
    """Real provider keys, for the gateway only (deploy with ANTHROPIC_API_KEY, OPENAI_API_KEY and
    OPENROUTER_API_KEY set in the environment; never printed)."""
    if all(os.environ.get(name) for name in PROVIDER_KEYS):
        return modal.Secret.from_local_environ(PROVIDER_KEYS)
    return modal.Secret.from_dict({})  # remote containers; scripts/deploy.py refuses this case


def broker_env(protocol: Path = PROTOCOL) -> dict[str, str]:
    """The broker's deploy-time settings from the frozen protocol: the V2 cap (mincap limit) and
    the name of its reference set (what mincap deltas pair against).

    Empty before calibration is frozen, and in containers (no results/ there): the deployed
    Secret's values reach the broker as environment variables either way.
    """
    if not protocol.exists():
        return {}
    cap = json.loads(protocol.read_text())["v2"]["cap"]
    return {V2_CAP_ENV: str(int(cap["params"])), V2_CAP_NAME_ENV: str(cap["name"])}


def _broker_secret() -> modal.Secret:
    return modal.Secret.from_dict(dict(broker_env()))


def _job_labels() -> dict[str, Any]:
    return {
        "task_id": os.environ.get("MODAL_TASK_ID"),
        "function_call_id": modal.current_function_call_id(),
        "input_id": modal.current_input_id(),
        "region": os.environ.get("MODAL_REGION"),
        "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"),
    }


@app.function(
    image=gpu_image,
    gpu="H100!",  # "!": never silently upgraded to an H200 (different speed and numerics)
    cpu=8.0,
    memory=32768,
    max_containers=MAX_GPU_CONTAINERS,
    retries=0,
    single_use_containers=True,
    timeout=JOB_TIMEOUT_S,  # Modal's maximum: no job time limit but the episode deadline
)
def gpu_job(job: dict[str, Any]) -> dict[str, Any]:
    """Train one spec with the frozen recipe on one H100 (DESIGN section 4)."""
    from nasbench.modal_support.jobs import run_job, train_body, trainer_env

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    return run_job(
        job,
        train_body,
        kind="gpu",
        progress=progress_dict,
        tokens=state_dict,
        labels=_job_labels(),
        files_root=_job_files_root(),
        publish_files=_publish_job_files,
        provenance=trainer_env,
    )


@app.function(
    image=service_image,
    cpu=0.25,
    memory=512,
    max_containers=MAX_MOCK_CONTAINERS,
    retries=0,
    single_use_containers=True,
    timeout=JOB_TIMEOUT_S,
)
def mock_job(job: dict[str, Any]) -> dict[str, Any]:
    """A synthetic run on CPU for soak tests (nasbench.modal_support.mock)."""
    from nasbench.modal_support.jobs import run_job
    from nasbench.modal_support.mock import MOCK_ENV, MockTrainer

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    trainer = MockTrainer.from_recorded(Path(MOCK_CURVES_DIR))
    return run_job(
        job,
        trainer,
        kind="mock",
        progress=progress_dict,
        tokens=state_dict,
        labels=_job_labels(),
        files_root=_job_files_root(),
        publish_files=_publish_job_files,
        provenance=lambda: MOCK_ENV,
    )


@app.cls(
    image=service_image,
    secrets=[_broker_secret()],  # NASBENCH_V2_CAP_PARAMS once calibration is frozen
    volumes={
        STATE_DIR: state_volume,
        GATEWAY_LOGS_DIR: gateway_logs_volume,
        JOBS_DIR: jobs_volume,
    },
    cpu=1.0,
    memory=2048,
    min_containers=1,
    max_containers=1,
    nonpreemptible=True,
    timeout=86400,
)
@modal.concurrent(max_inputs=BROKER_MAX_INPUTS)
class Broker:
    """The broker (nasbench.modal_support.service.BrokerService); no public endpoint.

    `agent_op` is called by the gateway with the episode its key resolved to; `admin_op` by the
    operator's machine (Harbor host, calibration, scoring) with the broker's admin op names.
    """

    @modal.enter()
    def start(self) -> None:
        from modal.experimental import stop_fetching_inputs

        from nasbench.broker.core import BrokerConfig
        from nasbench.broker.files import VolumeJobFiles
        from nasbench.modal_support.executor import ModalCallBackend
        from nasbench.modal_support.names import steps_key
        from nasbench.modal_support.service import (
            BrokerService,
            GatewayLogReader,
            require_production_app,
            task_limits,
        )

        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
        # Before anything touches the shared state: only the deployed app may claim leadership.
        require_production_app(app.app_id, modal.App.lookup(APP_NAME).app_id)
        owner = f"{os.environ.get('MODAL_TASK_ID', 'local')}-{secrets.token_hex(3)}"
        self.service = BrokerService.build(
            backend=ModalCallBackend({"gpu": gpu_job, "mock": mock_job}),
            state_kv=state_dict,
            keys_kv=keys_dict,
            progress_kv=progress_dict,
            state_dir=STATE_DIR,
            owner=owner,
            commit=state_volume.commit,
            gateway_logs=GatewayLogReader(GATEWAY_LOGS_DIR, gateway_logs_volume.reload),
            config=BrokerConfig(tasks=task_limits(os.environ), job_timeout_s=JOB_TIMEOUT_S),
            job_files=VolumeJobFiles(JOBS_DIR, jobs_volume.reload, progress_dict, steps_key),
            # Deposed (a newer leader exists): drain, so min_containers=1 starts a fresh leader
            # instead of this container answering 503 until the next deploy. (A blocking
            # synchronicity wrapper at runtime; its stub types it as a coroutine function.)
            on_deposed=cast(Callable[[], None], stop_fetching_inputs),
        )
        self.service.start()

    @modal.method()
    def agent_op(
        self, episode_id: str, op: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.service.agent_op(episode_id, op, payload)

    @modal.method()
    def admin_op(self, op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.service.admin_op(op, payload)

    @modal.exit()
    def stop(self) -> None:
        self.service.stop()


@app.function(
    image=service_image,
    secrets=[_provider_secret()],
    volumes={GATEWAY_LOGS_DIR: gateway_logs_volume},
    cpu=2.0,
    memory=4096,
    min_containers=1,
    max_containers=1,  # in-flight caps, the key cache and Gemini hop tokens live in memory
    nonpreemptible=True,
    timeout=86400,
)
@modal.concurrent(max_inputs=1000)
@modal.web_server(port=GATEWAY_PORT, startup_timeout=240, label=GATEWAY_LABEL)
def gateway() -> None:
    """The LLM gateway and `nas` relay (nasbench.gateway), served by uvicorn on GATEWAY_PORT."""
    from nasbench.modal_support.gateway_server import serve

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    serve(
        port=GATEWAY_PORT,
        keys_get=keys_dict.get,
        broker_remote=modal.Cls.from_name(APP_NAME, BROKER_CLASS)().agent_op.remote,
        logs_dir=GATEWAY_LOGS_DIR,
        commit_logs=gateway_logs_volume.commit,
        state_kv=state_dict,  # the gateway's start records and heartbeat (faults-r1 F3)
    )
