"""Runtime pieces of the deployed Modal app "nasbench" (declared in `nasbench/modal_app.py`).

| module | image | contents |
|---|---|---|
| `names.py` | all | app, Dict, Volume and function names; job time limits; KV key formats |
| `jobs.py` | GPU (Python 3.10) | `run_job`: the body shared by gpu_job and mock_job |
| `mock.py` | service | synthetic curves interpolated from recorded runs (mock_job) |
| `executor.py` | service | `ModalExecutor`: the broker's Executor over FunctionCalls |
| `eventlog.py` | service | `SegmentedEventStore`: the broker's fenced JSONL event log |
| `service.py` | service | `BrokerService`: broker + scheduler loop + volume commits |
| `gateway_server.py` | service | Modal adapters for the gateway and its in-container server |
| `provenance.py` | all | hashes of the running code by component (`admin status` `service.code`) |
| `egress_probe.py` | Harbor host | acceptance test of the agent sandbox's network egress (SEC-1) |

Everything here except the thin Modal adapters is plain Python and is tested on CPU without Modal.
`names.py`, `jobs.py` and `mock.py` stay Python 3.10 compatible and stdlib-only (the GPU image).
"""
