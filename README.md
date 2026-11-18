# nas-agent-bench

A benchmark for LLMs acting as autonomous ML-research agents. The task comes from Anish
Lakkapragada's [nas-alpaca](https://github.com/anish-lakkapragada/nas-alpaca) experiment, hardened
into a scored benchmark.

Each agent gets 10 hours and 1 H100. It must shrink a 27,144,960-parameter GPT-style model trained
on Stanford Alpaca, changing only the architecture. Its held-out loss must stay within +0.01 nats
of the baseline, measured on 20 fresh seeds the agent never sees. Every model runs through the same
harness: Harbor with the Terminus-2 agent, an LLM gateway, a GPU job broker and an egress proxy,
all on Modal.

## Results

[`results/openai/`](results/openai/README.md) has 17 OpenAI models, two 10-hour runs each: the
ranking, a chart, what we learned, cost and caveats. Every run includes its submitted
architectures, scores, the agent's full transcript and every training job. The best mean was
gpt-6.2-astra: 12.53M parameters, down from 27.14M.

## Layout

| path | what |
|---|---|
| `nasbench/` | the harness: frozen training core (`task/`), GPU job broker, LLM gateway, the agent's `nas` CLI, Harbor agents (`agents/`), scoring, model roster (`roster.toml`), Modal app (`modal_app.py`) |
| `harbor_tasks/` | Harbor task templates (`minparams`, `mincap`) and the text the agent sees |
| `scripts/` | entry points: `deploy.py`, `run_matrix.py`, `void_check.py`, `fairness_check.py`, `score.py`, `report.py`, calibration and roster tools |
| `batches/openai/` | the batch files of the four 10-hour batches behind the results |
| `data/` | Stanford Alpaca splits and the tokenizer used by the trainer |
| `results/calibration/` | baseline calibration runs, reference runs, and `FROZEN_PROTOCOL.json` (the scoring rules, batch settings and harness fingerprint) |
| `results/openai/` | the results |
| `repro/results/` | recorded training runs: the anchors of the mock GPU job (`nasbench/modal_support/mock.py`) and the parity evidence `FROZEN_PROTOCOL.json` cites |
| `tests/` | CPU test suite (`uv run pytest -q`) |

Code comments sometimes cite design notes (`DESIGN.md`, `notes/...`). Those notes are not part of
this repository.

## Running it

You need:

- a Modal account;
- the provider API keys `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `OPENROUTER_API_KEY` in your
  environment (`scripts/deploy.py` refuses to deploy without all three; they become a Modal secret
  on the gateway only);
- a clone of the upstream nas-alpaca repository at `upstream/nas-alpaca` (git-ignored): the task
  renderer and its leak scan read its proposals, and some tests need it;
- your Modal workspace in place of `your-workspace` in the batch files' `gateway_url` and in
  `CANARY_HOST` in `nasbench/modal_support/egress.py` (a host the egress acceptance test must not
  reach);
- enough free H100 slots in the deployed GPU pool for a whole batch: the batch files in
  `batches/openai/` start all their episodes at once (`all_at_once`, 8 or 13 H100s).

```bash
git clone https://github.com/anish-lakkapragada/nas-alpaca upstream/nas-alpaca
git -C upstream/nas-alpaca checkout 8e593f9
uv sync --frozen
uv run python scripts/deploy.py               # deploys the Modal app "nasbench"; keys become a Modal secret
uv run python scripts/deploy.py --status      # health check of the deployed gateway and broker
# copy a file from batches/openai/, set gateway_url to your deployment's gateway endpoint
# (https://<workspace>--nasbench-gateway.<region>.modal.run) and pick the models (cells)
uv run python scripts/run_matrix.py my_batch.toml --dry-run
uv run python scripts/run_matrix.py my_batch.toml
# after the batch closes
uv run python scripts/void_check.py my_batch --local
uv run python scripts/fairness_check.py status my_batch
uv run python scripts/score.py my_batch --admin modal --plan
uv run python scripts/score.py my_batch --admin modal
uv run python scripts/report.py results/scores/my_batch.jsonl --out results/reports/my_batch
```

Each command's `--help` and module docstring give the details.

## Harness version

The scored runs used git tags `bench-openai-v1` and `bench-openai-v1.1` (v1 plus a Ctrl-C fix in the
`nas` CLI and two added models) of the original repository. `results/calibration/FROZEN_PROTOCOL.json` records that harness's fingerprint:
byte hashes of the code, the roster and the agent-facing texts. This repository has the v1.1 harness
with edits made for publication. Comments, docstrings, some messages and roster notes were reworded.
The provider-key checks in `scripts/deploy.py` and in the gateway now treat any value containing
`://` as an unresolved secret reference. Placeholders replace the Modal workspace name.

The training core (`nasbench/task/`) is unchanged. The fairness checker
(`nasbench/scoring/fairness.py`) differs from the one that produced the stored checks only in one
reworded docstring line. Its code is the same, but every stored `score.json` records the original
file hash as `checker_sha256`, so the checker's hash in this checkout no longer matches it.
The fingerprint hashes bytes, so `scripts/freeze_check.py` also reports this checkout as a
different harness version. The git tags are also not in this repository, so the tests that check
the recorded versions against them (`tests/test_roster_additions.py`, `tests/test_v11_cli_fix.py`)
are skipped here, as are the tests that need the upstream clone when it is missing.
