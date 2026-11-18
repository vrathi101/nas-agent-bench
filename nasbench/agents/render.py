"""Render a concrete Harbor task directory for one batch, then leak-scan it (CLI:
scripts/render_task.py).

Output (`<out>/<task>/`): task.toml (gateway host, episode length, agent user), instruction.md
(TASK.md text with the per-episode deadline left as a token the agent fills in), tests/test.sh,
and a minimal Docker build context in environment/: the Dockerfile, the `nas` CLI, the
`nasbench_spec` / `nasbench_client` modules, and /work (docs, reference code, train data and
tokenizer; never the held-out split). Prints a JSON summary with content hashes.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2

from nasbench.agents import leak
from nasbench.agents.batch import BatchConfig, TaskText
from nasbench.agents.episode import DEADLINE_TOKEN
from nasbench.scoring import plan
from nasbench.task import spec

REPO = Path(__file__).resolve().parents[2]
DESCRIPTIONS = {
    "minparams": "Fewest parameters at held-out loss no meaningfully worse than a 27.1M baseline.",
    "mincap": "Lowest held-out loss under a parameter cap.",
}
# Harbor's agent timeout = wallclock + this. The agent closes its episode at the deadline; the
# slack covers the close and log collection, and stays below the sandbox lifetime (wallclock +
# 30 min, DESIGN section 8; matrix.SANDBOX_SLACK_S) so the sandbox outlives the agent.
AGENT_TIMEOUT_SLACK_S = 900
DATA_FILES = ("train.json", "tokenizer.json")
EXAMPLE_DOCS = ("cli_session.md", "spec_examples.md")  # docs/examples/, shipped to every task


@dataclass(frozen=True)
class Sources:
    """Where the rendered task's files come from (overridable for tests)."""

    repo: Path = REPO
    data_dir: Path = REPO / "data"
    upstream: Path = REPO / "upstream" / "nas-alpaca"

    @property
    def shared(self) -> Path:
        return self.repo / "harbor_tasks" / "_shared"


class RenderError(RuntimeError):
    """The task cannot be rendered as configured."""


class LeakError(RenderError):
    """The rendered task contains a forbidden string."""


def format_duration(seconds: int) -> str:
    if seconds % 3600 == 0:
        hours = seconds // 3600
        return f"{hours} hour" if hours == 1 else f"{hours} hours"
    if seconds >= 3600 and seconds % 360 == 0:
        return f"{seconds / 3600:g} hours"
    return f"{round(seconds / 60)} minutes"


def rule_texts(rule_path: Path) -> tuple[str, str]:
    """A rule file's two paragraphs: the pass rule (TASK.md Scoring item 3) and how its quantile
    changes with k ranked candidates (item 4, which states the 1 - 0.05/k level once; the rule
    text repeated it until the 2026-11-16 integration)."""
    rule, _, with_k = rule_path.read_text().strip().partition("\n\n")
    if not rule.strip() or not with_k.strip() or "\n\n" in with_k:
        raise RenderError(f"{rule_path}: needs the rule, a blank line, then its k-candidate text")
    return rule.strip(), with_k.strip()


def template_vars(config: BatchConfig, sources: Sources, text: TaskText) -> dict[str, Any]:
    rule, rule_k = rule_texts(sources.shared / "rules" / f"{text.rule}.md")
    return {
        **text.model_dump(exclude={"placeholder"}),
        "test_rule": rule,
        "test_rule_k": rule_k,
        "duration": format_duration(config.wallclock_sec),
        "deadline_utc": DEADLINE_TOKEN,
        "slots": config.slots,
        # "1 GPU slot" / "There is 1 GPU slot" (singular for one slot, 2026-11-16 integration)
        "slot_s": "" if config.slots == 1 else "s",
        "slots_are": "is" if config.slots == 1 else "are",
        "task": config.task,
        "description": DESCRIPTIONS[config.task],
        "batch": config.batch,
        "wallclock_sec": config.wallclock_sec,
        "agent_timeout_sec": config.wallclock_sec + AGENT_TIMEOUT_SLACK_S,
    }


def render_template(path: Path, variables: dict[str, Any]) -> str:
    env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True)
    return env.from_string(path.read_text()).render(**variables)


def example_files(config: BatchConfig, text: TaskText) -> list[str]:
    """The files of docs/examples/ a task ships: the example session and spec examples the docs
    point to (moved out of CLI.md / SPEC.md so the two fit one observation with room), the
    baseline and syntax tour, and mincap's cap reference."""
    names = [*EXAMPLE_DOCS, "baseline.json", "syntax_tour.json"]
    if config.task == "mincap":
        names.append(f"{text.cap_name}.json")
    return names


def check_cap_example(text: TaskText, sources: Sources) -> None:
    """mincap: the example agents get as the cap reference (`docs/examples/<cap_name>.json`,
    written by scripts/gen_spec_docs.py) must be the calibrated plain model at exactly the stated
    cap, so TASK.md, the example and the broker's reference set agree (QUAL-3: plain_d192, or the
    plain_d128 fallback if calibration moves the cap)."""
    name = text.cap_name
    path = sources.shared / "docs" / "examples" / f"{name}.json"
    if name is None or text.cap_params is None:
        raise RenderError("mincap needs cap_name and cap_params")
    if not path.exists():
        raise RenderError(f"no example for the V2 cap {name!r}: {path} (scripts/gen_spec_docs.py)")
    report = spec.validate(json.loads(path.read_text()))
    stated = int(text.cap_params.replace(",", ""))
    if not report["ok"] or report["params"] != stated:
        raise RenderError(
            f"{path.name}: {report['params']:,} params (ok={report['ok']}), TASK.md cap {stated:,}"
        )
    planned = plan.calibration_specs().get(name)
    if planned is not None and spec.validate(planned)["spec_hash"] != report["spec_hash"]:
        raise RenderError(f"{path.name} is not the calibrated {name} spec")


_EXAMPLE_ROW = re.compile(r"^\| `(?P<file>[\w.-]+\.json)` \|.*\n", re.MULTILINE)
_EXAMPLE_NOTE = re.compile(r" ?`(?P<file>[\w.-]+\.json)` \(given for some tasks\)[^.]*\.")


def task_spec_doc(text: str, shipped: list[str]) -> str:
    """SPEC.md for one task: drop the example-table rows and "(given for some tasks)" notes of
    example files this task does not ship (minparams agents never see the plain cap model)."""

    def keep(match: re.Match[str]) -> str:
        return match.group(0) if match.group("file") in shipped else ""

    return _EXAMPLE_NOTE.sub(keep, _EXAMPLE_ROW.sub(keep, text))


def stage_build_context(
    config: BatchConfig, env_dir: Path, sources: Sources, text: TaskText
) -> None:
    repo, shared = sources.repo, sources.shared
    dockerfile = (shared / "environment" / "Dockerfile").read_text()
    if config.exploratory:
        dockerfile += (shared / "environment" / "Dockerfile.exploratory").read_text()
    (env_dir / "Dockerfile").write_text(dockerfile)
    shutil.copy2(repo / "nasbench" / "cli" / "nas.py", env_dir / "nas.py")
    shutil.copy2(repo / "nasbench" / "cli" / "client.py", env_dir / "nasbench_client.py")
    shutil.copy2(repo / "nasbench" / "task" / "spec.py", env_dir / "nasbench_spec.py")
    work = env_dir / "work"
    (work / "docs" / "examples").mkdir(parents=True)
    (work / "reference").mkdir()
    (work / "data").mkdir()
    shutil.copy2(shared / "environment" / "work.gitignore", work / ".gitignore")
    spec_doc = task_spec_doc((shared / "docs" / "SPEC.md").read_text(), example_files(config, text))
    (work / "docs" / "SPEC.md").write_text(spec_doc)
    shutil.copy2(shared / "docs" / "CLI.md", work / "docs" / "CLI.md")
    for name in example_files(config, text):
        shutil.copy2(shared / "docs" / "examples" / name, work / "docs" / "examples" / name)
    for source in sorted((repo / "nasbench" / "task").glob("*.py")):
        if source.name != "__init__.py":
            shutil.copy2(source, work / "reference" / source.name)
    for name in DATA_FILES:
        shutil.copy2(sources.data_dir / name, work / "data" / name)


def tree_sha256(root: Path) -> str:
    """Hash of every file's relative path and content under `root`."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(
    config: BatchConfig, out_root: Path, text: TaskText, sources: Sources = Sources()
) -> dict[str, Any]:
    """Render `<out_root>/<task>` (replacing it) with TASK.md's numbers from `text`
    (`batch.resolve_text`) and return its summary; raises RenderError (LeakError if the leak scan
    finds anything)."""
    if text.missing_for(config.task):
        raise RenderError(f"{config.task} needs {text.missing_for(config.task)} in the task text")
    if config.task == "mincap":
        check_cap_example(text, sources)
    shared = sources.shared
    task_dir = out_root / config.task
    if task_dir.exists():
        shutil.rmtree(task_dir)
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir()
    variables = template_vars(config, sources, text)
    (task_dir / "task.toml").write_text(render_template(shared / "task.toml.j2", variables))
    template = sources.repo / "harbor_tasks" / config.task / "instruction.md.j2"
    (task_dir / "instruction.md").write_text(render_template(template, variables))
    shutil.copy2(shared / "tests" / "test.sh", task_dir / "tests" / "test.sh")
    stage_build_context(config, task_dir / "environment", sources, text)

    hits = leak.scan(task_dir, leak.upstream_patterns(sources.upstream).for_task(config.task))
    if hits:
        raise LeakError("\n".join(str(hit) for hit in hits))
    env_dir = task_dir / "environment"
    return {
        "task_dir": str(task_dir),
        "task": config.task,
        "gateway_host": config.gateway_host,
        "egress": config.egress,
        "instruction_sha256": file_sha256(task_dir / "instruction.md"),
        "task_toml_sha256": file_sha256(task_dir / "task.toml"),
        "rule_sha256": file_sha256(shared / "rules" / f"{text.rule}.md"),
        "dockerfile_sha256": file_sha256(env_dir / "Dockerfile"),
        "nas_cli_sha256": file_sha256(env_dir / "nas.py"),
        "build_context_sha256": tree_sha256(env_dir),
    }
