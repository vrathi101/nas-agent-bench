"""The harness freeze (2026-11-16; DESIGN section 10 "Freeze", FROZEN_PROTOCOL.json
`freeze`, notes/openai_run.md): every scored batch that is compared with the OpenAI run runs the
harness at git tag `freeze.tag` (`bench-openai-v1`; since 2026-11-17 `bench-openai-v1.1`, the same
harness plus roster additions, below).

`FROZEN_PROTOCOL.json` `freeze` records what a batch of the frozen design records and
`scripts/report.py` compares (`report.version_fields` of the task and track, without the cells'
own facts, as one sha256), the code the deployed app must run (`provenance.code_hashes`), the
trainer's `task_code_hash` and the batch settings. `checkout_problems` recomputes them from this
checkout, `manifest_problems` reads them from a batch's manifest, `git_problems` compares the
checkout with the tag (`scripts/freeze_check.py` runs all three; a test runs the first, so any
change to the frozen harness fails the suite until it is frozen again as a new tag).

Roster additions (v1.1, adopted 2026-11-17; FROZEN_PROTOCOL.json
`freeze.roster_additions`, DESIGN 10 "Freeze"): a roster whose text is the frozen roster's with
whole `[[model]]` blocks inserted, every frozen entry, the header and every comment byte-identical
and in order (`roster_additions`), is the same harness for the frozen roster's models. Each such
roster is recorded (`roster_additions.versions`: its tag, the ids it adds, its `roster_sha256` and
its deployed `roster` code hash); report.py and these checks read a recorded version's hashes as
the frozen roster's (`frozen_roster_sha256`, `frozen_code`), so its batches pool with the frozen
tag's. Anything else in the roster, an unrecorded roster, or any other change to the fingerprint
is still a different harness version.

The C-c CLI fix (v1.1 too, adopted 2026-11-17; FROZEN_PROTOCOL.json
`freeze.cli_fix`, notes/ctrlc_fix.md): `nas` ends by SIGINT after C-c. It changes exactly three
fingerprint fields, recorded as (old -> new) hash pairs: version_fields_sha256 (behind it the
render's nas.py and build-context hashes, agents_code_sha256 and one added agent-facing change,
recorded field by field), agents_code_sha256 and the deployed `cli`. `frozen_cli_fields` reads a
batch's version fields as bench-openai-v1 only when they are exactly the recorded new ones (their
hash is the recorded new one, and the recorded old values put back give the frozen hash);
`frozen_code` reads the recorded new `cli` hash as the old one; `cli_fix_git_problems` checks the
pairs against the code at both tags. Any other difference still refuses.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import tomllib

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "results" / "calibration" / "FROZEN_PROTOCOL.json"
ROSTER_FILE = "nasbench/roster.toml"
# What the tag freezes (anything else, e.g. notes/ and DESIGN.md, may change after it).
FROZEN_PATHS = (
    "nasbench",
    "harbor_tasks",
    "scripts",
    "data",
    "results/calibration/FROZEN_PROTOCOL.json",
    "pyproject.toml",
    "uv.lock",
)


def canonical_sha256(value: Any) -> str:
    """sha256 of the value's canonical JSON (sorted keys, no spaces)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


# --- roster additions (v1.1) --------------------------------------------------------------------


# A `[[model]]` table header line as TOML reads it (indented, inner spaces or a trailing comment).
MODEL_HEADER = re.compile(r"\s*\[\[\s*model\s*\]\]\s*(#.*)?")


def roster_blocks(text: str) -> list[tuple[str, str]]:
    """The roster file as blocks of its exact text: ("", the header before the first `[[model]]`
    line), then (model id, block) per `[[model]]` block, which runs to the next `[[model]]` line
    (its trailing blank lines and section comments included). The blocks joined are the text.
    A header line is any line TOML reads as `[[model]]` (`MODEL_HEADER`: indented, spaced or
    commented too), so no added block can carry a second entry under an unusual header."""
    chunks: list[list[str]] = [[]]
    for line in text.splitlines(keepends=True):
        if MODEL_HEADER.fullmatch(line.rstrip("\r\n")):
            chunks.append([])
        chunks[-1].append(line)
    blocks: list[tuple[str, str]] = [("", "".join(chunks[0]))]
    for i, chunk in enumerate(chunks[1:], 1):
        body = "".join(chunk)
        try:
            models = tomllib.loads(body).get("model") or [{}]
            mid = str(models[0].get("id") or f"<block {i} without an id>")
        except tomllib.TOMLDecodeError:
            mid = f"<block {i}: not TOML>"
        blocks.append((mid, body))
    return blocks


def roster_additions(base: str, new: str) -> tuple[list[str], list[str]]:
    """(the model ids `new` adds, problems): `new` must be `base` with whole `[[model]]` blocks
    of new ids inserted, every block of `base` (header and comments included) byte-identical and
    in its order. A changed, moved, removed or duplicated entry, or a changed header, is a
    problem (anything but additions is a different harness version). The parsed rosters must
    agree: `new`'s entries are `base`'s (each equal) plus exactly the added ids."""
    old, cur = roster_blocks(base), roster_blocks(new)
    old_ids = {mid for mid, _ in old}
    added: list[str] = []
    problems: list[str] = []
    i = 0
    for mid, body in cur:
        what = f"entry {mid}" if mid else "the header"
        if i < len(old) and (mid, body) == old[i]:
            i += 1
        elif mid and mid not in old_ids and mid not in added and not mid.startswith("<"):
            added.append(mid)
        elif i < len(old) and mid == old[i][0]:
            problems.append(f"roster: {what} differs from the frozen roster's (byte for byte)")
            i += 1
        else:
            problems.append(f"roster: {what} is moved, duplicated or not a model block")
    for mid, _ in old[i:]:
        problems.append(f"roster: the frozen {f'entry {mid}' if mid else 'header'} is missing")
    return added, problems + _parsed_additions_problems(base, new, added)


def _parsed_additions_problems(base: str, new: str, added: list[str]) -> list[str]:
    """The parsed side of `roster_additions`: `new` parses, its entry ids are `base`'s plus
    `added` (nothing hidden from the block split), and every `base` entry parses equal."""
    from nasbench.roster import RosterError, parse

    try:
        old_roster, new_roster = parse(base.encode()), parse(new.encode())
    except RosterError as exc:
        return [f"roster: does not parse ({exc})"]
    old_ids = [e.id for e in old_roster.entries]
    new_ids = [e.id for e in new_roster.entries]
    problems: list[str] = []
    if sorted(new_ids) != sorted(old_ids + added):
        extra = sorted(set(new_ids) - set(old_ids) - set(added))
        problems.append(
            f"roster: parsed entries are not the frozen ones plus {added} (also {extra}; "
            f"{len(new_ids)} entries, {len(old_ids)} frozen)"
        )
    for entry in old_roster.entries:
        if entry.id in new_ids and new_roster.get(entry.id) != entry:
            problems.append(f"roster: entry {entry.id} parses differently from the frozen one")
    return problems


def roster_versions(freeze: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The recorded additions-only rosters (`freeze.roster_additions.versions`)."""
    block: Mapping[str, Any] = freeze.get("roster_additions") or {}
    return list(block.get("versions") or [])


def roster_version(freeze: Mapping[str, Any], key: str, value: Any) -> Mapping[str, Any] | None:
    """The recorded additions-only roster whose `key` (`roster_sha256`, `code_roster` or `tag`)
    is `value`, or None."""
    return next((v for v in roster_versions(freeze) if v.get(key) == value), None)


# --- the C-c CLI fix (v1.1) ----------------------------------------------------------------------


def cli_fix(freeze: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recorded C-c CLI fix (`freeze.cli_fix`; {} without one)."""
    return freeze.get("cli_fix") or {}


def _old_value(value: Any, pair: Mapping[str, Any]) -> tuple[bool, Any]:
    """(whether `value` is the recorded new value, the recorded old value) of one version field
    the CLI fix changes: a hash (`old`, `new`), or a list (the agent-facing changes) recorded by
    its `canonical_sha256` with the sha256 of each entry the fix `added`."""
    if "added" not in pair:
        return value == pair.get("new"), pair.get("old")
    if not isinstance(value, list) or canonical_sha256(value) != pair.get("new"):
        return False, value
    added = set(pair["added"])
    entries = cast(list[Any], value)
    old = [e for e in entries if hashlib.sha256(str(e).encode()).hexdigest() not in added]
    return canonical_sha256(old) == pair.get("old"), old


def frozen_cli_fields(fields: Mapping[str, Any], freeze: Mapping[str, Any]) -> dict[str, Any]:
    """Version fields (`report.version_fields`, the roster already read as the frozen one) with
    the recorded C-c CLI fix read as bench-openai-v1 (`freeze.cli_fix`). Only fields that are
    exactly the fixed harness are read so: their non-cell part must hash to the recorded new
    `version_fields_sha256`, every recorded field must hold its recorded new value, and with
    the recorded old values put back they must hash to the recorded old `version_fields_sha256`
    (the frozen one). Anything else (another nas.py, other agents code, any other field) is
    returned unchanged, so it still differs from the frozen harness."""
    fix = cli_fix(freeze)
    out = dict(fields)
    if not fix:
        return out
    gate: Mapping[str, Any] = fix["fingerprint"]["version_fields_sha256"]
    if canonical_sha256(_harness_part(fields)) != gate["new"]:
        return out
    for key, pair in cast(Mapping[str, Mapping[str, Any]], fix["version_fields"]).items():
        parent, _, child = key.partition(".") if key not in fields else (key, "", "")
        holder: Any = out.get(parent)
        if child and isinstance(holder, Mapping):
            sub = dict(cast(Mapping[str, Any], holder))
            matched, sub[child] = _old_value(sub.get(child), pair)
            out[parent] = sub
        elif not child:
            matched, out[key] = _old_value(holder, pair)
        else:
            matched = False
        if not matched:
            return dict(fields)
    if canonical_sha256(_harness_part(out)) != gate["old"]:
        return dict(fields)
    return out


def _harness_part(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Version fields without any cell's facts (what `version_fields_sha256` hashes)."""
    return {k: v for k, v in fields.items() if not k.startswith("cell ")}


def ran_cli_fix(
    manifest: Mapping[str, Any], task: str, track: str, freeze: Mapping[str, Any] | None = None
) -> bool:
    """Whether a batch ran the recorded C-c CLI fix in its sandbox (its version fields are
    exactly the fixed harness: `frozen_cli_fields` reads them as bench-openai-v1). `freeze`
    defaults to this checkout's FROZEN_PROTOCOL.json."""
    from nasbench.scoring.report import version_fields

    freeze = repo_freeze() if freeze is None else freeze
    if not cli_fix(freeze):
        return False
    raw = version_fields(manifest, task, track, [], freeze={**freeze, "cli_fix": None})
    return frozen_cli_fields(raw, freeze) != raw


def cli_fix_git_problems(freeze: Mapping[str, Any], repo: Path = REPO) -> list[str]:
    """How the recorded C-c CLI fix departs from the code, read with git: at the base tag
    nasbench/cli and nasbench/agents hash to the recorded old values (nas.py's render hash,
    the deployed `cli` hash, agents_code_sha256), at the fix's tag (this checkout before it is
    tagged) to the new ones, and between the two only nas.py and adaptations.py differ there."""
    fix = cli_fix(freeze)
    if not fix:
        return []
    base_tag, tag = str(fix.get("base_tag")), str(fix.get("tag"))
    recorded = sorted(str(f) for f in fix.get("files") or [])
    checkout = _git_file(repo, tag, CLI_NAS_PY) is None  # not tagged yet: this checkout
    pairs: dict[str, Mapping[str, Any]] = {
        "nas.py": fix["version_fields"]["render.nas_cli_sha256"],
        "code cli": fix["fingerprint"]["code.cli"],
        "agents_code_sha256": fix["fingerprint"]["agents_code_sha256"],
    }
    problems: list[str] = []
    trees: dict[str, dict[str, bytes]] = {}
    for side, ref in (("old", base_tag), ("new", None if checkout else tag)):
        files = _cli_fix_tree(repo, ref)
        if files is None:
            problems.append(f"cli fix: cannot read nasbench/cli and nasbench/agents at {ref}")
            continue
        trees[side] = files
        found = {
            "nas.py": hashlib.sha256(files.get(CLI_NAS_PY, b"")).hexdigest(),
            "code cli": _dir_hash(files, "nasbench/cli/", (".py",), names_only=True),
            "agents_code_sha256": _dir_hash(files, "nasbench/agents/", (".py", ".txt")),
        }
        where = f"cli fix: {ref or 'this checkout'}"
        for name, pair in pairs.items():
            if found[name] != pair.get(side):
                problems.append(
                    f"{where}: {name} is {found[name][:12]}, recorded {side} "
                    f"{str(pair.get(side))[:12]}"
                )
    if len(trees) == 2:
        changed = sorted(
            p
            for p in set(trees["old"]) | set(trees["new"])
            if trees["old"].get(p) != trees["new"].get(p)
        )
        if changed != recorded:
            problems.append(
                f"cli fix: {base_tag} -> {tag if not checkout else 'this checkout'} changes "
                f"{changed} in nasbench/cli and nasbench/agents, recorded files {recorded}"
            )
    return problems


CLI_NAS_PY = "nasbench/cli/nas.py"  # the sandbox's /usr/local/bin/nas (render nas_cli_sha256)


def _cli_fix_tree(repo: Path, ref: str | None) -> dict[str, bytes] | None:
    """The files under nasbench/cli and nasbench/agents (path -> bytes) at git `ref`, or in the
    checkout for None (None if the ref is missing)."""
    dirs = ("nasbench/cli", "nasbench/agents")
    if ref is None:
        return {
            p.relative_to(repo).as_posix(): p.read_bytes()
            for d in dirs
            for p in (repo / d).glob("*")
            if p.is_file()
        }
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", ref, "--", *dirs],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if listed.returncode != 0 or not listed.stdout.strip():
        return None
    out: dict[str, bytes] = {}
    for path in listed.stdout.split():
        data = _git_show(repo, ref, path)
        if data is not None:
            out[path] = data
    return out


def _git_show(repo: Path, ref: str, path: str) -> bytes | None:
    shown = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=repo, capture_output=True)
    return shown.stdout if shown.returncode == 0 else None


def _dir_hash(
    files: Mapping[str, bytes], prefix: str, suffixes: tuple[str, ...], names_only: bool = False
) -> str:
    """The hash of one directory's files as the harness takes it: provenance.dir_sha256 (sorted
    `*.py`, `name\\0bytes\\0`; `names_only`) or matrix's agents_code_sha256 (sorted `*.py` and
    `*.txt`, `path\\0bytes`)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in files if p.startswith(prefix) and "/" not in p[len(prefix) :]):
        if not path.endswith(suffixes):
            continue
        if names_only:
            digest.update(path[len(prefix) :].encode() + b"\0" + files[path] + b"\0")
        else:
            digest.update(path.encode() + b"\0" + files[path])
    return digest.hexdigest()


@functools.cache
def repo_freeze() -> Mapping[str, Any]:
    """This checkout's FROZEN_PROTOCOL.json `freeze` block ({} without one)."""
    if not PROTOCOL.exists():
        return {}
    return json.loads(PROTOCOL.read_text()).get("freeze") or {}


def frozen_roster_sha256(sha: Any, freeze: Mapping[str, Any] | None = None) -> Any:
    """A manifest's `roster_sha256` as report.py compares it: a recorded additions-only roster
    reads as the frozen roster (`freeze.fingerprint.roster_sha256`); anything else unchanged.
    `freeze` defaults to this checkout's FROZEN_PROTOCOL.json."""
    freeze = repo_freeze() if freeze is None else freeze
    if freeze and roster_version(freeze, "roster_sha256", sha) is not None:
        return freeze["fingerprint"]["roster_sha256"]
    return sha


def frozen_code(code: Any, freeze: Mapping[str, Any]) -> Any:
    """Deployed code hashes with a recorded additions-only roster's `roster` hash read as the
    frozen roster's, and the recorded C-c CLI fix's new `cli` hash as the old one
    (`freeze.cli_fix.fingerprint["code.cli"]`; every other component and value as it is)."""
    if not isinstance(code, Mapping):
        return code
    hashes = dict(cast(Mapping[str, Any], code))
    if roster_version(freeze, "code_roster", hashes.get("roster")) is not None:
        hashes["roster"] = freeze["fingerprint"]["code"]["roster"]
    cli: Mapping[str, Any] = (cli_fix(freeze).get("fingerprint") or {}).get("code.cli") or {}
    if cli and hashes.get("cli") == cli.get("new"):
        hashes["cli"] = cli["old"]
    return hashes


def manifest_fingerprint(
    manifest: Mapping[str, Any], task: str, track: str, freeze: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """What report.py compares between batches of `task` on `track` (`version_fields` without
    any cell's facts), as one sha256 plus the readable parts, and the deployed code; a recorded
    additions-only roster reads as the frozen one (`freeze` defaults to this checkout's)."""
    from nasbench.scoring.report import version_fields

    freeze = repo_freeze() if freeze is None else freeze
    fields = version_fields(manifest, task, track, [], freeze=freeze)
    render = fields.get("render") or {}
    return {
        "version_fields_sha256": canonical_sha256(fields),
        "agents_code_sha256": fields.get("agents_code_sha256"),
        "gateway_policy_sha256": fields.get("gateway_policy_sha256"),
        "roster_sha256": fields.get("roster_sha256"),
        "uv_lock_sha256": fields.get("uv_lock_sha256"),
        "harbor_version": fields.get("harbor_version"),
        "litellm_version": fields.get("litellm_version"),
        "instruction_sha256": render.get("instruction_sha256"),
        "task_toml_sha256": render.get("task_toml_sha256"),
        "code": frozen_code(manifest.get("deployed_code"), freeze),
    }


def template_config(freeze: Mapping[str, Any]) -> Any:
    """A batch of the frozen settings (`freeze.batch_template`) with one cell of the track."""
    from nasbench.agents.batch import BatchConfig

    template = dict(freeze["batch_template"])
    return BatchConfig.model_validate({"batch": "freeze-check", **template})


def template_manifest(freeze: Mapping[str, Any], protocol: Path) -> dict[str, Any]:
    """The manifest this checkout would write for a batch of the frozen settings (the task
    rendered from this checkout and its data, as run_matrix does), with this checkout's code
    hashes as the deployed code."""
    from nasbench.agents.batch import resolve_text
    from nasbench.agents.matrix import build_manifest
    from nasbench.agents.render import Sources, render
    from nasbench.modal_support.provenance import code_hashes

    config = template_config(freeze)
    text = resolve_text(config, protocol)
    with tempfile.TemporaryDirectory() as tmp:
        summary = render(config, Path(tmp) / "tasks", text.text, Sources())
    return build_manifest(config, summary, None, code_hashes(), text)


def checkout_fingerprint(freeze: Mapping[str, Any], protocol: Path) -> dict[str, Any]:
    """`manifest_fingerprint` of `template_manifest`."""
    manifest = template_manifest(freeze, protocol)
    return manifest_fingerprint(
        manifest, str(freeze["batch_template"]["task"]), str(freeze["track"]), freeze
    )


def compare(found: Mapping[str, Any], frozen: Mapping[str, Any], where: str) -> list[str]:
    """One line per recorded field whose value differs."""
    problems: list[str] = []
    for key, want in frozen.items():
        have = found.get(key)
        if have == want:
            continue
        if isinstance(have, Mapping) and isinstance(want, Mapping):  # name the parts that differ
            parts = cast(Mapping[str, Any], have), cast(Mapping[str, Any], want)
            problems += compare(*parts, f"{where}: {key}")
        else:
            problems.append(f"{where}: {key} is {_short(have)}, frozen {_short(want)}")
    return problems


def _short(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= 80 else text[:77] + "..."


def checkout_problems(freeze: Mapping[str, Any], protocol: Path) -> list[str]:
    """How this checkout differs from the frozen harness (empty if it is the frozen one, or the
    frozen one with a recorded additions-only roster). With recorded rosters it also runs
    `roster_git_problems` (git: the base tag and each version's tag), so `--no-git` cannot pass
    a roster or a recorded version that breaks the additions-only rule."""
    from nasbench.roster import roster
    from nasbench.task.train import task_code_hash

    problems = compare(checkout_fingerprint(freeze, protocol), freeze["fingerprint"], "checkout")
    sha = roster().sha256
    if sha != freeze["fingerprint"]["roster_sha256"] and not roster_version(
        freeze, "roster_sha256", sha
    ):
        problems.append(
            f"checkout: the roster ({sha[:12]}) is neither the frozen roster nor a recorded "
            "additions-only roster (freeze.roster_additions.versions)"
        )
    elif roster_versions(freeze):
        # A recorded version is only as good as the rule it was recorded under: check every one
        # against its tag and the base tag (git), also when the caller skips the tag comparison.
        problems += [f"checkout: {line}" for line in roster_git_problems(freeze)]
    # The recorded C-c CLI fix, likewise: its old and new hashes at the base tag and its tag.
    problems += [f"checkout: {line}" for line in cli_fix_git_problems(freeze)]
    if task_code_hash() != freeze["task_code_hash"]:
        problems.append(
            f"checkout: task_code_hash {task_code_hash()[:12]}, frozen "
            f"{str(freeze['task_code_hash'])[:12]}"
        )
    return problems


def manifest_problems(manifest: Mapping[str, Any], freeze: Mapping[str, Any]) -> list[str]:
    """How a batch's manifest differs from the frozen harness: its version fields and deployed
    code, and its settings against `batch_template` (cells aside)."""
    config = manifest.get("config") or {}
    where = f"batch {manifest.get('batch')}"
    found = manifest_fingerprint(manifest, str(config.get("task")), str(freeze["track"]), freeze)
    problems = compare(found, freeze["fingerprint"], where)
    template = {k: v for k, v in freeze["batch_template"].items() if k != "cells"}
    problems += compare(config, template, f"{where} config")
    cell = freeze["batch_template"]["cells"][0]
    for c in config.get("cells") or []:
        if (c.get("agent"), c.get("effort")) != (cell["agent"], cell["effort"]):
            problems.append(
                f"{where}: cell {c.get('model')} runs {c.get('agent')} at effort "
                f"{c.get('effort')}, frozen {cell['agent']} at {cell['effort']}"
            )
    cli: Mapping[str, Any] = (cli_fix(freeze).get("fingerprint") or {}).get("code.cli") or {}
    deployed: Any = manifest.get("deployed_code")
    if cli and isinstance(deployed, Mapping):
        in_sandbox = ran_cli_fix(manifest, str(config.get("task")), str(freeze["track"]), freeze)
        in_app = cast(Mapping[str, Any], deployed).get("cli") == cli.get("new")
        if in_sandbox != in_app:
            problems.append(
                f"{where}: the C-c CLI fix (freeze.cli_fix) is in its "
                f"{'sandbox' if in_sandbox else 'deployed app'} only, not in its "
                f"{'deployed app' if in_sandbox else 'sandbox'}"
            )
    if manifest.get("pilot"):
        problems.append(f"{where}: a pilot batch (pilot = true) is never scored")
    if manifest.get("git_dirty"):
        problems.append(f"{where}: ran from a checkout with uncommitted harness changes")
    return problems


def git_problems(tag: str, repo: Path = REPO) -> list[str]:
    """How the checkout's frozen paths differ from the tag (committed or not)."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)

    if git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}").returncode != 0:
        return [f"git: no tag {tag} in {repo}"]
    problems: list[str] = []
    changed = git("diff", "--name-only", tag, "--", *FROZEN_PATHS).stdout.split()
    if changed:
        problems.append(f"git: {len(changed)} frozen files differ from {tag}: {changed[:8]}")
    untracked = git(
        "ls-files", "--others", "--exclude-standard", "--", *FROZEN_PATHS
    ).stdout.split()
    if untracked:
        problems.append(f"git: {len(untracked)} untracked files in frozen paths: {untracked[:8]}")
    return problems


def _git_file(repo: Path, tag: str, path: str) -> bytes | None:
    """`path` at git tag `tag` (None if the tag or the file is missing)."""
    tagged = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"],
        cwd=repo,
        capture_output=True,
    )
    if tagged.returncode != 0:
        return None
    shown = subprocess.run(["git", "show", f"{tag}:{path}"], cwd=repo, capture_output=True)
    return shown.stdout if shown.returncode == 0 else None


def _roster_code_hash(files: Mapping[str, bytes | None]) -> str:
    """provenance.code_hashes()'s `roster` hash of these roster files (name -> bytes)."""
    from nasbench.modal_support.provenance import ROSTER_FILES

    digest = hashlib.sha256()
    for name in ROSTER_FILES:
        data = files.get(name)
        if data is not None:
            digest.update(name.encode() + b"\0" + data + b"\0")
    return digest.hexdigest()


def roster_git_problems(freeze: Mapping[str, Any], repo: Path = REPO) -> list[str]:
    """How the recorded additions-only rosters and the checkout's roster depart from the roster
    additions rule, read with git. The base tag's roster must be the frozen roster. Every
    recorded version (`freeze.roster_additions.versions`) is checked at its own tag: the roster
    there has the recorded `roster_sha256`, adds exactly the recorded ids to the base tag's
    roster (`roster_additions`, text and parsed), and roster.py + roster.toml there hash to the
    recorded `code_roster`. A version whose tag does not exist yet (before it is tagged) is
    checked in this checkout instead, which must then be that version. The checkout's roster
    must be the frozen roster or a recorded version."""
    from nasbench.modal_support.provenance import ROSTER_FILES

    frozen_sha = freeze["fingerprint"]["roster_sha256"]
    data = (repo / ROSTER_FILE).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    problems: list[str] = []
    if sha != frozen_sha and roster_version(freeze, "roster_sha256", sha) is None:
        problems.append(
            f"roster: {ROSTER_FILE} ({sha[:12]}) is not a recorded additions-only roster"
        )
    versions = roster_versions(freeze)
    if not versions:
        return problems
    base_tag = str((freeze.get("roster_additions") or {}).get("base_tag"))
    base = _git_file(repo, base_tag, ROSTER_FILE)
    if base is None:
        return [*problems, f"roster: cannot read {ROSTER_FILE} at the base tag {base_tag}"]
    if hashlib.sha256(base).hexdigest() != frozen_sha:
        return [*problems, f"roster: {ROSTER_FILE} at {base_tag} is not the frozen roster"]
    package = repo / "nasbench"
    for version in versions:
        tag = str(version.get("tag"))
        files = {name: _git_file(repo, tag, f"nasbench/{name}") for name in ROSTER_FILES}
        where = f"roster version {tag}"
        if files["roster.toml"] is None:  # not tagged yet: this checkout must be it
            if version.get("roster_sha256") != sha:
                problems.append(f"{where}: no tag {tag}, and this checkout's roster is not it")
                continue
            where += " (not tagged yet: this checkout)"
            files = {
                name: (package / name).read_bytes() if (package / name).exists() else None
                for name in ROSTER_FILES
            }
        text = files["roster.toml"] or b""
        if hashlib.sha256(text).hexdigest() != version.get("roster_sha256"):
            problems.append(
                f"{where}: {ROSTER_FILE} is {hashlib.sha256(text).hexdigest()[:12]}, recorded "
                f"{str(version.get('roster_sha256'))[:12]}"
            )
        added, found = roster_additions(base.decode(), text.decode())
        problems += [f"{where}: {line}" for line in found]
        recorded = list(version.get("added") or [])
        if added != recorded:
            problems.append(f"{where}: adds {added} to {base_tag}, recorded {recorded}")
        code = _roster_code_hash(files)
        if code != version.get("code_roster"):
            problems.append(
                f"{where}: roster code {code[:12]}, recorded "
                f"code_roster {str(version.get('code_roster'))[:12]}"
            )
    return problems


def deployed_problems(
    service_code: Any, freeze: Mapping[str, Any], local: Mapping[str, str] | None = None
) -> list[str]:
    """How the deployed app's code (admin status `service.code`) differs from the frozen code
    (a recorded additions-only roster reads as the frozen one) and, with `local` (this
    checkout's `code_hashes()`), from this checkout's code exactly: a checkout that adds models
    needs them deployed."""
    frozen = freeze["fingerprint"]["code"]
    if not isinstance(service_code, Mapping):
        return ["deployed: the broker reports no code hashes"]
    code = cast(Mapping[str, Any], service_code)
    problems = compare(frozen_code(code, freeze), frozen, "deployed")
    for name in sorted(local or {}):
        if code.get(name) != (local or {})[name]:
            problems.append(
                f"deployed: {name} is {_short(code.get(name))}, this checkout's "
                f"{_short((local or {})[name])} (deploy this checkout)"
            )
    return problems
