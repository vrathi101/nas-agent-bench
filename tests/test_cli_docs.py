"""docs/CLI.md (agent-facing) states the limits the harness really enforces."""

import re
from pathlib import Path

from nasbench.broker.base import BrokerConfig
from nasbench.gateway.app import NAS_MAX_INFLIGHT, NAS_MAX_WAITS

CLI_DOC = Path(__file__).resolve().parent.parent / "harbor_tasks" / "_shared" / "docs" / "CLI.md"
# The example session moved out of CLI.md (post-e2e defaults: CLI.md + SPEC.md under 25,000 bytes)
SESSION_DOC = CLI_DOC.parent / "examples" / "cli_session.md"


def example_session() -> str:
    """The example session, after its title line (CLI.md points to the file)."""
    return SESSION_DOC.read_text().split("\n", 1)[1]


def test_cli_doc_states_the_real_limits() -> None:
    doc = CLI_DOC.read_text()
    flat = re.sub(r"\s+", " ", doc)
    # Upstream alignment: no job time limit but the deadline and Modal's 24-h maximum
    assert "minute training limit" not in doc and "cap 2x" not in doc and "(cap " not in doc
    assert "the 24-hour maximum of a single job" in flat
    assert "GiB of CPU memory" not in flat  # no host-memory guard (see notes/hardening.md)
    quota = BrokerConfig().checkpoint_quota_bytes
    assert f"checkpoint storage ({quota // 10**9} GB;" in flat
    in_flight = f"at most {NAS_MAX_INFLIGHT} `nas` requests in flight at once"
    assert in_flight in re.sub(r"\s+", " ", doc)  # QUAL-7
    assert f"of which at most {NAS_MAX_WAITS} `nas wait`" in doc
    assert "the baseline on seeds 0-9" not in doc  # UX-6: TASK.md names the reference seeds
    assert "use a multiple of 250" not in doc and "every 250 steps and at step N" in doc


def test_cli_doc_example_has_no_misleading_priors() -> None:
    """UX-8: no shrunk spec beating the baseline; and no result at all that could pass for real
    data: Step 3.7 Flash cited the example's syntax_tour losses as that spec's results
    (notes/roster_v2.md issue 11)."""
    example = example_session()
    assert "narrower FFNs" not in example and "ffn1024" not in example
    assert not re.findall(r"\d\.\d{3,}", example)  # no dev loss, mean, sd or delta
    assert not re.findall(r"[+-]0\.\d", example)  # no signed difference
    assert not re.search(r"best dev \d", example) and not re.search(r"at step \d", example)
    assert not re.search(r"\b\d+s\b", example)  # no GPU, wall or queue seconds
    assert not re.search(r"est\. job time \d", example)


def test_cli_doc_example_results_are_placeholders() -> None:
    """Every result row keeps its columns, with a placeholder in each measured field; what
    `nas validate` prints for docs/examples/syntax_tour.json is that file's real output."""
    import json

    from nasbench.task.spec import validate

    example = example_session()
    flat = re.sub(r"\s+", " ", example)
    assert "Every result is a placeholder" in flat
    rows = [line for line in example.splitlines() if line.startswith("j-") and " done " in line]
    assert rows and all(
        "<dev>" in r and "<d_ref>" in r and "<d_refmean>" in r and "<s>" in r for r in rows
    )
    assert "best dev mean <mean>, sd <sd>" in example and "<n> runs" in example
    assert "best dev <dev> at step <step>; delta <delta> (same seed)" in example
    assert "reference mean (<n> baseline runs): mean best dev <mean> up to step 1000" in example
    curve = re.findall(
        r"^\s*(\d+) +<dev> +<dev> +<delta> +<mean> +<delta> +<dev> +<dev> +<s>$", example, re.M
    )
    assert curve == ["0", "250", "500", "750", "1000"]
    # fairness-r5 FR5-6: the example's prediction inputs are placeholders too (a number there
    # could anchor an agent's own prediction)
    doc = CLI_DOC.read_text()
    assert "$ nas final my_spec.json --predicted-delta <X> --pass-prob <P>" in example
    assert "predicted_delta=<X>, pass_prob=<P>" in doc
    assert not re.search(r"--predicted-delta -?\d|--pass-prob \d", doc)
    assert not re.search(r"predicted_delta=-?\d|pass_prob=\d", doc)
    report = validate(json.loads((CLI_DOC.parent / "examples" / "syntax_tour.json").read_text()))
    assert f"OK  spec {report['spec_hash'][:8]}  {report['params']:,} params" in example
    assert f"({report['flops_ratio']:.2f}x baseline), est. job time <M>m<SS>s" in example


def test_cli_doc_example_is_marked_illustrative_and_finals_carry_predictions() -> None:
    """notes/pilot_gpu.md 5.6 and 5.3: the example's numbers must not pass for the task's, and
    every final the docs show carries the prediction a new final needs."""
    doc = CLI_DOC.read_text()
    example = example_session()
    assert example.lstrip().startswith("**Illustrative only: none of the numbers below")
    finals = [line for line in doc.splitlines() if "nas final SPEC.json" in line]
    finals += [line for line in example.splitlines() if line.startswith("$ nas final ")]
    assert finals and all("--predicted-delta" in line for line in finals)
    tasks = Path(__file__).resolve().parent.parent / "harbor_tasks"
    minparams = (tasks / "minparams" / "instruction.md.j2").read_text()
    mincap = (tasks / "mincap" / "instruction.md.j2").read_text()
    assert (
        "needs your predictions: `--predicted-delta X`" in minparams
        and "`--pass-prob P`" in minparams
    )
    assert "needs your prediction `--predicted-delta X`" in mincap and "--pass-prob" not in mincap


def test_cli_doc_example_state_is_symbolic() -> None:
    """notes/roster_mock/cn1.md / cn2.md H2: models took the example's '6h59m left', 'slots 4' and
    its syntax_tour final for their own state. Times, time left and slot counts are placeholders,
    the example's final is not a docs/examples spec, and `nas validate --json` is documented as
    a list."""
    doc = CLI_DOC.read_text()
    example = example_session()
    assert not re.search(r"\b\d+h\d\dm left", doc)
    assert not re.search(r"\[nas \d\d:\d\dZ", doc)
    assert not re.search(r"slots \d+/\d+ busy", doc) and "slots     4" not in example
    examples = {p.name for p in (CLI_DOC.parent / "examples").glob("*.json")} | {
        "baseline.json",
        "syntax_tour.json",
        "plain_d192.json",
        "plain_d128.json",
    }
    finals = re.findall(r"^\$ nas final (\S+)", example, re.M)
    assert finals and not set(finals) & examples
    flat = re.sub(r"\s+", " ", doc)
    assert "for `nas validate`, a list with one report per file, even for one file" in flat
    assert "returns one report, a dict" in flat


def test_cli_doc_explains_ranked_finals_and_fits_one_observation() -> None:
    """2026-11-16: `nas final --rank N` / `--clear-rank N`, the footer's list, the client; and
    docs/CLI.md with either task's docs/SPEC.md still fits one 30,000-byte Terminus-2
    observation (`cat docs/CLI.md docs/SPEC.md`; notes/hardening.md 'Upstream alignment')."""
    from nasbench.agents.render import task_spec_doc

    doc = CLI_DOC.read_text()
    flat = re.sub(r"\s+", " ", doc)
    assert "### `nas final SPEC.json [--rank N] --predicted-delta X [--pass-prob P]" in doc
    assert "With a pass rule you may register up to 3 ranked candidates (see TASK.md)" in flat
    assert (
        "`--rank N` sets rank N only (1 is your main pick), no `--rank` replaces the whole" in flat
    )
    assert "`--clear-rank N` removes rank N (not the last one)" in flat
    assert "several candidates: `finals: 1) ..., 2) ...`" in flat
    assert "nas.clear_final(N)" in doc and 'nas.final()["candidates"]' in doc
    spec_doc = (CLI_DOC.parent / "SPEC.md").read_text()
    assert len(doc.encode()) + len(spec_doc.encode()) < 30_000  # also the unrendered SPEC.md
    for shipped in (["baseline.json", "syntax_tour.json"], ["plain_d192.json"]):
        rendered = task_spec_doc(spec_doc, ["baseline.json", "syntax_tour.json", *shipped])
        assert len(doc.encode()) + len(rendered.encode()) < 30_000
