"""Check that a checkout, the deployed app and batches are the frozen harness (key freeze,
2026-11-16; roster additions, v1.1, 2026-11-17; DESIGN section 10 "Freeze", FROZEN_PROTOCOL.json
`freeze`, notes/openai_run.md).

    uv run python scripts/freeze_check.py                                # this checkout and the tag
    uv run python scripts/freeze_check.py --deployed          # + the deployed app
    uv run python scripts/freeze_check.py --manifest runs/BATCH/manifest.json [...]

Every scored batch compared with the OpenAI run must run the harness at the tag in
FROZEN_PROTOCOL.json `freeze.tag` (bench-openai-v1.1 since 2026-11-17; bench-openai-v1 for round 1):
the checkout's frozen paths equal the tag's, the deployed app runs that code (`scripts/deploy.py`
from the tag when `--status` says idle; with `--deployed` the deployed hashes must also equal this
checkout's), and each batch records the frozen version fields, code and settings (any model;
terminus-2 at effort high). A recorded additions-only roster (`freeze.roster_additions`: the
frozen roster with whole model entries added, every frozen entry byte-identical) counts as the
frozen roster, in the checkout, the deployed app and manifests; so batches of bench-openai-v1 and
bench-openai-v1.1 both match. So does the recorded C-c CLI fix (`freeze.cli_fix`): only its
recorded (old -> new) hashes of version_fields_sha256, agents_code_sha256 and the deployed `cli`,
as a whole, read as the frozen ones; another nas.py or any other change does not. Every recorded
version and the CLI fix are checked with git against their tags and the base tag (also with
`--no-git`, which only skips the checkout-vs-freeze.tag diff).
Run it before a launch (with `--deployed`) and on every batch's manifest before
`scripts/report.py`. Exit 0 if everything matches, 1 with each difference listed, 2 for bad
input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

from nasbench.modal_support.provenance import code_hashes
from nasbench.scoring.freeze import (
    checkout_problems,
    deployed_problems,
    git_problems,
    manifest_problems,
)

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "results" / "calibration" / "FROZEN_PROTOCOL.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="check the harness against the freeze")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument(
        "--deployed", action="store_true", help="also check the deployed app (Modal credentials)"
    )
    parser.add_argument(
        "--manifest", type=Path, action="append", default=[], help="a batch's manifest.json"
    )
    parser.add_argument(
        "--no-git",
        action="store_true",
        help="skip the comparison of the checkout with freeze.tag (recorded additions-only "
        "rosters are still checked against their tags and the base tag with git)",
    )
    args = parser.parse_args(argv)
    loaded = json.loads(args.protocol.read_text()).get("freeze")
    if not isinstance(loaded, dict):
        print(f"{args.protocol} has no `freeze` block", file=sys.stderr)
        return 2
    freeze = cast(dict[str, Any], loaded)
    problems: list[str] = []
    if not args.no_git:
        problems += git_problems(str(freeze["tag"]))
    problems += checkout_problems(freeze, args.protocol)  # with recorded rosters: git (always)
    if args.deployed:
        from nasbench.scoring.admin import connect

        service: dict[str, Any] = connect("modal").call("status", {}).get("service") or {}
        problems += deployed_problems(service.get("code"), freeze, code_hashes())
    for path in args.manifest:
        problems += manifest_problems(json.loads(path.read_text()), freeze)
    for line in problems:
        print(line)
    checked = "checkout" + (", deployed app" if args.deployed else "")
    checked += f", {len(args.manifest)} manifests" if args.manifest else ""
    if problems:
        print(f"NOT the frozen harness {freeze['tag']} ({checked}): {len(problems)} differences")
        return 1
    print(f"frozen harness {freeze['tag']}: {checked} match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
