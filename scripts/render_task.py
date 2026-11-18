"""Render the Harbor task directory of a batch and leak-scan it (see nasbench/agents/render.py).

    uv run python scripts/render_task.py my_batch.toml runs/my_batch/tasks [--protocol PATH]

TASK.md's numbers come from FROZEN_PROTOCOL.json (a pilot's [text] placeholders instead, if it
gives them). Prints a JSON summary with content hashes and the text's source; exit 1 if the
task cannot be rendered (no frozen protocol, a bad cap example, or a leak-scan hit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nasbench.agents.batch import PROTOCOL_PATH, BatchConfig, ProtocolTextError, resolve_text
from nasbench.agents.render import RenderError, Sources, render


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a Harbor task directory for a batch.")
    parser.add_argument("config", type=Path, help="batch config (TOML)")
    parser.add_argument("out", type=Path, help="directory that receives <task>/")
    parser.add_argument("--data-dir", type=Path, default=Sources.data_dir)
    parser.add_argument("--upstream", type=Path, default=Sources.upstream)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    args = parser.parse_args(argv)
    sources = Sources(data_dir=args.data_dir, upstream=args.upstream)
    config = BatchConfig.load(args.config)
    try:
        text = resolve_text(config, args.protocol)
        summary = render(config, args.out, text.text, sources)
    except (ProtocolTextError, RenderError) as exc:
        print(f"cannot render:\n{exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary | {"agent_text": text.manifest()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
