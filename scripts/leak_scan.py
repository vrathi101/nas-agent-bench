"""Leak-scan rendered task directories (see nasbench/agents/leak.py); exit 1 on any hit.

uv run python scripts/leak_scan.py runs/<batch>/tasks/minparams --task minparams
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nasbench.agents.leak import (
    DEFAULT_UPSTREAM,
    TASK_LITERALS,
    iter_files,
    scan,
    upstream_patterns,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Leak-scan rendered task directories.")
    parser.add_argument("roots", nargs="+", type=Path, help="directories to scan")
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument(
        "--task", choices=sorted(TASK_LITERALS), help="also apply this task's forbidden literals"
    )
    args = parser.parse_args(argv)
    patterns = upstream_patterns(args.upstream)
    if args.task:
        patterns = patterns.for_task(args.task)
    hits = [hit for root in args.roots for hit in scan(root, patterns)]
    for hit in hits:
        print(f"LEAK {hit}")
    scanned = sum(1 for root in args.roots for _ in iter_files(root))
    print(
        f"leak scan: {len(hits)} hits in {scanned} files "
        f"({len(patterns.literals)} literals, {len(patterns.hash_prefixes)} hashes)"
    )
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
