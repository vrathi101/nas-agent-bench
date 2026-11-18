"""Alert when an open episode's LLM spend rate is high (SEC-9; see nasbench/agents/watch.py).

    uv run python scripts/watch.py --admin modal                 # poll every 60 s
    uv run python scripts/watch.py --admin modal --once --show   # one poll, with a table
    uv run python scripts/watch.py --admin http://127.0.0.1:8780/_broker    # gateway devserver

Monitoring only, never a cap: nothing here stops or slows an episode. Every poll reads the
broker's admin `status`, whose `spend` block has each open episode's running $ and tokens and
its rates over the last 10 minutes (from the gateway log). An episode above `--usd-per-hour` or
`--tokens-per-min` (input incl. cache + output) is printed, appended to `--log`, and noted on the
episode itself (admin `note`, kind `spend_alert`; in the export's `admin_actions`). The alert
repeats every `--repeat-min` while the rate stays high; `spend_cleared` follows when it drops.
Safe to run next to scripts/run_matrix.py and scripts/reaper.py (read-only apart from notes).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from nasbench.agents.watch import (
    DEFAULT_REPEAT_S,
    DEFAULT_TOKENS_PER_MIN,
    DEFAULT_USD_PER_HOUR,
    Delivery,
    NoSpendError,
    SpendWatch,
    Thresholds,
    poll_once,
    spend_table,
)
from nasbench.scoring.admin import TransientError, connect

DEFAULT_LOG = Path("runs") / "watch" / "spend_alerts.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Spend and token-rate alerts for open episodes")
    parser.add_argument("--admin", required=True, help="'modal' or the broker devserver URL")
    parser.add_argument("--usd-per-hour", type=float, default=DEFAULT_USD_PER_HOUR)
    parser.add_argument("--tokens-per-min", type=float, default=DEFAULT_TOKENS_PER_MIN)
    parser.add_argument("--repeat-min", type=float, default=DEFAULT_REPEAT_S / 60)
    parser.add_argument("--interval", type=float, default=60.0, help="seconds between polls")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="local JSONL of alerts")
    parser.add_argument("--once", action="store_true", help="poll once and exit")
    parser.add_argument("--show", action="store_true", help="print every open episode's spend")
    args = parser.parse_args(argv)

    admin = connect(args.admin)
    thresholds = Thresholds(args.usd_per_hour, args.tokens_per_min, args.repeat_min * 60)
    watch = SpendWatch(thresholds)
    delivery = Delivery(admin, args.log)
    print(
        f"[watch] alert above {thresholds.usd_per_hour:g} $/h or "
        f"{thresholds.tokens_per_min:,.0f} tokens/min (10-min window); log {args.log}",
        flush=True,
    )
    while True:
        try:
            status, _ = poll_once(admin, watch, delivery)
            if args.show:
                print("\n".join(spend_table(status)) or "  (no open episodes)", flush=True)
        except NoSpendError as exc:
            print(f"[watch] {exc}", file=sys.stderr, flush=True)
            return 2
        except TransientError as exc:  # broker restarting: try again next poll
            print(f"[watch] status failed: {exc}", file=sys.stderr, flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
