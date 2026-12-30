"""
Time a daily refresh against rebuilding everything, and check both answers.

Loads all but the last week, then replays the last week one day at a time the
way the scheduler would. Writes docs/warehouse_benchmark.json.

Usage:
    python -m warehouse.benchmark --lines 20000000 --days 365
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from warehouse import events, load, reconcile

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"


def dbt_build(root, full_refresh=False, tests=True):
    cmd = ["dbt", "build" if tests else "run", "--project-dir", str(HERE / "dbt"), "--profiles-dir", str(HERE / "dbt")]
    env = {**os.environ, "WAREHOUSE_DB": str(Path(root).resolve() / "warehouse.duckdb"),
           "DBT_TARGET_PATH": str(Path(root).resolve() / "dbt_target"),
           "DBT_LOG_PATH": str(Path(root).resolve() / "dbt_logs")}
    done = subprocess.run(cmd + ["--full-refresh"] * full_refresh, env=env, capture_output=True, text=True, check=False)
    if done.returncode:
        raise RuntimeError(done.stdout[-3000:] + done.stderr[-1000:])


def timed(job):
    start = time.perf_counter()
    job()
    return time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(description="Benchmark incremental against full refresh.")
    ap.add_argument("--root", default="data/warehouse_benchmark")
    ap.add_argument("--lines", type=int, default=20_000_000)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--out", type=Path, default=DOCS)
    args = ap.parse_args()
    root = Path(args.root)
    (root / "warehouse.duckdb").unlink(missing_ok=True)
    total = events.simulate(root, args.lines, args.days, products=5000)
    days = [f.name.split("=")[1] for f in sorted((root / "landing").glob("*"))]
    # Orders stop after --days but refunds trickle in for weeks, so replay the last full week of orders
    replay = days[args.days - 7:args.days]
    load.load(root, until=days[args.days - 8])
    dbt_build(root, full_refresh=True, tests=False)

    daily = [timed(lambda d=d: (load.load(root, date=d), dbt_build(root, tests=False))) for d in replay]
    tests = timed(lambda: dbt_build(root)) - timed(lambda: dbt_build(root, tests=False))
    load.load(root)
    dbt_build(root, tests=False)
    incremental = reconcile.reconcile(root)
    (root / "warehouse.duckdb").unlink()
    rebuild = timed(lambda: (load.load(root), dbt_build(root, full_refresh=True, tests=False)))
    rebuilt = reconcile.reconcile(root)

    result = {"events": total, "order_lines": args.lines, "days": args.days, "cpus": os.cpu_count(),
              "daily_refresh_seconds": round(sum(daily) / len(daily), 1),
              "full_rebuild_seconds": round(rebuild, 1), "dbt_tests_seconds": round(tests, 1),
              "product_days_checked": incremental[0],
              "units_out_incremental": incremental[2], "units_out_rebuild": rebuilt[2]}
    (args.out / "warehouse_benchmark.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    if incremental[1] or rebuilt[1]:
        sys.exit("Warehouse does not match the answer key")


if __name__ == "__main__":
    main()
