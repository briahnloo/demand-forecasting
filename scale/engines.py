"""
The same cleaning and aggregation job in pandas, DuckDB and Spark, by size.

Reads raw order lines from parquet, cleans SKUs, drops refunds and totals units
per product per month. Each run is a fresh process, start-up included, and all
three have to return the same answer. Spark runs on one machine unless
SPARK_MASTER points at a cluster.

Usage:
    python -m scale.engines --rows 1000000 10000000 100000000
"""

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MEMORY_GB = 6       # what each engine may use, so a run that won't fit fails instead of taking the machine down
DOCS = Path(__file__).resolve().parents[1] / "docs"

CLEAN = "regexp_replace(regexp_replace(upper(sku), '^3PL-', ''), '-(S|M|L|XL)$', '')"
QUERY = f"""
select {CLEAN} as product, date_trunc('month', ordered_at) as month, sum(quantity) as units
from orders where status <> 'refunded' group by 1, 2
"""


def write_rows(path, rows, files=8):
    """Deterministic order lines, split into several files so engines can read in parallel."""
    import duckdb
    path.mkdir(parents=True)
    step = rows // files
    for i in range(files):
        duckdb.execute(f"""
            copy (select case when hash(n, 1) % 10 < 3 then '3PL-' else '' end || 'SKU'
                         || lpad((hash(n, 2) % 5000)::varchar, 5, '0') || '-'
                         || ['S', 'M', 'L', 'XL'][(hash(n, 3) % 4)::int + 1] as sku,
                         timestamp '2022-01-01' + to_seconds((hash(n, 4) % 94608000)::bigint) as ordered_at,
                         (1 + hash(n, 5) % 2)::int as quantity,
                         case when hash(n, 6) % 50 = 0 then 'refunded' else 'paid' end as status
                  from range({i * step}, {(i + 1) * step}) t(n))
            to '{path}/part-{i}.parquet' (format parquet)""")


def with_pandas(path):
    import pandas as pd
    df = pd.read_parquet(path)
    df = df[df["status"] != "refunded"]
    product = (df["sku"].str.upper().str.replace("^3PL-", "", regex=True)
               .str.replace("-(S|M|L|XL)$", "", regex=True))
    out = df["quantity"].groupby([product, df["ordered_at"].dt.to_period("M")]).sum()
    return len(out), int(out.sum())


def with_duckdb(path):
    import duckdb
    con = duckdb.connect(config={"memory_limit": f"{MEMORY_GB}GB"})
    con.execute(f"create view orders as from read_parquet('{path}/*.parquet')")
    return con.execute(f"select count(*), sum(units)::bigint from ({QUERY})").fetchone()


def with_spark(path):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(os.environ.get("SPARK_MASTER", f"local[{os.cpu_count()}]"))
             .config("spark.driver.memory", f"{MEMORY_GB}g").config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", str(4 * os.cpu_count()))
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    spark.read.parquet(str(path)).createOrReplaceTempView("orders")
    row = spark.sql(f"select count(*), sum(units) from ({QUERY})").first()
    spark.stop()
    return int(row[0]), int(row[1])


ENGINES = {"pandas": with_pandas, "duckdb": with_duckdb, "spark": with_spark}


def worker(engine, path):
    if engine == "pandas":     # DuckDB and Spark take their limits as settings
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_GB << 30, MEMORY_GB << 30))
    start = time.perf_counter()
    groups, units = ENGINES[engine](path)
    result = {"seconds": round(time.perf_counter() - start, 1), "groups": groups, "units": units}
    if engine != "spark":      # Spark works in a separate JVM that this process cannot measure
        result["peak_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    print(json.dumps(result))


def run(engine, path, limit):
    try:
        done = subprocess.run([sys.executable, "-m", "scale.engines", "--worker", engine, "--path", str(path)],
                              capture_output=True, text=True, timeout=limit, check=False)
    except subprocess.TimeoutExpired:
        return {"failed": f"over {limit} seconds"}
    if done.returncode:
        full = done.returncode in (-9, 137) or "MemoryError" in done.stderr or "malloc of size" in done.stderr
        return {"failed": "out of memory" if full else done.stderr.strip().splitlines()[-1][:200]}
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description="Compare engines on one job.")
    ap.add_argument("--rows", type=int, nargs="+", default=[1_000_000, 10_000_000, 100_000_000])
    ap.add_argument("--limit", type=int, default=600, help="seconds before a run is abandoned")
    ap.add_argument("--out", type=Path, default=DOCS)
    ap.add_argument("--worker", choices=ENGINES, help=argparse.SUPPRESS)
    ap.add_argument("--path", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker, args.path)

    results = []
    for rows in args.rows:
        folder = Path(tempfile.mkdtemp(prefix="engines-"))
        try:
            write_rows(folder / "orders", rows)
            answers = set()
            for engine in ENGINES:
                r = run(engine, folder / "orders", args.limit)
                results.append({"rows": rows, "engine": engine, **r})
                print(results[-1], flush=True)
                if "failed" not in r:
                    answers.add((r["groups"], r["units"]))
            if len(answers) > 1:
                sys.exit(f"Engines disagree at {rows:,} rows: {answers}")
        finally:
            shutil.rmtree(folder)
    args.out.mkdir(exist_ok=True)
    (args.out / "engines.json").write_text(json.dumps({"cpus": os.cpu_count(), "runs": results}, indent=1) + "\n")
    return None


if __name__ == "__main__":
    main()
