"""
Rolling backtest spread over Ray workers.

One holdout can flatter a model, so this forecasts from twelve different months.
That is one Prophet fit per product per month, all independent, which is the
kind of work that splits cleanly across machines. The pooled LightGBM model is
one fit per month and is scored on the same months.

Each task handles one cut-off month and a slice of products, and writes its own
result file. A task that dies is retried on another worker, and a run that is
stopped picks up from the files already written.

Usage:
    python -m scale.backtest --workers 2
    python -m scale.backtest --address auto      # on an existing Ray cluster
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import ray

import generate_data
import pooled_forecast
import product_forecast

HORIZON = pooled_forecast.HORIZON
DOCS = Path(__file__).resolve().parents[1] / "docs"


def make_panel(products=100, seed=7, start="2021-01", end="2025-09"):
    """Monthly sales drawn from the generator's expected demand, without writing order files."""
    rng = np.random.default_rng(seed)
    catalog = generate_data.build_catalog(rng, start, end, products)
    months = pd.period_range(start, end, freq="M")
    names = [p["handle"] for p in catalog]
    expected = pd.DataFrame([[generate_data.expected_units(p, m) for m in months] for p in catalog], names, months)
    units = pd.DataFrame(rng.poisson(expected), names, months).astype(float)
    units = units.where((units > 0).cummax(axis=1))      # blank before the first sale, like the pipeline
    return units, pd.Series([p["category"] for p in catalog], names), expected


def cutoffs(panel, origins):
    """Positions of the last training month, newest first, each with a full horizon after it."""
    last = panel.shape[1] - HORIZON - 1
    return [last - i for i in range(origins)]


def prophet_slice(panel, cutoff, rows):
    """One Prophet model per product, exactly as product_forecast.py fits them."""
    out = []
    for product in rows:
        history = panel.loc[product].iloc[:cutoff + 1].dropna()
        months = int((history > 0).sum())
        if months < 3:
            continue
        frame = pd.DataFrame({"ds": history.index.to_timestamp(), "y": history.to_numpy()})
        model = product_forecast.train_prophet_model(frame, 1, months)
        future = product_forecast.generate_forecast(model, HORIZON).tail(HORIZON)
        out += [(product, h, max(0.0, f)) for h, f in enumerate(future["yhat"], start=1)]
    return pd.DataFrame(out, columns=["product", "h", "prophet"])


def write_whole(frame, path):
    """Rename into place, so a killed worker never leaves half a file behind."""
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    frame.to_parquet(partial)
    partial.replace(path)


@ray.remote(num_cpus=1, max_retries=3)
def prophet_task(panel, cutoff, rows, path):
    write_whole(prophet_slice(panel, cutoff, rows), path)
    return str(path)


def slices(names, size):
    return [names[i:i + size] for i in range(0, len(names), size)]


def run_prophet(panel, origins, out, slice_size=20):
    """Submit every slice that has no result yet and wait for all of them."""
    out.mkdir(parents=True, exist_ok=True)
    shared = ray.put(panel)       # stored once per machine, not copied into every task
    jobs = []
    for c in cutoffs(panel, origins):
        for i, rows in enumerate(slices(list(panel.index), slice_size)):
            path = out / f"cutoff={c}_slice={i}.parquet"
            if not path.exists():
                jobs.append(prophet_task.remote(shared, c, rows, path))
    ray.get(jobs)
    return len(jobs)


def score(panel, category, expected, origins, out):
    """Error by cut-off month for both models and two baselines, on the same product-months."""
    rows = []
    for c in cutoffs(panel, origins):
        prophet = pd.concat(pd.read_parquet(f) for f in sorted(out.glob(f"cutoff={c}_*.parquet")))
        history = panel.iloc[:, :c + 1]
        known = history.notna().any(axis=1)
        pooled = pd.DataFrame(pooled_forecast.forecast(history[known], category[known]),
                              index=history[known].index, columns=range(1, HORIZON + 1))
        frame = pooled.stack().rename("pooled").rename_axis(["product", "h"]).reset_index()
        frame = frame.merge(prophet, on=["product", "h"])
        values = panel.to_numpy()
        at = panel.index.get_indexer(frame["product"])
        frame["actual"] = np.nan_to_num(values[at, c + frame["h"]])
        frame["last_year"] = np.nan_to_num(values[at, c + frame["h"] - 12])
        frame["best_possible"] = expected.to_numpy()[at, c + frame["h"]]
        frame["trailing"] = np.nan_to_num(values[at][:, c - 2:c + 1]).mean(1)
        total = frame["actual"].sum()
        rows.append({"last_training_month": str(panel.columns[c]), "forecasts": len(frame),
                     **{m: float((frame[m] - frame["actual"]).abs().sum() / total)
                        for m in ("pooled", "prophet", "last_year", "trailing", "best_possible")}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Rolling backtest on Ray.")
    ap.add_argument("--products", type=int, default=100)
    ap.add_argument("--origins", type=int, default=12)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, os.cpu_count()])
    ap.add_argument("--address", help="join a running Ray cluster; --workers is then ignored")
    ap.add_argument("--scratch", type=Path, default=Path("outputs/backtest"),
                    help="must be storage every machine can reach when --address is used")
    ap.add_argument("--out", type=Path, default=DOCS)
    args = ap.parse_args()

    panel, category, expected = make_panel(args.products)
    timings = []
    for workers in ([None] if args.address else args.workers):
        shutil.rmtree(args.scratch, ignore_errors=True)
        args.scratch.mkdir(parents=True)
        ray.init(**({"address": args.address} if args.address else {"num_cpus": workers}),
                 include_dashboard=False, log_to_driver=False)
        # Start the workers and their imports first, so the clock measures the work
        warm = [prophet_task.remote(panel.iloc[:1], panel.shape[1] - HORIZON - 1, [panel.index[0]],
                                    args.scratch.resolve() / f"warm{i}.parquet") for i in range(workers or 1)]
        ray.get(warm)
        start = time.perf_counter()
        run_prophet(panel, args.origins, args.scratch.resolve())
        timings.append({"workers": workers or int(ray.cluster_resources()["CPU"]),
                        "seconds": round(time.perf_counter() - start, 1)})
        print(timings[-1], flush=True)
        ray.shutdown()

    start = time.perf_counter()
    table = score(panel, category, expected, args.origins, args.scratch)
    pooled_seconds = round(time.perf_counter() - start, 1)
    result = {"products": len(panel), "origins": args.origins, "prophet_fits": int(table["forecasts"].sum() // HORIZON),
              "cpus": os.cpu_count(), "prophet_seconds": timings, "pooled_and_scoring_seconds": pooled_seconds,
              "mean_error": {k: round(float(v), 4) for k, v in table.iloc[:, 2:].mean().items()},
              "by_cutoff": table.round(4).to_dict("records")}
    args.out.mkdir(exist_ok=True)
    (args.out / "backtest.json").write_text(json.dumps(result, indent=1) + "\n")
    print(table.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in result.items() if k != "by_cutoff"}, indent=1))


if __name__ == "__main__":
    main()
