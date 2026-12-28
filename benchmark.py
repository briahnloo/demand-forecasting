"""
Run the generator, the forecasting pipeline and the evaluation across several
seeds, so the reported accuracy is not one lucky draw.

Writes docs/benchmark.md and docs/benchmark.png.

Usage:
    python benchmark.py                  # seeds 5 7 11 23 42 99
    python benchmark.py --seeds 1 2 3
"""

import argparse
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import evaluate

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
STEPS = ["data_prep.py", "product_forecast.py", "pooled_forecast.py"]

LABELS = {
    "pooled": "Pooled LightGBM",
    "forecast_units": "Prophet pipeline",
    "seasonal_naive": "Seasonal naive",
    "trailing_mean": "Trailing 3-month mean",
    "expected_units": "Oracle (noise floor)",
}
COLORS = {"pooled": "#191970", "forecast_units": "#257de0", "seasonal_naive": "#f47230", "trailing_mean": "#00b894"}


def run(script, *args):
    subprocess.run([sys.executable, script, *args], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def plot(results, path):
    cols = ["pooled", "forecast_units", "seasonal_naive", "trailing_mean"]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    width = 0.2
    x = range(len(results))
    for i, col in enumerate(cols):
        ax.bar([p + (i - 1.5) * width for p in x], results[col] * 100, width - 0.02,
               color=COLORS[col], label=LABELS[col], zorder=2)
    for p, v in zip(x, results["expected_units"] * 100):
        ax.plot([p - 2 * width, p + 2 * width], [v, v], color="#191919", lw=2, zorder=3)
    ax.plot([], [], color="#191919", lw=2, label=LABELS["expected_units"])

    ax.set_xticks(list(x), [f"seed {s}" for s in results["seed"]])
    ax.set_ylabel("WAPE, 3 held-out months (%)", color="#666666")
    ax.set_title("Forecast error by method across synthetic datasets", loc="left",
                 color="#191919", fontsize=12)
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666", length=0)
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(-0.01, -0.1), fontsize=8,
              columnspacing=1.2, handlelength=1.4)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 7, 11, 23, 42, 99])
    args = ap.parse_args()

    rows = []
    for seed in args.seeds:
        run("generate_data.py", "--seed", str(seed))
        for step in STEPS:
            run(step)
        _, _, summary = evaluate.score()
        rows.append({"seed": seed, **summary})
        print(f"seed {seed}: pooled {summary['pooled']:.1%}, Prophet {summary['forecast_units']:.1%}, "
              f"seasonal naive {summary['seasonal_naive']:.1%}")

    results = pd.DataFrame(rows)
    os.makedirs(DOCS_DIR, exist_ok=True)
    plot(results, os.path.join(DOCS_DIR, "benchmark.png"))

    cols = list(LABELS) + ["coverage", "pooled_coverage", "tier1_forecast_units", "tier1_pooled",
                           "tier1_seasonal_naive"]
    header = ("| Seed | " + " | ".join(LABELS.values())
              + " | 80% coverage: Prophet | 80% coverage: pooled | Tier 1: Prophet | Tier 1: pooled"
              + " | Tier 1: seasonal naive |")
    lines = [header, "|---" * (len(cols) + 1) + "|"]
    for r in results.itertuples(index=False):
        d = r._asdict()
        lines.append(f"| {r.seed} | " + " | ".join(f"{d[c]:.1%}" for c in cols) + " |")
    mean = results[cols].mean()
    lines.append("| Mean | " + " | ".join(f"{mean[c]:.1%}" for c in cols) + " |")
    with open(os.path.join(DOCS_DIR, "benchmark.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
