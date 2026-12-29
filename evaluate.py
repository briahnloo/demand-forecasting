"""
Score the product forecasts against the held-out months that generate_data.py
kept back, alongside two baselines a planner would otherwise use.

- Seasonal naive: same month last year
- Trailing mean: average of the last three months
- Oracle: the true expected demand from the generator. Its error is the Poisson
  noise floor, the best any forecast can do on this data.

Writes outputs/evaluation.md.

Usage:
    python evaluate.py
"""

import os

import numpy as np
import pandas as pd

import config

FORECASTS_FILE = os.path.join(config.OUTPUT_DIR, "product_forecasts.csv")
POOLED_FILE = os.path.join(config.OUTPUT_DIR, "pooled_forecasts.csv")
EVAL_FILE = os.path.join(config.OUTPUT_DIR, "evaluation.md")


def load_actuals(sku_mapping):
    """Held-out units per product and month, mapped through the pipeline's SKU table."""
    actuals = pd.read_csv(os.path.join(config.DATA_DIR, "holdout_actuals.csv"))
    actuals = actuals.merge(sku_mapping[["sku", "product_handle"]], on="sku", how="left")
    unmapped = actuals["product_handle"].isna().sum()
    if unmapped:
        print(f"  {unmapped} held-out SKU-months have no mapping (SKUs first sold after the export)")
    return (actuals.dropna(subset=["product_handle"])
            .groupby(["year_month", "product_handle"])["units"].sum().reset_index())


def load_truth(sku_mapping):
    """True expected demand, keyed by the pipeline's product handle."""
    truth = pd.read_csv(os.path.join(config.DATA_DIR, "true_monthly_demand.csv"))
    root_to_handle = {}
    for sku, handle in zip(sku_mapping["sku"], sku_mapping["product_handle"], strict=True):
        root_to_handle[sku.rsplit("-", 1)[0]] = handle
    truth["product_handle"] = truth["sku_root"].map(root_to_handle)
    return truth.dropna(subset=["product_handle"])[["year_month", "product_handle", "expected_units"]]


def baselines(history, months):
    """Seasonal-naive and trailing-mean forecasts for each product and target month."""
    hist = history.pivot_table(index="product_handle", columns="year_month",
                               values="total_units", aggfunc="sum", fill_value=0)
    last3 = sorted(hist.columns)[-3:]
    rows = []
    for product in hist.index:
        for m in months:
            last_year = str(pd.Period(m, "M") - 12)
            rows.append({
                "product_handle": product,
                "year_month": m,
                "seasonal_naive": hist.at[product, last_year] if last_year in hist.columns else 0,
                "trailing_mean": hist.loc[product, last3].mean(),
            })
    return pd.DataFrame(rows)


def wape(forecast, actual):
    return np.abs(forecast - actual).sum() / actual.sum()


def bias(forecast, actual):
    return (forecast - actual).sum() / actual.sum()


METHODS = [
    ("Pooled LightGBM", "pooled"),
    ("Pipeline (Prophet, tiered)", "forecast_units"),
    ("Seasonal naive (same month last year)", "seasonal_naive"),
    ("Trailing 3-month mean", "trailing_mean"),
    ("Oracle: true expected demand", "expected_units"),
]


def score():
    """Join forecasts, baselines and truth to the held-out actuals.

    Returns the joined frame, the held-out months, and a dict of headline numbers.
    """
    sku_mapping = pd.read_csv(config.SKU_MAPPING_FILE)
    history = pd.read_csv(config.MONTHLY_SALES_FILE)
    forecasts = pd.read_csv(FORECASTS_FILE).rename(columns={"forecast_month": "year_month"})

    pooled = pd.read_csv(POOLED_FILE).rename(columns={
        "forecast_month": "year_month", "forecast_units": "pooled",
        "lower_bound": "pooled_lower", "upper_bound": "pooled_upper"}).drop(columns="category")

    actuals = load_actuals(sku_mapping)
    months = sorted(actuals["year_month"].unique())
    df = (actuals
          .merge(forecasts[["product_handle", "year_month", "forecast_units",
                            "lower_bound", "upper_bound", "model_tier"]],
                 on=["product_handle", "year_month"], how="left")
          .merge(pooled, on=["product_handle", "year_month"], how="left")
          .merge(baselines(history, months), on=["product_handle", "year_month"], how="left")
          .merge(load_truth(sku_mapping), on=["product_handle", "year_month"], how="left"))
    df = df.fillna({"forecast_units": 0, "pooled": 0, "seasonal_naive": 0, "trailing_mean": 0, "expected_units": 0})
    a = df["units"]
    covered = df["lower_bound"].notna()
    summary = {col: wape(df[col], a) for _, col in METHODS}
    summary["coverage"] = ((a >= df["lower_bound"]) & (a <= df["upper_bound"]))[covered].mean()
    summary["pooled_coverage"] = ((a >= df["pooled_lower"]) & (a <= df["pooled_upper"]))[df["pooled_lower"].notna()].mean()
    established = df[df["model_tier"] == 1]
    for col in ("forecast_units", "pooled", "seasonal_naive"):
        summary[f"tier1_{col}"] = wape(established[col], established["units"])
    return df, months, summary


def main():
    df, months, summary = score()
    a = df["units"]
    scores = [(name, wape(df[col], a), bias(df[col], a)) for name, col in METHODS]
    coverage = summary["coverage"]

    lines = [
        "# Holdout evaluation",
        "",
        f"{len(df)} product-months ({df['product_handle'].nunique()} products, "
        f"{months[0]} to {months[-1]}), {int(a.sum()):,} units.",
        "",
        "| Method | WAPE | Bias |",
        "|---|---|---|",
    ]
    lines += [f"| {n} | {w:.1%} | {b:+.1%} |" for n, w, b in scores]
    lines += ["", f"80% interval coverage of the pipeline: {coverage:.0%} of product-months. "
              f"Pooled model: {summary['pooled_coverage']:.0%}.", ""]

    by_tier = (df[df["model_tier"].notna()].groupby("model_tier")
               .apply(lambda g: pd.Series({
                   "products": g["product_handle"].nunique(),
                   "units": int(g["units"].sum()),
                   "pipeline_wape": wape(g["forecast_units"], g["units"]),
                   "seasonal_naive_wape": wape(g["seasonal_naive"], g["units"]),
               }), include_groups=False).reset_index())
    lines += ["| Tier | Products | Units | Pipeline WAPE | Seasonal naive WAPE |", "|---|---|---|---|---|"]
    lines += [f"| {int(r.model_tier)} | {int(r.products)} | {r.units:,} | {r.pipeline_wape:.1%} | "
              f"{r.seasonal_naive_wape:.1%} |" for r in by_tier.itertuples()]

    report = "\n".join(lines) + "\n"
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(EVAL_FILE, "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
