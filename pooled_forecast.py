"""
Pooled product forecasts: one LightGBM model for every product.

product_forecast.py fits a separate Prophet model to each product, so a product
with eight months of history has eight points to learn from. This model learns
from all products at once. Each forecast starts from the product's recent level
times its category's seasonal shape, and LightGBM learns the correction.

Intervals are conformal: forecast from earlier cut-off months, see how far the
answers landed, and use the 80th percentile of those misses as the band.

Hyperparameters were set once by hand and never tuned against the holdout.

Outputs:
- outputs/pooled_forecasts.csv

Usage:
    python pooled_forecast.py
"""

import os

import lightgbm as lgb
import numpy as np
import pandas as pd

import config

FORECASTS_FILE = os.path.join(config.OUTPUT_DIR, "pooled_forecasts.csv")
HORIZON = 3
CALIBRATION_MONTHS = range(3, 10)   # how far back each calibration cut-off sits
COVERAGE = 0.80


def load_panel():
    """Products x months of units, blank before each product's first sale."""
    sales = pd.read_csv(config.MONTHLY_SALES_FILE)
    sales["month"] = pd.PeriodIndex(sales["year_month"], freq="M")
    wide = sales.pivot_table(index="product_handle", columns="month", values="total_units", aggfunc="sum")
    wide = wide.reindex(columns=pd.period_range(wide.columns.min(), wide.columns.max(), freq="M"))
    started = wide.notna().cummax(axis=1)
    return wide.fillna(0).where(started), sales.groupby("product_handle")["category"].first().reindex(wide.index)


def seasonal_shape(y, months, rounds=30):
    """Month-of-year index, alternating between product-year levels and month effects."""
    years = np.array([m.year for m in months])
    moy = np.array([m.month - 1 for m in months])
    season = np.ones(12)
    seen = ~np.isnan(y)
    units = np.nan_to_num(y)
    for _ in range(rounds):
        level = np.zeros_like(units)
        for yr in np.unique(years):
            c = years == yr
            bottom = (seen[:, c] * season[moy[c]]).sum(1)
            level[:, c] = (units[:, c].sum(1) / np.maximum(bottom, 1e-9))[:, None]
        top = np.bincount(moy, units.sum(0), 12)
        bottom = np.bincount(moy, (level * seen).sum(0), 12)
        season = np.where(bottom > 0, top / np.maximum(bottom, 1e-9), 1.0)
        season /= season.mean()
    return season


def category_shapes(panel, category):
    """One seasonal shape per category, pulled toward the overall shape where data is thin."""
    y = panel.to_numpy(float).copy()
    age = np.cumsum(~np.isnan(y), axis=1) - 1
    y[age < 3] = np.nan                       # launch months run hot and would distort the shape
    months = panel.columns
    moy = np.array([m.month - 1 for m in months])
    overall = seasonal_shape(y, months)
    out = np.empty((len(y), 12))
    for cat in category.unique():
        rows = (category == cat).to_numpy()
        if (~np.isnan(y[rows])).any(axis=0).sum() < 12:
            out[rows] = overall
            continue
        units = np.bincount(moy, np.nan_to_num(y[rows]).sum(0), 12)
        weight = units / (units + 30)
        out[rows] = weight * seasonal_shape(y[rows], months) + (1 - weight) * overall
    return out


def features(panel, category_code, shapes, origin, h):
    """Known at the end of month index `origin`, for a target h months later."""
    y, months = panel.to_numpy(float), panel.columns
    recent = [origin - k for k in range(3) if origin - k >= 0]
    moy = [months[k].month - 1 for k in recent]
    target = (months[origin] + h).month
    live = ~np.isnan(y[:, origin])
    with np.errstate(all="ignore"):
        window = np.where(live[:, None], y[:, recent], 0)
        average = np.nanmean(window, axis=1)
        level = np.nanmean(window / shapes[:, moy], axis=1)
    season = shapes[:, target - 1]
    last_year = y[:, origin + h - 12] if origin + h >= 12 else np.full(len(y), np.nan)
    age = origin - np.argmax(~np.isnan(y), axis=1)
    base = np.maximum(level * season, 0.5)
    X = np.column_stack([np.full(len(y), h), np.full(len(y), target), age, average,
                         level, last_year, category_code, season])
    return X, base, live


def forecast(panel, category):
    """Products x HORIZON forecasts from the end of `panel`."""
    code = category.astype("category").cat.codes.to_numpy()
    shapes = category_shapes(panel, category)
    y, last = panel.to_numpy(float), panel.shape[1] - 1
    X, target, base = [], [], []
    for o in range(last):
        for h in range(1, HORIZON + 1):
            if o + h <= last:
                x, b, live = features(panel, code, shapes, o, h)
                X.append(x[live])
                target.append(y[live, o + h])
                base.append(b[live])
    model = lgb.LGBMRegressor(objective="poisson", n_estimators=150, learning_rate=0.04, num_leaves=8,
                              min_child_samples=30, verbose=-1, random_state=0, n_jobs=2)
    model.fit(np.vstack(X), np.concatenate(target), init_score=np.log(np.concatenate(base)))
    out = []
    for h in range(1, HORIZON + 1):
        x, b, _ = features(panel, code, shapes, last, h)
        out.append(b * np.exp(model.booster_.predict(x, raw_score=True)))
    return np.column_stack(out)


def interval_width(panel, category):
    """80th percentile of past misses, scaled so that large and small products are comparable."""
    misses = []
    for back in CALIBRATION_MONTHS:
        past = panel.iloc[:, :-back]
        rows = past.notna().any(axis=1).to_numpy()
        if past.shape[1] < 15:
            continue
        f = forecast(past[rows], category[rows])
        a = panel.to_numpy(float)[rows][:, past.shape[1]:past.shape[1] + HORIZON]
        misses.append((np.abs(a - f[:, :a.shape[1]]) / (f[:, :a.shape[1]] + 1) ** 0.75).ravel())
    if not misses:
        return None
    misses = np.concatenate(misses)
    return np.quantile(misses, min(1.0, COVERAGE * (1 + 1 / len(misses))))


def main():
    panel, category = load_panel()
    point = forecast(panel, category)
    width = interval_width(panel, category)
    rows = []
    for i, product in enumerate(panel.index):
        for h in range(HORIZON):
            f = point[i, h]
            half = width * (f + 1) ** 0.75 if width is not None else np.nan
            rows.append({"product_handle": product, "category": category.iloc[i],
                         "forecast_month": str(panel.columns[-1] + h + 1), "forecast_units": round(f, 1),
                         "lower_bound": round(max(0, f - half), 1), "upper_bound": round(f + half, 1)})
    pd.DataFrame(rows).to_csv(FORECASTS_FILE, index=False)
    print(f"Pooled forecasts for {len(panel)} products saved to {FORECASTS_FILE}")


if __name__ == "__main__":
    main()
