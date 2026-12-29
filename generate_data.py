"""
Generate synthetic Shopify-format exports for the forecasting pipeline.

The real pipeline ran on a streetwear brand's order history. This script writes
data with the same columns and the same awkward properties (a fulfillment prefix
on some SKUs, early orders with no SKU, products missing from the inventory
export, staggered launches) so the pipeline runs end to end without that data.

Because the demand process is known, it also writes:
- data/true_monthly_demand.csv: expected units per product and month
- data/holdout_actuals.csv: realized units for the months after the export ends,
  which evaluate.py scores the forecasts against

Usage:
    python generate_data.py              # Jan 2022 to Sep 2025, 3 holdout months
    python generate_data.py --seed 11
"""

import argparse
import os

import numpy as np
import pandas as pd

import config

CATEGORIES = {
    # prefix, price, base monthly units (median), sizes
    "TEE": ("SHIR", 38, 40, ["S", "M", "L", "XL", "XXL"]),
    "HOODIE": ("HOOD", 85, 30, ["S", "M", "L", "XL", "XXL"]),
    "ZIPUP": ("ZIPU", 90, 18, ["S", "M", "L", "XL", "XXL"]),
    "SWEATS": ("SWEA", 70, 22, ["S", "M", "L", "XL", "XXL"]),
    "THERMAL": ("THERM", 55, 12, ["S", "M", "L", "XL"]),
    "JACKET": ("JACK", 160, 8, ["S", "M", "L", "XL"]),
    "BEANIE": ("BEAN", 30, 15, ["OS"]),
    "HAT": ("HATS", 35, 12, ["OS"]),
}

# Share of units by size; customers skew M/L, and outerwear runs a size larger
SIZE_SHARES = {
    "TEE": [0.14, 0.30, 0.31, 0.18, 0.07],
    "HOODIE": [0.11, 0.27, 0.33, 0.21, 0.08],
    "ZIPUP": [0.10, 0.27, 0.34, 0.21, 0.08],
    "SWEATS": [0.15, 0.32, 0.30, 0.17, 0.06],
    "THERMAL": [0.16, 0.34, 0.32, 0.18],
    "JACKET": [0.09, 0.28, 0.36, 0.27],
    "BEANIE": [1.0],
    "HAT": [1.0],
}

# Month-of-year demand multipliers (Jan..Dec) before the holiday lift
WARM = [0.6, 0.6, 0.7, 0.8, 1.0, 1.2, 1.3, 1.3, 1.1, 0.9, 0.8, 0.8]
COLD = [1.3, 1.1, 0.9, 0.7, 0.5, 0.4, 0.4, 0.5, 0.8, 1.1, 1.4, 1.5]
FLAT = [1.0] * 12
SEASONALITY = {
    "TEE": WARM, "HAT": WARM,
    "HOODIE": COLD, "ZIPUP": COLD, "SWEATS": COLD, "THERMAL": COLD,
    "JACKET": COLD, "BEANIE": COLD,
}
HOLIDAY_LIFT = {11: 1.6, 12: 1.3}  # Black Friday and December gifting

ADJECTIVES = ["core", "classic", "vintage", "washed", "heavyweight", "cropped",
              "boxy", "faded", "studio", "archive", "utility", "relaxed"]
COLORS = ["black", "bone", "olive", "navy", "charcoal", "sand", "rust", "slate"]
NOUNS = {"TEE": "tee", "HOODIE": "hoodie", "ZIPUP": "zip-up", "SWEATS": "sweatpants",
         "THERMAL": "thermal", "JACKET": "jacket", "BEANIE": "beanie", "HAT": "hat"}


def build_catalog(rng, start, end, n_products):
    """Products with a category, launch month, demand level, trend and size mix."""
    months = pd.period_range(start, end, freq="M")
    cats = list(CATEGORIES)
    weights = np.array([0.24, 0.20, 0.10, 0.12, 0.08, 0.08, 0.10, 0.08])
    products, used = [], set()
    max_names = len(ADJECTIVES) * len(COLORS) * len(NOUNS)
    while len(products) < n_products:
        cat = rng.choice(cats, p=weights / weights.sum())
        handle = f"{rng.choice(ADJECTIVES)}-{rng.choice(COLORS)}-{NOUNS[cat]}"
        if handle in used:
            if n_products <= max_names // 2:
                continue
            handle = f"{handle}-{len(products)}"   # large catalogs run out of plain names
        used.add(handle)
        prefix, price, base, sizes = CATEGORIES[cat]
        # Most products are long-running; some launch late so every forecast tier appears
        r = rng.random()
        if r < 0.55:
            launch = months[0]
        elif r < 0.85:
            launch = months[rng.integers(1, len(months) - 6)]
        else:
            launch = months[rng.integers(len(months) - 5, len(months))]
        shares = rng.dirichlet(np.array(SIZE_SHARES[cat]) * 60)
        code = "".join(w[0] for w in handle.split("-")[:2]).upper() + f"{len(products):02d}"
        products.append({
            "handle": handle,
            "title": handle.replace("-", " ").title(),
            "category": cat,
            "sku_root": f"{prefix}-{code}",
            "price": price,
            "base": base * rng.lognormal(0, 0.5),
            "trend": rng.normal(0.0, 0.15),  # log growth per year
            "launch": launch,
            "sizes": sizes,
            "size_shares": shares,
        })
    return products


def expected_units(p, month):
    """Expected units for a product in a calendar month (0 before launch)."""
    if month < p["launch"]:
        return 0.0
    age = (month - p["launch"]).n
    years = (month - pd.Period("2022-01", "M")).n / 12
    level = p["base"] * np.exp(p["trend"] * years)
    season = SEASONALITY[p["category"]][month.month - 1] * HOLIDAY_LIFT.get(month.month, 1.0)
    launch_bump = 1.0 + 0.8 * np.exp(-age / 1.5)  # new drops sell fast, then settle
    return level * season * launch_bump


def simulate(products, months, rng):
    """Daily Poisson sales per SKU; returns order lines and true monthly demand."""
    lines, truth = [], []
    for month in months:
        days = pd.date_range(month.start_time, month.end_time.normalize(), freq="D")
        for p in products:
            mu = expected_units(p, month)
            truth.append({"year_month": str(month), "product_handle": p["handle"],
                          "sku_root": p["sku_root"], "category": p["category"],
                          "expected_units": mu})
            if mu == 0:
                continue
            # Weekends sell about 30% more than weekdays
            w = np.where(days.dayofweek >= 5, 1.3, 1.0)
            daily_mu = mu * w / w.sum()
            units = rng.poisson(daily_mu)
            for day, n in zip(days, units, strict=True):
                for _ in range(n):
                    size = rng.choice(p["sizes"], p=p["size_shares"])
                    lines.append((day, p, size))
    return lines, pd.DataFrame(truth)


def to_orders(lines, rng, sku_tracking_start):
    """Group unit sales into Shopify order export rows."""
    rows, order_no = [], 1001
    lines.sort(key=lambda x: x[0])
    i = 0
    while i < len(lines):
        k = int(rng.choice([1, 1, 1, 2, 2, 3]))  # line items per order
        day = lines[i][0]
        batch = [line for line in lines[i:i + k] if line[0] == day] or [lines[i]]
        i += len(batch)
        created = day + pd.Timedelta(seconds=int(rng.integers(0, 86400)))
        status = "refunded" if rng.random() < 0.02 else "paid"
        for _, p, size in batch:
            sku = f"{p['sku_root']}-{size}"
            if rng.random() < 0.3:
                sku = "3PL-" + sku  # fulfillment partner's prefix
            if day < sku_tracking_start and rng.random() < 0.6:
                sku = np.nan  # SKUs weren't recorded on early orders
            rows.append({
                "Name": f"#{order_no}",
                "Created at": created.strftime("%Y-%m-%d %H:%M:%S -0700"),
                "Lineitem sku": sku,
                "Lineitem name": p["title"] + ("" if size == "OS" else f" - {size}"),
                "Lineitem quantity": 1,
                "Lineitem price": p["price"],
                "Financial Status": status,
                "Fulfillment Status": "fulfilled",
            })
        order_no += 1
    return pd.DataFrame(rows)


def to_inventory(products, rng):
    """Shopify product export; two products are missing to mirror stale exports."""
    missing = set(rng.choice(len(products), size=2, replace=False))
    rows = []
    for j, p in enumerate(products):
        if j in missing:
            continue
        for size in p["sizes"]:
            rows.append({
                "Handle": p["handle"],
                "Title": p["title"],
                "Option1 Name": "Size",
                "Option1 Value": "Default Title" if size == "OS" else size,
                "SKU": f"{p['sku_root']}-{size}",
                "Variant Price": p["price"],
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", default="2022-01")
    ap.add_argument("--end", default="2025-09", help="last month in the export")
    ap.add_argument("--holdout-months", type=int, default=3)
    ap.add_argument("--products", type=int, default=36)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    end = pd.Period(args.end, "M")
    last = end + args.holdout_months
    products = build_catalog(rng, args.start, args.end, args.products)
    months = pd.period_range(args.start, last, freq="M")
    lines, truth = simulate(products, months, rng)

    sku_start = pd.Period(args.start, "M").start_time + pd.DateOffset(months=4)
    orders = to_orders(lines, rng, sku_start)
    created = pd.to_datetime(orders["Created at"].str[:10])
    in_export = created <= end.end_time

    os.makedirs(config.DATA_DIR, exist_ok=True)
    orders[in_export].to_csv(config.ORDERS_FILE, index=False)
    to_inventory(products, rng).to_csv(config.INVENTORY_FILE, index=False)
    truth.to_csv(os.path.join(config.DATA_DIR, "true_monthly_demand.csv"), index=False)

    # Held-out months, by SKU so evaluate.py can map them the same way the pipeline does
    holdout = orders[~in_export].dropna(subset=["Lineitem sku"]).copy()
    holdout["year_month"] = created[~in_export].dt.to_period("M").astype(str)
    holdout["sku"] = holdout["Lineitem sku"].str.replace(r"^3PL-", "", regex=True)
    actuals = (holdout.groupby(["year_month", "sku"])["Lineitem quantity"]
               .sum().rename("units").reset_index())
    actuals.to_csv(os.path.join(config.DATA_DIR, "holdout_actuals.csv"), index=False)

    print(f"{len(products)} products, {in_export.sum():,} order lines through {end}, "
          f"{(~in_export).sum():,} held out ({end + 1} to {last})")


if __name__ == "__main__":
    main()
