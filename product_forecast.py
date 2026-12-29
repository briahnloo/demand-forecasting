"""
Product-Level Demand Forecasting Module using Prophet.

This module trains Prophet models at the product level (aggregated across sizes)
to forecast future demand. Individual SKU forecasts are computed in Stage 2
by applying size ratios to these product forecasts.

Why product-level? Individual SKUs have sparse sales. Aggregating all sizes
of a product provides enough data to detect patterns — seasonality, trends,
and holiday spikes.

Outputs:
- product_forecasts.csv: 3-month forecasts for all eligible products
- forecast_diagnostics.md: Model performance summary
- Visualization files for top products

Usage:
    python product_forecast.py
"""

import logging
import os
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

# Suppress warnings and verbose logging
warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

import config
from prophet import Prophet

# Try to import visualization libraries
try:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False
    print("Warning: matplotlib not available. Visualizations will be skipped.")


# =============================================================================
# CONFIGURATION
# =============================================================================

# Forecasting tiers based on months of non-zero sales data
TIER_1_MIN_MONTHS = 6  # Full Prophet with yearly seasonality (if 18+ months)
TIER_2_MIN_MONTHS = 3  # Simple Prophet without yearly seasonality
TIER_3_MIN_MONTHS = 1  # Fallback to category average
# Tier 4: 0 months (no sales data)

# Minimum months for yearly seasonality
MIN_MONTHS_YEARLY_SEASONALITY = 18

# Forecast horizon
FORECAST_MONTHS = 3

# Output paths
FORECASTS_FILE = os.path.join(config.OUTPUT_DIR, "product_forecasts.csv")
DIAGNOSTICS_FILE = os.path.join(config.OUTPUT_DIR, "forecast_diagnostics.md")
MODELS_DIR = os.path.join(config.OUTPUT_DIR, "models")


# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================


def load_monthly_sales():
    """
    Load monthly product sales data.

    Returns:
        DataFrame with columns: year_month, product_handle, category, total_units
    """
    return pd.read_csv(config.MONTHLY_SALES_FILE)


def get_full_date_range(monthly_df):
    """
    Get the complete date range from the data.

    Returns:
        tuple: (min_date, max_date) as datetime objects
    """
    dates = pd.to_datetime(monthly_df["year_month"] + "-01")
    return dates.min(), dates.max()


def prepare_prophet_data(product_handle, monthly_df, min_date, max_date):
    """
    Prepare Prophet-ready dataframe for a product.

    Creates a continuous time series with missing months filled as 0.
    Prophet expects columns 'ds' (date) and 'y' (value).

    Args:
        product_handle: Product identifier
        monthly_df: Monthly sales DataFrame
        min_date: Start of date range
        max_date: End of date range

    Returns:
        DataFrame with columns: ds, y (continuous monthly series)
    """
    # Filter to this product
    product_data = monthly_df[monthly_df["product_handle"] == product_handle].copy()

    # Convert year_month to datetime
    product_data["ds"] = pd.to_datetime(product_data["year_month"] + "-01")
    product_data = product_data[["ds", "total_units"]].rename(
        columns={"total_units": "y"}
    )

    # Start at the product's first sale: zero-filling the months before launch
    # reads as a flat-then-rising trend and inflates the fitted growth.
    if len(product_data):
        min_date = max(pd.Timestamp(min_date), product_data["ds"].min())

    # Create full date range
    full_range = pd.date_range(start=min_date, end=max_date, freq="MS")
    full_df = pd.DataFrame({"ds": full_range})

    # Merge with actual data, filling missing months with 0
    result = full_df.merge(product_data, on="ds", how="left")
    result["y"] = result["y"].fillna(0)

    return result


def get_category_for_product(product_handle, monthly_df):
    """Get the category for a given product."""
    product_data = monthly_df[monthly_df["product_handle"] == product_handle]
    if len(product_data) > 0:
        return product_data["category"].iloc[0]
    return "OTHER"


# =============================================================================
# FORECASTING TIER CLASSIFICATION
# =============================================================================


def classify_products(monthly_df):
    """
    Classify products into forecasting tiers based on data availability.

    Tiers:
    - Tier 1: 6+ months of non-zero sales (full Prophet)
    - Tier 2: 3-5 months (simple Prophet)
    - Tier 3: 1-2 months (category average fallback)
    - Tier 4: 0 months (no forecast)

    Args:
        monthly_df: Monthly sales DataFrame

    Returns:
        dict: {tier: list of (product_handle, category, months, total_units)}
    """
    # Count non-zero months per product
    product_stats = (
        monthly_df.groupby(["product_handle", "category"])
        .agg({"total_units": ["sum", "count"]})
        .reset_index()
    )
    product_stats.columns = ["product_handle", "category", "total_units", "months"]

    # Classify into tiers
    tiers = {1: [], 2: [], 3: [], 4: []}

    for _, row in product_stats.iterrows():
        product = row["product_handle"]
        category = row["category"]
        months = row["months"]
        units = row["total_units"]

        if months >= TIER_1_MIN_MONTHS:
            tiers[1].append((product, category, months, units))
        elif months >= TIER_2_MIN_MONTHS:
            tiers[2].append((product, category, months, units))
        elif months >= TIER_3_MIN_MONTHS:
            tiers[3].append((product, category, months, units))
        else:
            tiers[4].append((product, category, months, units))

    return tiers


def get_category_monthly_average(category, monthly_df):
    """
    Average monthly units per product in a category, over months with sales.

    Used as the forecast for Tier 3 products.

    Args:
        category: Product category
        monthly_df: Monthly sales DataFrame

    Returns:
        float: Average monthly units for the category
    """
    cat_data = monthly_df[monthly_df["category"] == category]
    if len(cat_data) == 0:
        return 0

    # One row per product-month, so this is a per-product average. Dividing the
    # category total by the number of months instead gives the whole category's
    # volume, which forecast every new product as if it were the entire category.
    return cat_data["total_units"].sum() / len(cat_data)


# =============================================================================
# PROPHET MODEL TRAINING
# =============================================================================


def train_prophet_model(df, tier, months_of_data):
    """
    Train Prophet model with appropriate configuration based on tier.

    Args:
        df: Prophet-ready dataframe (ds, y columns)
        tier: Forecasting tier (1 or 2)
        months_of_data: Number of months with non-zero sales

    Returns:
        Fitted Prophet model
    """
    # Suppress Prophet's stdout
    model = Prophet(
        yearly_seasonality=False,  # Will enable conditionally
        weekly_seasonality=False,  # Monthly data, no weekly pattern
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        interval_width=0.80,  # 80% confidence interval
        changepoint_prior_scale=0.05,  # More regularization for sparse data
    )

    # Enable yearly seasonality only if we have 18+ months of data
    if months_of_data >= MIN_MONTHS_YEARLY_SEASONALITY:
        model.add_seasonality(name="yearly", period=365.25, fourier_order=3)

    # Note: Monthly seasonality is not added because the data is already monthly.
    # Adding a 30.5-day period to monthly data creates a frequency mismatch that
    # causes erratic forecast behavior (sharp jumps, negative values).

    # Fit model (suppress output)
    with suppress_stdout():
        model.fit(df)

    return model


class suppress_stdout:
    """Context manager to suppress stdout."""

    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


# =============================================================================
# FORECAST GENERATION
# =============================================================================


def generate_forecast(model, periods):
    """
    Generate forecast with confidence intervals.

    Args:
        model: Fitted Prophet model
        periods: Number of months to forecast

    Returns:
        DataFrame with forecast columns
    """
    # Create future dataframe
    future = model.make_future_dataframe(periods=periods, freq="MS")

    # Prophet simulates its intervals with numpy's global generator, so without a
    # fixed seed the same history gets a slightly different range on every run
    np.random.seed(0)
    with suppress_stdout():
        forecast = model.predict(future)

    return forecast


def generate_tier3_forecast(product_handle, category, monthly_df, periods, max_date):
    """
    Generate fallback forecast for Tier 3 products using category average.

    Args:
        product_handle: Product identifier
        category: Product category
        monthly_df: Monthly sales DataFrame
        periods: Number of months to forecast
        max_date: Last date in data

    Returns:
        DataFrame with forecast columns
    """
    # Get category average
    cat_avg = get_category_monthly_average(category, monthly_df)

    # Get product's own average if available
    product_data = monthly_df[monthly_df["product_handle"] == product_handle]
    if len(product_data) > 0:
        product_avg = product_data["total_units"].mean()
        # Blend: 30% product, 70% category (low confidence in sparse product data)
        forecast_value = 0.3 * product_avg + 0.7 * cat_avg
    else:
        forecast_value = cat_avg

    # Create forecast dates
    forecast_dates = []
    current_date = max_date + relativedelta(months=1)
    for _ in range(periods):
        forecast_dates.append(current_date)
        current_date += relativedelta(months=1)

    # Create forecast dataframe
    forecast_df = pd.DataFrame(
        {
            "ds": forecast_dates,
            "yhat": forecast_value,
            "yhat_lower": forecast_value * 0.5,  # Wide uncertainty for fallback
            "yhat_upper": forecast_value * 1.5,
        }
    )

    return forecast_df


def floor_forecasts(forecast_df):
    """
    Floor forecasts at 0 and round to integers.

    Args:
        forecast_df: DataFrame with yhat, yhat_lower, yhat_upper

    Returns:
        DataFrame with floored and rounded forecasts
    """
    forecast_df = forecast_df.copy()
    forecast_df["yhat"] = forecast_df["yhat"].clip(lower=0).round().astype(int)
    forecast_df["yhat_lower"] = (
        forecast_df["yhat_lower"].clip(lower=0).round().astype(int)
    )
    forecast_df["yhat_upper"] = (
        forecast_df["yhat_upper"].clip(lower=0).round().astype(int)
    )
    return forecast_df


# =============================================================================
# MODEL DIAGNOSTICS
# =============================================================================


def calculate_model_metrics(model, df):
    """
    Calculate in-sample model performance metrics.

    Args:
        model: Fitted Prophet model
        df: Original training dataframe

    Returns:
        dict with MAE, MAPE, and other metrics
    """
    # Get fitted values
    with suppress_stdout():
        fitted = model.predict(df)

    # Calculate metrics
    actual = df["y"].values
    predicted = fitted["yhat"].values

    # Handle zeros in actual for MAPE
    non_zero_mask = actual > 0
    if non_zero_mask.sum() > 0:
        mape = (
            np.mean(
                np.abs(
                    (actual[non_zero_mask] - predicted[non_zero_mask])
                    / actual[non_zero_mask]
                )
            )
            * 100
        )
    else:
        mape = None

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    # Check for issues
    issues = []
    ci_width = (fitted["yhat_upper"] - fitted["yhat_lower"]).mean()
    if ci_width > np.mean(actual) * 2:
        issues.append("Wide confidence intervals")
    if (fitted["yhat"] < 0).any():
        issues.append("Negative forecasts generated")

    return {
        "mae": mae,
        "mape": mape,
        "rmse": rmse,
        "ci_width_avg": ci_width,
        "issues": issues,
    }


# =============================================================================
# VISUALIZATIONS
# =============================================================================


def create_product_forecast_plot(product_handle, df, forecast, model, output_dir):
    """
    Create forecast visualization for a single product.

    Shows actual values, fitted values, and forecast with confidence interval.
    """
    if not HAS_VISUALIZATION:
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    # Get fitted values for historical period
    with suppress_stdout():
        fitted = model.predict(df)

    # Plot actual values
    ax.plot(df["ds"], df["y"], "ko", markersize=5, label="Actual", alpha=0.7)

    # Plot fitted values (historical)
    ax.plot(fitted["ds"], fitted["yhat"], "b-", linewidth=2, label="Fitted", alpha=0.8)

    # Plot forecast (future)
    future_mask = forecast["ds"] > df["ds"].max()
    ax.plot(
        forecast.loc[future_mask, "ds"],
        forecast.loc[future_mask, "yhat"],
        "r-",
        linewidth=2,
        label="Forecast",
    )

    # Plot confidence interval for forecast
    ax.fill_between(
        forecast.loc[future_mask, "ds"],
        forecast.loc[future_mask, "yhat_lower"],
        forecast.loc[future_mask, "yhat_upper"],
        color="red",
        alpha=0.2,
        label="80% CI",
    )

    # Formatting
    ax.set_title(f"Demand Forecast: {product_handle}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Units Sold", fontsize=12)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    safe_name = product_handle.replace("/", "-")[:50]
    plt.savefig(
        os.path.join(output_dir, f"forecast_{safe_name}.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


def create_summary_visualization(results_df, output_dir):
    """
    Create summary visualization of all forecasts.
    """
    if not HAS_VISUALIZATION:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Forecast by tier
    ax = axes[0, 0]
    tier_counts = results_df["model_tier"].value_counts().sort_index()
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]
    tier_counts.plot(kind="bar", ax=ax, color=colors[: len(tier_counts)])
    ax.set_title("Products by Forecasting Tier", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tier")
    ax.set_ylabel("Number of Products")
    tier_labels = {1: "Tier 1\n(6+ mo)", 2: "Tier 2\n(3-5 mo)", 3: "Tier 3\n(1-2 mo)"}
    # Label only the tiers present; a run with no tier-2 products used to crash here
    ax.set_xticklabels([tier_labels.get(int(t), f"Tier {t}") for t in tier_counts.index], rotation=0)

    # 2. Forecast distribution by category
    ax = axes[0, 1]
    # Get next month's forecast by category
    next_month = results_df["forecast_month"].min()
    next_month_data = results_df[results_df["forecast_month"] == next_month]
    cat_forecasts = (
        next_month_data.groupby("category")["forecast_units"]
        .sum()
        .sort_values(ascending=True)
    )
    cat_forecasts.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Forecast by Category ({next_month})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Total Forecasted Units")

    # 3. Top 10 products by forecast
    ax = axes[1, 0]
    top_products = next_month_data.nlargest(10, "forecast_units")
    ax.barh(range(len(top_products)), top_products["forecast_units"], color="coral")
    ax.set_yticks(range(len(top_products)))
    ax.set_yticklabels(
        [p[:25] + "..." if len(p) > 25 else p for p in top_products["product_handle"]]
    )
    ax.set_title(
        f"Top 10 Products by Forecast ({next_month})", fontsize=12, fontweight="bold"
    )
    ax.set_xlabel("Forecasted Units")

    # 4. Forecast trend (total by month)
    ax = axes[1, 1]
    monthly_totals = results_df.groupby("forecast_month")["forecast_units"].sum()
    monthly_totals.plot(kind="bar", ax=ax, color="purple", alpha=0.7)
    ax.set_title("Total Forecast by Month", fontsize=12, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Units")
    ax.set_xticklabels(monthly_totals.index, rotation=45)

    plt.suptitle("Demand Forecast Summary", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "forecast_summary.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  Saved: forecast_summary.png")


# =============================================================================
# REPORT GENERATION
# =============================================================================


def generate_diagnostics_report(tiers, results_df, product_metrics, monthly_df):
    """
    Generate comprehensive diagnostics report.
    """
    total_products = sum(len(t) for t in tiers.values())

    # Calculate total historical vs forecasted
    total_historical = monthly_df["total_units"].sum()
    total_forecasted = results_df.groupby("forecast_month")["forecast_units"].sum()

    report = f"""# Demand Forecast Diagnostics Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Executive Summary

Product-level demand forecasts have been generated using Facebook Prophet.
Products are classified into tiers based on data availability, with appropriate
model configurations for each tier.

**Key Results:**
- **{total_products}** products analyzed
- **{len(tiers[1])}** products with full Prophet models (Tier 1)
- **{len(tiers[2])}** products with simple Prophet models (Tier 2)
- **{len(tiers[3])}** products with category average fallback (Tier 3)
- **{len(tiers[4])}** products with no forecast (Tier 4 - no data)

---

## 1. Tier Distribution

| Tier | Description | Products | % of Total |
|------|-------------|----------|------------|
| 1 | Full Prophet (6+ months) | {len(tiers[1])} | {len(tiers[1])/total_products*100:.1f}% |
| 2 | Simple Prophet (3-5 months) | {len(tiers[2])} | {len(tiers[2])/total_products*100:.1f}% |
| 3 | Category Average (1-2 months) | {len(tiers[3])} | {len(tiers[3])/total_products*100:.1f}% |
| 4 | No Forecast (0 months) | {len(tiers[4])} | {len(tiers[4])/total_products*100:.1f}% |

---

## 2. Forecast Summary

"""
    # Add monthly forecast totals
    report += "### Total Forecasted Units by Month\n\n"
    report += "| Month | Forecasted Units |\n"
    report += "|-------|------------------|\n"
    for month, units in total_forecasted.items():
        report += f"| {month} | {units:,.0f} |\n"

    report += f"\n**Historical Total (last 3 months):** {total_historical:,.0f} units\n"

    # Top products by forecast
    report += """
---

## 3. Top Products by Forecast

### Next Month's Top 15 Products

"""
    next_month = results_df["forecast_month"].min()
    next_month_data = results_df[results_df["forecast_month"] == next_month]
    top_products = next_month_data.nlargest(15, "forecast_units")

    report += (
        "| Product | Category | Forecast | Lower | Upper | Tier | Training Months |\n"
    )
    report += (
        "|---------|----------|----------|-------|-------|------|----------------|\n"
    )
    for _, row in top_products.iterrows():
        report += f"| {row['product_handle'][:30]} | {row['category']} | {row['forecast_units']} | {row['lower_bound']} | {row['upper_bound']} | {row['model_tier']} | {row['training_months']} |\n"

    # Model performance
    report += """
---

## 4. Model Performance (Tier 1 & 2 Products)

### In-Sample Metrics for Top 10 Products

"""
    if product_metrics:
        report += "| Product | MAE | MAPE | RMSE | Issues |\n"
        report += "|---------|-----|------|------|--------|\n"
        for product, metrics in list(product_metrics.items())[:10]:
            mape_str = f"{metrics['mape']:.1f}%" if metrics["mape"] else "N/A"
            issues_str = ", ".join(metrics["issues"]) if metrics["issues"] else "None"
            report += f"| {product[:30]} | {metrics['mae']:.1f} | {mape_str} | {metrics['rmse']:.1f} | {issues_str} |\n"

    # Forecast by category
    report += """
---

## 5. Forecast by Category

"""
    cat_forecasts = (
        next_month_data.groupby("category")
        .agg({"forecast_units": "sum", "product_handle": "count"})
        .rename(columns={"product_handle": "num_products"})
    )
    cat_forecasts = cat_forecasts.sort_values("forecast_units", ascending=False)

    report += "| Category | Products | Forecasted Units | Avg per Product |\n"
    report += "|----------|----------|------------------|----------------|\n"
    for cat, row in cat_forecasts.iterrows():
        avg = (
            row["forecast_units"] / row["num_products"]
            if row["num_products"] > 0
            else 0
        )
        report += f"| {cat} | {row['num_products']} | {row['forecast_units']:,.0f} | {avg:.1f} |\n"

    # Issues and warnings
    report += """
---

## 6. Issues and Warnings

"""
    # Check for products with very wide CIs
    wide_ci = results_df[
        (results_df["upper_bound"] - results_df["lower_bound"])
        > results_df["forecast_units"] * 2
    ]["product_handle"].unique()

    if len(wide_ci) > 0:
        report += (
            f"### Products with Wide Confidence Intervals ({len(wide_ci)} products)\n\n"
        )
        report += "These products have high forecast uncertainty:\n"
        for p in wide_ci[:10]:
            report += f"- {p}\n"
        if len(wide_ci) > 10:
            report += f"- ... and {len(wide_ci) - 10} more\n"
    else:
        report += "No significant issues detected.\n"

    # Tier 4 products
    if len(tiers[4]) > 0:
        report += f"\n### Tier 4 Products (No Forecast Available)\n\n"
        report += "These products have no sales data and require manual review:\n"
        for product, category, months, units in tiers[4][:10]:
            report += f"- {product} ({category})\n"

    report += """
---

## 7. Output Files

| File | Description |
|------|-------------|
| `product_forecasts.csv` | All product forecasts with confidence intervals |
| `forecast_summary.png` | Visual summary of forecasts |
| `forecast_[product].png` | Individual product forecast charts (top 10) |

---

## 8. Next Steps

1. **Apply Size Ratios:** Use `size_allocation.py` to allocate product forecasts to SKU level
2. **Review Tier 3 Products:** Consider gathering more data for sparse products
3. **Manual Review:** Check Tier 4 products for data issues or new product launches
4. **Validation:** Compare forecasts to actual sales as they come in

---

*Report generated by product_forecast.py*
"""

    return report


# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================


def run_all_forecasts():
    """
    Orchestrate forecasting for all eligible products.

    Returns:
        DataFrame with all forecasts
    """
    print("=" * 80)
    print("PRODUCT-LEVEL DEMAND FORECASTING")
    print("=" * 80)

    # Ensure output directories exist
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Load data
    print("\nLoading monthly sales data...")
    monthly_df = load_monthly_sales()
    print(f"  Records: {len(monthly_df)}")
    print(f"  Products: {monthly_df['product_handle'].nunique()}")

    # Get date range
    min_date, max_date = get_full_date_range(monthly_df)
    print(f"  Date range: {min_date.strftime('%Y-%m')} to {max_date.strftime('%Y-%m')}")

    # Classify products
    print("\nClassifying products into forecast tiers...")
    tiers = classify_products(monthly_df)
    print(f"  Tier 1 (6+ months): {len(tiers[1])} products")
    print(f"  Tier 2 (3-5 months): {len(tiers[2])} products")
    print(f"  Tier 3 (1-2 months): {len(tiers[3])} products")
    print(f"  Tier 4 (no data): {len(tiers[4])} products")

    # Generate forecasts
    all_forecasts = []
    product_metrics = {}

    # Tier 1 products (full Prophet)
    print(f"\nTraining Tier 1 models ({len(tiers[1])} products)...")
    for i, (product, category, months, units) in enumerate(tiers[1]):
        if (i + 1) % 10 == 0 or i == len(tiers[1]) - 1:
            print(f"  Progress: {i+1}/{len(tiers[1])}")

        df = prepare_prophet_data(product, monthly_df, min_date, max_date)
        model = train_prophet_model(df, tier=1, months_of_data=months)
        forecast = generate_forecast(model, FORECAST_MONTHS)

        # Calculate metrics for top products
        if units >= 100:
            metrics = calculate_model_metrics(model, df)
            product_metrics[product] = metrics

        # Create visualization for top products
        if units >= 200 and HAS_VISUALIZATION:
            create_product_forecast_plot(
                product, df, forecast, model, config.OUTPUT_DIR
            )

        # Extract future forecasts only
        future_mask = forecast["ds"] > max_date
        future_forecast = forecast[future_mask][
            ["ds", "yhat", "yhat_lower", "yhat_upper"]
        ].copy()
        future_forecast = floor_forecasts(future_forecast)

        for _, row in future_forecast.iterrows():
            all_forecasts.append(
                {
                    "product_handle": product,
                    "category": category,
                    "forecast_month": row["ds"].strftime("%Y-%m"),
                    "forecast_units": row["yhat"],
                    "lower_bound": row["yhat_lower"],
                    "upper_bound": row["yhat_upper"],
                    "model_tier": 1,
                    "training_months": months,
                }
            )

    # Tier 2 products (simple Prophet)
    print(f"\nTraining Tier 2 models ({len(tiers[2])} products)...")
    for i, (product, category, months, units) in enumerate(tiers[2]):
        if (i + 1) % 10 == 0 or i == len(tiers[2]) - 1:
            print(f"  Progress: {i+1}/{len(tiers[2])}")

        df = prepare_prophet_data(product, monthly_df, min_date, max_date)
        model = train_prophet_model(df, tier=2, months_of_data=months)
        forecast = generate_forecast(model, FORECAST_MONTHS)

        # Extract future forecasts only
        future_mask = forecast["ds"] > max_date
        future_forecast = forecast[future_mask][
            ["ds", "yhat", "yhat_lower", "yhat_upper"]
        ].copy()
        future_forecast = floor_forecasts(future_forecast)

        for _, row in future_forecast.iterrows():
            all_forecasts.append(
                {
                    "product_handle": product,
                    "category": category,
                    "forecast_month": row["ds"].strftime("%Y-%m"),
                    "forecast_units": row["yhat"],
                    "lower_bound": row["yhat_lower"],
                    "upper_bound": row["yhat_upper"],
                    "model_tier": 2,
                    "training_months": months,
                }
            )

    # Tier 3 products (category average fallback)
    print(f"\nGenerating Tier 3 fallback forecasts ({len(tiers[3])} products)...")
    for product, category, months, units in tiers[3]:
        forecast = generate_tier3_forecast(
            product, category, monthly_df, FORECAST_MONTHS, max_date
        )
        forecast = floor_forecasts(forecast)

        for _, row in forecast.iterrows():
            all_forecasts.append(
                {
                    "product_handle": product,
                    "category": category,
                    "forecast_month": row["ds"].strftime("%Y-%m"),
                    "forecast_units": row["yhat"],
                    "lower_bound": row["yhat_lower"],
                    "upper_bound": row["yhat_upper"],
                    "model_tier": 3,
                    "training_months": months,
                }
            )

    # Create results DataFrame
    results_df = pd.DataFrame(all_forecasts)
    results_df = results_df.sort_values(
        ["forecast_month", "forecast_units"], ascending=[True, False]
    )

    # Create summary visualization
    print("\nCreating visualizations...")
    if HAS_VISUALIZATION:
        create_summary_visualization(results_df, config.OUTPUT_DIR)

    # Generate diagnostics report
    print("\nGenerating diagnostics report...")
    report = generate_diagnostics_report(tiers, results_df, product_metrics, monthly_df)

    # Save outputs
    print("\n" + "=" * 80)
    print("SAVING OUTPUTS")
    print("=" * 80)

    # Save forecasts
    results_df.to_csv(FORECASTS_FILE, index=False)
    print(f"  Saved: {FORECASTS_FILE}")

    # Save report
    with open(DIAGNOSTICS_FILE, "w") as f:
        f.write(report)
    print(f"  Saved: {DIAGNOSTICS_FILE}")

    # Print summary
    print("\n" + "=" * 80)
    print("FORECASTING COMPLETE")
    print("=" * 80)
    print(f"  Products forecasted: {results_df['product_handle'].nunique()}")
    print(f"  Forecast records: {len(results_df)}")
    print(f"  Forecast months: {results_df['forecast_month'].nunique()}")

    # Next month summary
    next_month = results_df["forecast_month"].min()
    next_month_total = results_df[results_df["forecast_month"] == next_month][
        "forecast_units"
    ].sum()
    print(f"\n  Next month ({next_month}) total forecast: {next_month_total:,} units")

    return results_df, tiers, product_metrics


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    results_df, tiers, metrics = run_all_forecasts()
