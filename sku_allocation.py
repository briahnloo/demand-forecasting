"""
SKU allocation for the demand forecasting pipeline.

This module converts product-level forecasts to SKU-level forecasts by applying
size distribution ratios. It implements a blending strategy based on sample size
confidence to combine product-specific and category-level ratios.

Stage 2 of Forecasting Pipeline:
- Input: Product forecasts (from product_forecast.py)
- Input: Size ratios (from size_allocation.py)
- Output: SKU-level forecasts with confidence intervals

Usage:
    python sku_allocation.py
"""

import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import config

# Try to import visualization libraries
try:
    import matplotlib.pyplot as plt

    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False


# =============================================================================
# CONFIGURATION
# =============================================================================

# Blending weight thresholds based on sample size (total product units sold)
HIGH_CONFIDENCE_THRESHOLD = 100  # 80% product, 20% category
MEDIUM_CONFIDENCE_THRESHOLD = 50  # 50% product, 50% category
LOW_CONFIDENCE_THRESHOLD = 0  # 20% product, 80% category
# Below LOW_CONFIDENCE (0 sales): 100% category

# Blending weights
WEIGHTS = {
    "high": 0.80,  # 80% product-specific
    "medium": 0.50,  # 50% product-specific
    "low": 0.20,  # 20% product-specific
    "none": 0.00,  # 100% category
}

# Output paths
SKU_FORECASTS_FILE = os.path.join(config.OUTPUT_DIR, "sku_forecasts.csv")
ALLOCATION_REPORT_FILE = os.path.join(config.OUTPUT_DIR, "sku_allocation_report.md")


# =============================================================================
# DATA LOADING
# =============================================================================


def load_product_forecasts():
    """Load product-level forecasts."""
    forecasts_file = os.path.join(config.OUTPUT_DIR, "product_forecasts.csv")
    return pd.read_csv(forecasts_file)


def load_category_ratios():
    """Load category-level size ratios."""
    ratios_file = os.path.join(config.OUTPUT_DIR, "category_size_ratios.csv")
    return pd.read_csv(ratios_file)


def load_product_ratios():
    """Load product-level size ratios."""
    ratios_file = os.path.join(config.OUTPUT_DIR, "product_size_ratios.csv")
    return pd.read_csv(ratios_file)


def load_sku_mapping():
    """Load SKU-to-product mapping."""
    mapping_file = os.path.join(config.OUTPUT_DIR, "sku_product_mapping.csv")
    return pd.read_csv(mapping_file)


# =============================================================================
# RATIO RETRIEVAL AND BLENDING
# =============================================================================


def get_category_ratios_dict(category, category_ratios_df):
    """
    Get size ratios for a category as a dictionary.

    Args:
        category: Product category (HOODIE, TEE, etc.)
        category_ratios_df: Category ratios DataFrame

    Returns:
        dict: {size: ratio} mapping
    """
    cat_data = category_ratios_df[category_ratios_df["category"] == category]
    if len(cat_data) == 0:
        return {}
    return dict(zip(cat_data["size"], cat_data["pct_of_category"]))


def get_product_ratios_dict(product_handle, product_ratios_df):
    """
    Get size ratios for a product as a dictionary.

    Args:
        product_handle: Product identifier
        product_ratios_df: Product ratios DataFrame

    Returns:
        tuple: (ratios_dict, sample_size) or ({}, 0) if not found
    """
    prod_data = product_ratios_df[product_ratios_df["product_handle"] == product_handle]
    if len(prod_data) == 0:
        return {}, 0

    sample_size = prod_data["sample_size"].iloc[0]
    ratios = dict(zip(prod_data["size"], prod_data["pct_of_product"]))
    return ratios, sample_size


def determine_blend_weight(sample_size):
    """
    Determine the blending weight based on sample size.

    Args:
        sample_size: Total units sold for the product

    Returns:
        tuple: (weight, confidence_level_name)
    """
    if sample_size >= HIGH_CONFIDENCE_THRESHOLD:
        return WEIGHTS["high"], "high"
    elif sample_size >= MEDIUM_CONFIDENCE_THRESHOLD:
        return WEIGHTS["medium"], "medium"
    elif sample_size > LOW_CONFIDENCE_THRESHOLD:
        return WEIGHTS["low"], "low"
    else:
        return WEIGHTS["none"], "none"


def blend_ratios(product_ratios, category_ratios, weight):
    """
    Blend product-specific and category ratios.

    Args:
        product_ratios: dict of product-specific {size: ratio}
        category_ratios: dict of category {size: ratio}
        weight: Weight for product ratios (0.0 to 1.0)

    Returns:
        dict: Blended {size: ratio}, normalized to sum to 1.0
    """
    # If no product ratios or weight is 0, use pure category
    if not product_ratios or weight == 0:
        return category_ratios.copy()

    # If no category ratios, use pure product
    if not category_ratios:
        return product_ratios.copy()

    # Get all sizes from both sources
    all_sizes = set(product_ratios.keys()) | set(category_ratios.keys())

    blended = {}
    for size in all_sizes:
        prod_ratio = product_ratios.get(size, 0)
        cat_ratio = category_ratios.get(size, 0)

        # Weighted blend
        blended[size] = (weight * prod_ratio) + ((1 - weight) * cat_ratio)

    # Normalize to ensure sum = 1.0
    total = sum(blended.values())
    if total > 0:
        blended = {k: v / total for k, v in blended.items()}

    return blended


def get_blended_ratios(product_handle, category, product_ratios_df, category_ratios_df):
    """
    Get blended size ratios for a product based on sample size confidence.

    Args:
        product_handle: Product identifier
        category: Product category
        product_ratios_df: Product ratios DataFrame
        category_ratios_df: Category ratios DataFrame

    Returns:
        tuple: (blended_ratios_dict, blend_weight, confidence_level, sample_size)
    """
    # Get category ratios (always available as fallback)
    category_ratios = get_category_ratios_dict(category, category_ratios_df)

    # Get product ratios and sample size
    product_ratios, sample_size = get_product_ratios_dict(
        product_handle, product_ratios_df
    )

    # Determine blend weight
    weight, confidence = determine_blend_weight(sample_size)

    # Blend ratios
    blended = blend_ratios(product_ratios, category_ratios, weight)

    # Determine ratio source
    if weight == 0:
        ratio_source = "category"
    elif weight == 1:
        ratio_source = "product"
    else:
        ratio_source = "blended"

    return blended, weight, confidence, sample_size, ratio_source


# =============================================================================
# SMART ROUNDING
# =============================================================================


def smart_round(allocations, target_total):
    """
    Round allocations to integers while preserving the target total.

    Uses largest remainder method (Hamilton method) to distribute rounding.

    Args:
        allocations: dict of {size: float_allocation}
        target_total: Target sum (integer)

    Returns:
        dict: {size: int_allocation} summing to target_total
    """
    if not allocations or target_total <= 0:
        return {k: 0 for k in allocations}

    # Floor all values first
    floored = {k: int(v) for k, v in allocations.items()}

    # Calculate remainders
    remainders = {k: allocations[k] - floored[k] for k in allocations}

    # Current sum after flooring
    current_sum = sum(floored.values())

    # How many units we need to add
    units_to_add = target_total - current_sum

    # Sort sizes by remainder (descending) to determine who gets extra units
    sorted_by_remainder = sorted(
        remainders.keys(), key=lambda x: remainders[x], reverse=True
    )

    # Add units to sizes with largest remainders
    result = floored.copy()
    for i in range(min(units_to_add, len(sorted_by_remainder))):
        result[sorted_by_remainder[i]] += 1

    return result


# =============================================================================
# SKU ALLOCATION
# =============================================================================


def get_skus_for_product(product_handle, sku_mapping_df):
    """
    Get all SKUs for a product from the mapping.

    Args:
        product_handle: Product identifier
        sku_mapping_df: SKU mapping DataFrame

    Returns:
        DataFrame with sku, size columns for this product
    """
    return sku_mapping_df[sku_mapping_df["product_handle"] == product_handle][
        ["sku", "size"]
    ].copy()


def allocate_product_to_skus(
    product_handle,
    category,
    forecast_units,
    lower_bound,
    upper_bound,
    forecast_month,
    model_tier,
    training_months,
    product_ratios_df,
    category_ratios_df,
    sku_mapping_df,
):
    """
    Allocate a product forecast to individual SKUs.

    Args:
        product_handle: Product identifier
        category: Product category
        forecast_units: Point forecast (units)
        lower_bound: Lower confidence bound
        upper_bound: Upper confidence bound
        forecast_month: Forecast period
        model_tier: Forecasting tier (1, 2, or 3)
        training_months: Months of training data
        product_ratios_df: Product ratios DataFrame
        category_ratios_df: Category ratios DataFrame
        sku_mapping_df: SKU mapping DataFrame

    Returns:
        list of dicts, one per SKU allocation
    """
    # Get blended ratios
    ratios, blend_weight, confidence, sample_size, ratio_source = get_blended_ratios(
        product_handle, category, product_ratios_df, category_ratios_df
    )

    if not ratios:
        # No ratios available - this shouldn't happen but handle gracefully
        return []

    # Get SKUs for this product
    product_skus = get_skus_for_product(product_handle, sku_mapping_df)

    # Handle case where product has no SKUs in mapping
    if len(product_skus) == 0:
        # Create synthetic allocations based on ratios only
        allocations = []
        raw_allocs = {size: forecast_units * ratio for size, ratio in ratios.items()}
        rounded_allocs = smart_round(raw_allocs, int(forecast_units))

        # Calculate bounds proportionally
        raw_lower = {size: lower_bound * ratio for size, ratio in ratios.items()}
        raw_upper = {size: upper_bound * ratio for size, ratio in ratios.items()}
        rounded_lower = smart_round(raw_lower, int(lower_bound))
        rounded_upper = smart_round(raw_upper, int(upper_bound))

        for size, units in rounded_allocs.items():
            allocations.append(
                {
                    "sku": f"SYNTHETIC-{product_handle}-{size}".upper(),
                    "product_handle": product_handle,
                    "category": category,
                    "size": size,
                    "forecast_month": forecast_month,
                    "forecast_units": units,
                    "lower_bound": rounded_lower.get(size, 0),
                    "upper_bound": rounded_upper.get(size, units),
                    "ratio_source": ratio_source,
                    "blend_weight": blend_weight,
                    "confidence_level": confidence,
                    "sample_size": sample_size,
                    "model_tier": model_tier,
                    "training_months": training_months,
                    "sku_status": "synthetic",
                }
            )
        return allocations

    # Map sizes to SKUs
    size_to_sku = dict(zip(product_skus["size"], product_skus["sku"]))
    available_sizes = set(product_skus["size"])

    # Filter ratios to only sizes that have SKUs
    # Redistribute ratios for missing sizes
    filtered_ratios = {}
    for size, ratio in ratios.items():
        if size in available_sizes:
            filtered_ratios[size] = ratio

    # Handle sizes in SKU mapping but not in ratios (new sizes)
    for size in available_sizes:
        if size not in filtered_ratios:
            # Assign a small ratio based on category, or equal share
            cat_ratios = get_category_ratios_dict(category, category_ratios_df)
            if size in cat_ratios:
                filtered_ratios[size] = cat_ratios[size]
            else:
                # Equal share among unmapped sizes
                filtered_ratios[size] = 1.0 / len(available_sizes)

    # Normalize filtered ratios
    total = sum(filtered_ratios.values())
    if total > 0:
        filtered_ratios = {k: v / total for k, v in filtered_ratios.items()}

    # Calculate raw allocations
    raw_forecast_allocs = {
        size: forecast_units * ratio for size, ratio in filtered_ratios.items()
    }
    raw_lower_allocs = {
        size: lower_bound * ratio for size, ratio in filtered_ratios.items()
    }
    raw_upper_allocs = {
        size: upper_bound * ratio for size, ratio in filtered_ratios.items()
    }

    # Smart round to preserve totals
    rounded_forecast = smart_round(raw_forecast_allocs, int(forecast_units))
    rounded_lower = smart_round(raw_lower_allocs, int(lower_bound))
    rounded_upper = smart_round(raw_upper_allocs, int(upper_bound))

    # Build allocation records
    allocations = []
    for size in filtered_ratios.keys():
        sku = size_to_sku.get(size, f"UNKNOWN-{product_handle}-{size}".upper())

        # Determine if this SKU had historical sales
        prod_ratios, _ = get_product_ratios_dict(product_handle, product_ratios_df)
        had_sales = size in prod_ratios

        allocations.append(
            {
                "sku": sku,
                "product_handle": product_handle,
                "category": category,
                "size": size,
                "forecast_month": forecast_month,
                "forecast_units": rounded_forecast.get(size, 0),
                "lower_bound": rounded_lower.get(size, 0),
                "upper_bound": rounded_upper.get(size, rounded_forecast.get(size, 0)),
                "ratio_source": ratio_source,
                "blend_weight": blend_weight,
                "confidence_level": confidence,
                "sample_size": sample_size,
                "model_tier": model_tier,
                "training_months": training_months,
                "sku_status": "active" if had_sales else "no_historical_sales",
            }
        )

    return allocations


def allocate_all_products(
    forecasts_df, product_ratios_df, category_ratios_df, sku_mapping_df
):
    """
    Allocate all product forecasts to SKUs.

    Args:
        forecasts_df: Product forecasts DataFrame
        product_ratios_df: Product ratios DataFrame
        category_ratios_df: Category ratios DataFrame
        sku_mapping_df: SKU mapping DataFrame

    Returns:
        DataFrame with all SKU-level forecasts
    """
    all_allocations = []

    for _, row in forecasts_df.iterrows():
        allocations = allocate_product_to_skus(
            product_handle=row["product_handle"],
            category=row["category"],
            forecast_units=row["forecast_units"],
            lower_bound=row["lower_bound"],
            upper_bound=row["upper_bound"],
            forecast_month=row["forecast_month"],
            model_tier=row["model_tier"],
            training_months=row["training_months"],
            product_ratios_df=product_ratios_df,
            category_ratios_df=category_ratios_df,
            sku_mapping_df=sku_mapping_df,
        )
        all_allocations.extend(allocations)

    return pd.DataFrame(all_allocations)


# =============================================================================
# VALIDATION
# =============================================================================


def validate_allocations(sku_forecasts_df, product_forecasts_df):
    """
    Validate that SKU allocations match product totals.

    Args:
        sku_forecasts_df: SKU-level forecasts
        product_forecasts_df: Product-level forecasts

    Returns:
        dict with validation results
    """
    results = {
        "total_products": product_forecasts_df["product_handle"].nunique(),
        "total_skus": len(sku_forecasts_df),
        "mismatches": [],
        "negative_forecasts": 0,
        "all_valid": True,
    }

    # Check for negative forecasts
    negative = (sku_forecasts_df["forecast_units"] < 0).sum()
    results["negative_forecasts"] = negative
    if negative > 0:
        results["all_valid"] = False

    # Check product totals match
    for month in sku_forecasts_df["forecast_month"].unique():
        sku_month = sku_forecasts_df[sku_forecasts_df["forecast_month"] == month]
        prod_month = product_forecasts_df[
            product_forecasts_df["forecast_month"] == month
        ]

        # Sum by product
        sku_totals = sku_month.groupby("product_handle")["forecast_units"].sum()
        prod_totals = prod_month.set_index("product_handle")["forecast_units"]

        for product in prod_totals.index:
            expected = prod_totals[product]
            actual = sku_totals.get(product, 0)

            if abs(expected - actual) > 1:  # Allow 1 unit rounding tolerance
                results["mismatches"].append(
                    {
                        "product": product,
                        "month": month,
                        "expected": expected,
                        "actual": actual,
                        "diff": actual - expected,
                    }
                )
                results["all_valid"] = False

    return results


# =============================================================================
# REPORT GENERATION
# =============================================================================


def generate_allocation_report(
    sku_forecasts_df, product_forecasts_df, validation_results
):
    """Generate summary report for SKU allocation."""

    # Calculate statistics
    total_sku_forecasts = len(sku_forecasts_df)
    unique_skus = sku_forecasts_df["sku"].nunique()
    unique_products = sku_forecasts_df["product_handle"].nunique()

    # By ratio source
    ratio_sources = sku_forecasts_df.groupby("ratio_source")["sku"].nunique()

    # By confidence level
    confidence_levels = sku_forecasts_df.groupby("confidence_level")["sku"].nunique()

    # SKU status
    sku_status = sku_forecasts_df.groupby("sku_status")["sku"].nunique()

    # Next month summary
    next_month = sku_forecasts_df["forecast_month"].min()
    next_month_data = sku_forecasts_df[sku_forecasts_df["forecast_month"] == next_month]

    report = f"""# SKU Allocation Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Executive Summary

Product-level forecasts have been allocated to individual SKUs using size distribution ratios.
The allocation uses a blending strategy based on sample size confidence.

**Key Results:**
- **{unique_products}** products allocated
- **{unique_skus}** unique SKUs forecasted
- **{total_sku_forecasts}** total SKU-month forecast records
- **{validation_results['negative_forecasts']}** negative forecasts (should be 0)

---

## 1. Blending Strategy

| Confidence | Sample Size | Product Weight | Category Weight | SKUs |
|------------|-------------|----------------|-----------------|------|
| High | 100+ units | 80% | 20% | {confidence_levels.get('high', 0)} |
| Medium | 50-99 units | 50% | 50% | {confidence_levels.get('medium', 0)} |
| Low | 1-49 units | 20% | 80% | {confidence_levels.get('low', 0)} |
| None | 0 units | 0% | 100% | {confidence_levels.get('none', 0)} |

---

## 2. Ratio Source Distribution

| Source | SKUs | Description |
|--------|------|-------------|
| product | {ratio_sources.get('product', 0)} | 100% product-specific ratios |
| blended | {ratio_sources.get('blended', 0)} | Weighted blend of product + category |
| category | {ratio_sources.get('category', 0)} | 100% category ratios |

---

## 3. SKU Status

| Status | SKUs | Description |
|--------|------|-------------|
| active | {sku_status.get('active', 0)} | SKUs with historical sales |
| no_historical_sales | {sku_status.get('no_historical_sales', 0)} | SKUs without historical sales |
| synthetic | {sku_status.get('synthetic', 0)} | SKUs not in mapping (generated) |

---

## 4. Forecast Summary ({next_month})

### By Category

"""
    # Category summary
    cat_summary = (
        next_month_data.groupby("category")
        .agg({"sku": "nunique", "forecast_units": "sum"})
        .sort_values("forecast_units", ascending=False)
    )

    report += "| Category | SKUs | Forecasted Units |\n"
    report += "|----------|------|------------------|\n"
    for cat, row in cat_summary.iterrows():
        report += f"| {cat} | {row['sku']} | {row['forecast_units']:,} |\n"

    report += f"\n**Total:** {next_month_data['forecast_units'].sum():,} units\n"

    # Top SKUs
    report += """
---

## 5. Top 20 SKUs by Forecast ({})

""".format(next_month)

    top_skus = next_month_data.nlargest(20, "forecast_units")
    report += "| SKU | Product | Size | Forecast | Lower | Upper | Source |\n"
    report += "|-----|---------|------|----------|-------|-------|--------|\n"
    for _, row in top_skus.iterrows():
        report += f"| {row['sku'][:30]} | {row['product_handle'][:20]} | {row['size']} | {row['forecast_units']} | {row['lower_bound']} | {row['upper_bound']} | {row['ratio_source']} |\n"

    # Validation results
    report += """
---

## 6. Validation Results

"""
    if validation_results["all_valid"]:
        report += "All validations passed.\n"
    else:
        report += "**Issues detected:**\n\n"
        if validation_results["negative_forecasts"] > 0:
            report += f"- {validation_results['negative_forecasts']} negative forecasts found\n"
        if validation_results["mismatches"]:
            report += (
                f"- {len(validation_results['mismatches'])} product total mismatches\n"
            )
            for m in validation_results["mismatches"][:5]:
                report += f"  - {m['product']} ({m['month']}): expected {m['expected']}, got {m['actual']}\n"

    # Sample allocation walkthrough
    report += """
---

## 7. Example Allocation Walkthrough

"""
    # Find a good example with blended ratios
    example_product = (
        next_month_data[next_month_data["ratio_source"] == "blended"][
            "product_handle"
        ].iloc[0]
        if len(next_month_data[next_month_data["ratio_source"] == "blended"]) > 0
        else next_month_data["product_handle"].iloc[0]
    )

    example_data = next_month_data[next_month_data["product_handle"] == example_product]
    product_total = example_data["forecast_units"].sum()

    report += f"**Product:** {example_product}\n"
    report += f"**Total Forecast:** {product_total} units\n"
    report += f"**Blend Weight:** {example_data['blend_weight'].iloc[0]:.0%} product-specific\n\n"

    report += "| Size | SKU | Forecast |\n"
    report += "|------|-----|----------|\n"
    for _, row in example_data.iterrows():
        report += f"| {row['size']} | {row['sku'][:35]} | {row['forecast_units']} |\n"

    report += f"\n**Sum:** {example_data['forecast_units'].sum()} units\n"

    report += """
---

## 8. Output Files

| File | Description |
|------|-------------|
| `sku_forecasts.csv` | Complete SKU-level forecasts |
| `sku_allocation_report.md` | This summary report |

---

## 9. Usage in Inventory Planning

```python
import pandas as pd

# Load SKU forecasts
sku_forecasts = pd.read_csv('outputs/sku_forecasts.csv')

# Filter to next month
next_month = sku_forecasts[sku_forecasts['forecast_month'] == sku_forecasts['forecast_month'].min()]

# Get forecast for a specific SKU
sku = next_month['sku'].iloc[0]
forecast = next_month[next_month['sku'] == sku]
print(f"Forecast: {forecast['forecast_units'].values[0]} units")
print(f"Range: {forecast['lower_bound'].values[0]} - {forecast['upper_bound'].values[0]}")

# Aggregate by category for purchasing
by_category = next_month.groupby('category')['forecast_units'].sum()
```

---

*Report generated by sku_allocation.py*
"""

    return report


# =============================================================================
# VISUALIZATION
# =============================================================================


def create_allocation_visualizations(sku_forecasts_df, output_dir):
    """Create visualizations for SKU allocation."""
    if not HAS_VISUALIZATION:
        print("  Skipping visualizations (matplotlib not available)")
        return

    next_month = sku_forecasts_df["forecast_month"].min()
    next_month_data = sku_forecasts_df[sku_forecasts_df["forecast_month"] == next_month]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Forecast by category
    ax = axes[0, 0]
    cat_totals = (
        next_month_data.groupby("category")["forecast_units"]
        .sum()
        .sort_values(ascending=True)
    )
    cat_totals.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"SKU Forecast by Category ({next_month})", fontweight="bold")
    ax.set_xlabel("Forecasted Units")

    # 2. Forecast by size (for main categories)
    ax = axes[0, 1]
    main_cats = ["TEE", "ZIPUP", "HOODIE", "SWEATS"]
    main_data = next_month_data[next_month_data["category"].isin(main_cats)]
    size_order = ["XS", "S", "M", "L", "XL", "XXL", "XXXL"]
    size_totals = main_data.groupby("size")["forecast_units"].sum()
    size_totals = size_totals.reindex([s for s in size_order if s in size_totals.index])
    size_totals.plot(kind="bar", ax=ax, color="coral")
    ax.set_title(f"SKU Forecast by Size ({next_month})", fontweight="bold")
    ax.set_ylabel("Forecasted Units")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    # 3. Ratio source distribution
    ax = axes[1, 0]
    source_counts = next_month_data["ratio_source"].value_counts()
    colors = {"product": "#2ecc71", "blended": "#3498db", "category": "#f39c12"}
    source_counts.plot(
        kind="pie",
        ax=ax,
        colors=[colors.get(s, "gray") for s in source_counts.index],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_title("Ratio Source Distribution", fontweight="bold")
    ax.set_ylabel("")

    # 4. Top 15 SKUs
    ax = axes[1, 1]
    top_skus = next_month_data.nlargest(15, "forecast_units")
    y_pos = range(len(top_skus))
    ax.barh(y_pos, top_skus["forecast_units"], color="purple", alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [s[:25] + "..." if len(s) > 25 else s for s in top_skus["sku"]], fontsize=8
    )
    ax.set_title(f"Top 15 SKUs by Forecast ({next_month})", fontweight="bold")
    ax.set_xlabel("Forecasted Units")

    plt.suptitle("SKU Allocation Summary", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "sku_allocation_summary.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("  Saved: sku_allocation_summary.png")


# =============================================================================
# MAIN EXECUTION
# =============================================================================


def main():
    """Main execution function."""
    print("=" * 80)
    print("SKU ALLOCATION - PRODUCT TO SKU FORECAST CONVERSION")
    print("=" * 80)

    # Ensure output directory exists
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Load data
    print("\nLoading data...")
    product_forecasts = load_product_forecasts()
    category_ratios = load_category_ratios()
    product_ratios = load_product_ratios()
    sku_mapping = load_sku_mapping()

    print(f"  Product forecasts: {len(product_forecasts)} records")
    print(f"  Products: {product_forecasts['product_handle'].nunique()}")
    print(f"  SKUs in mapping: {len(sku_mapping)}")

    # Allocate forecasts
    print("\nAllocating product forecasts to SKUs...")
    sku_forecasts = allocate_all_products(
        product_forecasts, product_ratios, category_ratios, sku_mapping
    )
    print(f"  Generated {len(sku_forecasts)} SKU forecast records")
    print(f"  Unique SKUs: {sku_forecasts['sku'].nunique()}")

    # Validate
    print("\nValidating allocations...")
    validation = validate_allocations(sku_forecasts, product_forecasts)
    print(f"  Validation passed: {validation['all_valid']}")
    if not validation["all_valid"]:
        print(f"  Mismatches: {len(validation['mismatches'])}")
        print(f"  Negative forecasts: {validation['negative_forecasts']}")

    # Create visualizations
    print("\nCreating visualizations...")
    create_allocation_visualizations(sku_forecasts, config.OUTPUT_DIR)

    # Generate report
    print("\nGenerating allocation report...")
    report = generate_allocation_report(sku_forecasts, product_forecasts, validation)

    # Save outputs
    print("\n" + "=" * 80)
    print("SAVING OUTPUTS")
    print("=" * 80)

    # Save SKU forecasts
    sku_forecasts.to_csv(SKU_FORECASTS_FILE, index=False)
    print(f"  Saved: {SKU_FORECASTS_FILE}")

    # Save report
    with open(ALLOCATION_REPORT_FILE, "w") as f:
        f.write(report)
    print(f"  Saved: {ALLOCATION_REPORT_FILE}")

    # Print summary
    print("\n" + "=" * 80)
    print("ALLOCATION COMPLETE")
    print("=" * 80)

    next_month = sku_forecasts["forecast_month"].min()
    next_month_total = sku_forecasts[sku_forecasts["forecast_month"] == next_month][
        "forecast_units"
    ].sum()

    print(f"  SKU forecasts generated: {len(sku_forecasts)}")
    print(f"  Unique SKUs: {sku_forecasts['sku'].nunique()}")
    print(f"  Next month ({next_month}) total: {next_month_total:,} units")

    # Confidence level summary
    print("\n  By confidence level:")
    conf_summary = (
        sku_forecasts[sku_forecasts["forecast_month"] == next_month]
        .groupby("confidence_level")["forecast_units"]
        .sum()
    )
    for level, units in conf_summary.items():
        print(f"    {level}: {units:,} units")

    return sku_forecasts, validation


if __name__ == "__main__":
    sku_forecasts, validation = main()
