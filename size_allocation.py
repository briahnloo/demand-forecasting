"""
Size distribution analysis for the demand forecasting pipeline.

This module calculates size distribution ratios at category and product levels
for allocating product-level forecasts to individual SKUs.

Key insight: Size preferences are stable because they reflect the customer base's
body sizes. Historical size ratios predict future size splits reliably.

Outputs:
- category_size_ratios.csv: Category-level size distributions
- product_size_ratios.csv: Product-level size distributions
- size_distribution_analysis.md: Written findings and anomalies
- Visualization files in outputs/

Usage:
    python size_allocation.py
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
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import seaborn as sns

    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False
    print("Warning: matplotlib/seaborn not available. Visualizations will be skipped.")


# =============================================================================
# CONFIGURATION
# =============================================================================

# Sample size thresholds for ratio reliability
HIGH_CONFIDENCE_THRESHOLD = 100  # 100+ units: use product-specific ratios
MODERATE_CONFIDENCE_THRESHOLD = 50  # 50-99 units: blend product + category
LOW_CONFIDENCE_THRESHOLD = 50  # <50 units: rely on category ratios

# Anomaly detection threshold (z-score)
ANOMALY_Z_THRESHOLD = (
    2.0  # Flag if product's size ratio deviates >2 std from category mean
)

# Output file paths
CATEGORY_RATIOS_FILE = os.path.join(config.OUTPUT_DIR, "category_size_ratios.csv")
PRODUCT_RATIOS_FILE = os.path.join(config.OUTPUT_DIR, "product_size_ratios.csv")
ANALYSIS_REPORT_FILE = os.path.join(config.OUTPUT_DIR, "size_distribution_analysis.md")


# =============================================================================
# DATA LOADING
# =============================================================================


def load_sales_data():
    """
    Load prepared daily sales data.

    Returns:
        DataFrame with columns: date, sku, units_sold, product_handle, category, size
    """
    df = pd.read_csv(config.DAILY_SALES_FILE)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_sku_mapping():
    """
    Load SKU-to-product mapping.

    Returns:
        DataFrame with columns: sku, product_handle, product_title, category, size
    """
    return pd.read_csv(config.SKU_MAPPING_FILE)


# =============================================================================
# CATEGORY-LEVEL SIZE RATIOS
# =============================================================================


def calculate_category_size_ratios(sales_df):
    """
    Calculate size distribution ratios for each product category.

    Args:
        sales_df: Daily sales DataFrame with category, size, units_sold columns

    Returns:
        DataFrame with columns: category, size, units_sold, pct_of_category
    """
    # Filter out records with missing size
    valid_sales = sales_df[sales_df["size"].notna()].copy()

    # Aggregate units by category and size
    category_size_totals = (
        valid_sales.groupby(["category", "size"])["units_sold"].sum().reset_index()
    )

    # Calculate category totals
    category_totals = valid_sales.groupby("category")["units_sold"].sum().reset_index()
    category_totals.columns = ["category", "category_total"]

    # Merge and calculate percentages
    result = category_size_totals.merge(category_totals, on="category")
    result["pct_of_category"] = result["units_sold"] / result["category_total"]

    # Sort by category and size order
    result["size_order"] = result["size"].map(config.SIZE_ORDER).fillna(999)
    result = result.sort_values(["category", "size_order"])
    result = result.drop(columns=["category_total", "size_order"])

    return result


def get_category_ratios(category, category_ratios_df=None):
    """
    Get size distribution ratios for a specific category.

    Args:
        category: Category name (HOODIE, TEE, etc.)
        category_ratios_df: Pre-loaded category ratios (optional, will load if not provided)

    Returns:
        dict: {size: ratio} mapping, ratios sum to 1.0
    """
    if category_ratios_df is None:
        category_ratios_df = pd.read_csv(CATEGORY_RATIOS_FILE)

    cat_data = category_ratios_df[category_ratios_df["category"] == category]

    if len(cat_data) == 0:
        return {}

    return dict(zip(cat_data["size"], cat_data["pct_of_category"]))


# =============================================================================
# PRODUCT-LEVEL SIZE RATIOS
# =============================================================================


def calculate_product_size_ratios(sales_df):
    """
    Calculate size distribution ratios for each product.

    Args:
        sales_df: Daily sales DataFrame

    Returns:
        DataFrame with columns: product_handle, category, size, units_sold,
                                pct_of_product, sample_size
    """
    # Filter out records with missing size or product_handle
    valid_sales = sales_df[
        (sales_df["size"].notna()) & (sales_df["product_handle"].notna())
    ].copy()

    # Aggregate units by product and size
    product_size_totals = (
        valid_sales.groupby(["product_handle", "category", "size"])["units_sold"]
        .sum()
        .reset_index()
    )

    # Calculate product totals (sample_size)
    product_totals = (
        valid_sales.groupby("product_handle")["units_sold"].sum().reset_index()
    )
    product_totals.columns = ["product_handle", "sample_size"]

    # Merge and calculate percentages
    result = product_size_totals.merge(product_totals, on="product_handle")
    result["pct_of_product"] = result["units_sold"] / result["sample_size"]

    # Sort by product and size order
    result["size_order"] = result["size"].map(config.SIZE_ORDER).fillna(999)
    result = result.sort_values(["product_handle", "size_order"])
    result = result.drop(columns=["size_order"])

    return result


def get_product_ratios(product_handle, product_ratios_df=None):
    """
    Get size distribution ratios for a specific product.

    Args:
        product_handle: Product identifier
        product_ratios_df: Pre-loaded product ratios (optional)

    Returns:
        dict: {size: ratio} mapping
    """
    if product_ratios_df is None:
        product_ratios_df = pd.read_csv(PRODUCT_RATIOS_FILE)

    prod_data = product_ratios_df[product_ratios_df["product_handle"] == product_handle]

    if len(prod_data) == 0:
        return {}

    return dict(zip(prod_data["size"], prod_data["pct_of_product"]))


# =============================================================================
# BLENDED RATIOS (SAMPLE SIZE-WEIGHTED)
# =============================================================================


def get_blended_ratios(
    product_handle, category, product_ratios_df=None, category_ratios_df=None
):
    """
    Get blended size ratios based on sample size thresholds.

    Blending logic:
    - 100+ units: 100% product-specific ratios
    - 50-99 units: 70% product + 30% category
    - <50 units: 100% category ratios
    - 0 units (new product): 100% category ratios

    Args:
        product_handle: Product identifier
        category: Product category
        product_ratios_df: Pre-loaded product ratios (optional)
        category_ratios_df: Pre-loaded category ratios (optional)

    Returns:
        dict: {size: ratio} mapping, ratios sum to 1.0
    """
    # Load data if not provided
    if product_ratios_df is None:
        try:
            product_ratios_df = pd.read_csv(PRODUCT_RATIOS_FILE)
        except FileNotFoundError:
            product_ratios_df = pd.DataFrame()

    if category_ratios_df is None:
        try:
            category_ratios_df = pd.read_csv(CATEGORY_RATIOS_FILE)
        except FileNotFoundError:
            return {}

    # Get category ratios (fallback)
    category_ratios = get_category_ratios(category, category_ratios_df)

    if len(category_ratios) == 0:
        return {}

    # Get product data
    prod_data = product_ratios_df[product_ratios_df["product_handle"] == product_handle]

    if len(prod_data) == 0:
        # New product - use pure category ratios
        return category_ratios

    # Get sample size
    sample_size = prod_data["sample_size"].iloc[0]
    product_ratios = dict(zip(prod_data["size"], prod_data["pct_of_product"]))

    # Determine blending weights
    if sample_size >= HIGH_CONFIDENCE_THRESHOLD:
        # High confidence - use 100% product ratios
        return product_ratios

    elif sample_size >= MODERATE_CONFIDENCE_THRESHOLD:
        # Moderate confidence - blend 70% product + 30% category
        product_weight = 0.7
        category_weight = 0.3

    else:
        # Low confidence - use 100% category ratios
        return category_ratios

    # Perform blending
    all_sizes = set(product_ratios.keys()) | set(category_ratios.keys())
    blended = {}

    for size in all_sizes:
        prod_ratio = product_ratios.get(size, 0)
        cat_ratio = category_ratios.get(size, 0)
        blended[size] = (product_weight * prod_ratio) + (category_weight * cat_ratio)

    # Normalize to ensure sum = 1.0
    total = sum(blended.values())
    if total > 0:
        blended = {k: v / total for k, v in blended.items()}

    return blended


# =============================================================================
# RATIO RELIABILITY ANALYSIS
# =============================================================================


def analyze_ratio_reliability(product_ratios_df):
    """
    Analyze the reliability of product-level ratios based on sample sizes.

    Args:
        product_ratios_df: Product-level ratios DataFrame

    Returns:
        dict with reliability statistics and product lists
    """
    # Get unique products with their sample sizes
    product_samples = (
        product_ratios_df.groupby("product_handle")["sample_size"].first().reset_index()
    )

    # Classify by confidence level
    high_confidence = product_samples[
        product_samples["sample_size"] >= HIGH_CONFIDENCE_THRESHOLD
    ]
    moderate_confidence = product_samples[
        (product_samples["sample_size"] >= MODERATE_CONFIDENCE_THRESHOLD)
        & (product_samples["sample_size"] < HIGH_CONFIDENCE_THRESHOLD)
    ]
    low_confidence = product_samples[
        product_samples["sample_size"] < MODERATE_CONFIDENCE_THRESHOLD
    ]

    return {
        "high_confidence": {
            "count": len(high_confidence),
            "threshold": f"{HIGH_CONFIDENCE_THRESHOLD}+ units",
            "products": high_confidence["product_handle"].tolist(),
            "recommendation": "Use product-specific ratios",
        },
        "moderate_confidence": {
            "count": len(moderate_confidence),
            "threshold": f"{MODERATE_CONFIDENCE_THRESHOLD}-{HIGH_CONFIDENCE_THRESHOLD-1} units",
            "products": moderate_confidence["product_handle"].tolist(),
            "recommendation": "Blend product + category ratios (70/30)",
        },
        "low_confidence": {
            "count": len(low_confidence),
            "threshold": f"<{MODERATE_CONFIDENCE_THRESHOLD} units",
            "products": low_confidence["product_handle"].tolist(),
            "recommendation": "Use category ratios",
        },
        "total_products": len(product_samples),
        "sample_size_stats": {
            "mean": product_samples["sample_size"].mean(),
            "median": product_samples["sample_size"].median(),
            "min": product_samples["sample_size"].min(),
            "max": product_samples["sample_size"].max(),
        },
    }


# =============================================================================
# ANOMALY DETECTION
# =============================================================================


def detect_size_anomalies(product_ratios_df, category_ratios_df):
    """
    Detect products with unusual size distributions compared to their category.

    A product is flagged if any size ratio deviates by more than ANOMALY_Z_THRESHOLD
    standard deviations from the category average.

    Args:
        product_ratios_df: Product-level ratios DataFrame
        category_ratios_df: Category-level ratios DataFrame

    Returns:
        DataFrame with anomalous products and their deviations
    """
    # Create category ratio lookup
    cat_lookup = category_ratios_df.set_index(["category", "size"])[
        "pct_of_category"
    ].to_dict()

    # Calculate deviations for each product-size combination
    anomalies = []

    # Group by category to calculate category-level statistics
    for category in product_ratios_df["category"].unique():
        cat_products = product_ratios_df[product_ratios_df["category"] == category]

        # Get all sizes in this category
        sizes = cat_products["size"].unique()

        for size in sizes:
            # Get category average
            cat_avg = cat_lookup.get((category, size), 0)

            # Get all product ratios for this category-size
            size_data = cat_products[cat_products["size"] == size]

            if len(size_data) < 2:
                continue

            # Calculate standard deviation of product ratios
            ratios = size_data["pct_of_product"].values
            ratio_std = np.std(ratios)

            if ratio_std == 0:
                continue

            # Check each product
            for _, row in size_data.iterrows():
                z_score = (
                    (row["pct_of_product"] - cat_avg) / ratio_std
                    if ratio_std > 0
                    else 0
                )

                if abs(z_score) > ANOMALY_Z_THRESHOLD:
                    direction = "higher" if z_score > 0 else "lower"
                    anomalies.append(
                        {
                            "product_handle": row["product_handle"],
                            "category": category,
                            "size": size,
                            "product_ratio": row["pct_of_product"],
                            "category_avg": cat_avg,
                            "z_score": z_score,
                            "direction": direction,
                            "sample_size": row["sample_size"],
                            "interpretation": f"Size {size} sells {direction} than category average",
                        }
                    )

    anomalies_df = pd.DataFrame(anomalies)

    if len(anomalies_df) > 0:
        anomalies_df = anomalies_df.sort_values("z_score", key=abs, ascending=False)

    return anomalies_df


# =============================================================================
# VISUALIZATIONS
# =============================================================================


def create_visualizations(category_ratios_df, product_ratios_df, sales_df):
    """
    Create visualization charts for size distributions.

    Creates:
    - Size distribution by category (stacked bar chart)
    - Top 10 products vs category average comparison
    - Heatmap of size ratios across all products
    """
    if not HAS_VISUALIZATION:
        print("  Skipping visualizations (matplotlib not available)")
        return

    # Set style
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Category Size Distribution (Stacked Bar Chart)
    create_category_distribution_chart(category_ratios_df)

    # 2. Top 10 Products vs Category Average
    create_product_comparison_chart(product_ratios_df, category_ratios_df)

    # 3. Size Ratio Heatmap
    create_size_heatmap(product_ratios_df)

    # 4. Category pie charts
    create_category_pie_charts(category_ratios_df)


def create_category_distribution_chart(category_ratios_df):
    """Create stacked bar chart of size distribution by category."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Pivot data for stacking
    pivot = category_ratios_df.pivot(
        index="category", columns="size", values="pct_of_category"
    )

    # Reorder columns by size
    size_order = [
        s
        for s in ["XS", "S", "M", "L", "XL", "XXL", "2XL", "XXXL", "3XL", "OS"]
        if s in pivot.columns
    ]
    pivot = pivot[size_order]

    # Plot stacked bar
    pivot.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        colormap="viridis",
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_title(
        "Size Distribution by Product Category", fontsize=14, fontweight="bold"
    )
    ax.set_xlabel("Category", fontsize=12)
    ax.set_ylabel("Proportion of Sales", fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.legend(title="Size", bbox_to_anchor=(1.02, 1), loc="upper left")

    # Add percentage labels
    for i, category in enumerate(pivot.index):
        cumsum = 0
        for size in size_order:
            if size in pivot.columns and not pd.isna(pivot.loc[category, size]):
                val = pivot.loc[category, size]
                if val > 0.08:  # Only label if >8%
                    ax.text(
                        i,
                        cumsum + val / 2,
                        f"{val:.0%}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white",
                    )
                cumsum += val

    plt.tight_layout()
    plt.savefig(
        os.path.join(config.OUTPUT_DIR, "size_distribution_by_category.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("  Saved: size_distribution_by_category.png")


def create_product_comparison_chart(product_ratios_df, category_ratios_df):
    """Create comparison chart of top 10 products vs their category average."""
    # Get top 10 products by volume
    top_products = (
        product_ratios_df.groupby("product_handle")["sample_size"].first().nlargest(10)
    )

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes = axes.flatten()

    for idx, (product, sample_size) in enumerate(top_products.items()):
        ax = axes[idx]

        # Get product data
        prod_data = product_ratios_df[product_ratios_df["product_handle"] == product]
        category = prod_data["category"].iloc[0]

        # Get category data
        cat_data = category_ratios_df[category_ratios_df["category"] == category]

        # Prepare data for comparison
        sizes = sorted(
            set(prod_data["size"].tolist()) | set(cat_data["size"].tolist()),
            key=lambda x: config.SIZE_ORDER.get(x, 999),
        )

        x = np.arange(len(sizes))
        width = 0.35

        # Product ratios
        prod_vals = [
            prod_data[prod_data["size"] == s]["pct_of_product"].values[0]
            if s in prod_data["size"].values
            else 0
            for s in sizes
        ]

        # Category ratios
        cat_vals = [
            cat_data[cat_data["size"] == s]["pct_of_category"].values[0]
            if s in cat_data["size"].values
            else 0
            for s in sizes
        ]

        ax.bar(
            x - width / 2, prod_vals, width, label="Product", color="#2ecc71", alpha=0.8
        )
        ax.bar(
            x + width / 2,
            cat_vals,
            width,
            label=f"{category} Avg",
            color="#3498db",
            alpha=0.8,
        )

        ax.set_title(f"{product[:20]}...\n(n={sample_size})", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(sizes, fontsize=8)
        ax.set_ylim(0, 0.6)

        if idx == 0:
            ax.legend(fontsize=8)

    plt.suptitle(
        "Top 10 Products: Size Distribution vs Category Average",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.OUTPUT_DIR, "top_products_vs_category.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("  Saved: top_products_vs_category.png")


def create_size_heatmap(product_ratios_df):
    """Create heatmap of size ratios across products with sufficient data."""
    # Filter to products with enough data
    sufficient_data = product_ratios_df[
        product_ratios_df["sample_size"] >= MODERATE_CONFIDENCE_THRESHOLD
    ]

    if len(sufficient_data) == 0:
        print("  Skipping heatmap: no products with sufficient data")
        return

    # Pivot for heatmap
    pivot = sufficient_data.pivot_table(
        index="product_handle", columns="size", values="pct_of_product", aggfunc="first"
    )

    # Reorder columns
    size_order = [
        s
        for s in ["XS", "S", "M", "L", "XL", "XXL", "2XL", "XXXL", "3XL", "OS"]
        if s in pivot.columns
    ]
    pivot = pivot[size_order]

    # Limit to top 30 products for readability
    if len(pivot) > 30:
        top_products = (
            product_ratios_df.groupby("product_handle")["sample_size"]
            .first()
            .nlargest(30)
            .index
        )
        pivot = pivot.loc[pivot.index.isin(top_products)]

    fig, ax = plt.subplots(figsize=(10, max(8, len(pivot) * 0.3)))

    sns.heatmap(
        pivot.fillna(0),
        annot=True,
        fmt=".0%",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Proportion"},
        linewidths=0.5,
    )

    ax.set_title(
        "Size Distribution Heatmap (Products with 50+ units)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Size", fontsize=12)
    ax.set_ylabel("Product", fontsize=12)

    plt.tight_layout()
    plt.savefig(
        os.path.join(config.OUTPUT_DIR, "size_ratio_heatmap.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("  Saved: size_ratio_heatmap.png")


def create_category_pie_charts(category_ratios_df):
    """Create pie charts showing size distribution for each category."""
    categories = category_ratios_df["category"].unique()
    n_cats = len(categories)

    # Calculate grid dimensions
    n_cols = min(3, n_cats)
    n_rows = (n_cats + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if n_cats == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, 10))

    for idx, category in enumerate(categories):
        ax = axes[idx]
        cat_data = category_ratios_df[category_ratios_df["category"] == category].copy()
        cat_data = cat_data.sort_values(
            "size", key=lambda x: x.map(config.SIZE_ORDER).fillna(999)
        )

        wedges, texts, autotexts = ax.pie(
            cat_data["pct_of_category"],
            labels=cat_data["size"],
            autopct=lambda x: f"{x:.1f}%" if x > 5 else "",
            colors=colors[: len(cat_data)],
            startangle=90,
        )

        ax.set_title(
            f'{category}\n({cat_data["units_sold"].sum():,} units)',
            fontsize=12,
            fontweight="bold",
        )

    # Hide empty subplots
    for idx in range(len(categories), len(axes)):
        axes[idx].axis("off")

    plt.suptitle(
        "Size Distribution by Category", fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.OUTPUT_DIR, "category_pie_charts.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("  Saved: category_pie_charts.png")


# =============================================================================
# REPORT GENERATION
# =============================================================================


def generate_analysis_report(
    category_ratios_df, product_ratios_df, reliability_analysis, anomalies_df, sales_df
):
    """
    Generate comprehensive markdown report of size distribution analysis.
    """
    total_units = sales_df[sales_df["size"].notna()]["units_sold"].sum()

    report = f"""# Size Distribution Analysis Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Executive Summary

This analysis examines historical size distributions across product categories and individual products.
Size preferences tend to be stable over time because they reflect the customer base's body sizes.
These ratios are used to allocate product-level forecasts to individual SKUs.

**Key Findings:**
- Analyzed **{total_units:,}** units across **{category_ratios_df['category'].nunique()}** categories
- **{len(product_ratios_df['product_handle'].unique())}** products have size-level sales data
- **{reliability_analysis['high_confidence']['count']}** products have high confidence ratios ({HIGH_CONFIDENCE_THRESHOLD}+ units)
- **{len(anomalies_df)}** anomalous size distributions detected

---

## 1. Category-Level Size Distributions

Category-level ratios provide baseline expectations for how sales distribute across sizes.
These are used as fallbacks for new products or products with limited sales history.

"""
    # Add category tables
    for category in sorted(category_ratios_df["category"].unique()):
        cat_data = category_ratios_df[category_ratios_df["category"] == category]
        cat_total = cat_data["units_sold"].sum()

        report += f"### {category} ({cat_total:,} units)\n\n"
        report += "| Size | Units Sold | % of Category |\n"
        report += "|------|------------|---------------|\n"

        for _, row in cat_data.iterrows():
            report += f"| {row['size']} | {row['units_sold']:,} | {row['pct_of_category']:.1%} |\n"

        report += "\n"

    report += """---

## 2. Ratio Reliability Analysis

Products are classified by sample size to determine how much to trust their product-specific ratios.

| Confidence Level | Sample Size | Count | Recommendation |
|------------------|-------------|-------|----------------|
"""
    report += f"| High | {reliability_analysis['high_confidence']['threshold']} | {reliability_analysis['high_confidence']['count']} | {reliability_analysis['high_confidence']['recommendation']} |\n"
    report += f"| Moderate | {reliability_analysis['moderate_confidence']['threshold']} | {reliability_analysis['moderate_confidence']['count']} | {reliability_analysis['moderate_confidence']['recommendation']} |\n"
    report += f"| Low | {reliability_analysis['low_confidence']['threshold']} | {reliability_analysis['low_confidence']['count']} | {reliability_analysis['low_confidence']['recommendation']} |\n"

    report += f"""
**Sample Size Statistics:**
- Mean: {reliability_analysis['sample_size_stats']['mean']:.1f} units
- Median: {reliability_analysis['sample_size_stats']['median']:.1f} units
- Range: {reliability_analysis['sample_size_stats']['min']:.0f} - {reliability_analysis['sample_size_stats']['max']:.0f} units

### High Confidence Products (Top 10 by Volume)

"""
    # Top 10 high confidence products
    high_conf_products = (
        product_ratios_df[product_ratios_df["sample_size"] >= HIGH_CONFIDENCE_THRESHOLD]
        .groupby("product_handle")["sample_size"]
        .first()
        .nlargest(10)
    )

    if len(high_conf_products) > 0:
        report += "| Product | Units Sold | Category |\n"
        report += "|---------|------------|----------|\n"
        for prod, units in high_conf_products.items():
            cat = product_ratios_df[product_ratios_df["product_handle"] == prod][
                "category"
            ].iloc[0]
            report += f"| {prod} | {units:,} | {cat} |\n"
    else:
        report += "*No products with 100+ units*\n"

    report += """
---

## 3. Anomaly Detection

Products with size distributions that significantly deviate from their category average may indicate:
- Sizing runs small/large (affects customer expectations)
- Design appeals to different body types
- Marketing targeted different demographics

"""

    if len(anomalies_df) > 0:
        report += f"**{len(anomalies_df)} anomalies detected** (z-score > {ANOMALY_Z_THRESHOLD}):\n\n"
        report += "| Product | Category | Size | Product Ratio | Category Avg | Z-Score | Interpretation |\n"
        report += "|---------|----------|------|---------------|--------------|---------|----------------|\n"

        for _, row in anomalies_df.head(20).iterrows():
            report += f"| {row['product_handle'][:30]} | {row['category']} | {row['size']} | {row['product_ratio']:.1%} | {row['category_avg']:.1%} | {row['z_score']:.2f} | {row['interpretation']} |\n"

        if len(anomalies_df) > 20:
            report += (
                f"\n*... and {len(anomalies_df) - 20} more anomalies (see full data)*\n"
            )
    else:
        report += "*No significant anomalies detected*\n"

    report += """
---

## 4. Blending Strategy

For forecast allocation, we use the following strategy based on sample size:

```
if sample_size >= 100:
    ratios = product_specific_ratios      # 100% product
elif sample_size >= 50:
    ratios = blend(product=70%, category=30%)  # Weighted blend
else:
    ratios = category_ratios              # 100% category
```

This balances product-specific insights with category-level stability.

---

## 5. Validation Checks

### Ratio Sum Verification

"""
    # Verify category ratios sum to 1
    cat_sums = category_ratios_df.groupby("category")["pct_of_category"].sum()
    report += "**Category Ratios:**\n"
    all_valid = True
    for cat, total in cat_sums.items():
        status = "PASS" if abs(total - 1.0) < 0.001 else "FAIL"
        if status == "FAIL":
            all_valid = False
        report += f"- {cat}: {total:.6f} ({status})\n"

    # Verify product ratios sum to 1
    report += "\n**Product Ratios (sample check):**\n"
    prod_sums = product_ratios_df.groupby("product_handle")["pct_of_product"].sum()
    sample_products = prod_sums.sample(min(5, len(prod_sums)))
    for prod, total in sample_products.items():
        status = "PASS" if abs(total - 1.0) < 0.001 else "FAIL"
        if status == "FAIL":
            all_valid = False
        report += f"- {prod[:40]}: {total:.6f} ({status})\n"

    report += f"""
---

## 6. Output Files

| File | Description |
|------|-------------|
| `category_size_ratios.csv` | Category-level size distributions |
| `product_size_ratios.csv` | Product-level size distributions |
| `size_distribution_by_category.png` | Stacked bar chart of category distributions |
| `top_products_vs_category.png` | Comparison of top products vs category average |
| `size_ratio_heatmap.png` | Heatmap of size ratios across products |
| `category_pie_charts.png` | Pie charts for each category |

---

## 7. Usage in Forecasting

```python
from size_allocation import get_blended_ratios

# Get ratios for a product
ratios = get_blended_ratios('core-heavyweight-hoodie', 'HOODIE')
# Returns: {{'S': 0.12, 'M': 0.28, 'L': 0.33, 'XL': 0.20, 'XXL': 0.07}}

# Allocate product forecast to SKUs
product_forecast = 100  # units
for size, ratio in ratios.items():
    sku_forecast = product_forecast * ratio
    print(f"{{size}}: {{sku_forecast:.0f}} units")
```

---

*Report generated by size_allocation.py*
"""

    return report


# =============================================================================
# MAIN EXECUTION
# =============================================================================


def main():
    """
    Main execution function - runs the complete size distribution analysis.
    """
    print("=" * 80)
    print("SIZE DISTRIBUTION ANALYSIS")
    print("=" * 80)

    # Ensure output directory exists
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Load data
    print("\nLoading data...")
    sales_df = load_sales_data()
    sku_mapping = load_sku_mapping()

    print(f"  Sales records: {len(sales_df):,}")
    print(f"  Records with size: {sales_df['size'].notna().sum():,}")
    print(f"  Total units: {sales_df['units_sold'].sum():,}")

    # Calculate category-level ratios
    print("\nCalculating category-level size ratios...")
    category_ratios_df = calculate_category_size_ratios(sales_df)
    print(f"  Categories: {category_ratios_df['category'].nunique()}")
    print(f"  Category-size combinations: {len(category_ratios_df)}")

    # Calculate product-level ratios
    print("\nCalculating product-level size ratios...")
    product_ratios_df = calculate_product_size_ratios(sales_df)
    print(f"  Products with size data: {product_ratios_df['product_handle'].nunique()}")
    print(f"  Product-size combinations: {len(product_ratios_df)}")

    # Analyze ratio reliability
    print("\nAnalyzing ratio reliability...")
    reliability_analysis = analyze_ratio_reliability(product_ratios_df)
    print(
        f"  High confidence (100+ units): {reliability_analysis['high_confidence']['count']}"
    )
    print(
        f"  Moderate confidence (50-99): {reliability_analysis['moderate_confidence']['count']}"
    )
    print(f"  Low confidence (<50): {reliability_analysis['low_confidence']['count']}")

    # Detect anomalies
    print("\nDetecting size distribution anomalies...")
    anomalies_df = detect_size_anomalies(product_ratios_df, category_ratios_df)
    print(f"  Anomalies detected: {len(anomalies_df)}")

    # Create visualizations
    print("\nCreating visualizations...")
    create_visualizations(category_ratios_df, product_ratios_df, sales_df)

    # Generate report
    print("\nGenerating analysis report...")
    report = generate_analysis_report(
        category_ratios_df,
        product_ratios_df,
        reliability_analysis,
        anomalies_df,
        sales_df,
    )

    # Save outputs
    print("\n" + "=" * 80)
    print("SAVING OUTPUTS")
    print("=" * 80)

    # Save category ratios
    category_ratios_df.to_csv(CATEGORY_RATIOS_FILE, index=False)
    print(f"  Saved: {CATEGORY_RATIOS_FILE}")

    # Save product ratios
    product_ratios_df.to_csv(PRODUCT_RATIOS_FILE, index=False)
    print(f"  Saved: {PRODUCT_RATIOS_FILE}")

    # Save anomalies if any
    if len(anomalies_df) > 0:
        anomalies_file = os.path.join(config.OUTPUT_DIR, "size_anomalies.csv")
        anomalies_df.to_csv(anomalies_file, index=False)
        print(f"  Saved: {anomalies_file}")

    # Save report
    with open(ANALYSIS_REPORT_FILE, "w") as f:
        f.write(report)
    print(f"  Saved: {ANALYSIS_REPORT_FILE}")

    # Print summary
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

    # Validation summary
    print("\nValidation:")
    cat_sums = category_ratios_df.groupby("category")["pct_of_category"].sum()
    cat_valid = all(abs(s - 1.0) < 0.001 for s in cat_sums)
    prod_sums = product_ratios_df.groupby("product_handle")["pct_of_product"].sum()
    prod_valid = all(abs(s - 1.0) < 0.001 for s in prod_sums)

    print(f"  Category ratios sum to 1.0: {'PASS' if cat_valid else 'FAIL'}")
    print(f"  Product ratios sum to 1.0: {'PASS' if prod_valid else 'FAIL'}")

    return category_ratios_df, product_ratios_df, reliability_analysis, anomalies_df


if __name__ == "__main__":
    main()
