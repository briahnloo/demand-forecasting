"""
Data preparation for the demand forecasting pipeline.

This module:
1. Loads raw data from Shopify exports
2. Normalizes SKUs and extracts size/category information
3. Creates SKU-to-product mapping table
4. Generates daily and monthly sales time series
5. Produces data quality report

Usage:
    python data_prep.py
"""

import os
import sys
from collections import defaultdict
from datetime import datetime

import config
import numpy as np
import pandas as pd
import validate

# =============================================================================
# SKU TRANSFORMATION FUNCTIONS
# =============================================================================


def normalize_sku(sku):
    """
    Remove the fulfillment prefix and standardize SKU format.

    Args:
        sku: Raw SKU string

    Returns:
        Normalized uppercase SKU string, or None if input is null
    """
    if pd.isna(sku):
        return None
    sku_str = str(sku)
    for prefix in config.SKU_PREFIXES_TO_REMOVE:
        if sku_str.startswith(prefix):
            sku_str = sku_str[len(prefix) :]
            break
    return sku_str.upper()


def extract_size(sku):
    """
    Extract size from the last part of SKU.

    Args:
        sku: Raw or normalized SKU string

    Returns:
        Normalized size code (S, M, L, XL, etc.) or None
    """
    if pd.isna(sku):
        return None
    sku_str = str(sku)
    parts = sku_str.split("-")

    if len(parts) >= 1:
        last_part = parts[-1].lower()

        # Check full pattern first (e.g., "default-title")
        if len(parts) >= 2:
            last_two = "-".join(parts[-2:]).lower()
            if last_two in config.SIZE_FULL_PATTERNS:
                return config.SIZE_FULL_PATTERNS[last_two]

        # Check single part
        if last_part in config.SIZE_NORMALIZATION:
            return config.SIZE_NORMALIZATION[last_part]

    return None


def extract_sku_prefix(sku):
    """
    Extract category prefix from SKU (first part after normalization).

    Args:
        sku: Raw or normalized SKU string

    Returns:
        Uppercase prefix string or None
    """
    if pd.isna(sku):
        return None
    sku_str = str(sku).upper()

    # Remove the fulfillment prefix first
    for prefix in config.SKU_PREFIXES_TO_REMOVE:
        if sku_str.startswith(prefix.upper()):
            sku_str = sku_str[len(prefix) :]
            break

    parts = sku_str.split("-")
    if len(parts) >= 1:
        return parts[0]
    return None


def get_category_from_sku(sku):
    """
    Get product category from SKU prefix.

    Args:
        sku: Raw or normalized SKU string

    Returns:
        Category string (HOODIE, TEE, SWEATS, etc.)
    """
    prefix = extract_sku_prefix(sku)
    if prefix and prefix in config.SKU_PREFIX_TO_CATEGORY:
        return config.SKU_PREFIX_TO_CATEGORY[prefix]
    return config.DEFAULT_CATEGORY


def get_category_from_title(title):
    """
    Get product category from product title using keyword matching.

    Args:
        title: Product title string

    Returns:
        Category string or DEFAULT_CATEGORY
    """
    if pd.isna(title):
        return config.DEFAULT_CATEGORY

    title_upper = str(title).upper()
    for category, keywords in config.TITLE_CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in title_upper:
                return category

    return config.DEFAULT_CATEGORY


def extract_parent_sku(sku):
    """
    Remove size suffix to get parent product identifier.

    Args:
        sku: Raw or normalized SKU string

    Returns:
        Parent SKU string (without size suffix) or None
    """
    if pd.isna(sku):
        return None

    normalized = normalize_sku(sku)
    if normalized is None:
        return None

    parts = normalized.split("-")
    if not parts:
        return normalized

    last_part = parts[-1].upper()

    # Check if last part is a size
    all_size_codes = set(config.VALID_SIZES)
    all_size_codes.update(s.upper() for s in config.SIZE_NORMALIZATION.keys())

    if last_part in all_size_codes and len(parts) > 1:
        return "-".join(parts[:-1])

    return normalized


# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================


def load_orders():
    """
    Load and parse orders data.

    Returns:
        DataFrame with parsed dates and key columns
    """
    print("Loading orders data...")
    orders = pd.read_csv(config.ORDERS_FILE, low_memory=False)
    orders, quarantined = validate.check_orders(orders)
    os.makedirs(os.path.dirname(config.QUARANTINE_FILE), exist_ok=True)
    quarantined.to_csv(config.QUARANTINE_FILE, index=False)
    for reason, count in quarantined["reason"].value_counts().items():
        print(f"  Quarantined {count:,} rows: {reason}")

    # Parse dates
    # Shopify writes timestamps in the store's time zone ("2025-09-30 21:14:05 -0700").
    # Take the calendar date as written: converting to UTC first moves evening
    # orders into the next day, and month-end orders into the next month.
    local_date = pd.to_datetime(orders["Created at"].astype(str).str[:10])
    orders["Created at"] = pd.to_datetime(orders["Created at"], utc=True)
    orders["date"] = local_date.dt.date

    # Select key columns
    key_cols = [
        "Name",
        "date",
        "Created at",
        "Lineitem sku",
        "Lineitem name",
        "Lineitem quantity",
        "Lineitem price",
        "Financial Status",
        "Fulfillment Status",
    ]
    orders = orders[key_cols].copy()

    print(f"  Loaded {len(orders):,} order line items")
    print(f"  Date range: {orders['date'].min()} to {orders['date'].max()}")

    return orders


def load_inventory():
    """
    Load inventory/product catalog data.

    Returns:
        DataFrame with product information
    """
    print("Loading inventory data...")
    inventory = validate.check_inventory(pd.read_csv(config.INVENTORY_FILE, low_memory=False))

    print(f"  Loaded {len(inventory):,} SKU variants")
    print(f"  Unique products (Handles): {inventory['Handle'].nunique()}")

    return inventory


# =============================================================================
# MAPPING AND TRANSFORMATION FUNCTIONS
# =============================================================================


def create_sku_product_mapping(orders, inventory):
    """
    Create comprehensive SKU-to-product mapping table.

    Combines information from both orders and inventory to create
    a reference table with normalized SKU, product handle, title,
    category, and size.

    Args:
        orders: Orders DataFrame
        inventory: Inventory DataFrame

    Returns:
        DataFrame with columns: sku, product_handle, product_title, category, size
    """
    print("\nCreating SKU-to-product mapping...")

    # Build inventory lookup (normalized SKU -> Handle, Title)
    inv_lookup = {}
    for _, row in inventory.iterrows():
        norm_sku = normalize_sku(row["SKU"])
        if norm_sku:
            inv_lookup[norm_sku] = {
                "handle": row["Handle"],
                "title": row["Title"],
                "option1_value": row.get("Option1 Value", None),
            }

    print(f"  Built inventory lookup with {len(inv_lookup)} SKUs")

    # Get all unique SKUs from orders
    order_skus = orders["Lineitem sku"].dropna().unique()
    print(f"  Processing {len(order_skus)} unique order SKUs...")

    # Build mapping records
    mapping_records = []
    # Use sets to track unique SKUs for accurate stats
    matched_skus = set()
    unmatched_skus = set()
    size_from_sku_set = set()
    size_from_inv_set = set()
    size_missing_set = set()
    cat_from_sku_set = set()
    cat_from_title_set = set()

    for raw_sku in order_skus:
        norm_sku = normalize_sku(raw_sku)
        if norm_sku is None:
            continue

        # Extract size
        size = extract_size(raw_sku)
        if size is None:
            # Try from inventory Option1 Value
            if norm_sku in inv_lookup:
                inv_size = inv_lookup[norm_sku].get("option1_value")
                if inv_size:
                    size = config.SIZE_NORMALIZATION.get(
                        str(inv_size).lower(), inv_size
                    )
                    size_from_inv_set.add(norm_sku)
            if size is None:
                size_missing_set.add(norm_sku)
        else:
            size_from_sku_set.add(norm_sku)

        # Get product handle and title
        if norm_sku in inv_lookup:
            handle = inv_lookup[norm_sku]["handle"]
            title = inv_lookup[norm_sku]["title"]
            matched_skus.add(norm_sku)
        else:
            # Not in inventory - derive from SKU
            handle = extract_parent_sku(raw_sku)
            if handle:
                handle = handle.lower().replace("_", "-")
            title = None
            unmatched_skus.add(norm_sku)

        # Get category
        category = get_category_from_sku(raw_sku)
        if category == config.DEFAULT_CATEGORY and title:
            # Try title-based classification
            title_category = get_category_from_title(title)
            if title_category != config.DEFAULT_CATEGORY:
                category = title_category
                cat_from_title_set.add(norm_sku)
            else:
                cat_from_sku_set.add(norm_sku)
        else:
            cat_from_sku_set.add(norm_sku)

        mapping_records.append(
            {
                "sku": norm_sku,
                "product_handle": handle,
                "product_title": title,
                "category": category,
                "size": size,
            }
        )

    # Create DataFrame and remove duplicates
    mapping_df = pd.DataFrame(mapping_records)
    mapping_df = mapping_df.drop_duplicates(subset=["sku"])

    # Create stats dict with accurate counts
    stats = {
        "matched_inventory": len(matched_skus),
        "unmatched_inventory": len(unmatched_skus),
        "size_from_sku": len(size_from_sku_set),
        "size_from_inventory": len(size_from_inv_set),
        "size_missing": len(size_missing_set),
        "category_from_sku": len(cat_from_sku_set),
        "category_from_title": len(cat_from_title_set),
    }

    # Print stats
    print(f"\n  Mapping Statistics:")
    print(f"    Total SKUs mapped: {len(mapping_df)}")
    print(f"    Matched to inventory: {stats['matched_inventory']}")
    print(f"    Unmatched (derived): {stats['unmatched_inventory']}")
    print(f"    Size extracted from SKU: {stats['size_from_sku']}")
    print(f"    Size from inventory: {stats['size_from_inventory']}")
    print(f"    Size missing: {stats['size_missing']}")
    print(f"    Category from SKU prefix: {stats['category_from_sku']}")
    print(f"    Category from title: {stats['category_from_title']}")

    return mapping_df, stats


def fill_missing_skus(orders):
    """
    Recover SKUs for order lines that have none, from the line-item name.

    Early orders predate SKU tracking but still carry a name like
    "Core Black Tee - M". Later orders with the same name and a SKU give the
    mapping; the most common SKU for a name wins.

    Returns:
        Series of SKUs aligned to orders, with gaps filled where a name matches
    """
    known = orders[orders["Lineitem sku"].notna()]
    name_to_sku = (
        known.assign(sku=known["Lineitem sku"].apply(normalize_sku))
        .groupby("Lineitem name")["sku"]
        .agg(lambda s: s.mode().iloc[0])
    )
    return orders["Lineitem sku"].fillna(orders["Lineitem name"].map(name_to_sku))


def create_daily_sales(orders, sku_mapping):
    """
    Create daily sales time series at SKU level.

    Args:
        orders: Orders DataFrame
        sku_mapping: SKU mapping DataFrame

    Returns:
        DataFrame with columns: date, sku, product_handle, category, size, units_sold
    """
    print("\nCreating daily sales time series...")

    # Refunded and voided lines were never sold
    sold = orders[~orders["Financial Status"].isin(config.EXCLUDED_FINANCIAL_STATUSES)].copy()
    print(f"  Excluded {len(orders) - len(sold):,} refunded or voided lines")

    missing = sold["Lineitem sku"].isna().sum()
    sold["Lineitem sku"] = fill_missing_skus(sold)
    still_missing = sold["Lineitem sku"].isna().sum()
    print(f"  Recovered SKUs for {missing - still_missing:,} of {missing:,} lines without one")

    valid_orders = sold[sold["Lineitem sku"].notna()].copy()
    valid_orders["sku"] = valid_orders["Lineitem sku"].apply(normalize_sku)

    # Aggregate by date and SKU
    daily_agg = (
        valid_orders.groupby(["date", "sku"])
        .agg({"Lineitem quantity": "sum"})
        .reset_index()
    )
    daily_agg.columns = ["date", "sku", "units_sold"]

    # Merge with SKU mapping
    daily_sales = daily_agg.merge(
        sku_mapping[["sku", "product_handle", "category", "size"]], on="sku", how="left"
    )

    # Sort chronologically
    daily_sales["date"] = pd.to_datetime(daily_sales["date"])
    daily_sales = daily_sales.sort_values(["date", "sku"])

    print(f"  Generated {len(daily_sales):,} daily sales records")
    print(
        f"  Date range: {daily_sales['date'].min().date()} to {daily_sales['date'].max().date()}"
    )
    print(f"  Total units: {daily_sales['units_sold'].sum():,}")

    return daily_sales


def create_monthly_product_sales(daily_sales):
    """
    Aggregate daily sales to monthly product-level time series.

    Args:
        daily_sales: Daily sales DataFrame

    Returns:
        DataFrame with columns: year_month, product_handle, category, total_units
    """
    print("\nCreating monthly product sales aggregation...")

    # Create year_month column
    daily_sales = daily_sales.copy()
    daily_sales["year_month"] = daily_sales["date"].dt.to_period("M").astype(str)

    # Aggregate by month and product
    monthly_agg = (
        daily_sales.groupby(["year_month", "product_handle", "category"])
        .agg({"units_sold": "sum"})
        .reset_index()
    )
    monthly_agg.columns = ["year_month", "product_handle", "category", "total_units"]

    # Sort chronologically
    monthly_agg = monthly_agg.sort_values(["year_month", "product_handle"])

    print(f"  Generated {len(monthly_agg):,} monthly product records")
    print(
        f"  Month range: {monthly_agg['year_month'].min()} to {monthly_agg['year_month'].max()}"
    )
    print(f"  Unique products: {monthly_agg['product_handle'].nunique()}")

    return monthly_agg


# =============================================================================
# DATA QUALITY REPORT
# =============================================================================


def generate_data_quality_report(
    orders, sku_mapping, daily_sales, monthly_sales, mapping_stats
):
    """
    Generate comprehensive data quality report.

    Args:
        orders: Raw orders DataFrame
        sku_mapping: SKU mapping DataFrame
        daily_sales: Daily sales DataFrame
        monthly_sales: Monthly sales DataFrame
        mapping_stats: Statistics from SKU mapping process

    Returns:
        Report string (Markdown formatted)
    """
    print("\nGenerating data quality report...")

    # Calculate metrics
    total_line_items = len(orders)
    null_sku_count = orders["Lineitem sku"].isna().sum()
    valid_sku_count = total_line_items - null_sku_count

    # SKU mapping quality
    total_skus = len(sku_mapping)
    matched_inventory = mapping_stats["matched_inventory"]
    unmatched_inventory = mapping_stats["unmatched_inventory"]
    size_extracted = (
        mapping_stats["size_from_sku"] + mapping_stats["size_from_inventory"]
    )
    size_missing = mapping_stats["size_missing"]

    # Product forecasting eligibility
    # Count months per product
    product_month_counts = monthly_sales.groupby("product_handle")[
        "year_month"
    ].nunique()
    forecastable_products = (
        product_month_counts >= config.MIN_MONTHS_FOR_FORECAST
    ).sum()
    sparse_products = (product_month_counts < config.MIN_MONTHS_FOR_FORECAST).sum()

    # Units distribution
    sku_units = daily_sales.groupby("sku")["units_sold"].sum()

    # Category distribution
    category_dist = sku_mapping["category"].value_counts()

    # Size distribution
    size_dist = sku_mapping["size"].value_counts()

    # SKU availability by year
    orders_copy = orders.copy()
    orders_copy["year"] = orders_copy["Created at"].dt.year
    orders_copy["has_sku"] = orders_copy["Lineitem sku"].notna()
    sku_by_year = orders_copy.groupby("year").agg({"has_sku": ["sum", "count"]})
    sku_by_year.columns = ["with_sku", "total"]
    sku_by_year["pct"] = sku_by_year["with_sku"] / sku_by_year["total"] * 100

    report = f"""# Data Quality Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. SKU Mapping Summary

| Metric | Value | Percentage |
|--------|-------|------------|
| Total Order Line Items | {total_line_items:,} | 100% |
| Line Items with SKU | {valid_sku_count:,} | {valid_sku_count/total_line_items*100:.1f}% |
| Line Items without SKU | {null_sku_count:,} | {null_sku_count/total_line_items*100:.1f}% |

### SKU Availability by Year

| Year | Orders with SKU | Total Orders | % with SKU |
|------|-----------------|--------------|------------|
"""
    for year in sorted(sku_by_year.index):
        row = sku_by_year.loc[year]
        report += f"| {year} | {int(row['with_sku']):,} | {int(row['total']):,} | {row['pct']:.1f}% |\n"

    report += f"""
**Note:** Order lines without a SKU are matched to one by line-item name where a later order shows the pairing; any left unmatched are excluded.

### SKU Mapping Quality

| Metric | Count | Percentage |
|--------|-------|------------|
| Unique SKUs Mapped | {total_skus} | 100% |
| Matched to Inventory | {matched_inventory} | {matched_inventory/total_skus*100:.1f}% |
| Derived (not in inventory) | {unmatched_inventory} | {unmatched_inventory/total_skus*100:.1f}% |

### Size Extraction

| Metric | Count | Percentage |
|--------|-------|------------|
| Size Extracted Successfully | {size_extracted} | {size_extracted/total_skus*100:.1f}% |
| Size Missing | {size_missing} | {size_missing/total_skus*100:.1f}% |

---

## 2. Product Forecasting Eligibility

Products need {config.MIN_MONTHS_FOR_FORECAST}+ months of sales history to be forecastable.

| Status | Products | Percentage |
|--------|----------|------------|
| Forecastable ({config.MIN_MONTHS_FOR_FORECAST}+ months) | {forecastable_products} | {forecastable_products/(forecastable_products+sparse_products)*100:.1f}% |
| Sparse (<{config.MIN_MONTHS_FOR_FORECAST} months) | {sparse_products} | {sparse_products/(forecastable_products+sparse_products)*100:.1f}% |
| **Total Products** | {forecastable_products + sparse_products} | 100% |

---

## 3. Category Distribution

| Category | SKU Count | Percentage |
|----------|-----------|------------|
"""
    for cat, count in category_dist.items():
        report += f"| {cat} | {count} | {count/total_skus*100:.1f}% |\n"

    report += f"""
---

## 4. Size Distribution

| Size | SKU Count | Percentage |
|------|-----------|------------|
"""
    for size, count in size_dist.items():
        if pd.notna(size):
            report += f"| {size} | {count} | {count/total_skus*100:.1f}% |\n"

    null_size = sku_mapping["size"].isna().sum()
    report += f"| (None/Unknown) | {null_size} | {null_size/total_skus*100:.1f}% |\n"

    report += f"""
---

## 5. Sales Volume Distribution

| Volume Bucket | SKU Count | Percentage |
|---------------|-----------|------------|
| 1-10 units | {(sku_units <= 10).sum()} | {(sku_units <= 10).sum()/len(sku_units)*100:.1f}% |
| 11-50 units | {((sku_units > 10) & (sku_units <= 50)).sum()} | {((sku_units > 10) & (sku_units <= 50)).sum()/len(sku_units)*100:.1f}% |
| 51-100 units | {((sku_units > 50) & (sku_units <= 100)).sum()} | {((sku_units > 50) & (sku_units <= 100)).sum()/len(sku_units)*100:.1f}% |
| 100+ units | {(sku_units > 100).sum()} | {(sku_units > 100).sum()/len(sku_units)*100:.1f}% |

---

## 6. Data Validation

### Total Units Reconciliation

| Source | Total Units |
|--------|-------------|
| Raw Orders (with SKU) | {orders[orders['Lineitem sku'].notna()]['Lineitem quantity'].sum():,} |
| Daily Sales Output | {daily_sales['units_sold'].sum():,} |
| Monthly Sales Output | {monthly_sales['total_units'].sum():,} |

### Time Series Coverage

| Metric | Value |
|--------|-------|
| Date Range | {daily_sales['date'].min().date()} to {daily_sales['date'].max().date()} |
| Total Calendar Days | {(daily_sales['date'].max() - daily_sales['date'].min()).days + 1} |
| Days with Sales | {daily_sales['date'].nunique()} |
| Months with Sales | {monthly_sales['year_month'].nunique()} |

---

## 7. Edge Cases Handled

1. **SKU Normalization:** Removed the fulfillment prefix from order SKUs to match inventory format
2. **Size Extraction:** Successfully extracted sizes from {size_extracted} of {total_skus} SKUs ({size_extracted/total_skus*100:.1f}%)
3. **Category Assignment:** Derived from SKU prefix ({mapping_stats['category_from_sku']}) or product title ({mapping_stats['category_from_title']})
4. **Missing Inventory:** {unmatched_inventory} SKUs not found in inventory (handle derived from SKU pattern)

---

## 8. Recommendations

1. **Missing SKUs:** {null_sku_count:,} order line items have no SKU - investigate data source
2. **Sparse Products:** {sparse_products} products have insufficient history - use category-level forecasting
3. **Size Gaps:** {size_missing} SKUs have no size - may affect size-level analysis
4. **Slow Movers:** {(sku_units <= 10).sum()} SKUs sold <=10 units - consider intermittent demand models

---

*Report generated by data_prep.py*
"""

    return report


# =============================================================================
# MAIN EXECUTION
# =============================================================================


def main():
    """
    Main execution function - runs the complete data preparation pipeline.
    """
    print("=" * 80)
    print("DATA PREPARATION PIPELINE")
    print("=" * 80)

    # Ensure output directory exists
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Load data
    orders = load_orders()
    inventory = load_inventory()

    # Create SKU-to-product mapping
    sku_mapping, mapping_stats = create_sku_product_mapping(orders, inventory)

    # Create daily sales time series
    daily_sales = create_daily_sales(orders, sku_mapping)

    # Create monthly product sales
    monthly_sales = create_monthly_product_sales(daily_sales)

    # Generate data quality report
    report = generate_data_quality_report(
        orders, sku_mapping, daily_sales, monthly_sales, mapping_stats
    )

    # Save outputs
    print("\n" + "=" * 80)
    print("SAVING OUTPUTS")
    print("=" * 80)

    # Save SKU mapping
    sku_mapping.to_csv(config.SKU_MAPPING_FILE, index=False)
    print(f"  Saved: {config.SKU_MAPPING_FILE}")

    # Save daily sales
    daily_sales.to_csv(config.DAILY_SALES_FILE, index=False)
    print(f"  Saved: {config.DAILY_SALES_FILE}")

    # Save monthly sales
    monthly_sales.to_csv(config.MONTHLY_SALES_FILE, index=False)
    print(f"  Saved: {config.MONTHLY_SALES_FILE}")

    # Save data quality report
    with open(config.DATA_QUALITY_FILE, "w") as f:
        f.write(report)
    print(f"  Saved: {config.DATA_QUALITY_FILE}")

    # Print summary
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"  SKU Mapping: {len(sku_mapping)} SKUs")
    print(f"  Daily Sales: {len(daily_sales):,} records")
    print(f"  Monthly Sales: {len(monthly_sales):,} records")
    print(f"  Total Units: {daily_sales['units_sold'].sum():,}")

    return sku_mapping, daily_sales, monthly_sales


if __name__ == "__main__":
    try:
        main()
    except (validate.InputError, FileNotFoundError) as error:
        sys.exit(f"Input problem: {error}")
