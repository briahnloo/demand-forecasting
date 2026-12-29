"""
Configuration for the demand forecasting pipeline.

Contains:
- File paths
- SKU prefix to category mappings
- Size patterns and normalization
- Category keywords for title-based classification
"""

import os

# =============================================================================
# FILE PATHS
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DEMAND_DATA_DIR", os.path.join(BASE_DIR, "data"))
OUTPUT_DIR = os.environ.get("DEMAND_OUTPUT_DIR", os.path.join(BASE_DIR, "outputs"))

# Input files: Shopify-format exports (generate_data.py writes synthetic ones)
ORDERS_FILE = os.path.join(DATA_DIR, "orders_export.csv")
INVENTORY_FILE = os.path.join(DATA_DIR, "inventory_export.csv")

# Output files
SKU_MAPPING_FILE = os.path.join(OUTPUT_DIR, "sku_product_mapping.csv")
DAILY_SALES_FILE = os.path.join(OUTPUT_DIR, "daily_sales.csv")
MONTHLY_SALES_FILE = os.path.join(OUTPUT_DIR, "monthly_product_sales.csv")
QUARANTINE_FILE = os.path.join(OUTPUT_DIR, "quarantined_orders.csv")
DATA_QUALITY_FILE = os.path.join(OUTPUT_DIR, "data_quality_report.md")


# =============================================================================
# SKU PREFIX TO CATEGORY MAPPING
# =============================================================================

# Maps the first part of a SKU (after removing the fulfillment prefix) to a category
SKU_PREFIX_TO_CATEGORY = {
    # T-shirts / Tees
    "SHIR": "TEE",
    "SHRT": "TEE",  # Note: SHRT is tees, not shorts
    # Hoodies
    "HOOD": "HOODIE",
    # Zip-up hoodies
    "ZIPU": "ZIPUP",
    # Sweatpants / Sweaters
    "SWEATS": "SWEATS",
    "SWEA": "SWEATS",
    # Thermals
    "THERM": "THERMAL",
    # Accessories
    "BEAN": "BEANIE",
    "HATS": "HAT",
    # Outerwear
    "JACK": "JACKET",
    # Misc / Other
    "MISC": "OTHER",  # Belts, stickers and other one-offs
}

# Default category for unknown prefixes
DEFAULT_CATEGORY = "OTHER"

# Order lines with these financial statuses were never sold
EXCLUDED_FINANCIAL_STATUSES = ["refunded", "voided"]


# =============================================================================
# CATEGORY KEYWORDS FOR TITLE-BASED CLASSIFICATION
# =============================================================================

# Used as fallback when SKU prefix doesn't resolve to a category
# Order matters - first match wins
TITLE_CATEGORY_KEYWORDS = {
    "HOODIE": ["HOODIE", "HOOD"],
    "ZIPUP": ["ZIPUP", "ZIP-UP", "ZIP UP"],
    "SWEATS": ["SWEATS", "SWEATPANTS", "SWEATER"],
    "THERMAL": ["THERMAL"],
    "TEE": ["TEE", "T-SHIRT", "SHIRT"],
    "BEANIE": ["BEANIE"],
    "JACKET": ["JACKET", "VARSITY"],
    "SHORTS": ["SHORTS"],
    "HAT": ["HAT", "TRUCKER", "CAP"],
    "BELT": ["BELT"],
    "STICKER": ["STICKER"],
}


# =============================================================================
# SIZE PATTERNS
# =============================================================================

# Valid size codes (uppercase)
VALID_SIZES = [
    "XS",
    "S",
    "M",
    "L",
    "XL",
    "XXL",
    "XXXL",
    "2XL",
    "3XL",
    "4XL",
    "OS",  # One size
]

# Size normalization mapping (lowercase/variant -> standard)
SIZE_NORMALIZATION = {
    "xs": "XS",
    "s": "S",
    "m": "M",
    "l": "L",
    "xl": "XL",
    "xxl": "XXL",
    "xxxl": "XXXL",
    "2xl": "2XL",
    "3xl": "3XL",
    "4xl": "4XL",
    "os": "OS",
    "one size": "OS",
    "default title": "OS",
    "default-title": "OS",
    "small": "S",
    "medium": "M",
    "large": "L",
}

# Full text patterns for size extraction (handles "Default-Title" etc.)
SIZE_FULL_PATTERNS = {
    "default-title": "OS",
    "default title": "OS",
}

# Size order for sorting
SIZE_ORDER = {
    "XS": 1,
    "S": 2,
    "M": 3,
    "L": 4,
    "XL": 5,
    "XXL": 6,
    "2XL": 6,  # Same as XXL
    "XXXL": 7,
    "3XL": 7,
    "4XL": 8,
    "OS": 99,  # One size at end
}


# =============================================================================
# SKU PREFIXES TO REMOVE
# =============================================================================

# Prefix a third-party fulfillment partner adds to order SKUs; inventory SKUs lack it
SKU_PREFIXES_TO_REMOVE = [
    "3PL-",
    "3pl-",
]


# =============================================================================
# DATA QUALITY THRESHOLDS
# =============================================================================

# Minimum months of sales history for a product to be "forecastable"
MIN_MONTHS_FOR_FORECAST = 6

# Maximum gap (days) allowed in time series before flagging as sparse
MAX_GAP_DAYS = 60

# Minimum total units sold for a SKU to be included in analysis
MIN_UNITS_THRESHOLD = 1


# =============================================================================
# DATE FORMATS
# =============================================================================

DATE_FORMAT = "%Y-%m-%d"
MONTH_FORMAT = "%Y-%m"
