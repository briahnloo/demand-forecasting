"""
Check raw exports before anything is computed from them.

Problems with the file as a whole stop the run. Problems with single rows move
those rows to quarantined_orders.csv with a reason, and stop the run only when
there are too many of them to be typos.
"""

import pandas as pd

ORDER_COLUMNS = [
    "Name", "Created at", "Lineitem sku", "Lineitem name", "Lineitem quantity",
    "Lineitem price", "Financial Status", "Fulfillment Status",
]
INVENTORY_COLUMNS = ["Handle", "Title", "Option1 Value", "SKU"]
MAX_BAD_SHARE = 0.01      # more bad rows than this is a broken export, not a few typos
MAX_GAP_DAYS = 60         # a store does not go quiet this long and then sell three things


class InputError(ValueError):
    """The export cannot be used. The message says what to fix."""


def require_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise InputError(f"{label} is missing columns: {', '.join(missing)}")
    if df.empty:
        raise InputError(f"{label} has no rows")


def repeated_orders(names):
    """
    Rows belonging to an earlier copy of an order that shows up again later.

    An export lists an order's lines together, so the same order in two separate
    blocks means two exports were joined. The last copy has the latest status
    and is the one kept. Identical lines inside one block are real: two of the
    same shirt can be two lines.
    """
    block = (names != names.shift()).cumsum()
    return block != block.groupby(names).transform("max")


def stray_dates(dates):
    """A handful of rows cut off from the rest of the history by a long gap."""
    days = dates.dropna().drop_duplicates().sort_values()
    edges = days[days.diff().dt.days > MAX_GAP_DAYS]
    stray = pd.Series(False, index=dates.index)
    for start in edges:
        for side in (dates >= start, dates < start):
            if side.sum() <= MAX_BAD_SHARE * len(dates):
                stray |= side
    return stray


def check_orders(orders):
    """Return (usable rows, quarantined rows with a reason)."""
    require_columns(orders, ORDER_COLUMNS, "Orders export")
    dates = pd.to_datetime(orders["Created at"].astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
    quantity = pd.to_numeric(orders["Lineitem quantity"], errors="coerce")

    reason = pd.Series("", index=orders.index)
    reason[stray_dates(dates)] = "date far from every other order"
    reason[dates.isna()] = "unreadable date"
    reason[~(quantity > 0) | (quantity % 1 != 0)] = "quantity is not a positive whole number"
    bad = reason != ""
    if bad.mean() > MAX_BAD_SHARE:
        counts = "; ".join(f"{n:,} rows: {r}" for r, n in reason[bad].value_counts().items())
        raise InputError(f"{bad.mean():.1%} of order rows are unusable ({counts})")
    reason[repeated_orders(orders["Name"]) & ~bad] = "order repeated later in the file"

    keep = reason == ""
    return (orders[keep].assign(**{"Lineitem quantity": quantity[keep].astype(int)}),
            orders[~keep].assign(reason=reason[~keep]))


def check_inventory(inventory):
    require_columns(inventory, INVENTORY_COLUMNS, "Inventory export")
    return inventory
