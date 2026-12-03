import pandas as pd

import product_forecast as pf


def monthly(rows):
    return pd.DataFrame(rows, columns=["product_handle", "category", "year_month", "total_units"])


def test_category_average_is_per_product():
    df = monthly([
        ("a", "TEE", "2025-01", 10), ("b", "TEE", "2025-01", 30),
        ("a", "TEE", "2025-02", 20), ("b", "TEE", "2025-02", 40),
    ])
    assert pf.get_category_monthly_average("TEE", df) == 25
    assert pf.get_category_monthly_average("HAT", df) == 0


def test_series_starts_at_first_sale():
    df = monthly([("a", "TEE", "2025-03", 5), ("a", "TEE", "2025-05", 7)])
    series = pf.prepare_prophet_data("a", df, "2024-01-01", "2025-06-01")
    assert series["ds"].min() == pd.Timestamp("2025-03-01")
    assert series["y"].tolist() == [5, 0, 7, 0]
