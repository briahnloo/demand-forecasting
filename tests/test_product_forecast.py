import numpy as np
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


def test_the_same_history_gets_the_same_interval():
    history = pd.DataFrame({"ds": pd.date_range("2023-01-01", periods=24, freq="MS"), "y": np.arange(24) % 12 + 5.0})
    model = pf.train_prophet_model(history, 1, 24)
    first, second = (pf.generate_forecast(model, 3) for _ in range(2))
    pd.testing.assert_frame_equal(first, second)
