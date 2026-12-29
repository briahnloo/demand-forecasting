import pandas as pd

import data_prep


def test_normalize_sku_strips_fulfillment_prefix():
    assert data_prep.normalize_sku("3PL-hood-ab12-m") == "HOOD-AB12-M"
    assert data_prep.normalize_sku("HOOD-AB12-M") == "HOOD-AB12-M"
    assert data_prep.normalize_sku(None) is None


def test_extract_size_handles_variants():
    assert data_prep.extract_size("SHIR-AB12-XL") == "XL"
    assert data_prep.extract_size("BEAN-AB12-OS") == "OS"
    assert data_prep.extract_size("BEAN-AB12-Default-Title") == "OS"
    assert data_prep.extract_size("SHIR-AB12") is None


def test_parent_sku_drops_size_only():
    assert data_prep.extract_parent_sku("3PL-SHIR-AB12-M") == "SHIR-AB12"
    assert data_prep.extract_parent_sku("SHIR-AB12") == "SHIR-AB12"


def test_category_from_sku_prefix():
    assert data_prep.get_category_from_sku("3PL-HOOD-AB12-L") == "HOODIE"
    assert data_prep.get_category_from_sku("ZZZZ-AB12-L") == "OTHER"


def test_load_orders_keeps_local_date(tmp_path, monkeypatch):
    # An order placed at 9pm Pacific on Sep 30 belongs to September, even
    # though it is already Oct 1 in UTC.
    path = tmp_path / "orders.csv"
    pd.DataFrame({
        "Name": ["#1001"],
        "Created at": ["2025-09-30 21:15:00 -0700"],
        "Financial Status": ["paid"],
        "Fulfillment Status": ["fulfilled"],
        "Lineitem quantity": [1],
        "Lineitem name": ["Core Black Tee - M"],
        "Lineitem price": [38.0],
        "Lineitem sku": ["SHIR-AB12-M"],
    }).to_csv(path, index=False)
    monkeypatch.setattr(data_prep.config, "ORDERS_FILE", str(path))
    monkeypatch.setattr(data_prep.config, "QUARANTINE_FILE", str(tmp_path / "out" / "quarantined.csv"))
    orders = data_prep.load_orders()
    assert str(orders["date"].iloc[0]) == "2025-09-30"


def test_fill_missing_skus_from_line_item_name():
    orders = pd.DataFrame({
        "Lineitem sku": [None, "3PL-SHIR-AB12-M", "SHIR-AB12-M", None],
        "Lineitem name": ["Core Black Tee - M", "Core Black Tee - M",
                          "Core Black Tee - M", "Unknown Item"],
    })
    filled = data_prep.fill_missing_skus(orders)
    assert filled.iloc[0] == "SHIR-AB12-M"
    assert pd.isna(filled.iloc[3])
