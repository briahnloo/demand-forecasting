"""Broken exports either stop the run with a clear message or lose only their broken rows."""

import numpy as np
import pandas as pd
import pytest

import validate


@pytest.fixture
def orders():
    n = 1000
    days = pd.date_range("2024-01-01", periods=250).repeat(4)
    return pd.DataFrame({
        "Name": [f"#{i // 2}" for i in range(n)],     # two identical lines per order
        "Created at": days.strftime("%Y-%m-%d 21:14:05 -0700"),
        "Lineitem sku": "TEE-01-M", "Lineitem name": "Tee - M", "Lineitem quantity": 1,
        "Lineitem price": 38, "Financial Status": "paid", "Fulfillment Status": "fulfilled",
    })


def test_clean_orders_pass_untouched(orders):
    good, bad = validate.check_orders(orders)
    assert len(good) == len(orders) and bad.empty


def test_an_export_joined_to_itself_counts_once(orders):
    good, bad = validate.check_orders(pd.concat([orders, orders], ignore_index=True))
    assert len(good) == len(orders)
    assert set(bad["reason"]) == {"order repeated later in the file"}


def test_overlapping_exports_keep_the_latest_status(orders):
    later = orders.tail(100).assign(**{"Financial Status": "refunded"})
    good, _ = validate.check_orders(pd.concat([orders, later], ignore_index=True))
    assert len(good) == len(orders)
    assert (good["Financial Status"] == "refunded").sum() == 100


@pytest.mark.parametrize("stamp", ["2093-01-05 10:00:00 -0800", "2004-06-01 10:00:00 -0700"])
def test_a_mistyped_year_cannot_move_the_calendar(orders, stamp):
    orders.loc[[10, 500], "Created at"] = stamp
    good, bad = validate.check_orders(orders)
    assert list(bad.index) == [10, 500]
    assert good["Created at"].str[:4].eq("2024").all()


@pytest.mark.parametrize("value", [-5, 0, 1.5, "two", np.nan])
def test_unusable_quantities_are_set_aside(orders, value):
    orders["Lineitem quantity"] = orders["Lineitem quantity"].astype(object)
    orders.loc[3, "Lineitem quantity"] = value
    good, bad = validate.check_orders(orders)
    assert list(bad.index) == [3] and good["Lineitem quantity"].dtype.kind == "i"


def test_many_bad_rows_stop_the_run(orders):
    orders.loc[:49, "Created at"] = "13/45/2024"
    with pytest.raises(validate.InputError, match=r"5\.0% of order rows.*unreadable date"):
        validate.check_orders(orders)


def test_missing_columns_and_empty_files_are_named(orders):
    with pytest.raises(validate.InputError, match="Lineitem quantity"):
        validate.check_orders(orders.drop(columns="Lineitem quantity"))
    with pytest.raises(validate.InputError, match="no rows"):
        validate.check_orders(orders.iloc[:0])
