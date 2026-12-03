import pytest

from sku_allocation import blend_ratios, smart_round


@pytest.mark.parametrize("target", [0, 1, 7, 100])
def test_smart_round_preserves_total(target):
    alloc = {"S": target * 0.14, "M": target * 0.31, "L": target * 0.30,
             "XL": target * 0.18, "XXL": target * 0.07}
    rounded = smart_round(alloc, target)
    assert sum(rounded.values()) == target
    assert all(v >= 0 for v in rounded.values())


def test_blend_ratios_normalizes_and_weights():
    product = {"S": 0.5, "M": 0.5}
    category = {"S": 0.2, "M": 0.4, "L": 0.4}
    blended = blend_ratios(product, category, 0.5)
    assert sum(blended.values()) == pytest.approx(1.0)
    assert blended["L"] == pytest.approx(0.2)
    assert blend_ratios(product, category, 0) == category
