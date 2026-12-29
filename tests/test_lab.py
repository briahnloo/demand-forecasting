"""The simulator keeps its books straight, and the models never see the answer key."""

import dataclasses

import numpy as np

from lab.simulator import Market, Observed, Scenario, buyer_rule


def test_stock_adds_up():
    m = Market(Scenario(seed=3, products=50))
    ordered = np.zeros(50)

    def order(market):
        q = np.maximum(0, np.round(buyer_rule(market)))
        ordered[:] += q
        return q

    for _ in range(60):
        m.play_week(order)
    first = np.where(m.launch < 60, m._first_buy, 0)
    assert np.allclose(first + ordered, m.sales.sum(1) + m.on_hand + sum(m.pipeline))
    assert (m.sales[:, :60] <= m.opening[:, :60]).all()
    assert (m.sales[:, :60] <= m.demand[:, :60]).all()


def test_order_arrives_after_the_lead_time():
    m = Market(Scenario(seed=3, products=5, lead_time=2))
    m.play_week(lambda _: np.full(5, 1000.0))     # placed as week 0 closes
    for _ in range(3):
        m.play_week(lambda _: np.zeros(5))
    assert (m.opening[:, 2] < 1000).all()
    assert (m.opening[m.launch == 0, 3] >= 1000).all()


def test_models_only_receive_what_a_store_would_know():
    names = {f.name for f in dataclasses.fields(Observed)}
    assert names == {"sales", "opening_stock", "promo_plan", "category", "launch"}
