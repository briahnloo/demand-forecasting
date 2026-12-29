"""The simulator keeps its books straight, and the models never see the answer key."""

import dataclasses

import numpy as np
import pytest

from lab import drift, promo, structure
from lab.forecast import PooledForecaster
from lab.reorder import Costs, forecast_policy, perfect_policy, play
from lab.simulator import Market, Observed, Scenario, buyer_rule


@pytest.fixture(scope="module")
def history():
    return Market(Scenario(seed=21, products=300, buyer_multiplier=1.1)).play_history()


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


def test_forecast_ignores_the_answer_key(history):
    before = PooledForecaster().fit(history.observed()).predict(history.observed())
    kept = history.demand, history.expected
    history.demand, history.expected = kept[0] * 0, kept[1] * 0
    after = PooledForecaster().fit(history.observed()).predict(history.observed())
    history.demand, history.expected = kept
    assert np.array_equal(before, after)


def test_expected_demand_given_a_sellout_matches_simulation():
    rng = np.random.default_rng(0)
    k, mean, stock = 6.0, 10.0, 12
    draws = rng.negative_binomial(k, k / (k + mean), 400_000)
    got = structure.expected_given_at_least(np.array([mean]), k, np.array([stock]))[0]
    assert got == pytest.approx(draws[draws >= stock].mean(), rel=0.01)


def test_recovery_finds_demand_that_sales_hide(history):
    obs = history.observed()
    truth = history.demand[:, :history.week].sum()
    trust = structure.fit(obs, "trust").demand.sum() / truth - 1
    recover = structure.fit(obs, "recover").demand.sum() / truth - 1
    assert trust < -0.10
    assert abs(recover) < 0.05


def test_perfect_knowledge_is_the_cheapest_policy(history):
    costs = Costs()
    model = PooledForecaster().fit(history.observed())
    perfect = play(history, perfect_policy(history, costs), costs)["cost"]
    learned = play(history, forecast_policy(model, costs), costs)["cost"]
    buyer = play(history, buyer_rule, costs)["cost"]
    assert perfect < learned < buyer


def test_promotion_lift_needs_both_corrections(history):
    obs, truth = history.observed(), promo.true_lift(history)
    assert promo.raw_ratio(obs) < truth - 0.2
    assert promo.adjusted(obs, "recover") == pytest.approx(truth, abs=0.12)


def test_cusum_adds_up_small_errors_that_lean_one_way():
    steady = np.full((1, 12), 1.0)
    noisy = np.tile([1.0, -1.0], 6)[None, :]
    assert drift.cusum(steady)[-1] == pytest.approx(6.0)
    assert drift.cusum(noisy)[-1] <= 1.0
    assert drift.weeks_to_detect(drift.cusum(steady), 2.0, 0) == 5
