"""
Turn forecasts into weekly orders and price what happens.

Every policy faces the same customers. A week of missed sales costs the margin
on each unit; stock left on the shelf costs a share of its price each week to
cover storage, capital and markdown risk. Policies place orders from what they
have observed, so a forecast that causes stockouts also corrupts its own data.
"""

import copy
from dataclasses import dataclass

import numpy as np
from scipy.stats import nbinom


@dataclass(frozen=True)
class Costs:
    margin: float = 0.50     # share of price lost per missed sale
    holding: float = 0.02    # share of price per leftover unit per week

    @property
    def service_level(self):
        return self.margin / (self.margin + self.holding)


def order_up_to(total, noise, service_level):
    """Stock that covers demand over the protection period with the given probability."""
    total = np.maximum(total, 1e-6)
    return nbinom.ppf(service_level, noise, noise / (noise + total))


def forecast_policy(model, costs):
    def order(market):
        obs = market.observed()
        total = model.predict(obs).sum(1)
        target = order_up_to(total, model.noise, costs.service_level)
        return np.where(obs.launch < obs.weeks, target - market.stock_position, 0)
    return order


def perfect_policy(market_truth, costs):
    """Knows expected demand and its noise exactly, but still not which customers turn up."""
    sc = market_truth.sc

    def order(market):
        t = market.week
        ahead = market_truth.expected[:, t:t + sc.lead_time + 1]
        total = ahead.sum(1)
        # Independent weekly noise partly averages out over the period
        noise = sc.dispersion * total ** 2 / np.maximum((ahead ** 2).sum(1), 1e-9)
        target = order_up_to(total, np.maximum(noise, 0.1), costs.service_level)
        return target - market.stock_position
    return order


def play(market, order, costs, warmup=4):
    """
    Run `order` over the live period from the same starting stock.

    The first weeks are not charged: orders placed before the policy took over
    are still arriving.
    """
    m = copy.deepcopy(market)
    start = m.week + warmup
    last = m.sales.shape[1]
    lost = held = missed = wanted = 0.0
    while m.week < last:
        t = m.week
        m.play_week(order if t + m.sc.lead_time + 1 < last else (lambda _: np.zeros(len(m.price))))
        if t >= start:
            short = m.demand[:, t] - m.sales[:, t]
            lost += (short * m.price).sum() * costs.margin
            held += (m.on_hand * m.price).sum() * costs.holding
            missed += short.sum()
            wanted += m.demand[:, t].sum()
    return {"cost": lost + held, "lost_margin": lost, "holding_cost": held, "unmet_share": missed / wanted}
