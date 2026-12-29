"""
Estimate how much promotions lift demand, five ways, and size a proper test.

Discounts usually go to slow weeks, so comparing promoted weeks with the rest
understates them. Stockouts hide part of the lift as well, because a promotion
that works empties the shelf.
"""

import numpy as np
from scipy.stats import norm

from lab import structure
from lab.simulator import CATEGORIES, PROMO_LIFT


def true_lift(market):
    """Answer key: demand on promoted weeks over the demand those weeks would have had."""
    w = market.week
    on = market.promo[:, :w]
    with_promo = (market.expected[:, :w] * on).sum(1)
    return with_promo.sum() / (with_promo / PROMO_LIFT[market.category]).sum()


def raw_ratio(obs):
    """Average units in promoted weeks over average units in all other weeks."""
    on, act = obs.promo_plan[:, :obs.weeks], obs.active
    return obs.sales[on & act].mean() / obs.sales[~on & act].mean()


def before_after(obs, lookback=4):
    """Promoted week against the same product's previous unpromoted weeks."""
    on, act, y = obs.promo_plan[:, :obs.weeks], obs.active, obs.sales
    ok = ~on & act
    top = bottom = 0.0
    for t in range(lookback, obs.weeks):
        w = slice(t - lookback, t)
        n = ok[:, w].sum(1)
        use = on[:, t] & act[:, t] & (n > 0)
        top += y[use, t].sum()
        bottom += ((y[:, w] * ok[:, w]).sum(1)[use] / n[use]).sum()
    return top / bottom


def adjusted(obs, sold_out_weeks):
    """Lift after allowing for product level and season, with or without stockout correction."""
    s = structure.fit(obs, sold_out_weeks)
    on = obs.promo_plan[:, :obs.weeks] & obs.active
    units = np.array([(s.demand * on)[obs.category == c].sum() for c in range(len(CATEGORIES))])
    return units.sum() / (units / s.lift).sum()


def product_test(obs, weeks, lift=0.15, draws=2000, seed=0):
    """
    Power of a test that discounts a random half of products for `weeks` weeks.

    Replays random assignments on the last weeks of history with the lift added
    to the treated half. CUPED subtracts what each product's earlier sales
    already predict. Returns power and false alarm rate at the 5% level.
    """
    rng = np.random.default_rng(seed)
    end = obs.weeks
    keep = obs.launch <= end - weeks - 13
    y = obs.sales[keep, end - weeks:end].mean(1)
    x = obs.sales[keep, end - weeks - 13:end - weeks].mean(1)
    n = len(y)
    out = {}
    for name in ("plain", "cuped"):
        hits = {0.0: 0, lift: 0}
        for _ in range(draws):
            treat = rng.permutation(n) < n // 2
            for effect in hits:
                z = y * np.where(treat, 1 + effect, 1.0)
                if name == "cuped":
                    z = z - np.cov(z, x)[0, 1] / x.var(ddof=1) * (x - x.mean())
                a, b = z[treat], z[~treat]
                se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                hits[effect] += abs(a.mean() - b.mean()) / se > norm.ppf(0.975)
        out[name] = {"power": hits[lift] / draws, "false_alarm": hits[0.0] / draws}
    return out
