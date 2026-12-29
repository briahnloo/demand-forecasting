"""
Estimate demand from sales, allowing for weeks when a product sold out.

A sold-out week only says that demand was at least the stock on the shelf. The
model treats demand as

    product level x category season x category promotion lift

with negative binomial noise. Expectation-maximisation alternates between
filling in sold-out weeks with their expected demand given "at least this much"
and refitting the pieces. Nothing here reads the simulator's answer key.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import nbinom

from lab.simulator import CATEGORIES, WEEKS_PER_YEAR

DISPERSION_GRID = np.array([1.5, 2.5, 4, 6, 8, 11, 16, 30, 100.0])


@dataclass
class Structure:
    season: np.ndarray       # category x week of year, averages 1
    lift: np.ndarray         # one promotion multiplier per category
    dispersion: float
    demand: np.ndarray       # estimated demand per product-week
    level: np.ndarray        # smoothed product level per week

    def factor(self, category, promo, weeks):
        """Season times promotion effect for the given absolute weeks."""
        s = self.season[category][:, np.asarray(weeks) % WEEKS_PER_YEAR]
        return s * np.where(promo[:, weeks], self.lift[category][:, None], 1.0)


def expected_given_at_least(mean, k, floor):
    """E[demand | demand >= floor] for negative binomial demand with the given mean."""
    mean = np.maximum(mean, 1e-6)
    p = k / (k + mean)
    tail = nbinom.sf(floor - 1, k, p)
    upper = mean * nbinom.sf(floor - 2, k + 1, p)
    # Far in the tail both terms vanish; the floor itself is then the safe answer
    return np.where(tail > 1e-10, np.maximum(upper / np.maximum(tail, 1e-300), floor), floor)


def rolling_level(y, exposure, half_width):
    """Centred rolling ratio of units to exposure."""
    def window(x):
        c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
        n = x.shape[1]
        lo = np.clip(np.arange(n) - half_width, 0, n)
        hi = np.clip(np.arange(n) + half_width + 1, 0, n)
        return c[:, hi] - c[:, lo]
    # Half a unit of prior weight keeps products with almost no sales away from zero
    overall = y.sum(1, keepdims=True) / np.maximum(exposure.sum(1, keepdims=True), 1e-9)
    return (window(y) + 0.5 * overall) / (window(exposure) + 0.5)


def _dispersion(y, mean, sold_out, stock, use):
    """Grid maximum likelihood, scoring sold-out weeks by the chance of reaching the stock level."""
    ok, cut = use & ~sold_out, use & sold_out
    best = []
    for k in DISPERSION_GRID:
        ll = nbinom.logpmf(np.round(y[ok]), k, k / (k + mean[ok])).sum()
        ll += np.log(np.maximum(nbinom.sf(stock[cut] - 1, k, k / (k + mean[cut])), 1e-12)).sum()
        best.append(ll)
    return float(DISPERSION_GRID[int(np.argmax(best))])


def fit(obs, sold_out_weeks="recover", iterations=25):
    """
    Fit level, season, lift and dispersion.

    sold_out_weeks decides what happens when a product ran out:
      "trust"    take sales as demand, which is what happens when nobody checks
      "skip"     drop those weeks and fill them with the fitted mean
      "recover"  treat sales as a lower bound on demand
    """
    y = obs.sales.astype(float).copy()
    active = obs.active
    sold_out = obs.sold_out if sold_out_weeks != "trust" else np.zeros_like(active)
    if sold_out_weeks == "skip":
        active = active & ~sold_out
    promo = obs.promo_plan[:, :obs.weeks]
    woy = np.arange(obs.weeks) % WEEKS_PER_YEAR
    n_cat = len(CATEGORIES)
    season, lift, k = np.ones((n_cat, WEEKS_PER_YEAR)), np.ones(n_cat), 8.0
    members = [obs.category == c for c in range(n_cat)]

    for step in range(iterations):
        promo_mult = np.where(promo, lift[obs.category][:, None], 1.0)
        # A year-wide window for the level keeps the season from leaking into it
        year_level = rolling_level(y * active, season[obs.category][:, woy] * promo_mult * active, 26)
        for c, m in enumerate(members):
            if not m.any():
                continue
            fitted = (year_level * promo_mult * active)[m]
            top = np.bincount(woy, (y * active)[m].sum(0), WEEKS_PER_YEAR)
            bottom = np.bincount(woy, fitted.sum(0), WEEKS_PER_YEAR)
            season[c] = np.where(bottom > 0, top / np.maximum(bottom, 1e-9), 1.0)
            season[c] /= season[c].mean()
        base = season[obs.category][:, woy]
        level = rolling_level(y * active, base * promo_mult * active, 6)
        for c, m in enumerate(members):
            on = promo[m] & active[m]
            if on.any():
                lift[c] = y[m][on].sum() / np.maximum((level * base)[m][on].sum(), 1e-9)
        mean = level * base * np.where(promo, lift[obs.category][:, None], 1.0)
        if step in (5, iterations - 2):
            k = _dispersion(y, np.maximum(mean, 1e-6), sold_out, obs.opening_stock, active)
        if sold_out_weeks == "recover" and sold_out.any():
            y[sold_out] = expected_given_at_least(mean[sold_out], k, obs.opening_stock[sold_out])
    if sold_out_weeks == "skip":
        y[sold_out] = np.maximum(mean, 0)[sold_out]
    return Structure(season, lift, k, y * obs.active, level)


def update_demand(structure, obs, recover=True, window=40, iterations=5):
    """Estimate demand for recent weeks with season, lift and dispersion held fixed."""
    y = obs.sales.astype(float).copy()
    known = structure.demand.shape[1]
    start = max(0, obs.weeks - window)
    y[:, :min(start, known)] = structure.demand[:, :min(start, known)]
    if not recover:
        return y
    weeks = np.arange(start, obs.weeks)
    active, cut = obs.active[:, weeks], obs.sold_out[:, weeks]
    factor = structure.factor(obs.category, obs.promo_plan, weeks)
    recent, stock = y[:, weeks], obs.opening_stock[:, weeks]
    for _ in range(iterations):
        mean = rolling_level(recent * active, factor * active, 6) * factor
        recent[cut] = expected_given_at_least(mean[cut], structure.dispersion, stock[cut])
    y[:, weeks] = recent * active
    return y
