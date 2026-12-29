"""
Notice when demand stops behaving the way the model learned.

The simulator plants a break on a known week, so each detector can be graded
on how many weeks it takes to react. Thresholds come from markets with no
break, set so that one quiet half-year in ten raises a false alarm. That puts
the detectors on equal terms.
"""

import numpy as np

from lab import structure
from lab.simulator import CATEGORIES


def residual_scores(market, history_weeks):
    """Weekly standardised forecast errors per category, with the model frozen at go-live."""
    full = market.observed()
    s = structure.fit(full.upto(history_weeks))
    half_year = np.arange(history_weeks - 26, history_weeks)
    level = structure.rolling_level(s.demand[:, -26:], s.factor(full.category, full.promo_plan, half_year), 26)[:, -1]
    weeks = np.arange(history_weeks - 26, full.weeks)
    expected = level[:, None] * s.factor(full.category, full.promo_plan, weeks)
    actual = np.concatenate([
        s.demand[:, -26:],
        np.column_stack([structure.update_demand(s, full.upto(t + 1))[:, t] for t in range(history_weeks, full.weeks)]),
    ], axis=1)
    ratio = np.stack([actual[full.category == c].sum(0) / expected[full.category == c].sum(0) - 1
                      for c in range(len(CATEGORIES))])
    quiet = ratio[:, :26]
    return (ratio[:, 26:] - quiet.mean(1, keepdims=True)) / quiet.std(1, keepdims=True)


def single_week(scores):
    """Largest error in any category this week."""
    return np.abs(scores).max(0)


def cusum(scores, slack=0.5):
    """Errors that keep leaning the same way add up; random ones cancel out."""
    up = down = np.zeros(len(scores))
    out = []
    for z in scores.T:
        up = np.maximum(0, up + z - slack)
        down = np.maximum(0, down - z - slack)
        out.append(max(up.max(), down.max()))
    return np.array(out)


def psi(market, history_weeks, bins=10):
    """Population stability index of units per product, a common off-the-shelf drift check."""
    obs = market.observed()
    old = obs.sales[:, history_weeks - 8:history_weeks].ravel()
    edges = np.unique(np.quantile(old, np.linspace(0, 1, bins + 1)[1:-1]))

    def share(v):
        return np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1) / len(v) + 1e-4

    p = share(old)
    return np.array([((share(obs.sales[:, t]) - p) * np.log(share(obs.sales[:, t]) / p)).sum()
                     for t in range(history_weeks, obs.weeks)])


def statistics(market):
    """Every detector's weekly alarm statistic over the live period."""
    h = market.sc.history_weeks
    z = residual_scores(market, h)
    return {"Single-week error": single_week(z), "CUSUM on forecast errors": cusum(z),
            "PSI on raw sales": psi(market, h)}


def weeks_to_detect(stat, threshold, shock_week):
    """Weeks from the break to the first alarm. None if missed or if it fired before the break."""
    hits = np.flatnonzero(stat > threshold)
    if len(hits) == 0 or hits[0] < shock_week:
        return None
    return int(hits[0] - shock_week + 1)
