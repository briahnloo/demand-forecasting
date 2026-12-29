"""
Demand forecasts for the next few weeks, one model shared by all products.

The structural forecast is recent level x season x promotion lift. LightGBM
then learns how far to move away from it, using patterns pooled across every
product. Two simple baselines sit alongside.

Hyperparameters were set once by hand and never tuned against the answer key.
"""

import lightgbm as lgb
import numpy as np

from lab import structure
from lab.simulator import WEEKS_PER_YEAR

HALF_LIFE = 4.0
FEATURES = ["weeks_ahead", "week_of_year", "category", "promo", "season", "age",
            "log_level", "short_vs_level", "long_vs_level", "last_year_vs_level", "sold_out_share"]


def _weighted_level(y, factor, active, end, width, half_life=None):
    """Units per unit of season-and-promo exposure over the `width` weeks before `end`."""
    w = np.arange(max(0, end - width), end)
    weight = np.ones(len(w)) if half_life is None else 0.5 ** ((end - 1 - w) / half_life)
    use = active[:, w] * weight
    return (y[:, w] * use).sum(1) / np.maximum((factor[:, w] * use).sum(1), 1e-9)


class PooledForecaster:
    """recover=True trains on demand estimated by structure.fit, recover=False on raw sales."""

    def __init__(self, horizon=3, recover=True, boost=True):
        self.horizon, self.recover, self.boost = horizon, recover, boost

    def fit(self, obs):
        self.structure = structure.fit(obs, "recover" if self.recover else "trust")
        y = self.structure.demand
        if self.boost:
            factor = self.structure.factor(obs.category, obs.promo_plan, np.arange(obs.weeks))
            rows = [(*self._features(obs, y, factor, o, h), y[:, o + h - 1])
                    for o in range(20, obs.weeks - self.horizon + 1, 2)
                    for h in range(1, self.horizon + 1)]
            keep = [r[2] for r in rows]
            X = np.vstack([r[0][k] for r, k in zip(rows, keep, strict=True)])
            base = np.concatenate([r[1][k] for r, k in zip(rows, keep, strict=True)])
            target = np.concatenate([r[3][k] for r, k in zip(rows, keep, strict=True)])
            self.model = lgb.LGBMRegressor(objective="poisson", n_estimators=150, learning_rate=0.04,
                                           num_leaves=15, min_child_samples=100, verbose=-1,
                                           random_state=0, n_jobs=2)
            self.model.fit(X, target, init_score=np.log(base), feature_name=FEATURES,
                           categorical_feature=["category"])
        self._fit_noise(obs, y)
        return self

    def _features(self, obs, y, factor, origin, h):
        """Features known at the end of week origin-1 for a target h weeks ahead."""
        t = origin + h - 1
        active = np.arange(origin)[None, :] >= obs.launch[:, None]
        level = np.maximum(_weighted_level(y, factor, active, origin, 12, HALF_LIFE), 0.05)
        short = _weighted_level(y, factor, active, origin, 3)
        long = _weighted_level(y, factor, active, origin, 26)
        ahead = self.structure.factor(obs.category, obs.promo_plan, [t])[:, 0]
        last_year = np.full(len(y), np.nan)
        if t - WEEKS_PER_YEAR >= 2:
            last_year = _weighted_level(y, factor, active, min(t - WEEKS_PER_YEAR + 3, origin), 5)
            last_year[obs.launch > t - WEEKS_PER_YEAR - 2] = np.nan
        w = np.arange(max(0, origin - 8), origin)
        out = (obs.sold_out[:, w] if self.recover else np.zeros((len(y), len(w)))).mean(1)
        base = np.maximum(level * ahead, 0.05)
        X = np.column_stack([
            np.full(len(y), h), np.full(len(y), t % WEEKS_PER_YEAR), obs.category,
            obs.promo_plan[:, t], self.structure.season[obs.category, t % WEEKS_PER_YEAR],
            origin - obs.launch, np.log(level), np.log((short + 0.1) / (level + 0.1)),
            np.log((long + 0.1) / (level + 0.1)), np.log((last_year + 0.1) / (level + 0.1)), out])
        return X, base, origin - obs.launch >= 3

    def _fit_noise(self, obs, y):
        """How far totals over the horizon land from forecast, as a dispersion for safety stock."""
        num = den = 0.0
        for o in range(obs.weeks - 26, obs.weeks - self.horizon + 1, self.horizon):
            f = self._predict(obs, y, o).sum(1)
            a = y[:, o:o + self.horizon].sum(1)
            use = o - obs.launch >= 3
            num += (f[use] ** 2).sum()
            den += ((a[use] - f[use]) ** 2 - f[use]).sum()
        self.noise = float(np.clip(num / max(den, 1e-9), 1, 200))

    def _predict(self, obs, y, origin):
        factor = self.structure.factor(obs.category, obs.promo_plan, np.arange(origin))
        out = []
        for h in range(1, self.horizon + 1):
            X, base, _ = self._features(obs, y, factor, origin, h)
            out.append(base * np.exp(self.model.booster_.predict(X, raw_score=True)) if self.boost else base)
        return np.column_stack(out)

    def predict(self, obs):
        """Products x horizon forecast from the end of the observed data."""
        return self._predict(obs, structure.update_demand(self.structure, obs, self.recover), obs.weeks)


class TrailingMean:
    """Average weekly sales over the last eight weeks."""

    def __init__(self, horizon=3):
        self.horizon = horizon

    def fit(self, obs):
        return self

    def predict(self, obs):
        w = slice(max(0, obs.weeks - 8), obs.weeks)
        act = obs.active[:, w]
        mean = (obs.sales[:, w] * act).sum(1) / np.maximum(act.sum(1), 1)
        return np.repeat(mean[:, None], self.horizon, axis=1)


class SeasonalNaive(TrailingMean):
    """The same week last year; the trailing mean stands in for newer products."""

    def predict(self, obs):
        out = super().predict(obs)
        for h in range(self.horizon):
            t = obs.weeks + h - WEEKS_PER_YEAR
            old = obs.launch <= t
            out[old, h] = obs.sales[old, t]
        return out
