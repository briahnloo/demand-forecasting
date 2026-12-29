"""
Weekly retail simulator with stock levels, promotions and a sealed answer key.

A `Market` draws the demand every product would see if it never sold out. Stock
then limits what is actually sold. Models only ever receive an `Observed`
object, which holds what a real store would know: sales, opening stock and the
promotion calendar. True demand stays on the `Market` and is used for grading.
"""

from dataclasses import dataclass, replace

import numpy as np

WEEKS_PER_YEAR = 52
CATEGORIES = ["tee", "hoodie", "sweats", "jacket", "beanie", "hat"]
PRICES = np.array([38.0, 85.0, 70.0, 160.0, 30.0, 35.0])
BASE_UNITS = np.array([18.0, 14.0, 10.0, 5.0, 8.0, 7.0])   # median units per week
PEAK_WEEK = np.array([28, 2, 1, 0, 1, 27])                 # summer or winter goods
SEASON_STRENGTH = np.array([0.35, 0.50, 0.45, 0.65, 0.70, 0.30])
PROMO_LIFT = np.array([1.70, 1.50, 1.60, 1.35, 1.80, 1.55])


@dataclass(frozen=True)
class Scenario:
    """Settings for one simulated market."""
    seed: int = 0
    products: int = 600
    history_weeks: int = 104
    live_weeks: int = 26
    lead_time: int = 2            # full weeks an order spends in transit
    dispersion: float = 8.0       # lower means noisier week-to-week demand
    promo_rate: float = 0.10
    promo_target: str = "slow"    # "slow" aims discounts at slow weeks, "random" does not
    spike_rate: float = 0.003     # chance a product goes briefly viral in a given week
    buyer_multiplier: float = 1.1 # how generously the original buyer restocks
    mismatch: bool = False        # break the models' assumptions, see Market._mismatch
    shock: str = "none"           # "none", "drop", "fade" or "lost_feed"
    shock_week: int = 0           # weeks after history ends
    shock_category: int = 0


@dataclass(frozen=True)
class Observed:
    """Everything a store would know. Rows are products, columns are weeks."""
    sales: np.ndarray
    opening_stock: np.ndarray
    promo_plan: np.ndarray        # includes future weeks: promotions are planned ahead
    category: np.ndarray
    launch: np.ndarray

    @property
    def weeks(self):
        return self.sales.shape[1]

    @property
    def sold_out(self):
        return self.active & (self.sales >= self.opening_stock)

    @property
    def active(self):
        return np.arange(self.weeks)[None, :] >= self.launch[:, None]

    def upto(self, week):
        return replace(self, sales=self.sales[:, :week], opening_stock=self.opening_stock[:, :week])


class Market:
    """Draws true demand once, then plays out stock week by week under any ordering policy."""

    def __init__(self, sc: Scenario):
        self.sc = sc
        rng = np.random.default_rng(sc.seed)
        n, total = sc.products, sc.history_weeks + sc.live_weeks
        week = np.arange(total)

        self.category = rng.choice(len(CATEGORIES), n, p=[0.28, 0.22, 0.16, 0.10, 0.12, 0.12])
        self.price = PRICES[self.category]
        base = BASE_UNITS[self.category] * rng.lognormal(0, 0.6, n)
        late = rng.random(n) < 0.25
        self.launch = np.where(late, rng.integers(8, sc.history_weeks - 12, n), 0)
        active = week[None, :] >= self.launch[:, None]

        shift, drift = self._mismatch(n, total)
        phase = 2 * np.pi * (week[None, :] - PEAK_WEEK[self.category][:, None] - shift[:, None]) / WEEKS_PER_YEAR
        season = np.exp(SEASON_STRENGTH[self.category][:, None] * np.cos(phase))
        holiday = np.isin(week % WEEKS_PER_YEAR, [47, 48, 49, 50])
        season = season * np.where(holiday, 1.35, 1.0)

        trend = np.exp(rng.normal(0, 0.15, n)[:, None] * (week - week[0]) / WEEKS_PER_YEAR)
        age = np.clip(week[None, :] - self.launch[:, None], 0, None)
        bump = np.where(late[:, None], 1 + 0.8 * np.exp(-age / 6), 1.0)

        chance = np.full((n, total), sc.promo_rate)
        if sc.promo_target == "slow":
            aim = season ** -1.6
            chance = np.clip(sc.promo_rate * aim / aim.mean(), 0, 0.6)
        self.promo = (rng.random((n, total)) < chance) & active
        lift = np.where(self.promo, PROMO_LIFT[self.category][:, None], 1.0)
        spike = np.where(rng.random((n, total)) < sc.spike_rate, 3.0, 1.0)

        mean = base[:, None] * season * trend * bump * lift * active
        mean = mean * self._demand_shock(week) * drift
        self.expected = mean                   # answer key: expected demand, spikes unknowable
        noise = rng.gamma(sc.dispersion, 1 / sc.dispersion, (n, total))
        self.demand = rng.poisson(mean * spike * noise)   # answer key: units customers wanted
        self._feed = rng.random((n, total))
        self._first_buy = np.ceil(base * rng.uniform(1.0, 2.0, n) * (sc.lead_time + 1))

        self.on_hand = np.zeros(n)
        # An order placed as week t closes arrives at the start of week t + lead_time + 1
        self.pipeline = [np.zeros(n) for _ in range(sc.lead_time + 1)]
        self.week = 0
        self.sales = np.zeros((n, total))
        self.opening = np.zeros((n, total))

    def _mismatch(self, n, total):
        """
        Optional ways for the market to disagree with the models. Every product
        peaks up to eight weeks off its category, and popularity wanders from
        week to week, where the models expect a shared season and a steady level.
        """
        if not self.sc.mismatch:
            return np.zeros(n), np.ones((n, total))
        rng = np.random.default_rng(self.sc.seed + 10_000)
        steps = rng.normal(0, 0.10, (n, total))
        wander = np.zeros((n, total))
        for t in range(1, total):
            wander[:, t] = 0.95 * wander[:, t - 1] + steps[:, t]
        return rng.uniform(-8, 8, n), np.exp(wander - wander.var() / 2)

    def _demand_shock(self, week):
        sc = self.sc
        start = sc.history_weeks + sc.shock_week
        factor = np.ones((sc.products, len(week)))
        hit = self.category == sc.shock_category
        since = np.clip(week - start + 1, 0, None)
        if sc.shock == "drop":
            factor[hit] = np.where(since > 0, 0.75, 1.0)
        elif sc.shock == "fade":
            factor[hit] = 0.97 ** since
        return factor

    def play_week(self, order):
        """Receive stock, sell through the week, then place `order` (arrives after the lead time)."""
        t = self.week
        launching = (self.launch == t)
        self.on_hand = self.on_hand + self.pipeline.pop(0) + np.where(launching, self._first_buy, 0)
        self.opening[:, t] = self.on_hand
        self.sales[:, t] = np.minimum(self.demand[:, t], self.on_hand)
        self.on_hand = self.on_hand - self.sales[:, t]
        self.week += 1
        self.pipeline.append(np.maximum(0, np.round(order(self))))

    @property
    def stock_position(self):
        """Units on the shelf plus units already on order."""
        return self.on_hand + sum(self.pipeline)

    def observed(self):
        """What the store can see so far. A lost feed drops 20% of sales records from the data."""
        sales = self.sales[:, :self.week].copy()
        if self.sc.shock == "lost_feed":
            start = self.sc.history_weeks + self.sc.shock_week
            late = np.arange(self.week) >= start
            sales = np.where(late[None, :], np.floor(sales * 0.8 + self._feed[:, :self.week]), sales)
            sales = np.minimum(sales, self.sales[:, :self.week])
        return Observed(sales, self.opening[:, :self.week].copy(), self.promo, self.category, self.launch)

    def play_history(self):
        while self.week < self.sc.history_weeks:
            self.play_week(buyer_rule)
        return self

    def play_all(self):
        while self.week < self.sales.shape[1]:
            self.play_week(buyer_rule)
        return self


def buyer_rule(market):
    """The original buyer: restock to a multiple of the last four weeks' average sales."""
    t, sc = market.week, market.sc
    weeks = np.arange(max(0, t - 4), t)
    active = weeks[None, :] >= market.launch[:, None]
    mean = (market.sales[:, weeks] * active).sum(1) / np.maximum(active.sum(1), 1)
    target = np.ceil(sc.buyer_multiplier * mean * (sc.lead_time + 1)) + 2
    return np.where(active.any(1), target - market.stock_position, 0)
