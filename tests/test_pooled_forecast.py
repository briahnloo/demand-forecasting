import numpy as np
import pandas as pd

import pooled_forecast


def make_panel(products=12, months=40):
    rng = np.random.default_rng(0)
    index = pd.period_range("2022-01", periods=months, freq="M")
    season = 1 + 0.4 * np.sin(2 * np.pi * np.arange(months) / 12)
    y = rng.poisson(rng.uniform(20, 80, products)[:, None] * season).astype(float)
    y[0, :30] = np.nan     # one late launch
    names = [f"p{i}" for i in range(products)]
    return pd.DataFrame(y, index=names, columns=index), pd.Series(["TEE", "HOODIE"] * (products // 2), index=names)


def test_forecast_follows_the_season():
    panel, category = make_panel()
    train, future = panel.iloc[:, :-3], panel.iloc[:, -3:].to_numpy()
    f = pooled_forecast.forecast(train, category)
    assert f.shape == (12, 3) and (f > 0).all()
    last = train.iloc[:, -1:].to_numpy()
    assert np.abs(f - future).sum() < np.abs(last - future).sum()
