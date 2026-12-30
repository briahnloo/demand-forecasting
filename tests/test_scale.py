"""Distributed runs give the same answers as local ones and survive a dying worker."""

import os

import numpy as np
import pandas as pd
import pytest
import ray

from scale import backtest, engines


@pytest.fixture(scope="module")
def cluster():
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()


@pytest.fixture(scope="module")
def data():
    return backtest.make_panel(products=10, seed=1)


def test_split_work_matches_one_process(cluster, data, tmp_path):
    panel = data[0]
    assert backtest.run_prophet(panel, 2, tmp_path, slice_size=3) == 8
    cut = backtest.cutoffs(panel, 2)[0]
    split = pd.concat(pd.read_parquet(f) for f in tmp_path.glob(f"cutoff={cut}_*.parquet"))
    whole = backtest.prophet_slice(panel, cut, list(panel.index))
    keys = ["product", "h"]
    pd.testing.assert_frame_equal(split.sort_values(keys).reset_index(drop=True),
                                  whole.sort_values(keys).reset_index(drop=True), rtol=1e-6)


def test_a_stopped_run_picks_up_where_it_left_off(cluster, data, tmp_path):
    panel = data[0]
    backtest.run_prophet(panel, 1, tmp_path, slice_size=3)
    next(iter(tmp_path.glob("*.parquet"))).unlink()
    assert backtest.run_prophet(panel, 1, tmp_path, slice_size=3) == 1


def test_a_killed_worker_is_retried(cluster, tmp_path):
    @ray.remote(max_retries=backtest.prophet_task._default_options["max_retries"])
    def dies_once(marker):
        if not marker.exists():
            marker.touch()
            os._exit(1)
        return "done"
    assert ray.get(dies_once.remote(tmp_path / "died")) == "done"


def test_forecasts_never_see_past_the_cutoff(data):
    panel = data[0].copy()
    cut = backtest.cutoffs(panel, 1)[0]
    names = list(panel.index[:2])
    before = backtest.prophet_slice(panel, cut, names)
    panel.iloc[:, cut + 1:] = 1e6
    assert np.allclose(before["prophet"], backtest.prophet_slice(panel, cut, names)["prophet"])


def test_engines_agree(tmp_path):
    engines.write_rows(tmp_path / "orders", 40_000)
    assert engines.with_pandas(tmp_path / "orders") == engines.with_duckdb(tmp_path / "orders")
