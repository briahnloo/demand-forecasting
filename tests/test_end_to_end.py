"""Generate a small dataset, run the whole pipeline in a scratch copy, and score it."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STEPS = ["data_prep.py", "size_allocation.py", "product_forecast.py", "pooled_forecast.py",
         "sku_allocation.py"]


def test_pipeline_runs_and_beats_trailing_mean(tmp_path):
    for name in ["config.py", "generate_data.py", "evaluate.py", *STEPS]:
        shutil.copy(REPO / name, tmp_path / name)

    def run(*args):
        return subprocess.run([sys.executable, *args], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout

    run("generate_data.py", "--start", "2023-01", "--products", "12", "--seed", "3")
    for step in STEPS:
        run(step)

    out = tmp_path / "outputs"
    products = pd.read_csv(out / "product_forecasts.csv")
    skus = pd.read_csv(out / "sku_forecasts.csv")
    assert (products["forecast_units"] >= 0).all()

    # Size allocation must add back up to the product forecast, month by month
    keys = ["product_handle", "forecast_month"]
    joined = (skus.groupby(keys)["forecast_units"].sum().rename("sku_total").reset_index()
              .merge(products[keys + ["forecast_units"]], on=keys))
    assert (joined["sku_total"] - joined["forecast_units"].round()).abs().max() <= 1

    summary = json.loads(run("-c", "import json, evaluate; "
                                   "print(json.dumps(evaluate.score()[2]))").splitlines()[-1])
    assert summary["forecast_units"] < summary["trailing_mean"]
