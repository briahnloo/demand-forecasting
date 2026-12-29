"""The commands that produce the published numbers run and write what they say they do."""

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

import evaluate


def test_wape():
    assert evaluate.wape(pd.Series([8, 12]), pd.Series([10, 10])) == pytest.approx(0.2)


def test_lab_writes_every_table(tmp_path):
    subprocess.run([sys.executable, "-m", "lab.run", "--seeds", "1", "--drift-runs", "1", "--out", str(tmp_path)],
                   check=True, capture_output=True)
    results = json.loads((tmp_path / "lab_results.json").read_text())
    assert set(results) == {"stockouts", "forecasts", "reorders", "promotions", "product_tests", "drift"}
    assert "All of this is simulated" in (tmp_path / "lab_results.md").read_text()
    best = {r["market"]: r["wape_demand"] for r in results["forecasts"] if r["model"] == "Perfect knowledge"}
    assert all(r["wape_demand"] >= best[r["market"]] for r in results["forecasts"])


def test_a_broken_export_stops_the_pipeline_with_a_message(tmp_path):
    (tmp_path / "orders_export.csv").write_text("Name,Created at\n#1,2024-01-01\n")
    done = subprocess.run([sys.executable, "data_prep.py"], capture_output=True, text=True, check=False,
                          env={**os.environ, "DEMAND_DATA_DIR": str(tmp_path),
                               "DEMAND_OUTPUT_DIR": str(tmp_path / "out")})
    assert done.returncode == 1
    assert "missing columns: Lineitem sku" in done.stderr and "Traceback" not in done.stderr
