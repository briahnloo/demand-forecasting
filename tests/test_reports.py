"""The commands that produce the published numbers run and write what they say they do."""

import json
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
