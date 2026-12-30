"""
Daily order load for Airflow 3.

Loads the day that just closed, rebuilds only what changed, runs the dbt tests
and reconciles. Past days can be backfilled or rerun in any order because the
load skips events it already has. One run at a time: DuckDB allows one writer.

Set REPO_DIR and WAREHOUSE_ROOT in the Airflow environment.
"""

import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

REPO = os.environ.get("REPO_DIR", "/app")
ROOT = os.environ.get("WAREHOUSE_ROOT", f"{REPO}/data/warehouse")
PYTHON = os.environ.get("PIPELINE_PYTHON", "python")
DBT = f"--project-dir {REPO}/warehouse/dbt --profiles-dir {REPO}/warehouse/dbt"
ENV = {"WAREHOUSE_DB": f"{ROOT}/warehouse.duckdb"}

with DAG(
    dag_id="orders_daily",
    description="Load order events, build daily units per product, check the result",
    schedule="0 3 * * *",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5), "execution_timeout": timedelta(hours=1)},
) as dag:
    load = BashOperator(
        task_id="load_events",
        # Airflow 3 passes the date the run starts on, and the day that just closed is the one before
        bash_command=f"{PYTHON} -m warehouse.load --root {ROOT} --date {{{{ macros.ds_add(ds, -1) }}}}",
        cwd=REPO,
    )
    build = BashOperator(
        task_id="build_and_test_models",
        bash_command=f"dbt build {DBT}",
        env=ENV,
        append_env=True,
        cwd=REPO,
    )
    load >> build
