"""
Daily order load for Airflow 3.

Loads every closed day that isn't loaded yet, rebuilds only what changed and
runs the dbt tests. Airflow does not make up for runs it missed while it was
down or paused, so each run catches up by itself. The load fails, and Airflow
retries it, when yesterday has no files. One run at a time: DuckDB allows one
writer.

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
        # Airflow 3 passes the date the run starts on, and the last closed day is the one before
        bash_command=f"{PYTHON} -m warehouse.load --root {ROOT} --until {{{{ macros.ds_add(ds, -1) }}}}",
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
