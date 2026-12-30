PY ?= python

.PHONY: all data pipeline evaluate benchmark lab warehouse backtest engines test lint coverage audit lock clean

all: data pipeline evaluate

data:
	$(PY) generate_data.py

pipeline:
	$(PY) data_prep.py
	$(PY) size_allocation.py
	$(PY) product_forecast.py
	$(PY) pooled_forecast.py
	$(PY) sku_allocation.py

evaluate:
	$(PY) evaluate.py

benchmark:
	$(PY) benchmark.py

lab:
	$(PY) -m lab.run

# Simulate 90 days of order events, load them, build and test the dbt models, reconcile
warehouse:
	$(PY) -m warehouse.events
	$(PY) -m warehouse.load
	WAREHOUSE_DB=$(CURDIR)/data/warehouse/warehouse.duckdb dbt build --project-dir warehouse/dbt --profiles-dir warehouse/dbt
	$(PY) -m warehouse.reconcile

backtest:
	$(PY) -m scale.backtest

engines:
	$(PY) -m scale.engines

test:
	$(PY) -m pytest -q

lint:
	ruff check .

coverage:
	coverage erase
	coverage run -m pytest -q
	coverage combine
	coverage report

audit:
	pip-audit -r requirements.lock --no-deps --disable-pip

LOCK = uv pip compile -q --python-version 3.12 --python-platform linux --custom-compile-command "make lock"
lock:
	$(LOCK) requirements.txt -o requirements.lock
	$(LOCK) requirements-dev.txt -c requirements.lock -o requirements-dev.lock

clean:
	rm -rf data outputs models warehouse/dbt/target warehouse/dbt/logs
