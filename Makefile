PY ?= python

.PHONY: all data pipeline evaluate benchmark lab test clean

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

test:
	$(PY) -m pytest -q

clean:
	rm -rf data outputs models
