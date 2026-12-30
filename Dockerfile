FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 make && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY . .
RUN useradd --create-home app && mkdir -p data outputs && chown -R app data outputs
USER app

# Generates a simulated store, forecasts it and scores the result
CMD ["make", "all", "PY=python"]
