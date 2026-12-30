# demand-forecasting

Monthly demand forecasts per product and per size for a direct-to-consumer apparel brand, built from Shopify order and inventory exports. I wrote the original pipeline at Fracture for inventory planning. That code is published here with the company's permission, with every product name, SKU and vendor removed. The pooled model and the demand lab were added later for this repo. The real order history stays private, so the repo ships with a generator that produces synthetic exports in the same format.

## The data is made up

I can't share the company's real orders, so I wrote code that invents a store and trained the models on that. Every result here describes how the models did in a world I built. Real customers are messier, and real sales would probably make some of these numbers look worse, maybe by a lot. Use them to compare the models with each other. If someone wanted to order actual inventory with this, I'd test it on their own sales history first.

Made-up data does have one advantage. I know the true demand behind every simulated sale, including the sales that never happened because a product ran out, so each model can be graded against the right answer. No real store can do that.

## What is here

| Folder | What it does |
|---|---|
| Top level | The monthly pipeline: clean Shopify exports, forecast products, split into sizes, score |
| `lab/` | A store simulator with stockouts and promotions, and models that correct for them |
| `warehouse/` | Order events loaded incrementally into DuckDB, modeled in dbt, scheduled with Airflow |
| `scale/` | A backtest split across Ray workers, and the same job timed in pandas, DuckDB and Spark |

## Pipeline

| Step | Script | Output |
|---|---|---|
| Clean orders, map SKUs to products, build monthly sales | `data_prep.py` | `sku_product_mapping.csv`, `monthly_product_sales.csv`, data quality report |
| Size mix per category and per product | `size_allocation.py` | `category_size_ratios.csv`, `product_size_ratios.csv` |
| Three-month product forecasts, one Prophet model each | `product_forecast.py` | `product_forecasts.csv`, one chart per product |
| Three-month product forecasts, one model for all products | `pooled_forecast.py` | `pooled_forecasts.csv` |
| Split product forecasts into SKUs | `sku_allocation.py` | `sku_forecasts.csv` |
| Score against held-out months | `evaluate.py` | `evaluation.md` |

Real Shopify exports are messy in specific ways, and `data_prep.py` handles each one. A third-party warehouse adds its own prefix to some SKUs. The earliest orders predate SKU tracking, so their SKU is recovered from the line-item name using later orders that carry both. Some products never appear in the inventory export and get a handle derived from the SKU. Refunded and voided lines are dropped.

`validate.py` checks the exports first. A missing column or an empty file stops the run and says why. Single bad rows, such as a negative quantity or a year typed as 2093, are written to `quarantined_orders.csv` and left out, unless they pass 1% of the file. An order that appears twice because two exports were joined is counted once. Before these checks, uploading the same export twice doubled every sale, and three rows with a mistyped year moved the whole forecast to 2093.

Forecasting happens at the product level, because size-level series are too sparse to model. Products are sorted into tiers by how many months they have sold. Tier 1 (six months or more) gets a Prophet model with multiplicative seasonality, and yearly seasonality switches on once a product has 18 months. Tier 2 (three to five months) gets Prophet with trend only. Tier 3 (one or two months) is forecast at the category's average monthly units per product.

The pooled model is a later addition. A product with eight months of sales gives Prophet eight points to learn from, so `pooled_forecast.py` trains a single LightGBM model on every product together. Each forecast starts from the product's recent level times its category's seasonal shape, and LightGBM learns the correction. Its 80% ranges are conformal: the model forecasts from earlier cut-off months, and the size of those misses sets the width.

Size allocation then splits each Prophet forecast across its SKUs. A product with plenty of sales history uses mostly its own size mix; one with little history leans on its category's mix, with the blend weight set by units sold (80/20 above 100 units, 50/50 above 50, 20/80 below that). Largest-remainder rounding keeps the integer SKU forecasts summing to the product total.

## Synthetic data

`generate_data.py` simulates 36 products across eight categories from January 2022 to September 2025, then three more months that are held back for scoring. Each product has its own base level, trend and launch date. Warm-weather categories peak in summer and cold-weather ones in winter, November and December get a holiday lift, and new products sell above their eventual level for their first few months. Daily units are Poisson draws from that expected demand, so even a perfect model has error. The oracle row in the results is that floor.

The exports reproduce the problems above on purpose: 30% of SKUs carry a warehouse prefix, about 60% of order lines in the first four months have no SKU, two products are missing from the inventory file, and 2% of orders are refunded.

## Results

Each seed is a different synthetic catalog. WAPE is total absolute error over total units, across every product and held-out month.

![Forecast error by method across six seeds](docs/benchmark.png)

| Seed | Pooled LightGBM | Prophet pipeline | Seasonal naive | Trailing 3-month mean | Oracle |
|---|---|---|---|---|---|
| 5 | 13.0% | 22.0% | 34.4% | 40.5% | 10.9% |
| 7 | 13.9% | 24.9% | 42.4% | 50.7% | 10.1% |
| 11 | 9.8% | 23.4% | 38.6% | 47.2% | 9.4% |
| 23 | 16.0% | 25.4% | 24.7% | 52.0% | 10.5% |
| 42 | 16.5% | 27.2% | 36.3% | 41.1% | 8.2% |
| 99 | 21.4% | 30.1% | 27.5% | 59.8% | 10.6% |
| Mean | 15.1% | 25.5% | 34.0% | 48.6% | 10.0% |

The pooled model averages 15.1%, against 25.5% for the Prophet pipeline and 34.0% for same-month-last-year, the baseline a buyer would otherwise use. A perfect model would still miss by 10.0%.

Prophet's lead over seasonal naive comes almost entirely from newer products, which have no last year to copy. On established Tier 1 products those two are even, 22.5% and 23.0%, while the pooled model gets 14.8%. A trailing three-month mean is the worst option because the holdout runs straight into the holiday peak.

One holdout can flatter a model, so `scale/backtest.py` repeats the test from twelve different months on a separate catalog of 100 products. The pooled model had the lowest error in all twelve, averaging 16.5% against 22.0% for Prophet, 27.5% for the same month last year and 13.3% for a perfect model.

The pooled model assumes products in a category share a season, and the generator builds them that way. Expect a smaller lead on real sales.

Full per-seed numbers, including the Tier 1 split and interval coverage, are in [docs/benchmark.md](docs/benchmark.md).

## Demand lab

The pipeline above treats sales as demand. They differ whenever a product sells out, and the monthly generator has no stockouts at all. `lab/` is a second simulator that does: 600 products, weekly orders that take time to arrive, and promotions aimed at slow weeks. Its models see only what a store would see.

I ran everything in two markets. In the first, demand works the way the models assume. In the second it doesn't: products peak up to eight weeks off their category's season and popularity wanders week to week. Figures below are averages over six seeds, given as first market / second market, with products sold out in about 20% of weeks.

| Question | Usual approach | This repo | Right answer |
|---|---|---|---|
| How much demand was there? | Trust sales: 12.4% / 14.3% too low | Within 0.1% / 0.7% | Known |
| What do 22 weeks of ordering cost? | LightGBM on raw sales: $555K / $787K | $528K / $723K | $472K / $470K |
| How much do promotions lift sales? | Compare weeks: 1.22x / 1.22x | 1.61x / 1.60x | 1.62x / 1.62x |

`structure.py` treats a sold-out week as "at least this many" and fills in the likely demand with expectation-maximisation. Feeding that to the forecaster cut ordering costs by 5% and 8% against the same model trained on raw sales. The original restocking rule cost $854K and $1,034K. The saving shrinks as holding stock gets more expensive, down to 1% in the first market when a leftover unit costs 4% of its price per week. The dollar figures depend on costs I chose, a 50% margin and 2% weekly holding cost.

Scored against sales, the way a real store would have to do it, the worse forecaster looks better. In the first market that is 35.8% error for the raw-sales model and 38.1% for the corrected one. Against true demand the order flips to 35.6% and 35.3%, a small gap in accuracy that hides a large one in bias: the raw-sales model runs 9.1% low.

Promotions go to slow weeks, so a simple comparison undersells them. Randomizing which weeks get a discount fixes that and still reads 1.44x, because a promotion that works empties the shelf.

`drift.py` breaks the market on purpose and times how long each monitor takes to notice. Adding up forecast errors that lean the same way (CUSUM) caught every planted break in 60 simulated markets each, in a median of 7 to 13 weeks. That is slow. A quicker alarm on single bad weeks caught only a third of the sudden 25% drops in one category.

Every table, including tests with other stock levels and holding costs, is in [docs/lab_results.md](docs/lab_results.md).

## Warehouse

`warehouse/` builds the same daily sales from a live feed. Shopify can send the same webhook twice and doesn't promise any order, so `events.py` simulates a feed that repeats 3% of events, delivers 2% up to five days late, sends some refunds before their order, and corrupts a few that are later resent.

`load.py` loads each day in one transaction and skips events it already has, so a crash leaves nothing half done and any day can be rerun. dbt then rebuilds only the order lines and sale dates that changed, including old dates touched by a late refund. `reconcile.py` compares every product and day with the simulator's own totals.

On 10 million order lines, a daily refresh took 14.6 seconds against 74.6 for a full rebuild on two cores, and both matched the true totals on all 1,780,966 product-days with no units out. About eight of the 14.6 seconds is dbt starting up.

`dags/orders_daily.py` runs the load and the dbt build nightly in Airflow 3. Airflow doesn't go back for nights it missed, so each run loads every closed day that isn't in yet. It fails if yesterday has no files, since that looks more like an outage than a day without sales. I checked skipped nights, a repeated night and a missing day with `airflow dags test`. It has not run on a deployed Airflow server.

## Scale

The backtest is 906 separate Prophet fits, which split cleanly. `scale/backtest.py` sends slices of products to Ray workers, retries a slice if its worker dies, and picks up from saved slices after a stop. Going from one worker to two cut it from 276 to 157 seconds. That is one machine with two cores; the same script takes `--address` to join a cluster, which I haven't tried.

The pooled model made the same forecasts more accurately in about 4 seconds on one machine. Spreading out the slow model was worth less than replacing it.

`scale/engines.py` cleans and totals order lines by product and month in three engines, on that same machine with 6 GB each:

| Order lines | pandas | DuckDB | Spark |
|---|---|---|---|
| 1 million | 3.9 s | 0.4 s | 40.8 s |
| 10 million | 32.8 s | 2.0 s | 48.7 s |
| 100 million | out of memory | 17.0 s | 204.1 s |

Spark's times include starting up, and one machine is not what it is for. The table says a store this size doesn't need it. Data that no longer fits on one machine would.

## Bugs the evaluation caught

Order timestamps were converted to UTC before taking the date. A 9pm Pacific order on September 30 became an October 1 order, which added a sliver of October to the end of the export. The models treated that sliver as the latest month of sales, a near-total collapse in demand. Dates are now taken as written in the store's time zone.

Every product's monthly series started at the beginning of the export, with zeros before launch. A product launched in 2024 looked flat and then took off, and Prophet extrapolated that growth forward. Starting each series at the first sale cut WAPE on seed 7 from 34.2% to 26.7%.

The Tier 3 fallback divided a category's total units by the number of months, which is the whole category's monthly volume. One new tee on seed 42 was forecast at 1,536 units for a quarter in which it sold 130. Dividing by product-months instead brought that seed from 48.5% to 26.6%.

## Limitations

Prophet's 80% intervals cover only about half of outcomes, because it estimates noise from the residuals of a short monthly series. The pooled model's conformal intervals cover 78% on average, but between 68% and 86% depending on the seed.

In the Prophet pipeline, products with six to seventeen months of history get no yearly seasonality. A cold-weather product launched in autumn sells less each month into spring, and the trend term extrapolates that seasonal decline as permanent. The pooled model avoids this by borrowing the category's seasonal shape.

The generator's demand is multiplicative trend times seasonality, which is close to how Prophet is configured here. The lab adds stockouts, promotions and viral spikes, but its models still know the general form demand takes. Even the second market is one I designed. Competitors, price changes and products that steal sales from each other are missing from both simulators.

Model settings were picked once by hand and never tuned. The size allocation step still runs on the Prophet forecasts.

Shopify also [doesn't guarantee](https://shopify.dev/docs/apps/webhooks/best-practices) that every webhook arrives. The simulated feed never loses one, so a real store would need a regular job that compares the warehouse with Shopify's own order list and fills the gaps.

Nothing here has run in production. It has no alerting, access control or secrets handling, the warehouse is a single DuckDB file with one writer, and nothing has been tested against a live Shopify store.

## Running it

Python 3.12 or later. The `.lock` files hold the exact versions the tests run on.

```bash
pip install -r requirements.lock
make            # generate data, run the pipeline, score it (about 30 seconds)
make benchmark  # six seeds, rewrites docs/benchmark.md and docs/benchmark.png
make lab        # every lab experiment, rewrites docs/lab_results.md (about 5 minutes)

pip install -r requirements-dev.lock   # adds dbt, Ray, Spark and the test tools
make warehouse  # simulate events, load them, build and test the dbt models, reconcile
make backtest   # twelve-month backtest on Ray, rewrites docs/backtest.json (about 8 minutes)
make engines    # pandas, DuckDB and Spark up to 100 million rows, needs Java (about 8 minutes)
make test lint
```

Or in a container: `docker build -t demand-forecasting . && docker run --rm demand-forecasting`.

To run on real exports, put `orders_export.csv` and `inventory_export.csv` from Shopify in `data/` and skip `make data`. `DEMAND_DATA_DIR` and `DEMAND_OUTPUT_DIR` point the pipeline at other folders. Category prefixes and size codes are set in `config.py`.
