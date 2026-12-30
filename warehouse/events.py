"""
Simulate the order events a store's webhooks would deliver.

Shopify can send a webhook twice and doesn't promise any order, so the feed has
redelivered events, orders that turn up days late, refunds that arrive before
the order they refund, and corrupted copies that are later resent whole.
event_id plays the part of the X-Shopify-Webhook-Id header. Shopify can also
fail to deliver an event at all, and this feed never does that.

Events land in one folder per day received. The right answer, units per product
per day net of refunds, is written to a separate file that the loader and the
dbt models never read.

Usage:
    python -m warehouse.events --lines 200000 --days 90
"""

import argparse
import shutil
from pathlib import Path

import duckdb

START = "2025-01-01"

LINES = """
create temp table lines as
with draws as (
    -- hash() of the line number stands in for a random draw, so any run can be repeated exactly
    select i as line_id,
           (hash(i, {seed}, 'day') % 1000000) / 1e6 as u_day,
           (hash(i, {seed}, 'sku') % 1000000) / 1e6 as u_sku,
           (hash(i, {seed}, 'refund') % 1000000) / 1e6 as u_refund,
           (hash(i, {seed}, 'lag') % 1000000) / 1e6 as u_lag,
           (hash(i, {seed}, 'size') % 4)::int as size_no,
           (hash(i, {seed}, 'units') % 20)::int as units_no,
           (hash(i, {seed}, 'prefix') % 10)::int as prefix_no
    from range({lines}) t(i)
)
select 'L' || line_id as line_id,
       'O' || (line_id // 2) as order_id,
       'SKU' || lpad(floor(u_sku * u_sku * {products})::int::varchar, 5, '0') as product,
       product || '-' || ['S', 'M', 'L', 'XL'][size_no + 1] as clean_sku,
       case when prefix_no < 3 then '3PL-' || clean_sku
            when prefix_no = 3 then lower(clean_sku) else clean_sku end as sku,
       case when units_no = 0 then 3 when units_no < 3 then 2 else 1 end as quantity,
       timestamp '{start}' + to_microseconds((u_day * {days} * 86400e6)::bigint) as ordered_at,
       case when u_refund < 0.05 then 1 + (u_refund * 1e6)::int % quantity end as refunded_units,
       ordered_at + to_microseconds((-ln(1 - u_lag * 0.999) * 8 * 86400e6)::bigint) as refunded_at
from draws
"""

EVENTS = """
create temp table events as
with first_copy as (
    select 'order-' || line_id as event_id, 'order_line' as event_type, line_id, order_id, sku, quantity,
           ordered_at as occurred_at from lines
    union all
    select 'refund-' || line_id, 'refund', line_id, order_id, sku, refunded_units, refunded_at
    from lines where refunded_units is not null
), sent as (
    select *, (hash(event_id, {seed}, 'late') % 1000000) / 1e6 as u_late,
              (hash(event_id, {seed}, 'delay') % 1000000) / 1e6 as u_delay,
              (hash(event_id, {seed}, 'again') % 1000000) / 1e6 as u_again,
              (hash(event_id, {seed}, 'broken') % 1000000) / 1e6 as u_broken
    from first_copy
), received as (
    -- most events arrive within minutes, 2% are up to five days late
    select *, occurred_at + case when u_late < 0.02 then to_microseconds((u_delay * 5 * 86400e6)::bigint)
                                 else to_microseconds((u_delay * 600e6)::bigint) end as received_at
    from sent
)
select event_id, event_type, line_id, order_id, sku, quantity::int as quantity, occurred_at, received_at
from received where u_broken >= 0.001
union all by name
-- corrupted copy first, whole copy the next day
select event_id, event_type, line_id, order_id, sku, null::int as quantity, occurred_at, received_at
from received where u_broken < 0.001
union all by name
select event_id, event_type, line_id, order_id, sku, quantity::int as quantity, occurred_at,
       received_at + interval 1 day as received_at
from received where u_broken < 0.001
union all by name
-- 3% are delivered again, up to two days later
select event_id, event_type, line_id, order_id, sku, quantity::int as quantity, occurred_at,
       received_at + to_microseconds(((1 + u_delay) * 86400e6)::bigint) as received_at
from received where u_again < 0.03
"""


def simulate(out, lines=200_000, days=90, products=500, seed=0, memory="4GB"):
    """Write out/landing/received_date=.../*.parquet and out/answer_key.parquet."""
    out = Path(out)
    shutil.rmtree(out / "landing", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"memory_limit": memory, "temp_directory": str(out / "tmp")})
    settings = {"lines": int(lines), "days": int(days), "products": int(products), "seed": int(seed), "start": START}
    con.execute(LINES.format(**settings))
    con.execute(EVENTS.format(**settings))
    con.execute(f"""
        copy (select *, received_at::date as received_date from events
              order by received_date, hash(event_id, received_at))
        to '{out / 'landing'}' (format parquet, partition_by (received_date))""")
    con.execute(f"""
        copy (select product, ordered_at::date as sale_date,
                     sum(quantity - coalesce(refunded_units, 0))::bigint as units
              from lines group by all) to '{out / 'answer_key.parquet'}' (format parquet)""")
    total = con.execute("select count(*) from events").fetchone()[0]
    con.close()
    return total


def main():
    ap = argparse.ArgumentParser(description="Simulate order webhooks.")
    ap.add_argument("--out", default="data/warehouse")
    ap.add_argument("--lines", type=int, default=200_000)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--products", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    n = simulate(args.out, args.lines, args.days, args.products, args.seed)
    print(f"{n:,} events for {args.lines:,} order lines written to {args.out}")


if __name__ == "__main__":
    main()
