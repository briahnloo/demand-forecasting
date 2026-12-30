{{ config(unique_key='sale_date', incremental_strategy='delete+insert') }}

-- Net units per product per day of sale. A late order or refund changes an old
-- day, so every day with a changed line is rebuilt whole.
select
    sale_date,
    product,
    sum(net_units)::bigint as units,
    count(*) as order_lines,
    sum(refunded_units)::bigint as refunded_units,
    max(last_batch) as last_batch
from {{ ref('fct_order_lines') }}
{% if is_incremental() %}
where sale_date in (
    select sale_date from {{ ref('fct_order_lines') }}
    where last_batch > (select coalesce(max(last_batch), 0) from {{ this }})
)
{% endif %}
group by all
