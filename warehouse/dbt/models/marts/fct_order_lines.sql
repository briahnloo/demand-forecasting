{{ config(unique_key='line_id', incremental_strategy='delete+insert') }}

-- One row per order line with its refund, if any. A line is rebuilt when either
-- its order or its refund arrived since the last run, in whichever order they came.
with changed as (
    select distinct line_id
    from {{ source('raw', 'events') }}
    {% if is_incremental() %}
    where batch_id > (select coalesce(max(last_batch), 0) from {{ this }})
    {% endif %}
)

select
    o.line_id,
    o.order_id,
    o.sku,
    o.product,
    o.ordered_at,
    o.ordered_at::date as sale_date,
    o.quantity,
    coalesce(r.refunded_units, 0) as refunded_units,
    o.quantity - coalesce(r.refunded_units, 0) as net_units,
    greatest(o.batch_id, coalesce(r.batch_id, 0)) as last_batch
from {{ ref('stg_order_lines') }} o
join changed using (line_id)
left join {{ ref('stg_refunds') }} r using (line_id)
