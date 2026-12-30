select
    line_id,
    order_id,
    -- "3PL-SKU00012-M" and "sku00012-m" are the same shirt as "SKU00012-M"
    regexp_replace(upper(sku), '^3PL-', '') as sku,
    regexp_replace(regexp_replace(upper(sku), '^3PL-', ''), '-(S|M|L|XL)$', '') as product,
    quantity,
    occurred_at as ordered_at,
    batch_id
from {{ source('raw', 'events') }}
where event_type = 'order_line'
