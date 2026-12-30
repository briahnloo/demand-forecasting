select * from {{ ref('fct_order_lines') }} where net_units < 0 or refunded_units < 0
