select sale_date, product from {{ ref('fct_product_day') }} group by all having count(*) > 1
