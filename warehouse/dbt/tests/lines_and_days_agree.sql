-- The daily table is built incrementally from the line table; the two must never drift apart
select l.units as line_units, d.units as day_units
from (select sum(net_units) as units from {{ ref('fct_order_lines') }}) l,
     (select sum(units) as units from {{ ref('fct_product_day') }}) d
where l.units is distinct from d.units
