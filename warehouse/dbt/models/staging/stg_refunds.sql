select line_id, quantity as refunded_units, occurred_at as refunded_at, batch_id
from {{ source('raw', 'events') }}
where event_type = 'refund'
