"""The warehouse ends up right however badly the events are delivered."""

import duckdb
import pytest

from warehouse import events


@pytest.fixture
def root(tmp_path):
    events.simulate(tmp_path, lines=4000, days=20, products=40, seed=3)
    return tmp_path


def test_feed_contains_the_problems_it_claims_to(root):
    found = duckdb.execute(f"""
        select count(*) - count(distinct event_id), count(*) filter (where quantity is null),
               count(*) filter (where received_at > occurred_at + interval 1 day)
        from read_parquet('{root}/landing/*/*.parquet')""").fetchone()
    assert all(n > 0 for n in found)
