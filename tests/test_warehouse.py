"""The warehouse ends up right however badly the events are delivered."""

import duckdb
import pytest

from warehouse import events, load


@pytest.fixture
def root(tmp_path):
    events.simulate(tmp_path, lines=4000, days=20, products=40, seed=3)
    return tmp_path


def raw_events(root):
    with duckdb.connect(str(root / "warehouse.duckdb"), read_only=True) as con:
        return con.execute("select count(*), count(distinct event_id) from raw.events").fetchone()


def dates(root):
    return [f.name.split("=")[1] for f in (root / "landing").glob("*")]


def test_feed_contains_the_problems_it_claims_to(root):
    found = duckdb.execute(f"""
        select count(*) - count(distinct event_id), count(*) filter (where quantity is null),
               count(*) filter (where received_at > occurred_at + interval 1 day)
        from read_parquet('{root}/landing/*/*.parquet')""").fetchone()
    assert all(n > 0 for n in found)


def test_loading_twice_changes_nothing(root):
    load.load(root)
    before = raw_events(root)
    assert load.load(root) == []
    assert raw_events(root) == before and before[0] == before[1]


def test_a_crash_leaves_no_partial_day(root, monkeypatch):
    day = sorted(dates(root))[0]
    monkeypatch.setattr(load, "REASON", load.REASON.replace("end", "when quantity = 1 then error('power cut') end"))
    with pytest.raises(duckdb.Error, match="power cut"):
        load.load(root, date=day)
    assert raw_events(root) == (0, 0)
    monkeypatch.undo()
    assert load.load(root, date=day)[0]["loaded"] > 0


def test_a_day_that_was_resent_is_loaded_again(root):
    day = sorted(dates(root))[5]
    folder = root / "landing" / f"received_date={day}"
    whole = next(folder.glob("*.parquet"))
    kept = root / "whole.parquet"
    whole.rename(kept)
    duckdb.execute(f"copy (select * from '{kept}' limit 10) to '{whole}' (format parquet)")
    assert load.load(root, date=day)[0]["landed"] == 10
    whole.unlink()
    kept.rename(whole)
    assert load.load(root, date=day)[0]["loaded"] > 0
