"""The warehouse ends up right however badly the events are delivered."""

import random

import duckdb
import pytest

from warehouse import benchmark, events, load, reconcile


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


def test_a_resent_day_does_not_list_its_rejects_twice(root):
    def rejects():
        with duckdb.connect(str(root / "warehouse.duckdb"), read_only=True) as con:
            return con.execute("select count(*), count(distinct event_id) from raw.rejected").fetchone()
    load.load(root)
    before = rejects()
    for folder in (root / "landing").glob("*"):
        whole = next(folder.glob("*.parquet"))
        whole.rename(folder / "resent.parquet")       # same events under a new file name
    assert len(load.load(root)) == len(dates(root))
    assert rejects() == before and before[0] == before[1] > 0


def test_a_nightly_run_picks_up_nights_that_were_missed(root):
    days = sorted(dates(root))
    load.load(root, until=days[2])
    assert [d["date"] for d in load.load(root, until=days[6])] == days[3:7]


def test_a_day_with_no_files_fails_after_loading_the_rest(root, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["load", "--root", str(root), "--until", "2031-01-01"])
    with pytest.raises(SystemExit, match="Nothing landed for 2031-01-01"):
        load.main()
    assert f"{len(dates(root))} days loaded" in capsys.readouterr().out


def test_totals_match_with_days_loaded_in_random_order(root):
    order = dates(root)
    random.Random(1).shuffle(order)
    for i, day in enumerate(order):
        load.load(root, date=day)
        if i in (5, 15, len(order) - 1):       # incremental builds along the way
            benchmark.dbt_build(root)
    compared, wrong, units = reconcile.reconcile(root)
    assert compared > 300 and wrong == 0 and units == 0


def test_reconcile_notices_a_single_missing_unit(root):
    load.load(root)
    benchmark.dbt_build(root)
    with duckdb.connect(str(root / "warehouse.duckdb")) as con:
        con.execute("""update marts.fct_product_day set units = units - 1
                       where (sale_date, product) = (select min((sale_date, product)) from marts.fct_product_day)""")
    assert reconcile.reconcile(root)[1:] == (1, 1)
