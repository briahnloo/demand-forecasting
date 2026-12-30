"""
Load landed event files into the warehouse exactly once.

Each load is one transaction together with its entries in the load log, so a
crash leaves all of it or none of it. Loading a day again changes nothing:
events already present are skipped by id. A folder whose files changed since it
was loaded is picked up again. Backfills go a month at a time, because checking
ids against the full history once per day gets slower with every day loaded.

Usage:
    python -m warehouse.load                       # everything new
    python -m warehouse.load --until 2025-02-01    # everything new up to a day, for the nightly run
    python -m warehouse.load --date 2025-02-01     # one day only
"""

import argparse
import hashlib
from pathlib import Path

import duckdb

CHUNK_DAYS = 30

SETUP = """
create schema if not exists raw;
create table if not exists raw.events (
    event_id varchar, event_type varchar, line_id varchar, order_id varchar, sku varchar,
    quantity integer, occurred_at timestamp, received_at timestamp, batch_id integer);
create table if not exists raw.rejected (
    event_id varchar, event_type varchar, line_id varchar, sku varchar, quantity integer,
    received_at timestamp, reason varchar, batch_id integer);
create table if not exists raw.load_log (
    batch_id integer, received_date date, fingerprint varchar, landed bigint, loaded bigint,
    repeats bigint, rejected bigint, loaded_at timestamp default current_timestamp);
"""

REASON = """
case when event_id is null or line_id is null then 'missing id'
     when event_type not in ('order_line', 'refund') or event_type is null then 'unknown event type'
     when quantity is null or quantity <= 0 then 'bad quantity'
     when sku is null or occurred_at is null then 'missing field' end
"""


def fingerprint(folder):
    """Changes when any file in the folder does."""
    digest = hashlib.sha256()
    for f in sorted(folder.glob("*.parquet")):
        digest.update(f.name.encode())
        with f.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()


def pending(con, folders):
    """Folders not yet loaded, or changed since they were, with their fingerprints."""
    seen = set(con.execute("select received_date::varchar, fingerprint from raw.load_log").fetchall())
    marked = [(f.name.split("=")[1], fingerprint(f), f) for f in folders]
    return [m for m in marked if (m[0], m[1]) not in seen]


def load_days(con, days):
    """Load several received dates in one transaction. Returns one log entry per date."""
    con.execute("begin")
    try:
        batch = con.execute("select coalesce(max(batch_id), 0) + 1 from raw.load_log").fetchone()[0]
        con.execute(f"""create or replace temp table landed as
                        select *, {REASON} as reason
                        from read_parquet(?, hive_partitioning = true, hive_types = {{'received_date': date}})""",
                    [[str(folder / "*.parquet") for _, _, folder in days]])
        # A resent day replaces its earlier rejects instead of listing them twice
        con.execute("delete from raw.rejected where received_at::date::varchar in (select unnest(?))",
                    [[day for day, _, _ in days]])
        con.execute("""insert into raw.rejected
                       select event_id, event_type, line_id, sku, quantity, received_at, reason, ?
                       from landed where reason is not null""", [batch])
        con.execute("""create or replace temp table fresh as
                       select l.* from landed l
                       where reason is null and not exists (from raw.events e where e.event_id = l.event_id)
                       qualify row_number() over (partition by event_id order by received_at) = 1""")
        con.execute("""insert into raw.events
                       select event_id, event_type, line_id, order_id, sku, quantity, occurred_at, received_at, ?
                       from fresh""", [batch])
        counts = {d: (n, bad) for d, n, bad in con.execute(
            "select received_date::varchar, count(*), count(reason) from landed group by 1").fetchall()}
        loaded = dict(con.execute("select received_date::varchar, count(*) from fresh group by 1").fetchall())
        entries = []
        for day, mark, _ in days:
            landed, rejected = counts.get(day, (0, 0))
            new = loaded.get(day, 0)
            con.execute("insert into raw.load_log values (?, ?, ?, ?, ?, ?, ?, current_timestamp)",
                        [batch, day, mark, landed, new, landed - rejected - new, rejected])
            entries.append({"date": day, "landed": landed, "loaded": new,
                            "repeats": landed - rejected - new, "rejected": rejected})
        con.execute("commit")
    except BaseException:
        con.execute("rollback")
        raise
    return entries


def load(root, date=None, until=None):
    root = Path(root)
    folders = sorted((root / "landing").glob("received_date=*"))
    if date:
        folders = [f for f in folders if f.name.endswith(date)]
        if not folders:
            raise SystemExit(f"Nothing landed for {date}")
    if until:
        folders = [f for f in folders if f.name.split("=")[1] <= until]
    with duckdb.connect(str(root / "warehouse.duckdb")) as con:
        con.execute(SETUP)
        todo = pending(con, folders)
        return [entry for i in range(0, len(todo), CHUNK_DAYS) for entry in load_days(con, todo[i:i + CHUNK_DAYS])]


def main():
    ap = argparse.ArgumentParser(description="Load landed order events.")
    ap.add_argument("--root", default="data/warehouse")
    ap.add_argument("--date", help="load a single received date, YYYY-MM-DD")
    ap.add_argument("--until", help="load every new date up to and including this one")
    args = ap.parse_args()
    done = load(args.root, args.date, args.until)
    totals = {k: sum(d[k] for d in done) for k in ("landed", "loaded", "repeats", "rejected")}
    print(f"{len(done)} days loaded: " + ", ".join(f"{v:,} {k}" for k, v in totals.items()))
    # Older days are loaded either way, but a day with no files at all is more likely an outage than no sales
    if args.until and not (Path(args.root) / "landing" / f"received_date={args.until}").exists():
        raise SystemExit(f"Nothing landed for {args.until}")


if __name__ == "__main__":
    main()
