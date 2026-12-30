"""
Compare the finished warehouse with the simulator's answer key.

Every product-day has to match to the unit. Only this check may read the key.

Usage:
    python -m warehouse.reconcile
"""

import argparse
import sys
from pathlib import Path

import duckdb


def reconcile(root):
    """Return (product-days compared, product-days wrong, units out by)."""
    root = Path(root)
    with duckdb.connect(str(root / "warehouse.duckdb"), read_only=True) as con:
        return con.execute("""
            select count(*), count(*) filter (where coalesce(k.units, 0) <> coalesce(w.units, 0)),
                   coalesce(sum(abs(coalesce(k.units, 0) - coalesce(w.units, 0))), 0)::bigint
            from read_parquet(?) k full join marts.fct_product_day w using (product, sale_date)""",
            [str(root / "answer_key.parquet")]).fetchone()


def main():
    ap = argparse.ArgumentParser(description="Check the warehouse against the answer key.")
    ap.add_argument("--root", default="data/warehouse")
    compared, wrong, units = reconcile(ap.parse_args().root)
    print(f"{compared:,} product-days compared, {wrong:,} wrong, {units:,} units out")
    if wrong or not compared:
        sys.exit(1)


if __name__ == "__main__":
    main()
