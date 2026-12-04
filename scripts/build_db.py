# Step 1: loads the 2025 trips into DuckDB, then builds the samples and the catalog
# Run: python scripts/build_db.py
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb

from aqp import config, loader, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=config.DEFAULT_YEAR)
    ap.add_argument("--db", default=str(config.DB_PATH))
    ap.add_argument("--threads", type=int, default=0, help="DuckDB threads, 0 means all cores")
    ap.add_argument("--memory", default="", help="DuckDB memory limit, for example 4GB on an 8 GB laptop")
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect(args.db)
    if args.threads:
        con.execute(f"SET threads = {args.threads}")
    if args.memory:
        con.execute(f"SET memory_limit = '{args.memory}'")
    con.execute(f"SET temp_directory = '{Path(args.db).parent / 'duckdb_tmp'}'")
    loader.load(con, args.year)
    samples.build_all(con)
    con.execute("CHECKPOINT")
    con.close()
    print(f"Database ready at {args.db} ({Path(args.db).stat().st_size / 1e9:.2f} GB) "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
