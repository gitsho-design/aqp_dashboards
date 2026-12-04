# Offline phase: builds the three samples and the catalog once
#
# Samples (every sampled row stores its inclusion probability pi and its weight w = 1/pi)
#   sample_1pct   Bernoulli 1% sample of trips
#   sample_5pct   Bernoulli 5% sample of trips
#   sample_strat  stratified by pickup borough x payment type
#                 each stratum is sampled at min(1, max(1%, 10,000 / N))
#                 big strata get 1%, medium strata keep about 10,000 rows, small strata are kept whole
#
# Catalog (exact statistics per cell, read by the router before it runs a query)
#   catalog_day   cells of (pickup_date, month, dow, pu_borough, payment_type)
#   catalog_hour  cells of (month, hour, pu_borough, payment_type)
#   catalog_zone  cells of (month, pu_location_id, pu_borough, payment_type)
# Each cell stores N and, for every measure, sum(m) and sum(m * m)
from __future__ import annotations

import time

import duckdb

from . import config


def _stats_cols(prefix: str = "") -> str:
    parts = []
    for m in config.MEASURES:
        parts.append(f"sum({prefix}{m}) AS s_{m}")
        parts.append(f"sum({prefix}{m} * {prefix}{m}) AS q_{m}")
    return ",\n               ".join(parts)


def build_uniform(con: duckdb.DuckDBPyConnection, table: str, rate: float, seed: int) -> int:
    thr = int(round(rate * config.HASH_SCALE))
    pi = thr / config.HASH_SCALE
    con.execute(f"""
        CREATE OR REPLACE TABLE {table} AS
        SELECT *, {pi}::DOUBLE AS pi, {1.0 / pi}::DOUBLE AS w
        FROM trips
        WHERE hash(trip_id, {seed}) % {config.HASH_SCALE} < {thr}
        ORDER BY pickup_ts
    """)
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def build_stratified(con: duckdb.DuckDBPyConnection) -> int:
    a, b = config.STRAT_COLUMNS
    con.execute(f"""
        CREATE OR REPLACE TABLE strata_rates AS
        SELECT {a}, {b}, count(*) AS N,
               least({config.HASH_SCALE},
                     greatest(ceil({config.STRAT_BASE_RATE} * {config.HASH_SCALE}.0),
                              ceil({config.STRAT_MIN_ROWS}.0 * {config.HASH_SCALE}.0 / count(*))))::BIGINT AS thr
        FROM trips GROUP BY {a}, {b}
    """)
    con.execute("ALTER TABLE strata_rates ADD COLUMN pi DOUBLE")
    con.execute(f"UPDATE strata_rates SET pi = thr / {config.HASH_SCALE}.0")
    con.execute(f"""
        CREATE OR REPLACE TABLE {config.STRAT_TABLE} AS
        SELECT t.*, r.pi AS pi, 1.0 / r.pi AS w
        FROM trips t JOIN strata_rates r USING ({a}, {b})
        WHERE hash(t.trip_id, {config.STRAT_SEED}) % {config.HASH_SCALE} < r.thr
        ORDER BY pickup_ts
    """)
    return con.execute(f"SELECT count(*) FROM {config.STRAT_TABLE}").fetchone()[0]


# Each cube keeps the strata columns so the stratified sample's pi can be applied per cell
CATALOG_DIMS = {
    "catalog_day":  ["pickup_date", "month", "dow", "pu_borough", "payment_type"],
    "catalog_hour": ["month", "hour", "pu_borough", "payment_type"],
    "catalog_zone": ["month", "pu_location_id", "pu_borough", "payment_type"],
}


def build_catalog(con: duckdb.DuckDBPyConnection) -> None:
    # Each cell also stores k_strat = (1 - pi) / pi of its stratum, so prediction needs no join
    a, b = config.STRAT_COLUMNS
    for name, dims in CATALOG_DIMS.items():
        con.execute(f"""
            CREATE OR REPLACE TABLE {name} AS
            WITH cells AS (
                SELECT {', '.join(dims)}, count(*) AS N,
                       {_stats_cols()}
                FROM trips
                GROUP BY ALL
            )
            SELECT cells.*, r.pi AS pi_strat, (1 - r.pi) / r.pi AS k_strat
            FROM cells JOIN strata_rates r USING ({a}, {b})
            ORDER BY {', '.join(dims)}
        """)


def build_all(con: duckdb.DuckDBPyConnection, verbose: bool = True) -> dict:
    t0 = time.time()
    sizes = {}
    for table, (rate, seed) in config.UNIFORM_SAMPLES.items():
        sizes[table] = build_uniform(con, table, rate, seed)
    sizes[config.STRAT_TABLE] = build_stratified(con)
    build_catalog(con)
    for name in CATALOG_DIMS:
        sizes[name] = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
    total = con.execute("SELECT count(*) FROM trips").fetchone()[0]
    con.execute("CREATE OR REPLACE TABLE sample_info (name VARCHAR, rows BIGINT, fraction DOUBLE)")
    con.executemany("INSERT INTO sample_info VALUES (?, ?, ?)",
                    [(k, int(v), v / total) for k, v in sizes.items()])
    if verbose:
        for k, v in sizes.items():
            print(f"  {k:<14} {v:>12,} rows ({v / total:.2%} of trips)")
        print(f"Samples and catalog built in {time.time() - t0:.1f}s")
    return sizes
