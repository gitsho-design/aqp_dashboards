# Loads the NYC TLC Yellow Taxi files into DuckDB
# Creates three tables
#   trips          one row per trip, cleaned, with time columns added
#   zones          taxi zone lookup (zone id, borough, zone name)
#   payment_types  payment code and its label
from __future__ import annotations

import glob
import time
from pathlib import Path

import duckdb

from . import config


def _source_files(raw_dir: Path, year: int) -> list[str]:
    files = sorted(glob.glob(str(raw_dir / f"yellow_tripdata_{year}-*.parquet")))
    if not files:
        raise FileNotFoundError(
            f"No yellow_tripdata_{year}-MM.parquet files in {raw_dir}. "
            f"Copy the 12 monthly files of {year} into that folder."
        )
    return files


def load(con: duckdb.DuckDBPyConnection, year: int, raw_dir: Path = config.RAW_DIR,
         zone_csv: Path = config.ZONE_CSV, verbose: bool = True) -> dict:
    files = _source_files(raw_dir, year)
    t0 = time.time()
    file_list = "[" + ",".join(f"'{f}'" for f in files) + "]"
    reader = f"read_parquet({file_list}, filename=true, union_by_name=true)"

    # Zones and payment types
    con.execute(f"""
        CREATE OR REPLACE TABLE zones AS
        SELECT CAST(LocationID AS SMALLINT) AS zone_id,
               Borough AS borough, Zone AS zone_name, service_zone
        FROM read_csv('{zone_csv}', header=true)
    """)
    con.execute("CREATE OR REPLACE TABLE payment_types (payment_type TINYINT, label VARCHAR)")
    con.executemany("INSERT INTO payment_types VALUES (?, ?)", list(config.PAYMENT_TYPES.items()))

    # Raw row count, used in the cleaning report
    raw_rows = con.execute(f"SELECT count(*) FROM {reader}").fetchone()[0]

    # Trips
    # Cleaning rules
    #   the pickup date must fall in the month of its file
    #   negative fares are removed
    #   impossible records are removed (trips over 200 miles, amounts over $1,000)
    # A missing payment code becomes 5 (Unknown)
    con.execute(f"""
        CREATE OR REPLACE TABLE trips AS
        WITH src AS (
            SELECT *,
                   CAST(regexp_extract(filename, 'yellow_tripdata_(\\d{{4}})-(\\d{{2}})', 1) AS INT) AS f_year,
                   CAST(regexp_extract(filename, 'yellow_tripdata_(\\d{{4}})-(\\d{{2}})', 2) AS INT) AS f_month
            FROM {reader}
        )
        SELECT
            row_number() OVER (ORDER BY tpep_pickup_datetime)       AS trip_id,
            CAST(tpep_pickup_datetime AS TIMESTAMP)                  AS pickup_ts,
            CAST(tpep_pickup_datetime AS DATE)                       AS pickup_date,
            CAST(month(tpep_pickup_datetime) AS TINYINT)             AS month,
            CAST(isodow(tpep_pickup_datetime) AS TINYINT)            AS dow,
            CAST(hour(tpep_pickup_datetime) AS TINYINT)              AS hour,
            CAST(PULocationID AS SMALLINT)                           AS pu_location_id,
            CAST(DOLocationID AS SMALLINT)                           AS do_location_id,
            COALESCE(zp.borough, 'Unknown')                          AS pu_borough,
            COALESCE(zd.borough, 'Unknown')                          AS do_borough,
            CAST(COALESCE(payment_type, 5) AS TINYINT)               AS payment_type,
            CAST(trip_distance AS DOUBLE)                            AS trip_distance,
            CAST(fare_amount  AS DOUBLE)                             AS fare_amount,
            CAST(tip_amount   AS DOUBLE)                             AS tip_amount,
            CAST(total_amount AS DOUBLE)                             AS total_amount
        FROM src
        LEFT JOIN zones zp ON zp.zone_id = CAST(src.PULocationID AS SMALLINT)
        LEFT JOIN zones zd ON zd.zone_id = CAST(src.DOLocationID AS SMALLINT)
        WHERE year(tpep_pickup_datetime) = f_year
          AND month(tpep_pickup_datetime) = f_month
          AND fare_amount >= 0
          AND total_amount IS NOT NULL
          AND PULocationID IS NOT NULL
          AND trip_distance BETWEEN 0 AND {config.MAX_TRIP_MILES}
          AND fare_amount  <= {config.MAX_AMOUNT}
          AND total_amount BETWEEN 0 AND {config.MAX_AMOUNT}
    """)
    clean_rows = con.execute("SELECT count(*) FROM trips").fetchone()[0]
    if clean_rows == 0:
        raise SystemExit("No trips left after cleaning. Check that the files are "
                         f"yellow_tripdata_{year}-MM.parquet")
    info = {
        "year": year, "files": len(files),
        "raw_rows": int(raw_rows), "clean_rows": int(clean_rows),
        "removed_rows": int(raw_rows - clean_rows),
        "load_seconds": round(time.time() - t0, 1),
    }
    con.execute("CREATE OR REPLACE TABLE meta (key VARCHAR, value VARCHAR)")
    con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in info.items()])
    if verbose:
        print(f"Loaded {clean_rows:,} trips from {len(files)} files "
              f"({raw_rows - clean_rows:,} removed by cleaning) in {info['load_seconds']}s")
    return info
