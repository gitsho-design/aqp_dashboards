# Every setting used by the samples, the router, the experiments and the dashboards
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ZONE_CSV = DATA_DIR / "taxi_zone_lookup.csv"
DB_PATH = Path(os.environ.get("AQP_DB", DATA_DIR / "aqp.duckdb"))
RESULTS_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"

# Statistics
Z_95 = 1.96                  # 95% normal quantile
MIN_GROUP_ROWS = 30          # a group is trusted only with at least 30 sampled rows
DEFAULT_ERROR_LIMIT = 0.05   # 5% relative error limit

# Samples
# Sampling uses hash(trip_id, seed) so every machine builds the same samples
HASH_SCALE = 1_000_000
UNIFORM_SAMPLES = {
    # table name: (sampling rate, hash seed)
    "sample_1pct": (0.01, 101),
    "sample_5pct": (0.05, 105),
}
STRAT_TABLE = "sample_strat"
STRAT_COLUMNS = ("pu_borough", "payment_type")   # strata are borough x payment type
STRAT_BASE_RATE = 0.01      # big strata are sampled at 1%
STRAT_MIN_ROWS = 10_000     # every stratum keeps at least this many rows, small ones are kept whole
STRAT_SEED = 107

# Order in which the router tries the samples, cheapest first
SAMPLE_ORDER = ["sample_1pct", "sample_5pct", "sample_strat"]
SAMPLE_LABELS = {
    "sample_1pct": "1% uniform sample",
    "sample_5pct": "5% uniform sample",
    "sample_strat": "Stratified sample",
    "exact": "Exact (full table)",
}

# Data
DEFAULT_YEAR = 2025
PAYMENT_TYPES = {
    0: "Flex fare",
    1: "Credit card",
    2: "Cash",
    3: "No charge",
    4: "Dispute",
    5: "Unknown",
    6: "Voided trip",
}
MEASURES = ("fare_amount", "tip_amount", "total_amount", "trip_distance")
# Records beyond these limits are data entry errors and are removed when loading
MAX_TRIP_MILES = 200
MAX_AMOUNT = 1000
