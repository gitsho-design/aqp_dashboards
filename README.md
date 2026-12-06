# Approximate Query Processing for Live Dashboards

COSC 5606 · Group 9 · Shobi Navaranchan, Ajanthy Jayarajan, Pragati Shrestha · Supervisor: Md Al Maruf

A small layer on top of DuckDB that answers dashboard queries from samples with 95% error bounds,
and falls back to the exact table when a sample cannot be trusted. Data: NYC Yellow Taxi trips, 2025.

# What you need

* Python 3.10 or newer
* About 8 GB of RAM and 5 GB of free disk space
* The 12 monthly NYC Yellow Taxi files for 2025 (Parquet)

# Step by step

**1. Open a terminal in this folder**

Windows: open the aqp_dashboards folder, click the address bar, type cmd and press Enter.
Mac: right click the aqp_dashboards folder and choose New Terminal at Folder.

**2. Install the packages (one time only)**

```
pip install duckdb pandas numpy pyarrow streamlit altair matplotlib
```

On a Mac use pip3 instead of pip.

**3. Put the 2025 data in place**

Copy your 12 files into the folder data/raw inside this project. Keep the names the TLC website gives them:

```
data/raw/yellow_tripdata_2025-01.parquet
data/raw/yellow_tripdata_2025-02.parquet
and so on until
data/raw/yellow_tripdata_2025-12.parquet
```

The zone file data/taxi_zone_lookup.csv is already included.

**4. Build the database (about 1 to 3 minutes)**

```
python scripts/build_db.py
```

This loads and cleans the trips, then builds the 1%, 5% and stratified samples and the catalog.
It creates data/aqp.duckdb. You should see 45,866,853 trips.

**5. Run the experiments (about 4 to 10 minutes)**

```
python scripts/run_experiments.py
```

This runs RQ1, RQ2 and RQ3 on all 130 queries and writes the results into the results folder.

**6. Make the charts**

```
python scripts/make_charts.py
```

The charts go into results/charts.

**7. Open the dashboards**

```
streamlit run dashboard/app.py
```

Your browser opens http://localhost:8501. Press Ctrl+C in the terminal to stop it.

On a Mac use python3 instead of python in steps 4 to 7.

# Files

* aqp/config.py: all settings (sample rates, 30 row rule, 5% limit)
* aqp/loader.py: loads and cleans the 2025 files
* aqp/samples.py: builds the three samples and the catalog
* aqp/query.py: writes the exact SQL and the sample SQL with 95% bounds
* aqp/router.py: the six routing rules
* aqp/workload.py: the 20 query templates (130 queries)
* aqp/evaluate.py: compares an approximate answer with the exact one
* scripts/build_db.py: step 4
* scripts/run_experiments.py: step 5
* scripts/make_charts.py: step 6
* dashboard/app.py: step 7 (Exact, Approximate and Comparison pages)

Note: Results may vary when running against the latest dataset. 
