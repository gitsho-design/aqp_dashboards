# Step 2: runs the experiments (RQ1, RQ2, RQ3) and writes the results to results/
# Run: python scripts/run_experiments.py
# Quick test: python scripts/run_experiments.py --quick   (3 months, 20 coverage runs)
#
# RQ1  speed vs accuracy   every aggregate query on the 1%, 5% and stratified samples vs exact
# RQ2  honest error bounds  coverage of 95% intervals over 100 fresh 1% samples, by group size
# RQ3  safe routing         router vs always exact vs always 1% sample over the whole workload
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import numpy as np
import pandas as pd

from aqp import config
from aqp.query import Agg, Filter, QuerySpec
from aqp.evaluate import APPROX_FUNCS, compare
from aqp.router import Router
from aqp.workload import TEMPLATES, workload

SAMPLES = config.SAMPLE_ORDER
MONTHLY = {t.tid for t in TEMPLATES if t.monthly}


def timed(fn, reps: int):
    # One warm up run first (data in memory, like a live dashboard), then the median of reps runs
    fn()
    ts, out = [], None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t) * 1000)
    return out, statistics.median(ts)


def strip(spec: QuerySpec) -> QuerySpec:
    # Copy without ORDER BY and LIMIT, so every group is compared
    s = copy.deepcopy(spec)
    s.order_by, s.limit = None, None
    return s


# RQ1
def rq1(con, router, specs, reps, limit):
    qrows, grows = [], []
    for spec in specs:
        if not spec.is_aggregate() or any(a.func.upper() not in APPROX_FUNCS for a in spec.aggs):
            continue
        s = strip(spec)
        exact, ex_ms = timed(lambda: router.run_exact(s)[0], reps)
        for samp in SAMPLES:
            est, ms = timed(lambda: router.run_sample(s, samp)[0], reps)
            c = compare(s, exact, est, limit)
            c.insert(0, "sample", samp)
            c.insert(0, "category", spec.category)
            c.insert(0, "template", spec.template)
            c.insert(0, "query", spec.name)
            grows.append(c)
            finite = c["rel_error"].astype(float).replace(np.inf, np.nan)
            qrows.append({"query": spec.name, "template": spec.template, "category": spec.category,
                          "title": spec.title, "sample": samp, "full_year": spec.template not in MONTHLY,
                          "exact_ms": ex_ms, "sample_ms": ms, "speedup": ex_ms / ms, "groups": len(exact),
                          "groups_missing": int(c["missing"].sum() / max(1, len(s.aggs))),
                          "median_rel_error": float(finite.median()), "max_rel_error": float(finite.max()),
                          "share_over_limit": float(c["over_limit"].mean())})
        print(f"  RQ1 {spec.name:<10} exact {ex_ms:6.1f} ms")
    return pd.DataFrame(qrows), pd.concat(grows, ignore_index=True)


# RQ2
COVERAGE_QUERIES = [
    QuerySpec("by_zone", "Yearly COUNT, SUM, AVG by pickup zone", group_by=["pu_location_id"],
              aggs=[Agg("COUNT", None, "trips"), Agg("SUM", "total_amount", "revenue"),
                    Agg("AVG", "total_amount", "avg_total")]),
    QuerySpec("by_month_borough_payment", "COUNT, SUM, AVG by month x borough x payment",
              group_by=["month", "pu_borough", "payment_type"],
              aggs=[Agg("COUNT", None, "trips"), Agg("SUM", "total_amount", "revenue"),
                    Agg("AVG", "tip_amount", "avg_tip")]),
]


def rq2(con, router, runs, limit):
    thr = int(0.01 * config.HASH_SCALE)
    out = []
    for spec in COVERAGE_QUERIES:
        exact = router.run_exact(spec)[0]
        for r in range(runs):
            seed = 10_000 + r
            table = (f"(SELECT *, 100.0 AS w FROM trips "
                     f"WHERE hash(trip_id, {seed}) % {config.HASH_SCALE} < {thr}) AS fresh")
            est = con.execute(spec.approx_sql(table)).df()
            c = compare(spec, exact, est, limit)
            c["run"] = r
            c["query"] = spec.name
            out.append(c)
        print(f"  RQ2 {spec.name}: {runs} fresh 1% samples done")
    df = pd.concat(out, ignore_index=True)
    df["expected_n"] = df["N"] * 0.01
    bins = [-0.1, 5, 30, 100, 1000, np.inf]
    labels = ["<5", "5 to 29", "30 to 99", "100 to 999", "1000+"]
    df["expected_bucket"] = pd.cut(df["expected_n"], bins=bins, labels=labels, right=False)
    df["observed_bucket"] = pd.cut(df["n_sample"], bins=[-1, 0.5, 5, 30, 100, 1000, np.inf],
                                   labels=["0 (missing)", "1 to 4", "5 to 29", "30 to 99", "100 to 999", "1000+"],
                                   right=False)
    return df


# RQ3
def rq3(con, specs, reps, limit):
    router = Router(con, error_limit=limit)
    warm = Router(con, error_limit=limit, cache_predictions=True)
    rows, grows, logs = [], [], []
    for spec in specs:
        s_eval = strip(spec)
        exact, ex_ms = timed(lambda: router.run_exact(spec)[0], reps)
        exact_full = router.run_exact(s_eval)[0] if spec.is_aggregate() else exact
        # Cold: prediction on every run
        res, r_ms = timed(lambda: router.run(spec), reps)
        # Warm: prediction reused (dashboard refresh)
        warm.run(spec)
        _, w_ms = timed(lambda: warm.run(spec), reps)
        logs.append(res.log_record())

        # Always 1% baseline: the same query on the 1% sample
        approx_ok = spec.is_aggregate() and all(a.func.upper() in APPROX_FUNCS for a in spec.aggs)
        if approx_ok:
            b, b_ms = timed(lambda: router.run_sample(s_eval, "sample_1pct")[0], reps)
            cb = compare(s_eval, exact_full, b, limit)
            base_bad, base_groups = int(cb["over_limit"].sum()), len(cb)
            base_wrong = base_bad > 0
            if res.approximate:
                rres = router.run_sample(s_eval, res.route)[0]
                cr = compare(s_eval, exact_full, rres, limit)
            else:
                cr = compare(s_eval, exact_full, router.run_exact(s_eval)[0], limit)
            rt_bad = int(cr["over_limit"].sum())
            rt_bound_viol = int((cr["rel_bound"] > limit + 1e-12).sum())
            cr["system"], cr["approximate"], cr["route"] = "router", res.approximate, res.route
            cb["system"], cb["approximate"], cb["route"] = "always_1pct", True, "sample_1pct"
            for c in (cr, cb):
                c["query"], c["template"], c["category"] = spec.name, spec.template, spec.category
                grows.append(c)
        else:
            # MIN, MAX, DISTINCT, MEDIAN or raw rows run directly on the 1% sample
            sql = spec.exact_sql("sample_1pct")
            b, b_ms = timed(lambda: con.execute(sql).df(), reps)
            ex_cmp = con.execute(spec.exact_sql("trips")).df()
            cols = [c for c in ex_cmp.columns if c != "_n"]
            same = (len(b) == len(ex_cmp) and
                    np.allclose(b[cols].select_dtypes("number").to_numpy(dtype=float),
                                ex_cmp[cols].select_dtypes("number").to_numpy(dtype=float), equal_nan=True)
                    if len(b) == len(ex_cmp) else False)
            base_wrong, base_bad, base_groups = (not same), (0 if same else len(ex_cmp)), len(ex_cmp)
            rt_bad, rt_bound_viol = 0, 0
        rows.append({
            "query": spec.name, "template": spec.template, "category": spec.category, "title": spec.title,
            "full_year": spec.template not in MONTHLY,
            "route": res.route, "rule": res.rule, "reason": res.reason, "approximate": res.approximate,
            "exact_ms": ex_ms, "router_ms": r_ms, "router_warm_ms": w_ms, "always1_ms": b_ms,
            "predict_ms": res.predict_ms, "escalated": any(a.get("stage") == "escalate" for a in res.attempts),
            "router_groups_bad": rt_bad, "router_bound_over_limit": rt_bound_viol,
            "always1_groups_bad": base_bad, "always1_wrong": base_wrong, "groups": base_groups,
            "max_rel_bound": res.max_rel_bound})
    print(f"  RQ3 limit {limit:.0%}: {len(rows)} queries")
    return pd.DataFrame(rows), (pd.concat(grows, ignore_index=True) if grows else pd.DataFrame()), logs


def sensitivity(con, specs, limits):
    rows = []
    for lim in limits:
        r = Router(con, error_limit=lim)
        for spec in specs:
            res = r.run(spec)
            rows.append({"limit": lim, "query": spec.name, "category": spec.category,
                         "route": res.route, "approximate": res.approximate})
        print(f"  sensitivity limit {lim:.0%} done")
    return pd.DataFrame(rows)


def kpi_on_1pct(router, month=None):
    # Headline numbers on the 1% sample vs exact (the dashboard's KPI tiles)
    spec = QuerySpec("kpi", aggs=[Agg("COUNT", None, "trips"), Agg("SUM", "total_amount", "revenue"),
                                  Agg("AVG", "fare_amount", "avg_fare"), Agg("AVG", "tip_amount", "avg_tip")],
                     filters=[Filter("month", "=", month)] if month else [])
    ex = router.run_exact(spec)[0].iloc[0]
    es = router.run_sample(spec, "sample_1pct")[0].iloc[0]
    out = {"sampled_rows": int(es["_n"])}
    for k in ("trips", "revenue", "avg_fare", "avg_tip"):
        out[k] = {"exact": float(ex[k]), "estimate": float(es[k]), "bound": float(es[f"{k}_rel"]),
                  "plus_minus": float(es[k] - es[f"{k}_lo"]),
                  "actual_error": abs(float(es[k]) - float(ex[k])) / abs(float(ex[k]))}
    return out


def build_summary(meta, info, by_month, limit, q1, cov, q3, g3, sens, kpi_full, kpi_jan, runtime):
    # Collects every number used in RESULTS.md and the paper into one dictionary
    agg_q = q3[q3["router_groups_bad"].notna()]
    appr = q3[q3["approximate"]]
    full_appr, month_appr = appr[appr["full_year"]], appr[~appr["full_year"]]
    fallback = q3[~q3["approximate"] & (q3["rule"] == "Rule 6")]

    # Groups the router answered from a sample
    rg = g3[(g3["system"] == "router") & (g3["approximate"].astype(bool))] if len(g3) else pd.DataFrame()
    rg_err = rg["rel_error"].replace(np.inf, np.nan) if len(rg) else pd.Series(dtype=float)
    worst = (rg.assign(err=rg_err).sort_values("err", ascending=False).head(5)
             [["query", "route", "group", "measure", "err", "rel_bound"]]
             .rename(columns={"err": "actual_error", "rel_bound": "reported_bound"}).to_dict("records")
             if len(rg) else [])

    def rq1_row(d):
        return {"median_speedup": float(d["speedup"].median()),
                "median_speedup_full_year": float(d[d["full_year"]]["speedup"].median()),
                "median_speedup_month_filtered": float(d[~d["full_year"]]["speedup"].median()),
                "median_rel_error": float(d["median_rel_error"].median()),
                "queries_with_missing_groups": int((d["groups_missing"] > 0).sum())}

    def cov_table(d):
        return (d.groupby(["observed_bucket", "agg"], observed=True)["covered"].mean().unstack()
                .round(4).reset_index().to_dict("records"))

    trusted = cov["n_sample"] >= config.MIN_GROUP_ROWS
    best = q1.loc[q1["speedup"].idxmax()]
    month_exact = q1[~q1["full_year"]].drop_duplicates("query")["exact_ms"]

    summary = {
        "dataset": meta,
        "trips_by_month": {int(k): int(v) for k, v in by_month.items()},
        "samples": info.to_dict("records"),
        "error_limit": limit,
        "n_queries": int(len(q3)), "n_templates": len(TEMPLATES),
        "n_aggregate_queries": int(q1["query"].nunique()),
        "rq1": [{"sample": s, **rq1_row(d)} for s, d in q1.groupby("sample")],
        "rq1_max_speedup": {"query": best["query"], "title": best["title"], "sample": best["sample"],
                            "speedup": float(best["speedup"])},
        "rq1_month_filtered_exact_ms": {"min": float(month_exact.min()), "median": float(month_exact.median()),
                                        "max": float(month_exact.max())},
        "rq1_rare_groups_median_error": {
            t: {s: float(d["median_rel_error"].median()) for s, d in q1[q1["template"] == t].groupby("sample")}
            for t in ("T08", "T09")},
        "rq2": cov_table(cov),
        "rq2_by_query": {q: cov_table(d) for q, d in cov.groupby("query")},
        "rq2_zero_width": {
            "share_of_trusted": float(((cov["rel_bound"] == 0) & trusted).sum() / max(1, trusted.sum())),
            "coverage_when_zero_width": float(cov[(cov["rel_bound"] == 0) & trusted]["covered"].mean()),
            "trusted_coverage_excluding_zero_width": float(cov[(cov["rel_bound"] > 0) & trusted]["covered"].mean()),
        },
        "rq2_trusted_coverage": float(cov[trusted]["covered"].mean()),
        "rq2_untrusted_coverage": float(cov[~trusted]["covered"].mean()),
        "rq3": {
            "share_approximated": float(q3["approximate"].mean()),
            "routes": q3["route"].value_counts().to_dict(),
            "rules": q3["rule"].value_counts().to_dict(),
            "escalations": int(q3["escalated"].sum()),
            "router_groups_over_limit": int(agg_q["router_groups_bad"].sum()),
            "router_bounds_over_limit": int(agg_q["router_bound_over_limit"].sum()),
            "always1_groups_over_limit_or_missing": int(q3["always1_groups_bad"].sum()),
            "always1_wrong_queries": int(q3["always1_wrong"].sum()),
            "total_groups": int(q3["groups"].sum()),
            "total_ms": {"exact": float(q3["exact_ms"].sum()), "router_cold": float(q3["router_ms"].sum()),
                         "router_warm": float(q3["router_warm_ms"].sum()), "always_1pct": float(q3["always1_ms"].sum())},
            "approx_queries_median_speedup_cold": float((appr["exact_ms"] / appr["router_ms"]).median()),
            "approx_queries_median_speedup_warm": float((appr["exact_ms"] / appr["router_warm_ms"]).median()),
            "full_year_approx_queries": int(len(full_appr)),
            "full_year_median_speedup_cold": float((full_appr["exact_ms"] / full_appr["router_ms"]).median()),
            "full_year_median_speedup_warm": float((full_appr["exact_ms"] / full_appr["router_warm_ms"]).median()),
            "month_filtered_approx_queries": int(len(month_appr)),
            "month_filtered_median_ms": {"exact": float(month_appr["exact_ms"].median()),
                                         "cold": float(month_appr["router_ms"].median()),
                                         "warm": float(month_appr["router_warm_ms"].median())},
            "median_predict_ms": float(q3[q3["predict_ms"] > 0]["predict_ms"].median()),
            "fallback_queries_median_overhead_ms": float((fallback["router_ms"] - fallback["exact_ms"]).median()),
            "sampled_groups": {
                "count": int(len(rg)),
                "median_actual_error": float(rg_err.median()) if len(rg) else 0.0,
                "max_actual_error": float(rg_err.max()) if len(rg) else 0.0,
                "inside_interval": float(rg["covered"].mean()) if len(rg) else 0.0,
                "over_limit": int((rg_err > limit).sum()) if len(rg) else 0,
                "worst": worst,
            },
        },
        "rq3_by_template": q3.groupby("template").agg(
            approximated=("approximate", "mean"), exact_ms=("exact_ms", "median"),
            router_ms=("router_ms", "median"), router_warm_ms=("router_warm_ms", "median")).round(3)
            .reset_index().to_dict("records"),
        "sensitivity": sens.groupby("limit")["approximate"].mean().to_dict(),
        "kpi_full_year_1pct": kpi_full,
        "kpi_january_1pct": kpi_jan,
        "runtime_seconds": runtime,
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(config.DB_PATH))
    ap.add_argument("--out", default=str(config.RESULTS_DIR))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--runs", type=int, default=100, help="number of fresh 1% samples for RQ2")
    ap.add_argument("--limit", type=float, default=config.DEFAULT_ERROR_LIMIT)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(args.db, read_only=True)
    available = [m for (m,) in con.execute("SELECT DISTINCT month FROM trips ORDER BY 1").fetchall()]
    months = available[:: max(1, len(available) // 3)][:3] if args.quick else available
    runs = 20 if args.quick else args.runs
    reps = 2 if args.quick else args.reps

    specs = workload(months)
    router = Router(con, error_limit=args.limit)
    meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    info = con.execute("SELECT name, rows, fraction FROM sample_info").df()
    by_month = dict(con.execute("SELECT month, count(*) FROM trips GROUP BY 1 ORDER BY 1").fetchall())
    t0 = time.time()
    print(f"Workload: {len(specs)} query instances from {len(TEMPLATES)} templates, "
          f"{int(meta['clean_rows']):,} trips")

    q1, g1 = rq1(con, router, specs, reps, args.limit)
    q1.to_csv(out / "rq1_queries.csv", index=False)
    g1.to_csv(out / "rq1_groups.csv", index=False)
    cov = rq2(con, router, runs, args.limit)
    cov.to_csv(out / "rq2_coverage_raw.csv.gz", index=False, compression="gzip")
    q3, g3, logs = rq3(con, specs, reps, args.limit)
    q3.to_csv(out / "rq3_queries.csv", index=False)
    g3.to_csv(out / "rq3_groups.csv", index=False)
    with open(out / "router_log.jsonl", "w") as fh:
        for rec in logs:
            fh.write(json.dumps(rec, default=str) + "\n")
    sens = sensitivity(con, specs, [0.01, 0.02, 0.05, 0.10])
    sens.to_csv(out / "rq3_sensitivity.csv", index=False)

    kpi_full = kpi_on_1pct(router)
    kpi_jan = kpi_on_1pct(router, 1) if 1 in available else None
    summary = build_summary(meta, info, by_month, args.limit, q1, cov, q3, g3, sens,
                            kpi_full, kpi_jan, round(time.time() - t0))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    con.close()
    print(f"Done in {time.time() - t0:.0f}s, results in {out}")


if __name__ == "__main__":
    main()
