# Step 4: writes RESULTS.md from results/summary.json and checks every number against the paper
# Run: python scripts/make_results.py
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aqp import config

RES = config.RESULTS_DIR
OUT = config.ROOT / "RESULTS.md"


# Number formats used in the paper
def num(v):
    return f"{v:,.0f}"


def pct0(v):
    return f"{v:.0%}"


def pct1(v):
    return f"{v:.1%}"


def pct2(v):
    return f"{v:.2%}"


def x1(v):
    return f"{v:.1f}x"


def ms0(v):
    return f"{v:,.0f} ms"


def ms1(v):
    return f"{v:.1f} ms"


def millions(v):
    return f"{v / 1e6:.2f}M"


def dollars_m(v):
    return f"${v / 1e6:.2f}M"


def main():
    p = RES / "summary.json"
    if not p.exists():
        raise SystemExit("results/summary.json not found. Run python scripts/run_experiments.py first")
    S = json.loads(p.read_text())
    R3 = S["rq3"]
    G = R3["sampled_groups"]
    T = R3["total_ms"]
    info = {r["name"]: r for r in S["samples"]}
    rq1 = {r["sample"]: r for r in S["rq1"]}
    by_month = {int(k): v for k, v in S["trips_by_month"].items()}
    sens = {float(k): v for k, v in S["sensitivity"].items()}
    rules = R3["rules"]
    zone = {r["observed_bucket"]: r for r in S["rq2_by_query"].get("by_zone", [])}
    zone30 = [zone[b][a] for b in ("30 to 99", "100 to 999", "1000+") if b in zone for a in ("COUNT", "SUM", "AVG")]
    Z = S["rq2_zero_width"]
    kf = S["kpi_full_year_1pct"]
    kj = S.get("kpi_january_1pct") or {}
    rare = S["rq1_rare_groups_median_error"]
    worst = sorted(w["actual_error"] for w in G["worst"] if w["actual_error"] > S["error_limit"])

    # (label, paper value, this run's value, kind)
    # kind "value" must match, kind "timing" depends on the computer
    checks = [
        ("Data", None, None, None),
        ("Raw rows", "48,722,602", num(int(S["dataset"]["raw_rows"])), "value"),
        ("Trips after cleaning", "45,866,853", num(int(S["dataset"]["clean_rows"])), "value"),
        ("Trips in August", "3.31M", millions(by_month.get(8, 0)), "value"),
        ("Trips in May", "4.27M", millions(by_month.get(5, 0)), "value"),
        ("Rows in 1% sample", "460,293", num(info["sample_1pct"]["rows"]), "value"),
        ("Rows in 5% sample", "2,296,420", num(info["sample_5pct"]["rows"]), "value"),
        ("Rows in stratified sample", "585,522", num(info["sample_strat"]["rows"]), "value"),
        ("Stratified sample share of trips", "1.28%", pct2(info["sample_strat"]["fraction"]), "value"),
        ("Cells in catalog_hour", "8,494", num(info["catalog_hour"]["rows"]), "value"),
        ("Cells in catalog_day", "10,811", num(info["catalog_day"]["rows"]), "value"),
        ("Cells in catalog_zone", "13,994", num(info["catalog_zone"]["rows"]), "value"),
        ("Query instances", "130", str(S["n_queries"]), "value"),
        ("Aggregate query instances", "93", str(S["n_aggregate_queries"]), "value"),

        ("RQ1 speed vs accuracy (Table V)", None, None, None),
        ("1% speedup, full year", "10.3x", x1(rq1["sample_1pct"]["median_speedup_full_year"]), "timing"),
        ("1% speedup, month filtered", "2.5x", x1(rq1["sample_1pct"]["median_speedup_month_filtered"]), "timing"),
        ("1% median actual error", "3.2%", pct1(rq1["sample_1pct"]["median_rel_error"]), "value"),
        ("1% queries with missing groups", "23", str(rq1["sample_1pct"]["queries_with_missing_groups"]), "value"),
        ("5% speedup, full year", "6.3x", x1(rq1["sample_5pct"]["median_speedup_full_year"]), "timing"),
        ("5% speedup, month filtered", "1.8x", x1(rq1["sample_5pct"]["median_speedup_month_filtered"]), "timing"),
        ("5% median actual error", "1.6%", pct1(rq1["sample_5pct"]["median_rel_error"]), "value"),
        ("5% queries with missing groups", "17", str(rq1["sample_5pct"]["queries_with_missing_groups"]), "value"),
        ("Stratified speedup, full year", "7.6x", x1(rq1["sample_strat"]["median_speedup_full_year"]), "timing"),
        ("Stratified speedup, month filtered", "2.1x", x1(rq1["sample_strat"]["median_speedup_month_filtered"]), "timing"),
        ("Stratified median actual error", "0.7%", pct1(rq1["sample_strat"]["median_rel_error"]), "value"),
        ("Stratified queries with missing groups", "9", str(rq1["sample_strat"]["queries_with_missing_groups"]), "value"),
        ("Largest speedup", "11.7x", x1(S["rq1_max_speedup"]["speedup"]), "timing"),
        ("Month filtered exact query, median", "9.7 ms", ms1(S["rq1_month_filtered_exact_ms"]["median"]), "timing"),
        ("Staten Island median error, 1% sample", "45%", pct0(rare["T08"]["sample_1pct"]), "value"),
        ("EWR median error, 1% sample", "42%", pct0(rare["T09"]["sample_1pct"]), "value"),
        ("Staten Island error, stratified", "0%", pct0(rare["T08"]["sample_strat"]), "value"),
        ("EWR error, stratified", "0%", pct0(rare["T09"]["sample_strat"]), "value"),

        ("RQ2 honest error bounds", None, None, None),
        ("By zone, groups with 30+ rows, lowest coverage", "93%", pct0(min(zone30)) if zone30 else "n/a", "value"),
        ("By zone, groups with 30+ rows, highest coverage", "95%", pct0(max(zone30)) if zone30 else "n/a", "value"),
        ("By zone, AVG coverage with 1 to 4 rows", "41%", pct0(zone["1 to 4"]["AVG"]) if "1 to 4" in zone else "n/a", "value"),
        ("Trusted intervals with zero width", "5.5%", pct1(Z["share_of_trusted"]), "value"),
        ("Zero width intervals covering the truth", "9%", pct0(Z["coverage_when_zero_width"]), "value"),
        ("Trusted coverage, overall", "89.6%", pct1(S["rq2_trusted_coverage"]), "value"),
        ("Trusted coverage, without zero width", "94.3%", pct1(Z["trusted_coverage_excluding_zero_width"]), "value"),

        ("RQ3 safe routing (Table VI)", None, None, None),
        ("Router groups over 5% or missing", "2", str(R3["router_groups_over_limit"]), "value"),
        ("Router bounds over the limit", "0", str(R3["router_bounds_over_limit"]), "value"),
        ("Always 1% groups over 5% or missing", "2,573", num(R3["always1_groups_over_limit_or_missing"]), "value"),
        ("Groups checked", "4,444", num(R3["total_groups"]), "value"),
        ("Always 1% queries with a bad group", "110", str(R3["always1_wrong_queries"]), "value"),
        ("Share answered from samples", "35%", pct0(R3["share_approximated"]), "value"),
        ("Rule 4 decisions", "46", str(rules.get("Rule 4", 0)), "value"),
        ("Rule 5 decisions", "0", str(rules.get("Rule 5", 0)), "value"),
        ("Rule 6 decisions", "47", str(rules.get("Rule 6", 0)), "value"),
        ("Rule 2 decisions", "25", str(rules.get("Rule 2", 0)), "value"),
        ("Rule 1 decisions", "12", str(rules.get("Rule 1", 0)), "value"),
        ("Sampled group answers", "1,044", num(G["count"]), "value"),
        ("Median actual error of sampled answers", "0.77%", pct2(G["median_actual_error"]), "value"),
        ("Max actual error of sampled answers", "5.30%", pct2(G["max_actual_error"]), "value"),
        ("Sampled answers inside their interval", "95.4%", pct1(G["inside_interval"]), "value"),
        ("Sampled answers over 5% actual error", "2", str(G["over_limit"]), "value"),
        ("Errors of those answers", "5.06%, 5.30%", ", ".join(pct2(w) for w in worst) or "none", "value"),
        ("Workload time, always exact", "3,716 ms", ms0(T["exact"]), "timing"),
        ("Workload time, always 1%", "779 ms", ms0(T["always_1pct"]), "timing"),
        ("Workload time, router cold", "4,168 ms", ms0(T["router_cold"]), "timing"),
        ("Workload time, router warm", "3,663 ms", ms0(T["router_warm"]), "timing"),
        ("Router cold vs exact", "12% slower", f"{abs(T['router_cold'] / T['exact'] - 1):.0%} "
         + ("slower" if T["router_cold"] > T["exact"] else "faster"), "timing"),
        ("Router warm vs exact", "1.4% faster", f"{abs(T['router_warm'] / T['exact'] - 1):.1%} "
         + ("slower" if T["router_warm"] > T["exact"] else "faster"), "timing"),
        ("Full year panels from samples", "5", str(R3["full_year_approx_queries"]), "value"),
        ("Full year panels speedup, cold", "3.3x", x1(R3["full_year_median_speedup_cold"]), "timing"),
        ("Full year panels speedup, warm", "5.0x", x1(R3["full_year_median_speedup_warm"]), "timing"),
        ("Prediction cost", "about 5 ms", ms1(R3["median_predict_ms"]), "timing"),
        ("Extra time for exact fallbacks", "8.0 ms", ms1(R3["fallback_queries_median_overhead_ms"]), "timing"),
        ("Share from samples at 1% limit", "21.5%", pct1(sens.get(0.01, 0)), "value"),
        ("Share from samples at 2% limit", "22.3%", pct1(sens.get(0.02, 0)), "value"),
        ("Share from samples at 5% limit", "35.4%", pct1(sens.get(0.05, 0)), "value"),
        ("Share from samples at 10% limit", "56.2%", pct1(sens.get(0.10, 0)), "value"),

        ("Worked example and dashboard (1% sample)", None, None, None),
        ("January rows in the 1% sample", "33,260", num(kj["sampled_rows"]) if kj else "n/a", "value"),
        ("January revenue estimate", "$89.01M", dollars_m(kj["revenue"]["estimate"]) if kj else "n/a", "value"),
        ("January revenue plus or minus", "$1.20M", dollars_m(kj["revenue"]["plus_minus"]) if kj else "n/a", "value"),
        ("January revenue bound", "1.35%", pct2(kj["revenue"]["bound"]) if kj else "n/a", "value"),
        ("January revenue, true value", "$89.47M", dollars_m(kj["revenue"]["exact"]) if kj else "n/a", "value"),
        ("January revenue actual error", "0.51%", pct2(kj["revenue"]["actual_error"]) if kj else "n/a", "value"),
        ("Full year trips, 1% sample error", "0.35%", pct2(kf["trips"]["actual_error"]), "value"),
        ("Full year trips, 1% sample bound", "0.29%", pct2(kf["trips"]["bound"]), "value"),

        ("Run time", None, None, None),
        ("Experiment run", "214 s", f"{S['runtime_seconds']} s", "timing"),
        ("Load and clean", "56.6 s", f"{S['dataset'].get('load_seconds', 'n/a')} s", "timing"),
    ]

    lines, bad = [], []
    w = max(len(c[0]) for c in checks) + 2
    for label, paper, mine, kind in checks:
        if kind is None:
            lines.append("")
            lines.append(label)
            continue
        if kind == "timing":
            status = "timing (depends on the computer)"
        elif paper == mine:
            status = "match"
        else:
            status = "DIFFERENT"
            bad.append((label, paper, mine))
        lines.append(f"  {label:<{w}}paper {paper:<14}this run {mine:<16}{status}")

    n_val = sum(1 for c in checks if c[3] == "value")
    head = (f"# Results\n\n"
            f"NYC Yellow Taxi {S['dataset']['year']}, {int(S['dataset']['clean_rows']):,} trips after cleaning "
            f"({int(S['dataset']['raw_rows']):,} raw). {S['n_queries']} queries from {S['n_templates']} templates. "
            f"Error limit {S['error_limit']:.0%} at 95% confidence. "
            f"Times are the median of 5 warm runs. Full run took {S['runtime_seconds']} s.\n\n"
            f"Every number below comes from results/summary.json and the CSV files next to it.\n\n"
            f"# Check against the paper\n\n"
            f"{n_val - len(bad)} of {n_val} values match the paper. "
            f"Timings are listed too but they change from one computer to another.\n\n")
    if bad:
        head += "Values that differ from the paper\n\n" + "\n".join(
            f"* {lab}: paper {pv}, this run {mv}" for lab, pv, mv in bad) + "\n\n"
    body = "```\n" + "\n".join(lines).lstrip("\n") + "\n```\n"
    charts = ("\n# Charts\n\n"
              "![RQ1](results/charts/rq1_speed_vs_error.png)\n\n"
              "![RQ2](results/charts/rq2_coverage.png)\n\n"
              "![RQ3](results/charts/rq3_routing_and_safety.png)\n\n"
              "![Latency](results/charts/rq3_latency.png)\n\n"
              "![Error limit](results/charts/rq3_sensitivity.png)\n")
    OUT.write_text(head + body + charts)

    print("\n".join(lines))
    print()
    print(f"{n_val - len(bad)} of {n_val} values match the paper")
    for lab, pv, mv in bad:
        print(f"  DIFFERENT  {lab}: paper {pv}, this run {mv}")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
