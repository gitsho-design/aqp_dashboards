# Page 3: comparison of the exact and approximate dashboards, live and from the experiments (RQ1 to RQ3)
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from aqp import config
from aqp.evaluate import compare
from common import (APPROX_C, EXACT_C, FMT, GRID, LABEL, MUTED, ROUTE_COLORS, THIRD_C, build_panels,
                    page_header, panel_chart, router, run_exact, tile)

RES = config.RESULTS_DIR
SAMPLE_C = {"sample_1pct": EXACT_C, "sample_5pct": APPROX_C, "sample_strat": THIRD_C}
SAMPLE_DOMAIN = list(SAMPLE_C)

page_header("Comparison & results", "Exact vs approximate dashboard, live and over the full experiment workload")
live, results = st.tabs(["Live comparison", "Experiment results (RQ1 to RQ3)"])


def _style(ch, height=280):
    return (ch.properties(height=height).configure_view(strokeWidth=0)
            .configure_axis(gridColor=GRID, domainColor=GRID, labelColor=MUTED, tickColor=GRID, titleColor=MUTED)
            .configure_legend(labelColor=MUTED, titleColor=MUTED, orient="top"))


# Live comparison
with live:
    f = st.session_state["filters"]
    lim = st.session_state["error_limit"]
    r = router(lim, st.session_state["reuse_pred"])
    panels = build_panels(f)
    with st.spinner("Running every panel both ways"):
        ex = {p.key: run_exact(r, p.spec) for p in panels}
        ap = {p.key: r.run(p.spec, lim) for p in panels}

    rows, cmp = [], {}
    for p in panels:
        e, a = ex[p.key], ap[p.key]
        c = compare(p.spec, e.df, a.df, lim) if p.spec.is_aggregate() else pd.DataFrame()
        cmp[p.key] = c
        finite = c["rel_error"].replace(np.inf, np.nan) if len(c) else pd.Series(dtype=float)
        rows.append({
            "Panel": p.title, "Router answer": config.SAMPLE_LABELS[a.route], "Rule": a.rule,
            "Exact ms": round(e.total_ms, 1), "Router ms": round(a.total_ms, 1),
            "Speedup": round(e.total_ms / a.total_ms, 2) if a.total_ms else np.nan,
            "Groups": len(e.df),
            "Max reported ±": f"{a.max_rel_bound:.2%}" if a.approximate else "exact",
            "Max actual error": f"{finite.max():.2%}" if len(c) and a.approximate and finite.notna().any() else "0",
            "Truth inside 95% interval": f"{c['covered'].mean():.0%}" if len(c) and a.approximate else "n/a",
        })
    t_ex = sum(x.total_ms for x in ex.values())
    t_ap = sum(x.total_ms for x in ap.values())
    allc = pd.concat([c.assign(panel=k) for k, c in cmp.items() if len(c) and ap[k].approximate],
                     ignore_index=True) if any(len(c) and ap[k].approximate for k, c in cmp.items()) else pd.DataFrame()
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(tile("Exact page time", f"{t_ex:,.0f} ms", f"{len(panels)} queries on the full table"),
                unsafe_allow_html=True)
    c2.markdown(tile("Approximate page time", f"{t_ap:,.0f} ms", f"{t_ex / t_ap:.2f}× faster" if t_ap else ""),
                unsafe_allow_html=True)
    c3.markdown(tile("Panels from samples", f"{sum(a.approximate for a in ap.values())} / {len(panels)}",
                     "the rest fell back to exact"), unsafe_allow_html=True)
    if len(allc):
        fin = allc["rel_error"].replace(np.inf, np.nan)
        c4.markdown(tile("Actual error of sampled answers", f"{fin.max():.2%} max",
                         f"median {fin.median():.2%} · {allc['covered'].mean():.0%} inside interval"),
                    unsafe_allow_html=True)
    else:
        c4.markdown(tile("Actual error of sampled answers", "n/a", "no panel used a sample"), unsafe_allow_html=True)

    st.markdown("#### Panel by panel")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("#### Headline numbers")
    k_ex, k_ap = ex["kpi"].df, ap["kpi"].df
    if len(k_ex) and len(k_ap):
        kp = []
        for k in ["trips", "revenue", "avg_fare", "avg_tip"]:
            t, v = float(k_ex.iloc[0][k]), float(k_ap.iloc[0][k])
            kp.append({"Metric": LABEL[k], "Exact": FMT[k](t), "Approximate": FMT[k](v),
                       "Reported ± (95%)": f"{k_ap.iloc[0][f'{k}_rel']:.2%}",
                       "Actual error": f"{abs(v - t) / abs(t):.3%}" if t else "0"})
        st.dataframe(pd.DataFrame(kp), hide_index=True, width="stretch")

    st.markdown("#### Overlay")
    chart_panels = [p for p in panels if p.kind in ("line", "bar", "hbar")]
    sel = st.selectbox("Panel", chart_panels, format_func=lambda p: p.title)
    a = ap[sel.key]
    st.caption(f"Orange: router answer ({config.SAMPLE_LABELS[a.route]}"
               + (", black lines/band = 95% interval" if a.approximate else "") +
               "). Blue ticks/dashed line: exact value. " + a.reason)
    st.altair_chart(panel_chart(sel, a.df, with_ci=a.approximate, color=APPROX_C, overlay=ex[sel.key].df,
                                height=320), width="stretch")
    if len(cmp.get(sel.key, [])):
        d = cmp[sel.key].copy()
        d["rel_error"] = d["rel_error"].map(lambda v: "missing" if np.isinf(v) else f"{v:.3%}")
        d["rel_bound"] = d["rel_bound"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.3%}")
        with st.expander("Group level comparison"):
            st.dataframe(d[["group", "measure", "true", "estimate", "lo", "hi", "rel_error", "rel_bound",
                            "covered", "n_sample", "N"]], hide_index=True, width="stretch")


# Experiment results
with results:
    if not (RES / "summary.json").exists():
        st.info("No experiment results yet. Run python scripts/run_experiments.py and reload this page.")
        st.stop()
    S = json.loads((RES / "summary.json").read_text())
    q1 = pd.read_csv(RES / "rq1_queries.csv")
    q3 = pd.read_csv(RES / "rq3_queries.csv")
    sens = pd.read_csv(RES / "rq3_sensitivity.csv")

    @st.cache_data(show_spinner=False)
    def coverage():
        cov = pd.read_csv(RES / "rq2_coverage_raw.csv.gz", dtype={"group": str})
        order = ["1 to 4", "5 to 29", "30 to 99", "100 to 999", "1000+"]
        cov = cov[cov["n_sample"] > 0]
        g = (cov.groupby(["query", "observed_bucket", "agg"])["covered"].agg(["mean", "size"]).reset_index())
        g["observed_bucket"] = pd.Categorical(g["observed_bucket"], order, ordered=True)
        return g.sort_values("observed_bucket"), order

    R3 = S["rq3"]
    st.caption(f"{S['n_queries']} query instances from {S['n_templates']} templates · error limit "
               f"±{S['error_limit']:.0%} · {int(S['dataset']['clean_rows']):,} trips "
               f"({S['dataset']['year']}) · run took {S['runtime_seconds']} s")
    c = st.columns(4)
    c[0].markdown(tile("Queries answered from samples", f"{R3['share_approximated']:.0%}",
                       f"{sum(v for k, v in R3['routes'].items() if k != 'exact')} of {S['n_queries']}"),
                  unsafe_allow_html=True)
    c[1].markdown(tile("Groups over the limit, router", f"{R3['router_groups_over_limit']}",
                       f"of {R3['total_groups']:,} groups checked"), unsafe_allow_html=True)
    c[2].markdown(tile("Over limit or missing, always 1%", f"{R3['always1_groups_over_limit_or_missing']:,}",
                       f"{R3['always1_wrong_queries']} of {S['n_queries']} queries wrong"), unsafe_allow_html=True)
    zx = S.get("rq2_zero_width", {}).get("trusted_coverage_excluding_zero_width")
    c[3].markdown(tile("95% interval coverage (≥ 30 rows)", f"{S['rq2_trusted_coverage']:.1%}",
                       (f"{zx:.1%} without zero width · " if zx else "") +
                       f"{S['rq2_untrusted_coverage']:.0%} below 30"), unsafe_allow_html=True)

    # RQ1
    st.markdown("### RQ1 · Speed vs accuracy")
    st.caption("Every aggregate query run on each sample (no routing). Speedup = exact time / sample time, "
               "median of repeated warm runs. Error = median actual relative error over the groups of the query.")
    t1 = (q1.groupby(["template", "sample"]).agg(speedup=("speedup", "median"),
                                                  error=("median_rel_error", "median"),
                                                  exact_ms=("exact_ms", "median")).reset_index())
    titles = q1.drop_duplicates("template").set_index("template")["title"].str.replace(r" \(month \d+\)", "",
                                                                                         regex=True)
    t1["label"] = t1["template"] + " · " + t1["template"].map(titles)
    SHORT = {"sample_1pct": "1%", "sample_5pct": "5%", "sample_strat": "Stratified"}
    t1["sample_name"] = t1["sample"].map(SHORT)
    col_scale = alt.Scale(domain=[SHORT[s] for s in SAMPLE_DOMAIN], range=[SAMPLE_C[s] for s in SAMPLE_DOMAIN])
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Speedup over exact (×)**")
        ch = alt.Chart(t1).mark_bar(cornerRadiusEnd=3, height=6).encode(
            y=alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=260)),
            yOffset="sample_name:N", x=alt.X("speedup:Q", title=None),
            color=alt.Color("sample_name:N", scale=col_scale, title=None),
            tooltip=["label", "sample_name", alt.Tooltip("speedup:Q", format=".1f"),
                     alt.Tooltip("exact_ms:Q", format=".1f", title="exact ms")])
        rule = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color=MUTED, strokeDash=[3, 3]).encode(x="x:Q")
        st.altair_chart(_style(alt.layer(ch, rule), 520), width="stretch")
    with b:
        st.markdown("**Median actual relative error**")
        ch = alt.Chart(t1).mark_bar(cornerRadiusEnd=3, height=6).encode(
            y=alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=260)),
            yOffset="sample_name:N", x=alt.X("error:Q", title=None, axis=alt.Axis(format=".0%")),
            color=alt.Color("sample_name:N", scale=col_scale, title=None),
            tooltip=["label", "sample_name", alt.Tooltip("error:Q", format=".2%")])
        rule = alt.Chart(pd.DataFrame({"x": [S["error_limit"]]})).mark_rule(color=MUTED, strokeDash=[3, 3]) \
            .encode(x="x:Q")
        st.altair_chart(_style(alt.layer(ch, rule), 520), width="stretch")
    st.dataframe(pd.DataFrame(S["rq1"]).assign(sample=lambda d: d["sample"].map(config.SAMPLE_LABELS))
                 .rename(columns={"sample": "Sample", "median_speedup": "Median speedup ×",
                                  "median_speedup_full_year": "Full year ×",
                                  "median_speedup_month_filtered": "Month filtered ×",
                                  "median_rel_error": "Median error",
                                  "queries_with_missing_groups": "Queries with missing groups"}),
                 hide_index=True, width="stretch")

    # RQ2
    st.markdown("### RQ2 · Honest error bounds")
    g, order = coverage()
    qsel = st.radio("Coverage query", sorted(g["query"].unique(), reverse=True), horizontal=True,
                    format_func=lambda q: {"by_zone": "Year by pickup zone (COUNT, SUM, AVG total)",
                                           "by_month_borough_payment": "Month × borough × payment (AVG is tip)"}
                    .get(q, q))
    st.caption("Share of 95% intervals that contain the true value, over 100 fresh 1% samples, by how many "
               "sampled rows the group had. The dashed line is the promised 95%.")
    gg = g[g["query"] == qsel]
    agg_scale = alt.Scale(domain=["COUNT", "SUM", "AVG"], range=[EXACT_C, APPROX_C, THIRD_C])
    base = alt.Chart(gg).encode(x=alt.X("observed_bucket:O", sort=order, scale=alt.Scale(domain=order),
                                        title="sampled rows in the group (groups with < 30 are not trusted)",
                                        axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("mean:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                                        axis=alt.Axis(format=".0%")),
                                color=alt.Color("agg:N", scale=agg_scale, title=None))
    ch = base.mark_line(strokeWidth=2) + base.mark_point(size=60, filled=True).encode(
        tooltip=["agg", "observed_bucket", alt.Tooltip("mean:Q", format=".1%", title="coverage"),
                 alt.Tooltip("size:Q", title="intervals")])
    ref = alt.Chart(pd.DataFrame({"y": [0.95]})).mark_rule(color=MUTED, strokeDash=[4, 3]).encode(y="y:Q")
    st.altair_chart(_style(alt.layer(ch, ref), 300), width="stretch")
    if "rq2_zero_width" in S:
        Z = S["rq2_zero_width"]
        st.caption(f"Where intervals fail: {Z['share_of_trusted']:.1%} of trusted intervals had width 0 because every "
                   f"sampled value was identical (e.g. cash tips are almost always $0). Those covered the truth only "
                   f"{Z['coverage_when_zero_width']:.0%} of the time. Excluding them, coverage for groups with ≥ 30 "
                   f"rows is {Z['trusted_coverage_excluding_zero_width']:.1%}. The router's catalog prediction uses the "
                   f"population variance, so it rejects these groups before running a sample.")

    # RQ3
    st.markdown("### RQ3 · Safe routing")
    a, b = st.columns(2, gap="large")
    route_scale = alt.Scale(domain=list(ROUTE_COLORS), range=list(ROUTE_COLORS.values()))
    CAT_ORDER = ["Monthly summary", "Regional breakdown", "Narrow filter", "Time trend", "Complex metric", "Raw export"]
    with a:
        st.markdown("**Where each query was answered, by category**")
        rc = q3.groupby(["category", "route"]).size().reset_index(name="queries")
        ch = alt.Chart(rc).mark_bar(cornerRadiusEnd=3, height=16).encode(
            y=alt.Y("category:N", title=None, sort=CAT_ORDER), x=alt.X("queries:Q", title=None, stack=True),
            color=alt.Color("route:N", scale=route_scale, title=None,
                            legend=alt.Legend(labelExpr="{'sample_1pct':'1%','sample_5pct':'5%',"
                                                        "'sample_strat':'stratified','exact':'exact'}[datum.label]")),
            order=alt.Order("route:N"), tooltip=["category", "route", "queries"])
        st.altair_chart(_style(ch, 260), width="stretch")
    with b:
        st.markdown("**Groups over the error limit or missing**")
        bad = (q3.groupby("category")[["router_groups_bad", "always1_groups_bad"]].sum()
               .rename(columns={"router_groups_bad": "Router", "always1_groups_bad": "Always 1% sample"})
               .reset_index().melt("category", var_name="system", value_name="groups"))
        ch = alt.Chart(bad).mark_bar(cornerRadiusEnd=3, height=8).encode(
            y=alt.Y("category:N", title=None, sort=CAT_ORDER), yOffset="system:N",
            x=alt.X("groups:Q", title="groups (rows, for raw exports)"),
            color=alt.Color("system:N", scale=alt.Scale(domain=["Router", "Always 1% sample"],
                                                        range=[EXACT_C, APPROX_C]), title=None),
            tooltip=["category", "system", "groups"])
        st.altair_chart(_style(ch, 260), width="stretch")

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Total workload time**")
        tm = R3["total_ms"]
        tdf = pd.DataFrame({"System": ["Always exact", "Router (cold prediction)", "Router (reused prediction)",
                                       "Always 1% sample"],
                            "Total ms": [tm["exact"], tm["router_cold"], tm["router_warm"], tm["always_1pct"]]})
        tdf["vs exact"] = (tdf["Total ms"] / tm["exact"]).map(lambda v: f"{v:.0%}")
        tdf["Total ms"] = tdf["Total ms"].round(0)
        st.dataframe(tdf, hide_index=True, width="stretch")
        st.caption(f"Approximated queries: median speedup {R3['approx_queries_median_speedup_cold']:.2f}× cold, "
                   f"{R3['approx_queries_median_speedup_warm']:.2f}× with reused prediction. Fallback queries "
                   f"pay a median {R3['fallback_queries_median_overhead_ms']:.1f} ms extra for prediction.")
    with b:
        st.markdown("**Share answered from samples vs error limit**")
        sv = sens.groupby("limit")["approximate"].mean().reset_index()
        base = alt.Chart(sv).encode(x=alt.X("limit:O", title="error limit", axis=alt.Axis(format=".0%", labelAngle=0)),
                                    y=alt.Y("approximate:Q", title=None, axis=alt.Axis(format=".0%"),
                                            scale=alt.Scale(domain=[0, 1])))
        st.altair_chart(_style(base.mark_line(color=EXACT_C, strokeWidth=2) +
                               base.mark_point(color=EXACT_C, filled=True, size=60).encode(
                                   tooltip=[alt.Tooltip("limit:Q", format=".0%"),
                                            alt.Tooltip("approximate:Q", format=".0%")]), 230),
                        width="stretch")

    st.markdown("### Router log (full workload)")
    cat = st.multiselect("Category", sorted(q3["category"].unique()))
    show = q3 if not cat else q3[q3["category"].isin(cat)]
    st.dataframe(show[["query", "category", "title", "route", "rule", "exact_ms", "router_ms", "max_rel_bound",
                       "router_groups_bad", "always1_groups_bad", "reason"]]
                 .rename(columns={"max_rel_bound": "max ±", "router_groups_bad": "router bad groups",
                                  "always1_groups_bad": "always 1% bad groups"}),
                 hide_index=True, width="stretch", height=380)
