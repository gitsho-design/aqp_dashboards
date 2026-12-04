# Shared parts of the three Streamlit pages: connection, filters, panels, formatting and charts
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqp import config
from aqp.query import Agg, Filter, QuerySpec
from aqp.router import Router, RouteResult

# Colours
EXACT_C, APPROX_C, THIRD_C = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e8e7e3"
ROUTE_COLORS = {"sample_1pct": "#2a78d6", "sample_5pct": "#1baf7a", "sample_strat": "#6250d6", "exact": "#52514e"}
DOW = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Page style. Each CSS property is its own rule
CSS = """
<style>
.block-container {padding-top: 2.2rem}
.block-container {max-width: 1280px}
.tile {border: 1px solid #e8e7e3}
.tile {border-radius: 10px}
.tile {padding: 14px 16px}
.tile {background: #ffffff}
.tile .lbl {font-size: 0.8rem}
.tile .lbl {color: #52514e}
.tile .lbl {margin-bottom: 4px}
.tile .val {font-size: 1.75rem}
.tile .val {font-weight: 600}
.tile .val {color: #0b0b0b}
.tile .val {line-height: 1.15}
.tile .val {font-variant-numeric: tabular-nums}
.tile .sub {font-size: 0.78rem}
.tile .sub {color: #52514e}
.tile .sub {margin-top: 4px}
.tile .sub {font-variant-numeric: tabular-nums}
.chip {display: inline-block}
.chip {font-size: 0.74rem}
.chip {padding: 2px 9px}
.chip {border-radius: 999px}
.chip {background: #f1f0ec}
.chip {color: #0b0b0b}
.chip {margin-right: 6px}
.chip {white-space: nowrap}
.chip .dot {display: inline-block}
.chip .dot {width: 7px}
.chip .dot {height: 7px}
.chip .dot {border-radius: 50%}
.chip .dot {margin-right: 5px}
.chip .dot {vertical-align: 1px}
.ptitle {font-weight: 600}
.ptitle {font-size: 1rem}
.ptitle {margin: 0 0 2px 0}
.reason {font-size: 0.78rem}
.reason {color: #52514e}
.reason {margin: 2px 0 6px 0}
</style>
"""


# Connection
@st.cache_resource(show_spinner=False)
def _db() -> duckdb.DuckDBPyConnection:
    if not Path(config.DB_PATH).exists():
        st.error(f"Database not found at `{config.DB_PATH}`. Run `python scripts/build_db.py` first.")
        st.stop()
    return duckdb.connect(str(config.DB_PATH), read_only=True)


def cursor() -> duckdb.DuckDBPyConnection:
    if "cursor" not in st.session_state:
        st.session_state.cursor = _db().cursor()
    return st.session_state.cursor


def router(error_limit: float, reuse: bool) -> Router:
    key = ("router", reuse)
    if key not in st.session_state:
        st.session_state[key] = Router(cursor(), cache_predictions=reuse,
                                       log_path=config.LOG_DIR / "router_log.jsonl")
    r = st.session_state[key]
    r.error_limit = error_limit
    return r


@st.cache_data(show_spinner=False)
def lookups() -> dict:
    con = _db().cursor()
    zones = con.execute("SELECT zone_id, zone_name, borough FROM zones").df()
    boroughs = [b for (b,) in con.execute(
        "SELECT pu_borough FROM trips GROUP BY 1 ORDER BY count(*) DESC").fetchall()]
    meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    months = [m for (m,) in con.execute("SELECT DISTINCT month FROM trips ORDER BY 1").fetchall()]
    info = con.execute("SELECT name, rows, fraction FROM sample_info").df()
    return {"zones": dict(zip(zones.zone_id, zones.zone_name)), "boroughs": boroughs, "meta": meta,
            "months": months, "samples": info}


# Filters
def sidebar_filters() -> dict:
    lk = lookups()
    st.sidebar.markdown("### Filters")
    month = st.sidebar.selectbox("Month", ["All"] + lk["months"], key="f_month",
                                 format_func=lambda m: m if m == "All" else f"{MONTHS[m - 1]} {lk['meta']['year']}")
    borough = st.sidebar.selectbox("Pickup borough", ["All"] + lk["boroughs"], key="f_borough")
    pay = st.sidebar.selectbox("Payment type", ["All"] + list(config.PAYMENT_TYPES), key="f_pay",
                               format_func=lambda p: p if p == "All" else config.PAYMENT_TYPES[p])
    return {"month": month, "pu_borough": borough, "payment_type": pay}


def _filters(f: dict, drop: tuple = ()) -> list[Filter]:
    out = []
    for col in ("month", "pu_borough", "payment_type"):
        if col not in drop and f[col] != "All":
            out.append(Filter(col, "=", f[col]))
    return out


# Panels
@dataclass
class Panel:
    key: str
    title: str
    kind: str          # kpi, line, bar, hbar, table or raw
    spec: QuerySpec
    x: str | None = None
    y: str | None = None
    note: str = ""


def build_panels(f: dict) -> list[Panel]:
    trips, rev = Agg("COUNT", None, "trips"), Agg("SUM", "total_amount", "revenue")
    P = []
    P.append(Panel("kpi", "Headline numbers", "kpi",
                   QuerySpec("kpi", aggs=[trips, rev, Agg("AVG", "fare_amount", "avg_fare"),
                                          Agg("AVG", "tip_amount", "avg_tip")], filters=_filters(f))))
    P.append(Panel("by_month", "Revenue by month", "line",
                   QuerySpec("by_month", aggs=[rev, trips], group_by=["month"],
                             filters=_filters(f, ("month",))), x="month", y="revenue",
                   note="whole year, so the selected month sits in context"))
    P.append(Panel("by_borough", "Revenue by pickup borough", "hbar",
                   QuerySpec("by_borough", aggs=[rev], group_by=["pu_borough"],
                             filters=_filters(f, ("pu_borough",))), x="revenue", y="pu_borough"))
    P.append(Panel("by_hour", "Trips by hour of day", "bar",
                   QuerySpec("by_hour", aggs=[trips], group_by=["hour"], filters=_filters(f)),
                   x="hour", y="trips"))
    if f["month"] != "All":
        P.append(Panel("by_day", "Trips per day", "line",
                       QuerySpec("by_day", aggs=[trips], group_by=["pickup_date"], filters=_filters(f)),
                       x="pickup_date", y="trips"))
    else:
        P.append(Panel("by_dow", "Average trip total by day of week", "bar",
                       QuerySpec("by_dow", aggs=[Agg("AVG", "total_amount", "avg_total")], group_by=["dow"],
                                 filters=_filters(f)), x="dow", y="avg_total"))
    P.append(Panel("by_payment", "Trips by payment type", "hbar",
                   QuerySpec("by_payment", aggs=[trips], group_by=["payment_type"],
                             filters=_filters(f, ("payment_type",))), x="trips", y="payment_type"))
    P.append(Panel("top_zones", "Top 10 pickup zones by revenue", "hbar",
                   QuerySpec("top_zones", aggs=[rev], group_by=["pu_location_id"], filters=_filters(f),
                             order_by="revenue", limit=10), x="revenue", y="pu_location_id"))
    P.append(Panel("fare_range", "Fare range by borough (MIN / MAX)", "table",
                   QuerySpec("fare_range", aggs=[Agg("MIN", "fare_amount", "min_fare"),
                                                 Agg("MAX", "fare_amount", "max_fare")],
                             group_by=["pu_borough"], filters=_filters(f))))
    P.append(Panel("recent", "Latest 50 trips (raw extract)", "raw",
                   QuerySpec("recent", raw_columns=["pickup_ts", "pu_location_id", "do_location_id", "payment_type",
                                                    "trip_distance", "fare_amount", "tip_amount", "total_amount"],
                             filters=_filters(f), order_by="pickup_ts", limit=50)))
    for p in P:
        p.spec.title = p.title
    return P


# Formatting
def money(v: float) -> str:
    a = abs(v)
    if a >= 1e9:
        return f"${v / 1e9:,.2f}B"
    if a >= 1e6:
        return f"${v / 1e6:,.2f}M"
    if a >= 1e4:
        return f"${v / 1e3:,.1f}K"
    return f"${v:,.2f}"


def count(v: float) -> str:
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:,.2f}M"
    if a >= 1e4:
        return f"{v / 1e3:,.1f}K"
    return f"{v:,.0f}"


FMT = {"trips": count, "revenue": money, "avg_fare": lambda v: f"${v:,.2f}", "avg_tip": lambda v: f"${v:,.2f}",
       "avg_total": lambda v: f"${v:,.2f}"}
LABEL = {"trips": "Trips", "revenue": "Revenue", "avg_fare": "Average fare", "avg_tip": "Average tip",
         "avg_total": "Average total", "month": "Month", "hour": "Hour", "pu_borough": "Borough",
         "payment_type": "Payment", "pu_location_id": "Pickup zone", "pickup_date": "Date", "dow": "Day",
         "do_location_id": "Dropoff zone", "min_fare": "Min fare ($)", "max_fare": "Max fare ($)",
         "pickup_ts": "Pickup time", "trip_distance": "Distance (mi)", "fare_amount": "Fare ($)",
         "tip_amount": "Tip ($)", "total_amount": "Total ($)"}


def readable(df: pd.DataFrame) -> pd.DataFrame:
    # Replace codes with names for display
    lk = lookups()
    d = df.copy()
    if "payment_type" in d:
        d["payment_type"] = d["payment_type"].map(lambda p: config.PAYMENT_TYPES.get(int(p), str(p)))
    if "pu_location_id" in d:
        d["pu_location_id"] = d["pu_location_id"].map(lambda z: lk["zones"].get(int(z), str(z)))
    if "do_location_id" in d:
        d["do_location_id"] = d["do_location_id"].map(lambda z: lk["zones"].get(int(z), str(z)))
    if "month" in d:
        d["month"] = d["month"].map(lambda m: MONTHS[int(m) - 1])
    if "dow" in d:
        d["dow"] = d["dow"].map(lambda x: DOW[int(x)])
    return d


def chip(route: str, text: str) -> str:
    c = ROUTE_COLORS.get(route, MUTED)
    return f'<span class="chip"><span class="dot" style="background:{c}"></span>{text}</span>'


def route_chips(res: RouteResult) -> str:
    lab = config.SAMPLE_LABELS[res.route]
    s = chip(res.route, lab) + chip("exact", f"{res.total_ms:.0f} ms")
    if res.approximate:
        s += chip("exact", f"max ±{res.max_rel_bound:.1%} (95%)")
    s += chip("exact", res.rule)
    return s


def tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="tile"><div class="lbl">{label}</div><div class="val">{value}</div>' \
           f'<div class="sub">{sub or chr(160)}</div></div>'


# Charts
def _axis_sort(panel: Panel, d: pd.DataFrame):
    if panel.key in ("by_borough", "by_payment", "top_zones"):
        return "-x"
    if panel.x == "month":
        return MONTHS
    if panel.x == "dow":
        return list(DOW.values())
    return None


def panel_chart(panel: Panel, df: pd.DataFrame, with_ci: bool, color: str = EXACT_C,
                overlay: pd.DataFrame | None = None, height: int = 260) -> alt.Chart:
    # Bar or line chart. Approximate answers get 95% error bars (bars) or a band (lines)
    # overlay draws the exact values on top of an approximate chart
    d = readable(df)
    val = panel.y if panel.kind != "hbar" else panel.x
    cat = panel.x if panel.kind != "hbar" else panel.y
    fmt = "$,.0f" if val in ("revenue",) else ("$,.2f" if val.startswith("avg") else ",.0f")
    tip = [alt.Tooltip(f"{cat}:N", title=LABEL.get(cat, cat)),
           alt.Tooltip(f"{val}:Q", title=LABEL.get(val, val), format=fmt)]
    if with_ci and f"{val}_lo" in d:
        tip += [alt.Tooltip(f"{val}_lo:Q", title="95% low", format=fmt),
                alt.Tooltip(f"{val}_hi:Q", title="95% high", format=fmt),
                alt.Tooltip(f"{val}_rel:Q", title="± relative", format=".2%")]
    if "_n" in d:
        tip.append(alt.Tooltip("_n:Q", title="rows used", format=",.0f"))
    sort = _axis_sort(panel, d)
    base = alt.Chart(d)
    is_time = panel.x == "pickup_date"
    vt = "Q"
    if panel.kind == "line":
        xenc = alt.X(f"{cat}:{'T' if is_time else 'O'}", sort=sort, title=None,
                     axis=alt.Axis(labelAngle=0, grid=False, **({"format": "%b %d"} if is_time else {})))
        y = alt.Y(f"{val}:{vt}", title=None, axis=alt.Axis(format=fmt.replace("$,.0f", "$~s").replace(",.0f", "~s")))
        layers = []
        if with_ci and f"{val}_lo" in d:
            layers.append(base.mark_area(opacity=0.18, color=color).encode(x=xenc, y=f"{val}_lo:Q", y2=f"{val}_hi:Q"))
        layers.append(base.mark_line(strokeWidth=2, color=color).encode(x=xenc, y=y))
        layers.append(base.mark_point(size=60, filled=True, color=color, stroke="white", strokeWidth=1.5)
                      .encode(x=xenc, y=y, tooltip=tip))
        if overlay is not None:
            o = readable(overlay)
            layers.append(alt.Chart(o).mark_line(strokeWidth=1.5, strokeDash=[4, 3], color=EXACT_C)
                          .encode(x=xenc, y=f"{val}:Q"))
        ch = alt.layer(*layers)
    else:
        horizontal = panel.kind == "hbar"
        c_enc = (alt.Y if horizontal else alt.X)(f"{cat}:N", sort=sort, title=None,
                                                 axis=alt.Axis(labelLimit=180, labelAngle=0))
        v_enc = (alt.X if horizontal else alt.Y)(f"{val}:Q", title=None,
                                                 axis=alt.Axis(format=fmt.replace("$,.0f", "$~s").replace(",.0f", "~s")))
        bar = base.mark_bar(color=color, cornerRadiusEnd=4, **({"size": 14} if horizontal else {})).encode(
            **{("y" if horizontal else "x"): c_enc, ("x" if horizontal else "y"): v_enc, "tooltip": tip})
        layers = [bar]
        if with_ci and f"{val}_lo" in d:
            lo_k, hi_k = ("x", "x2") if horizontal else ("y", "y2")
            layers.append(base.mark_rule(color=INK, strokeWidth=1.5).encode(
                **{("y" if horizontal else "x"): c_enc, lo_k: f"{val}_lo:Q", hi_k: f"{val}_hi:Q"}))
        if overlay is not None:
            o = readable(overlay)
            layers.append(alt.Chart(o).mark_tick(color=EXACT_C, thickness=3, size=18 if horizontal else 14).encode(
                **{("y" if horizontal else "x"): c_enc, ("x" if horizontal else "y"): f"{val}:Q"}))
        ch = alt.layer(*layers)
    return (ch.properties(height=height)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=GRID, domainColor=GRID, labelColor=MUTED, tickColor=GRID))


def page_header(title: str, subtitle: str):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"## {title}")
    lk = lookups()
    st.caption(f"{subtitle} · NYC Yellow Taxi {lk['meta']['year']}, "
               f"{int(lk['meta']['clean_rows']):,} trips in DuckDB")


# Page rendering
def run_exact(r: Router, spec: QuerySpec) -> RouteResult:
    df, ms = r.run_exact(spec)
    return RouteResult(query=spec.name, route="exact", rule="exact page", reason="full table scan",
                       df=df, approximate=False, error_limit=0, exec_ms=ms, total_ms=ms, sql=spec.exact_sql())


def _kpi_tiles(res: RouteResult, approx_page: bool):
    row = res.df.iloc[0] if len(res.df) else None
    cols = st.columns(4)
    for col, k in zip(cols, ["trips", "revenue", "avg_fare", "avg_tip"]):
        if row is None or pd.isna(row[k]):
            col.markdown(tile(LABEL[k], "n/a", "no matching trips"), unsafe_allow_html=True)
            continue
        val = FMT[k](row[k])
        if approx_page and res.approximate:
            sub = f"± {row[f'{k}_rel']:.2%} at 95% · {config.SAMPLE_LABELS[res.route]}"
            val = "≈ " + val
        elif approx_page:
            sub = "exact (router fell back)"
        else:
            sub = "exact"
        col.markdown(tile(LABEL[k], val, sub), unsafe_allow_html=True)


def _panel(p: Panel, res: RouteResult, approx_page: bool, color: str):
    st.markdown(f'<div class="ptitle">{p.title}</div>', unsafe_allow_html=True)
    if approx_page:
        st.markdown(route_chips(res), unsafe_allow_html=True)
        st.markdown(f'<div class="reason">{res.reason}</div>', unsafe_allow_html=True)
    else:
        st.markdown(chip("exact", f"exact · {res.total_ms:.0f} ms"), unsafe_allow_html=True)
    if res.df.empty:
        st.info("No matching trips for these filters.")
        return
    if p.kind in ("table", "raw"):
        d = readable(res.df.drop(columns=[c for c in res.df.columns if c == "_n"], errors="ignore"))
        st.dataframe(d.rename(columns=LABEL), hide_index=True, width="stretch",
                     height=min(320, 38 + 35 * len(d)))
        return
    st.altair_chart(panel_chart(p, res.df, with_ci=approx_page and res.approximate, color=color),
                    width="stretch")


def render_dashboard(panels: list[Panel], results: dict, approx_page: bool):
    color = APPROX_C if approx_page else EXACT_C
    total = sum(r.total_ms for r in results.values())
    n_approx = sum(r.approximate for r in results.values())
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Page query time", f"{total:,.0f} ms")
    if approx_page:
        c2.metric("Panels answered from samples", f"{n_approx} / {len(results)}")
    else:
        c2.metric("Panels", f"{len(results)} exact queries")
    _kpi_tiles(results["kpi"], approx_page)
    if approx_page:
        st.markdown(route_chips(results["kpi"]), unsafe_allow_html=True)
        st.markdown(f'<div class="reason">{results["kpi"].reason}</div>', unsafe_allow_html=True)
    st.write("")
    charts = [p for p in panels if p.kind in ("line", "bar", "hbar")]
    for i in range(0, len(charts), 2):
        cols = st.columns(2, gap="large")
        for col, p in zip(cols, charts[i:i + 2]):
            with col, st.container(border=True):
                _panel(p, results[p.key], approx_page, color)
    for p in [p for p in panels if p.kind in ("table", "raw")]:
        with st.container(border=True):
            _panel(p, results[p.key], approx_page, color)
