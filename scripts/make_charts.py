# Step 3: makes the report charts (PNG) from results/
# Run: python scripts/make_charts.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aqp import config
from aqp.workload import TEMPLATES

RES = config.RESULTS_DIR
OUT = RES / "charts"
BLUE, ORANGE, AQUA, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#52514e"
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e8e7e3", "#fcfcfb"
SAMPLE_C = {"sample_1pct": BLUE, "sample_5pct": ORANGE, "sample_strat": AQUA}
ROUTE_C = {"sample_1pct": BLUE, "sample_5pct": AQUA, "sample_strat": VIOLET, "exact": GREY}
TITLES = {t.tid: t.title for t in TEMPLATES}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
    "legend.labelcolor": MUTED,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", OUT / name)


def grouped_hbar(ax, df, cat, series, val, colors, labels, fmt="{:.1f}"):
    cats = list(dict.fromkeys(df[cat]))
    h = 0.8 / len(series)
    y = np.arange(len(cats))
    for i, s in enumerate(series):
        d = df[df["series"] == s].set_index(cat).reindex(cats)
        ax.barh(y + (i - (len(series) - 1) / 2) * h, d[val], height=h * 0.86, color=colors[s],
                label=labels[s], edgecolor=SURF, linewidth=0.6)
    ax.set_yticks(y, cats)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def rq1():
    q = pd.read_csv(RES / "rq1_queries.csv")
    t = q.groupby(["template", "sample"]).agg(speedup=("speedup", "median"),
                                              err=("median_rel_error", "median")).reset_index()
    t["label"] = t["template"] + "  " + t["template"].map(TITLES)
    t["series"] = t["sample"]
    labels = {s: config.SAMPLE_LABELS[s] for s in SAMPLE_C}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.6), sharey=True)
    grouped_hbar(a, t, "label", list(SAMPLE_C), "speedup", SAMPLE_C, labels)
    a.axvline(1, color=MUTED, ls="dashed", lw=1)
    a.set_title("RQ1 · Speedup over exact (×, median per template)")
    grouped_hbar(b, t, "label", list(SAMPLE_C), "err", SAMPLE_C, labels)
    b.axvline(0.05, color=MUTED, ls="dashed", lw=1)
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    b.set_title("Median actual relative error (dashed line is the 5% limit)")
    a.legend(loc="lower center", bbox_to_anchor=(1.0, 1.06), ncol=3)
    fig.subplots_adjust(left=0.27, right=0.98, wspace=0.08, top=0.88, bottom=0.07)
    save(fig, "rq1_speed_vs_error.png")


def rq2():
    cov = pd.read_csv(RES / "rq2_coverage_raw.csv.gz", dtype={"group": str})
    order = ["1 to 4", "5 to 29", "30 to 99", "100 to 999", "1000+"]
    names = {"by_zone": "Yearly totals by pickup zone (AVG = trip total)",
             "by_month_borough_payment": "Month × borough × payment (AVG = tip)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (qn, title) in zip(axes, names.items()):
        d = cov[(cov["query"] == qn) & (cov["n_sample"] > 0)]
        g = d.groupby(["observed_bucket", "agg"])["covered"].mean().unstack().reindex(order)
        for agg, c in [("COUNT", BLUE), ("SUM", ORANGE), ("AVG", AQUA)]:
            ax.plot(range(len(order)), g[agg], marker="o", ms=6, lw=2, color=c, label=agg,
                    markeredgecolor=SURF, markeredgewidth=1.2)
        ax.axhline(0.95, color=MUTED, ls="dashed", lw=1)
        ax.axvspan(-0.4, 1.5, color=GRID, alpha=0.45, lw=0)
        ax.text(0.55, 0.06, "under 30 rows\nnot trusted", ha="center", color=MUTED, fontsize=8.5)
        ax.set_xticks(range(len(order)), order)
        ax.set_xlabel("sampled rows in the group")
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(title, fontsize=10)
    axes[0].legend(loc="lower right")
    fig.suptitle("RQ2 · Share of 95% intervals containing the true value (100 fresh 1% samples)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "rq2_coverage.png")


def rq3():
    q = pd.read_csv(RES / "rq3_queries.csv")
    cats = list(dict.fromkeys(t.category for t in TEMPLATES))
    # Routes by category
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8))
    rc = q.groupby(["category", "route"]).size().unstack(fill_value=0).reindex(cats)
    left = np.zeros(len(cats))
    for r in ["sample_1pct", "sample_5pct", "sample_strat", "exact"]:
        if r in rc:
            a.barh(cats, rc[r], left=left, color=ROUTE_C[r], label=config.SAMPLE_LABELS[r], height=0.62,
                   edgecolor=SURF, linewidth=1.5)
            left += rc[r].to_numpy()
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    a.set_title("RQ3 · Where the router answered each query")
    a.set_xlabel("query instances")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=4, fontsize=8.5)
    bad = q.groupby("category")[["router_groups_bad", "always1_groups_bad"]].sum().reindex(cats)
    bad = bad.reset_index().melt("category", var_name="series", value_name="groups")
    grouped_hbar(b, bad, "category", ["router_groups_bad", "always1_groups_bad"], "groups",
                 {"router_groups_bad": BLUE, "always1_groups_bad": ORANGE},
                 {"router_groups_bad": "Router", "always1_groups_bad": "Always 1% sample"})
    for i, c in enumerate(cats):
        v = int(q[q.category == c]["router_groups_bad"].sum())
        b.text(max(v, 0) + 15, i - 0.2, str(v), va="center", color=INK, fontsize=8.5)
    b.set_title("Groups over the ±5% limit or missing")
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
    fig.tight_layout()
    save(fig, "rq3_routing_and_safety.png")

    # Latency of templates the router answered from samples
    t = q.groupby("template").agg(exact=("exact_ms", "median"), cold=("router_ms", "median"),
                                  warm=("router_warm_ms", "median"), appr=("approximate", "mean")).reset_index()
    t = t[t["appr"] > 0.5]
    t["label"] = t["template"] + "  " + t["template"].map(TITLES)
    m = t.melt(["label"], ["exact", "cold", "warm"], var_name="series", value_name="ms")
    fig, ax = plt.subplots(figsize=(10, 4.4))
    grouped_hbar(ax, m, "label", ["exact", "cold", "warm"], "ms", {"exact": GREY, "cold": BLUE, "warm": AQUA},
                 {"exact": "Exact (full table)", "cold": "Router, cold prediction",
                  "warm": "Router, reused prediction"})
    ax.set_xlabel("median latency (ms)")
    ax.set_title("RQ3 · Latency of queries the router answered from samples")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=3)
    fig.tight_layout()
    save(fig, "rq3_latency.png")

    # Error limit sensitivity
    s = pd.read_csv(RES / "rq3_sensitivity.csv").groupby("limit")["approximate"].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(range(len(s)), s.values, marker="o", color=BLUE, lw=2, ms=7, markeredgecolor=SURF)
    for i, v in enumerate(s.values):
        ax.text(i, v + 0.03, f"{v:.0%}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(s)), [f"±{x:.0%}" for x in s.index])
    ax.set_ylim(0, max(0.6, s.max() + 0.12))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("error limit")
    ax.set_title("Share of the workload answered from samples")
    fig.tight_layout()
    save(fig, "rq3_sensitivity.png")


if __name__ == "__main__":
    rq1()
    rq2()
    rq3()
    print("Charts done")
