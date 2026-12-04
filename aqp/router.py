# The router decides for each query whether to answer from a sample or the full table
#
# Rules, checked in order (every decision is logged with its reason)
#   1. Raw extracts            no aggregate in the SQL, run exact
#   2. Unsupported aggregates  MIN, MAX, COUNT DISTINCT, MEDIAN and similar, run exact
#   3. Prediction              the catalog gives the expected sampled rows and the expected
#                              95% relative error per group for every sample
#                              samples predicted to fail are skipped
#   4. Run and verify          the cheapest sample predicted to pass is run
#                              the answer is accepted only if every expected group is present,
#                              has at least 30 sampled rows (or was kept whole by the stratified
#                              sample) and every 95% relative bound is within the error limit
#   5. Escalate                verification failed: large failing groups go to the 5% sample,
#                              rare failing groups go to the stratified sample
#   6. Exact fallback          no sample passes, run on the full table and show the reason
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import config
from .query import QuerySpec, order_and_limit

# Catalog cubes, smallest first. The router uses the first one that covers the query
CATALOGS = {
    "catalog_hour": {"month", "hour", "pu_borough", "payment_type"},
    "catalog_day": {"pickup_date", "month", "dow", "pu_borough", "payment_type"},
    "catalog_zone": {"month", "pu_location_id", "pu_borough", "payment_type"},
}
STRATA = list(config.STRAT_COLUMNS)

_AGG_RE = re.compile(r"\b(count|sum|avg|min|max|median|quantile\w*|percentile\w*|mode)\s*\(", re.I)
_UNSUPPORTED_RE = re.compile(
    r"\b(min|max|median|quantile\w*|percentile\w*|mode|stddev\w*|var\w*)\s*\(|count\s*\(\s*distinct", re.I)


# SQL inspection
def sql_has_aggregate(sql: str) -> bool:
    return bool(_AGG_RE.search(sql))


def sql_unsupported_aggregates(sql: str) -> list[str]:
    found = []
    for m in _UNSUPPORTED_RE.finditer(sql):
        found.append("COUNT(DISTINCT)" if m.group(1) is None else m.group(1).upper())
    return sorted(set(found))


# Result of one routed query
@dataclass
class RouteResult:
    query: str
    route: str                      # sample table name or "exact"
    rule: str                       # rule that produced the final answer
    reason: str                     # short explanation shown on the dashboard
    df: pd.DataFrame
    approximate: bool
    error_limit: float
    attempts: list[dict] = field(default_factory=list)
    predict_ms: float = 0.0
    exec_ms: float = 0.0
    total_ms: float = 0.0
    max_rel_bound: float = 0.0
    sql: str = ""

    def log_record(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "df"}
        d["time"] = datetime.now().isoformat(timespec="seconds")
        d["groups"] = int(len(self.df))
        return d


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.strftime("%Y-%m-%d") if (v.hour, v.minute, v.second) == (0, 0, 0) else str(v)
    return str(v)


def _key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    # Group key that matches across types (105, 105.0 and np.int16(105) give the same key)
    if not cols:
        return pd.Series(["(all)"] * len(df), index=df.index)
    return pd.Series([" | ".join(_fmt(v) for v in row) for row in df[cols].itertuples(index=False)],
                     index=df.index, dtype=object)


# Router
class Router:
    def __init__(self, con: duckdb.DuckDBPyConnection, error_limit: float = config.DEFAULT_ERROR_LIMIT,
                 min_rows: int = config.MIN_GROUP_ROWS, log_path: Path | None = None,
                 samples: list[str] | None = None, cache_predictions: bool = False):
        self.con = con
        self.cache_predictions = cache_predictions
        self._pred_cache: dict = {}
        self.error_limit = error_limit
        self.min_rows = min_rows
        self.log_path = log_path
        self.samples = samples or list(config.SAMPLE_ORDER)
        self.uniform_pi = {t: round(r * config.HASH_SCALE) / config.HASH_SCALE
                           for t, (r, _) in config.UNIFORM_SAMPLES.items()}
        self.strata = con.execute(f"SELECT {', '.join(STRATA)}, pi FROM strata_rates").df()

    # Execution
    def _timed(self, sql: str) -> tuple[pd.DataFrame, float]:
        t = time.perf_counter()
        df = self.con.execute(sql).df()
        return df, (time.perf_counter() - t) * 1000

    def run_exact(self, spec: QuerySpec) -> tuple[pd.DataFrame, float]:
        df, ms = self._timed(spec.exact_sql("trips"))
        # Same columns as an approximate answer
        for a in spec.aggs:
            if a.func.upper() in ("COUNT", "SUM", "AVG"):
                df[f"{a.alias}_lo"] = df[a.alias]
                df[f"{a.alias}_hi"] = df[a.alias]
                df[f"{a.alias}_rel"] = 0.0
        return df, ms

    def run_sample(self, spec: QuerySpec, table: str) -> tuple[pd.DataFrame, float]:
        return self._timed(spec.approx_sql(table))

    # Rule 3: prediction
    def _prediction_sql(self, spec: QuerySpec) -> tuple[str, str]:
        # One scan of the smallest catalog cube that covers the query
        # Per group it returns the population sums N, S and Q (enough for the uniform samples)
        # and the same sums weighted by the stratified sample's (1 - pi) / pi
        gb = list(spec.group_by)
        meas = sorted(spec.measures())
        source = next((c for c, cols in CATALOGS.items() if spec.dims() <= cols), None)
        if source:
            frm, n, sm, qm, k, pi = f"{source} {spec.where_sql()}", "N", "s_{m}", "q_{m}", "k_strat", "pi_strat"
        else:
            # Not covered by the catalog (for example a filter on trip_distance)
            # The same sums are estimated from the 1% sample, as a pilot like PilotDB
            source = "pilot (1% sample)"
            where = spec.where_sql()
            frm = (f"(SELECT t.*, r.pi AS pi_strat, (1 - r.pi) / r.pi AS k_strat FROM sample_1pct t "
                   f"JOIN strata_rates r USING ({', '.join(STRATA)}) {where}) AS t")
            n, sm, qm, k, pi = "w", "w*{m}", "w*{m}*{m}", "k_strat", "pi_strat"
        cols = list(gb) + [f"sum({n}) AS N", f"sum({n}*{pi}) AS NPI_s", f"sum({n}*{k}) AS KN_s"]
        for m in meas:
            s_, q_ = sm.format(m=m), qm.format(m=m)
            cols += [f"sum({s_}) AS S_{m}", f"sum({q_}) AS Q_{m}",
                     f"sum({s_}*{k}) AS KS_{m}_s", f"sum({q_}*{k}) AS KQ_{m}_s"]
        gbs = f" GROUP BY {', '.join(gb)}" if gb else ""
        return f"SELECT {', '.join(cols)} FROM {frm}{gbs} HAVING sum({n}) > 0", source

    def predict(self, spec: QuerySpec, error_limit: float) -> tuple[dict, pd.DataFrame, str]:
        sql, source = self._prediction_sql(spec)
        d = self.con.execute(sql).df()
        gb = list(spec.group_by)
        groups = d[gb + ["N"]]
        N = d["N"].to_numpy(dtype=float)
        out = {}
        for s in self.samples:
            if d.empty:
                out[s] = {"pass": False, "why": "no matching rows", "pred_max_rel": 0.0, "pred_min_rows": 0.0}
                continue
            if s in self.uniform_pi:
                p = self.uniform_pi[s]
                kc = (1 - p) / p
                n_exp, KN = N * p, N * kc
                KS = {m: d[f"S_{m}"].to_numpy(float) * kc for m in spec.measures()}
                KQ = {m: d[f"Q_{m}"].to_numpy(float) * kc for m in spec.measures()}
            else:
                n_exp, KN = d["NPI_s"].to_numpy(float), d["KN_s"].to_numpy(float)
                KS = {m: d[f"KS_{m}_s"].to_numpy(float) for m in spec.measures()}
                KQ = {m: d[f"KQ_{m}_s"].to_numpy(float) for m in spec.measures()}
            rels = []
            with np.errstate(divide="ignore", invalid="ignore"):
                for a in spec.aggs:
                    f = a.func.upper()
                    if f == "COUNT":
                        val, var = N, KN
                    elif f == "SUM":
                        val, var = d[f"S_{a.col}"].to_numpy(float), KQ[a.col]
                    else:
                        # AVG, linearised ratio
                        val = d[f"S_{a.col}"].to_numpy(float) / N
                        var = np.maximum(0, (KQ[a.col] - 2 * val * KS[a.col] + val * val * KN) / (N * N))
                    rel = np.where(var <= 1e-12 * np.maximum(1, val * val), 0.0,
                                   config.Z_95 * np.sqrt(var) / np.abs(val))
                    rels.append(np.nan_to_num(rel, nan=np.inf))
            rel = np.vstack(rels).T
            i, j = np.unravel_index(int(np.argmax(rel)), rel.shape)
            worst_rel = float(rel[i, j])
            # A group taken whole (every row has pi = 1, so KN = 0) is exact and does not need 30 rows
            # This only happens in the stratified sample
            small = (n_exp < self.min_rows) & (KN > 0)
            if small.any():
                kmin = int(np.argmin(np.where(small, n_exp, np.inf)))
                why = (f"{int(small.sum())} group(s) expect < {self.min_rows} sampled rows "
                       f"(e.g. {self._gname(d.iloc[kmin], gb)}: {n_exp[kmin]:.1f})")
            elif worst_rel > error_limit:
                why = (f"predicted error {spec.aggs[j].label} for {self._gname(d.iloc[i], gb)} "
                       f"±{worst_rel:.1%} > {error_limit:.0%}")
            else:
                why = f"predicted max error ±{worst_rel:.1%}, min {n_exp.min():.0f} rows per group"
            out[s] = {"pass": bool(not small.any() and worst_rel <= error_limit), "why": why,
                      "pred_max_rel": worst_rel, "pred_min_rows": float(n_exp.min())}
        return out, groups, source

    @staticmethod
    def _gname(row, gb) -> str:
        if not gb:
            return "(all)"
        return " / ".join(_fmt(row[c]) for c in gb)

    # Rule 4: verify
    def verify(self, spec: QuerySpec, df: pd.DataFrame, expected: pd.DataFrame,
               error_limit: float) -> tuple[bool, str, pd.DataFrame]:
        gb = list(spec.group_by)
        exp_keys = set(_key(expected, gb)) if gb else {"(all)"}
        got = df.copy()
        got["_key"] = _key(got, gb) if gb else "(all)"
        missing = exp_keys - set(got["_key"])
        rel_cols = [f"{a.alias}_rel" for a in spec.aggs]
        got["_maxrel"] = got[rel_cols].max(axis=1) if rel_cols else 0
        whole = got["_whole"].astype(bool) if "_whole" in got else False
        bad = got[((got["_n"] < self.min_rows) & ~whole) | (got["_maxrel"] > error_limit)]
        if missing:
            return False, f"{len(missing)} expected group(s) missing (e.g. {sorted(missing)[0]})", bad
        if not bad.empty:
            r = bad.sort_values("_maxrel", ascending=False).iloc[0]
            return False, (f"{len(bad)} group(s) fail (e.g. {r['_key']}: {int(r['_n'])} rows, "
                           f"±{r['_maxrel']:.1%})"), bad
        return True, f"all {len(got)} group(s) verified, max ±{got['_maxrel'].max():.2%}", bad

    # Main entry
    def run(self, spec: QuerySpec, error_limit: float | None = None) -> RouteResult:
        lim = self.error_limit if error_limit is None else error_limit
        t_all = time.perf_counter()
        sql = spec.exact_sql()

        # Rule 1: raw extracts
        if spec.raw_columns or not sql_has_aggregate(sql):
            df, ms = self.run_exact(spec)
            return self._done(spec, "exact", "Rule 1", "raw extract: a sample cannot return rows it "
                              "does not contain", df, lim, [], 0, ms, t_all, sql)
        # Rule 2: unsupported aggregates
        bad = sql_unsupported_aggregates(sql)
        if bad:
            df, ms = self.run_exact(spec)
            return self._done(spec, "exact", "Rule 2", f"{', '.join(bad)} has no reliable sample "
                              "error bound", df, lim, [], 0, ms, t_all, sql)

        # Rule 3: prediction before execution
        # The catalog never changes, so a prediction can be reused when the dashboard
        # runs the same query again (refresh). Cold runs pay the full cost
        t = time.perf_counter()
        ck = (sql, lim)
        if self.cache_predictions and ck in self._pred_cache:
            pred, expected, source = self._pred_cache[ck]
        else:
            pred, expected, source = self.predict(spec, lim)
            if self.cache_predictions:
                self._pred_cache[ck] = (pred, expected, source)
        predict_ms = (time.perf_counter() - t) * 1000
        attempts = [{"sample": s, "stage": "predict", "pass": p["pass"], "why": p["why"],
                     "source": source} for s, p in pred.items()]
        if len(expected) == 0:
            df, ms = self.run_exact(spec)
            return self._done(spec, "exact", "Rule 6", "catalog predicts no matching rows", df, lim,
                              attempts, predict_ms, ms, t_all, sql)
        candidates = [s for s in self.samples if pred[s]["pass"]]
        exec_ms = 0.0
        tried: list[str] = []
        current = candidates[0] if candidates else None

        while current:
            # Rule 4: run and verify
            df, ms = self.run_sample(spec, current)
            exec_ms += ms
            tried.append(current)
            ok, why, bad_groups = self.verify(spec, df, expected, lim)
            attempts.append({"sample": current, "stage": "verify", "pass": ok, "why": why, "ms": round(ms, 2)})
            if ok:
                rule = "Rule 4" if len(tried) == 1 else "Rule 5"
                reason = f"answered from {config.SAMPLE_LABELS[current]}: {why}"
                return self._done(spec, current, rule, reason, order_and_limit(spec, df), lim,
                                  attempts, predict_ms, exec_ms, t_all, sql, approximate=True)
            current = self._escalate(spec, pred, tried, bad_groups, expected, attempts)

        # Rule 6: exact fallback
        df, ms = self.run_exact(spec)
        exec_ms += ms
        if not candidates:
            reason = "no sample predicted to pass | " + " | ".join(
                f"{config.SAMPLE_LABELS[s].split(' sample')[0]}: {pred[s]['why']}" for s in self.samples)
        else:
            reason = "every candidate sample failed verification"
        return self._done(spec, "exact", "Rule 6", reason, df, lim, attempts, predict_ms, exec_ms, t_all, sql)

    def _escalate(self, spec, pred, tried, bad_groups, expected, attempts) -> str | None:
        # Rule 5: large failing groups go to the 5% sample, rare failing groups go to the stratified sample
        left = [s for s in self.samples if s not in tried and pred[s]["pass"]]
        if not left:
            return None
        gb = list(spec.group_by)
        rare = False
        if gb and not bad_groups.empty:
            exp = expected.copy()
            exp["_key"] = _key(exp, gb)
            n_bad = exp[exp["_key"].isin(bad_groups["_key"])]["N"]
            # Rare means the group would still have fewer than 30 rows in the 5% sample
            rare = bool(len(n_bad)) and float(n_bad.min()) * 0.05 < self.min_rows
        nxt = "sample_strat" if (rare and "sample_strat" in left) else left[0]
        attempts.append({"sample": nxt, "stage": "escalate", "pass": None,
                         "why": "failing groups are rare, use the stratified sample" if nxt == "sample_strat"
                         else "failing groups are large, use a bigger sample"})
        return nxt

    def _done(self, spec, route, rule, reason, df, lim, attempts, predict_ms, exec_ms, t_all, sql,
              approximate=False) -> RouteResult:
        if route == "exact":
            df = order_and_limit(spec, df) if not spec.raw_columns else df
        rel_cols = [c for c in df.columns if c.endswith("_rel")]
        res = RouteResult(
            query=spec.name, route=route, rule=rule, reason=reason, df=df, approximate=approximate,
            error_limit=lim, attempts=attempts, predict_ms=round(predict_ms, 2),
            exec_ms=round(exec_ms, 2), total_ms=round((time.perf_counter() - t_all) * 1000, 2),
            max_rel_bound=float(df[rel_cols].max().max()) if (rel_cols and len(df)) else 0.0, sql=sql)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(res.log_record(), default=str) + "\n")
        return res
