# Compares an approximate answer with the exact one, group by group
from __future__ import annotations

import numpy as np
import pandas as pd

from .query import QuerySpec
from .router import _key

APPROX_FUNCS = {"COUNT", "SUM", "AVG"}


def compare(spec: QuerySpec, exact: pd.DataFrame, est: pd.DataFrame, limit: float) -> pd.DataFrame:
    # One row per group and aggregate of the exact answer with
    # the true value, the estimate, the actual relative error, the reported 95% bound,
    # whether the interval covers the truth, whether the group is missing,
    # and whether it is bad (missing or error over the limit)
    gb = list(spec.group_by)
    ex = exact.copy()
    ex["_key"] = _key(ex, gb) if gb else "(all)"
    es = est.copy()
    es["_key"] = _key(es, gb) if gb else "(all)"
    es_idx = es.drop_duplicates("_key").set_index("_key")
    rows = []
    for _, r in ex.iterrows():
        k = r["_key"]
        present = k in es_idx.index
        for a in spec.aggs:
            if a.func.upper() not in APPROX_FUNCS:
                continue
            true = float(r[a.alias])
            if present:
                e = es_idx.loc[k]
                val, lo, hi, rel = (float(e[a.alias]), float(e[f"{a.alias}_lo"]),
                                    float(e[f"{a.alias}_hi"]), float(e[f"{a.alias}_rel"]))
                n = int(e["_n"])
                err = abs(val - true) / abs(true) if true != 0 else (0.0 if val == 0 else np.inf)
                covered = lo - 1e-9 * max(1, abs(true)) <= true <= hi + 1e-9 * max(1, abs(true))
            else:
                val = lo = hi = rel = np.nan
                n, err, covered = 0, np.inf, False
            rows.append({"group": k, "agg": a.func.upper(), "measure": a.alias, "N": int(r["_n"]),
                         "n_sample": n, "true": true, "estimate": val, "lo": lo, "hi": hi,
                         "rel_error": err, "rel_bound": rel, "covered": covered, "missing": not present,
                         "over_limit": (not present) or err > limit})
    cols = ["group", "agg", "measure", "N", "n_sample", "true", "estimate", "lo", "hi", "rel_error",
            "rel_bound", "covered", "missing", "over_limit"]
    return pd.DataFrame(rows, columns=cols)
