# Describes a dashboard query and writes its SQL
#
# A panel is described by a QuerySpec (aggregates, GROUP BY, filters, ORDER BY and LIMIT)
#   exact_sql()   plain SQL on the full trips table
#   approx_sql()  SQL on a sample that returns the estimate and its 95% interval per group
#
# Horvitz Thompson estimators (row weight w = 1/pi)
#   COUNT     estimate sum(w)                  variance sum(w(w-1))
#   SUM(y)    estimate sum(w y)                variance sum(w(w-1) y^2)
#   AVG(y)    estimate R = sum(w y) / sum(w)   variance sum(w(w-1)(y - R)^2) / sum(w)^2
# 95% interval = estimate +/- 1.96 sqrt(variance)
# A stratum kept whole has pi = 1, so w(w-1) = 0 and the answer is exact
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import config

SUPPORTED_APPROX = {"COUNT", "SUM", "AVG"}


@dataclass(frozen=True)
class Agg:
    func: str                 # COUNT SUM AVG MIN MAX COUNT_DISTINCT MEDIAN QUANTILE
    col: str | None
    alias: str

    def exact_sql(self) -> str:
        f = self.func.upper()
        if f == "COUNT":
            return f"count(*) AS {self.alias}"
        if f == "COUNT_DISTINCT":
            return f"count(DISTINCT {self.col}) AS {self.alias}"
        if f == "QUANTILE":
            return f"quantile_cont({self.col}, 0.9) AS {self.alias}"
        return f"{f.lower()}({self.col}) AS {self.alias}"

    @property
    def label(self) -> str:
        return f"{self.func}({self.col or '*'})"


@dataclass(frozen=True)
class Filter:
    col: str
    op: str                   # = IN BETWEEN > >= < <=
    value: Any

    def sql(self) -> str:
        v = self.value
        q = lambda x: f"'{x}'" if isinstance(x, str) else str(x)
        if self.op == "IN":
            return f"{self.col} IN ({', '.join(q(x) for x in v)})"
        if self.op == "BETWEEN":
            return f"{self.col} BETWEEN {q(v[0])} AND {q(v[1])}"
        return f"{self.col} {self.op} {q(v)}"


@dataclass
class QuerySpec:
    name: str
    title: str = ""
    aggs: list[Agg] = field(default_factory=list)
    group_by: list[str] = field(default_factory=list)
    filters: list[Filter] = field(default_factory=list)
    order_by: str | None = None
    descending: bool = True
    limit: int | None = None
    raw_columns: list[str] | None = None     # set means a raw extract with no aggregates
    template: str = ""                       # workload template id
    category: str = ""

    # Helpers
    def where_sql(self) -> str:
        return ("WHERE " + " AND ".join(f.sql() for f in self.filters)) if self.filters else ""

    def dims(self) -> set[str]:
        return set(self.group_by) | {f.col for f in self.filters}

    def measures(self) -> set[str]:
        return {a.col for a in self.aggs if a.col}

    def _order_limit(self) -> str:
        s = ""
        if self.order_by:
            s += f" ORDER BY {self.order_by} {'DESC' if self.descending else 'ASC'}"
        elif self.group_by:
            s += " ORDER BY " + ", ".join(self.group_by)
        if self.limit:
            s += f" LIMIT {self.limit}"
        return s

    # SQL
    def exact_sql(self, table: str = "trips") -> str:
        if self.raw_columns:
            return (f"SELECT {', '.join(self.raw_columns)} FROM {table} {self.where_sql()}"
                    + self._order_limit())
        sel = list(self.group_by) + [a.exact_sql() for a in self.aggs] + ["count(*) AS _n"]
        gb = f" GROUP BY {', '.join(self.group_by)}" if self.group_by else ""
        return f"SELECT {', '.join(sel)} FROM {table} {self.where_sql()}{gb}" + self._order_limit()

    def approx_sql(self, table: str, z: float = config.Z_95) -> str:
        # Returns per group the estimate, the 95% interval, the relative bound of every
        # aggregate and _n (number of sampled rows). All arithmetic runs inside DuckDB
        parts = list(self.group_by) + ["count(*) AS _n", "sum(w) AS _W", "sum(w*(w-1)) AS _KW"]
        for m in sorted(self.measures()):
            parts += [f"sum(w*{m}) AS _S_{m}", f"sum(w*(w-1)*{m}) AS _KS_{m}",
                      f"sum(w*(w-1)*{m}*{m}) AS _KQ_{m}"]
        gb = f" GROUP BY {', '.join(self.group_by)}" if self.group_by else ""
        inner = f"SELECT {', '.join(parts)} FROM {table} {self.where_sql()}{gb}"
        mid = list(self.group_by) + ["_n", "(_KW = 0) AS _whole"]
        for a in self.aggs:
            f, c, al = a.func.upper(), a.col, a.alias
            if f == "COUNT":
                est, var = "_W", "_KW"
            elif f == "SUM":
                est, var = f"_S_{c}", f"_KQ_{c}"
            elif f == "AVG":
                est = f"(_S_{c} / _W)"
                var = (f"greatest(0, (_KQ_{c} - 2*{est}*_KS_{c} + {est}*{est}*_KW) / (_W*_W))")
            else:
                raise ValueError(f"{f} has no sample estimator")
            mid += [f"{est} AS {al}", f"{z} * sqrt({var}) AS {al}__h"]
        outer = list(self.group_by) + ["_n", "_whole"]
        for a in self.aggs:
            al = a.alias
            outer += [al, f"{al} - {al}__h AS {al}_lo", f"{al} + {al}__h AS {al}_hi",
                      f"CASE WHEN {al}__h = 0 THEN 0.0 ELSE {al}__h / abs({al}) END AS {al}_rel"]
        return (f"WITH p AS ({inner}), e AS (SELECT {', '.join(mid)} FROM p) "
                f"SELECT {', '.join(outer)} FROM e")

    def is_aggregate(self) -> bool:
        return not self.raw_columns and bool(self.aggs)


def order_and_limit(spec: QuerySpec, df: pd.DataFrame) -> pd.DataFrame:
    if spec.order_by and spec.order_by in df.columns:
        df = df.sort_values(spec.order_by, ascending=not spec.descending)
    elif spec.group_by:
        df = df.sort_values(list(spec.group_by))
    if spec.limit:
        df = df.head(spec.limit)
    return df.reset_index(drop=True)
