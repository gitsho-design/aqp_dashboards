# Dashboard workload: 20 query templates in 6 categories
# Templates with a month run once per month, so the full workload is 130 query instances
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .query import Agg, Filter, QuerySpec

C1, C2, C3, C4, C5, C6 = ("Monthly summary", "Regional breakdown", "Narrow filter",
                          "Time trend", "Complex metric", "Raw export")

COUNT = Agg("COUNT", None, "trips")
REVENUE = Agg("SUM", "total_amount", "revenue")


@dataclass
class Template:
    tid: str
    category: str
    title: str
    monthly: bool
    build: Callable[[int | None], QuerySpec]

    def instances(self, months: list[int]) -> list[QuerySpec]:
        params = months if self.monthly else [None]
        out = []
        for p in params:
            q = self.build(p)
            q.template, q.category = self.tid, self.category
            q.name = f"{self.tid}" + (f"[m={p}]" if p is not None else "")
            q.title = self.title + (f" (month {p})" if p is not None else "")
            out.append(q)
        return out


def _m(m):
    return [Filter("month", "=", m)]


TEMPLATES: list[Template] = [
    # 1. Monthly summary (KPI tiles)
    Template("T01", C1, "KPI tiles: trips, revenue, avg fare, avg tip", True,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE, Agg("AVG", "fare_amount", "avg_fare"),
                                           Agg("AVG", "tip_amount", "avg_tip")], filters=_m(m))),
    Template("T02", C1, "Revenue and trips by month", False,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE], group_by=["month"])),
    Template("T03", C1, "Average fare and distance by month", False,
             lambda m: QuerySpec("", aggs=[Agg("AVG", "fare_amount", "avg_fare"),
                                           Agg("AVG", "trip_distance", "avg_distance")], group_by=["month"])),
    # 2. Regional breakdown
    Template("T04", C2, "Revenue by pickup borough", True,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE], group_by=["pu_borough"], filters=_m(m))),
    Template("T05", C2, "Trips by borough x payment type", True,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE], group_by=["pu_borough", "payment_type"],
                                 filters=_m(m))),
    Template("T06", C2, "Average tip by pickup borough", False,
             lambda m: QuerySpec("", aggs=[Agg("AVG", "tip_amount", "avg_tip")], group_by=["pu_borough"])),
    Template("T07", C2, "Top 10 Manhattan pickup zones by revenue", True,
             lambda m: QuerySpec("", aggs=[REVENUE], group_by=["pu_location_id"],
                                 filters=_m(m) + [Filter("pu_borough", "=", "Manhattan")],
                                 order_by="revenue", limit=10)),
    # 3. Narrow filter (rare groups and selective filters)
    Template("T08", C3, "Staten Island pickups: trips and revenue", True,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE],
                                 filters=_m(m) + [Filter("pu_borough", "=", "Staten Island")])),
    Template("T09", C3, "Newark Airport (EWR) pickups by month", False,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE, Agg("AVG", "fare_amount", "avg_fare")],
                                 group_by=["month"], filters=[Filter("pu_borough", "=", "EWR")])),
    Template("T10", C3, "Disputed payments by month", False,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE], group_by=["month"],
                                 filters=[Filter("payment_type", "=", 4)])),
    Template("T11", C3, "Long trips (over 20 miles) by pickup borough", False,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE], group_by=["pu_borough"],
                                 filters=[Filter("trip_distance", ">", 20)])),
    Template("T12", C3, "Big tips ($20 or more) by month", False,
             lambda m: QuerySpec("", aggs=[COUNT, Agg("AVG", "tip_amount", "avg_tip")], group_by=["month"],
                                 filters=[Filter("tip_amount", ">=", 20)])),
    # 4. Time trend
    Template("T13", C4, "Trips by hour of day", True,
             lambda m: QuerySpec("", aggs=[COUNT], group_by=["hour"], filters=_m(m))),
    Template("T14", C4, "Revenue by day of week", False,
             lambda m: QuerySpec("", aggs=[REVENUE, Agg("AVG", "total_amount", "avg_total")],
                                 group_by=["dow"])),
    Template("T15", C4, "Daily trips and revenue", True,
             lambda m: QuerySpec("", aggs=[COUNT, REVENUE], group_by=["pickup_date"], filters=_m(m))),
    Template("T16", C4, "Average distance by hour of day", False,
             lambda m: QuerySpec("", aggs=[Agg("AVG", "trip_distance", "avg_distance")], group_by=["hour"])),
    # 5. Complex metric (always exact)
    Template("T17", C5, "Min and max fare by borough", True,
             lambda m: QuerySpec("", aggs=[Agg("MIN", "fare_amount", "min_fare"),
                                           Agg("MAX", "fare_amount", "max_fare")],
                                 group_by=["pu_borough"], filters=_m(m))),
    Template("T18", C5, "Distinct pickup zones per month", False,
             lambda m: QuerySpec("", aggs=[Agg("COUNT_DISTINCT", "pu_location_id", "zones_served")],
                                 group_by=["month"])),
    Template("T19", C5, "Median tip by payment type", True,
             lambda m: QuerySpec("", aggs=[Agg("MEDIAN", "tip_amount", "median_tip")],
                                 group_by=["payment_type"], filters=_m(m))),
    # 6. Raw export (always exact)
    Template("T20", C6, "Latest 100 Staten Island trips", True,
             lambda m: QuerySpec("", raw_columns=["pickup_ts", "pu_location_id", "do_location_id",
                                                  "trip_distance", "fare_amount", "tip_amount", "total_amount"],
                                 filters=_m(m) + [Filter("pu_borough", "=", "Staten Island")],
                                 order_by="pickup_ts", limit=100)),
]


def workload(months: list[int] | None = None) -> list[QuerySpec]:
    months = months or list(range(1, 13))
    out = []
    for t in TEMPLATES:
        out += t.instances(months)
    return out
