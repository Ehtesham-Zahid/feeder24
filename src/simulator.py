"""Exact replay of the Task C cost rules.

Rules (from the problem statement):
 1. every hour a feeder is off costs real_demand * priority_weight
 2. if feeders left on at a station draw more than available_mw, the station
    breaker opens: every feeder on the station loses the hour and is charged (rule 1)
 3. pick-up: a feeder returning after k consecutive shed hours draws
    demand * (1 + 0.12 * min(k, 3)) in its first hour back; counts towards rule 2.
    Only shed hours count towards k (an overload hour does not)
 4. critical feeders cannot be shed: instruction ignored, 30 per hour charged
 5. > 6 shed hours in the day: 15 per extra hour
 6. > 2 consecutive shed hours: 15 per extra hour
Assumption: hours 5/6 count instructed (effective) shed hours, not overload hours,
and every target day starts with k = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def replay_station_day(demand: np.ndarray, shed: np.ndarray, supply: np.ndarray,
                       weight: np.ndarray, critical: np.ndarray) -> dict:
    """demand, shed: (n_feeders, 24); supply: (24,); weight, critical: (n_feeders,)."""
    n, H = demand.shape
    crit = critical.astype(bool)
    eff = shed.astype(bool) & ~crit[:, None]
    k = np.zeros(n, dtype=int)
    unserved = np.zeros(H)
    overload = np.zeros(H, dtype=bool)
    draw_h = np.zeros(H)
    for h in range(H):
        on = ~eff[:, h]
        draw = float(np.sum(demand[on, h] * (1 + C.PICKUP_PER_HOUR * np.minimum(k[on], C.PICKUP_K_CAP))))
        draw_h[h] = draw
        if draw > supply[h] + 1e-9:
            overload[h] = True
            unserved[h] = float(np.sum(demand[:, h] * weight))
        else:
            unserved[h] = float(np.sum(demand[eff[:, h], h] * weight[eff[:, h]]))
        k = np.where(eff[:, h], k + 1, 0)
    crit_pen = C.CRITICAL_SHED_PENALTY * float(np.sum(shed.astype(bool) & crit[:, None]))
    daily = np.maximum(eff.sum(axis=1) - C.DAILY_LIMIT_HOURS, 0)
    consec = 0
    for i in range(n):
        run = 0
        for h in range(H):
            run = run + 1 if eff[i, h] else 0
            if run > C.MAX_CONSECUTIVE:
                consec += 1
    return {
        "unserved": float(unserved.sum()),
        "overload_hours": int(overload.sum()),
        "overload_cost": float(unserved[overload].sum()),
        "critical_penalty": crit_pen,
        "daily_penalty": C.DAILY_LIMIT_PENALTY * float(daily.sum()),
        "consecutive_penalty": C.CONSECUTIVE_PENALTY * float(consec),
        "total": float(unserved.sum()) + crit_pen + C.DAILY_LIMIT_PENALTY * float(daily.sum())
        + C.CONSECUTIVE_PENALTY * float(consec),
        "hourly_unserved": unserved, "hourly_overload": overload, "hourly_draw": draw_h,
    }


def replay(plan: pd.DataFrame, truth: pd.DataFrame, supply: pd.DataFrame, feeders: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """plan: group, feeder_id, date, hour, shed ; truth: group, feeder_id, date, hour, demand_mw;
    supply: group, grid_station, date, hour, available_mw. Returns total cost and per station-day breakdown."""
    f = feeders.set_index("feeder_id")
    df = plan.merge(truth, on=["group", "feeder_id", "date", "hour"], how="left")
    df["grid_station"] = df["feeder_id"].map(f["grid_station"])
    rows = []
    sup = supply.set_index(["group", "grid_station", "date", "hour"])["available_mw"]
    for (g, st, d), part in df.groupby(["group", "grid_station", "date"]):
        fids = sorted(part["feeder_id"].unique())
        dem = part.pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(index=fids, columns=range(24)).fillna(0).values
        sh = part.pivot(index="feeder_id", columns="hour", values="shed").reindex(index=fids, columns=range(24)).fillna(0).values
        s = np.array([sup.get((g, st, d, hh), np.inf) for hh in range(24)])
        r = replay_station_day(dem, sh, s, f.loc[fids, "priority_weight"].values, f.loc[fids, "critical"].values)
        rows.append({"group": g, "grid_station": st, "date": d, **{k: v for k, v in r.items() if not k.startswith("hourly")}})
    out = pd.DataFrame(rows)
    return float(out["total"].sum()) if len(out) else 0.0, out
