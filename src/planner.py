"""Task C: optimal shedding plan via mixed-integer linear programming (scipy/HiGHS).

For each (window, grid station, day) we solve

  minimise   sum_f,h  w_f * d_fh * x_fh                (expected unserved cost)
           + sum_h    O_h * o_h                        (breaker trip: whole station lost)
           + 15 * (daily excess + consecutive excess)  (soft rules 5 and 6)
  s.t.       sum_f (1+m) d_fh (1 - x_fh)
           + sum_f 0.12 (1+m) d_fh (e1+e2+e3)_fh       (pick-up after shedding)
           <= S_h + M o_h
             e1_fh >= x_f,h-1 - x_fh                     (back after >= 1 shed hour)
             e2_fh >= x_f,h-1 + x_f,h-2 - 1 - x_fh       (back after >= 2)
             e3_fh >= x_f,h-1 + x_f,h-2 + x_f,h-3 - 2 - x_fh  (back after 3, cap)
             sum_h x_fh - u_f <= 6
             x_fh + x_f,h+1 + x_f,h+2 - v_fh <= 2
  critical feeders are never shed (not even variables).

m is the safety margin on the forecast, tuned by replaying plans on validation days.
A greedy fallback is used if the solver fails.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from . import config as C
from .simulator import replay_station_day

MARGIN_LAYER_PENALTY = 0.25   # validated on 2 independent day sets (0.1 and 0.5 both worse)


def plan_station_day(pred: np.ndarray, supply: np.ndarray, weight: np.ndarray, critical: np.ndarray,
                     margin: float = 0.05, time_limit: float = 2.0, buffer_penalty: float | None = None) -> np.ndarray:
    """pred: (n, 24) forecast demand. Returns shed matrix (n, 24) of 0/1."""
    n, H = pred.shape
    crit = critical.astype(bool)
    dm = pred * (1 + margin)
    nc = np.where(~crit)[0]
    shed = np.zeros((n, H), dtype=int)
    total_need = dm.sum(axis=0)
    if np.all(total_need <= supply + 1e-9) or len(nc) == 0:
        return shed
    m = len(nc)
    # variable layout
    nx = m * H
    ix = lambda j, h: j * H + h                       # x
    ie = lambda r, j, h: nx * (1 + r) + j * H + h     # e1,e2,e3 (r=0..2)
    iv = lambda j, h: 4 * nx + j * H + h              # v (consecutive excess)
    iu = lambda j: 5 * nx + j                         # u (daily excess)
    io = lambda h: 5 * nx + m + h                     # o  (margin layer violated)
    io0 = lambda h: 5 * nx + m + H + h                # o0 (point forecast violated -> breaker trip)
    N = 5 * nx + m + 2 * H

    c = np.zeros(N)
    w = weight[nc]
    for j in range(m):
        for h in range(H):
            c[ix(j, h)] = w[j] * pred[nc[j], h] + 1e-4      # tiny tie-breaker: shed as little as possible
            for r in range(3):
                c[ie(r, j, h)] = 1e-4
            c[iv(j, h)] = C.CONSECUTIVE_PENALTY
        c[iu(j)] = C.DAILY_LIMIT_PENALTY
    station_loss = (pred * weight[:, None]).sum(axis=0)
    for h in range(H):
        # Continuous MW slacks instead of on/off overload binaries (much tighter LP relaxation):
        #  * point layer  (s0): every MW above supply at the point forecast ~ a certain breaker trip
        #  * margin layer (s):  eating into the safety buffer raises the trip probability roughly
        #    linearly, so each MW costs station_loss * 0.5 / buffer_size
        buffer = max(margin * supply[h], 0.5)
        bp = MARGIN_LAYER_PENALTY if buffer_penalty is None else buffer_penalty
        c[io(h)] = bp * station_loss[h] / buffer + 0.01
        c[io0(h)] = station_loss[h] + 1.0

    rows, lo, hi = [], [], []
    A = lil_matrix((2 * H + 3 * nx + m + nx, N))
    r_i = 0
    bigM = dm.sum(axis=0).max() * 1.5 + 10
    for h in range(H):  # capacity
        for j in range(m):
            A[r_i, ix(j, h)] = -dm[nc[j], h]
            for r in range(3):
                A[r_i, ie(r, j, h)] = C.PICKUP_PER_HOUR * dm[nc[j], h]
        A[r_i, io(h)] = -1.0
        lo.append(-np.inf); hi.append(supply[h] - dm[:, h].sum()); r_i += 1
    for h in range(H):  # capacity at the point forecast
        for j in range(m):
            A[r_i, ix(j, h)] = -pred[nc[j], h]
            for r in range(3):
                A[r_i, ie(r, j, h)] = C.PICKUP_PER_HOUR * pred[nc[j], h]
        A[r_i, io0(h)] = -1.0
        lo.append(-np.inf); hi.append(supply[h] - pred[:, h].sum()); r_i += 1
    for j in range(m):  # pick-up indicators
        for h in range(H):
            for r in range(3):
                if h >= r + 1:
                    for q in range(1, r + 2):
                        A[r_i, ix(j, h - q)] = 1
                    A[r_i, ix(j, h)] = -1
                    A[r_i, ie(r, j, h)] = -1
                    lo.append(-np.inf); hi.append(float(r)); r_i += 1
    for j in range(m):  # daily limit (soft)
        for h in range(H):
            A[r_i, ix(j, h)] = 1
        A[r_i, iu(j)] = -1
        lo.append(-np.inf); hi.append(C.DAILY_LIMIT_HOURS); r_i += 1
    for j in range(m):  # consecutive limit (soft)
        for h in range(H - C.MAX_CONSECUTIVE):
            for q in range(C.MAX_CONSECUTIVE + 1):
                A[r_i, ix(j, h + q)] = 1
            A[r_i, iv(j, h)] = -1
            lo.append(-np.inf); hi.append(C.MAX_CONSECUTIVE); r_i += 1
    A = A[:r_i].tocsr()
    integrality = np.zeros(N)
    integrality[:nx] = 1
    ub = np.full(N, np.inf)
    ub[:nx] = 1
    try:
        res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integrality,
                   bounds=Bounds(np.zeros(N), ub), options={"time_limit": time_limit, "disp": False, "mip_rel_gap": 0.01})
        if res.x is None:
            raise RuntimeError(res.message)
        x = np.round(res.x[:nx]).astype(int).reshape(m, H)
        shed[nc] = x
        return shed
    except Exception:
        return greedy_plan(pred, supply, weight, critical, margin)


def greedy_plan(pred, supply, weight, critical, margin=0.05):
    """Fallback: hour by hour, shed cheapest feeders (lowest weight) that are allowed."""
    n, H = pred.shape
    dm = pred * (1 + margin)
    shed = np.zeros((n, H), dtype=int)
    k = np.zeros(n, dtype=int)
    for h in range(H):
        draw = dm[:, h] * (1 + C.PICKUP_PER_HOUR * np.minimum(k, 3))
        excess = draw.sum() - supply[h]
        if excess > 0:
            allowed = [i for i in range(n) if not critical[i] and shed[i].sum() < C.DAILY_LIMIT_HOURS and k[i] < C.MAX_CONSECUTIVE]
            for i in sorted(allowed, key=lambda i: weight[i]):
                if excess <= 0:
                    break
                shed[i, h] = 1
                excess -= draw[i]
        k = np.where(shed[:, h] == 1, k + 1, 0)
    return shed


def _solve_one(args):
    key, fids, P, S, w, crit, margin, tl = args
    return key, fids, plan_station_day(P, S, w, crit, margin, time_limit=tl)


def make_plan(pred_df: pd.DataFrame, supply: pd.DataFrame, feeders: pd.DataFrame, margin: float = 0.05,
              n_jobs: int | None = None, time_limit: float = 2.0) -> pd.DataFrame:
    """pred_df: group, feeder_id, date, hour, demand_mw. Returns pred_df with 'shed' column."""
    import os
    from joblib import Parallel, delayed
    if n_jobs is None:                       # FEEDER_JOBS=1 on small cloud instances (Render free tier)
        n_jobs = int(os.environ.get("FEEDER_JOBS", "-1"))
    f = feeders.set_index("feeder_id")
    df = pred_df.copy()
    df["grid_station"] = df["feeder_id"].map(f["grid_station"])
    sup = supply.set_index(["group", "grid_station", "date", "hour"])["available_mw"]
    jobs = []
    for (g, st, d), part in df.groupby(["group", "grid_station", "date"]):
        fids = sorted(part["feeder_id"].unique())
        P = part.pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(index=fids, columns=range(24)).fillna(0).values
        S = np.array([sup.get((g, st, d, hh), np.nan) for hh in range(24)], dtype=float)
        S = np.where(np.isfinite(S), S, 1e9)
        jobs.append(((g, d), fids, P, S, f.loc[fids, "priority_weight"].values, f.loc[fids, "critical"].values, margin, time_limit))
    if n_jobs == 1 or len(jobs) < 4:
        results = [_solve_one(j) for j in jobs]
    else:
        results = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_solve_one)(j) for j in jobs)
    out = []
    for (g, d), fids, X in results:
        out.append(pd.DataFrame({"group": g, "feeder_id": np.repeat(fids, 24), "date": d,
                                 "hour": np.tile(np.arange(24), len(fids)), "shed": X.reshape(-1)}))
    plan = pd.concat(out, ignore_index=True)
    return df.drop(columns=["grid_station"]).merge(plan, on=["group", "feeder_id", "date", "hour"], how="left").fillna({"shed": 0}).astype({"shed": int})


def expected_cost(pred_df_with_shed: pd.DataFrame, supply: pd.DataFrame, feeders: pd.DataFrame) -> pd.DataFrame:
    """Replay the plan treating the forecast as truth (what the app shows as 'planned cost')."""
    from .simulator import replay
    t = pred_df_with_shed[["group", "feeder_id", "date", "hour", "demand_mw"]]
    p = pred_df_with_shed[["group", "feeder_id", "date", "hour", "shed"]]
    _, br = replay(p, t, supply, feeders)
    return br
