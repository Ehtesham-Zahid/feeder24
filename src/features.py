"""Feature engineering for Task A (trip risk) and Task B (demand).

The key idea: every feature is computed only from the 7 days before the target
day plus the target-day weather forecast and calendar, exactly what a test
window provides. The same code therefore builds training rows (sliding over the
continuous training history) and test rows (one target day per window).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import Bundle

WCOLS = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
CAT_MAP = {"residential": 0, "commercial": 1, "industrial": 2, "mixed": 3}
LOSS_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
STATION_MAP = {f"GS{i}": i - 1 for i in range(1, 10)}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _daily_matrix(hourly: pd.DataFrame, value: str, targets: pd.DataFrame) -> pd.DataFrame:
    """Pivot an hourly value to rows (group, feeder_id, date) x 24 hour columns.
    Rows for target dates are included (NaN when no data)."""
    h = hourly[["group", "feeder_id", "t", value]].copy()
    h["date"] = h["t"].dt.normalize()
    h["hour"] = h["t"].dt.hour
    p = h.pivot_table(index=["group", "feeder_id", "date"], columns="hour", values=value, aggfunc="mean")
    p = p.reindex(columns=range(24))
    # make sure every (group, feeder, date) from first history date to target date exists
    rng = []
    span = pd.concat([
        h.groupby(["group", "feeder_id"])["date"].agg(["min", "max"]),
        targets.groupby(["group", "feeder_id"])["date"].agg(["min", "max"]),
    ]).groupby(level=[0, 1]).agg({"min": "min", "max": "max"})
    for (g, f), r in span.iterrows():
        for d in pd.date_range(r["min"], r["max"], freq="D"):
            rng.append((g, f, d))
    idx = pd.MultiIndex.from_tuples(rng, names=["group", "feeder_id", "date"])
    return p.reindex(idx).sort_index()


def _lag(mat: pd.DataFrame, k: int) -> pd.DataFrame:
    return mat.groupby(level=[0, 1]).shift(k)


def _weather_daily(w: pd.DataFrame) -> dict[str, pd.DataFrame]:
    w = w.copy()
    w["date"] = w["t"].dt.normalize()
    w["hour"] = w["t"].dt.hour
    out = {}
    for c in WCOLS:
        p = w.pivot_table(index=["group", "date"], columns="hour", values=c, aggfunc="mean").reindex(columns=range(24))
        out[c] = p.sort_index()
    return out


def calendar_features(dates: pd.Series, cal: pd.DataFrame) -> pd.DataFrame:
    c = cal.set_index("date")
    d = pd.to_datetime(dates)
    hol = d.map(c["is_holiday"]).fillna(0).astype(int).values
    ram = d.map(c["ramadan"]).fillna(0).astype(int).values
    hol_prev = (d - pd.Timedelta(days=1)).map(c["is_holiday"]).fillna(0).astype(int).values
    hol_next = (d + pd.Timedelta(days=1)).map(c["is_holiday"]).fillna(0).astype(int).values
    doy = d.dt.dayofyear.values
    return pd.DataFrame({
        "dow": d.dt.dayofweek.values,
        "is_friday": (d.dt.dayofweek == 4).astype(int).values,
        "is_sunday": (d.dt.dayofweek == 6).astype(int).values,
        "is_holiday": hol, "ramadan": ram, "hol_prev": hol_prev, "hol_next": hol_next,
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "month": d.dt.month.values,
    }, index=dates.index)


def static_features(fids: pd.Series, feeders: pd.DataFrame, dates: pd.Series) -> pd.DataFrame:
    f = feeders.set_index("feeder_id")
    out = pd.DataFrame(index=fids.index)
    out["feeder_num"] = fids.str[1:].astype(int).values
    out["station"] = fids.map(f["grid_station"]).map(STATION_MAP).values
    out["category"] = fids.map(f["category"]).map(CAT_MAP).values
    out["critical"] = fids.map(f["critical"]).values
    out["capacity_mw"] = fids.map(f["capacity_mw"]).values
    out["transformer_age"] = fids.map(f["transformer_age_years"]).values
    out["loss_band"] = fids.map(f["loss_band"]).map(LOSS_MAP).values
    out["priority_weight"] = fids.map(f["priority_weight"]).values
    out["feeder_age_days"] = (pd.to_datetime(dates) - fids.map(f["commissioned"])).dt.days.values
    return out


# ----------------------------------------------------------------------------
# Task B: demand features, one row per (group, feeder, date, hour)
# ----------------------------------------------------------------------------
def build_demand_features(b: Bundle, targets: pd.DataFrame) -> pd.DataFrame:
    """targets: columns group, feeder_id, date (Timestamp normalized), hour [, row_id]."""
    targets = targets.copy()
    targets["date"] = pd.to_datetime(targets["date"]).dt.normalize()
    tday = targets[["group", "feeder_id", "date"]].drop_duplicates()

    D = _daily_matrix(b.hourly, "demand", tday)                      # clean demand
    L = _daily_matrix(b.hourly, "load", tday)                        # raw load (incl. zeros)
    lags = {k: _lag(D, k) for k in range(1, C.HIST_DAYS + 1)}
    stack = np.stack([lags[k].values for k in range(1, C.HIST_DAYS + 1)])  # 7 x N x 24
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = np.nanmean(stack, axis=0)
        prof_med = np.nanmedian(stack, axis=0)
        prof_std = np.nanstd(stack, axis=0)
        prof_max = np.nanmax(stack, axis=0)
        recent = np.nanmean(stack[:3], axis=0)
        older = np.nanmean(stack[3:], axis=0)
        day_mean7 = np.nanmean(stack.reshape(7, len(D), 24), axis=(0, 2))
        day_mean1 = np.nanmean(stack[0], axis=1)
        day_mean3 = np.nanmean(stack[:3], axis=(0, 2))
        day_max7 = np.nanmax(stack, axis=(0, 2))
        same_dow = stack[6]
        n_clean = np.sum(~np.isnan(stack), axis=0)

    # weather history: hour-of-day mean temperature over the 7 history days
    W = _weather_daily(b.weather)
    wkey = pd.MultiIndex.from_arrays([D.index.get_level_values(0), D.index.get_level_values(2)])
    temp_today = W["temp_c"].reindex(wkey).values
    temp_hist = np.stack([W["temp_c"].groupby(level=0).shift(k).reindex(wkey).values for k in range(1, 8)])
    hum_today = W["humidity"].reindex(wkey).values
    with np.errstate(all="ignore"):
        temp_hist_h = np.nanmean(temp_hist, axis=0)
        temp_hist_day = np.nanmean(temp_hist, axis=(0, 2))
        temp_lag1_h = temp_hist[0]
    tmax_today = np.nanmax(temp_today, axis=1)
    tmean_today = np.nanmean(temp_today, axis=1)

    # row lookup: position of each target in D
    pos = pd.Series(np.arange(len(D)), index=D.index)
    pi = pos.reindex(pd.MultiIndex.from_frame(targets[["group", "feeder_id", "date"]])).values
    hr = targets["hour"].astype(int).values

    def at(arr):
        return arr[pi, hr]

    def at_h(arr, dh):
        return arr[pi, np.clip(hr + dh, 0, 23)]

    X = pd.DataFrame(index=targets.index)
    X["hour"] = hr
    X["prof_mean"] = at(prof)
    X["prof_med"] = at(prof_med)
    X["prof_std"] = at(prof_std)
    X["prof_max"] = at(prof_max)
    X["lag1"] = at(lags[1].values)
    X["lag2"] = at(lags[2].values)
    X["lag7"] = at(same_dow)
    X["recent3_h"] = at(recent)
    X["older4_h"] = at(older)
    X["prof_prev_h"] = at_h(prof, -1)
    X["prof_next_h"] = at_h(prof, +1)
    X["n_clean_h"] = at(n_clean)
    X["day_mean7"] = day_mean7[pi]
    X["day_mean1"] = day_mean1[pi]
    X["day_mean3"] = day_mean3[pi]
    X["day_max7"] = day_max7[pi]
    X["trend_ratio"] = X["day_mean3"] / X["day_mean7"]
    X["shape_ratio"] = X["prof_mean"] / X["day_mean7"]

    X["temp"] = at(temp_today)
    X["temp_prev_h"] = at_h(temp_today, -1)
    X["temp_prev2_h"] = at_h(temp_today, -2)
    X["temp_3h"] = (X["temp"] + X["temp_prev_h"] + X["temp_prev2_h"]) / 3
    X["humidity"] = at(hum_today)
    X["heat_index"] = X["temp"] + 0.05 * X["humidity"] * np.maximum(X["temp"] - 20, 0) / 10
    X["cdd"] = np.maximum(X["temp_3h"] - 24, 0)
    X["hdd"] = np.maximum(16 - X["temp_3h"], 0)
    X["temp_hist_h"] = at(temp_hist_h)
    X["temp_delta_h"] = X["temp"] - X["temp_hist_h"]
    X["temp_delta_lag1"] = X["temp"] - at(temp_lag1_h)
    X["tmax_today"] = tmax_today[pi]
    X["tmean_today"] = tmean_today[pi]
    X["tmean_delta"] = X["tmean_today"] - temp_hist_day[pi]
    for c in ["wind_kmh", "rain_mm", "cloud_pct"]:
        X[c] = at(W[c].reindex(wkey).values)

    X = pd.concat([X, calendar_features(targets["date"], b.calendar),
                   static_features(targets["feeder_id"], b.feeders, targets["date"])], axis=1)

    # robust baseline used as the scale for the ratio target
    base = X["prof_mean"].copy()
    base = base.fillna(X["recent3_h"]).fillna(X["day_mean7"] * X["shape_ratio"].fillna(1.0))
    base = base.fillna(X["day_mean7"]).fillna(X["capacity_mw"] * 0.35)
    X["baseline"] = base.clip(lower=0.05)
    for c in ["lag1", "lag2", "lag7", "recent3_h", "prof_med", "prof_max", "prof_prev_h", "prof_next_h", "day_mean1"]:
        X[c + "_r"] = X[c] / X["baseline"]
    X["cap_util"] = X["baseline"] / X["capacity_mw"]
    return X


DEMAND_DROP = {"feeder_num", "feeder_age_days"}   # age = time counter, extrapolates on test


def demand_feature_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in DEMAND_DROP]


# ----------------------------------------------------------------------------
# Task A: trip features, one row per (group, feeder, date, block)
# ----------------------------------------------------------------------------
def build_trip_features(b: Bundle, targets: pd.DataFrame, feeder_rates: pd.Series | None = None,
                        demand_pred: pd.DataFrame | None = None) -> pd.DataFrame:
    """targets: group, feeder_id, date, block, complaints_snapshot.
    demand_pred (optional): group, feeder_id, date, hour, demand_mw -> block load features."""
    targets = targets.copy()
    targets["date"] = pd.to_datetime(targets["date"]).dt.normalize()
    X = pd.DataFrame(index=targets.index)
    blk = targets["block"].astype(int).values
    X["block"] = blk
    X["complaints"] = targets["complaints_snapshot"].values

    # --- weather in the block (target-day forecast) ---
    W = _weather_daily(b.weather)
    wkey = pd.MultiIndex.from_frame(targets[["group", "date"]])
    for c, aggs in {"wind_kmh": ["max", "mean"], "rain_mm": ["sum", "max"], "temp_c": ["max", "mean"],
                    "humidity": ["mean"], "cloud_pct": ["mean"]}.items():
        arr = W[c].reindex(wkey).values
        for a in aggs:
            vals = np.full(len(targets), np.nan)
            for bb, (h0, h1) in C.BLOCKS.items():
                m = blk == bb
                seg = arr[m, h0:h1]
                with np.errstate(all="ignore"):
                    vals[m] = getattr(np, "nan" + a)(seg, axis=1)
            X[f"blk_{c}_{a}"] = vals
        with np.errstate(all="ignore"):
            X[f"day_{c}_max"] = np.nanmax(arr, axis=1)
    X["day_rain_sum"] = np.nansum(W["rain_mm"].reindex(wkey).values, axis=1)

    # --- trip history in the 7 days before the target day ---
    tr = b.trips.copy()
    tr["tdate"] = tr["trip_time"].dt.normalize()
    tr["tblock"] = tr["trip_time"].dt.hour // 6
    tr["dur_h"] = (tr["restored_time"] - tr["trip_time"]).dt.total_seconds() / 3600
    # daily counts per (group, feeder, date)
    tr["c_over"] = (tr["cause"] == "overload").astype(int)
    tr["c_weather"] = (tr["cause"] == "weather").astype(int)
    tr["c_equip"] = (tr["cause"] == "equipment").astype(int)
    daily = tr.groupby(["group", "feeder_id", "tdate"]).agg(
        n=("cause", "size"), n_over=("c_over", "sum"), n_weather=("c_weather", "sum"),
        n_equip=("c_equip", "sum"), dur=("dur_h", "sum"))
    blockly = tr.groupby(["group", "feeder_id", "tdate", "tblock"]).size()
    tday = targets[["group", "feeder_id", "date"]]
    acc = {k: np.zeros(len(targets)) for k in ["tr7", "tr7_over", "tr7_weather", "tr7_equip", "tr7_dur", "tr1", "tr3", "tr7_blk"]}
    last_seen = np.full(len(targets), 8.0)
    for k in range(1, 8):
        idx = pd.MultiIndex.from_arrays([tday["group"], tday["feeder_id"], tday["date"] - pd.Timedelta(days=k)])
        dk = daily.reindex(idx).fillna(0)
        acc["tr7"] += dk["n"].values
        acc["tr7_over"] += dk["n_over"].values
        acc["tr7_weather"] += dk["n_weather"].values
        acc["tr7_equip"] += dk["n_equip"].values
        acc["tr7_dur"] += dk["dur"].values
        if k == 1:
            acc["tr1"] += dk["n"].values
        if k <= 3:
            acc["tr3"] += dk["n"].values
        bidx = pd.MultiIndex.from_arrays([tday["group"], tday["feeder_id"], tday["date"] - pd.Timedelta(days=k), blk])
        acc["tr7_blk"] += blockly.reindex(bidx).fillna(0).values
        seen = dk["n"].values > 0
        last_seen = np.where(seen & (last_seen > k), k, last_seen)
    for k, v in acc.items():
        X[k] = v
    X["days_since_trip"] = last_seen
    # station-wide trips last 7 days
    fmap = b.feeders.set_index("feeder_id")["grid_station"]
    st = targets["feeder_id"].map(fmap)
    tmp = pd.DataFrame({"g": targets["group"].values, "st": st.values, "d": targets["date"].values, "v": X["tr7"].values})
    X["station_tr7"] = tmp.groupby(["g", "st", "d"])["v"].transform("sum").values / 4  # 4 blocks per day duplicate

    # --- load / stress history ---
    h = b.hourly
    hh = h.assign(date=h["t"].dt.normalize(), vpos=h["voltage_kv"].where(h["voltage_kv"] > 1),
                  zero=(h["load"] == 0).astype(float))
    agg = hh.groupby(["group", "feeder_id", "date"]).agg(
        dmax=("demand", "max"), dmean=("demand", "mean"), vmin=("vpos", "min"),
        vmean=("vpos", "mean"), shed_h=("off_shed", "sum"), zero_h=("zero", "sum"))
    cols = {k: [] for k in agg.columns}
    for k in range(1, 8):
        idx = pd.MultiIndex.from_arrays([tday["group"], tday["feeder_id"], tday["date"] - pd.Timedelta(days=k)])
        a = agg.reindex(idx)
        for c in agg.columns:
            cols[c].append(a[c].values)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        X["hist_dmax"] = np.nanmax(np.stack(cols["dmax"]), axis=0)
        X["hist_dmean"] = np.nanmean(np.stack(cols["dmean"]), axis=0)
        X["hist_vmin"] = np.nanmin(np.stack(cols["vmin"]), axis=0)
        X["hist_vmean"] = np.nanmean(np.stack(cols["vmean"]), axis=0)
        X["hist_shed_h"] = np.nansum(np.stack(cols["shed_h"]), axis=0)
        X["hist_zero_h"] = np.nansum(np.stack(cols["zero_h"]), axis=0)
        X["prev_dmax"] = cols["dmax"][0]
    stat = static_features(targets["feeder_id"], b.feeders, targets["date"])
    X = pd.concat([X, stat, calendar_features(targets["date"], b.calendar)], axis=1)
    X["hist_util_max"] = X["hist_dmax"] / X["capacity_mw"]
    X["hist_util_mean"] = X["hist_dmean"] / X["capacity_mw"]

    if demand_pred is not None:
        dp = demand_pred.copy()
        dp["date"] = pd.to_datetime(dp["date"]).dt.normalize()
        dp["block"] = dp["hour"].astype(int) // 6
        g = dp.groupby(["group", "feeder_id", "date", "block"])["demand_mw"].agg(["max", "mean"])
        idx = pd.MultiIndex.from_frame(targets[["group", "feeder_id", "date", "block"]])
        gg = g.reindex(idx)
        X["pred_blk_max_util"] = gg["max"].values / X["capacity_mw"].values
        X["pred_blk_mean_util"] = gg["mean"].values / X["capacity_mw"].values

    if feeder_rates is not None:
        X["feeder_trip_rate"] = targets["feeder_id"].map(feeder_rates).values
        X["feeder_trip_rate_blk"] = [feeder_rates.get(f"{f}_{bb}", np.nan) for f, bb in zip(targets["feeder_id"], blk)]
    X["weather_stress"] = X["blk_wind_kmh_max"] * (1 + X["blk_rain_mm_sum"]) * (1 + X["transformer_age"] / 30)
    X["heat_stress"] = X["blk_temp_c_max"] * X["hist_util_max"]
    return X


def feeder_trip_rates(labels: pd.DataFrame, prior_n: float = 200.0) -> pd.Series:
    """Smoothed per-feeder and per-feeder-block trip rates (target encoding)."""
    p = labels["trip"].mean()
    g = labels.groupby("feeder_id")["trip"].agg(["sum", "count"])
    r = (g["sum"] + prior_n * p) / (g["count"] + prior_n)
    gb = labels.groupby(["feeder_id", "block"])["trip"].agg(["sum", "count"])
    rb = (gb["sum"] + prior_n * p) / (gb["count"] + prior_n)
    rb.index = [f"{f}_{bb}" for f, bb in rb.index]
    return pd.concat([r, rb])


TRIP_DROP = {"feeder_num", "feeder_age_days"}


def trip_feature_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in TRIP_DROP]


# ----------------------------------------------------------------------------
# Forecast-error simulation
# ----------------------------------------------------------------------------
# Training history has *observed* weather, but test target days only have a *forecast*.
# Measured inside the test windows (season-matched): the forecast day differs from the last
# observed day exactly as much as observed days differ from each other (std 2.648 vs 2.647 C),
# so there is no detectable daily forecast bias. The forecast is only rougher hour-to-hour
# (mean |dT| 1.11 vs 0.86 C), consistent with ~0.5 C independent hourly jitter.
# We reproduce exactly that on target-day weather for training and validation.
# (An earlier version compared against all-year training days and over-estimated the error.)
TARGET_WEATHER_COLS = ["temp", "temp_prev_h", "temp_prev2_h", "temp_3h", "humidity", "heat_index",
                       "cdd", "hdd", "tmax_today", "tmean_today"]


def forecast_noise_weather(weather: pd.DataFrame, seed: int = 0, day_bias: float = 0.0,
                           hourly: float = 0.5, hum: float = 2.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = weather.copy()
    day = w["t"].dt.normalize()
    keys = pd.MultiIndex.from_arrays([w["group"], day]).unique()
    bias = pd.Series(rng.normal(0, day_bias, len(keys)), index=keys)
    w["temp_c"] = w["temp_c"].values + bias.reindex(pd.MultiIndex.from_arrays([w["group"], day])).values \
        + rng.normal(0, hourly, len(w))
    w["humidity"] = (w["humidity"] + rng.normal(0, hum, len(w))).clip(5, 100)
    return w


def forecast_view(X: pd.DataFrame, Xn: pd.DataFrame) -> pd.DataFrame:
    """Demand features where target-day weather comes from the noised build Xn and history from X."""
    Z = X.copy()
    for c in TARGET_WEATHER_COLS:
        Z[c] = Xn[c].values
    Z["temp_delta_h"] = Z["temp"] - X["temp_hist_h"]
    Z["temp_delta_lag1"] = Z["temp"] - (X["temp"] - X["temp_delta_lag1"])
    Z["tmean_delta"] = Z["tmean_today"] - (X["tmean_today"] - X["tmean_delta"])
    return Z
