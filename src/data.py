"""Loading and cleaning of the raw FEEDER-24 exports.

Every function works for both the training folder (one continuous history, no
window_id) and a test-style folder (many 7-day windows keyed by window_id).
Training data is given window_id = TRAIN_GROUP so that one code path serves both.

Problems handled (all found during EDA, see MODEL_CARD.md):
  * meter timestamps are UTC  -> shifted to PKT
  * duplicate meter rows      -> dropped
  * some meters report kW for months at a time -> values > 50 divided by 1000
  * missing hours (link drops)-> left as NaN
  * shedding log dates are DD/MM/YYYY and entries crossing midnight have
    end_time < start_time   -> end moved to the next day
  * meter reading is 0 when a feeder is shed or tripped (voltage 0 too)
  * first hour after a shed run is inflated by 1 + 0.12k (pick-up)
  * partially-shed hours under-report demand
  -> a "clean" flag marks hours whose reading equals true demand
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class Bundle:
    feeders: pd.DataFrame
    calendar: pd.DataFrame
    hourly: pd.DataFrame            # group, feeder_id, t, load, voltage, off_shed, off_trip, k_prev, clean, demand
    weather: pd.DataFrame           # group, t, temp_c, humidity, wind_kmh, rain_mm, cloud_pct, source
    trips: pd.DataFrame             # group, feeder_id, trip_time, restored_time, cause
    shedding: pd.DataFrame          # group, feeder_id, start, end
    quality: dict = field(default_factory=dict)
    groups: list = field(default_factory=list)


def _with_group(df: pd.DataFrame) -> pd.DataFrame:
    if "window_id" in df.columns:
        df = df.rename(columns={"window_id": "group"})
    else:
        df = df.copy()
        df.insert(0, "group", C.TRAIN_GROUP)
    return df


def load_static(data_root: Path = C.DATA):
    feeders = pd.read_csv(data_root / "feeders.csv")
    feeders["commissioned"] = pd.to_datetime(feeders["commissioned"])
    cal = pd.read_csv(data_root / "calendar.csv", parse_dates=["date"])
    return feeders, cal


def _parse_meter(path: Path, q: dict) -> pd.DataFrame:
    m = _with_group(pd.read_csv(path))
    q["meter_rows_raw"] = len(m)
    m["ts"] = pd.to_datetime(m["ts"], errors="coerce")
    q["meter_bad_timestamps"] = int(m["ts"].isna().sum())
    m = m.dropna(subset=["ts"])
    m["load"] = pd.to_numeric(m["load"], errors="coerce")
    m["voltage_kv"] = pd.to_numeric(m["voltage_kv"], errors="coerce")
    dup = m.duplicated(["group", "feeder_id", "ts"])
    q["meter_duplicates_dropped"] = int(dup.sum())
    m = m[~dup]
    kw = m["load"] > C.KW_THRESHOLD
    q["meter_kw_readings_rescaled"] = int(kw.sum())
    q["meter_kw_feeders"] = sorted(m.loc[kw, "feeder_id"].unique().tolist())
    m.loc[kw, "load"] = m.loc[kw, "load"] / 1000.0
    neg = m["load"] < 0
    q["meter_negative_readings"] = int(neg.sum())
    m.loc[neg, "load"] = np.nan
    m["t"] = m["ts"] + pd.Timedelta(hours=C.UTC_TO_PKT_HOURS)
    return m[["group", "feeder_id", "t", "load", "voltage_kv"]]


def _parse_shedding(path: Path, q: dict) -> pd.DataFrame:
    s = _with_group(pd.read_csv(path, dtype=str))
    s["group"] = s["group"].astype(int)
    d = pd.to_datetime(s["date"], format="%d/%m/%Y", errors="coerce")
    # fall back to ISO-looking dates if any
    bad = d.isna()
    if bad.any():
        d[bad] = pd.to_datetime(s.loc[bad, "date"], errors="coerce")
    s["start"] = d + pd.to_timedelta(s["start_time"].str.strip() + ":00", errors="coerce")
    s["end"] = d + pd.to_timedelta(s["end_time"].str.strip() + ":00", errors="coerce")
    wrap = s["end"] <= s["start"]
    q["shedding_midnight_wraps_fixed"] = int(wrap.sum())
    s.loc[wrap, "end"] += pd.Timedelta(days=1)
    q["shedding_unparseable"] = int(s[["start", "end"]].isna().any(axis=1).sum())
    s = s.dropna(subset=["start", "end"])
    return s[["group", "feeder_id", "start", "end"]]


def _parse_trips(path: Path, q: dict) -> pd.DataFrame:
    t = _with_group(pd.read_csv(path))
    t["trip_time"] = pd.to_datetime(t["trip_time"], errors="coerce")
    t["restored_time"] = pd.to_datetime(t["restored_time"], errors="coerce")
    t["cause"] = t["cause"].fillna("unknown").astype(str).str.strip().str.lower().replace("", "unknown")
    q["trips_missing_cause"] = int((t["cause"] == "unknown").sum())
    t = t.dropna(subset=["trip_time"])
    t["restored_time"] = t["restored_time"].fillna(t["trip_time"] + pd.Timedelta(hours=2))
    return t[["group", "feeder_id", "trip_time", "restored_time", "cause"]]


def _intervals_to_hourly(iv: pd.DataFrame, start_col: str, end_col: str, name: str) -> pd.DataFrame:
    """Expand [start, end) intervals to fraction-of-hour-covered rows."""
    if iv.empty:
        return pd.DataFrame(columns=["group", "feeder_id", "t", name])
    st = iv[start_col].values.astype("datetime64[s]")
    en = iv[end_col].values.astype("datetime64[s]")
    h0 = st.astype("datetime64[h]")
    n = ((en - h0.astype("datetime64[s]")).astype(np.int64) + 3599) // 3600
    n = np.clip(n, 1, 48)
    rep = np.repeat(np.arange(len(iv)), n)
    off = np.concatenate([np.arange(k) for k in n])
    hs = h0[rep].astype("datetime64[s]") + off.astype("timedelta64[h]")
    he = hs + np.timedelta64(3600, "s")
    cov = (np.minimum(he, en[rep]) - np.maximum(hs, st[rep])).astype(np.int64) / 3600.0
    out = pd.DataFrame({
        "group": iv["group"].values[rep],
        "feeder_id": iv["feeder_id"].values[rep],
        "t": hs.astype("datetime64[ns]"),
        name: np.clip(cov, 0, 1),
    })
    out = out[out[name] > 0]
    return out.groupby(["group", "feeder_id", "t"], as_index=False)[name].sum().assign(
        **{name: lambda d: d[name].clip(upper=1.0)})


def _consecutive_before(flag: pd.Series, keys: pd.Series) -> np.ndarray:
    """Number of consecutive True values immediately before each row (per key)."""
    f = flag.values.astype(int)
    out = np.zeros(len(f), dtype=int)
    k = keys.values
    run = 0
    for i in range(len(f)):
        if i == 0 or k[i] != k[i - 1]:
            run = 0
        out[i] = run
        run = run + 1 if f[i] else 0
    return out


def load_folder(folder: Path, data_root: Path = C.DATA) -> Bundle:
    folder = Path(folder)
    q: dict = {"folder": str(folder)}
    feeders, cal = load_static(data_root if (data_root / "feeders.csv").exists() else folder.parent)

    meter = _parse_meter(folder / "meter_readings.csv", q)
    shed = _parse_shedding(folder / "shedding_log.csv", q)
    trips = _parse_trips(folder / "trip_log.csv", q)
    w = _with_group(pd.read_csv(folder / "weather.csv"))
    w["t"] = pd.to_datetime(w["ts_local"])
    w = w.drop(columns=["ts_local"]).drop_duplicates(["group", "t"])
    for c in ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w = w.sort_values(["group", "t"])
    w[["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]] = (
        w.groupby("group")[["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]]
        .transform(lambda s: s.interpolate(limit_direction="both")))

    # full hourly grid per group: from first history hour to last history hour
    span = meter.groupby("group")["t"].agg(["min", "max"])
    grids = []
    fids = feeders["feeder_id"].tolist()
    for g, r in span.iterrows():
        hrs = pd.date_range(r["min"].floor("D"), r["max"].floor("D") + pd.Timedelta(hours=23), freq="h")
        grids.append(pd.MultiIndex.from_product([[g], fids, hrs], names=["group", "feeder_id", "t"]).to_frame(index=False))
    grid = pd.concat(grids, ignore_index=True)
    h = grid.merge(meter, on=["group", "feeder_id", "t"], how="left")
    q["meter_missing_hours"] = int(h["load"].isna().sum())

    off_s = _intervals_to_hourly(shed, "start", "end", "off_shed")
    off_t = _intervals_to_hourly(trips, "trip_time", "restored_time", "off_trip")
    h = h.merge(off_s, on=["group", "feeder_id", "t"], how="left").merge(off_t, on=["group", "feeder_id", "t"], how="left")
    h[["off_shed", "off_trip"]] = h[["off_shed", "off_trip"]].fillna(0.0)
    h = h.sort_values(["group", "feeder_id", "t"]).reset_index(drop=True)
    key = h["group"].astype(str) + "_" + h["feeder_id"]
    full_shed = h["off_shed"] >= 0.99
    h["k_prev"] = np.minimum(_consecutive_before(full_shed, key), C.PICKUP_K_CAP)
    prev_trip = h.groupby(["group", "feeder_id"])["off_trip"].shift(1).fillna(0)

    # feeders not yet commissioned have no demand
    comm = h["feeder_id"].map(feeders.set_index("feeder_id")["commissioned"])
    pre_comm = h["t"] < comm

    cap = h["feeder_id"].map(feeders.set_index("feeder_id")["capacity_mw"])
    clean = (
        h["load"].notna() & (h["load"] > 0) & (h["voltage_kv"] > 1)
        & (h["off_shed"] == 0) & (h["off_trip"] == 0)
        & (h["k_prev"] == 0) & (prev_trip == 0)
        & (h["load"] < cap * 1.6) & ~pre_comm
    )
    h["clean"] = clean
    h["demand"] = h["load"].where(clean)
    q["hours_total"] = int(len(h))
    q["hours_clean"] = int(clean.sum())
    q["hours_zero_unexplained"] = int(((h["load"] == 0) & (h["off_shed"] == 0) & (h["off_trip"] == 0)).sum())
    q["hours_pickup_excluded"] = int(((h["k_prev"] > 0) & (h["off_shed"] == 0)).sum())
    q["hours_partial_shed"] = int(((h["off_shed"] > 0) & (h["off_shed"] < 0.99)).sum())
    q["hours_shed"] = int(full_shed.sum())
    q["hours_tripped"] = int((h["off_trip"] > 0).sum())

    return Bundle(feeders=feeders, calendar=cal, hourly=h, weather=w, trips=trips,
                  shedding=shed, quality=q, groups=sorted(h["group"].unique().tolist()))
