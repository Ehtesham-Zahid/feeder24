"""Build a brand-new test folder (same layout as data/test) plus an answer key.

    .venv/bin/python scripts/make_test_set.py --windows 10 --seed 42 --out datasets/new_windows

Each window = 7 raw history days + 1 target day, cut from the raw training exports, so
it keeps all the real dirt (UTC timestamps, kW meters, duplicates, DD/MM dates, midnight
wraps, missing causes). For the target day only a noisy weather *forecast* and a
synthetic station supply are given. Answers go to <out>_answers/.

NOTE: the target days were part of the training history, so scores are optimistic.
Use it to test the flow end to end; data/test is the true unseen benchmark.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.data import load_folder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default="2026-03-15", help="first possible target day")
    ap.add_argument("--end", default="2026-06-30", help="last possible target day")
    ap.add_argument("--supply-low", type=float, default=0.72, help="min supply / demand ratio")
    ap.add_argument("--supply-high", type=float, default=1.08, help="max supply / demand ratio")
    ap.add_argument("--out", default="datasets/new_windows")
    ap.add_argument("--stress", action="store_true",
                    help="hard mode: severe supply shortfall, heat-wave forecast bias, extra dirt in the raw files")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.stress:
        a.supply_low, a.supply_high = min(a.supply_low, 0.58), min(a.supply_high, 0.95)
    out = ROOT / a.out
    ans = ROOT / (a.out.rstrip("/") + "_answers")
    out.mkdir(parents=True, exist_ok=True)
    ans.mkdir(parents=True, exist_ok=True)

    T = C.TRAIN_DIR
    meter = pd.read_csv(T / "meter_readings.csv")
    meter["_ts"] = pd.to_datetime(meter["ts"])
    shed = pd.read_csv(T / "shedding_log.csv", dtype=str)
    shed["_d"] = pd.to_datetime(shed["date"], format="%d/%m/%Y")
    trips = pd.read_csv(T / "trip_log.csv")
    trips["_t"] = pd.to_datetime(trips["trip_time"])
    weather = pd.read_csv(T / "weather.csv")
    weather["_t"] = pd.to_datetime(weather["ts_local"])
    labels = pd.read_csv(T / "task_a_labels.csv", parse_dates=["date"])
    feeders = pd.read_csv(C.DATA / "feeders.csv")
    station = feeders.set_index("feeder_id")["grid_station"]

    clean = load_folder(T).hourly                       # cleaned demand = the truth
    clean["date"] = clean["t"].dt.normalize()
    clean["hour"] = clean["t"].dt.hour

    days = pd.date_range(a.start, a.end, freq="D")
    targets = sorted(rng.choice(days, size=a.windows, replace=False))
    M, S, TR, W, RA, RB, SUP, ANS_A, ANS_B = ([] for _ in range(9))
    ra_id = rb_id = 0
    for wid, td in enumerate(targets):
        td = pd.Timestamp(td)
        h0, h1 = td - pd.Timedelta(days=7), td          # history [h0, h1) in PKT
        m = meter[(meter["_ts"] >= h0 - pd.Timedelta(hours=5)) & (meter["_ts"] < h1 - pd.Timedelta(hours=5))]
        M.append(m.drop(columns="_ts").assign(window_id=wid))
        S.append(shed[(shed["_d"] >= h0) & (shed["_d"] < h1)].drop(columns="_d").assign(window_id=wid))
        TR.append(trips[(trips["_t"] >= h0) & (trips["_t"] < h1)].drop(columns="_t").assign(window_id=wid))
        wh = weather[(weather["_t"] >= h0) & (weather["_t"] < h1)].drop(columns="_t")
        wf = weather[(weather["_t"] >= td) & (weather["_t"] < td + pd.Timedelta(days=1))].drop(columns="_t").copy()
        # turn the observed target day into a forecast: add realistic error
        bias = rng.normal(2.5, 1.0) if a.stress else rng.normal(0, 0.8)   # stress: forecast runs hot
        wf["temp_c"] = (wf["temp_c"] + rng.normal(bias, 1.8 if a.stress else 1.0, len(wf))).round(1)
        wf["humidity"] = (wf["humidity"] + rng.normal(0, 5, len(wf))).clip(5, 100).round(1)
        wf["wind_kmh"] = (wf["wind_kmh"] * rng.lognormal(0, 0.2, len(wf))).round(1)
        wf["cloud_pct"] = (wf["cloud_pct"] + rng.normal(0, 10, len(wf))).clip(0, 100).round(1)
        wf["source"] = "forecast"
        W.append(pd.concat([wh, wf]).assign(window_id=wid))

        # task rows
        prev = labels[(labels["date"] == td - pd.Timedelta(days=1)) & (labels["block"] == 3)].set_index("feeder_id")["complaints_24h"]
        lab = labels[labels["date"] == td].set_index(["feeder_id", "block"])["trip"]
        for blk in range(4):
            for fid in feeders["feeder_id"]:
                RA.append({"row_id": ra_id, "window_id": wid, "feeder_id": fid, "date": td.date(), "block": blk,
                           "complaints_24h": int(prev.get(fid, 0))})
                ANS_A.append({"row_id": ra_id, "trip": int(lab.get((fid, blk), 0))})
                ra_id += 1
        day = clean[clean["date"] == td].copy()
        # truth demand: clean demand; hours lost to shed/trip interpolated along the day
        piv = day.pivot(index="feeder_id", columns="hour", values="demand").reindex(feeders["feeder_id"])
        filled = piv.interpolate(axis=1, limit_direction="both").fillna(0)
        for fid in feeders["feeder_id"]:
            for h in range(24):
                RB.append({"row_id": rb_id, "window_id": wid, "feeder_id": fid, "date": td.date(), "hour": h})
                ANS_B.append({"row_id": rb_id, "demand_mw": round(float(filled.loc[fid, h]), 4),
                              "observed": int(not np.isnan(piv.loc[fid, h]))})
                rb_id += 1
        # synthetic supply: true station demand x a ratio profile (tight evenings)
        tot = filled.groupby(station.reindex(filled.index).values).sum()
        for st, row in tot.iterrows():
            base = rng.uniform(a.supply_low + 0.08, a.supply_high)
            shape = 1 - rng.uniform(0.0, 0.12) * np.exp(-((np.arange(24) - 20.5) ** 2) / 8)
            ratio = np.clip(base * shape + rng.normal(0, 0.03, 24), a.supply_low, a.supply_high)
            for h in range(24):
                SUP.append({"window_id": wid, "grid_station": st, "date": td.date(), "hour": h,
                            "available_mw": round(float(row[h] * ratio[h]), 2)})

    def save(frames, name, cols=None):
        df = pd.concat(frames, ignore_index=True) if isinstance(frames[0], pd.DataFrame) else pd.DataFrame(frames)
        if "window_id" in df.columns:
            df = df[["window_id"] + [c for c in df.columns if c != "window_id"]]
        df.to_csv(out / name if not name.startswith("ans:") else ans / name[4:], index=False)
        return df

    mdf = pd.concat(M, ignore_index=True)
    dirt = {}
    if a.stress:
        # 1) link drops: remove 6% of meter rows
        drop = mdf.sample(frac=0.06, random_state=a.seed).index
        mdf = mdf.drop(drop)
        # 2) meters reconfigured to kW: 6 random feeder-windows report kW
        kw = mdf[["window_id", "feeder_id"]].drop_duplicates().sample(6, random_state=a.seed)
        key = mdf.set_index(["window_id", "feeder_id"]).index
        hit = key.isin(pd.MultiIndex.from_frame(kw))
        mdf.loc[hit, "load"] = (mdf.loc[hit, "load"] * 1000).round(1)
        # 3) blank trip causes
        trd = pd.concat(TR, ignore_index=True)
        blank = trd.sample(frac=0.4, random_state=a.seed).index
        trd.loc[blank, "cause"] = np.nan
        TR = [trd]
        dirt = {"meter_rows_dropped": len(drop), "kw_feeder_windows": len(kw), "trip_causes_blanked": len(blank)}
    mdf = pd.concat([mdf, mdf.sample(frac=0.03 if a.stress else 0.005, random_state=a.seed)]).sample(frac=1, random_state=a.seed)  # dupes, shuffled
    save([mdf], "meter_readings.csv")
    save(S, "shedding_log.csv")
    save(TR, "trip_log.csv")
    save(W, "weather.csv")
    save(RA, "task_a_rows.csv")
    save(RB, "task_b_rows.csv")
    save(SUP, "station_supply.csv")
    save(ANS_A, "ans:truth_a.csv")
    save(ANS_B, "ans:truth_b.csv")
    print(f"wrote {a.windows} windows to {out}")
    print("target days:", ", ".join(pd.Timestamp(t).strftime("%Y-%m-%d") for t in targets))
    print(f"answers in {ans}")
    if dirt:
        print("stress dirt injected:", dirt)


if __name__ == "__main__":
    main()
