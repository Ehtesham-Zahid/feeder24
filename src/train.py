"""End-to-end training: python -m src.train

1. clean training data
2. time-based cross-validation (4 contiguous folds, 8-day purge) for Task B and A
3. choose the trip_flag cut-off on out-of-fold predictions (never on the scoreboard)
4. tune the shedding safety margin by replaying plans on validation days
5. fit final models on all data and save them with metadata
"""
from __future__ import annotations

import copy
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

from . import config as C
from .data import load_folder
from .features import (build_demand_features, build_trip_features, demand_feature_cols,
                       feeder_trip_rates, forecast_noise_weather, forecast_view, trip_feature_cols)
from .models import DemandModel, TripModel
from .planner import make_plan
from .simulator import replay

warnings.filterwarnings("ignore")
START = pd.Timestamp("2025-03-08")
SEASON = (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-31"))   # same months as the test windows


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def r2(p, y):
    y = np.asarray(y)
    return float(1 - np.sum((np.asarray(p) - y) ** 2) / np.sum((y - y.mean()) ** 2))


def make_folds(dates: pd.Series, k: int = 4, purge_days: int = 8):
    d0, d1 = dates.min(), dates.max()
    edges = pd.date_range(d0, d1 + pd.Timedelta(days=1), periods=k + 1)
    folds = []
    for i in range(k):
        va = (dates >= edges[i]) & (dates < edges[i + 1])
        tr = (dates < edges[i] - pd.Timedelta(days=purge_days)) | (dates >= edges[i + 1] + pd.Timedelta(days=purge_days))
        folds.append((tr.values, va.values))
    return folds


def main():
    T0 = time.time()
    C.MODELS.mkdir(exist_ok=True)
    C.REPORTS.mkdir(exist_ok=True)
    log = lambda *a: print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)

    b = load_folder(C.TRAIN_DIR)
    log("cleaned training data", b.quality)

    # ---------------- Task B ----------------
    tg = b.hourly[["group", "feeder_id", "t", "demand"]].copy()
    tg["date"] = tg["t"].dt.normalize()
    tg["hour"] = tg["t"].dt.hour
    tg = tg[tg["date"] >= START].reset_index(drop=True)
    Xb_clean = build_demand_features(b, tg)
    # target-day weather in test is a FORECAST (~1.5 C error): train on a noised copy (augmentation)
    # and validate on an independently noised copy, so CV reflects real test conditions.
    bn, bv = copy.copy(b), copy.copy(b)
    bn.weather = forecast_noise_weather(b.weather, seed=0)
    bv.weather = forecast_noise_weather(b.weather, seed=1)
    Xb = forecast_view(Xb_clean, build_demand_features(bn, tg))       # training view
    Xb_val = forecast_view(Xb_clean, build_demand_features(bv, tg))   # realistic validation view
    cols_b = demand_feature_cols(Xb)
    y = tg["demand"]
    folds = make_folds(tg["date"])
    oof = np.full(len(tg), np.nan)
    oof_clean = np.full(len(tg), np.nan)
    for i, (tr, va) in enumerate(folds):
        m = DemandModel(cols_b).fit(Xb[tr], y[tr])
        oof[va] = m.predict(Xb_val[va])
        oof_clean[va] = m.predict(Xb_clean[va])
        log(f"demand fold {i}: rmse(forecast wx)={rmse(oof[va][y[va].notna()], y[va].dropna()):.4f}")
    ok = y.notna().values
    season = ((tg["date"] >= SEASON[0]) & (tg["date"] <= SEASON[1])).values & ok
    metrics = {
        "demand_oof_rmse": rmse(oof[ok], y[ok]), "demand_oof_r2": r2(oof[ok], y[ok]),
        "demand_season_rmse": rmse(oof[season], y[season]), "demand_season_r2": r2(oof[season], y[season]),
        "demand_season_rmse_perfect_weather": rmse(oof_clean[season], y[season]),
        "demand_params": DemandModel(cols_b).params,
        "demand_baseline_rmse": rmse(Xb["baseline"][ok], y[ok]),
        "demand_lag7_rmse": rmse(Xb["lag7"].fillna(Xb["baseline"])[ok], y[ok]),
    }
    log("demand metrics", metrics)
    tg["oof"] = oof
    tg[["group", "feeder_id", "date", "hour", "demand", "oof"]].to_parquet(C.REPORTS / "oof_demand.parquet")
    # error model for the risk simulation
    res = tg[ok].copy()
    res["grid_station"] = res["feeder_id"].map(b.feeders.set_index("feeder_id")["grid_station"])
    rel_f = (res["demand"] / res["oof"] - 1).clip(-1, 1)
    st = res.groupby(["grid_station", "date", "hour"])[["demand", "oof"]].sum()
    rel_s = (st["demand"] / st["oof"] - 1).clip(-1, 1)
    sigma_station = float(rel_s.std())
    sigma_feeder = float(np.sqrt(max(rel_f.var() - rel_s.var(), 1e-4)))
    metrics.update(sigma_station=sigma_station, sigma_feeder=sigma_feeder)
    # per feeder error table for the model card / app
    fe = res.assign(err=res["oof"] - res["demand"]).groupby("feeder_id").apply(
        lambda g: pd.Series({"rmse": rmse(g["oof"], g["demand"]), "mean_mw": g["demand"].mean()}))
    fe.to_csv(C.REPORTS / "demand_error_by_feeder.csv")
    he = res.groupby("hour").apply(lambda g: rmse(g["oof"], g["demand"])).rename("rmse")
    he.to_csv(C.REPORTS / "demand_error_by_hour.csv")

    # ---------------- Task A ----------------
    a = pd.read_csv(C.TRAIN_DIR / "task_a_labels.csv", parse_dates=["date"])
    # complaints_24h in training comes from the archive and contains complaints made AFTER the
    # trip (AUC 0.88 = leakage). At test time we only get a 00:00 snapshot, so we train on the
    # previous day's last-block value, which is what the snapshot represents.
    prev = a[a["block"] == 3][["feeder_id", "date", "complaints_24h"]].copy()
    prev["date"] += pd.Timedelta(days=1)
    a = a.merge(prev.rename(columns={"complaints_24h": "complaints_snapshot"}), on=["feeder_id", "date"], how="left")
    a["group"] = C.TRAIN_GROUP
    a = a[a["date"] >= START].reset_index(drop=True)
    leak_auc = roc_auc_score(a["trip"], a["complaints_24h"])
    dpred = tg[["group", "feeder_id", "date", "hour"]].assign(demand_mw=np.where(np.isnan(oof), Xb_val["baseline"], oof))
    afolds = make_folds(a["date"])
    oof_a = np.full(len(a), np.nan)
    for i, (tr, va) in enumerate(afolds):
        rates = feeder_trip_rates(a[tr])
        Xa = build_trip_features(b, a, feeder_rates=rates, demand_pred=dpred)
        cols_a = trip_feature_cols(Xa)
        m = TripModel(cols_a).fit(Xa[tr], a["trip"][tr])
        oof_a[va] = m.predict_proba(Xa[va])
        log(f"trip fold {i}: auc={roc_auc_score(a['trip'][va], oof_a[va]):.4f}")
    ths = np.round(np.arange(0.04, 0.5, 0.005), 3)
    f1s = [f1_score(a["trip"], oof_a >= t) for t in ths]
    best = int(np.argmax(f1s))
    # smooth: pick the middle of the plateau within 1% of the best F1 (more robust than the argmax)
    plateau = ths[np.array(f1s) >= f1s[best] - 0.005]
    threshold = float(np.median(plateau))
    sa = ((a["date"] >= SEASON[0]) & (a["date"] <= SEASON[1])).values
    metrics.update({
        "trip_oof_auc": roc_auc_score(a["trip"], oof_a), "trip_season_auc": roc_auc_score(a["trip"][sa], oof_a[sa]),
        "trip_threshold": threshold, "trip_oof_f1": f1_score(a["trip"], oof_a >= threshold),
        "trip_season_f1": f1_score(a["trip"][sa], oof_a[sa] >= threshold),
        "trip_oof_precision": precision_score(a["trip"], oof_a >= threshold),
        "trip_oof_recall": recall_score(a["trip"], oof_a >= threshold),
        "trip_base_rate": float(a["trip"].mean()), "complaints_leak_auc": leak_auc,
        "trip_params": TripModel(cols_a).params,
    })
    pd.DataFrame({"threshold": ths, "f1": f1s}).to_csv(C.REPORTS / "trip_threshold_curve.csv", index=False)
    log("trip metrics", {k: v for k, v in metrics.items() if k.startswith("trip") or k.startswith("compl")})

    # ---------------- final models ----------------
    dmodel = DemandModel(cols_b).fit(Xb, y)
    log("final demand model fitted")
    rates = feeder_trip_rates(a)
    Xa = build_trip_features(b, a, feeder_rates=rates, demand_pred=dpred)
    cols_a = trip_feature_cols(Xa)
    tmodel = TripModel(cols_a, threshold=threshold).fit(Xa, a["trip"])
    tmodel.rates = rates
    log("final trip model fitted")

    # ---------------- Task C: tune safety margin ----------------
    # Supply on validation days is synthesised with the same supply/forecast ratio profile that
    # the test windows show (inputs only; no test labels are used), truth = actual clean demand.
    margin, ctab = tune_margin(b, tg, dmodel, log)
    metrics["margin"] = margin
    ctab.to_csv(C.REPORTS / "margin_tuning.csv", index=False)

    joblib.dump(dmodel, C.MODELS / "demand_model.joblib", compress=3)
    joblib.dump(tmodel, C.MODELS / "trip_model.joblib", compress=3)
    dmodel.importance().to_csv(C.REPORTS / "demand_importance.csv")
    tmodel.importance().to_csv(C.REPORTS / "trip_importance.csv")
    size_mb = sum(p.stat().st_size for p in C.MODELS.glob("*.joblib")) / 1e6
    meta = {**metrics, "margin": margin, "threshold": threshold, "sigma_station": sigma_station,
            "sigma_feeder": sigma_feeder, "model_size_mb": round(size_mb, 2),
            "train_time_s": round(time.time() - T0, 1), "n_demand_rows": int(ok.sum()), "n_trip_rows": len(a),
            "demand_features": cols_b, "trip_features": cols_a, "data_quality": b.quality,
            "trained_at": pd.Timestamp.now().isoformat(timespec="seconds")}
    (C.MODELS / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log("saved models", {"size_mb": size_mb, "margin": margin, "threshold": threshold})


def tune_only():
    """Re-tune the shedding margin with the saved models and OOF forecasts (no retraining)."""
    T0 = time.time()
    log = lambda *a: print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)
    b = load_folder(C.TRAIN_DIR)
    tg = pd.read_parquet(C.REPORTS / "oof_demand.parquet")
    dmodel = joblib.load(C.MODELS / "demand_model.joblib")
    margin, ctab = tune_margin(b, tg, dmodel, log)
    ctab.to_csv(C.REPORTS / "margin_tuning.csv", index=False)
    meta = json.loads((C.MODELS / "meta.json").read_text())
    meta["margin"] = margin
    (C.MODELS / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log("new margin", margin)


def tune_margin(b, tg, dmodel, log, n_days: int = 36, seed: int = 3):
    rng = np.random.default_rng(seed)
    # supply/forecast ratio from the test folder (inputs only)
    tb = load_folder(C.TEST_DIR)
    rb = pd.read_csv(C.TEST_DIR / "task_b_rows.csv").rename(columns={"window_id": "group"})
    rb["date"] = pd.to_datetime(rb["date"])
    rb["demand_mw"] = dmodel.predict(build_demand_features(tb, rb))
    rb["grid_station"] = rb["feeder_id"].map(b.feeders.set_index("feeder_id")["grid_station"])
    ss = pd.read_csv(C.TEST_DIR / "station_supply.csv").rename(columns={"window_id": "group"})
    ss["date"] = pd.to_datetime(ss["date"])
    agg = rb.groupby(["group", "grid_station", "date", "hour"])["demand_mw"].sum().reset_index()
    agg = agg.merge(ss, on=["group", "grid_station", "date", "hour"])
    agg["ratio"] = agg["available_mw"] / agg["demand_mw"]
    log("test supply/forecast ratio", agg["ratio"].describe().round(3).to_dict())
    ratio_profiles = {k: g.sort_values("hour")["ratio"].values for k, g in agg.groupby(["group", "grid_station"])}
    keys = list(ratio_profiles)

    v = tg[(tg["date"] >= SEASON[0]) & (tg["date"] <= SEASON[1])].copy()
    days = rng.choice(v["date"].unique(), size=n_days, replace=False)
    v = v[v["date"].isin(days)].copy()
    v["pred"] = v["oof"].fillna(v["demand"])
    v = v.dropna(subset=["pred"])
    v["truth"] = v["demand"].fillna(v["pred"])
    v["grid_station"] = v["feeder_id"].map(b.feeders.set_index("feeder_id")["grid_station"])
    # remove feeders not commissioned yet (F40)
    comm = v["feeder_id"].map(b.feeders.set_index("feeder_id")["commissioned"])
    v = v[v["date"] >= comm]
    st = v.groupby(["group", "grid_station", "date", "hour"])["pred"].sum().reset_index()
    sup_rows = []
    for (g, s, d), part in st.groupby(["group", "grid_station", "date"]):
        prof = ratio_profiles[keys[rng.integers(len(keys))]]
        part = part.sort_values("hour")
        sup_rows.append(part.assign(available_mw=part["pred"].values * prof[part["hour"].values]))
    sup = pd.concat(sup_rows)[["group", "grid_station", "date", "hour", "available_mw"]]
    pred_df = v[["group", "feeder_id", "date", "hour"]].assign(demand_mw=v["pred"].values)
    truth = v[["group", "feeder_id", "date", "hour"]].assign(demand_mw=v["truth"].values)
    rows = []
    zero_plan = pred_df.assign(shed=0)
    base_cost, _ = replay(zero_plan[["group", "feeder_id", "date", "hour", "shed"]], truth, sup, b.feeders)
    for mg in [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.17, 0.20]:
        plan = make_plan(pred_df, sup, b.feeders, margin=mg)
        cost, br = replay(plan[["group", "feeder_id", "date", "hour", "shed"]], truth, sup, b.feeders)
        rows.append({"margin": mg, "cost": cost, "overload_hours": int(br["overload_hours"].sum()),
                     "unserved": float(br["unserved"].sum()), "no_shed_cost": base_cost})
        log(f"margin {mg:.2f}: cost={cost:.1f} overload_h={rows[-1]['overload_hours']} (no-shed {base_cost:.1f})")
    tab = pd.DataFrame(rows)
    best = float(tab.loc[tab["cost"].idxmin(), "margin"])
    return best, tab


if __name__ == "__main__":
    import sys
    tune_only() if "--tune-only" in sys.argv else main()
