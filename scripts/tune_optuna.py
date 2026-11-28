"""Leakage-safe Optuna tuning for the demand (B) and trip (A) LightGBM models.

Protocol (no scoreboard, no peeking):
  * TUNING period  : 2025-03-08 .. 2026-03-23, split into 3 contiguous time folds with an 8-day purge.
  * HOLDOUT period : 2026-04-01 .. 2026-06-30, never seen by Optuna.
  * Demand objective = RMSE on forecast-noised target-day weather (what test days look like),
    training on noise-augmented weather. Trip objective = ROC-AUC.
  * Tuned params are ACCEPTED only if they also beat the current params on the holdout;
    otherwise the current params are kept. Result -> reports/tuned_params.json

    .venv/bin/python scripts/tune_optuna.py --demand-trials 25 --trip-trials 40
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.data import load_folder  # noqa: E402
from src.features import (build_demand_features, build_trip_features, demand_feature_cols, feeder_trip_rates,  # noqa: E402
                          forecast_noise_weather, forecast_view, trip_feature_cols)
from src.models import DEMAND_PARAMS, TRIP_PARAMS  # noqa: E402

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
START, TUNE_END = pd.Timestamp("2025-03-08"), pd.Timestamp("2026-03-23")
HO_START, HO_END = pd.Timestamp("2026-04-01"), pd.Timestamp("2026-06-30")
PURGE = pd.Timedelta(days=8)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def tune_folds(dates):
    edges = pd.date_range(START, TUNE_END + pd.Timedelta(days=1), periods=4)
    out = []
    for i in range(3):
        va = (dates >= edges[i]) & (dates < edges[i + 1])
        tr = (dates <= TUNE_END) & ((dates < edges[i] - PURGE) | (dates >= edges[i + 1] + PURGE))
        out.append((tr.values, va.values))
    return out


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demand-trials", type=int, default=25)
    ap.add_argument("--trip-trials", type=int, default=40)
    a = ap.parse_args()

    b = load_folder(C.TRAIN_DIR)
    bn = copy.copy(b)
    bn.weather = forecast_noise_weather(b.weather, seed=0)
    bv = copy.copy(b)
    bv.weather = forecast_noise_weather(b.weather, seed=1)       # independent noise for validation

    # ------------------------------------------------------------- demand data
    tg = b.hourly[["group", "feeder_id", "t", "demand"]].copy()
    tg["date"] = tg["t"].dt.normalize()
    tg["hour"] = tg["t"].dt.hour
    tg = tg[tg["date"] >= START].reset_index(drop=True)
    X = build_demand_features(b, tg)
    Xtr_all = forecast_view(X, build_demand_features(bn, tg))      # noise-augmented training view
    Xva_all = forecast_view(X, build_demand_features(bv, tg))      # realistic validation view
    cols = demand_feature_cols(X)
    y = tg["demand"].values
    ok = ~np.isnan(y)
    folds = tune_folds(tg["date"])
    rng = np.random.default_rng(0)
    sub = rng.random(len(tg)) < 0.5                                # 50% row sample per trial for speed
    log("demand features ready", X.shape)

    def demand_obj(trial):
        p = dict(num_leaves=trial.suggest_int("num_leaves", 31, 255, log=True),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                 n_estimators=trial.suggest_int("n_estimators", 400, 1500, step=100),
                 min_child_samples=trial.suggest_int("min_child_samples", 20, 300, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True), verbose=-1, n_jobs=-1)
        scores = []
        for k, (tr, va) in enumerate(folds):
            tr = tr & ok & sub
            va = va & ok
            m = lgb.LGBMRegressor(**p).fit(Xtr_all.loc[tr, cols], y[tr])
            scores.append(rmse(m.predict(Xva_all.loc[va, cols]), y[va]))
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    st.enqueue_trial({k: DEMAND_PARAMS[k] for k in ["num_leaves", "learning_rate", "n_estimators",
                                                    "min_child_samples", "subsample", "colsample_bytree", "reg_lambda"]})
    st.optimize(demand_obj, n_trials=a.demand_trials,
                callbacks=[lambda s, t: log(f"demand trial {t.number}: {t.value} best {s.best_value:.4f}")])
    best_d = {**DEMAND_PARAMS, **st.best_params}
    log("demand best CV", round(st.best_value, 4), best_d)

    # holdout: full ensemble (ratio + raw), trained on all data before the holdout
    trh = ((tg["date"] < HO_START - PURGE).values) & ok
    vah = ((tg["date"] >= HO_START) & (tg["date"] <= HO_END)).values & ok

    def ensemble_rmse(params):
        m1 = lgb.LGBMRegressor(**params).fit(Xtr_all.loc[trh, cols], np.clip(y[trh] / Xtr_all.loc[trh, "baseline"], 0, 4))
        m2 = lgb.LGBMRegressor(**params).fit(Xtr_all.loc[trh, cols], y[trh])
        Xv = Xva_all.loc[vah]
        p = 0.5 * m1.predict(Xv[cols]) * Xv["baseline"].values + 0.5 * m2.predict(Xv[cols])
        return rmse(np.clip(p, 0, Xv["capacity_mw"].values * 1.6), y[vah])

    ho_cur, ho_new = ensemble_rmse(DEMAND_PARAMS), ensemble_rmse(best_d)
    log(f"demand HOLDOUT rmse: current {ho_cur:.4f} vs tuned {ho_new:.4f}")
    accept_d = ho_new < ho_cur

    # ------------------------------------------------------------- trip data
    al = pd.read_csv(C.TRAIN_DIR / "task_a_labels.csv", parse_dates=["date"])
    prev = al[al["block"] == 3][["feeder_id", "date", "complaints_24h"]].copy()
    prev["date"] += pd.Timedelta(days=1)
    al = al.merge(prev.rename(columns={"complaints_24h": "complaints_snapshot"}), on=["feeder_id", "date"], how="left")
    al["group"] = C.TRAIN_GROUP
    al = al[al["date"] >= START].reset_index(drop=True)
    oof = pd.read_parquet(C.REPORTS / "oof_demand.parquet")
    dpred = oof.assign(demand_mw=oof["oof"]).drop(columns=["demand", "oof"])
    dpred["demand_mw"] = dpred["demand_mw"].fillna(dpred.groupby(["feeder_id", "hour"])["demand_mw"].transform("median"))
    afolds = tune_folds(al["date"])
    Xa_f = [build_trip_features(b, al, feeder_rates=feeder_trip_rates(al[tr]), demand_pred=dpred) for tr, _ in afolds]
    ya = al["trip"].values
    tcols = trip_feature_cols(Xa_f[0])
    log("trip features ready")

    def trip_obj(trial):
        p = dict(num_leaves=trial.suggest_int("num_leaves", 7, 63, log=True),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                 n_estimators=trial.suggest_int("n_estimators", 200, 1000, step=50),
                 min_child_samples=trial.suggest_int("min_child_samples", 40, 400, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 0.1, 30, log=True), verbose=-1, n_jobs=-1)
        aucs = []
        for (tr, va), Xa in zip(afolds, Xa_f):
            m = lgb.LGBMClassifier(**p).fit(Xa.loc[tr, tcols], ya[tr])
            aucs.append(roc_auc_score(ya[va], m.predict_proba(Xa.loc[va, tcols])[:, 1]))
        return float(np.mean(aucs))

    st2 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st2.enqueue_trial({k: TRIP_PARAMS[k] for k in ["num_leaves", "learning_rate", "n_estimators",
                                                   "min_child_samples", "subsample", "colsample_bytree", "reg_lambda"]})
    st2.optimize(trip_obj, n_trials=a.trip_trials,
                 callbacks=[lambda s, t: log(f"trip trial {t.number}: {t.value:.4f} best {s.best_value:.4f}")])
    best_t = {**TRIP_PARAMS, **st2.best_params}
    log("trip best CV AUC", round(st2.best_value, 4), best_t)

    trh = (al["date"] < HO_START - PURGE).values
    vah = ((al["date"] >= HO_START) & (al["date"] <= HO_END)).values
    Xah = build_trip_features(b, al, feeder_rates=feeder_trip_rates(al[trh]), demand_pred=dpred)

    def trip_ho(params):
        ps = []
        for s in (0, 1, 2):
            m = lgb.LGBMClassifier(**{**params, "random_state": s}).fit(Xah.loc[trh, tcols], ya[trh])
            ps.append(m.predict_proba(Xah.loc[vah, tcols])[:, 1])
        p = np.mean(ps, 0)
        return roc_auc_score(ya[vah], p), max(f1_score(ya[vah], p >= t) for t in np.arange(0.05, 0.4, 0.01))

    (auc_cur, f1_cur), (auc_new, f1_new) = trip_ho(TRIP_PARAMS), trip_ho(best_t)
    log(f"trip HOLDOUT auc: current {auc_cur:.4f} vs tuned {auc_new:.4f} (best-F1 {f1_cur:.3f} vs {f1_new:.3f})")
    accept_t = auc_new > auc_cur

    out = {
        "protocol": "Optuna TPE on 3 purged time folds (2025-03-08..2026-03-23); accepted only if better on untouched holdout 2026-04-01..2026-06-30",
        "demand": {"accepted": bool(accept_d), "params": best_d if accept_d else DEMAND_PARAMS,
                   "cv_rmse_best": st.best_value, "holdout_rmse_current": ho_cur, "holdout_rmse_tuned": ho_new,
                   "trials": len(st.trials)},
        "trip": {"accepted": bool(accept_t), "params": best_t if accept_t else TRIP_PARAMS,
                 "cv_auc_best": st2.best_value, "holdout_auc_current": auc_cur, "holdout_auc_tuned": auc_new,
                 "trials": len(st2.trials)},
    }
    (C.REPORTS / "tuned_params.json").write_text(json.dumps(out, indent=2))
    log("saved reports/tuned_params.json", {"demand_accepted": accept_d, "trip_accepted": accept_t})


if __name__ == "__main__":
    main()
