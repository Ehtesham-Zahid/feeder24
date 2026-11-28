"""Inference pipeline: a test-style folder in, predictions + plan + submissions out.

Used by both the CLI (run.py) and the dashboard (app.py). No retraining, no
manual steps: it loads the saved models from models/ and runs everything.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data import load_folder
from .features import build_demand_features, build_trip_features
from .planner import make_plan
from .simulator import replay, replay_station_day


@dataclass
class Result:
    sub_a: pd.DataFrame
    sub_b: pd.DataFrame
    sub_c: pd.DataFrame
    demand: pd.DataFrame          # row-level hourly table with forecast, shed, station
    trips: pd.DataFrame           # row-level block table with probabilities
    supply: pd.DataFrame
    station_hourly: pd.DataFrame  # station x hour: supply, forecast, planned draw, overload prob
    costs: pd.DataFrame           # station-day: planned cost vs do-nothing
    quality: dict
    timings: dict
    meta: dict
    Xb: pd.DataFrame = field(repr=False, default=None)
    Xa: pd.DataFrame = field(repr=False, default=None)
    feeders: pd.DataFrame = field(repr=False, default=None)
    hourly_hist: pd.DataFrame = field(repr=False, default=None)
    trip_hist: pd.DataFrame = field(repr=False, default=None)


def load_models(models_dir: Path = C.MODELS):
    models_dir = Path(models_dir)
    dm = joblib.load(models_dir / "demand_model.joblib")
    tm = joblib.load(models_dir / "trip_model.joblib")
    meta = json.loads((models_dir / "meta.json").read_text())
    return dm, tm, meta


# Expected input layout (same as data/test). window_id is optional (a folder without it is one window).
REQUIRED = {
    "meter_readings.csv": ["feeder_id", "ts", "load", "voltage_kv"],
    "shedding_log.csv": ["feeder_id", "date", "start_time", "end_time"],
    "trip_log.csv": ["feeder_id", "trip_time", "restored_time", "cause"],
    "weather.csv": ["ts_local", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"],
    "task_a_rows.csv": ["row_id", "feeder_id", "date", "block", "complaints_24h"],
    "task_b_rows.csv": ["row_id", "feeder_id", "date", "hour"],
    "station_supply.csv": ["grid_station", "date", "hour", "available_mw"],
}


class FolderFormatError(ValueError):
    """The folder is not in the data/test layout. .problems lists what is wrong."""

    def __init__(self, folder, problems):
        self.folder, self.problems = str(folder), problems
        super().__init__(f"Folder {folder} is not in the data/test format: " + "; ".join(problems))


def validate_folder(folder: Path) -> list[str]:
    """Return a list of human-readable problems (empty = folder is usable)."""
    folder = Path(folder)
    if not folder.is_dir():
        return [f"folder does not exist: {folder}"]
    problems = []
    known = set(pd.read_csv(C.DATA / "feeders.csv")["feeder_id"])
    for name, cols in REQUIRED.items():
        f = folder / name
        if not f.exists():
            problems.append(f"missing file `{name}`")
            continue
        try:
            head = pd.read_csv(f, nrows=200)
        except Exception as e:  # unreadable / not CSV
            problems.append(f"`{name}` cannot be read as CSV ({e.__class__.__name__})")
            continue
        miss = [c for c in cols if c not in head.columns]
        if miss:
            problems.append(f"`{name}` is missing columns {', '.join(miss)} (found: {', '.join(map(str, head.columns[:8]))})")
        elif "feeder_id" in head.columns:
            unknown = sorted(set(head["feeder_id"].astype(str)) - known)
            if unknown:
                problems.append(f"`{name}` has feeders not in feeders.csv: {', '.join(unknown[:5])}")
    return problems


def _check_folder(folder: Path) -> list[str]:
    return validate_folder(folder)


def monte_carlo_risk(demand: pd.DataFrame, supply: pd.DataFrame, feeders: pd.DataFrame,
                     sigma_station: float, sigma_feeder: float, n_sims: int = 60, seed: int = 7):
    """Simulate forecast errors to estimate the plan's expected cost and per-hour overload probability."""
    rng = np.random.default_rng(seed)
    f = feeders.set_index("feeder_id")
    sup = supply.set_index(["group", "grid_station", "date", "hour"])["available_mw"]
    rows, hourly = [], []
    for (g, st, d), part in demand.groupby(["group", "grid_station", "date"]):
        fids = sorted(part["feeder_id"].unique())
        P = part.pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(index=fids, columns=range(24)).fillna(0).values
        X = part.pivot(index="feeder_id", columns="hour", values="shed").reindex(index=fids, columns=range(24)).fillna(0).values
        S = np.array([sup.get((g, st, d, h), 1e9) for h in range(24)])
        w = f.loc[fids, "priority_weight"].values
        cr = f.loc[fids, "critical"].values
        costs, costs0, ov = [], [], np.zeros(24)
        for _ in range(n_sims):
            eps = 1 + sigma_station * rng.standard_normal() + sigma_feeder * rng.standard_normal(P.shape)
            T = np.clip(P * eps, 0, None)
            r = replay_station_day(T, X, S, w, cr)
            costs.append(r["total"])
            ov += r["hourly_overload"]
            costs0.append(replay_station_day(T, np.zeros_like(X), S, w, cr)["total"])
        point = replay_station_day(P, X, S, w, cr)
        point0 = replay_station_day(P, np.zeros_like(X), S, w, cr)
        rows.append({"group": g, "grid_station": st, "date": d,
                     "planned_cost": point["total"], "expected_cost": float(np.mean(costs)),
                     "cost_p90": float(np.quantile(costs, 0.9)),
                     "no_shed_cost": point0["total"], "no_shed_expected": float(np.mean(costs0)),
                     "shed_feeder_hours": int(X[~cr.astype(bool)].sum()),
                     "unserved_mwh": float((P * X).sum()),
                     "overload_hours_planned": point["overload_hours"]})
        draw = point["hourly_draw"]
        for h in range(24):
            hourly.append({"group": g, "grid_station": st, "date": d, "hour": h,
                           "available_mw": S[h], "forecast_mw": float(P[:, h].sum()),
                           "planned_draw_mw": float(draw[h]), "overload_prob": float(ov[h] / n_sims),
                           "n_shed": int(X[:, h].sum()), "shed_mw": float((P[:, h] * X[:, h]).sum())})
    return pd.DataFrame(rows), pd.DataFrame(hourly)


def run(folder: str | Path, models_dir: Path = C.MODELS, margin: float | None = None,
        supply_scale: float = 1.0, n_sims: int = 60, progress=None, time_limit: float = 2.0) -> Result:
    folder = Path(folder)
    problems = validate_folder(folder)
    if problems:
        raise FolderFormatError(folder, problems)
    tick = time.time()
    timings = {}
    say = progress or (lambda *_: None)

    say("Loading models", 0.02)
    dm, tm, meta = load_models(models_dir)
    margin = meta["margin"] if margin is None else margin

    say("Loading and cleaning data", 0.08)
    b = load_folder(folder)
    timings["load_clean_s"] = round(time.time() - tick, 2)

    # ---------------- Task B ----------------
    say("Forecasting demand (Task B)", 0.25)
    t0 = time.time()
    rb = pd.read_csv(folder / "task_b_rows.csv")
    rb = rb.rename(columns={"window_id": "group"}) if "window_id" in rb else rb.assign(group=C.TRAIN_GROUP)
    rb["date"] = pd.to_datetime(rb["date"])
    Xb = build_demand_features(b, rb)
    rb["demand_mw"] = dm.predict(Xb)
    timings["task_b_s"] = round(time.time() - t0, 2)

    # ---------------- Task A ----------------
    say("Scoring trip risk (Task A)", 0.45)
    t0 = time.time()
    ra = pd.read_csv(folder / "task_a_rows.csv")
    ra = ra.rename(columns={"window_id": "group"}) if "window_id" in ra else ra.assign(group=C.TRAIN_GROUP)
    ra["date"] = pd.to_datetime(ra["date"])
    ra["complaints_snapshot"] = ra["complaints_24h"]
    Xa = build_trip_features(b, ra, feeder_rates=tm.rates,
                             demand_pred=rb[["group", "feeder_id", "date", "hour", "demand_mw"]])
    ra["trip_prob"] = tm.predict_proba(Xa)
    ra["trip_flag"] = (ra["trip_prob"] >= tm.threshold).astype(int)
    timings["task_a_s"] = round(time.time() - t0, 2)

    # ---------------- Task C ----------------
    say("Optimising shedding plan (Task C)", 0.6)
    t0 = time.time()
    sup = pd.read_csv(folder / "station_supply.csv")
    sup = sup.rename(columns={"window_id": "group"}) if "window_id" in sup else sup.assign(group=C.TRAIN_GROUP)
    sup["date"] = pd.to_datetime(sup["date"])
    sup["available_mw"] = sup["available_mw"] * supply_scale
    plan = make_plan(rb[["group", "feeder_id", "date", "hour", "demand_mw"]], sup, b.feeders, margin=margin,
                     time_limit=time_limit)
    rb = rb.merge(plan[["group", "feeder_id", "date", "hour", "shed"]], on=["group", "feeder_id", "date", "hour"], how="left")
    rb["shed"] = rb["shed"].fillna(0).astype(int)
    f = b.feeders.set_index("feeder_id")
    rb["grid_station"] = rb["feeder_id"].map(f["grid_station"])
    rb["critical"] = rb["feeder_id"].map(f["critical"])
    rb["priority_weight"] = rb["feeder_id"].map(f["priority_weight"])
    rb["category"] = rb["feeder_id"].map(f["category"])
    timings["task_c_s"] = round(time.time() - t0, 2)

    say("Simulating plan risk", 0.8)
    t0 = time.time()
    costs, station_hourly = monte_carlo_risk(rb, sup, b.feeders, meta["sigma_station"], meta["sigma_feeder"], n_sims=n_sims)
    timings["risk_sim_s"] = round(time.time() - t0, 2)

    sub_a = ra[["row_id", "trip_prob", "trip_flag"]].sort_values("row_id").reset_index(drop=True)
    sub_b = rb[["row_id", "demand_mw"]].sort_values("row_id").reset_index(drop=True)
    sub_c = rb[["row_id", "shed"]].sort_values("row_id").reset_index(drop=True)
    sub_a["trip_prob"] = sub_a["trip_prob"].round(6)
    sub_b["demand_mw"] = sub_b["demand_mw"].round(4)
    _validate(sub_a, sub_b, sub_c, ra, rb)
    timings["total_s"] = round(time.time() - tick, 2)
    ra["grid_station"] = ra["feeder_id"].map(f["grid_station"])
    say("Done", 1.0)
    return Result(sub_a=sub_a, sub_b=sub_b, sub_c=sub_c, demand=rb, trips=ra, supply=sup,
                  station_hourly=station_hourly, costs=costs, quality=b.quality, timings=timings,
                  meta={**meta, "margin_used": margin, "supply_scale": supply_scale},
                  Xb=Xb, Xa=Xa, feeders=b.feeders, hourly_hist=b.hourly, trip_hist=b.trips)


def _validate(a, bb, c, ra, rb):
    assert len(a) == len(ra) and a["row_id"].is_unique, "submission_a row mismatch"
    assert len(bb) == len(rb) and bb["row_id"].is_unique, "submission_b row mismatch"
    assert len(c) == len(rb), "submission_c row mismatch"
    assert a["trip_prob"].between(0, 1).all() and a["trip_flag"].isin([0, 1]).all()
    assert bb["demand_mw"].notna().all() and (bb["demand_mw"] >= 0).all()
    assert c["shed"].isin([0, 1]).all()


def write_submissions(res: Result, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, df in [("submission_a.csv", res.sub_a), ("submission_b.csv", res.sub_b), ("submission_c.csv", res.sub_c)]:
        p = out_dir / name
        df.to_csv(p, index=False)
        paths.append(p)
    return paths
