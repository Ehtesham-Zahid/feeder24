"""Score submissions against an answer key made by make_test_set.py.

    .venv/bin/python scripts/score.py --input datasets/new_windows --subs outputs_new
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.simulator import replay  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="datasets/new_windows")
    ap.add_argument("--subs", default="outputs_new")
    a = ap.parse_args()
    inp, subs = ROOT / a.input, ROOT / a.subs
    ans = ROOT / (a.input.rstrip("/") + "_answers")

    sa = pd.read_csv(subs / "submission_a.csv").merge(pd.read_csv(ans / "truth_a.csv"), on="row_id")
    print(f"Task A  ROC-AUC {roc_auc_score(sa['trip'], sa['trip_prob']):.4f}   F1 {f1_score(sa['trip'], sa['trip_flag']):.4f}"
          f"   (trips {int(sa['trip'].sum())} of {len(sa)}, flagged {int(sa['trip_flag'].sum())})")

    sb = pd.read_csv(subs / "submission_b.csv").merge(pd.read_csv(ans / "truth_b.csv"), on="row_id", suffixes=("", "_true"))
    o = sb[sb["observed"] == 1]
    err = o["demand_mw"] - o["demand_mw_true"]
    r2 = 1 - np.sum(err ** 2) / np.sum((o["demand_mw_true"] - o["demand_mw_true"].mean()) ** 2)
    print(f"Task B  RMSE {np.sqrt(np.mean(err ** 2)):.4f} MW   R² {r2:.4f}   (on {len(o)} observed feeder-hours)")

    rows = pd.read_csv(inp / "task_b_rows.csv").rename(columns={"window_id": "group"})
    rows["date"] = pd.to_datetime(rows["date"])
    truth = rows.merge(pd.read_csv(ans / "truth_b.csv"), on="row_id")[["group", "feeder_id", "date", "hour", "demand_mw"]]
    plan = rows.merge(pd.read_csv(subs / "submission_c.csv"), on="row_id")[["group", "feeder_id", "date", "hour", "shed"]]
    sup = pd.read_csv(inp / "station_supply.csv").rename(columns={"window_id": "group"})
    sup["date"] = pd.to_datetime(sup["date"])
    feeders = pd.read_csv(C.DATA / "feeders.csv")
    cost, br = replay(plan, truth, sup, feeders)
    none, _ = replay(plan.assign(shed=0), truth, sup, feeders)
    print(f"Task C  cost {cost:.1f}   vs shed-nothing {none:.1f}   ({100 * (1 - cost / none):.0f}% lower)"
          f"   breaker trips {int(br['overload_hours'].sum())} station-hours,"
          f" rule penalties {br['daily_penalty'].sum() + br['consecutive_penalty'].sum() + br['critical_penalty'].sum():.0f}")


if __name__ == "__main__":
    main()
