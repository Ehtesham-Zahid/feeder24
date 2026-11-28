"""FEEDER-24 command-line runner.

    python run.py --input data/test --out outputs
    python run.py --input /path/to/new_windows --margin 0.08 --station GS3 --window 4

Loads the trained models, runs Tasks A, B and C on a folder in the data/test layout,
writes submission_a/b/c.csv plus an HTML report, and prints a control-room summary.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from src import config as C
from src.pipeline import FolderFormatError, run, write_submissions
from src.report import briefing_lines, html_report


def main():
    ap = argparse.ArgumentParser(description="FEEDER-24 next-day planner")
    ap.add_argument("--input", default=str(C.TEST_DIR), help="folder in data/test layout")
    ap.add_argument("--out", default=str(C.OUTPUTS), help="output folder")
    ap.add_argument("--margin", type=float, default=None, help="override the tuned safety margin")
    ap.add_argument("--supply-scale", type=float, default=1.0, help="what-if: scale station supply")
    ap.add_argument("--station", default=None, help="print the briefing for this station (e.g. GS1)")
    ap.add_argument("--window", type=int, default=None, help="print the briefing for this window id")
    ap.add_argument("--sims", type=int, default=60, help="Monte-Carlo simulations per station-day")
    ap.add_argument("--solver-seconds", type=float, default=6.0,
                    help="optimiser time per station-day (more = better plans; the dashboard uses 2)")
    args = ap.parse_args()

    t = time.time()
    last = [0.0]

    def progress(msg, frac):
        print(f"  [{time.time() - t:5.1f}s] {msg}", flush=True)

    print(f"FEEDER-24 · running models on {args.input}")
    try:
        res = run(args.input, margin=args.margin, supply_scale=args.supply_scale, n_sims=args.sims, progress=progress,
                  time_limit=args.solver_seconds)
    except FolderFormatError as e:
        print(f"ERROR: {e.folder} is not in the data/test format:")
        for p in e.problems:
            print("  -", p.replace("`", ""))
        print("Expected the 7 CSVs of data/test (meter_readings, shedding_log, trip_log, weather, "
              "task_a_rows, task_b_rows, station_supply) for feeders F01-F40.")
        sys.exit(1)
    paths = write_submissions(res, Path(args.out))
    rep = Path(args.out) / "daily_plan_report.html"
    rep.write_text(html_report(res), encoding="utf-8")

    co = res.costs
    print("\n=== Summary ===")
    print(f"windows: {res.demand['group'].nunique()}  feeders: {res.demand['feeder_id'].nunique()}  "
          f"rows A/B/C: {len(res.sub_a)}/{len(res.sub_b)}/{len(res.sub_c)}")
    print(f"trip alerts: {int(res.sub_a['trip_flag'].sum())} (cut-off {res.meta['threshold']:.3f})   "
          f"shed feeder-hours: {int(res.sub_c['shed'].sum())}   margin: {res.meta['margin_used']:.2f}")
    print(f"expected cost: {co['expected_cost'].sum():.1f}  vs no plan: {co['no_shed_expected'].sum():.1f}  "
          f"({100 * (1 - co['expected_cost'].sum() / co['no_shed_expected'].sum()):.0f}% lower)")
    print("timings:", res.timings)
    table = co.assign(date=pd.to_datetime(co["date"]).dt.strftime("%Y-%m-%d")).pivot(index="date", columns="grid_station", values="expected_cost")
    print("\nexpected cost by day x station:\n" + table.round(1).to_string())
    groups = [args.window] if args.window is not None else sorted(res.demand["group"].unique())[:1]
    stations = [args.station] if args.station else sorted(res.demand["grid_station"].unique())
    for g in groups:
        for s in stations:
            print("\n" + "\n".join("  " + l.replace("**", "") for l in briefing_lines(res, g, s)))
    print("\nwritten:", *[str(p) for p in paths], str(rep), sep="\n  ")


if __name__ == "__main__":
    main()
