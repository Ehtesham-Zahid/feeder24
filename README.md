# ⚡ FEEDER-24 · Grid Control Room

Next-day decision support for a power distribution company: **hour-by-hour demand forecast**,
**unplanned-trip risk**, and an **optimised load-shedding plan** for 40 feeders on 5 grid stations.
It goes straight from raw field exports to downloadable submissions. *Technoverse 5.0 · Machine Learning track.*

| Task | What it answers | Approach |
|---|---|---|
| **A · Trip risk** | P(at least one unplanned trip) per feeder × 6-h block | LightGBM classifier on weather stress, recent trip history, forecast loading vs capacity, asset age; leakage-free complaints signal; cut-off fixed on out-of-fold F1 |
| **B · Demand** | MW each feeder would draw if left on, per hour | LightGBM ensemble (ratio-to-baseline + raw MW) on 7-day cleaned history, weather forecast deltas, calendar |
| **C · Shedding** | Which feeders to switch off and when | Mixed-integer program (SciPy/HiGHS) per station-day: minimises priority-weighted unserved load, models pick-up surges, rotation rules and breaker overloads; safety margin tuned by exact-rule replay |

## Quick start

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
# (or: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt)

# 1. train everything (≈5 min, writes models/ and reports/)
.venv/bin/python -m src.train

# 2a. dashboard
.venv/bin/streamlit run app.py

# 2b. or command line
.venv/bin/python run.py --input data/test --out outputs
```

The trained models are committed in `models/`, so step 1 is optional.

## The dashboard

* **Input:** the bundled `data/test` folder, any folder path, or an uploaded ZIP in the same layout.
* **Station view:** supply vs stacked feeder forecast, the shedding schedule heat-map, trip-risk heat-map,
  breaker-trip probability per hour, and an auto-written engineer briefing.
* **Overview:** shortfall heat-map across every day and station, plan cost vs doing nothing.
* **Feeder drill-down:** 7-day history (shed and trip hours marked) → forecast with an 80% band, plus SHAP
  explanations of the peak-hour forecast and the riskiest block.
* **What-if lab:** cut supply, sweep the safety margin, and re-solve the MILP live to see expected cost, P90 cost and breaker trips.
* **Data quality:** every repair applied to the uploaded folder, counted.
* **Model performance:** cross-validated metrics, feature importance, threshold curve, margin tuning.
* **Downloads:** `submission_a/b/c.csv`, a ZIP of everything, and a printable HTML control-room report.

## Repository layout

```
src/
  config.py      constants and cost-rule parameters
  data.py        loading + cleaning (UTC→PKT, kW→MW, dedupe, midnight-wrap, outage/pick-up masking)
  features.py    leakage-safe feature engineering (only 7-day history + forecast + calendar)
  models.py      DemandModel (2×LightGBM ensemble), TripModel
  planner.py     MILP shedding planner + greedy fallback
  simulator.py   exact replay of the 6 cost rules
  pipeline.py    folder → predictions → plan → risk simulation → submissions
  report.py      briefings, HTML report, ZIP bundle
  train.py       CV, cut-off, margin tuning, final fit
app.py           Streamlit dashboard
run.py           CLI
scripts/         exploratory analysis used to discover the data issues
models/          trained models + meta.json (metrics, cut-off, margin)
reports/         validation artefacts
MODEL_CARD.md
```

See **[MODEL_CARD.md](MODEL_CARD.md)** for data preparation, validation, results, cut-off, safety margin, model size and run time.

## Testing on a new dataset

```bash
# 1. cut fresh windows (raw, dirty, same layout as data/test) + an answer key
.venv/bin/python scripts/make_test_set.py --windows 10 --seed 42 --out datasets/new_windows
# 2. run the models on it (or load the folder / datasets/new_windows.zip in the dashboard)
.venv/bin/python run.py --input datasets/new_windows --out outputs_new
# 3. score A (AUC, F1), B (RMSE, R²) and C (exact replay cost)
.venv/bin/python scripts/score.py --input datasets/new_windows --subs outputs_new
```
Change `--seed`, `--windows`, `--start/--end` or `--supply-low/--supply-high` for different scenarios.
The target days come from the training history, so these scores are optimistic. `data/test` is the real unseen benchmark.

### Hard stress test
```bash
.venv/bin/python scripts/make_test_set.py --stress --windows 15 --seed 2024 --start 2026-04-15 --out datasets/stress_test
.venv/bin/python run.py --input datasets/stress_test --out outputs_stress
.venv/bin/python scripts/score.py --input datasets/stress_test --subs outputs_stress
```
`--stress` gives supply at 58–95% of demand, a heat-wave forecast bias (+2.5 °C ± 1.8), 6% dropped meter rows, 3% duplicates,
6 feeder-windows switched to kW, and 40% of trip causes blanked. A ready-made copy is in `datasets/stress_test` (+ `.zip`).
