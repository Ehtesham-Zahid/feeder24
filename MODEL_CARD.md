# MODEL CARD — FEEDER-24

**Team deliverable · Technoverse 5.0 ML.** Next-day trip risk (A), demand forecast (B) and shedding plan (C) for 40 feeders and 5 grid stations.

## Data preparation (`src/data.py`)
| Issue found | Fix |
|---|---|
| Meter `ts` is UTC | +5 h → PKT |
| 2,273 duplicate meter rows (identical) | dropped |
| 7 feeders (F04, F05, F13, F15, F24, F26, F33) report **kW** for months (values up to 11,000) | readings > 50 ÷ 1000 |
| 12,830 missing meter hours | left as NaN, never imputed into targets |
| Shedding log: DD/MM/YYYY; 1,078 entries cross midnight (`end < start`) | parsed; end moved to next day |
| Meter = 0 (voltage 0) while shed or tripped; partial-hour sheds under-read | hourly off-fraction from logs; these hours excluded from demand targets |
| **Pick-up**: first hour after k shed hours is inflated (measured +16% at k=1, +29% at k=2) | excluded from demand targets (demand = load *if left on*) |
| Hour after a trip restoration, unexplained zero hours, readings > 1.6× capacity, pre-commissioning (F40) | excluded |
| **Leakage**: `complaints_24h` in training is archived *after* trips (single-feature AUC 0.88); test value is a 00:00 snapshot | trained on the **previous day's block-3 count**, the same quantity as the snapshot |
| Feeder rearrangement: F12 lost ~40% of its load in Feb 2026 when F40 (same station) was commissioned | all load features are relative to each feeder's own last 7 days |

Result: 381k of 468k training feeder-hours are "clean demand".

## Features (`src/features.py`)
Every feature uses only what a test window provides: the 7 history days, the target-day weather forecast, calendar and the static feeder table. One code path builds training rows (sliding over history) and test rows.
* **Demand (66 features):** 7-day same-hour mean/median/max/std, yesterday and last week same hour, adjacent-hour profile, 1/3/7-day level and trend, hour share of the daily load. Forecast temperature, humidity, heat index, cooling degree, and **temperature delta vs the same hour last week**. Calendar (weekday, holidays ± 1 day, Ramadan, season). Static feeder attributes. Ratio versions of the lags.
* **Trip (60 features):** block-level forecast wind, rain, temperature and humidity. Trips in the last 1/3/7 days (by cause and same block), days since the last trip, station-wide trips. Last week's peak and mean load, voltage, shed hours. **Forecast block peak ÷ capacity** (from model B; in training, out-of-fold forecasts). Smoothed per-feeder and per-feeder-block trip rate (target encoding fitted inside each training fold). Interaction terms: wind×rain×age and heat×loading.

## Models (`src/models.py`) and tuning
* **B:** an average of two LightGBM regressors (900 trees, 63 leaves, lr 0.045). One predicts demand ÷ 7-day baseline, which is robust to level shifts; the other predicts raw MW. Output is clipped to [0, 1.6 × capacity].
* **A:** LightGBM classifier (450 trees, 15 leaves, lr 0.03, strong regularisation, min_child 100).
* **C:** a mixed-integer program per station-day (SciPy/HiGHS, 2-second limit, solved in parallel) that minimises priority-weighted unserved load. The constraints model:
  - the pick-up surge, exactly (k ≤ 3)
  - the 6 h/day and 2 h consecutive limits, as soft constraints with a penalty of 15
  - critical feeders as never shed
  - two MW-slack overload layers: one at forecast × (1 + margin), penalised in proportion to the trip risk, and one at the point forecast, penalised by the whole station's loss

  A greedy fallback is used if the solver fails. An exact simulator of all 6 replay rules (`src/simulator.py`) scores every plan.

## Validation approach
4 contiguous time folds over Mar 2025 – Jun 2026 with an **8-day purge**, and a separate check on **Jul–Oct 2025** (the same season as the test windows). No tuning against the scoreboard.

| Metric | All CV folds | Jul–Oct 2025 |
|---|---|---|
| **B** RMSE (MW) | **0.382** | **0.401** |
| B R² | 0.949 | 0.946 |
| Baselines: 7-day same-hour mean / last week | 0.756 / 0.741 | |
| **A** ROC-AUC | **0.770** | **0.767** |
| A F1 at the cut-off | 0.287 (P 0.24, R 0.36) | 0.283 |

**Classification cut-off:** `trip_flag = trip_prob ≥ 0.13`. It's the median of the plateau within 0.005 of the best out-of-fold F1, fixed before any test score. The base rate is 5.3%.

**Shedding safety margin:** **0.08**. Plans for 36 Jul–Oct validation days were replayed against real demand with the exact rules. Validation supply was synthesised from the supply ÷ forecast ratio profiles seen in the test inputs.

| Margin | 0 | 0.04 | **0.08** | 0.12 | 0.20 |
|---|---|---|---|---|---|
| Cost | 47.4k | 30.1k | **28.5k** | 31.8k | 42.2k |

The no-plan cost is 153k, so the plan cuts cost by **81%**. Forecast error used for the risk simulation: σ = 6.0% at station level and 10.7% at feeder level.

## Size and run time
* Models: **4.6 MB** (demand 4.2 MB, trip 0.34 MB).
* Full training with CV and margin tuning: about 9.5 min on an 8-core laptop.
* **Inference on all 15 test windows** (load, clean, A, B, C, Monte-Carlo risk): **about 20 s**. Most of that is the MILP. On 5 windows it takes 13 s.

## Limitations
- Training uses observed weather, but test days use a forecast, so real error on test days will be somewhat higher.
- Task C validation supply is synthetic.
- "Off-hours" for rules 5 and 6 are interpreted as instructed shed hours. Each target day starts with k = 0.
