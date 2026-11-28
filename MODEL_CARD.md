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
| **Leakage**: `complaints_24h` in training is archived *after* trips (single-feature AUC 0.88); test value is a 00:00 snapshot | trained on the **previous day's block-3 count**. Verified: it relates to the previous day's trips the same way the test snapshot does (≈1.7 / 5.1 / 9.3 complaints after 0 / 1 / 2+ trips, vs 1.7 / 5.4 / 10.4 in test) |
| Feeder rearrangement: F12 lost ~40% of its load in Feb 2026 when F40 (same station) was commissioned | all load features are relative to each feeder's own last 7 days |

Result: 381k of 468k training feeder-hours are "clean demand".

## Features (`src/features.py`)
Every feature uses only what a test window provides: the 7 history days, the target-day weather forecast, calendar and the static feeder table. One code path builds training rows (sliding over history) and test rows.
* **Demand (65 features):** 7-day same-hour mean/median/max/std, yesterday and last week same hour, adjacent-hour profile, 1/3/7-day level and trend, hour share of the daily load. Forecast temperature, humidity, heat index, cooling degree, and temperature delta vs the same hour last week. Calendar (weekday, holidays ± 1 day, Ramadan, season). Static feeder attributes. Ratio versions of the lags.
* **Trip (59 features):** block-level forecast wind, rain, temperature and humidity. Trips in the last 1/3/7 days (by cause and same block), days since the last trip, station-wide trips. Last week's peak and mean load, voltage, shed hours. Forecast block peak ÷ capacity (from model B; in training, out-of-fold forecasts). Smoothed per-feeder and per-feeder-block trip rate (target encoding fitted inside each training fold). Weather×age and heat×loading interactions.
* **Removed after audit:** `feeder_age_days`. It's a disguised time counter, and every test value lies beyond the training range, so trees can't extrapolate it. Removing it costs nothing in CV.

## Forecast-error handling
Training history has observed weather, but test target days only have a forecast. Measured inside the test windows, the forecast day differs from the last observed day exactly as much as observed days differ from each other (std 2.648 vs 2.647 °C). So there's no detectable daily forecast bias. The forecast is only rougher hour to hour (mean |ΔT| 1.11 vs 0.86 °C), which is consistent with about 0.5 °C of independent hourly jitter.
- **Training and validation:** we add exactly that jitter (N(0, 0.5) to temperature, ±2 to humidity) to target-day weather only, with independent draws for training and validation.
- **Correction:** an earlier version compared against all-year training days, overestimated the error at about 1.5 °C, and trained on too-noisy weather. Correcting it improved Jul–Oct CV RMSE to **0.399 MW**.

## Models (`src/models.py`) and tuning
* **B:** an equal-weight average of three LightGBM regressors with different targets, for diversity:
  - demand ÷ 7-day baseline, which is robust to level shifts
  - raw MW
  - demand minus the same hour last week, with Huber loss

  Adding the third model improved both CV seasons (0.4087 → 0.4079 and 0.4637 → 0.4622). Varying the blend weight didn't help (0.5/0.5 was already best).
* **A:** a LightGBM classifier **bagged over 3 seeds**.
* **Optuna (TPE) hyperparameter search** (`scripts/tune_optuna.py`):
  - It runs only on **3 purged time folds from Mar 2025 – Mar 2026**.
  - **Apr–Jun 2026 is an untouched holdout.** Tuned params are adopted only if they also beat the current params there.
  - Demand objective: RMSE on forecast-noised weather (25 trials). Trip objective: AUC (40 trials).

  | | Current → tuned (holdout, never seen by Optuna) | Accepted |
  |---|---|---|
  | B | RMSE 0.4645 → **0.4637** | yes |
  | A | AUC 0.7961 → **0.7997**, best F1 0.362 → 0.371 | yes |

  Tuned **B**: 1100 trees, learning rate 0.025, 70 leaves, min_child 60, subsample 0.90, colsample 0.63.
  Tuned **A**: 300 trees, learning rate 0.016, **10 leaves, min_child 309**, colsample 0.47, L2 9.0. That's *more* regularized than before.
* **C:** a mixed-integer program per station-day (SciPy/HiGHS; 6 s per station-day offline, 2 s in the dashboard) that minimises priority-weighted unserved load. The constraints model:
  - the pick-up surge, exactly (k ≤ 3)
  - the 6 h/day and 2 h consecutive limits, as soft constraints with a penalty of 15
  - critical feeders as never shed
  - two MW-slack overload layers: one at forecast × (1 + margin), penalised at 0.25 × station loss ÷ buffer size, and one at the point forecast, penalised by the whole station's loss

  The buffer penalty of 0.25 was chosen on 3 independent sets of validation days. Both 0.1 and 0.5 were worse.

  An exact simulator of the 6 replay rules (`src/simulator.py`) scores every plan.

## Validation approach and results
4 contiguous time folds over Mar 2025 – Jun 2026 with an **8-day purge**, and a separate check on **Jul–Oct 2025** (the same months as the test windows). Demand is scored on **forecast-noised weather**. No tuning against the scoreboard.

| Metric (out-of-fold) | Before audit | **Now** |
|---|---|---|
| B RMSE, Jul–Oct, test-like forecast weather | 0.421 | **0.399 MW** (3-model ensemble, corrected noise) |
| B RMSE, Jul–Oct, perfect weather (old protocol) | 0.401 | 0.405 |
| B R², Jul–Oct, forecast weather | — | 0.944 |
| B RMSE, all folds, forecast weather | — | 0.392 (baselines: 7-day mean 0.756, last week 0.741) |
| **A ROC-AUC**, all folds | 0.770 | **0.775** (Jul–Oct 0.771) |
| **A F1** at the cut-off | 0.287 | **0.290** (P 0.23, R 0.38) |

On the hard stress set (supply 58–95% of demand, a forecast that runs 2.5 °C hot, dirty files):
- demand RMSE improved 0.544 → **0.482**
- shedding cost improved 62.7k → **61.1k**

**Classification cut-off:** `trip_flag = trip_prob ≥ 0.135`. It's the median of the plateau within 0.005 of the best out-of-fold F1, fixed before any test score. The base rate is 5.3%.

**Shedding safety margin:** **0.10**, with buffer penalty **0.25**. Plans were replayed against real demand on **3 independent sets of 36 Jul–Oct validation days**, using realistic forecast-error OOF predictions. Validation supply was synthesised from the supply ÷ forecast ratio profiles seen in the test inputs.

| Margin / buffer penalty | Total cost over 3 day-sets |
|---|---|
| **0.10 / 0.25** | **101.8k** |
| 0.10 / 0.50 | 103.5k |
| 0.08 / 0.50 (previous) | 103.6k |
| 0.12 / 0.25 | 103.6k |
| 0.08 / 0.25 | 105.7k |

The full table is in `reports/margin_selection.csv`. One day-set costs about 31k against about 159k with no plan, so the plan cuts cost by **about 80%**. On the stress set, shedding cost fell 61.1k → **57.3k**.

**Tried and rejected** (not better on held-out days):
- an adaptive per-station-day margin chosen by Monte-Carlo (cost 37.9k vs 33.6k fixed; the error simulation is too pessimistic)
- blending a logistic regression into Task A (+0.0005 AUC, which is noise)
- 2 stacked noise draws for B (mixed results across seasons)
- feature interactions, a feeder-ID categorical, and temperature sensitivity Forecast error used for the risk simulation: σ = 6.5% at station level and 10.8% at feeder level.

## Size and run time
* Models: **9.3 MB**.
* Full training with CV and margin tuning: about 11 min. Optuna search: about 22 min (one-off).
* **Inference on all 15 test windows:** about 50 s with the 6 s solver (submission run), or about 25 s with the dashboard's 2 s solver.

## Limitations
- Forecast error is estimated indirectly, so its exact size is uncertain.
- Task C validation supply is synthetic.
- "Off-hours" for rules 5 and 6 are interpreted as instructed shed hours. Each target day starts with k = 0.
- `datasets/new_windows` and `datasets/stress_test` reuse training days, so they test robustness, not generalization.
