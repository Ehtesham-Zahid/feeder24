"""Model wrappers: demand (Task B) and trip risk (Task A)."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

DEMAND_PARAMS = dict(n_estimators=900, learning_rate=0.045, num_leaves=63, min_child_samples=50,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1)
TRIP_PARAMS = dict(n_estimators=450, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=-1)


DEFAULT_DEMAND_PARAMS, DEFAULT_TRIP_PARAMS = dict(DEMAND_PARAMS), dict(TRIP_PARAMS)


def tuned_params(kind: str) -> dict:
    """Optuna-tuned params from reports/tuned_params.json, only if they passed the holdout check."""
    f = Path(__file__).resolve().parent.parent / "reports" / "tuned_params.json"
    default = DEFAULT_DEMAND_PARAMS if kind == "demand" else DEFAULT_TRIP_PARAMS
    if f.exists():
        t = json.loads(f.read_text()).get(kind, {})
        if t.get("accepted"):
            return {**default, **t["params"], "verbose": -1, "n_jobs": -1}
    return dict(default)


class DemandModel:
    """Ensemble of three LightGBM regressors with different targets (diversity):
    * 'ratio' learns demand / 7-day baseline (robust to level shifts, rearrangements, unit changes)
    * 'raw'   learns demand in MW directly
    * 'resid' learns demand minus the same hour last week, with Huber loss (robust to outliers)
    Final prediction = equal-weight average (validated: better than any pair on both CV seasons)."""

    def __init__(self, cols: list[str], params: dict | None = None):
        self.cols = cols
        self.params = params or tuned_params("demand")
        self.m_ratio = lgb.LGBMRegressor(**self.params)
        self.m_raw = lgb.LGBMRegressor(**self.params)
        self.m_resid = lgb.LGBMRegressor(**{**self.params, "objective": "huber"})

    @staticmethod
    def _anchor(X: pd.DataFrame) -> np.ndarray:
        return X["lag7"].fillna(X["baseline"]).values

    def fit(self, X: pd.DataFrame, y: pd.Series):
        m = y.notna()
        Xm = X.loc[m]
        self.m_ratio.fit(Xm[self.cols], (y[m] / Xm["baseline"]).clip(0, 4))
        self.m_raw.fit(Xm[self.cols], y[m])
        self.m_resid.fit(Xm[self.cols], y[m].values - self._anchor(Xm))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p1 = self.m_ratio.predict(X[self.cols]) * X["baseline"].values
        p2 = self.m_raw.predict(X[self.cols])
        cap = X["capacity_mw"].values * 1.6
        if getattr(self, "m_resid", None) is None:          # models saved before the 3-model ensemble
            return np.clip(0.5 * p1 + 0.5 * p2, 0.0, cap)
        p3 = self.m_resid.predict(X[self.cols]) + self._anchor(X)
        return np.clip((p1 + p2 + p3) / 3, 0.0, cap)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row feature contributions (SHAP values) of the raw-MW model, for explanations."""
        c = self.m_raw.predict(X[self.cols], pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=self.cols, index=X.index).assign(_bias=c[:, -1])

    def importance(self) -> pd.Series:
        g = self.m_raw.booster_.feature_importance("gain") + self.m_ratio.booster_.feature_importance("gain")
        return pd.Series(g / g.sum(), index=self.cols).sort_values(ascending=False)


class TripModel:
    """LightGBM classifier bagged over 3 random seeds (more stable probabilities)."""

    def __init__(self, cols: list[str], threshold: float = 0.15, params: dict | None = None, seeds=(0, 1, 2)):
        self.cols = cols
        self.threshold = threshold
        self.params = params or tuned_params("trip")
        self.ms = [lgb.LGBMClassifier(**{**self.params, "random_state": s}) for s in seeds]
        self.rates: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        for m in self.ms:
            m.fit(X[self.cols], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict_proba(X[self.cols])[:, 1] for m in self.ms], axis=0)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        c = np.mean([m.predict_proba(X[self.cols], pred_contrib=True) for m in self.ms], axis=0)
        return pd.DataFrame(c[:, :-1], columns=self.cols, index=X.index).assign(_bias=c[:, -1])

    def importance(self) -> pd.Series:
        g = np.sum([m.booster_.feature_importance("gain") for m in self.ms], axis=0)
        return pd.Series(g / g.sum(), index=self.cols).sort_values(ascending=False)
