"""Model wrappers: demand (Task B) and trip risk (Task A)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

DEMAND_PARAMS = dict(n_estimators=900, learning_rate=0.045, num_leaves=63, min_child_samples=50,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1)
TRIP_PARAMS = dict(n_estimators=450, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=-1)


class DemandModel:
    """Ensemble of two LightGBM regressors:
    * 'ratio' learns demand / baseline (robust to feeder level shifts, rearrangements, unit changes)
    * 'raw' learns demand in MW directly
    Final prediction = average of the two."""

    def __init__(self, cols: list[str]):
        self.cols = cols
        self.m_ratio = lgb.LGBMRegressor(**DEMAND_PARAMS)
        self.m_raw = lgb.LGBMRegressor(**DEMAND_PARAMS)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        m = y.notna()
        self.m_ratio.fit(X.loc[m, self.cols], (y[m] / X.loc[m, "baseline"]).clip(0, 4))
        self.m_raw.fit(X.loc[m, self.cols], y[m])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p1 = self.m_ratio.predict(X[self.cols]) * X["baseline"].values
        p2 = self.m_raw.predict(X[self.cols])
        cap = X["capacity_mw"].values * 1.6
        return np.clip(0.5 * p1 + 0.5 * p2, 0.0, cap)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row feature contributions (SHAP values) of the raw-MW model, for explanations."""
        c = self.m_raw.predict(X[self.cols], pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=self.cols, index=X.index).assign(_bias=c[:, -1])

    def importance(self) -> pd.Series:
        g = self.m_raw.booster_.feature_importance("gain") + self.m_ratio.booster_.feature_importance("gain")
        return pd.Series(g / g.sum(), index=self.cols).sort_values(ascending=False)


class TripModel:
    def __init__(self, cols: list[str], threshold: float = 0.15):
        self.cols = cols
        self.threshold = threshold
        self.m = lgb.LGBMClassifier(**TRIP_PARAMS)
        self.rates: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.m.fit(X[self.cols], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(X[self.cols])[:, 1]

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        c = self.m.predict_proba(X[self.cols], pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=self.cols, index=X.index).assign(_bias=c[:, -1])

    def importance(self) -> pd.Series:
        g = self.m.booster_.feature_importance("gain")
        return pd.Series(g / g.sum(), index=self.cols).sort_values(ascending=False)
