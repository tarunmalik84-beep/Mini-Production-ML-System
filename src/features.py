"""Stateless + stateful feature engineering shared by training and serving.

Everything here lives inside the serialized sklearn Pipeline, so serving code
never re-implements a transformation (no training/serving skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import PCA_FEATURES

SECONDS_PER_DAY = 86_400.0


class FraudFeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw transaction -> model feature frame.

    * ``log_amount`` = log1p(clip(Amount, 0, amount_cap_)) — heavy-tailed amount
      compressed; the cap is the 99.99th percentile *learned on train only*.
    * ``hour_sin``/``hour_cos`` — cyclical time-of-day derived from ``Time``
      (seconds since the first transaction). Raw ``Time`` is deliberately NOT a
      feature: it is monotonically increasing, so a model would learn the
      calendar position of the training window rather than fraud behaviour.
    * V1..V28 clipped to train-fitted [0.01%, 99.99%] bounds to make the
      service robust to extreme/adversarial outliers. Missing values are kept
      as NaN and imputed downstream by a train-fitted imputer.
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = self._validate(X)
        self.amount_cap_ = float(np.nanquantile(X["Amount"], 0.9999))
        self.v_lower_ = X[PCA_FEATURES].quantile(0.0001).to_numpy()
        self.v_upper_ = X[PCA_FEATURES].quantile(0.9999).to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Pure-NumPy implementation: one vectorised pass instead of per-column
        # pandas ops (12 ms -> <1 ms for a single record; matters for p99).
        X = self._validate(X)
        v = np.clip(X[PCA_FEATURES].to_numpy(dtype=np.float64), self.v_lower_, self.v_upper_)
        amount = np.clip(X["Amount"].to_numpy(dtype=np.float64), 0.0, self.amount_cap_)
        angle = 2 * np.pi * np.mod(X["Time"].to_numpy(dtype=np.float64), SECONDS_PER_DAY) / SECONDS_PER_DAY
        out = np.column_stack([v, np.log1p(amount), np.sin(angle), np.cos(angle)])
        return pd.DataFrame(out, index=X.index, columns=self.get_feature_names_out())

    def get_feature_names_out(self, input_features=None):
        return np.array([*PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"])

    @staticmethod
    def _validate(X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FraudFeatureBuilder expects a pandas DataFrame")
        missing = {"Time", "Amount", *PCA_FEATURES} - set(X.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        return X
