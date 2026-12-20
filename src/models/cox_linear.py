"""Penalized Cox Proportional Hazards survival baseline using lifelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class CoxLinearModel:
    """ElasticNet-penalized CoxPH model with median imputation and standardization."""

    penalizer: float = 0.1
    l1_ratio: float = 0.5
    active_columns_: List[str] = field(default_factory=list)
    imputer_: SimpleImputer | None = None
    scaler_: StandardScaler | None = None
    model_: CoxPHFitter | None = None

    def fit(
        self,
        X: pd.DataFrame,
        event_times: np.ndarray | pd.Series,
        event_observed: np.ndarray | pd.Series,
    ) -> "CoxLinearModel":
        # Keep only columns with non-zero variance in the training fold
        stds = X.std(axis=0, skipna=True)
        self.active_columns_ = [
            col for col in X.columns if pd.notna(stds[col]) and stds[col] > 1e-8
        ]
        if not self.active_columns_:
            raise ValueError("No non-constant columns available to fit CoxLinearModel.")

        X_act = X[self.active_columns_].to_numpy(dtype=np.float64)
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X_act)
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_imp)

        # Re-check post-imputation variance in case a column became constant
        keep_mask = np.std(X_scaled, axis=0) > 1e-8
        self.active_columns_ = [
            col for col, keep in zip(self.active_columns_, keep_mask) if keep
        ]
        X_scaled = X_scaled[:, keep_mask]
        # Refit imputer/scaler on final active columns for clean transform
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X[self.active_columns_].to_numpy(dtype=np.float64))
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_imp)

        fit_df = pd.DataFrame(X_scaled, columns=self.active_columns_)
        fit_df["__time__"] = np.asarray(event_times, dtype=np.float64)
        fit_df["__event__"] = np.asarray(event_observed, dtype=np.int64)

        self.model_ = CoxPHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
        self.model_.fit(fit_df, duration_col="__time__", event_col="__event__")
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Predict log partial hazard (higher = higher risk of progression)."""
        if self.model_ is None or self.imputer_ is None or self.scaler_ is None:
            raise RuntimeError("CoxLinearModel must be fitted before calling predict_risk().")

        X_act = X.reindex(columns=self.active_columns_, fill_value=np.nan).to_numpy(
            dtype=np.float64
        )
        X_imp = self.imputer_.transform(X_act)
        X_scaled = self.scaler_.transform(X_imp)
        pred_df = pd.DataFrame(X_scaled, columns=self.active_columns_)
        preds = self.model_.predict_log_partial_hazard(pred_df).to_numpy(dtype=np.float64)
        return np.ravel(preds)
