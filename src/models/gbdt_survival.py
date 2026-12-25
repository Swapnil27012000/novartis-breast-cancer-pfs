"""Gradient-boosted survival models: LightGBM Cox, CatBoost Cox, and XGBoost Cox."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.validation.metrics import harrell_c_index


def _encode_signed_survival_target(
    times: np.ndarray | pd.Series,
    events: np.ndarray | pd.Series,
) -> np.ndarray:
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    return np.where(e > 0, t, -t)


def _cox_ph_objective(y_pred: np.ndarray, train_data: lgb.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Breslow Cox partial likelihood gradient and hessian."""
    y_true = train_data.get_label()
    n = y_true.shape[0]
    times = np.abs(y_true)
    events = (y_true > 0).astype(np.float64)

    order = np.argsort(times, kind="mergesort")
    t_sorted = times[order]
    e_sorted = events[order]
    f_sorted = np.clip(y_pred[order], -30.0, 30.0)

    theta = np.exp(f_sorted - np.max(f_sorted))
    risk_sum = np.cumsum(theta[::-1])[::-1]

    _, first_idx = np.unique(t_sorted, return_inverse=True)
    unique_first_pos = np.empty(len(np.unique(t_sorted)), dtype=np.int64)
    seen = {}
    for pos, g in enumerate(first_idx):
        if g not in seen:
            seen[g] = pos
        unique_first_pos[g] = seen[g]
    risk_sum_tied = risk_sum[unique_first_pos[first_idx]]

    inv_s = e_sorted / np.maximum(risk_sum_tied, 1e-12)
    inv_s2 = e_sorted / np.maximum(risk_sum_tied ** 2, 1e-24)

    h1 = np.cumsum(inv_s)
    h2 = np.cumsum(inv_s2)

    grad_sorted = theta * h1 - e_sorted
    hess_sorted = np.maximum(theta * h1 - (theta ** 2) * h2, 1e-6)

    grad = np.empty(n, dtype=np.float64)
    hess = np.empty(n, dtype=np.float64)
    grad[order] = grad_sorted
    hess[order] = hess_sorted
    return grad, hess


def _cox_cindex_eval(y_pred: np.ndarray, eval_data: lgb.Dataset) -> Tuple[str, float, bool]:
    y_true = eval_data.get_label()
    times = np.abs(y_true)
    events = (y_true > 0).astype(np.int64)
    score = harrell_c_index(times, y_pred, events)
    return "c_index", score, True


@dataclass
class LGBMCoxModel:
    """LightGBM gradient boosted Cox proportional hazards model."""

    n_estimators: int = 1000
    learning_rate: float = 0.02
    num_leaves: int = 15
    max_depth: int = 4
    min_child_samples: int = 35
    subsample: float = 0.75
    colsample_bytree: float = 0.5
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    random_state: int = 42
    early_stopping_rounds: int = 60
    feature_columns_: List[str] = field(default_factory=list)
    booster_: Optional[lgb.Booster] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        times_train: np.ndarray | pd.Series,
        events_train: np.ndarray | pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        times_val: Optional[np.ndarray | pd.Series] = None,
        events_val: Optional[np.ndarray | pd.Series] = None,
    ) -> "LGBMCoxModel":
        self.feature_columns_ = list(X_train.columns)
        y_tr = np.ascontiguousarray(
            _encode_signed_survival_target(times_train, events_train), dtype=np.float32
        )
        X_tr_arr = np.ascontiguousarray(X_train.to_numpy(dtype=np.float32))
        dtrain = lgb.Dataset(X_tr_arr, label=y_tr, free_raw_data=False)

        valid_sets = [dtrain]
        valid_names = ["train"]
        callbacks = [lgb.log_evaluation(period=0)]

        if X_val is not None and times_val is not None and events_val is not None:
            y_va = np.ascontiguousarray(
                _encode_signed_survival_target(times_val, events_val), dtype=np.float32
            )
            X_va_arr = np.ascontiguousarray(
                X_val[self.feature_columns_].to_numpy(dtype=np.float32)
            )
            dval = lgb.Dataset(
                X_va_arr,
                label=y_va,
                reference=dtrain,
                free_raw_data=False,
            )
            valid_sets.append(dval)
            valid_names.append("valid")
            callbacks.append(
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False)
            )

        params = {
            "objective": _cox_ph_objective,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.colsample_bytree,
            "lambda_l1": self.reg_alpha,
            "lambda_l2": self.reg_lambda,
            "seed": self.random_state,
            "verbose": -1,
            "n_jobs": -1,
        }

        self.booster_ = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            feval=_cox_cindex_eval,
            callbacks=callbacks,
        )
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Predict log partial hazard (higher = higher risk of progression)."""
        if self.booster_ is None:
            raise RuntimeError("LGBMCoxModel must be fitted before calling predict_risk().")
        X_mat = X.reindex(columns=self.feature_columns_, fill_value=np.nan).to_numpy(
            dtype=np.float64
        )
        num_iter = self.booster_.best_iteration or self.booster_.current_iteration()
        preds = self.booster_.predict(X_mat, num_iteration=num_iter)
        return np.asarray(preds, dtype=np.float64)


@dataclass
class CatBoostCoxModel:
    """CatBoost survival model using Cox proportional hazards loss."""

    iterations: int = 1200
    learning_rate: float = 0.02
    depth: int = 4
    l2_leaf_reg: float = 10.0
    subsample: float = 0.75
    random_seed: int = 42
    early_stopping_rounds: int = 60
    feature_columns_: List[str] = field(default_factory=list)
    model_: object | None = None

    def fit(
        self,
        X_train: pd.DataFrame,
        times_train: np.ndarray | pd.Series,
        events_train: np.ndarray | pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        times_val: Optional[np.ndarray | pd.Series] = None,
        events_val: Optional[np.ndarray | pd.Series] = None,
    ) -> "CatBoostCoxModel":
        from catboost import CatBoostRegressor

        self.feature_columns_ = list(X_train.columns)
        y_tr = _encode_signed_survival_target(times_train, events_train)

        self.model_ = CatBoostRegressor(
            loss_function="Cox",
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            subsample=self.subsample,
            random_seed=self.random_seed,
            verbose=0,
            thread_count=-1,
        )

        fit_kwargs: dict = {}
        if X_val is not None and times_val is not None and events_val is not None:
            y_va = _encode_signed_survival_target(times_val, events_val)
            fit_kwargs["eval_set"] = (
                X_val[self.feature_columns_].to_numpy(dtype=np.float64),
                y_va,
            )
            fit_kwargs["early_stopping_rounds"] = self.early_stopping_rounds
            fit_kwargs["use_best_model"] = True

        self.model_.fit(
            X_train.to_numpy(dtype=np.float64),
            y_tr,
            **fit_kwargs,
        )
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("CatBoostCoxModel must be fitted before calling predict_risk().")
        X_mat = X.reindex(columns=self.feature_columns_, fill_value=np.nan).to_numpy(
            dtype=np.float64
        )
        preds = self.model_.predict(X_mat)
        return np.asarray(preds, dtype=np.float64)


@dataclass
class XGBoostCoxModel:
    """XGBoost survival model using survival:cox objective."""

    n_estimators: int = 1000
    learning_rate: float = 0.02
    max_depth: int = 3
    min_child_weight: float = 15.0
    subsample: float = 0.75
    colsample_bytree: float = 0.5
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    random_state: int = 42
    early_stopping_rounds: int = 60
    feature_columns_: List[str] = field(default_factory=list)
    model_: object | None = None

    def fit(
        self,
        X_train: pd.DataFrame,
        times_train: np.ndarray | pd.Series,
        events_train: np.ndarray | pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        times_val: Optional[np.ndarray | pd.Series] = None,
        events_val: Optional[np.ndarray | pd.Series] = None,
    ) -> "XGBoostCoxModel":
        from xgboost import XGBRegressor

        self.feature_columns_ = list(X_train.columns)
        y_tr = _encode_signed_survival_target(times_train, events_train)

        has_val = X_val is not None and times_val is not None and events_val is not None
        self.model_ = XGBRegressor(
            objective="survival:cox",
            eval_metric="cox-nloglik",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            early_stopping_rounds=self.early_stopping_rounds if has_val else None,
            n_jobs=-1,
        )

        fit_kwargs: dict = {"verbose": False}
        if has_val:
            y_va = _encode_signed_survival_target(times_val, events_val)
            fit_kwargs["eval_set"] = [
                (X_val[self.feature_columns_].to_numpy(dtype=np.float64), y_va)
            ]

        self.model_.fit(
            X_train.to_numpy(dtype=np.float64),
            y_tr,
            **fit_kwargs,
        )
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Predict log-hazard margin (higher = higher risk of progression)."""
        if self.model_ is None:
            raise RuntimeError("XGBoostCoxModel must be fitted before calling predict_risk().")
        X_mat = X.reindex(columns=self.feature_columns_, fill_value=np.nan).to_numpy(
            dtype=np.float64
        )
        preds = self.model_.predict(X_mat, output_margin=True)
        return np.asarray(preds, dtype=np.float64)
