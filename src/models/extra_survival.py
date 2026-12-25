"""Additional diverse survival models: RandomSurvivalForest, GBSA Cox, and LGBM LambdaRank."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.util import Surv


@dataclass
class RandomSurvivalForestModel:
    """scikit-survival RandomSurvivalForest with median imputation."""

    n_estimators: int = 300
    min_samples_split: int = 15
    min_samples_leaf: int = 10
    max_features: str = "sqrt"
    random_state: int = 42
    feature_columns_: List[str] = field(default_factory=list)
    imputer_: Optional[SimpleImputer] = None
    model_: Optional[RandomSurvivalForest] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        times_train: np.ndarray | pd.Series,
        events_train: np.ndarray | pd.Series,
    ) -> "RandomSurvivalForestModel":
        self.feature_columns_ = list(X_train.columns)
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X_train.to_numpy(dtype=np.float64))
        y_surv = Surv.from_arrays(
            event=np.asarray(events_train, dtype=bool),
            time=np.asarray(times_train, dtype=np.float64),
        )
        self.model_ = RandomSurvivalForest(
            n_estimators=self.n_estimators,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            n_jobs=-1,
            random_state=self.random_state,
        )
        self.model_.fit(X_imp, y_surv)
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None or self.imputer_ is None:
            raise RuntimeError("RandomSurvivalForestModel must be fitted before predict_risk().")
        X_mat = X.reindex(columns=self.feature_columns_, fill_value=np.nan).to_numpy(
            dtype=np.float64
        )
        X_imp = self.imputer_.transform(X_mat)
        return np.asarray(self.model_.predict(X_imp), dtype=np.float64)


@dataclass
class GradientBoostingSurvivalModel:
    """scikit-survival GradientBoostingSurvivalAnalysis (CoxPH loss)."""

    n_estimators: int = 200
    learning_rate: float = 0.03
    max_depth: int = 3
    min_samples_leaf: int = 20
    subsample: float = 0.75
    random_state: int = 42
    feature_columns_: List[str] = field(default_factory=list)
    imputer_: Optional[SimpleImputer] = None
    model_: Optional[GradientBoostingSurvivalAnalysis] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        times_train: np.ndarray | pd.Series,
        events_train: np.ndarray | pd.Series,
    ) -> "GradientBoostingSurvivalModel":
        self.feature_columns_ = list(X_train.columns)
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X_train.to_numpy(dtype=np.float64))
        y_surv = Surv.from_arrays(
            event=np.asarray(events_train, dtype=bool),
            time=np.asarray(times_train, dtype=np.float64),
        )
        self.model_ = GradientBoostingSurvivalAnalysis(
            loss="coxph",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            max_features="sqrt",
            random_state=self.random_state,
        )
        self.model_.fit(X_imp, y_surv)
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None or self.imputer_ is None:
            raise RuntimeError("GradientBoostingSurvivalModel must be fitted before predict_risk().")
        X_mat = X.reindex(columns=self.feature_columns_, fill_value=np.nan).to_numpy(
            dtype=np.float64
        )
        X_imp = self.imputer_.transform(X_mat)
        return np.asarray(self.model_.predict(X_imp), dtype=np.float64)


@dataclass
class LGBMLambdaRankModel:
    """LightGBM LambdaRank model trained on survival risk relevance grades."""

    n_estimators: int = 500
    learning_rate: float = 0.02
    num_leaves: int = 15
    max_depth: int = 4
    min_child_samples: int = 35
    subsample: float = 0.75
    colsample_bytree: float = 0.5
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    random_state: int = 42
    feature_columns_: List[str] = field(default_factory=list)
    model_: Optional[lgb.LGBMRanker] = None

    @staticmethod
    def _survival_to_relevance(times: np.ndarray, events: np.ndarray, n_bins: int = 15) -> np.ndarray:
        """Assign higher integer relevance to earlier progression events."""
        # Events get relevance in [n_bins//2 .. n_bins], censored get lower relevance [0 .. n_bins//2]
        t = np.asarray(times, dtype=np.float64)
        e = np.asarray(events, dtype=np.int64)
        rel = np.zeros(len(t), dtype=np.int32)
        ev_mask = e == 1
        if ev_mask.any():
            ev_ranks = pd.qcut(-t[ev_mask], q=min(10, int(ev_mask.sum())), labels=False, duplicates="drop")
            rel[ev_mask] = ev_ranks.astype(np.int32) + 5
        if (~ev_mask).any():
            ce_ranks = pd.qcut(-t[~ev_mask], q=min(5, int((~ev_mask).sum())), labels=False, duplicates="drop")
            rel[~ev_mask] = ce_ranks.astype(np.int32)
        return rel

    def fit(
        self,
        X_train: pd.DataFrame,
        times_train: np.ndarray | pd.Series,
        events_train: np.ndarray | pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        times_val: Optional[np.ndarray | pd.Series] = None,
        events_val: Optional[np.ndarray | pd.Series] = None,
    ) -> "LGBMLambdaRankModel":
        self.feature_columns_ = list(X_train.columns)
        y_tr = self._survival_to_relevance(np.asarray(times_train), np.asarray(events_train))

        self.model_ = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=-1,
            n_jobs=-1,
        )
        fit_kwargs: dict = {"group": [len(X_train)]}
        if X_val is not None and times_val is not None and events_val is not None:
            y_va = self._survival_to_relevance(np.asarray(times_val), np.asarray(events_val))
            fit_kwargs["eval_set"] = [(X_val[self.feature_columns_].to_numpy(dtype=np.float64), y_va)]
            fit_kwargs["eval_group"] = [[len(X_val)]]
            fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]

        self.model_.fit(X_train.to_numpy(dtype=np.float64), y_tr, **fit_kwargs)
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("LGBMLambdaRankModel must be fitted before predict_risk().")
        X_mat = X.reindex(columns=self.feature_columns_, fill_value=np.nan).to_numpy(
            dtype=np.float64
        )
        return np.asarray(self.model_.predict(X_mat), dtype=np.float64)
