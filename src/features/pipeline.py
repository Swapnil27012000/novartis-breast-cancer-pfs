"""Unified leak-free feature engineering pipeline for train and dynamic test cohorts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.data.cleaner import clean_split, identify_zero_variance_train_cols
from src.data.loader import SplitData
from src.features.baseline import build_baseline_features
from src.features.longitudinal import build_longitudinal_features
from src.features.prior_history import build_prior_history_features


def _build_ecg_safety_features(ecg_df: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    """Extract domain-safe ECG QTcF outlier summary left-joined onto USUBJID."""
    base = pd.DataFrame({"USUBJID": ids.astype(str)})
    if ecg_df.empty:
        base["ECG_OUTLIER_ANY"] = 0.0
        return base

    agg = (
        ecg_df.groupby("USUBJID", as_index=False)
        .agg(ECG_OUTLIER_ANY=("QTCFTIME_OUTLIER", "max"))
    )
    merged = base.merge(agg, on="USUBJID", how="left")
    merged["ECG_OUTLIER_ANY"] = merged["ECG_OUTLIER_ANY"].fillna(0.0)
    return merged


@dataclass
class FeaturePipeline:
    """Fits feature schema on training data and transforms train/test identically."""

    qtcf_bounds: Tuple[float, float] = (250.0, 700.0)
    drop_zero_train_cols: bool = False
    use_longitudinal: bool = True
    use_prior_history: bool = True
    zero_train_cols_: List[str] = field(default_factory=list)
    feature_columns_: List[str] = field(default_factory=list)

    def _extract_raw_features(self, cleaned_split: SplitData) -> pd.DataFrame:
        ids = cleaned_split.main["USUBJID"].astype(str)
        blocks: List[pd.DataFrame] = [build_baseline_features(cleaned_split.main)]

        ecg_feat = _build_ecg_safety_features(cleaned_split["ECG"], ids)
        blocks.append(ecg_feat.drop(columns=["USUBJID"]))

        if self.use_longitudinal:
            long_feat = build_longitudinal_features(cleaned_split)
            blocks.append(long_feat.drop(columns=["USUBJID"]))

        if self.use_prior_history:
            prior_feat = build_prior_history_features(cleaned_split)
            blocks.append(prior_feat.drop(columns=["USUBJID"]))

        return pd.concat(blocks, axis=1)

    def fit_transform(self, train_split: SplitData) -> pd.DataFrame:
        """Fit zero-variance column list and feature schema on train, return X_train."""
        self.zero_train_cols_ = identify_zero_variance_train_cols(train_split.main)
        cleaned = clean_split(
            train_split,
            qtcf_bounds=self.qtcf_bounds,
            zero_train_cols=self.zero_train_cols_,
            drop_zero_train_cols=self.drop_zero_train_cols,
        )
        feat_df = self._extract_raw_features(cleaned)
        self.feature_columns_ = [c for c in feat_df.columns if c != "USUBJID"]
        return feat_df[self.feature_columns_].astype(np.float64).copy()

    def transform(self, split: SplitData) -> pd.DataFrame:
        """Transform a split (val or dynamic test) using the fitted train schema."""
        if not self.feature_columns_:
            raise RuntimeError("FeaturePipeline must be fitted before calling transform().")

        cleaned = clean_split(
            split,
            qtcf_bounds=self.qtcf_bounds,
            zero_train_cols=self.zero_train_cols_,
            drop_zero_train_cols=self.drop_zero_train_cols,
        )
        feat_df = self._extract_raw_features(cleaned)
        aligned = feat_df.reindex(columns=self.feature_columns_, fill_value=0.0)
        return aligned.astype(np.float64)
