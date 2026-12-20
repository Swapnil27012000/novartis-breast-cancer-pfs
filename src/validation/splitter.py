"""Stratified K-Fold cross-validation splitter for survival data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_stratified_folds(
    df: pd.DataFrame,
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    n_splits: int = 5,
    time_bins: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Create CV fold indices stratified jointly on event indicator and time quantiles."""
    if event_col not in df.columns or time_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{event_col}' and '{time_col}'.")

    events = df[event_col].astype(int).astype(str)
    binned_time = pd.qcut(
        df[time_col].astype(float),
        q=time_bins,
        labels=False,
        duplicates="drop",
    ).astype(int).astype(str)

    strata = events + "_" + binned_time
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = np.empty(len(df), dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, strata)):
        folds[val_idx] = fold_idx
    return folds
