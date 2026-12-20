"""Data cleaning: QTCFTIME outlier clipping, MedDRA/ATC structural vs pruned zeros, and domain-shift guards."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.loader import SplitData

MEDDRA_GROUPS: Tuple[Tuple[str, str], ...] = (
    ("SAESOC_", "SAECOUNT"),
    ("SAEHLG_", "SAECOUNT"),
    ("CTCSOC_", "CTCCOUNT"),
    ("CTCHLG_", "CTCCOUNT"),
    ("MHSOC_", "MHCOUNT"),
    ("MHHLG_", "MHCOUNT"),
    ("CMATC_", "CMCOUNT"),
)


def identify_zero_variance_train_cols(
    train_df: pd.DataFrame,
    exclude_cols: Sequence[str] = ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"),
) -> List[str]:
    """Return numeric feature columns that are all-zero (including all-NaN) in train_df."""
    zero_cols: List[str] = []
    excluded = set(exclude_cols)
    for col in train_df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(train_df[col]):
            if (train_df[col].fillna(0.0) == 0.0).all():
                zero_cols.append(col)
    return zero_cols


def clean_ecg(
    ecg_df: pd.DataFrame,
    qtcf_bounds: Tuple[float, float] = (250.0, 700.0),
) -> pd.DataFrame:
    """Clip extreme QTCFTIME outliers to clinical bounds and add an outlier indicator."""
    df = ecg_df.copy()
    low, high = qtcf_bounds

    if "QTCFTIME" in df.columns:
        qtcf = pd.to_numeric(df["QTCFTIME"], errors="coerce")
        is_outlier = qtcf.notna() & ((qtcf < low) | (qtcf > high))
        df["QTCFTIME_OUTLIER"] = is_outlier.astype(np.int8)
        df["QTCFTIME"] = qtcf.clip(lower=low, upper=high)
    else:
        df["QTCFTIME_OUTLIER"] = np.int8(0)

    # Ensure STUDYTYPE=1 missing ECG columns remain valid numeric float64 even if 100% NaN
    for col in ("QRSINTERV", "PRINTERV", "QTINTERV", "RRINTERV", "EGHEARTRAT", "QTINTERCAT"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

    return df


def clean_main_table(
    main_df: pd.DataFrame,
    zero_train_cols: Optional[Sequence[str]] = None,
    drop_zero_train_cols: bool = False,
) -> pd.DataFrame:
    """Clean patient-level baseline table.

    - Distinguishes structural zeros (COUNT == 0) from pruned MedDRA/ATC sub-counts
      (COUNT > 0 with all sub-counts blank) by adding `<PREFIX>PRUNED_FLAG`.
    - Fills MedDRA/ATC sub-counts with 0.0 after flagging pruned records.
    - Safely handles STUDYTYPE=1 active alias columns (`THERAPY5` + 59 others),
      either dropping them or coercing to finite float64.
    """
    df = main_df.copy()
    pruned_flags: Dict[str, np.ndarray] = {}

    for prefix, count_col in MEDDRA_GROUPS:
        sub_cols = [c for c in df.columns if c.startswith(prefix)]
        if not sub_cols or count_col not in df.columns:
            continue
        counts = pd.to_numeric(df[count_col], errors="coerce").fillna(0.0)
        all_sub_blank = df[sub_cols].isna().all(axis=1)
        pruned_flags[f"{prefix}PRUNED_FLAG"] = ((counts > 0.0) & all_sub_blank).astype(np.int8).to_numpy()
        df[sub_cols] = df[sub_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if pruned_flags:
        df = pd.concat([df, pd.DataFrame(pruned_flags, index=df.index)], axis=1)

    if zero_train_cols:
        present_zero_cols = [c for c in zero_train_cols if c in df.columns]
        if drop_zero_train_cols:
            df = df.drop(columns=present_zero_cols)
        else:
            for col in present_zero_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float64)

    return df


def clean_split(
    split: SplitData,
    qtcf_bounds: Tuple[float, float] = (250.0, 700.0),
    zero_train_cols: Optional[Sequence[str]] = None,
    drop_zero_train_cols: bool = False,
) -> SplitData:
    """Return a cleaned copy of a SplitData object."""
    cleaned_main = clean_main_table(
        split.main,
        zero_train_cols=zero_train_cols,
        drop_zero_train_cols=drop_zero_train_cols,
    )
    cleaned_subs: Dict[str, pd.DataFrame] = {}
    for name, sub_df in split.subtables.items():
        if name == "ECG":
            cleaned_subs[name] = clean_ecg(sub_df, qtcf_bounds=qtcf_bounds)
        else:
            cleaned_subs[name] = sub_df.copy()
    return SplitData(main=cleaned_main, subtables=cleaned_subs)
