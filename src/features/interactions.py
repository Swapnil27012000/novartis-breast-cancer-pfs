"""Domain-specific clinical interaction and ratio features around top SHAP drivers."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _col_or_nan(df: pd.DataFrame, name: str) -> np.ndarray:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)
    return np.full(len(df), np.nan, dtype=np.float64)


def build_interaction_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Compute clinical interaction and ratio features from assembled feature columns."""
    cols: Dict[str, np.ndarray] = {}

    metaloc_cnt = _col_or_nan(feat_df, "METALOC_COUNT")
    metaloc4 = _col_or_nan(feat_df, "METALOC4")
    ecog_last = _col_or_nan(feat_df, "ECOG_ECOG_last")
    ecog_delta = _col_or_nan(feat_df, "ECOG_ECOG_delta")
    ecog_slope = _col_or_nan(feat_df, "ECOG_ECOG_slope")

    # 1. Visceral/metastatic burden x ECOG worsening
    cols["IX_METALOC_COUNT_X_ECOG_DELTA"] = metaloc_cnt * ecog_delta
    cols["IX_METALOC4_X_ECOG_LAST"] = metaloc4 * ecog_last
    cols["IX_METALOC4_X_ECOG_DELTA"] = metaloc4 * ecog_delta
    cols["IX_METALOC4_X_ECOG_SLOPE"] = metaloc4 * ecog_slope

    # 2. Treatment-free interval & prior duration ratios
    pmed_end = _col_or_nan(feat_df, "PMED_DAYS_SINCE_LAST_END")
    pmed_start = _col_or_nan(feat_df, "PMED_DAYS_SINCE_LAST_START")
    stage_init_day = _col_or_nan(feat_df, "STAGEINITDAY")
    diag_days = np.abs(stage_init_day) + 1.0

    cols["IX_PMED_END_TO_DIAG_RATIO"] = pmed_end / diag_days
    cols["IX_PMED_START_TO_DIAG_RATIO"] = pmed_start / diag_days
    cols["IX_PMED_DURATION_PROXY"] = pmed_start - pmed_end

    # 3. Day-99 PRO deterioration x ECOG shift & QoL-symptom balance
    qs1_sc1_delta = _col_or_nan(feat_df, "QS1_SCORE1_delta")
    qs2_sc4_delta = _col_or_nan(feat_df, "QS2_SCORE4_delta")
    qs1_sc1_last = _col_or_nan(feat_df, "QS1_SCORE1_last")
    qs1_sc3_last = _col_or_nan(feat_df, "QS1_SCORE3_last")
    qs2_sc4_last = _col_or_nan(feat_df, "QS2_SCORE4_last")
    qs2_sc5_last = _col_or_nan(feat_df, "QS2_SCORE5_last")

    cols["IX_QS1_SC1_DELTA_X_ECOG_DELTA"] = qs1_sc1_delta * ecog_delta
    cols["IX_QS2_SC4_DELTA_X_ECOG_DELTA"] = qs2_sc4_delta * ecog_delta
    cols["IX_QS1_QOL_MINUS_SYMPTOM"] = qs1_sc1_last - qs1_sc3_last
    cols["IX_QS2_FUNC_MINUS_SYMPTOM"] = qs2_sc5_last - qs2_sc4_last

    # 4. Hemodynamic & clinical composite interactions
    sysbp_mean = _col_or_nan(feat_df, "VS_SYSBP_mean")
    diabp_mean = _col_or_nan(feat_df, "VS_DIABP_mean")
    hr_mean = _col_or_nan(feat_df, "VS_HRTRATE_mean")
    age_grp = _col_or_nan(feat_df, "AGEGROUP")
    hist_clean = _col_or_nan(feat_df, "HISTGRAD_CLEAN")

    cols["IX_VS_PULSE_PRESSURE_MEAN"] = sysbp_mean - diabp_mean
    cols["IX_VS_SHOCK_INDEX_PROXY"] = hr_mean / (sysbp_mean + 1.0)
    cols["IX_AGE_X_ECOG_LAST"] = age_grp * ecog_last
    cols["IX_META_BURDEN_X_HISTGRAD"] = metaloc_cnt * hist_clean

    return pd.DataFrame(cols, index=feat_df.index)
