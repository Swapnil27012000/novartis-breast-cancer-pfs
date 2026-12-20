"""Patient-level baseline clinical, tumor, therapy, and MedDRA/ATC features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.cleaner import MEDDRA_GROUPS


def _shannon_entropy(matrix: np.ndarray) -> np.ndarray:
    """Compute row-wise Shannon entropy for non-negative count matrices."""
    totals = matrix.sum(axis=1, keepdims=True)
    probs = np.divide(matrix, np.where(totals > 0, totals, 1.0), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0, np.log(probs), 0.0)
    entropy = -(probs * log_p).sum(axis=1)
    return np.where(totals.ravel() > 0, entropy, 0.0)


def build_baseline_features(main_df: pd.DataFrame) -> pd.DataFrame:
    """Build patient-level baseline and MedDRA/ATC summary features indexed by USUBJID."""
    cols: dict[str, object] = {"USUBJID": main_df["USUBJID"].astype(str).to_numpy()}

    # Demographics & baseline clinical characteristics
    for col in ("ETHNIC", "MENOSTAT", "AGEGROUP", "HISTGRAD", "META", "LOC"):
        if col in main_df.columns:
            cols[col] = pd.to_numeric(main_df[col], errors="coerce").to_numpy()

    if "HISTGRAD" in main_df.columns:
        hg = pd.to_numeric(main_df["HISTGRAD"], errors="coerce")
        cols["HISTGRAD_UNKNOWN"] = (hg == 99).astype(np.int8).to_numpy()
        cols["HISTGRAD_CLEAN"] = hg.where(hg != 99, np.nan).to_numpy()

    # AJCC staging & diagnosis recency
    if "STAGEINIT" in main_df.columns and "STAGEBSL" in main_df.columns:
        s_init = pd.to_numeric(main_df["STAGEINIT"], errors="coerce")
        s_bsl = pd.to_numeric(main_df["STAGEBSL"], errors="coerce")
        delta = s_bsl - s_init
        cols["STAGEINIT"] = s_init.to_numpy()
        cols["STAGEBSL"] = s_bsl.to_numpy()
        cols["STAGE_DELTA"] = delta.to_numpy()
        cols["STAGE_PROGRESSED"] = (delta > 0).astype(np.int8).to_numpy()

    if "STAGEINITDAY" in main_df.columns:
        s_day = pd.to_numeric(main_df["STAGEINITDAY"], errors="coerce")
        cols["STAGEINITDAY"] = s_day.to_numpy()
        cols["DAYS_SINCE_INIT_DIAG"] = (-s_day).to_numpy()

    # Receptor status combinations
    rec_cols = [c for c in ("RECSTATUS1", "RECSTATUS2", "RECSTATUS3") if c in main_df.columns]
    if rec_cols:
        rec_df = main_df[rec_cols].apply(pd.to_numeric, errors="coerce")
        for c in rec_cols:
            cols[c] = rec_df[c].to_numpy()
        rec_pos = rec_df.fillna(0.0).sum(axis=1)
        cols["REC_POS_COUNT"] = rec_pos.to_numpy()
        cols["REC_ALL_NEG"] = (rec_pos == 0).astype(np.int8).to_numpy()

    # Metastatic site indicators & burden
    meta_cols = [f"METALOC{i}" for i in range(1, 7) if f"METALOC{i}" in main_df.columns]
    if meta_cols:
        meta_df = main_df[meta_cols].apply(pd.to_numeric, errors="coerce")
        for c in meta_cols:
            cols[c] = meta_df[c].to_numpy()
        cols["METALOC_COUNT"] = meta_df.fillna(0.0).sum(axis=1).to_numpy()

    # Combination therapies (THERAPY1-5)
    therapy_cols = [f"THERAPY{i}" for i in range(1, 6) if f"THERAPY{i}" in main_df.columns]
    if therapy_cols:
        th_df = main_df[therapy_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        for c in therapy_cols:
            cols[c] = th_df[c].to_numpy()
        cols["THERAPY_COUNT"] = th_df.sum(axis=1).to_numpy()

    # Ribociclib adverse-event dose action
    if "AEACNRIB" in main_df.columns:
        ae_rib = pd.to_numeric(main_df["AEACNRIB"], errors="coerce")
        cols["AEACNRIB_RECORDED"] = ae_rib.notna().astype(np.int8).to_numpy()
        cols["AEACNRIB"] = ae_rib.fillna(0.0).to_numpy()

    # Safety & comorbidity totals + MedDRA/ATC summaries
    for col in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        if col in main_df.columns:
            cols[col] = pd.to_numeric(main_df[col], errors="coerce").fillna(0.0).to_numpy()

    if "SAECOUNT" in cols and "CTCCOUNT" in cols:
        cols["SAE_TO_CTC_RATIO"] = cols["SAECOUNT"] / (cols["CTCCOUNT"] + 1.0)

    for prefix, _ in MEDDRA_GROUPS:
        pruned_col = f"{prefix}PRUNED_FLAG"
        if pruned_col in main_df.columns:
            cols[pruned_col] = (
                pd.to_numeric(main_df[pruned_col], errors="coerce").fillna(0.0).to_numpy()
            )

        sub_cols = [
            c for c in main_df.columns if c.startswith(prefix) and c != pruned_col
        ]
        if not sub_cols:
            continue

        mat = (
            main_df[sub_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        row_sum = mat.sum(axis=1)
        row_max = mat.max(axis=1)
        cols[f"{prefix}ACTIVE_CATS"] = (mat > 0).sum(axis=1).astype(np.float64)
        cols[f"{prefix}SUM"] = row_sum
        cols[f"{prefix}MAX"] = row_max
        cols[f"{prefix}CONCENTRATION"] = row_max / (row_sum + 1e-6)
        cols[f"{prefix}ENTROPY"] = _shannon_entropy(mat)

        for idx, col in enumerate(sub_cols):
            cols[col] = mat[:, idx]

    return pd.DataFrame(cols)
