"""Prior systemic therapy, radiotherapy, and cancer surgery history features."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.data.loader import SplitData


def _build_prior_med(df: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    base = pd.DataFrame({"USUBJID": ids.astype(str)})
    if df.empty:
        cols: Dict[str, float] = {
            "PMED_COUNT": 0.0,
            "PMED_HAS_ANY": 0.0,
            "PMED_PROGR_DISCONT_COUNT": 0.0,
            "PMED_PROGR_DISCONT_RATIO": 0.0,
            "PMED_NONPROGR_DISCONT_COUNT": 0.0,
            "is_ongoing_ptmed_count": 0.0,
            "is_ongoing_ptmed": 0.0,
            "PMED_DAYS_SINCE_LAST_END": np.nan,
            "PMED_DAYS_SINCE_LAST_START": np.nan,
        }
        for k in range(1, 5):
            cols[f"PMED_BRESP_{k}_COUNT"] = 0.0
            cols[f"PMED_BRESP_{k}_ANY"] = 0.0
        for k in range(1, 4):
            cols[f"PMED_SET_{k}_COUNT"] = 0.0
        for k in range(1, 7):
            cols[f"PMED_NAM_{k}_ANY"] = 0.0
        return base.assign(**cols)

    work = df.copy()
    work["USUBJID"] = work["USUBJID"].astype(str)
    for c in ("PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")

    work["_ongoing"] = work["PTMEDENDDAY"].isna().astype(np.float64)
    work["_progr"] = (work["PTMEDREAS"] == 1).astype(np.float64)
    work["_nonprogr"] = (work["PTMEDREAS"] == 2).astype(np.float64)

    for k in range(1, 5):
        work[f"_bresp_{k}"] = (work["PTMEDBRESP"] == k).astype(np.float64)
    for k in range(1, 4):
        work[f"_set_{k}"] = (work["PTMEDSET"] == k).astype(np.float64)
    for k in range(1, 7):
        work[f"_nam_{k}"] = (work["PTMEDNAM"] == k).astype(np.float64)

    agg_spec: Dict[str, tuple] = {
        "PMED_COUNT": ("USUBJID", "count"),
        "PMED_PROGR_DISCONT_COUNT": ("_progr", "sum"),
        "PMED_NONPROGR_DISCONT_COUNT": ("_nonprogr", "sum"),
        "is_ongoing_ptmed_count": ("_ongoing", "sum"),
        "_max_end": ("PTMEDENDDAY", "max"),
        "_max_start": ("PTMEDSTARTDAY", "max"),
    }
    for k in range(1, 5):
        agg_spec[f"PMED_BRESP_{k}_COUNT"] = (f"_bresp_{k}", "sum")
    for k in range(1, 4):
        agg_spec[f"PMED_SET_{k}_COUNT"] = (f"_set_{k}", "sum")
    for k in range(1, 7):
        agg_spec[f"PMED_NAM_{k}_ANY"] = (f"_nam_{k}", "max")

    grp = work.groupby("USUBJID", as_index=False).agg(**agg_spec)
    grp["PMED_HAS_ANY"] = 1.0
    grp["PMED_PROGR_DISCONT_RATIO"] = grp["PMED_PROGR_DISCONT_COUNT"] / grp["PMED_COUNT"].clip(
        lower=1.0
    )
    grp["is_ongoing_ptmed"] = (grp["is_ongoing_ptmed_count"] > 0).astype(np.float64)
    grp["PMED_DAYS_SINCE_LAST_END"] = -grp.pop("_max_end")
    grp["PMED_DAYS_SINCE_LAST_START"] = -grp.pop("_max_start")
    for k in range(1, 5):
        grp[f"PMED_BRESP_{k}_ANY"] = (grp[f"PMED_BRESP_{k}_COUNT"] > 0).astype(np.float64)

    merged = base.merge(grp, on="USUBJID", how="left")
    zero_fill_cols = [
        c
        for c in merged.columns
        if c not in ("USUBJID", "PMED_DAYS_SINCE_LAST_END", "PMED_DAYS_SINCE_LAST_START")
    ]
    merged[zero_fill_cols] = merged[zero_fill_cols].fillna(0.0)
    return merged


def _build_prior_rad(df: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    base = pd.DataFrame({"USUBJID": ids.astype(str)})
    if df.empty:
        cols: Dict[str, float] = {
            "PRAD_COUNT": 0.0,
            "PRAD_HAS_ANY": 0.0,
            "PRAD_DAYS_SINCE_LAST_END": np.nan,
        }
        for k in range(1, 7):
            cols[f"PRAD_LOC_{k}_ANY"] = 0.0
        for k in range(1, 4):
            cols[f"PRAD_SET_{k}_ANY"] = 0.0
        return base.assign(**cols)

    work = df.copy()
    work["USUBJID"] = work["USUBJID"].astype(str)
    for c in ("RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")

    for k in range(1, 7):
        work[f"_loc_{k}"] = (work["RADIOLOC"] == k).astype(np.float64)
    for k in range(1, 4):
        work[f"_set_{k}"] = (work["RADIOSET"] == k).astype(np.float64)

    agg_spec: Dict[str, tuple] = {
        "PRAD_COUNT": ("USUBJID", "count"),
        "_max_end": ("RADIOENDDAY", "max"),
    }
    for k in range(1, 7):
        agg_spec[f"PRAD_LOC_{k}_ANY"] = (f"_loc_{k}", "max")
    for k in range(1, 4):
        agg_spec[f"PRAD_SET_{k}_ANY"] = (f"_set_{k}", "max")

    grp = work.groupby("USUBJID", as_index=False).agg(**agg_spec)
    grp["PRAD_HAS_ANY"] = 1.0
    grp["PRAD_DAYS_SINCE_LAST_END"] = -grp.pop("_max_end")

    merged = base.merge(grp, on="USUBJID", how="left")
    zero_fill_cols = [c for c in merged.columns if c not in ("USUBJID", "PRAD_DAYS_SINCE_LAST_END")]
    merged[zero_fill_cols] = merged[zero_fill_cols].fillna(0.0)
    return merged


def _build_prior_sur(df: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    base = pd.DataFrame({"USUBJID": ids.astype(str)})
    if df.empty:
        return base.assign(
            PSUR_COUNT=0.0,
            PSUR_HAS_ANY=0.0,
            PSUR_DAYS_SINCE_LAST=np.nan,
            PSUR_RESIDIS_NO=0.0,
            PSUR_RESIDIS_YES=0.0,
            PSUR_RESIDIS_NA=0.0,
            PSUR_RESIDIS_UNK=0.0,
        )

    work = df.copy()
    work["USUBJID"] = work["USUBJID"].astype(str)
    for c in ("SURGERYDAY", "SURGERYRESIDIS"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")

    work["_res_no"] = (work["SURGERYRESIDIS"] == 0).astype(np.float64)
    work["_res_yes"] = (work["SURGERYRESIDIS"] == 1).astype(np.float64)
    work["_res_na"] = (work["SURGERYRESIDIS"] == 98).astype(np.float64)
    work["_res_unk"] = (work["SURGERYRESIDIS"] == 99).astype(np.float64)

    grp = work.groupby("USUBJID", as_index=False).agg(
        PSUR_COUNT=("USUBJID", "count"),
        _max_day=("SURGERYDAY", "max"),
        PSUR_RESIDIS_NO=("_res_no", "max"),
        PSUR_RESIDIS_YES=("_res_yes", "max"),
        PSUR_RESIDIS_NA=("_res_na", "max"),
        PSUR_RESIDIS_UNK=("_res_unk", "max"),
    )
    grp["PSUR_HAS_ANY"] = 1.0
    grp["PSUR_DAYS_SINCE_LAST"] = -grp.pop("_max_day")

    merged = base.merge(grp, on="USUBJID", how="left")
    zero_fill_cols = [c for c in merged.columns if c not in ("USUBJID", "PSUR_DAYS_SINCE_LAST")]
    merged[zero_fill_cols] = merged[zero_fill_cols].fillna(0.0)
    return merged


def build_prior_history_features(split: SplitData) -> pd.DataFrame:
    """Build prior systemic, radiotherapy, and surgical features left-joined onto USUBJID."""
    ids = split.main["USUBJID"].astype(str)
    pmed = _build_prior_med(split["PriorMED"], ids)
    prad = _build_prior_rad(split["PriorRAD"], ids)
    psur = _build_prior_sur(split["PriorSUR"], ids)

    blocks: List[pd.DataFrame] = [
        pmed,
        prad.drop(columns=["USUBJID"]),
        psur.drop(columns=["USUBJID"]),
    ]
    return pd.concat(blocks, axis=1)
