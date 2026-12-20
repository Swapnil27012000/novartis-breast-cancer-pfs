"""Longitudinal Day <= 99 trajectory features with visit-density domain-shift protection."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.loader import SplitData

LONGITUDINAL_SPECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("VS", "VSTESTDAY", ("HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI")),
    ("ECOG", "ECOGDAY", ("ECOG",)),
    ("ECG", "ECGDAY", ("QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT")),
    ("QS1", "QSDAY", ("SCORE1", "SCORE2", "SCORE3")),
    ("QS2", "QSDAY", ("SCORE4", "SCORE5")),
)


def _prepare_vs(vs_df: pd.DataFrame) -> pd.DataFrame:
    df = vs_df.copy()
    if "WEIGHT" in df.columns and "HEIGHT" in df.columns:
        w = pd.to_numeric(df["WEIGHT"], errors="coerce")
        h = pd.to_numeric(df["HEIGHT"], errors="coerce")
        h_m = h.where(h > 0, np.nan) / 100.0
        df["BMI"] = w / (h_m ** 2)
    else:
        df["BMI"] = np.nan
    return df


def _compute_measure_stats(
    df: pd.DataFrame,
    day_col: str,
    val_col: str,
    prefix: str,
    ids: pd.Series,
) -> pd.DataFrame:
    """Compute baseline, last, delta, pct_chg, min, max, mean, std, and linear slope."""
    sub = df[["USUBJID", day_col, val_col]].copy()
    sub["USUBJID"] = sub["USUBJID"].astype(str)
    sub[day_col] = pd.to_numeric(sub[day_col], errors="coerce")
    sub[val_col] = pd.to_numeric(sub[val_col], errors="coerce")
    sub = sub.dropna(subset=[day_col, val_col]).sort_values(
        ["USUBJID", day_col], kind="mergesort"
    )

    out = pd.DataFrame({"USUBJID": ids.astype(str)})
    stat_cols = [
        f"{prefix}_bsl",
        f"{prefix}_last",
        f"{prefix}_delta",
        f"{prefix}_pct_chg",
        f"{prefix}_min",
        f"{prefix}_max",
        f"{prefix}_mean",
        f"{prefix}_std",
        f"{prefix}_slope",
    ]
    if sub.empty:
        for c in stat_cols:
            out[c] = np.nan
        return out

    grp = sub.groupby("USUBJID", sort=False)
    agg = grp[val_col].agg(
        last="last",
        min="min",
        max="max",
        mean="mean",
        std="std",
        count="count",
    )
    # std is NaN when count == 1; set to 0.0 for single-observation patients
    agg["std"] = agg["std"].where(agg["count"] > 1, 0.0)

    # Baseline: observation at DAY <= 0 closest to Day 0
    bsl_sub = sub[sub[day_col] <= 0]
    if not bsl_sub.empty:
        bsl = bsl_sub.groupby("USUBJID", sort=False)[val_col].last()
    else:
        bsl = pd.Series(dtype=np.float64)
    agg["bsl"] = bsl

    agg["delta"] = agg["last"] - agg["bsl"]
    agg["pct_chg"] = agg["delta"] / (agg["bsl"].abs() + 1e-6)

    # Vectorized OLS slope over DAY: sum((d - d_bar)*(y - y_bar)) / sum((d - d_bar)^2)
    d_mean = grp[day_col].transform("mean")
    y_mean = grp[val_col].transform("mean")
    d_diff = sub[day_col] - d_mean
    y_diff = sub[val_col] - y_mean
    sub_slope = pd.DataFrame(
        {
            "USUBJID": sub["USUBJID"].values,
            "num": (d_diff * y_diff).values,
            "den": (d_diff ** 2).values,
        }
    )
    slope_sums = sub_slope.groupby("USUBJID", sort=False).sum()
    slope = np.where(
        slope_sums["den"] > 1e-12,
        slope_sums["num"] / slope_sums["den"],
        0.0,
    )
    agg["slope"] = slope

    renamed = agg[["bsl", "last", "delta", "pct_chg", "min", "max", "mean", "std", "slope"]].rename(
        columns={
            "bsl": f"{prefix}_bsl",
            "last": f"{prefix}_last",
            "delta": f"{prefix}_delta",
            "pct_chg": f"{prefix}_pct_chg",
            "min": f"{prefix}_min",
            "max": f"{prefix}_max",
            "mean": f"{prefix}_mean",
            "std": f"{prefix}_std",
            "slope": f"{prefix}_slope",
        }
    )
    return out.merge(renamed, on="USUBJID", how="left")


def build_longitudinal_features(split: SplitData) -> pd.DataFrame:
    """Build longitudinal Day <= 99 features for VS, ECOG, ECG, QS1, QS2 left-joined on USUBJID."""
    ids = split.main["USUBJID"].astype(str)
    blocks: List[pd.DataFrame] = [pd.DataFrame({"USUBJID": ids})]

    for table_name, day_col, value_cols in LONGITUDINAL_SPECS:
        df = split[table_name]
        if table_name == "VS":
            df = _prepare_vs(df)

        # Domain-shift safe presence & visit-rate normalized density (no raw row counts)
        if not df.empty and day_col in df.columns:
            sub_days = df[["USUBJID", day_col]].copy()
            sub_days["USUBJID"] = sub_days["USUBJID"].astype(str)
            sub_days[day_col] = pd.to_numeric(sub_days[day_col], errors="coerce")
            grp_days = sub_days.groupby("USUBJID", sort=False)[day_col].agg(
                obs_n="count",
                d_min="min",
                d_max="max",
            )
            span = (grp_days["d_max"] - grp_days["d_min"]).clip(lower=0.0).fillna(0.0)
            grp_days[f"{table_name}_obs_density"] = grp_days["obs_n"] / (span + 1.0)
            grp_days[f"has_{table_name}_obs"] = 1.0
            meta_df = (
                pd.DataFrame({"USUBJID": ids})
                .merge(
                    grp_days[[f"has_{table_name}_obs", f"{table_name}_obs_density"]],
                    on="USUBJID",
                    how="left",
                )
                .fillna(0.0)
            )
        else:
            meta_df = pd.DataFrame(
                {
                    "USUBJID": ids,
                    f"has_{table_name}_obs": 0.0,
                    f"{table_name}_obs_density": 0.0,
                }
            )
        blocks.append(meta_df.drop(columns=["USUBJID"]))

        for col in value_cols:
            if col not in df.columns:
                continue
            prefix = f"{table_name}_{col}"
            stat_df = _compute_measure_stats(df, day_col=day_col, val_col=col, prefix=prefix, ids=ids)
            blocks.append(stat_df.drop(columns=["USUBJID"]))

    return pd.concat(blocks, axis=1)
