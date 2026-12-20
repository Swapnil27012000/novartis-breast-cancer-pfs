"""Subgroup C-index diagnostics and simulated STUDYTYPE=1 domain-shift stress evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.data.cleaner import identify_zero_variance_train_cols
from src.data.loader import SplitData
from src.models.ensemble import RankEnsemble
from src.validation.metrics import harrell_c_index


def _safe_subgroup_c(
    times: np.ndarray,
    preds: np.ndarray,
    events: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float | int | None]:
    n = int(mask.sum())
    n_events = int(events[mask].sum()) if n > 0 else 0
    if n < 10 or n_events < 2:
        return {"n": n, "events": n_events, "c_index": None}
    try:
        c = harrell_c_index(times[mask], preds[mask], events[mask])
        return {"n": n, "events": n_events, "c_index": float(c)}
    except ZeroDivisionError:
        return {"n": n, "events": n_events, "c_index": None}


def run_error_analysis(
    train_split: SplitData,
    X_train: pd.DataFrame,
    oof_ensemble_preds: np.ndarray,
    folds: np.ndarray,
    feat_pipeline,
    fold_models: Dict[str, list],
    ensemble: RankEnsemble,
    artifacts_dir: Path | str = "artifacts",
) -> Dict[str, object]:
    """Compute subgroup C-index diagnostics and simulated STUDYTYPE=1 OOF stress-test C-index."""
    main_df = train_split.main
    times = main_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    events = main_df["PROGRESS"].to_numpy(dtype=np.int64)

    report: Dict[str, object] = {
        "overall_oof_c_index": float(harrell_c_index(times, oof_ensemble_preds, events)),
        "subgroups": {},
    }

    # 1. AGEGROUP subgroups
    if "AGEGROUP" in main_df.columns:
        age_vals = pd.to_numeric(main_df["AGEGROUP"], errors="coerce").to_numpy()
        report["subgroups"]["AGEGROUP"] = {
            str(int(g)): _safe_subgroup_c(times, oof_ensemble_preds, events, age_vals == g)
            for g in sorted(np.unique(age_vals[~np.isnan(age_vals)]))
        }

    # 2. STAGEBSL subgroups
    if "STAGEBSL" in main_df.columns:
        st_vals = pd.to_numeric(main_df["STAGEBSL"], errors="coerce").to_numpy()
        report["subgroups"]["STAGEBSL"] = {
            str(int(g)): _safe_subgroup_c(times, oof_ensemble_preds, events, st_vals == g)
            for g in sorted(np.unique(st_vals[~np.isnan(st_vals)]))
        }

    # 3. META subgroups
    if "META" in main_df.columns:
        m_vals = pd.to_numeric(main_df["META"], errors="coerce").to_numpy()
        report["subgroups"]["META"] = {
            str(int(g)): _safe_subgroup_c(times, oof_ensemble_preds, events, m_vals == g)
            for g in sorted(np.unique(m_vals[~np.isnan(m_vals)]))
        }

    # 4. Longitudinal data completeness (number of active longitudinal tables per patient)
    obs_cols = [c for c in X_train.columns if c.startswith("has_") and c.endswith("_obs")]
    if obs_cols:
        n_active = X_train[obs_cols].sum(axis=1).to_numpy()
        report["subgroups"]["longitudinal_completeness"] = {
            "low_0_to_2_tables": _safe_subgroup_c(times, oof_ensemble_preds, events, n_active <= 2),
            "mid_3_to_4_tables": _safe_subgroup_c(
                times, oof_ensemble_preds, events, (n_active >= 3) & (n_active <= 4)
            ),
            "high_5_tables": _safe_subgroup_c(times, oof_ensemble_preds, events, n_active >= 5),
        }

    # 5. Simulated STUDYTYPE=1 OOF stress test
    zero_cols = identify_zero_variance_train_cols(main_df)
    stress_main = main_df.copy()
    stress_main["STUDYTYPE"] = 1
    for i, col in enumerate(zero_cols):
        stress_main[col] = float((i % 2) + 1)

    stress_subs = {name: df.copy() for name, df in train_split.subtables.items()}
    stress_subs["ECG"]["QRSINTERV"] = np.nan
    stress_subs["ECG"]["PRINTERV"] = np.nan
    for tbl, day_col in (("VS", "VSTESTDAY"), ("ECG", "ECGDAY"), ("QS1", "QSDAY")):
        df_tbl = stress_subs[tbl]
        if not df_tbl.empty:
            extra = df_tbl.copy()
            extra[day_col] = np.clip(extra[day_col] - 1, -30, 99)
            stress_subs[tbl] = pd.concat([df_tbl, extra], ignore_index=True)

    stress_split = SplitData(main=stress_main, subtables=stress_subs)
    X_stress = feat_pipeline.transform(stress_split)

    stress_oof: Dict[str, np.ndarray] = {}
    for name, models in fold_models.items():
        preds = np.zeros(len(main_df), dtype=np.float64)
        for fold, model in enumerate(models):
            va_idx = folds == fold
            preds[va_idx] = model.predict_risk(X_stress.iloc[va_idx])
        stress_oof[name] = preds

    stress_blend = ensemble.predict(stress_oof, stress_main["STUDYTYPE"].to_numpy())
    report["simulated_studytype1_stress_c_index"] = float(
        harrell_c_index(times, stress_blend, events)
    )

    out_path = Path(artifacts_dir) / "error_analysis_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
