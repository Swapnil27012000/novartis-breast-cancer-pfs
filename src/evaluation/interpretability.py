"""Out-of-fold SHAP feature importance and clinical predictors report."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap


def _compute_oof_shap_matrix(
    models: Sequence,
    X_train: pd.DataFrame,
    folds: np.ndarray,
    extractor,
) -> np.ndarray | None:
    """Compute OOF SHAP value matrix (n_samples, n_features) for a list of fold models."""
    oof_shap = np.zeros((len(X_train), X_train.shape[1]), dtype=np.float64)
    try:
        for fold, model in enumerate(models):
            va_idx = folds == fold
            X_va = X_train.iloc[va_idx].to_numpy(dtype=np.float64)
            explainer = shap.TreeExplainer(extractor(model))
            vals = explainer.shap_values(X_va)
            if isinstance(vals, list):
                vals = vals[0]
            oof_shap[va_idx] = np.asarray(vals, dtype=np.float64)
        return oof_shap
    except Exception:
        return None


def generate_shap_report(
    X_train: pd.DataFrame,
    folds: np.ndarray,
    lgbm_models: Sequence,
    xgb_models: Sequence | None = None,
    artifacts_dir: Path | str = "artifacts",
    top_n: int = 30,
) -> pd.DataFrame:
    """Compute OOF SHAP importances and save CSV + Markdown clinical report."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lgbm_shap = _compute_oof_shap_matrix(
        lgbm_models, X_train, folds, extractor=lambda m: m.booster_
    )
    xgb_shap = (
        _compute_oof_shap_matrix(xgb_models, X_train, folds, extractor=lambda m: m.model_)
        if xgb_models
        else None
    )

    if lgbm_shap is None and xgb_shap is None:
        raise RuntimeError("Failed to compute SHAP values for both LightGBM and XGBoost.")

    mean_abs_lgbm = (
        np.mean(np.abs(lgbm_shap), axis=0)
        if lgbm_shap is not None
        else np.zeros(X_train.shape[1])
    )
    mean_abs_xgb = (
        np.mean(np.abs(xgb_shap), axis=0)
        if xgb_shap is not None
        else np.zeros(X_train.shape[1])
    )

    # Normalize each model's |SHAP| before averaging so scales are comparable
    norm_lgbm = mean_abs_lgbm / (mean_abs_lgbm.sum() + 1e-12)
    norm_xgb = mean_abs_xgb / (mean_abs_xgb.sum() + 1e-12)
    if lgbm_shap is not None and xgb_shap is not None:
        combined_imp = 0.5 * norm_lgbm + 0.5 * norm_xgb
        ref_shap = 0.5 * lgbm_shap + 0.5 * xgb_shap
    elif lgbm_shap is not None:
        combined_imp = norm_lgbm
        ref_shap = lgbm_shap
    else:
        combined_imp = norm_xgb
        ref_shap = xgb_shap

    # Compute Spearman correlation between feature value and SHAP contribution
    directions: List[float] = []
    X_vals = X_train.to_numpy(dtype=np.float64)
    for j in range(X_train.shape[1]):
        col_x = X_vals[:, j]
        col_s = ref_shap[:, j]
        valid = np.isfinite(col_x) & np.isfinite(col_s)
        if valid.sum() >= 10 and np.std(col_x[valid]) > 1e-12 and np.std(col_s[valid]) > 1e-12:
            corr, _ = spearmanr(col_x[valid], col_s[valid])
            directions.append(float(corr) if np.isfinite(corr) else 0.0)
        else:
            directions.append(0.0)

    df = pd.DataFrame(
        {
            "feature": X_train.columns,
            "mean_abs_shap_norm": combined_imp,
            "mean_abs_shap_lgbm": mean_abs_lgbm,
            "mean_abs_shap_xgb": mean_abs_xgb,
            "risk_direction_corr": directions,
        }
    ).sort_values("mean_abs_shap_norm", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    csv_path = out_dir / "shap_top_features.csv"
    df.to_csv(csv_path, index=False)

    # Write readable clinical markdown report
    top_df = df.head(top_n)
    lines = [
        "# Early Progression Clinical Predictors Report (Day <= 99)",
        "",
        f"Computed via out-of-fold TreeExplainer SHAP across {len(X_train)} patients "
        f"and {X_train.shape[1]} domain-safe features.",
        "",
        "## Top Clinical & Longitudinal Predictors",
        "",
        "| Rank | Feature | Normalized |SHAP| | Risk Direction (Spearman) | Interpretation |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    for _, row in top_df.iterrows():
        corr = float(row["risk_direction_corr"])
        interp = (
            "Higher value -> higher progression risk"
            if corr > 0.05
            else ("Higher value -> lower risk (protective)" if corr < -0.05 else "Non-linear / mixed")
        )
        lines.append(
            f"| {int(row['rank'])} | `{row['feature']}` | {row['mean_abs_shap_norm']:.5f} | "
            f"{corr:+.3f} | {interp} |"
        )

    md_path = out_dir / "clinical_predictors_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df
