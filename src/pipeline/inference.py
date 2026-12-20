"""Offline inference pipeline generating validated submission/submission.csv."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import SplitData, load_config, load_split


def generate_submission(
    config_path: Path | str = "configs/config.yaml",
    test_split_override: SplitData | None = None,
    output_path_override: Path | str | None = None,
) -> pd.DataFrame:
    """Run fold-averaged 4-model ensemble inference and write validated submission.csv."""
    cfg = load_config(config_path)
    paths = cfg["paths"]
    schema = cfg["schema"]
    artifacts_dir = Path(paths["artifacts_dir"])

    with (artifacts_dir / "feature_pipeline.pkl").open("rb") as f:
        feat_pipeline = pickle.load(f)
    with (artifacts_dir / "cox_folds.pkl").open("rb") as f:
        cox_models = pickle.load(f)
    with (artifacts_dir / "lgbm_folds.pkl").open("rb") as f:
        lgbm_models = pickle.load(f)
    with (artifacts_dir / "catboost_folds.pkl").open("rb") as f:
        catboost_models = pickle.load(f)
    with (artifacts_dir / "xgboost_folds.pkl").open("rb") as f:
        xgboost_models = pickle.load(f)
    with (artifacts_dir / "ensemble.pkl").open("rb") as f:
        ensemble = pickle.load(f)

    if test_split_override is not None:
        test_split = test_split_override
    else:
        test_split = load_split(
            main_csv=paths["test_csv"],
            subtables_dir=paths["test_subtables_dir"],
            split_name="test",
            subtable_names=schema["subtables"],
            landmark_day=int(schema["landmark_day"]),
            validate=True,
        )

    test_df = test_split.main
    X_test = feat_pipeline.transform(test_split)

    model_preds = {
        "cox": np.mean([m.predict_risk(X_test) for m in cox_models], axis=0),
        "lgbm": np.mean([m.predict_risk(X_test) for m in lgbm_models], axis=0),
        "catboost": np.mean([m.predict_risk(X_test) for m in catboost_models], axis=0),
        "xgboost": np.mean([m.predict_risk(X_test) for m in xgboost_models], axis=0),
    }

    strata = test_df[schema["stratum_col"]].to_numpy()
    blended = ensemble.predict(model_preds, strata)

    if not np.all(np.isfinite(blended)):
        raise ValueError("Generated predictions contain non-finite (NaN/Inf) values.")

    sub = pd.DataFrame(
        {
            "USUBJID": test_df[schema["id_col"]].astype(str).values,
            "prediction": blended.astype(np.float64),
        }
    )

    out_path = Path(output_path_override or paths["submission_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    print(f"Saved submission to {out_path} with shape {sub.shape}")
    return sub


if __name__ == "__main__":
    generate_submission()
