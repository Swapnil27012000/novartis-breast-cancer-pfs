"""End-to-end 5-fold OOF training pipeline for 4-model survival ensemble + SHAP + error analysis."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.data.loader import load_all_data, load_config
from src.evaluation.error_analysis import run_error_analysis
from src.evaluation.interpretability import generate_shap_report
from src.features.pipeline import FeaturePipeline
from src.models.cox_linear import CoxLinearModel
from src.models.ensemble import RankEnsemble
from src.models.gbdt_survival import CatBoostCoxModel, LGBMCoxModel, XGBoostCoxModel
from src.validation.metrics import domain_stratified_c_index
from src.validation.splitter import make_stratified_folds


def run_training(config_path: Path | str = "configs/config.yaml") -> Dict[str, object]:
    """Train 5-fold CoxPH, LightGBM, CatBoost, and XGBoost survival models + RankEnsemble."""
    cfg = load_config(config_path)
    paths = cfg["paths"]
    schema = cfg["schema"]
    cv_cfg = cfg["cv"]
    clean_cfg = cfg["cleaning"]
    feat_cfg = cfg["features"]
    model_cfg = cfg["models"]

    bundle = load_all_data(
        data_dir=paths["data_dir"],
        subtable_names=schema["subtables"],
        landmark_day=schema["landmark_day"],
        validate=True,
    )
    train_df = bundle.train.main

    feat_pipeline = FeaturePipeline(
        qtcf_bounds=tuple(clean_cfg["qtcf_bounds"]),
        drop_zero_train_cols=bool(feat_cfg.get("drop_zero_train_cols", False)),
        use_longitudinal=bool(feat_cfg.get("use_longitudinal", True)),
        use_prior_history=bool(feat_cfg.get("use_prior_history", True)),
    )
    X_train = feat_pipeline.fit_transform(bundle.train)

    times = train_df[schema["time_col"]].to_numpy(dtype=np.float64)
    events = train_df[schema["event_col"]].to_numpy(dtype=np.int64)
    study_types = train_df[schema["stratum_col"]].to_numpy()

    folds = make_stratified_folds(
        train_df,
        event_col=schema["event_col"],
        time_col=schema["time_col"],
        n_splits=int(cv_cfg["n_splits"]),
        time_bins=int(cv_cfg["time_bins"]),
        random_state=int(cv_cfg["random_state"]),
    )

    n_samples = len(train_df)
    oof_preds: Dict[str, np.ndarray] = {
        "cox": np.zeros(n_samples, dtype=np.float64),
        "lgbm": np.zeros(n_samples, dtype=np.float64),
        "catboost": np.zeros(n_samples, dtype=np.float64),
        "xgboost": np.zeros(n_samples, dtype=np.float64),
    }
    fold_models: Dict[str, list] = {
        "cox": [],
        "lgbm": [],
        "catboost": [],
        "xgboost": [],
    }

    cox_params = model_cfg["cox_linear"]
    lgbm_params = model_cfg["lightgbm"]
    cb_params = model_cfg["catboost"]
    xgb_params = model_cfg["xgboost"]

    for fold in range(int(cv_cfg["n_splits"])):
        tr_idx = folds != fold
        va_idx = folds == fold

        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        t_tr, t_va = times[tr_idx], times[va_idx]
        e_tr, e_va = events[tr_idx], events[va_idx]

        # 1. Penalized CoxPH
        cox = CoxLinearModel(
            penalizer=float(cox_params["penalizer"]),
            l1_ratio=float(cox_params["l1_ratio"]),
        ).fit(X_tr, t_tr, e_tr)
        oof_preds["cox"][va_idx] = cox.predict_risk(X_va)
        fold_models["cox"].append(cox)

        # 2. LightGBM Cox
        lgbm = LGBMCoxModel(
            n_estimators=int(lgbm_params["n_estimators"]),
            learning_rate=float(lgbm_params["learning_rate"]),
            num_leaves=int(lgbm_params["num_leaves"]),
            max_depth=int(lgbm_params.get("max_depth", 4)),
            min_child_samples=int(lgbm_params["min_child_samples"]),
            subsample=float(lgbm_params["subsample"]),
            colsample_bytree=float(lgbm_params["colsample_bytree"]),
            reg_alpha=float(lgbm_params.get("reg_alpha", 1.0)),
            reg_lambda=float(lgbm_params.get("reg_lambda", 5.0)),
            random_state=int(lgbm_params["random_state"]) + fold,
        ).fit(X_tr, t_tr, e_tr, X_val=X_va, times_val=t_va, events_val=e_va)
        oof_preds["lgbm"][va_idx] = lgbm.predict_risk(X_va)
        fold_models["lgbm"].append(lgbm)

        # 3. CatBoost Cox
        cb = CatBoostCoxModel(
            iterations=int(cb_params["iterations"]),
            learning_rate=float(cb_params["learning_rate"]),
            depth=int(cb_params["depth"]),
            l2_leaf_reg=float(cb_params.get("l2_leaf_reg", 10.0)),
            subsample=float(cb_params.get("subsample", 0.75)),
            random_seed=int(cb_params["random_seed"]) + fold,
        ).fit(X_tr, t_tr, e_tr, X_val=X_va, times_val=t_va, events_val=e_va)
        oof_preds["catboost"][va_idx] = cb.predict_risk(X_va)
        fold_models["catboost"].append(cb)

        # 4. XGBoost Cox
        xgb = XGBoostCoxModel(
            n_estimators=int(xgb_params["n_estimators"]),
            learning_rate=float(xgb_params["learning_rate"]),
            max_depth=int(xgb_params["max_depth"]),
            min_child_weight=float(xgb_params.get("min_child_weight", 15.0)),
            subsample=float(xgb_params["subsample"]),
            colsample_bytree=float(xgb_params["colsample_bytree"]),
            reg_alpha=float(xgb_params.get("reg_alpha", 1.0)),
            reg_lambda=float(xgb_params.get("reg_lambda", 5.0)),
            random_state=int(xgb_params["random_state"]) + fold,
        ).fit(X_tr, t_tr, e_tr, X_val=X_va, times_val=t_va, events_val=e_va)
        oof_preds["xgboost"][va_idx] = xgb.predict_risk(X_va)
        fold_models["xgboost"].append(xgb)

    # Fit shift-invariant intra-stratum RankEnsemble
    ensemble = RankEnsemble(shrinkage_to_uniform=0.25).fit(
        oof_preds=oof_preds,
        event_times=times,
        event_observed=events,
        study_types=study_types,
        folds=folds,
        random_state=int(cv_cfg["random_state"]),
    )
    oof_ensemble = ensemble.predict(oof_preds, study_types)

    cox_c = domain_stratified_c_index(times, oof_preds["cox"], events, study_types)
    lgbm_c = domain_stratified_c_index(times, oof_preds["lgbm"], events, study_types)
    cb_c = domain_stratified_c_index(times, oof_preds["catboost"], events, study_types)
    xgb_c = domain_stratified_c_index(times, oof_preds["xgboost"], events, study_types)
    ens_c = domain_stratified_c_index(times, oof_ensemble, events, study_types)

    artifacts_dir = Path(paths["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with (artifacts_dir / "feature_pipeline.pkl").open("wb") as f:
        pickle.dump(feat_pipeline, f)
    with (artifacts_dir / "cox_folds.pkl").open("wb") as f:
        pickle.dump(fold_models["cox"], f)
    with (artifacts_dir / "lgbm_folds.pkl").open("wb") as f:
        pickle.dump(fold_models["lgbm"], f)
    with (artifacts_dir / "catboost_folds.pkl").open("wb") as f:
        pickle.dump(fold_models["catboost"], f)
    with (artifacts_dir / "xgboost_folds.pkl").open("wb") as f:
        pickle.dump(fold_models["xgboost"], f)
    with (artifacts_dir / "ensemble.pkl").open("wb") as f:
        pickle.dump(ensemble, f)

    oof_df = pd.DataFrame(
        {
            schema["id_col"]: train_df[schema["id_col"]].astype(str),
            schema["stratum_col"]: study_types,
            schema["event_col"]: events,
            schema["time_col"]: times,
            "fold": folds,
            "cox_pred": oof_preds["cox"],
            "lgbm_pred": oof_preds["lgbm"],
            "catboost_pred": oof_preds["catboost"],
            "xgboost_pred": oof_preds["xgboost"],
            "ensemble_pred": oof_ensemble,
        }
    )
    oof_df.to_csv(artifacts_dir / "oof_predictions.csv", index=False)

    # SHAP interpretability & subgroup/stress error analysis
    generate_shap_report(
        X_train=X_train,
        folds=folds,
        lgbm_models=fold_models["lgbm"],
        xgb_models=fold_models["xgboost"],
        artifacts_dir=artifacts_dir,
    )
    err_report = run_error_analysis(
        train_split=bundle.train,
        X_train=X_train,
        oof_ensemble_preds=oof_ensemble,
        folds=folds,
        feat_pipeline=feat_pipeline,
        fold_models=fold_models,
        ensemble=ensemble,
        artifacts_dir=artifacts_dir,
    )

    metrics = {
        "oof_c_index_cox": float(cox_c),
        "oof_c_index_lgbm": float(lgbm_c),
        "oof_c_index_catboost": float(cb_c),
        "oof_c_index_xgboost": float(xgb_c),
        "oof_c_index_ensemble": float(ens_c),
        "ensemble_weights": ensemble.weights_,
        "simulated_studytype1_stress_c_index": err_report["simulated_studytype1_stress_c_index"],
        "n_train": int(n_samples),
        "n_features": int(X_train.shape[1]),
        "n_splits": int(cv_cfg["n_splits"]),
    }

    with (artifacts_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"5-fold OOF C-index | CoxPH: {cox_c:.5f} | LGBM: {lgbm_c:.5f} | "
        f"CatBoost: {cb_c:.5f} | XGBoost: {xgb_c:.5f} | Ensemble: {ens_c:.5f}"
    )
    print(f"Ensemble weights: {ensemble.weights_}")
    print(f"Simulated STUDYTYPE=1 stress C-index: {err_report['simulated_studytype1_stress_c_index']:.5f}")
    return metrics


if __name__ == "__main__":
    run_training()
