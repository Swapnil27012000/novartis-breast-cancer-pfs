"""Domain-shift stress tests simulating STUDYTYPE=1 missing ECG & active alias columns."""

import numpy as np
import pandas as pd

from src.data.cleaner import identify_zero_variance_train_cols
from src.data.loader import SplitData, load_all_data
from src.features.pipeline import FeaturePipeline
from src.models.cox_linear import CoxLinearModel
from src.models.gbdt_survival import LGBMCoxModel


def test_studytype1_domain_shift_stress():
    bundle = load_all_data("data", validate=True)
    train_split = bundle.train
    zero_cols = identify_zero_variance_train_cols(train_split.main)
    assert len(zero_cols) == 60
    assert "THERAPY5" in zero_cols

    # Fit pipeline and models on a small slice of train
    pipeline = FeaturePipeline(qtcf_bounds=(250.0, 700.0), drop_zero_train_cols=False)
    X_train = pipeline.fit_transform(train_split)
    times = train_split.main["PROGRESSDAY"].to_numpy(dtype=np.float64)
    events = train_split.main["PROGRESS"].to_numpy(dtype=np.int64)

    cox = CoxLinearModel(penalizer=0.1, l1_ratio=0.5).fit(X_train, times, events)
    lgbm = LGBMCoxModel(n_estimators=25, learning_rate=0.05).fit(X_train, times, events)

    # Construct synthetic STUDYTYPE=1 stress cohort from 40 train patients
    stress_main = train_split.main.iloc[:40].copy()
    stress_main["STUDYTYPE"] = 1
    # Activate THERAPY5 and all 59 zero-in-train alias columns with non-zero values
    for i, col in enumerate(zero_cols):
        stress_main[col] = float((i % 3) + 1)

    stress_ids = set(stress_main["USUBJID"])
    stress_subs = {
        name: df[df["USUBJID"].isin(stress_ids)].copy()
        for name, df in train_split.subtables.items()
    }
    # Force QRSINTERV and PRINTERV to 100% NaN and inject extreme QTCFTIME outliers
    stress_subs["ECG"]["QRSINTERV"] = np.nan
    stress_subs["ECG"]["PRINTERV"] = np.nan
    if len(stress_subs["ECG"]) >= 2:
        stress_subs["ECG"].iloc[0, stress_subs["ECG"].columns.get_loc("QTCFTIME")] = 120.0
        stress_subs["ECG"].iloc[1, stress_subs["ECG"].columns.get_loc("QTCFTIME")] = 999.0

    stress_split = SplitData(main=stress_main, subtables=stress_subs)
    X_stress = pipeline.transform(stress_split)

    assert list(X_stress.columns) == list(X_train.columns)
    assert X_stress.shape == (40, X_train.shape[1])
    assert (X_stress["ECG_OUTLIER_ANY"] >= 0).all()

    cox_preds = cox.predict_risk(X_stress)
    lgbm_preds = lgbm.predict_risk(X_stress)

    assert cox_preds.shape == (40,)
    assert lgbm_preds.shape == (40,)
    assert np.all(np.isfinite(cox_preds))
    assert np.all(np.isfinite(lgbm_preds))

    # Verify QRSINTERV and PRINTERV are excluded from longitudinal features
    assert not any(c.startswith("ECG_QRSINTERV") or c.startswith("ECG_PRINTERV") for c in X_train.columns)


def test_denser_longitudinal_sampling_stability():
    """Simulate 3x denser STUDYTYPE=1 visit schedules in VS, ECG, QS1 and check prediction stability."""
    from scipy.stats import spearmanr

    bundle = load_all_data("data", validate=True)
    train_split = bundle.train

    pipeline = FeaturePipeline(qtcf_bounds=(250.0, 700.0), drop_zero_train_cols=False)
    X_train = pipeline.fit_transform(train_split)
    times = train_split.main["PROGRESSDAY"].to_numpy(dtype=np.float64)
    events = train_split.main["PROGRESS"].to_numpy(dtype=np.int64)

    lgbm = LGBMCoxModel(n_estimators=40, learning_rate=0.05).fit(X_train, times, events)

    base_main = train_split.main.iloc[:50].copy()
    base_ids = set(base_main["USUBJID"])
    base_subs = {
        name: df[df["USUBJID"].isin(base_ids)].copy()
        for name, df in train_split.subtables.items()
    }
    base_split = SplitData(main=base_main, subtables=base_subs)
    X_base = pipeline.transform(base_split)
    preds_base = lgbm.predict_risk(X_base)

    # Create 3x denser longitudinal records in VS, ECG, QS1 (preserving baseline/last values)
    dense_subs = {name: df.copy() for name, df in base_subs.items()}
    for tbl, day_col in (("VS", "VSTESTDAY"), ("ECG", "ECGDAY"), ("QS1", "QSDAY")):
        df_tbl = dense_subs[tbl]
        if not df_tbl.empty:
            extra1 = df_tbl.copy()
            extra2 = df_tbl.copy()
            extra1[day_col] = np.clip(extra1[day_col] - 1, -30, 99)
            extra2[day_col] = np.clip(extra2[day_col] - 2, -30, 99)
            dense_subs[tbl] = pd.concat([df_tbl, extra1, extra2], ignore_index=True)

    dense_main = base_main.copy()
    dense_main["STUDYTYPE"] = 1
    dense_split = SplitData(main=dense_main, subtables=dense_subs)
    X_dense = pipeline.transform(dense_split)
    preds_dense = lgbm.predict_risk(X_dense)

    assert np.all(np.isfinite(preds_dense))
    corr, _ = spearmanr(preds_base, preds_dense)
    assert corr > 0.90, f"Predictions drifted too much under 3x visit density: spearman={corr:.4f}"
