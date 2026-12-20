"""Submission schema, ID alignment, dynamic sizing, and finite-value checks."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import SplitData, load_all_data
from src.pipeline.inference import generate_submission


def _assert_valid_submission(sub: pd.DataFrame, expected_ids: pd.Series) -> None:
    assert list(sub.columns) == ["USUBJID", "prediction"]
    assert len(sub) == len(expected_ids)
    assert not sub["USUBJID"].duplicated().any()
    assert set(sub["USUBJID"]) == set(expected_ids.astype(str))
    assert list(sub["USUBJID"]) == list(expected_ids.astype(str))
    assert pd.api.types.is_numeric_dtype(sub["prediction"])
    assert not pd.api.types.is_bool_dtype(sub["prediction"])
    assert np.all(np.isfinite(sub["prediction"].to_numpy(dtype=np.float64)))


def test_submission_matches_local_test_schema(tmp_path: Path):
    bundle = load_all_data("data", validate=True)
    out_csv = tmp_path / "submission.csv"
    sub = generate_submission(
        config_path="configs/config.yaml",
        output_path_override=out_csv,
    )
    assert out_csv.exists()
    loaded = pd.read_csv(out_csv, dtype={"USUBJID": str})
    _assert_valid_submission(loaded, bundle.test.main["USUBJID"])


def test_submission_handles_dynamic_test_row_count(tmp_path: Path):
    bundle = load_all_data("data", validate=True)
    # Simulate a larger hidden test set (24 patients across both STUDYTYPE=1 and STUDYTYPE=2)
    dyn_main = bundle.train.main.iloc[:24].drop(columns=["PROGRESS", "PROGRESSDAY"]).copy()
    dyn_main["STUDYTYPE"] = [1 if i % 2 == 0 else 2 for i in range(24)]
    dyn_ids = set(dyn_main["USUBJID"])
    dyn_subs = {
        name: df[df["USUBJID"].isin(dyn_ids)].copy()
        for name, df in bundle.train.subtables.items()
    }
    dyn_split = SplitData(main=dyn_main, subtables=dyn_subs)

    out_csv = tmp_path / "dynamic_submission.csv"
    sub = generate_submission(
        config_path="configs/config.yaml",
        test_split_override=dyn_split,
        output_path_override=out_csv,
    )
    loaded = pd.read_csv(out_csv, dtype={"USUBJID": str})
    _assert_valid_submission(loaded, dyn_main["USUBJID"])
