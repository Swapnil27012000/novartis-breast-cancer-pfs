"""Dynamic CSV loader and schema/cutoff validation for Novartis PFS data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import pandas as pd
import yaml

SUBTABLE_NAMES: tuple[str, ...] = (
    "VS",
    "ECOG",
    "ECG",
    "QS1",
    "QS2",
    "PriorMED",
    "PriorRAD",
    "PriorSUR",
)


@dataclass
class SplitData:
    """Container for a dataset split (train or test) and its 8 sub-tables."""

    main: pd.DataFrame
    subtables: Dict[str, pd.DataFrame]

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.subtables[name]


@dataclass
class DatasetBundle:
    """Container for train, test, and sample_submission tables."""

    train: SplitData
    test: SplitData
    sample_submission: pd.DataFrame


def load_config(config_path: Path | str = "configs/config.yaml") -> dict:
    """Load YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_day_cutoffs(
    df: pd.DataFrame,
    table_name: str,
    landmark_day: int = 99,
    target_time_col: str = "PROGRESSDAY",
) -> None:
    """Assert all feature *DAY columns satisfy <= landmark_day and PROGRESSDAY > landmark_day."""
    day_cols = [col for col in df.columns if col.upper().endswith("DAY")]
    for col in day_cols:
        series = df[col].dropna()
        if col == target_time_col:
            if df[col].isna().any():
                raise ValueError(f"{table_name}.{col} contains missing values.")
            if not (series > landmark_day).all():
                bad_min = series.min()
                raise ValueError(
                    f"{table_name}.{col} must be > {landmark_day}, found min={bad_min}."
                )
        else:
            if len(series) > 0 and not (series <= landmark_day).all():
                bad_max = series.max()
                raise ValueError(
                    f"{table_name}.{col} must be <= {landmark_day}, found max={bad_max}."
                )


def validate_usubjid_integrity(
    main_df: pd.DataFrame,
    subtables: Dict[str, pd.DataFrame],
    split_name: str,
    id_col: str = "USUBJID",
) -> None:
    """Verify USUBJID is non-null, unique in main table, and a superset of sub-table IDs."""
    if id_col not in main_df.columns:
        raise ValueError(f"{split_name} main table missing required column '{id_col}'.")
    if main_df[id_col].isna().any():
        raise ValueError(f"{split_name} main table has null '{id_col}' values.")
    if main_df[id_col].duplicated().any():
        n_dup = int(main_df[id_col].duplicated().sum())
        raise ValueError(f"{split_name} main table has {n_dup} duplicate '{id_col}' values.")

    main_ids = set(main_df[id_col])
    for name, sub_df in subtables.items():
        if id_col not in sub_df.columns:
            raise ValueError(f"{split_name}/{name}.csv missing required column '{id_col}'.")
        if sub_df[id_col].isna().any():
            raise ValueError(f"{split_name}/{name}.csv has null '{id_col}' values.")
        orphan_ids = set(sub_df[id_col]) - main_ids
        if orphan_ids:
            raise ValueError(
                f"{split_name}/{name}.csv contains {len(orphan_ids)} '{id_col}' values "
                f"not present in {split_name}.csv."
            )


def _read_csv_with_id(path: Path, id_col: str = "USUBJID") -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected CSV file not found: {path}")
    return pd.read_csv(path, dtype={id_col: str}, low_memory=False)


def load_split(
    main_csv: Path | str,
    subtables_dir: Path | str,
    split_name: str = "split",
    subtable_names: Sequence[str] = SUBTABLE_NAMES,
    landmark_day: int = 99,
    id_col: str = "USUBJID",
    target_time_col: str = "PROGRESSDAY",
    validate: bool = True,
) -> SplitData:
    """Dynamically load a split main CSV and its 8 longitudinal/prior sub-tables."""
    main_path = Path(main_csv)
    sub_dir = Path(subtables_dir)

    main_df = _read_csv_with_id(main_path, id_col=id_col)
    subtables: Dict[str, pd.DataFrame] = {}
    for name in subtable_names:
        subtables[name] = _read_csv_with_id(sub_dir / f"{name}.csv", id_col=id_col)

    if validate:
        validate_usubjid_integrity(main_df, subtables, split_name=split_name, id_col=id_col)
        validate_day_cutoffs(
            main_df,
            table_name=f"{split_name}.csv",
            landmark_day=landmark_day,
            target_time_col=target_time_col,
        )
        for name, sub_df in subtables.items():
            validate_day_cutoffs(
                sub_df,
                table_name=f"{split_name}/{name}.csv",
                landmark_day=landmark_day,
                target_time_col=target_time_col,
            )

    return SplitData(main=main_df, subtables=subtables)


def load_all_data(
    data_dir: Path | str = "data",
    subtable_names: Sequence[str] = SUBTABLE_NAMES,
    landmark_day: int = 99,
    validate: bool = True,
) -> DatasetBundle:
    """Dynamically load train, test, sample_submission, and all 16 sub-tables."""
    root = Path(data_dir)
    train_split = load_split(
        main_csv=root / "train.csv",
        subtables_dir=root / "train",
        split_name="train",
        subtable_names=subtable_names,
        landmark_day=landmark_day,
        validate=validate,
    )
    test_split = load_split(
        main_csv=root / "test.csv",
        subtables_dir=root / "test",
        split_name="test",
        subtable_names=subtable_names,
        landmark_day=landmark_day,
        validate=validate,
    )
    sample_sub = _read_csv_with_id(root / "sample_submission.csv")
    return DatasetBundle(train=train_split, test=test_split, sample_submission=sample_sub)
