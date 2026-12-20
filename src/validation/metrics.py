"""Exact Domain-Stratified Harrell's C-index evaluation metric."""

from __future__ import annotations

from typing import Dict, Tuple, Union

import numpy as np
from lifelines.utils import concordance_index


def _to_1d_float_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"'{name}' must be 1-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"'{name}' must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains non-finite values (NaN or Inf).")
    return arr


def harrell_c_index(
    event_times,
    predictions,
    event_observed,
) -> float:
    """Compute Harrell's C-index where higher prediction means higher risk (shorter survival).

    Matches `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`.
    """
    times = _to_1d_float_array(event_times, "event_times")
    preds = _to_1d_float_array(predictions, "predictions")
    events = _to_1d_float_array(event_observed, "event_observed")

    if not (times.size == preds.size == events.size):
        raise ValueError(
            f"Length mismatch: event_times={times.size}, predictions={preds.size}, "
            f"event_observed={events.size}."
        )

    return float(concordance_index(times, -preds, events))


def domain_stratified_c_index(
    event_times,
    predictions,
    event_observed,
    study_types,
    return_per_stratum: bool = False,
) -> Union[float, Tuple[float, Dict[int, float]]]:
    """Compute Domain-Stratified Harrell's C-index across STUDYTYPE strata.

    Computes `harrell_c_index` independently within each unique `STUDYTYPE` stratum
    and averages the stratum C-indices equally.
    """
    times = _to_1d_float_array(event_times, "event_times")
    preds = _to_1d_float_array(predictions, "predictions")
    events = _to_1d_float_array(event_observed, "event_observed")
    strata = np.asarray(study_types)

    if strata.ndim != 1 or strata.size != times.size:
        raise ValueError(
            f"'study_types' must be 1D with length {times.size}, got shape {strata.shape}."
        )

    unique_strata = sorted(np.unique(strata).tolist())
    stratum_scores: Dict[int, float] = {}
    for stratum in unique_strata:
        mask = strata == stratum
        key = int(stratum) if np.issubdtype(type(stratum), np.integer) else stratum
        stratum_scores[key] = harrell_c_index(
            times[mask],
            preds[mask],
            events[mask],
        )

    mean_score = float(np.mean(list(stratum_scores.values())))
    if return_per_stratum:
        return mean_score, stratum_scores
    return mean_score
