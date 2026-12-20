"""Unit tests for Domain-Stratified Harrell's C-index."""

import numpy as np
import pytest
from lifelines.utils import concordance_index

from src.validation.metrics import domain_stratified_c_index, harrell_c_index


def test_harrell_c_index_matches_lifelines_exact():
    rng = np.random.default_rng(42)
    times = rng.integers(100, 1200, size=200)
    events = rng.integers(0, 2, size=200)
    preds = rng.normal(size=200)

    got = harrell_c_index(times, preds, events)
    expected = concordance_index(times, -preds, events)
    assert abs(got - expected) < 1e-12


def test_domain_stratified_c_index_matches_lifelines_equal_average():
    rng = np.random.default_rng(123)
    n1, n2 = 60, 140  # Imbalanced strata sizes
    study_types = np.array([1] * n1 + [2] * n2)
    times = rng.integers(100, 1000, size=n1 + n2)
    events = rng.integers(0, 2, size=n1 + n2)
    preds = rng.normal(size=n1 + n2)

    score, per_stratum = domain_stratified_c_index(
        times, preds, events, study_types, return_per_stratum=True
    )

    c1 = concordance_index(times[:n1], -preds[:n1], events[:n1])
    c2 = concordance_index(times[n1:], -preds[n1:], events[n1:])
    expected = 0.5 * (c1 + c2)

    assert abs(per_stratum[1] - c1) < 1e-12
    assert abs(per_stratum[2] - c2) < 1e-12
    assert abs(score - expected) < 1e-12


def test_domain_stratified_c_index_invariance_to_additive_and_monotonic_shifts():
    rng = np.random.default_rng(7)
    n1, n2 = 80, 120
    study_types = np.array([1] * n1 + [2] * n2)
    times = rng.integers(100, 1500, size=n1 + n2)
    events = rng.integers(0, 2, size=n1 + n2)
    preds = rng.normal(loc=0.0, scale=2.0, size=n1 + n2)

    base_score = domain_stratified_c_index(times, preds, events, study_types)

    # 1. Different additive offsets per stratum
    additive_preds = preds.copy()
    additive_preds[:n1] += 100.0
    additive_preds[n1:] -= 500.0
    assert abs(domain_stratified_c_index(times, additive_preds, events, study_types) - base_score) < 1e-12

    # 2. Different strictly monotonic nonlinear transformations per stratum
    mono_preds = np.empty_like(preds)
    mono_preds[:n1] = np.exp(0.5 * preds[:n1]) + 42.0
    mono_preds[n1:] = np.sinh(0.3 * preds[n1:]) - 17.0
    assert abs(domain_stratified_c_index(times, mono_preds, events, study_types) - base_score) < 1e-12


def test_harrell_c_index_ties_and_perfect_concordance():
    # Higher prediction -> shorter survival time -> C-index == 1.0
    times = np.array([120, 200, 350, 500])
    events = np.array([1, 1, 1, 1])
    preds = np.array([0.9, 0.7, 0.4, 0.1])
    assert abs(harrell_c_index(times, preds, events) - 1.0) < 1e-12

    # Constant predictions -> 0.5
    const_preds = np.zeros(4)
    assert abs(harrell_c_index(times, const_preds, events) - 0.5) < 1e-12


def test_metric_rejects_non_finite_and_mismatched_inputs():
    times = np.array([100, 200, 300])
    events = np.array([1, 0, 1])
    study = np.array([1, 2, 2])

    with pytest.raises(ValueError, match="non-finite"):
        domain_stratified_c_index(times, np.array([0.1, np.nan, 0.3]), events, study)

    with pytest.raises(ValueError, match="non-finite"):
        domain_stratified_c_index(times, np.array([0.1, np.inf, 0.3]), events, study)

    with pytest.raises(ValueError, match="Length mismatch"):
        harrell_c_index(times, np.array([0.1, 0.2]), events)
