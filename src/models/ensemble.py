"""Shift-invariant intra-stratum rank ensemble with regularized OOF optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import rankdata

from src.validation.metrics import domain_stratified_c_index


def intra_stratum_rank_normalize(preds: np.ndarray, study_types: np.ndarray) -> np.ndarray:
    """Rank-normalize predictions to (0, 1] independently inside each STUDYTYPE stratum."""
    arr = np.asarray(preds, dtype=np.float64)
    strata = np.asarray(study_types)
    ranked = np.empty_like(arr, dtype=np.float64)
    for stratum in np.unique(strata):
        mask = strata == stratum
        n = int(mask.sum())
        ranked[mask] = rankdata(arr[mask], method="average") / float(n)
    return ranked


@dataclass
class RankEnsemble:
    """Non-negative convex rank-blend across multiple survival models."""

    model_names: List[str] = field(default_factory=list)
    weights_: Dict[str, float] = field(default_factory=dict)
    shrinkage_to_uniform: float = 0.25

    def fit(
        self,
        oof_preds: Dict[str, np.ndarray],
        event_times: np.ndarray,
        event_observed: np.ndarray,
        study_types: np.ndarray,
        folds: np.ndarray,
        n_random_candidates: int = 3000,
        random_state: int = 42,
    ) -> "RankEnsemble":
        """Optimize simplex weights with nested fold validation and uniform shrinkage."""
        self.model_names = list(oof_preds.keys())
        m = len(self.model_names)
        if m == 0:
            raise ValueError("oof_preds must contain at least one model.")
        if m == 1:
            self.weights_ = {self.model_names[0]: 1.0}
            return self

        ranked_matrix = np.column_stack(
            [
                intra_stratum_rank_normalize(oof_preds[name], study_types)
                for name in self.model_names
            ]
        )

        rng = np.random.default_rng(random_state)
        # Candidate simplex weights: uniform + single-model corners + Dirichlet grid
        candidates = [np.full(m, 1.0 / m)]
        for i in range(m):
            e = np.zeros(m)
            e[i] = 1.0
            candidates.append(e)
        dir_samples = rng.dirichlet(np.ones(m) * 1.5, size=n_random_candidates)
        candidate_weights = np.vstack([candidates, dir_samples])

        # Nested CV weight selection to prevent overfitting to OOF
        unique_folds = np.unique(folds)
        fold_best_weights = []
        for f in unique_folds:
            in_mask = folds != f
            sub_ranks = ranked_matrix[in_mask]
            sub_t = event_times[in_mask]
            sub_e = event_observed[in_mask]
            sub_s = study_types[in_mask]

            best_score = -1.0
            best_w = candidate_weights[0]
            for w in candidate_weights:
                blend = sub_ranks @ w
                score = domain_stratified_c_index(sub_t, blend, sub_e, sub_s)
                if score > best_score:
                    best_score = score
                    best_w = w
            fold_best_weights.append(best_w)

        mean_w = np.mean(fold_best_weights, axis=0)
        uniform_w = np.full(m, 1.0 / m)
        shrunk_w = (1.0 - self.shrinkage_to_uniform) * mean_w + self.shrinkage_to_uniform * uniform_w
        shrunk_w = shrunk_w / shrunk_w.sum()

        self.weights_ = {
            name: float(w) for name, w in zip(self.model_names, shrunk_w)
        }
        return self

    def predict(
        self,
        model_preds: Dict[str, np.ndarray],
        study_types: np.ndarray,
    ) -> np.ndarray:
        """Compute intra-stratum rank-averaged ensemble predictions."""
        if not self.weights_:
            raise RuntimeError("RankEnsemble must be fitted before calling predict().")

        total = None
        for name, weight in self.weights_.items():
            ranked = intra_stratum_rank_normalize(model_preds[name], study_types)
            contrib = weight * ranked
            total = contrib if total is None else (total + contrib)

        if total is None or not np.all(np.isfinite(total)):
            raise ValueError("Ensemble predictions contain non-finite values.")
        return total
