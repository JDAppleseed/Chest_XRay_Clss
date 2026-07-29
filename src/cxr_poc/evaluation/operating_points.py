"""Descriptive sensitivity-at-specificity operating-curve summaries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_curve


def _one_operating_point(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    minimum_specificity: float,
) -> dict[str, Any]:
    positive_support = int(targets.sum())
    negative_support = int(len(targets) - positive_support)
    if not positive_support or not negative_support:
        return {
            "status": "undefined_one_class",
            "sensitivity": None,
            "specificity": None,
            "curve_threshold": None,
            "positive_support": positive_support,
            "negative_support": negative_support,
        }
    false_positive_rate, true_positive_rate, thresholds = roc_curve(targets, probabilities)
    specificity = 1 - false_positive_rate
    eligible = np.flatnonzero((specificity >= minimum_specificity) & np.isfinite(thresholds))
    if not len(eligible):
        return {
            "status": "undefined_no_finite_threshold",
            "sensitivity": None,
            "specificity": None,
            "curve_threshold": None,
            "positive_support": positive_support,
            "negative_support": negative_support,
        }
    best_sensitivity = true_positive_rate[eligible].max()
    sensitivity_ties = eligible[true_positive_rate[eligible] == best_sensitivity]
    best_index = int(sensitivity_ties[np.argmax(specificity[sensitivity_ties])])
    return {
        "status": "reported_for_curve_description_only",
        "sensitivity": float(true_positive_rate[best_index]),
        "specificity": float(specificity[best_index]),
        "curve_threshold": float(thresholds[best_index]),
        "positive_support": positive_support,
        "negative_support": negative_support,
    }


def calculate_sensitivity_at_specificity(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
    *,
    minimum_specificity: float = 0.90,
) -> dict[str, Any]:
    """Report curve-derived sensitivity without treating test thresholds as deployable."""

    if targets.shape != probabilities.shape or targets.ndim != 2:
        raise ValueError("Operating-point arrays must have identical [images, labels] shapes.")
    if targets.shape[1] != len(labels):
        raise ValueError("Operating-point arrays do not match the label order.")
    if not 0 < minimum_specificity < 1:
        raise ValueError("Minimum specificity must be between 0 and 1.")
    per_label = {
        label: _one_operating_point(
            targets[:, label_index],
            probabilities[:, label_index],
            minimum_specificity=minimum_specificity,
        )
        for label_index, label in enumerate(labels)
    }
    sensitivities = [
        record["sensitivity"] for record in per_label.values() if record["sensitivity"] is not None
    ]
    return {
        "target_minimum_specificity": minimum_specificity,
        "threshold_policy": (
            "Curve-derived thresholds are descriptive evaluation outputs only and must not "
            "replace validation-frozen deployment thresholds."
        ),
        "macro_sensitivity": float(np.mean(sensitivities)) if sensitivities else None,
        "defined_label_count": len(sensitivities),
        "per_label": per_label,
    }
