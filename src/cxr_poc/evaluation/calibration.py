"""Per-label reliability tables and calibration summary metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _validate_calibration_inputs(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
    bins: int,
) -> None:
    if targets.shape != probabilities.shape:
        raise ValueError("Calibration targets and probabilities must have identical shapes.")
    if targets.ndim != 2 or targets.shape[1] != len(labels):
        raise ValueError("Calibration arrays must have shape [images, labels].")
    if not np.isin(targets, [0, 1]).all():
        raise ValueError("Calibration targets must be binary.")
    if (
        not np.isfinite(probabilities).all()
        or not ((0 <= probabilities) & (probabilities <= 1)).all()
    ):
        raise ValueError("Calibration probabilities must be finite values from 0 to 1.")
    if bins < 2:
        raise ValueError("Calibration requires at least two bins.")


def _one_reliability_table(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int,
) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    rows: list[dict[str, Any]] = []
    expected_calibration_error = 0.0
    maximum_calibration_error = 0.0
    for bin_index in range(bins):
        selected = assignments == bin_index
        count = int(selected.sum())
        mean_probability = float(probabilities[selected].mean()) if count else None
        observed_prevalence = float(targets[selected].mean()) if count else None
        absolute_gap = (
            abs(mean_probability - observed_prevalence)
            if mean_probability is not None and observed_prevalence is not None
            else None
        )
        if absolute_gap is not None:
            expected_calibration_error += (count / len(targets)) * absolute_gap
            maximum_calibration_error = max(maximum_calibration_error, absolute_gap)
        rows.append(
            {
                "bin_index": bin_index,
                "lower_bound_inclusive": float(edges[bin_index]),
                "upper_bound_inclusive": (
                    float(edges[bin_index + 1]) if bin_index == bins - 1 else None
                ),
                "upper_bound_exclusive": (
                    float(edges[bin_index + 1]) if bin_index < bins - 1 else None
                ),
                "count": count,
                "mean_probability": mean_probability,
                "observed_prevalence": observed_prevalence,
                "absolute_gap": absolute_gap,
            }
        )
    return {
        "image_count": len(targets),
        "positive_support": int(targets.sum()),
        "brier_score": float(np.mean((probabilities - targets) ** 2)),
        "expected_calibration_error": float(expected_calibration_error),
        "maximum_calibration_error": float(maximum_calibration_error),
        "reliability_bins": rows,
    }


def calculate_per_label_calibration(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Build fixed-width reliability tables for every label and all label instances."""

    _validate_calibration_inputs(targets, probabilities, labels, bins)
    per_label = {
        label: _one_reliability_table(
            targets[:, label_index],
            probabilities[:, label_index],
            bins=bins,
        )
        for label_index, label in enumerate(labels)
    }
    return {
        "schema_version": 1,
        "method": "fixed_width_reliability_bins",
        "bin_count": bins,
        "bin_boundary_policy": "[lower, upper), final bin includes 1.0",
        "per_label": per_label,
        "micro_over_label_instances": _one_reliability_table(
            targets.reshape(-1),
            probabilities.reshape(-1),
            bins=bins,
        ),
    }
