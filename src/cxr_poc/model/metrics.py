"""Validation-derived thresholds and multilabel classification metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_arrays(targets: np.ndarray, probabilities: np.ndarray, labels: Sequence[str]) -> None:
    if targets.shape != probabilities.shape:
        raise ValueError("Targets and probabilities must have identical shapes.")
    if targets.ndim != 2 or targets.shape[1] != len(labels):
        raise ValueError("Metric arrays must have shape [samples, labels].")
    if not np.isin(targets, [0, 1]).all():
        raise ValueError("Metric targets must be binary.")
    invalid_probabilities = (
        not np.isfinite(probabilities).all()
        or not ((0 <= probabilities) & (probabilities <= 1)).all()
    )
    if invalid_probabilities:
        raise ValueError("Metric probabilities must be finite values from 0 to 1.")


def derive_validation_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
    *,
    default_threshold: float = 0.5,
) -> tuple[dict[str, float], dict[str, str]]:
    """Select each threshold by validation F1, falling back for one-class labels."""

    _validate_arrays(targets, probabilities, labels)
    thresholds: dict[str, float] = {}
    sources: dict[str, str] = {}
    for label_index, label in enumerate(labels):
        label_targets = targets[:, label_index]
        label_probabilities = probabilities[:, label_index]
        if np.unique(label_targets).size < 2:
            thresholds[label] = float(default_threshold)
            sources[label] = "default_insufficient_validation_classes"
            continue

        precision, recall, candidates = precision_recall_curve(label_targets, label_probabilities)
        denominator = precision[:-1] + recall[:-1]
        f1_values = np.divide(
            2 * precision[:-1] * recall[:-1],
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        best_index = int(np.argmax(f1_values))
        thresholds[label] = float(candidates[best_index])
        sources[label] = "validation_max_f1"
    return thresholds, sources


def calculate_multilabel_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
    *,
    default_threshold: float = 0.5,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Calculate required per-label metrics using validation-derived thresholds."""

    _validate_arrays(targets, probabilities, labels)
    thresholds, threshold_sources = derive_validation_thresholds(
        targets,
        probabilities,
        labels,
        default_threshold=default_threshold,
    )

    metrics = calculate_multilabel_metrics_at_thresholds(
        targets,
        probabilities,
        labels,
        thresholds,
        threshold_sources=threshold_sources,
    )
    return metrics, thresholds


def calculate_multilabel_metrics_at_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
    thresholds: dict[str, float],
    *,
    threshold_sources: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Calculate metrics at already-frozen thresholds without optimizing them."""

    _validate_arrays(targets, probabilities, labels)
    if set(thresholds) != set(labels):
        raise ValueError("Threshold keys must match the configured label order exactly.")
    normalized_thresholds: dict[str, float] = {}
    for label in labels:
        threshold = thresholds[label]
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold)
            or not 0 <= threshold <= 1
        ):
            raise ValueError(f"Threshold for {label} must be a finite value from 0 to 1.")
        normalized_thresholds[label] = float(threshold)
    sources = threshold_sources or dict.fromkeys(labels, "frozen")
    if set(sources) != set(labels):
        raise ValueError("Threshold-source keys must match the configured labels exactly.")

    per_label: dict[str, dict[str, Any]] = {}
    for label_index, label in enumerate(labels):
        label_targets = targets[:, label_index]
        label_probabilities = probabilities[:, label_index]
        predictions = (label_probabilities >= normalized_thresholds[label]).astype(np.int64)
        has_both_classes = np.unique(label_targets).size == 2
        has_positive = bool(label_targets.sum())

        per_label[label] = {
            "auroc": (
                float(roc_auc_score(label_targets, label_probabilities))
                if has_both_classes
                else None
            ),
            "auprc": (
                float(average_precision_score(label_targets, label_probabilities))
                if has_positive
                else None
            ),
            "precision": float(precision_score(label_targets, predictions, zero_division=0)),
            "recall": float(recall_score(label_targets, predictions, zero_division=0)),
            "f1": float(f1_score(label_targets, predictions, zero_division=0)),
            "threshold": normalized_thresholds[label],
            "threshold_source": sources[label],
            "positive_support": int(label_targets.sum()),
            "negative_support": int(len(label_targets) - label_targets.sum()),
        }

    macro: dict[str, float | None] = {}
    for metric_name in ("auroc", "auprc", "precision", "recall", "f1"):
        values = [
            metrics[metric_name]
            for metrics in per_label.values()
            if metrics[metric_name] is not None
        ]
        macro[metric_name] = float(np.mean(values)) if values else None

    return {"per_label": per_label, "macro": macro}
