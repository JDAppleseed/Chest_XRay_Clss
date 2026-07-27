"""Validation-derived thresholds and multilabel classification metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    label_ranking_average_precision_score,
    label_ranking_loss,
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

    threshold_vector = np.asarray(
        [normalized_thresholds[label] for label in labels],
        dtype=np.float64,
    )
    all_predictions = (probabilities >= threshold_vector).astype(np.int64)

    per_label: dict[str, dict[str, Any]] = {}
    for label_index, label in enumerate(labels):
        label_targets = targets[:, label_index]
        label_probabilities = probabilities[:, label_index]
        predictions = all_predictions[:, label_index]
        has_both_classes = np.unique(label_targets).size == 2
        has_positive = bool(label_targets.sum())
        true_positive = int(((label_targets == 1) & (predictions == 1)).sum())
        true_negative = int(((label_targets == 0) & (predictions == 0)).sum())
        false_positive = int(((label_targets == 0) & (predictions == 1)).sum())
        false_negative = int(((label_targets == 1) & (predictions == 0)).sum())
        positive_support = true_positive + false_negative
        negative_support = true_negative + false_positive
        predicted_positive = true_positive + false_positive
        predicted_negative = true_negative + false_negative
        sensitivity = true_positive / positive_support if positive_support else None
        specificity = true_negative / negative_support if negative_support else None
        negative_predictive_value = (
            true_negative / predicted_negative if predicted_negative else None
        )
        mcc_denominator = (
            predicted_positive * positive_support * negative_support * predicted_negative
        ) ** 0.5
        matthews_correlation_coefficient = (
            ((true_positive * true_negative) - (false_positive * false_negative)) / mcc_denominator
            if mcc_denominator
            else None
        )
        clipped_probabilities = np.clip(
            label_probabilities,
            np.finfo(np.float64).eps,
            1 - np.finfo(np.float64).eps,
        )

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
            "sensitivity": sensitivity,
            "specificity": specificity,
            "negative_predictive_value": negative_predictive_value,
            "f1": float(f1_score(label_targets, predictions, zero_division=0)),
            "accuracy": float((true_positive + true_negative) / len(label_targets)),
            "balanced_accuracy": (
                float((sensitivity + specificity) / 2)
                if sensitivity is not None and specificity is not None
                else None
            ),
            "matthews_correlation_coefficient": (
                float(matthews_correlation_coefficient)
                if matthews_correlation_coefficient is not None
                else None
            ),
            "youden_j": (
                float(sensitivity + specificity - 1)
                if sensitivity is not None and specificity is not None
                else None
            ),
            "brier_score": float(np.mean((label_probabilities - label_targets) ** 2)),
            "log_loss": float(
                -np.mean(
                    label_targets * np.log(clipped_probabilities)
                    + (1 - label_targets) * np.log(1 - clipped_probabilities)
                )
            ),
            "prevalence": float(positive_support / len(label_targets)),
            "predicted_positive_rate": float(predicted_positive / len(label_targets)),
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "threshold": normalized_thresholds[label],
            "threshold_source": sources[label],
            "positive_support": positive_support,
            "negative_support": negative_support,
        }

    macro: dict[str, float | None] = {}
    macro_metric_names = (
        "auroc",
        "auprc",
        "precision",
        "recall",
        "sensitivity",
        "specificity",
        "negative_predictive_value",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "matthews_correlation_coefficient",
        "youden_j",
        "brier_score",
        "log_loss",
        "prevalence",
        "predicted_positive_rate",
    )
    for metric_name in macro_metric_names:
        values = [
            metrics[metric_name]
            for metrics in per_label.values()
            if metrics[metric_name] is not None
        ]
        macro[metric_name] = float(np.mean(values)) if values else None

    flattened_targets = targets.reshape(-1)
    flattened_probabilities = probabilities.reshape(-1)
    flattened_predictions = all_predictions.reshape(-1)
    micro_true_positive = int(((flattened_targets == 1) & (flattened_predictions == 1)).sum())
    micro_true_negative = int(((flattened_targets == 0) & (flattened_predictions == 0)).sum())
    micro_false_positive = int(((flattened_targets == 0) & (flattened_predictions == 1)).sum())
    micro_false_negative = int(((flattened_targets == 1) & (flattened_predictions == 0)).sum())
    micro_precision_denominator = micro_true_positive + micro_false_positive
    micro_recall_denominator = micro_true_positive + micro_false_negative
    micro_specificity_denominator = micro_true_negative + micro_false_positive
    micro_precision = (
        micro_true_positive / micro_precision_denominator if micro_precision_denominator else 0.0
    )
    micro_recall = (
        micro_true_positive / micro_recall_denominator if micro_recall_denominator else 0.0
    )
    micro_specificity = (
        micro_true_negative / micro_specificity_denominator
        if micro_specificity_denominator
        else None
    )
    micro_f1_denominator = micro_precision + micro_recall
    micro = {
        "auroc": (
            float(roc_auc_score(flattened_targets, flattened_probabilities))
            if np.unique(flattened_targets).size == 2
            else None
        ),
        "auprc": (
            float(average_precision_score(flattened_targets, flattened_probabilities))
            if flattened_targets.sum()
            else None
        ),
        "precision": float(micro_precision),
        "recall": float(micro_recall),
        "sensitivity": float(micro_recall),
        "specificity": (float(micro_specificity) if micro_specificity is not None else None),
        "f1": (
            float(2 * micro_precision * micro_recall / micro_f1_denominator)
            if micro_f1_denominator
            else 0.0
        ),
        "accuracy": float(np.mean(flattened_targets == flattened_predictions)),
        "true_positive": micro_true_positive,
        "true_negative": micro_true_negative,
        "false_positive": micro_false_positive,
        "false_negative": micro_false_negative,
    }

    sample_true_positive = ((targets == 1) & (all_predictions == 1)).sum(axis=1)
    sample_false_positive = ((targets == 0) & (all_predictions == 1)).sum(axis=1)
    sample_false_negative = ((targets == 1) & (all_predictions == 0)).sum(axis=1)
    sample_precision_denominator = sample_true_positive + sample_false_positive
    sample_recall_denominator = sample_true_positive + sample_false_negative
    sample_jaccard_denominator = (
        sample_true_positive + sample_false_positive + sample_false_negative
    )
    sample_precision_values = np.divide(
        sample_true_positive,
        sample_precision_denominator,
        out=np.zeros_like(sample_true_positive, dtype=np.float64),
        where=sample_precision_denominator > 0,
    )
    sample_recall_values = np.divide(
        sample_true_positive,
        sample_recall_denominator,
        out=np.zeros_like(sample_true_positive, dtype=np.float64),
        where=sample_recall_denominator > 0,
    )
    sample_f1_values = np.divide(
        2 * sample_precision_values * sample_recall_values,
        sample_precision_values + sample_recall_values,
        out=np.zeros_like(sample_precision_values),
        where=(sample_precision_values + sample_recall_values) > 0,
    )
    sample_jaccard_values = np.divide(
        sample_true_positive,
        sample_jaccard_denominator,
        out=np.zeros_like(sample_true_positive, dtype=np.float64),
        where=sample_jaccard_denominator > 0,
    )
    samples = {
        "exact_match_accuracy": float(np.mean(np.all(targets == all_predictions, axis=1))),
        "hamming_loss": float(np.mean(targets != all_predictions)),
        "hamming_accuracy": float(np.mean(targets == all_predictions)),
        "jaccard": float(sample_jaccard_values.mean()),
        "precision": float(sample_precision_values.mean()),
        "recall": float(sample_recall_values.mean()),
        "f1": float(sample_f1_values.mean()),
        "label_cardinality": float(np.mean(targets.sum(axis=1))),
        "predicted_label_cardinality": float(np.mean(all_predictions.sum(axis=1))),
        "label_ranking_average_precision": (
            float(label_ranking_average_precision_score(targets, probabilities))
            if len(labels) > 1
            else 1.0
        ),
        "label_ranking_loss": (
            float(label_ranking_loss(targets, probabilities)) if len(labels) > 1 else 0.0
        ),
    }

    calibration = {
        "brier_score": float(np.mean((probabilities - targets) ** 2)),
        "expected_calibration_error_10_bin": _expected_calibration_error(
            flattened_targets,
            flattened_probabilities,
            bins=10,
        ),
    }

    return {
        "per_label": per_label,
        "macro": macro,
        "micro": micro,
        "samples": samples,
        "calibration": calibration,
    }


def _expected_calibration_error(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int,
) -> float:
    """Return fixed-width expected calibration error over label instances."""

    if bins < 2:
        raise ValueError("Expected-calibration-error bins must be at least 2.")
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    error = 0.0
    for bin_index in range(bins):
        selected = assignments == bin_index
        if not selected.any():
            continue
        confidence = float(probabilities[selected].mean())
        observed_frequency = float(targets[selected].mean())
        error += float(selected.mean()) * abs(confidence - observed_frequency)
    return float(error)
