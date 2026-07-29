"""Patient-cluster bootstrap confidence intervals for classification metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _core_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    threshold_vector = np.asarray([thresholds[label] for label in labels])
    predictions = (probabilities >= threshold_vector).astype(np.int8)
    per_label: dict[str, dict[str, float | None]] = {}
    for index, label in enumerate(labels):
        truth = targets[:, index]
        probability = probabilities[:, index]
        predicted = predictions[:, index]
        true_positive = int(((truth == 1) & (predicted == 1)).sum())
        true_negative = int(((truth == 0) & (predicted == 0)).sum())
        false_positive = int(((truth == 0) & (predicted == 1)).sum())
        false_negative = int(((truth == 1) & (predicted == 0)).sum())
        sensitivity = _ratio(true_positive, true_positive + false_negative)
        specificity = _ratio(true_negative, true_negative + false_positive)
        precision = _ratio(true_positive, true_positive + false_positive) or 0.0
        recall = sensitivity or 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        per_label[label] = {
            "auroc": (
                float(roc_auc_score(truth, probability)) if np.unique(truth).size == 2 else None
            ),
            "auprc": (float(average_precision_score(truth, probability)) if truth.sum() else None),
            "f1": f1,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "brier_score": float(np.mean((probability - truth) ** 2)),
        }

    macro: dict[str, float | None] = {}
    for metric_name in ("auroc", "auprc", "f1", "sensitivity", "specificity", "brier_score"):
        values = [
            metrics[metric_name]
            for metrics in per_label.values()
            if metrics[metric_name] is not None
        ]
        macro[metric_name] = float(np.mean(values)) if values else None

    truth = targets.reshape(-1)
    probability = probabilities.reshape(-1)
    predicted = predictions.reshape(-1)
    true_positive = int(((truth == 1) & (predicted == 1)).sum())
    true_negative = int(((truth == 0) & (predicted == 0)).sum())
    false_positive = int(((truth == 0) & (predicted == 1)).sum())
    false_negative = int(((truth == 1) & (predicted == 0)).sum())
    sensitivity = _ratio(true_positive, true_positive + false_negative)
    specificity = _ratio(true_negative, true_negative + false_positive)
    precision = _ratio(true_positive, true_positive + false_positive) or 0.0
    recall = sensitivity or 0.0
    micro = {
        "auroc": (float(roc_auc_score(truth, probability)) if np.unique(truth).size == 2 else None),
        "auprc": float(average_precision_score(truth, probability)) if truth.sum() else None,
        "f1": (float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier_score": float(np.mean((probability - truth) ** 2)),
    }
    return {"macro": macro, "micro": micro, "per_label": per_label}


def _interval(
    point_estimate: float | None,
    values: list[float],
    *,
    requested_replicates: int,
    confidence_level: float,
) -> dict[str, Any]:
    if not values:
        return {
            "point_estimate": point_estimate,
            "lower": None,
            "upper": None,
            "valid_replicates": 0,
            "undefined_replicates": requested_replicates,
        }
    tail = (1 - confidence_level) / 2
    return {
        "point_estimate": point_estimate,
        "lower": float(np.quantile(values, tail)),
        "upper": float(np.quantile(values, 1 - tail)),
        "valid_replicates": len(values),
        "undefined_replicates": requested_replicates - len(values),
    }


def patient_cluster_bootstrap_confidence_intervals(
    targets: np.ndarray,
    probabilities: np.ndarray,
    patient_ids: Sequence[str],
    labels: Sequence[str],
    thresholds: dict[str, float],
    *,
    replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 20260729,
) -> dict[str, Any]:
    """Resample patients, retaining all images for each sampled patient cluster."""

    if targets.shape != probabilities.shape or targets.ndim != 2:
        raise ValueError("Bootstrap arrays must have identical [images, labels] shapes.")
    if targets.shape != (len(patient_ids), len(labels)):
        raise ValueError("Bootstrap arrays do not align with patients and labels.")
    if set(thresholds) != set(labels):
        raise ValueError("Bootstrap threshold keys must match labels.")
    if replicates < 10:
        raise ValueError("Patient-cluster bootstrap requires at least 10 replicates.")
    if not 0.5 < confidence_level < 1:
        raise ValueError("Bootstrap confidence level must be between 0.5 and 1.")

    normalized_patient_ids = np.asarray([str(patient_id) for patient_id in patient_ids])
    unique_patients = np.unique(normalized_patient_ids)
    if len(unique_patients) < 2:
        raise ValueError("Patient-cluster bootstrap requires at least two patients.")
    cluster_indices = {
        patient_id: np.flatnonzero(normalized_patient_ids == patient_id)
        for patient_id in unique_patients
    }
    point = _core_metrics(targets, probabilities, labels, thresholds)
    samples: dict[str, dict[str, list[float]]] = {
        section: {
            metric_name: []
            for metric_name in ("auroc", "auprc", "f1", "sensitivity", "specificity", "brier_score")
        }
        for section in ("macro", "micro")
    }
    per_label_samples = {
        label: {
            metric_name: []
            for metric_name in ("auroc", "auprc", "f1", "sensitivity", "specificity", "brier_score")
        }
        for label in labels
    }

    generator = np.random.default_rng(seed)
    for _ in range(replicates):
        sampled_patients = generator.choice(
            unique_patients,
            size=len(unique_patients),
            replace=True,
        )
        sampled_indices = np.concatenate(
            [cluster_indices[patient_id] for patient_id in sampled_patients]
        )
        replicate_metrics = _core_metrics(
            targets[sampled_indices],
            probabilities[sampled_indices],
            labels,
            thresholds,
        )
        for section in ("macro", "micro"):
            for metric_name, value in replicate_metrics[section].items():
                if value is not None:
                    samples[section][metric_name].append(float(value))
        for label in labels:
            for metric_name, value in replicate_metrics["per_label"][label].items():
                if value is not None:
                    per_label_samples[label][metric_name].append(float(value))

    intervals: dict[str, Any] = {"macro": {}, "micro": {}, "per_label": {}}
    for section in ("macro", "micro"):
        for metric_name, values in samples[section].items():
            intervals[section][metric_name] = _interval(
                point[section][metric_name],
                values,
                requested_replicates=replicates,
                confidence_level=confidence_level,
            )
    for label in labels:
        intervals["per_label"][label] = {}
        for metric_name, values in per_label_samples[label].items():
            intervals["per_label"][label][metric_name] = _interval(
                point["per_label"][label][metric_name],
                values,
                requested_replicates=replicates,
                confidence_level=confidence_level,
            )
    return {
        "schema_version": 1,
        "method": "nonparametric_patient_cluster_percentile_bootstrap",
        "resampling_unit": "patient",
        "all_images_retained_per_sampled_patient": True,
        "patient_count": len(unique_patients),
        "replicates": replicates,
        "confidence_level": confidence_level,
        "seed": seed,
        "intervals": intervals,
    }
