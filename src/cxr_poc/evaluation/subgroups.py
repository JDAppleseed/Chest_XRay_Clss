"""Exploratory subgroup reporting for NIH age, sex, and acquisition view."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from cxr_poc.model.metrics import calculate_multilabel_metrics_at_thresholds


def _arrays(frame: pd.DataFrame, labels: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    targets = frame[[f"target_{label}" for label in labels]].to_numpy(dtype=np.int64)
    probabilities = frame[[f"probability_{label}" for label in labels]].to_numpy(dtype=np.float64)
    return targets, probabilities


def _compact_metrics(metrics: dict[str, Any], labels: Sequence[str]) -> dict[str, Any]:
    aggregate_names = (
        "auroc",
        "auprc",
        "precision",
        "recall",
        "sensitivity",
        "specificity",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "brier_score",
    )
    return {
        "macro": {name: metrics["macro"].get(name) for name in aggregate_names},
        "micro": {
            name: metrics["micro"].get(name)
            for name in (
                "auroc",
                "auprc",
                "precision",
                "recall",
                "sensitivity",
                "specificity",
                "f1",
                "accuracy",
            )
        },
        "per_label": {
            label: {
                name: metrics["per_label"][label].get(name)
                for name in (
                    "positive_support",
                    "prevalence",
                    "auroc",
                    "auprc",
                    "sensitivity",
                    "specificity",
                    "f1",
                    "brier_score",
                )
            }
            for label in labels
        },
    }


def evaluate_demographic_subgroups(
    frame: pd.DataFrame,
    labels: Sequence[str],
    thresholds: dict[str, float],
    *,
    minimum_images: int = 100,
    minimum_patients: int = 50,
) -> dict[str, Any]:
    """Calculate descriptive metrics without claiming causal fairness conclusions."""

    if minimum_images < 1 or minimum_patients < 1:
        raise ValueError("Subgroup support minimums must be positive.")
    required = {"age_group", "sex", "view_position", "patient_id"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Enriched evaluation frame is missing subgroup columns: {missing}")

    dimensions = {
        "age_group": ("under_18", "18_to_39", "40_to_64", "65_and_over"),
        "sex": ("female", "male", "unknown"),
        "view_position": ("AP", "PA", "unknown"),
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "purpose": "exploratory_descriptive_subgroup_analysis",
        "demographics_used_as_model_inputs": False,
        "minimum_images": minimum_images,
        "minimum_patients": minimum_patients,
        "caution": (
            "Differences are descriptive, may reflect prevalence/site/label artifacts, and "
            "must not be interpreted as causal fairness conclusions."
        ),
        "dimensions": {},
    }
    for dimension, allowed_values in dimensions.items():
        dimension_groups: dict[str, Any] = {}
        evaluated_values: list[tuple[str, dict[str, Any]]] = []
        for value in allowed_values:
            selected = frame[frame[dimension].astype(str) == value]
            image_count = len(selected)
            patient_count = int(selected["patient_id"].nunique())
            group_record: dict[str, Any] = {
                "image_count": image_count,
                "patient_count": patient_count,
            }
            if image_count < minimum_images or patient_count < minimum_patients:
                group_record["status"] = "insufficient_support"
                group_record["metrics"] = None
            else:
                targets, probabilities = _arrays(selected, labels)
                metrics = calculate_multilabel_metrics_at_thresholds(
                    targets,
                    probabilities,
                    labels,
                    thresholds,
                    threshold_sources=dict.fromkeys(labels, "validation_frozen"),
                )
                compact = _compact_metrics(metrics, labels)
                group_record["status"] = "evaluated"
                group_record["metrics"] = compact
                evaluated_values.append((value, compact))
            dimension_groups[value] = group_record

        ranges: dict[str, dict[str, float | str] | None] = {}
        for metric_name in ("auprc", "sensitivity", "specificity", "f1", "brier_score"):
            defined = [
                (value, metrics["macro"][metric_name])
                for value, metrics in evaluated_values
                if metrics["macro"][metric_name] is not None
            ]
            if len(defined) < 2:
                ranges[metric_name] = None
                continue
            minimum_value, minimum_metric = min(defined, key=lambda item: item[1])
            maximum_value, maximum_metric = max(defined, key=lambda item: item[1])
            ranges[metric_name] = {
                "minimum_group": minimum_value,
                "minimum": float(minimum_metric),
                "maximum_group": maximum_value,
                "maximum": float(maximum_metric),
                "absolute_range": float(maximum_metric - minimum_metric),
            }
        report["dimensions"][dimension] = {
            "groups": dimension_groups,
            "exploratory_macro_metric_ranges": ranges,
        }
    return report
