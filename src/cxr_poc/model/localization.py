"""Weakly supervised class-activation localization for DenseNet predictions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torch.nn import functional as F


class BoundingBoxCandidate(BaseModel):
    """One coarse, unvalidated localization candidate in original-image pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label_index: int = Field(ge=0)
    label: str = Field(min_length=1)
    classification_probability: float = Field(ge=0, le=1)
    classification_threshold: float = Field(ge=0, le=1)
    x_min: int = Field(ge=0)
    y_min: int = Field(ge=0)
    x_max: int = Field(gt=0)
    y_max: int = Field(gt=0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    heatmap_threshold: float = Field(gt=0, lt=1)
    feature_map_width: int = Field(gt=0)
    feature_map_height: int = Field(gt=0)
    method: Literal["weakly_supervised_cam"] = "weakly_supervised_cam"
    validation_status: Literal["unvalidated_candidate"] = "unvalidated_candidate"
    coordinate_space: Literal["original_image_pixels"] = "original_image_pixels"

    @model_validator(mode="after")
    def _valid_box(self) -> BoundingBoxCandidate:
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("Bounding-box coordinates must enclose a positive area.")
        if self.x_max > self.image_width or self.y_max > self.image_height:
            raise ValueError("Bounding-box coordinates must remain inside the image.")
        return self


def run_dense_classifier_with_cam(
    model: nn.Module,
    image_batch: torch.Tensor,
    *,
    labels: Sequence[str],
    thresholds: dict[str, float],
    image_width: int,
    image_height: int,
    heatmap_threshold: float = 0.6,
) -> tuple[torch.Tensor, tuple[BoundingBoxCandidate, ...]]:
    """Run DenseNet logits and derive coarse CAM boxes for positive labels.

    Models without the torchvision DenseNet ``features`` plus linear ``classifier``
    contract still run normally and return no localization candidates.
    """

    features_module = getattr(model, "features", None)
    classifier = getattr(model, "classifier", None)
    linear_classifier = (
        classifier
        if isinstance(classifier, nn.Linear)
        else classifier[-1]
        if isinstance(classifier, nn.Sequential)
        and len(classifier) == 2
        and isinstance(classifier[0], nn.Dropout)
        and isinstance(classifier[-1], nn.Linear)
        else None
    )
    if not isinstance(features_module, nn.Module) or linear_classifier is None:
        return model(image_batch), ()

    feature_maps = F.relu(features_module(image_batch), inplace=False)
    if feature_maps.ndim != 4 or feature_maps.shape[0] != 1:
        return model(image_batch), ()
    pooled = F.adaptive_avg_pool2d(feature_maps, (1, 1)).flatten(1)
    logits = classifier(pooled)
    probabilities = torch.sigmoid(logits).detach().cpu().numpy()[0]
    if logits.shape != (1, len(labels)) or linear_classifier.weight.shape[0] != len(labels):
        return logits, ()

    candidates: list[BoundingBoxCandidate] = []
    weights = linear_classifier.weight.detach()
    feature_height, feature_width = feature_maps.shape[-2:]
    for label_index, label in enumerate(labels):
        probability = float(probabilities[label_index])
        threshold = float(thresholds[label])
        if probability < threshold:
            continue
        activation = torch.einsum(
            "c,chw->hw",
            weights[label_index],
            feature_maps[0],
        )
        activation = F.relu(activation).detach().cpu().numpy()
        peak = float(np.max(activation))
        if not np.isfinite(peak) or peak <= 0:
            continue
        normalized = activation / peak
        selected = np.argwhere(normalized >= heatmap_threshold)
        if selected.size == 0:
            continue
        y_min_feature, x_min_feature = selected.min(axis=0)
        y_max_feature, x_max_feature = selected.max(axis=0)
        x_min = int(np.floor(x_min_feature * image_width / feature_width))
        y_min = int(np.floor(y_min_feature * image_height / feature_height))
        x_max = int(np.ceil((x_max_feature + 1) * image_width / feature_width))
        y_max = int(np.ceil((y_max_feature + 1) * image_height / feature_height))
        x_max = min(max(x_max, x_min + 1), image_width)
        y_max = min(max(y_max, y_min + 1), image_height)
        candidates.append(
            BoundingBoxCandidate(
                label_index=label_index,
                label=label,
                classification_probability=probability,
                classification_threshold=threshold,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                image_width=image_width,
                image_height=image_height,
                heatmap_threshold=heatmap_threshold,
                feature_map_width=feature_width,
                feature_map_height=feature_height,
            )
        )
    return logits, tuple(candidates)


def intersection_over_union(
    predicted: BoundingBoxCandidate,
    ground_truth: tuple[int, int, int, int],
) -> float:
    """Compute IoU for one candidate and one ``x_min, y_min, x_max, y_max`` box."""

    ground_x_min, ground_y_min, ground_x_max, ground_y_max = ground_truth
    if ground_x_min >= ground_x_max or ground_y_min >= ground_y_max:
        raise ValueError("Ground-truth bounding box must enclose a positive area.")
    intersection_width = max(
        0,
        min(predicted.x_max, ground_x_max) - max(predicted.x_min, ground_x_min),
    )
    intersection_height = max(
        0,
        min(predicted.y_max, ground_y_max) - max(predicted.y_min, ground_y_min),
    )
    intersection = intersection_width * intersection_height
    predicted_area = (predicted.x_max - predicted.x_min) * (predicted.y_max - predicted.y_min)
    ground_area = (ground_x_max - ground_x_min) * (ground_y_max - ground_y_min)
    union = predicted_area + ground_area - intersection
    return float(intersection / union) if union else 0.0


def intersection_over_detected_box(
    predicted: BoundingBoxCandidate,
    ground_truth: tuple[int, int, int, int],
) -> float:
    """Compute intersection over predicted-box area (IoBB)."""

    ground_x_min, ground_y_min, ground_x_max, ground_y_max = ground_truth
    if ground_x_min >= ground_x_max or ground_y_min >= ground_y_max:
        raise ValueError("Ground-truth bounding box must enclose a positive area.")
    intersection_width = max(
        0,
        min(predicted.x_max, ground_x_max) - max(predicted.x_min, ground_x_min),
    )
    intersection_height = max(
        0,
        min(predicted.y_max, ground_y_max) - max(predicted.y_min, ground_y_min),
    )
    intersection = intersection_width * intersection_height
    predicted_area = (predicted.x_max - predicted.x_min) * (predicted.y_max - predicted.y_min)
    return float(intersection / predicted_area) if predicted_area else 0.0
