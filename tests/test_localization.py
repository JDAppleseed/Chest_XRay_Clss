from __future__ import annotations

import pytest
import torch
from torch import nn

from cxr_poc.model.localization import (
    BoundingBoxCandidate,
    intersection_over_detected_box,
    intersection_over_union,
    run_dense_classifier_with_cam,
)


class TinyCamNetwork(nn.Module):
    def __init__(self, *, dropout: bool = False) -> None:
        super().__init__()
        self.features = nn.Identity()
        linear = nn.Linear(3, 2, bias=False)
        self.classifier = nn.Sequential(nn.Dropout(0.2), linear) if dropout else linear
        with torch.no_grad():
            linear.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ]
                )
            )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.features(image))
        pooled = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        return self.classifier(pooled)


def test_cam_generates_coarse_box_only_for_threshold_positive_labels() -> None:
    image = torch.zeros(1, 3, 4, 4)
    image[:, 0, :2, :2] = 4
    model = TinyCamNetwork()

    logits, candidates = run_dense_classifier_with_cam(
        model,
        image,
        labels=("Mass", "Nodule"),
        thresholds={"Mass": 0.5, "Nodule": 0.9},
        image_width=400,
        image_height=200,
        heatmap_threshold=0.6,
    )

    assert logits.shape == (1, 2)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.label == "Mass"
    assert (candidate.x_min, candidate.y_min, candidate.x_max, candidate.y_max) == (
        0,
        0,
        200,
        100,
    )
    assert candidate.method == "weakly_supervised_cam"
    assert candidate.validation_status == "unvalidated_candidate"


def test_cam_supports_densenet_head_with_configured_dropout() -> None:
    image = torch.zeros(1, 3, 4, 4)
    image[:, 0, :2, :2] = 4
    model = TinyCamNetwork(dropout=True).eval()

    logits, candidates = run_dense_classifier_with_cam(
        model,
        image,
        labels=("Mass", "Nodule"),
        thresholds={"Mass": 0.5, "Nodule": 0.9},
        image_width=400,
        image_height=200,
        heatmap_threshold=0.6,
    )

    assert logits.shape == (1, 2)
    assert tuple(candidate.label for candidate in candidates) == ("Mass",)


def test_localization_overlap_metrics_report_iou_and_iobb() -> None:
    candidate = BoundingBoxCandidate(
        label_index=0,
        label="Mass",
        classification_probability=0.8,
        classification_threshold=0.5,
        x_min=10,
        y_min=10,
        x_max=30,
        y_max=30,
        image_width=100,
        image_height=100,
        heatmap_threshold=0.6,
        feature_map_width=7,
        feature_map_height=7,
    )

    assert intersection_over_union(candidate, (20, 20, 40, 40)) == pytest.approx(1 / 7)
    assert intersection_over_detected_box(candidate, (20, 20, 40, 40)) == 0.25
