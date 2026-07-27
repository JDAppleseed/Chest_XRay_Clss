"""DenseNet-121 construction for 14-label chest X-ray classification."""

from __future__ import annotations

from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121


def build_densenet121(
    num_labels: int,
    *,
    imagenet_pretrained: bool,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build DenseNet-121 with independent sigmoid-ready logits per label."""

    weights = DenseNet121_Weights.IMAGENET1K_V1 if imagenet_pretrained else None
    model = densenet121(weights=weights)
    input_features = model.classifier.in_features
    model.classifier = nn.Linear(input_features, num_labels)

    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    return model
