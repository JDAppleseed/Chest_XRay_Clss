"""Versioned image-classifier construction for chest X-ray research."""

from __future__ import annotations

from torch import nn
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    DenseNet121_Weights,
    EfficientNet_V2_S_Weights,
    Swin_V2_T_Weights,
    convnext_tiny,
    densenet121,
    efficientnet_v2_s,
    swin_v2_t,
)

SUPPORTED_ARCHITECTURES = (
    "densenet121",
    "convnext_tiny",
    "swin_v2_t",
    "efficientnet_v2_s",
)


def _head_with_optional_dropout(
    input_features: int,
    num_labels: int,
    dropout: float,
) -> nn.Module:
    if not 0 <= dropout < 1:
        raise ValueError("Classifier dropout must be in [0, 1).")
    if dropout == 0:
        return nn.Linear(input_features, num_labels)
    return nn.Sequential(nn.Dropout(p=dropout), nn.Linear(input_features, num_labels))


def classifier_head(model: nn.Module, architecture: str) -> nn.Module:
    """Return the trainable prediction head for a supported architecture."""

    if architecture in {"densenet121", "convnext_tiny", "efficientnet_v2_s"}:
        return model.classifier
    if architecture == "swin_v2_t":
        return model.head
    raise ValueError(f"Unsupported classifier architecture: {architecture}")


def classifier_backbone(model: nn.Module, architecture: str) -> nn.Module:
    """Return the feature-producing backbone for a supported architecture."""

    if architecture == "densenet121":
        return model.features
    if architecture in {"convnext_tiny", "efficientnet_v2_s"}:
        return model.features
    if architecture == "swin_v2_t":
        return model.features
    raise ValueError(f"Unsupported classifier architecture: {architecture}")


def build_classifier(
    architecture: str,
    num_labels: int,
    *,
    imagenet_pretrained: bool,
    freeze_backbone: bool = False,
    dropout: float = 0.0,
) -> nn.Module:
    """Build one supported backbone with independent sigmoid-ready logits."""

    if architecture == "densenet121":
        weights = DenseNet121_Weights.IMAGENET1K_V1 if imagenet_pretrained else None
        model = densenet121(weights=weights)
        model.classifier = _head_with_optional_dropout(
            model.classifier.in_features,
            num_labels,
            dropout,
        )
    elif architecture == "convnext_tiny":
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if imagenet_pretrained else None
        model = convnext_tiny(weights=weights)
        input_features = model.classifier[-1].in_features
        model.classifier[-1] = _head_with_optional_dropout(
            input_features,
            num_labels,
            dropout,
        )
    elif architecture == "swin_v2_t":
        weights = Swin_V2_T_Weights.IMAGENET1K_V1 if imagenet_pretrained else None
        model = swin_v2_t(weights=weights)
        model.head = _head_with_optional_dropout(
            model.head.in_features,
            num_labels,
            dropout,
        )
    elif architecture == "efficientnet_v2_s":
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if imagenet_pretrained else None
        model = efficientnet_v2_s(weights=weights)
        input_features = model.classifier[-1].in_features
        model.classifier[-1] = _head_with_optional_dropout(
            input_features,
            num_labels,
            dropout,
        )
    else:
        raise ValueError(
            f"Unsupported classifier architecture: {architecture}; "
            f"choose one of {SUPPORTED_ARCHITECTURES}."
        )

    if freeze_backbone:
        head_parameter_ids = {
            id(parameter) for parameter in classifier_head(model, architecture).parameters()
        }
        for parameter in model.parameters():
            parameter.requires_grad = id(parameter) in head_parameter_ids
    return model


def build_densenet121(
    num_labels: int,
    *,
    imagenet_pretrained: bool,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Backward-compatible DenseNet-121 builder for schema-v1 bundles."""

    return build_classifier(
        "densenet121",
        num_labels,
        imagenet_pretrained=imagenet_pretrained,
        freeze_backbone=freeze_backbone,
        dropout=0.0,
    )
