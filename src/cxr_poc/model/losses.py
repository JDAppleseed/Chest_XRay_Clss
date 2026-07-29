"""Versioned loss functions for imbalanced multilabel research."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class AsymmetricMultilabelLoss(nn.Module):
    """Asymmetric focal-style loss for positive/negative multilabel imbalance."""

    def __init__(
        self,
        *,
        gamma_negative: float = 4.0,
        gamma_positive: float = 1.0,
        negative_probability_clip: float = 0.05,
    ) -> None:
        super().__init__()
        if gamma_negative < 0 or gamma_positive < 0:
            raise ValueError("Asymmetric-loss gamma values must be nonnegative.")
        if not 0 <= negative_probability_clip < 1:
            raise ValueError("Asymmetric-loss clipping must be in [0, 1).")
        self.gamma_negative = gamma_negative
        self.gamma_positive = gamma_positive
        self.negative_probability_clip = negative_probability_clip

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError("Asymmetric-loss logits and targets must have identical shapes.")
        positive_probabilities = torch.sigmoid(logits)
        negative_probabilities = 1 - positive_probabilities
        if self.negative_probability_clip:
            negative_probabilities = (
                negative_probabilities + self.negative_probability_clip
            ).clamp(max=1)

        positive_log = torch.log(positive_probabilities.clamp_min(1e-8))
        negative_log = torch.log(negative_probabilities.clamp_min(1e-8))
        loss = targets * positive_log + (1 - targets) * negative_log

        if self.gamma_negative or self.gamma_positive:
            probability = positive_probabilities * targets + negative_probabilities * (1 - targets)
            gamma = self.gamma_positive * targets + self.gamma_negative * (1 - targets)
            loss = loss * torch.pow(1 - probability, gamma)
        return -loss.mean()


def capped_positive_weights(
    *,
    sample_count: int,
    positive_counts: Sequence[int],
    exponent: float,
    cap: float,
) -> torch.Tensor:
    """Derive capped train-only positive weights without extreme rare-label gradients."""

    if sample_count < 1:
        raise ValueError("Positive-weight sample count must be positive.")
    if not 0 < exponent <= 1:
        raise ValueError("Positive-weight exponent must be in (0, 1].")
    if cap < 1:
        raise ValueError("Positive-weight cap must be at least 1.")
    values: list[float] = []
    for positive_count in positive_counts:
        if not 0 < positive_count < sample_count:
            raise ValueError(
                "Every label needs positive and negative train support for weighted BCE."
            )
        ratio = (sample_count - positive_count) / positive_count
        values.append(min(cap, ratio**exponent))
    return torch.tensor(values, dtype=torch.float32)


def build_multilabel_loss(
    name: str,
    *,
    positive_weights: torch.Tensor | None = None,
    asymmetric_gamma_negative: float = 4.0,
    asymmetric_gamma_positive: float = 1.0,
    asymmetric_clip: float = 0.05,
) -> nn.Module:
    """Construct one declared loss from its versioned configuration."""

    if name == "bce_with_logits":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        if positive_weights is None:
            raise ValueError("Weighted BCE requires one positive weight per label.")
        return nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    if name == "asymmetric":
        return AsymmetricMultilabelLoss(
            gamma_negative=asymmetric_gamma_negative,
            gamma_positive=asymmetric_gamma_positive,
            negative_probability_clip=asymmetric_clip,
        )
    raise ValueError(f"Unsupported multilabel loss: {name}")
