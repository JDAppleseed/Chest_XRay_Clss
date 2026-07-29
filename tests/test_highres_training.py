from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from cxr_poc.data.dataset import (
    build_image_transform,
    classification_preprocessing_contract,
    classification_preprocessing_sha256,
)
from cxr_poc.model.losses import (
    AsymmetricMultilabelLoss,
    capped_positive_weights,
)
from cxr_poc.model.network import SUPPORTED_ARCHITECTURES, build_classifier
from cxr_poc.model.train import _train_epoch, _validate, load_training_settings

ROOT = Path(__file__).resolve().parents[1]


def test_highres_profiles_preserve_1024_and_effective_batch_contract() -> None:
    local = load_training_settings(ROOT / "configs" / "highres_local.yaml")
    runpod = load_training_settings(ROOT / "configs" / "highres_runpod.yaml")

    for settings in (local, runpod):
        assert settings.image_size == 1024
        assert settings.loss_name == "asymmetric"
        assert settings.checkpoint_metric == "macro_auprc"
        assert settings.batch_size * settings.gradient_accumulation_steps == 32
        assert settings.augmentation["horizontal_flip"] is False
    assert local.requested_device == "mps"
    assert local.mixed_precision_dtype == "bfloat16"
    assert runpod.requested_device == "cuda"
    assert runpod.mixed_precision_dtype == "float16"


def test_transform_outputs_true_1024_tensor_without_pre_pooling() -> None:
    transform = build_image_transform(1024)
    image = transform(Image.new("L", (512, 384), color=127))

    assert image.shape == (3, 1024, 1024)
    assert image.dtype == torch.float32


def test_preprocessing_contract_content_addresses_the_true_input_resolution() -> None:
    contract = classification_preprocessing_contract(1024)

    assert contract["resize"] == {
        "height": 1024,
        "width": 1024,
        "interpolation": "bilinear",
        "antialias": True,
    }
    assert contract["output_channels"] == 3
    assert classification_preprocessing_sha256(1024) == classification_preprocessing_sha256(1024)
    assert classification_preprocessing_sha256(1024) != classification_preprocessing_sha256(224)


@pytest.mark.parametrize("architecture", SUPPORTED_ARCHITECTURES)
def test_supported_backbones_emit_independent_logits(architecture: str) -> None:
    model = build_classifier(
        architecture,
        14,
        imagenet_pretrained=False,
        dropout=0.2,
    )
    model.eval()

    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, 64, 64))

    assert logits.shape == (1, 14)


def test_capped_sqrt_positive_weights_limit_rare_label_gradients() -> None:
    weights = capped_positive_weights(
        sample_count=1000,
        positive_counts=[500, 10, 1],
        exponent=0.5,
        cap=20,
    )

    assert weights.tolist() == pytest.approx([1.0, 99**0.5, 20.0])


def test_asymmetric_loss_is_finite_and_backpropagates() -> None:
    logits = torch.tensor([[2.0, -2.0], [-0.5, 0.5]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    loss = AsymmetricMultilabelLoss()(logits, targets)

    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_gradient_accumulation_matches_one_effective_batch() -> None:
    samples = [
        {
            "image": torch.tensor([1.0, 0.0]),
            "target": torch.tensor([1.0]),
        },
        {
            "image": torch.tensor([0.0, 1.0]),
            "target": torch.tensor([0.0]),
        },
    ]
    micro_loader = DataLoader(samples, batch_size=1, shuffle=False)
    effective_loader = DataLoader(samples, batch_size=2, shuffle=False)
    initial = nn.Linear(2, 1, bias=False)
    accumulated = deepcopy(initial)
    effective = deepcopy(initial)
    accumulated_optimizer = AdamW(accumulated.parameters(), lr=0.01, weight_decay=0)
    effective_optimizer = AdamW(effective.parameters(), lr=0.01, weight_decay=0)
    criterion = nn.BCEWithLogitsLoss()

    _train_epoch(
        accumulated,
        micro_loader,
        criterion,
        accumulated_optimizer,
        torch.device("cpu"),
        use_mixed_precision=False,
        gradient_accumulation_steps=2,
        scaler=torch.amp.GradScaler("cpu", enabled=False),
        max_batches=None,
    )
    _train_epoch(
        effective,
        effective_loader,
        criterion,
        effective_optimizer,
        torch.device("cpu"),
        use_mixed_precision=False,
        gradient_accumulation_steps=1,
        scaler=torch.amp.GradScaler("cpu", enabled=False),
        max_batches=None,
    )

    assert torch.allclose(accumulated.weight, effective.weight, atol=1e-7)


def test_validation_converts_bfloat16_probabilities_to_numpy_float32() -> None:
    class BFloat16Model(nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return torch.zeros((len(images), 1), dtype=torch.bfloat16)

    samples = [
        {
            "image": torch.zeros(3, 8, 8),
            "target": torch.tensor([1.0]),
            "patient_id": "1",
            "image_filename": "example.png",
        }
    ]
    _, _, probabilities, _, _ = _validate(
        BFloat16Model(),
        DataLoader(samples, batch_size=1),
        nn.BCEWithLogitsLoss(),
        torch.device("cpu"),
        max_batches=None,
    )

    assert probabilities.dtype.name == "float32"
    assert probabilities.tolist() == [[0.5]]
