"""Single-device high-resolution classifier training with validation-only selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torchvision
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from cxr_poc.data.dataset import (
    ChestXrayManifestDataset,
    classification_preprocessing_contract,
    classification_preprocessing_sha256,
    load_manifest_contract,
)
from cxr_poc.data.manifest import ManifestError, load_manifest_settings
from cxr_poc.evaluation.artifacts import (
    prediction_frame_from_arrays,
    write_prediction_artifact,
)
from cxr_poc.model.losses import build_multilabel_loss, capped_positive_weights
from cxr_poc.model.metrics import calculate_multilabel_metrics
from cxr_poc.model.network import (
    SUPPORTED_ARCHITECTURES,
    build_classifier,
    build_densenet121,
    classifier_head,
)


class TrainingError(RuntimeError):
    """Raised when training cannot satisfy its configured contract."""


TRAINING_CHECKPOINT_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class TrainingSettings:
    """Validated settings for one local or full training run."""

    config_path: Path
    raw_config: dict[str, Any]
    profile: str
    seed: int
    labels: tuple[str, ...]
    images_dir: Path
    manifest_path: Path
    artifacts_dir: Path
    model_version: str
    architecture: str
    image_size: int
    imagenet_pretrained: bool
    freeze_backbone: bool
    dropout: float
    augmentation: dict[str, Any]
    epochs: int
    batch_size: int
    gradient_accumulation_steps: int
    num_workers: int
    requested_device: str
    learning_rate: float
    backbone_learning_rate: float
    weight_decay: float
    loss_name: str
    positive_weight_exponent: float
    positive_weight_cap: float
    asymmetric_gamma_negative: float
    asymmetric_gamma_positive: float
    asymmetric_clip: float
    mixed_precision_on_cuda: bool
    mixed_precision_on_mps: bool
    mixed_precision_dtype: str
    checkpoint_metric: str
    scheduler_patience: int
    scheduler_factor: float
    scheduler_min_learning_rate: float
    early_stopping_patience: int
    default_threshold: float
    resume_from_checkpoint: Path | None
    max_train_batches: int | None
    max_validation_batches: int | None


@dataclass(frozen=True)
class TrainingOutputs:
    """Completed smoke-training output paths and best validation result."""

    run_dir: Path
    best_checkpoint: Path
    validation_metrics: Path
    thresholds: Path
    best_epoch: int
    best_validation_loss: float
    checkpoint_metric: str
    best_selection_score: float
    device: str


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TrainingError(f"Configuration section '{name}' must be a mapping.")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TrainingError(f"Configuration value '{name}' must be a positive integer.")
    return value


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TrainingError(f"Configuration value '{name}' must be a nonnegative integer.")
    return value


def _optional_path(value: Any, name: str, project_root: Path) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TrainingError(f"Configuration value '{name}' must be null or a path string.")
    configured = Path(value).expanduser()
    if not configured.is_absolute():
        configured = project_root / configured
    return configured.resolve()


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TrainingError(f"Configuration value '{name}' must be true or false.")
    return value


def _bounded_float(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrainingError(f"Configuration value '{name}' must be numeric.")
    normalized = float(value)
    below = normalized < minimum if minimum_inclusive else normalized <= minimum
    above = normalized > maximum if maximum_inclusive else normalized >= maximum
    if below or above:
        left = "[" if minimum_inclusive else "("
        right = "]" if maximum_inclusive else ")"
        raise TrainingError(
            f"Configuration value '{name}' must be in {left}{minimum}, {maximum}{right}."
        )
    return normalized


def load_training_settings(config_path: str | Path) -> TrainingSettings:
    """Load and fail closed on unsupported training configuration."""

    manifest_settings = load_manifest_settings(config_path)
    with manifest_settings.config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    config = _require_mapping(config, "root")
    project = _require_mapping(config.get("project"), "project")
    paths = _require_mapping(config.get("paths"), "paths")
    model = _require_mapping(config.get("model"), "model")
    training = _require_mapping(config.get("training"), "training")
    augmentation = _require_mapping(config.get("augmentation"), "augmentation")

    architecture = model.get("architecture")
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise TrainingError(
            f"Model architecture must be one of: {', '.join(SUPPORTED_ARCHITECTURES)}."
        )
    loss_name = training.get("loss")
    if loss_name not in {"bce_with_logits", "weighted_bce", "asymmetric"}:
        raise TrainingError("Training loss must be bce_with_logits, weighted_bce, or asymmetric.")
    if training.get("optimizer") != "adamw":
        raise TrainingError("Only AdamW is supported.")
    if augmentation.get("horizontal_flip") is not False:
        raise TrainingError("Horizontal flipping must remain disabled for anatomical laterality.")
    if model.get("grayscale_to_rgb") is not True:
        raise TrainingError("Grayscale-to-three-channel conversion must remain enabled.")
    if training.get("validation_checkpointing") is not True:
        raise TrainingError("Validation checkpointing must remain enabled.")
    scale_range = augmentation.get("scale_range", [1.0, 1.0])
    if (
        not isinstance(scale_range, list)
        or len(scale_range) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in scale_range
        )
        or not 0 < float(scale_range[0]) <= float(scale_range[1])
    ):
        raise TrainingError("augmentation.scale_range must contain two positive ordered values.")
    normalized_augmentation = {
        "horizontal_flip": False,
        "rotation_degrees": _bounded_float(
            augmentation.get("rotation_degrees", 0.0),
            "augmentation.rotation_degrees",
            minimum=0,
            maximum=10,
        ),
        "translate_fraction": _bounded_float(
            augmentation.get("translate_fraction", 0.0),
            "augmentation.translate_fraction",
            minimum=0,
            maximum=0.05,
        ),
        "scale_range": [float(scale_range[0]), float(scale_range[1])],
        "brightness": _bounded_float(
            augmentation.get("brightness", 0.0),
            "augmentation.brightness",
            minimum=0,
            maximum=0.2,
        ),
        "contrast": _bounded_float(
            augmentation.get("contrast", 0.0),
            "augmentation.contrast",
            minimum=0,
            maximum=0.2,
        ),
    }

    project_root = manifest_settings.config_path.parent.parent
    configured_artifacts = Path(str(paths.get("artifacts_dir", ""))).expanduser()
    if not str(configured_artifacts):
        raise TrainingError("Configuration value 'paths.artifacts_dir' is required.")
    if not configured_artifacts.is_absolute():
        configured_artifacts = project_root / configured_artifacts

    learning_rate = training.get("learning_rate")
    backbone_learning_rate = training.get("backbone_learning_rate", learning_rate)
    weight_decay = training.get("weight_decay")
    default_threshold = training.get("default_threshold")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or learning_rate <= 0
    ):
        raise TrainingError("Configuration value 'training.learning_rate' must be positive.")
    if (
        isinstance(backbone_learning_rate, bool)
        or not isinstance(backbone_learning_rate, (int, float))
        or backbone_learning_rate <= 0
    ):
        raise TrainingError(
            "Configuration value 'training.backbone_learning_rate' must be positive."
        )
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or weight_decay < 0
    ):
        raise TrainingError("Configuration value 'training.weight_decay' must be nonnegative.")
    if (
        isinstance(default_threshold, bool)
        or not isinstance(default_threshold, (int, float))
        or not 0 < default_threshold < 1
    ):
        raise TrainingError("Configuration value 'training.default_threshold' must be in (0, 1).")

    requested_device = training.get("device")
    if requested_device not in {"auto", "cpu", "mps", "cuda"}:
        raise TrainingError(
            "Configuration value 'training.device' must be auto, cpu, mps, or cuda."
        )
    mixed_precision_dtype = training.get("mixed_precision_dtype", "float16")
    if mixed_precision_dtype not in {"float16", "bfloat16"}:
        raise TrainingError("training.mixed_precision_dtype must be float16 or bfloat16.")
    checkpoint_metric = training.get("checkpoint_metric", "validation_loss")
    if checkpoint_metric not in {"validation_loss", "macro_auprc"}:
        raise TrainingError("training.checkpoint_metric must be validation_loss or macro_auprc.")

    model_version = model.get("version")
    if not isinstance(model_version, str) or not model_version.strip():
        raise TrainingError("Configuration value 'model.version' must be a non-empty string.")
    profile = project.get("profile")
    if not isinstance(profile, str) or not profile.strip():
        raise TrainingError("Configuration value 'project.profile' must be a non-empty string.")

    manifest_path = (
        manifest_settings.manifests_dir
        / f"split_manifest_v{manifest_settings.manifest_version}.csv"
    )
    return TrainingSettings(
        config_path=manifest_settings.config_path,
        raw_config=config,
        profile=profile,
        seed=manifest_settings.seed,
        labels=manifest_settings.labels,
        images_dir=manifest_settings.images_dir,
        manifest_path=manifest_path,
        artifacts_dir=configured_artifacts.resolve(),
        model_version=model_version.strip(),
        architecture=str(architecture),
        image_size=_positive_int(model.get("image_size"), "model.image_size"),
        imagenet_pretrained=_require_bool(
            model.get("imagenet_pretrained"), "model.imagenet_pretrained"
        ),
        freeze_backbone=_require_bool(model.get("freeze_backbone"), "model.freeze_backbone"),
        dropout=_bounded_float(
            model.get("dropout", 0.0),
            "model.dropout",
            minimum=0,
            maximum=0.8,
            maximum_inclusive=False,
        ),
        augmentation=normalized_augmentation,
        epochs=_positive_int(training.get("epochs"), "training.epochs"),
        batch_size=_positive_int(training.get("batch_size"), "training.batch_size"),
        gradient_accumulation_steps=_positive_int(
            training.get("gradient_accumulation_steps", 1),
            "training.gradient_accumulation_steps",
        ),
        num_workers=_nonnegative_int(training.get("num_workers", 0), "training.num_workers"),
        requested_device=requested_device,
        learning_rate=float(learning_rate),
        backbone_learning_rate=float(backbone_learning_rate),
        weight_decay=float(weight_decay),
        loss_name=str(loss_name),
        positive_weight_exponent=_bounded_float(
            training.get("positive_weight_exponent", 0.5),
            "training.positive_weight_exponent",
            minimum=0,
            maximum=1,
            minimum_inclusive=False,
        ),
        positive_weight_cap=_bounded_float(
            training.get("positive_weight_cap", 20.0),
            "training.positive_weight_cap",
            minimum=1,
            maximum=100,
        ),
        asymmetric_gamma_negative=_bounded_float(
            training.get("asymmetric_gamma_negative", 4.0),
            "training.asymmetric_gamma_negative",
            minimum=0,
            maximum=10,
        ),
        asymmetric_gamma_positive=_bounded_float(
            training.get("asymmetric_gamma_positive", 1.0),
            "training.asymmetric_gamma_positive",
            minimum=0,
            maximum=10,
        ),
        asymmetric_clip=_bounded_float(
            training.get("asymmetric_clip", 0.05),
            "training.asymmetric_clip",
            minimum=0,
            maximum=1,
            maximum_inclusive=False,
        ),
        mixed_precision_on_cuda=_require_bool(
            training.get("mixed_precision_on_cuda"), "training.mixed_precision_on_cuda"
        ),
        mixed_precision_on_mps=_require_bool(
            training.get("mixed_precision_on_mps", False),
            "training.mixed_precision_on_mps",
        ),
        mixed_precision_dtype=str(mixed_precision_dtype),
        checkpoint_metric=str(checkpoint_metric),
        scheduler_patience=_nonnegative_int(
            training.get("scheduler_patience", 1),
            "training.scheduler_patience",
        ),
        scheduler_factor=_bounded_float(
            training.get("scheduler_factor", 0.5),
            "training.scheduler_factor",
            minimum=0,
            maximum=1,
            minimum_inclusive=False,
            maximum_inclusive=False,
        ),
        scheduler_min_learning_rate=_bounded_float(
            training.get("scheduler_min_learning_rate", 1e-7),
            "training.scheduler_min_learning_rate",
            minimum=0,
            maximum=1,
            minimum_inclusive=False,
        ),
        early_stopping_patience=_positive_int(
            training.get("early_stopping_patience"), "training.early_stopping_patience"
        ),
        default_threshold=float(default_threshold),
        resume_from_checkpoint=_optional_path(
            training.get("resume_from_checkpoint"),
            "training.resume_from_checkpoint",
            project_root,
        ),
        max_train_batches=_optional_positive_int(
            training.get("max_train_batches"), "training.max_train_batches"
        ),
        max_validation_batches=_optional_positive_int(
            training.get("max_validation_batches"), "training.max_validation_batches"
        ),
    )


def set_deterministic_seeds(seed: int) -> None:
    """Seed supported random-number generators and deterministic CUDA behavior."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve auto/cpu/mps/cuda with explicit availability errors."""

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise TrainingError("CUDA was requested but is unavailable.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise TrainingError("MPS was requested but is unavailable.")
    return torch.device(requested)


def _autocast_context(
    device: torch.device,
    enabled: bool,
    dtype: torch.dtype = torch.float16,
):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _optimizer_step(
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    *,
    use_gradient_scaler: bool,
) -> None:
    if use_gradient_scaler:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    device: torch.device,
    *,
    use_mixed_precision: bool,
    mixed_precision_dtype: torch.dtype = torch.float16,
    gradient_accumulation_steps: int = 1,
    use_gradient_scaler: bool | None = None,
    scaler: torch.amp.GradScaler,
    max_batches: int | None,
) -> float:
    if gradient_accumulation_steps < 1:
        raise TrainingError("Gradient accumulation steps must be positive.")
    if use_gradient_scaler is None:
        use_gradient_scaler = use_mixed_precision
    model.train()
    total_loss = 0.0
    sample_count = 0
    available_batches = len(loader)
    planned_batches = min(available_batches, max_batches or available_batches)
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = batch["image"].to(device)
        targets = batch["target"].to(device)
        group_start = (batch_index // gradient_accumulation_steps) * gradient_accumulation_steps
        group_size = min(
            gradient_accumulation_steps,
            planned_batches - group_start,
        )
        with _autocast_context(device, use_mixed_precision, mixed_precision_dtype):
            logits = model(images)
            loss = criterion(logits, targets)
            backward_loss = loss / group_size
        if use_gradient_scaler:
            scaler.scale(backward_loss).backward()
        else:
            backward_loss.backward()
        if (batch_index + 1) % gradient_accumulation_steps == 0 or (
            batch_index + 1 == planned_batches
        ):
            _optimizer_step(
                optimizer,
                scaler,
                use_gradient_scaler=use_gradient_scaler,
            )
        batch_size = len(images)
        total_loss += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size
    if not sample_count:
        raise TrainingError("No training samples were processed.")
    return total_loss / sample_count


def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    use_mixed_precision: bool = False,
    mixed_precision_dtype: torch.dtype = torch.float16,
    max_batches: int | None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    sample_count = 0
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    patient_ids: list[str] = []
    image_filenames: list[str] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = batch["image"].to(device)
            batch_targets = batch["target"].to(device)
            with _autocast_context(device, use_mixed_precision, mixed_precision_dtype):
                logits = model(images)
                loss = criterion(logits, batch_targets)
            batch_size = len(images)
            total_loss += float(loss.detach().cpu()) * batch_size
            sample_count += batch_size
            targets.append(batch_targets.detach().cpu().numpy())
            probabilities.append(
                torch.sigmoid(logits).detach().to(dtype=torch.float32).cpu().numpy()
            )
            patient_ids.extend(str(value) for value in batch["patient_id"])
            image_filenames.extend(str(value) for value in batch["image_filename"])
    if not sample_count:
        raise TrainingError("No validation samples were processed.")
    return (
        total_loss / sample_count,
        np.concatenate(targets),
        np.concatenate(probabilities),
        np.asarray(patient_ids, dtype=str),
        np.asarray(image_filenames, dtype=str),
    )


def _json_write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_contract_sha256(settings: TrainingSettings) -> str:
    contract = {
        "architecture": settings.architecture,
        "asymmetric_clip": settings.asymmetric_clip,
        "asymmetric_gamma_negative": settings.asymmetric_gamma_negative,
        "asymmetric_gamma_positive": settings.asymmetric_gamma_positive,
        "augmentation": settings.augmentation,
        "backbone_learning_rate": settings.backbone_learning_rate,
        "batch_size": settings.batch_size,
        "checkpoint_metric": settings.checkpoint_metric,
        "default_threshold": settings.default_threshold,
        "dropout": settings.dropout,
        "early_stopping_patience": settings.early_stopping_patience,
        "epochs": settings.epochs,
        "freeze_backbone": settings.freeze_backbone,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "image_size": settings.image_size,
        "imagenet_pretrained": settings.imagenet_pretrained,
        "labels": settings.labels,
        "learning_rate": settings.learning_rate,
        "loss_name": settings.loss_name,
        "max_train_batches": settings.max_train_batches,
        "max_validation_batches": settings.max_validation_batches,
        "mixed_precision_on_cuda": settings.mixed_precision_on_cuda,
        "mixed_precision_on_mps": settings.mixed_precision_on_mps,
        "mixed_precision_dtype": settings.mixed_precision_dtype,
        "model_version": settings.model_version,
        "positive_weight_cap": settings.positive_weight_cap,
        "positive_weight_exponent": settings.positive_weight_exponent,
        "scheduler_factor": settings.scheduler_factor,
        "scheduler_min_learning_rate": settings.scheduler_min_learning_rate,
        "scheduler_patience": settings.scheduler_patience,
        "seed": settings.seed,
        "weight_decay": settings.weight_decay,
    }
    payload = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def _build_training_classifier(settings: TrainingSettings) -> nn.Module:
    """Build the configured model while preserving legacy DenseNet test hooks."""

    if settings.architecture == "densenet121" and settings.dropout == 0:
        return build_densenet121(
            len(settings.labels),
            imagenet_pretrained=settings.imagenet_pretrained,
            freeze_backbone=settings.freeze_backbone,
        )
    return build_classifier(
        settings.architecture,
        len(settings.labels),
        imagenet_pretrained=settings.imagenet_pretrained,
        freeze_backbone=settings.freeze_backbone,
        dropout=settings.dropout,
    )


def _optimizer_parameter_groups(
    model: nn.Module,
    settings: TrainingSettings,
) -> list[dict[str, Any]]:
    """Use a lower learning rate for pretrained features than for the prediction head."""

    try:
        head_parameters = [
            parameter
            for parameter in classifier_head(model, settings.architecture).parameters()
            if parameter.requires_grad
        ]
        head_parameter_ids = {id(parameter) for parameter in head_parameters}
        backbone_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in head_parameter_ids
        ]
    except (AttributeError, ValueError):
        # Supports small injected networks used by smoke tests and downstream integrations.
        return [
            {
                "params": [
                    parameter for parameter in model.parameters() if parameter.requires_grad
                ],
                "lr": settings.learning_rate,
                "name": "model",
            }
        ]

    groups: list[dict[str, Any]] = []
    if backbone_parameters:
        groups.append(
            {
                "params": backbone_parameters,
                "lr": settings.backbone_learning_rate,
                "name": "backbone",
            }
        )
    if head_parameters:
        groups.append(
            {
                "params": head_parameters,
                "lr": settings.learning_rate,
                "name": "head",
            }
        )
    if not groups:
        raise TrainingError("The configured model has no trainable parameters.")
    return groups


def _train_positive_counts(
    contract_frame: pd.DataFrame,
    labels: Sequence[str],
) -> list[int]:
    train_frame = contract_frame[contract_frame["split"] == "train"]
    return [int(train_frame[f"target_{label}"].sum()) for label in labels]


def _build_configured_loss(
    settings: TrainingSettings,
    contract_frame: pd.DataFrame,
    device: torch.device,
) -> nn.Module:
    """Build the exact configured optimization loss from train-only statistics."""

    positive_weights = None
    if settings.loss_name == "weighted_bce":
        positive_weights = capped_positive_weights(
            sample_count=int((contract_frame["split"] == "train").sum()),
            positive_counts=_train_positive_counts(contract_frame, settings.labels),
            exponent=settings.positive_weight_exponent,
            cap=settings.positive_weight_cap,
        ).to(device)
    return build_multilabel_loss(
        settings.loss_name,
        positive_weights=positive_weights,
        asymmetric_gamma_negative=settings.asymmetric_gamma_negative,
        asymmetric_gamma_positive=settings.asymmetric_gamma_positive,
        asymmetric_clip=settings.asymmetric_clip,
    )


def _device_memory_metrics(device: torch.device) -> dict[str, float]:
    """Return available accelerator-memory telemetry in MiB."""

    divisor = 1024**2
    if device.type == "mps":
        return {
            "mps_current_allocated_mib": float(torch.mps.current_allocated_memory() / divisor),
            "mps_driver_allocated_mib": float(torch.mps.driver_allocated_memory() / divisor),
            "mps_recommended_max_mib": float(torch.mps.recommended_max_memory() / divisor),
        }
    if device.type == "cuda":
        return {
            "cuda_allocated_mib": float(torch.cuda.memory_allocated(device) / divisor),
            "cuda_reserved_mib": float(torch.cuda.memory_reserved(device) / divisor),
            "cuda_peak_allocated_mib": float(torch.cuda.max_memory_allocated(device) / divisor),
        }
    return {}


def _synchronize_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _environment_text(device: torch.device) -> str:
    lines = [
        f"python={sys.version.split()[0]}",
        f"platform={platform.platform()}",
        f"torch={torch.__version__}",
        f"torchvision={torchvision.__version__}",
        f"device={device.type}",
        f"cuda_available={torch.cuda.is_available()}",
        f"mps_available={torch.backends.mps.is_available()}",
        f"container_image={os.environ.get('CXR_CONTAINER_IMAGE', 'not_recorded')}",
    ]
    if device.type == "cuda":
        lines.append(f"cuda_device={torch.cuda.get_device_name(device)}")
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=False,
        capture_output=True,
        text=True,
    )
    lines.extend(["", "[pip_freeze]", freeze.stdout.strip() or "unavailable"])
    return "\n".join(lines) + "\n"


def train_from_config(
    config_path: str | Path,
    *,
    run_name: str | None = None,
    device_override: str | None = None,
    resume_from_checkpoint: str | Path | None = None,
) -> TrainingOutputs:
    """Run training and validation without loading or evaluating the test split."""

    settings = load_training_settings(config_path)
    requested_device = device_override or settings.requested_device
    device = resolve_device(requested_device)
    set_deterministic_seeds(settings.seed)

    configured_resume = settings.resume_from_checkpoint
    cli_resume = (
        Path(resume_from_checkpoint).expanduser().resolve()
        if resume_from_checkpoint is not None
        else None
    )
    if configured_resume is not None and cli_resume is not None and configured_resume != cli_resume:
        raise TrainingError(
            "CLI and configuration specify different resume checkpoints; provide only one."
        )
    resume_path = cli_resume or configured_resume
    if resume_path is not None:
        if not resume_path.is_file():
            raise TrainingError(f"Resume checkpoint does not exist: {resume_path}")
        inferred_run_name = resume_path.parent.name
        if run_name is not None and run_name != inferred_run_name:
            raise TrainingError(
                "A resumed run must continue in the checkpoint's existing run directory."
            )
        run_name = inferred_run_name
    elif run_name is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_name = f"{settings.profile}-{timestamp}"

    assert run_name is not None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise TrainingError(
            "Run name may contain only letters, digits, dots, dashes, and underscores."
        )
    run_dir = settings.artifacts_dir / run_name
    if resume_path is not None and run_dir.resolve() != resume_path.parent.resolve():
        raise TrainingError("Resume checkpoint is not under the configured artifacts directory.")
    if resume_path is None and run_dir.exists():
        raise TrainingError(f"Run directory already exists; choose a new run name: {run_dir}")
    if resume_path is None:
        run_dir.mkdir(parents=True)

    contract = load_manifest_contract(settings.manifest_path, settings.labels)
    train_dataset = ChestXrayManifestDataset(
        contract,
        images_dir=settings.images_dir,
        split="train",
        labels=settings.labels,
        image_size=settings.image_size,
        training=True,
        augmentation=settings.augmentation,
    )
    validation_dataset = ChestXrayManifestDataset(
        contract,
        images_dir=settings.images_dir,
        split="validation",
        labels=settings.labels,
        image_size=settings.image_size,
    )
    loader_generator = torch.Generator().manual_seed(settings.seed)
    loader_options = {
        "batch_size": settings.batch_size,
        "num_workers": settings.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=loader_generator,
        **loader_options,
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)

    model = _build_training_classifier(settings).to(device)
    criterion = _build_configured_loss(settings, contract.frame, device)
    optimizer = AdamW(
        _optimizer_parameter_groups(model, settings),
        weight_decay=settings.weight_decay,
    )
    use_mixed_precision = (
        settings.mixed_precision_on_cuda
        if device.type == "cuda"
        else settings.mixed_precision_on_mps
        if device.type == "mps"
        else False
    )
    mixed_precision_dtype = (
        torch.float16 if settings.mixed_precision_dtype == "float16" else torch.bfloat16
    )
    use_gradient_scaler = use_mixed_precision and mixed_precision_dtype == torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=use_gradient_scaler)
    scheduler_mode = "min" if settings.checkpoint_metric == "validation_loss" else "max"
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode=scheduler_mode,
        factor=settings.scheduler_factor,
        patience=settings.scheduler_patience,
        min_lr=settings.scheduler_min_learning_rate,
    )
    training_contract_sha256 = _training_contract_sha256(settings)
    config_sha256 = _sha256_path(settings.config_path)
    preprocessing_contract = classification_preprocessing_contract(settings.image_size)
    preprocessing_contract_sha256 = classification_preprocessing_sha256(settings.image_size)

    best_checkpoint_path = run_dir / "best_model.pt"
    validation_metrics_path = run_dir / "validation_metrics.json"
    thresholds_path = run_dir / "thresholds.json"
    history_path = run_dir / "history.csv"
    start_epoch = 1
    history: list[dict[str, Any]] = []
    best_validation_loss = float("inf")
    best_selection_score = (
        float("inf") if settings.checkpoint_metric == "validation_loss" else float("-inf")
    )
    best_epoch = 0
    epochs_without_improvement = 0

    if resume_path is None:
        shutil.copy2(settings.config_path, run_dir / "config.yaml")
        if _sha256_path(run_dir / "config.yaml") != config_sha256:
            raise TrainingError("Frozen run config.yaml differs from the loaded configuration.")
        _json_write(run_dir / "labels.json", list(settings.labels))
        (run_dir / "environment.txt").write_text(_environment_text(device), encoding="utf-8")
        _json_write(
            run_dir / "training_manifest.json",
            {
                "manifest_csv": str(contract.manifest_path),
                "manifest_sha256": contract.sha256,
                "source_metadata_sha256": contract.metadata.get("source_metadata_sha256"),
                "data_settings_sha256": contract.metadata.get("data_settings_sha256"),
                "config_sha256": config_sha256,
                "training_contract_sha256": training_contract_sha256,
                "preprocessing_contract": preprocessing_contract,
                "preprocessing_contract_sha256": preprocessing_contract_sha256,
                "label_order": list(settings.labels),
                "split_summary": contract.metadata.get("split_summary"),
                "test_split_evaluated": False,
            },
        )
    else:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        expected_values = {
            "checkpoint_schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
            "model_version": settings.model_version,
            "architecture": settings.architecture,
            "labels": list(settings.labels),
            "manifest_sha256": contract.sha256,
            "training_contract_sha256": training_contract_sha256,
            "config_sha256": config_sha256,
            "preprocessing_contract_sha256": preprocessing_contract_sha256,
        }
        mismatches = [
            key for key, expected in expected_values.items() if checkpoint.get(key) != expected
        ]
        if mismatches:
            raise TrainingError(
                f"Resume checkpoint is incompatible with the current run contract: {mismatches}"
            )
        for required_path in (
            best_checkpoint_path,
            validation_metrics_path,
            thresholds_path,
            history_path,
            run_dir / "training_manifest.json",
        ):
            if not required_path.is_file():
                raise TrainingError(f"Resumed run is missing required artifact: {required_path}")
        if _sha256_path(run_dir / "config.yaml") != config_sha256:
            raise TrainingError("Resume configuration differs from the run's frozen config.yaml.")

        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if isinstance(value, torch.Tensor):
                    optimizer_state[key] = value.to(device)
        scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
        scheduler.load_state_dict(checkpoint.get("scheduler_state_dict", {}))
        torch.set_rng_state(checkpoint["torch_rng_state"])
        loader_generator.set_state(checkpoint["loader_generator_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])

        start_epoch = int(checkpoint["epoch"]) + 1
        best_validation_loss = float(checkpoint["best_validation_loss"])
        best_selection_score = float(checkpoint.get("best_selection_score", best_validation_loss))
        best_epoch = int(checkpoint["best_epoch"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        history = pd.read_csv(history_path).to_dict(orient="records")
        if not history or int(history[-1]["epoch"]) != start_epoch - 1:
            raise TrainingError("Resume checkpoint epoch does not match training history.")
        if start_epoch > settings.epochs:
            raise TrainingError("Resume checkpoint already completed all configured epochs.")
        if epochs_without_improvement >= settings.early_stopping_patience:
            raise TrainingError("Resume checkpoint had already reached early stopping.")
        resume_environment = run_dir / f"environment-resume-epoch-{start_epoch}.txt"
        resume_environment.write_text(_environment_text(device), encoding="utf-8")

    writer = SummaryWriter(log_dir=run_dir / "tensorboard", purge_step=start_epoch)

    print(
        f"Starting {settings.model_version} on {device.type}: "
        f"{len(train_dataset)} train / {len(validation_dataset)} validation images; "
        f"epoch {start_epoch}/{settings.epochs}"
    )
    try:
        for epoch in range(start_epoch, settings.epochs + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            epoch_start = time.perf_counter()
            train_loss = _train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                use_mixed_precision=use_mixed_precision,
                mixed_precision_dtype=mixed_precision_dtype,
                gradient_accumulation_steps=settings.gradient_accumulation_steps,
                use_gradient_scaler=use_gradient_scaler,
                scaler=scaler,
                max_batches=settings.max_train_batches,
            )
            (
                validation_loss,
                targets,
                probabilities,
                _patient_ids,
                _image_filenames,
            ) = _validate(
                model,
                validation_loader,
                criterion,
                device,
                use_mixed_precision=use_mixed_precision,
                mixed_precision_dtype=mixed_precision_dtype,
                max_batches=settings.max_validation_batches,
            )
            metrics, thresholds = calculate_multilabel_metrics(
                targets,
                probabilities,
                settings.labels,
                default_threshold=settings.default_threshold,
            )
            validation_comparison_loss = metrics["macro"]["log_loss"]
            if validation_comparison_loss is None:
                raise TrainingError("Validation comparison loss is unexpectedly undefined.")
            macro_auprc = metrics["macro"]["auprc"]
            if settings.checkpoint_metric == "macro_auprc":
                if macro_auprc is None:
                    raise TrainingError(
                        "Macro AUPRC is undefined on validation; every run selected by "
                        "macro AUPRC needs validation support for at least one positive label."
                    )
                selection_score = float(macro_auprc)
                improved = selection_score > best_selection_score
            else:
                selection_score = validation_loss
                improved = selection_score < best_selection_score
            scheduler.step(selection_score)
            _synchronize_device(device)
            duration_seconds = time.perf_counter() - epoch_start
            epoch_record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_loss_name": settings.loss_name,
                "validation_comparison_loss": validation_comparison_loss,
                "validation_comparison_loss_name": "mean_binary_cross_entropy",
                "validation_macro_auprc": macro_auprc,
                "selection_metric": settings.checkpoint_metric,
                "selection_score": selection_score,
                "duration_seconds": duration_seconds,
                **{
                    f"learning_rate_{group.get('name', index)}": group["lr"]
                    for index, group in enumerate(optimizer.param_groups)
                },
                **_device_memory_metrics(device),
            }
            history.append(epoch_record)
            pd.DataFrame(history).to_csv(history_path, index=False, lineterminator="\n")
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar(f"loss/validation_{settings.loss_name}", validation_loss, epoch)
            writer.add_scalar(
                "loss/validation_mean_binary_cross_entropy",
                validation_comparison_loss,
                epoch,
            )
            for metric_name, metric_value in metrics["macro"].items():
                if metric_value is not None:
                    writer.add_scalar(f"validation_macro/{metric_name}", metric_value, epoch)

            if improved:
                best_selection_score = selection_score
                best_validation_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                checkpoint = {
                    "checkpoint_schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
                    "epoch": epoch,
                    "model_version": settings.model_version,
                    "architecture": settings.architecture,
                    "dropout": settings.dropout,
                    "model_state_dict": _cpu_state_dict(model),
                    "labels": list(settings.labels),
                    "thresholds": thresholds,
                    "manifest_sha256": contract.sha256,
                    "training_contract_sha256": training_contract_sha256,
                    "config_sha256": config_sha256,
                    "preprocessing_contract_sha256": preprocessing_contract_sha256,
                    "validation_loss": validation_loss,
                    "validation_loss_name": settings.loss_name,
                    "validation_comparison_loss": validation_comparison_loss,
                    "validation_comparison_loss_name": "mean_binary_cross_entropy",
                    "checkpoint_metric": settings.checkpoint_metric,
                    "selection_score": selection_score,
                }
                torch.save(checkpoint, best_checkpoint_path)
                _json_write(thresholds_path, thresholds)
                _json_write(
                    validation_metrics_path,
                    {
                        "split": "validation",
                        "epoch": epoch,
                        "image_count": len(targets),
                        "loss": validation_comparison_loss,
                        "loss_name": "mean_binary_cross_entropy",
                        "optimization_loss": validation_loss,
                        "optimization_loss_name": settings.loss_name,
                        "manifest_sha256": contract.sha256,
                        "training_contract_sha256": training_contract_sha256,
                        "preprocessing_contract_sha256": preprocessing_contract_sha256,
                        "checkpoint_metric": settings.checkpoint_metric,
                        "selection_score": selection_score,
                        **metrics,
                    },
                )
            else:
                epochs_without_improvement += 1

            torch.save(
                {
                    "checkpoint_schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
                    "epoch": epoch,
                    "model_version": settings.model_version,
                    "architecture": settings.architecture,
                    "dropout": settings.dropout,
                    "model_state_dict": _cpu_state_dict(model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "labels": list(settings.labels),
                    "manifest_sha256": contract.sha256,
                    "training_contract_sha256": training_contract_sha256,
                    "config_sha256": config_sha256,
                    "preprocessing_contract_sha256": preprocessing_contract_sha256,
                    "validation_loss": validation_loss,
                    "validation_loss_name": settings.loss_name,
                    "validation_comparison_loss": validation_comparison_loss,
                    "validation_comparison_loss_name": "mean_binary_cross_entropy",
                    "checkpoint_metric": settings.checkpoint_metric,
                    "selection_score": selection_score,
                    "best_selection_score": best_selection_score,
                    "best_validation_loss": best_validation_loss,
                    "best_epoch": best_epoch,
                    "epochs_without_improvement": epochs_without_improvement,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state_all": (
                        torch.cuda.get_rng_state_all() if device.type == "cuda" else []
                    ),
                    "loader_generator_state": loader_generator.get_state(),
                },
                run_dir / "last_checkpoint.pt",
            )
            print(
                f"Epoch {epoch}/{settings.epochs}: train_loss={train_loss:.6f} "
                f"validation_loss={validation_loss:.6f} "
                f"{settings.checkpoint_metric}={selection_score:.6f} "
                f"duration={duration_seconds:.1f}s"
            )
            if epochs_without_improvement >= settings.early_stopping_patience:
                print(f"Early stopping after {epoch} epochs.")
                break
    finally:
        writer.close()

    if not best_checkpoint_path.is_file():
        raise TrainingError("Training completed without a validation checkpoint.")
    best_checkpoint = torch.load(best_checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
    model.to(device)
    (
        _artifact_validation_loss,
        artifact_targets,
        artifact_probabilities,
        artifact_patient_ids,
        artifact_image_filenames,
    ) = _validate(
        model,
        validation_loader,
        criterion,
        device,
        use_mixed_precision=use_mixed_precision,
        mixed_precision_dtype=mixed_precision_dtype,
        max_batches=settings.max_validation_batches,
    )
    prediction_frame = prediction_frame_from_arrays(
        image_filenames=artifact_image_filenames,
        patient_ids=artifact_patient_ids,
        split="validation",
        targets=artifact_targets,
        probabilities=artifact_probabilities,
        labels=settings.labels,
    )
    prediction_artifact = write_prediction_artifact(
        prediction_frame,
        run_dir / "validation_predictions",
        labels=settings.labels,
        model_version=settings.model_version,
        architecture=settings.architecture,
        split="validation",
        source_manifest_sha256=contract.sha256,
        model_artifact_sha256=_sha256_path(best_checkpoint_path),
    )
    _json_write(
        run_dir / "run_summary.json",
        {
            "educational_only": True,
            "clinical_use": False,
            "model_version": settings.model_version,
            "architecture": settings.architecture,
            "image_size": settings.image_size,
            "device": device.type,
            "seed": settings.seed,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "checkpoint_metric": settings.checkpoint_metric,
            "best_selection_score": best_selection_score,
            "loss": settings.loss_name,
            "effective_batch_size": (settings.batch_size * settings.gradient_accumulation_steps),
            "manifest_sha256": contract.sha256,
            "config_sha256": config_sha256,
            "training_contract_sha256": training_contract_sha256,
            "preprocessing_contract_sha256": preprocessing_contract_sha256,
            "test_split_evaluated": False,
            "mixed_precision_enabled": use_mixed_precision,
            "mixed_precision_dtype": (
                settings.mixed_precision_dtype if use_mixed_precision else None
            ),
            "validation_prediction_artifact": str(prediction_artifact.directory),
            "completed_epochs": int(history[-1]["epoch"]),
            "resumed_from_checkpoint": str(resume_path) if resume_path else None,
            **_device_memory_metrics(device),
        },
    )
    return TrainingOutputs(
        run_dir=run_dir,
        best_checkpoint=best_checkpoint_path,
        validation_metrics=validation_metrics_path,
        thresholds=thresholds_path,
        best_epoch=best_epoch,
        best_validation_loss=best_validation_loss,
        checkpoint_metric=settings.checkpoint_metric,
        best_selection_score=best_selection_score,
        device=device.type,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--resume-from-checkpoint", type=Path)
    arguments = parser.parse_args(argv)
    try:
        outputs = train_from_config(
            arguments.config,
            run_name=arguments.run_name,
            device_override=arguments.device,
            resume_from_checkpoint=arguments.resume_from_checkpoint,
        )
    except (ManifestError, TrainingError, OSError, ValueError) as error:
        parser.exit(2, f"Training failed: {error}\n")

    print(f"Run directory: {outputs.run_dir}")
    print(f"Best checkpoint: {outputs.best_checkpoint}")
    print(f"Best epoch: {outputs.best_epoch}")
    print(f"Best validation loss: {outputs.best_validation_loss:.6f}")
    print("Test split evaluated: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
