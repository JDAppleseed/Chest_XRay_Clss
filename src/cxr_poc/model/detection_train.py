"""Train and evaluate a 1024-pixel RetinaNet on verified NIH boxes."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from cxr_poc.data.localization_dataset import (
    ChestXrayLocalizationDataset,
    LocalizationManifestContract,
    detection_collate,
    load_localization_manifest_contract,
)
from cxr_poc.data.localization_manifest import (
    NIH_BBOX_LABELS,
    load_localization_manifest_settings,
)
from cxr_poc.model.detection import (
    DETECTOR_ARCHITECTURE,
    build_retinanet_resnet50_fpn,
    checkpoint_sidecar_path,
    sha256_file,
)
from cxr_poc.model.detection_metrics import calculate_detection_metrics


class DetectionTrainingError(RuntimeError):
    """Raised when detector training cannot satisfy its explicit contract."""


@dataclass(frozen=True)
class DetectionTrainingSettings:
    """Validated detector training settings."""

    config_path: Path
    raw_config: dict[str, Any]
    model_version: str
    images_dir: Path
    localization_manifest_path: Path
    artifacts_dir: Path
    seed: int
    image_size: int
    imagenet_pretrained_backbone: bool
    trainable_backbone_layers: int
    epochs: int
    batch_size: int
    num_workers: int
    requested_device: str
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    mixed_precision_on_cuda: bool
    early_stopping_patience: int
    evaluation_score_floor: float
    max_train_batches: int | None
    max_validation_batches: int | None


@dataclass(frozen=True)
class DetectionTrainingOutputs:
    """Key outputs from a completed detector training run."""

    run_dir: Path
    best_checkpoint: Path
    best_metrics: Path
    best_epoch: int
    best_macro_map_50_95: float
    device: str


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DetectionTrainingError(f"Configuration section '{name}' must be a mapping.")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DetectionTrainingError(f"Configuration value '{name}' must be positive.")
    return value


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DetectionTrainingError(f"Configuration value '{name}' must be nonnegative.")
    return value


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise DetectionTrainingError(f"Configuration value '{name}' must be true or false.")
    return value


def _positive_float(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DetectionTrainingError(f"Configuration value '{name}' must be numeric.")
    converted = float(value)
    if (allow_zero and converted < 0) or (not allow_zero and converted <= 0):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise DetectionTrainingError(f"Configuration value '{name}' must be {qualifier}.")
    return converted


def load_detection_training_settings(
    config_path: str | Path,
) -> DetectionTrainingSettings:
    """Load and reject unsupported detector-training settings."""

    manifest_settings = load_localization_manifest_settings(config_path)
    config = yaml.safe_load(manifest_settings.config_path.read_text(encoding="utf-8"))
    config = _mapping(config, "root")
    project = _mapping(config.get("project"), "project")
    paths = _mapping(config.get("paths"), "paths")
    detector = _mapping(config.get("detector"), "detector")
    training = _mapping(config.get("training"), "training")
    project_root = manifest_settings.config_path.parent.parent

    if project.get("educational_only") is not True:
        raise DetectionTrainingError("Detector profile must remain educational_only.")
    if detector.get("architecture") != DETECTOR_ARCHITECTURE:
        raise DetectionTrainingError(
            f"Only detector architecture '{DETECTOR_ARCHITECTURE}' is supported."
        )
    if training.get("optimizer") != "adamw":
        raise DetectionTrainingError("Only AdamW is supported for detector training.")
    if training.get("model_selection_metric") != "macro_map_50_95":
        raise DetectionTrainingError("Detector selection must use validation macro_map_50_95.")
    if training.get("horizontal_flip") is not False:
        raise DetectionTrainingError(
            "Horizontal flipping must remain disabled unless laterality is modeled."
        )

    model_version = detector.get("version")
    if not isinstance(model_version, str) or not model_version.strip():
        raise DetectionTrainingError("Configuration value 'detector.version' is required.")
    requested_device = training.get("device")
    if requested_device not in {"auto", "cpu", "mps", "cuda"}:
        raise DetectionTrainingError("Detector device must be auto, cpu, mps, or cuda.")
    score_floor = _positive_float(
        training.get("evaluation_score_floor"),
        "training.evaluation_score_floor",
        allow_zero=True,
    )
    if score_floor > 1:
        raise DetectionTrainingError("Evaluation score floor must be at most 1.")

    artifacts_value = paths.get("localization_artifacts_dir")
    if not isinstance(artifacts_value, str) or not artifacts_value.strip():
        raise DetectionTrainingError("paths.localization_artifacts_dir is required.")
    artifacts_dir = Path(artifacts_value).expanduser()
    if not artifacts_dir.is_absolute():
        artifacts_dir = project_root / artifacts_dir

    seed = project.get("seed")
    return DetectionTrainingSettings(
        config_path=manifest_settings.config_path,
        raw_config=config,
        model_version=model_version.strip(),
        images_dir=manifest_settings.images_dir,
        localization_manifest_path=(
            manifest_settings.manifests_dir
            / f"localization_manifest_v{manifest_settings.version}.csv"
        ),
        artifacts_dir=artifacts_dir.resolve(),
        seed=_positive_int(seed, "project.seed"),
        image_size=_positive_int(detector.get("image_size"), "detector.image_size"),
        imagenet_pretrained_backbone=_bool(
            detector.get("imagenet_pretrained_backbone"),
            "detector.imagenet_pretrained_backbone",
        ),
        trainable_backbone_layers=_nonnegative_int(
            detector.get("trainable_backbone_layers"),
            "detector.trainable_backbone_layers",
        ),
        epochs=_positive_int(training.get("epochs"), "training.epochs"),
        batch_size=_positive_int(training.get("batch_size"), "training.batch_size"),
        num_workers=_nonnegative_int(training.get("num_workers"), "training.num_workers"),
        requested_device=requested_device,
        learning_rate=_positive_float(training.get("learning_rate"), "training.learning_rate"),
        weight_decay=_positive_float(
            training.get("weight_decay"),
            "training.weight_decay",
            allow_zero=True,
        ),
        gradient_clip_norm=_positive_float(
            training.get("gradient_clip_norm"),
            "training.gradient_clip_norm",
        ),
        mixed_precision_on_cuda=_bool(
            training.get("mixed_precision_on_cuda"),
            "training.mixed_precision_on_cuda",
        ),
        early_stopping_patience=_positive_int(
            training.get("early_stopping_patience"),
            "training.early_stopping_patience",
        ),
        evaluation_score_floor=score_floor,
        max_train_batches=_optional_positive_int(
            training.get("max_train_batches"), "training.max_train_batches"
        ),
        max_validation_batches=_optional_positive_int(
            training.get("max_validation_batches"),
            "training.max_validation_batches",
        ),
    )


def resolve_detection_device(requested: str) -> torch.device:
    """Resolve the training device with explicit unavailability failures."""

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise DetectionTrainingError("CUDA was requested but is unavailable.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise DetectionTrainingError("MPS was requested but is unavailable.")
    return torch.device(requested)


def _set_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def _move_targets(
    targets: Sequence[dict[str, torch.Tensor]],
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    return [
        {
            key: value.to(device)
            for key, value in target.items()
            if key in {"boxes", "labels", "image_id", "area", "iscrowd"}
        }
        for target in targets
    ]


def _sum_losses(losses: dict[str, torch.Tensor]) -> torch.Tensor:
    if not losses:
        raise DetectionTrainingError("Detector returned no training losses.")
    total = sum(losses.values())
    if not torch.isfinite(total):
        raise DetectionTrainingError("Detector loss became non-finite.")
    return total


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    device: torch.device,
    *,
    scaler: torch.amp.GradScaler,
    use_mixed_precision: bool,
    gradient_clip_norm: float,
    max_batches: int | None,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for batch_index, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        moved_images = [image.to(device) for image in images]
        moved_targets = _move_targets(targets, device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_mixed_precision):
            loss = _sum_losses(model(moved_images, moved_targets))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.detach()) * len(images)
        sample_count += len(images)
    if sample_count == 0:
        raise DetectionTrainingError("Detector training epoch processed no images.")
    return loss_sum / sample_count


def _validation_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_mixed_precision: bool,
    max_batches: int | None,
) -> float:
    # RetinaNet returns losses only in training mode. Its ResNet-FPN uses frozen
    # normalization layers, so no running statistics are mutated here.
    model.train()
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            moved_images = [image.to(device) for image in images]
            moved_targets = _move_targets(targets, device)
            with _autocast(device, use_mixed_precision):
                loss = _sum_losses(model(moved_images, moved_targets))
            loss_sum += float(loss.detach()) * len(images)
            sample_count += len(images)
    if sample_count == 0:
        raise DetectionTrainingError("Detector validation processed no images.")
    return loss_sum / sample_count


def collect_detection_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """Collect CPU targets/predictions using public 1..8 metric label indices."""

    model.eval()
    targets_for_metrics: list[dict[str, torch.Tensor]] = []
    predictions_for_metrics: list[dict[str, torch.Tensor]] = []
    with torch.inference_mode():
        for batch_index, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            outputs = model([image.to(device) for image in images])
            for target, output in zip(targets, outputs, strict=True):
                targets_for_metrics.append(
                    {
                        "boxes": target["boxes"].detach().cpu(),
                        "labels": target["labels"].detach().cpu() + 1,
                    }
                )
                predictions_for_metrics.append(
                    {
                        "boxes": output["boxes"].detach().cpu(),
                        "labels": output["labels"].detach().cpu() + 1,
                        "scores": output["scores"].detach().cpu(),
                    }
                )
    if not targets_for_metrics:
        raise DetectionTrainingError("Detector evaluation collected no images.")
    return targets_for_metrics, predictions_for_metrics


def evaluate_detection_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    score_floor: float,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate one loader using AP/FROC plus class-matched IoU/IoBB."""

    targets, predictions = collect_detection_predictions(
        model,
        loader,
        device,
        max_batches=max_batches,
    )
    return calculate_detection_metrics(
        targets,
        predictions,
        score_floor=score_floor,
    )


def _loader(
    contract: LocalizationManifestContract,
    settings: DetectionTrainingSettings,
    *,
    split: str,
    shuffle: bool,
) -> DataLoader:
    dataset = ChestXrayLocalizationDataset(
        contract,
        images_dir=settings.images_dir,
        split=split,
        image_size=settings.image_size,
    )
    generator = torch.Generator().manual_seed(settings.seed)
    return DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=shuffle,
        num_workers=settings.num_workers,
        collate_fn=detection_collate,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=settings.num_workers > 0,
        pin_memory=settings.requested_device == "cuda",
    )


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    digest = sha256_file(path)
    sidecar = checkpoint_sidecar_path(path)
    sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8")


def _checkpoint_payload(
    model: nn.Module,
    settings: DetectionTrainingSettings,
    contract: LocalizationManifestContract,
    *,
    epoch: int,
    validation_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "architecture": DETECTOR_ARCHITECTURE,
        "model_version": settings.model_version,
        "label_order": list(NIH_BBOX_LABELS),
        "image_size": settings.image_size,
        "trainable_backbone_layers": settings.trainable_backbone_layers,
        "localization_manifest_sha256": contract.sha256,
        "epoch": epoch,
        "validation_macro_map_50_95": validation_metrics["macro"]["mean_ap_50_95"],
        "model_state_dict": model.state_dict(),
    }


def train_bbox_detector(
    config_path: str | Path,
    *,
    overwrite: bool = False,
) -> DetectionTrainingOutputs:
    """Train using train/validation only and select by validation macro mAP."""

    settings = load_detection_training_settings(config_path)
    _set_seeds(settings.seed)
    device = resolve_detection_device(settings.requested_device)
    contract = load_localization_manifest_contract(settings.localization_manifest_path)
    train_loader = _loader(contract, settings, split="train", shuffle=True)
    validation_loader = _loader(contract, settings, split="validation", shuffle=False)

    run_dir = settings.artifacts_dir / settings.model_version
    if run_dir.exists() and not overwrite:
        raise DetectionTrainingError(f"Refusing to overwrite detector run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(settings.raw_config, sort_keys=False),
        encoding="utf-8",
    )
    (run_dir / "labels.json").write_text(
        json.dumps(list(NIH_BBOX_LABELS), indent=2) + "\n",
        encoding="utf-8",
    )
    (run_dir / "training_manifest.json").write_text(
        json.dumps(
            {
                "localization_manifest": str(contract.manifest_path),
                "localization_manifest_sha256": contract.sha256,
                "classification_manifest_sha256": contract.metadata[
                    "classification_manifest_sha256"
                ],
                "test_split_used": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    model = build_retinanet_resnet50_fpn(
        image_size=settings.image_size,
        imagenet_pretrained_backbone=settings.imagenet_pretrained_backbone,
        trainable_backbone_layers=settings.trainable_backbone_layers,
        score_threshold=settings.evaluation_score_floor,
    ).to(device)
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    use_mixed_precision = settings.mixed_precision_on_cuda and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_mixed_precision)

    best_score = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    best_checkpoint = run_dir / "best_detector.pt"
    best_metrics_path = run_dir / "best_validation_metrics.json"
    for epoch in range(1, settings.epochs + 1):
        training_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler=scaler,
            use_mixed_precision=use_mixed_precision,
            gradient_clip_norm=settings.gradient_clip_norm,
            max_batches=settings.max_train_batches,
        )
        validation_loss = _validation_loss(
            model,
            validation_loader,
            device,
            use_mixed_precision=use_mixed_precision,
            max_batches=settings.max_validation_batches,
        )
        validation_metrics = evaluate_detection_loader(
            model,
            validation_loader,
            device,
            score_floor=settings.evaluation_score_floor,
            max_batches=settings.max_validation_batches,
        )
        score = float(validation_metrics["macro"]["mean_ap_50_95"])
        record = {
            "epoch": epoch,
            "training_loss": training_loss,
            "validation_loss": validation_loss,
            "validation_macro_map_50_95": score,
            "validation_macro_ap_50": validation_metrics["macro"]["ap_by_iou"]["0.50"],
        }
        history.append(record)
        (run_dir / "history.json").write_text(
            json.dumps(history, indent=2) + "\n",
            encoding="utf-8",
        )
        (run_dir / f"validation_metrics_epoch_{epoch:03d}.json").write_text(
            json.dumps(validation_metrics, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _save_checkpoint(
            run_dir / "last_detector.pt",
            _checkpoint_payload(
                model,
                settings,
                contract,
                epoch=epoch,
                validation_metrics=validation_metrics,
            ),
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(
                best_checkpoint,
                _checkpoint_payload(
                    model,
                    settings,
                    contract,
                    epoch=epoch,
                    validation_metrics=validation_metrics,
                ),
            )
            best_metrics_path.write_text(
                json.dumps(validation_metrics, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= settings.early_stopping_patience:
                break

    if best_epoch == 0:
        raise DetectionTrainingError("Detector training produced no selectable checkpoint.")
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_version": settings.model_version,
                "architecture": DETECTOR_ARCHITECTURE,
                "device": str(device),
                "image_size": settings.image_size,
                "best_epoch": best_epoch,
                "best_validation_macro_map_50_95": best_score,
                "localization_manifest_sha256": contract.sha256,
                "test_split_used": False,
                "clinical_validation_status": "not_clinically_validated",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return DetectionTrainingOutputs(
        run_dir=run_dir,
        best_checkpoint=best_checkpoint,
        best_metrics=best_metrics_path,
        best_epoch=best_epoch,
        best_macro_map_50_95=best_score,
        device=str(device),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for supervised detector training."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        outputs = train_bbox_detector(arguments.config, overwrite=arguments.overwrite)
    except (DetectionTrainingError, OSError, ValueError) as error:
        parser.exit(2, f"Detector training failed: {error}\n")
    print(f"Run directory: {outputs.run_dir}")
    print(f"Best checkpoint: {outputs.best_checkpoint}")
    print(f"Best validation macro mAP 50:95: {outputs.best_macro_map_50_95:.6f}")
    print(f"Best epoch: {outputs.best_epoch}; device: {outputs.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
