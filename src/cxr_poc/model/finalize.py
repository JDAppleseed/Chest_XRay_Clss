"""One-time reserved-test evaluation and reproducible inference-bundle creation."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from cxr_poc.data.dataset import (
    ChestXrayManifestDataset,
    classification_preprocessing_contract,
    classification_preprocessing_sha256,
    load_manifest_contract,
)
from cxr_poc.evaluation.artifacts import (
    prediction_frame_from_arrays,
    write_prediction_artifact,
)
from cxr_poc.model.metrics import calculate_multilabel_metrics_at_thresholds
from cxr_poc.model.network import build_classifier, build_densenet121
from cxr_poc.model.train import (
    TRAINING_CHECKPOINT_SCHEMA_VERSION,
    TrainingSettings,
    _build_configured_loss,
    _training_contract_sha256,
    load_training_settings,
    resolve_device,
)

BUNDLE_REQUIRED_FILES = (
    "model.pt",
    "config.yaml",
    "labels.json",
    "thresholds.json",
    "validation_metrics.json",
    "test_metrics.json",
    "environment.txt",
    "training_manifest.json",
)
BUNDLE_TEST_PREDICTION_FILES = (
    "test_predictions/prediction_manifest.json",
    "test_predictions/prediction_manifest.sha256",
    "test_predictions/predictions.csv",
    "test_predictions/predictions.sha256",
)


class FinalizationError(RuntimeError):
    """Raised when final test evaluation or bundle verification cannot proceed."""


@dataclass(frozen=True)
class FinalizationOutputs:
    """Final test metrics and verified model-bundle locations."""

    test_metrics_path: Path
    bundle_dir: Path
    bundle_manifest_path: Path
    bundle_manifest_sha256: str
    test_predictions_dir: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _evaluate_test(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    sample_count = 0
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    patient_ids: list[str] = []
    image_filenames: list[str] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            batch_targets = batch["target"].to(device)
            logits = model(images)
            batch_size = len(images)
            total_loss += float(criterion(logits, batch_targets).detach().cpu()) * batch_size
            sample_count += batch_size
            targets.append(batch_targets.detach().cpu().numpy())
            probabilities.append(
                torch.sigmoid(logits).detach().to(dtype=torch.float32).cpu().numpy()
            )
            patient_ids.extend(str(value) for value in batch["patient_id"])
            image_filenames.extend(str(value) for value in batch["image_filename"])
    if not sample_count:
        raise FinalizationError("Reserved test split contains no samples.")
    return (
        total_loss / sample_count,
        np.concatenate(targets),
        np.concatenate(probabilities),
        np.asarray(patient_ids, dtype=str),
        np.asarray(image_filenames, dtype=str),
    )


def _build_frozen_classifier(settings: TrainingSettings) -> nn.Module:
    if settings.architecture == "densenet121" and settings.dropout == 0:
        return build_densenet121(
            len(settings.labels),
            imagenet_pretrained=False,
            freeze_backbone=settings.freeze_backbone,
        )
    return build_classifier(
        settings.architecture,
        len(settings.labels),
        imagenet_pretrained=False,
        freeze_backbone=settings.freeze_backbone,
        dropout=settings.dropout,
    )


def evaluate_and_bundle(
    config_path: str | Path,
    run_dir: str | Path,
    *,
    confirm_test_evaluation: bool,
) -> FinalizationOutputs:
    """Evaluate the reserved test once after threshold freeze and build a verified bundle."""

    if not confirm_test_evaluation:
        raise FinalizationError(
            "Reserved-test evaluation requires explicit confirmation after thresholds are frozen."
        )
    settings = load_training_settings(config_path)
    source_run = Path(run_dir).expanduser().resolve()
    if not source_run.is_dir():
        raise FinalizationError(f"Training run does not exist: {source_run}")
    if not source_run.is_relative_to(settings.artifacts_dir):
        raise FinalizationError("Training run must be under the configured artifacts directory.")

    required_run_files = (
        "best_model.pt",
        "config.yaml",
        "environment.txt",
        "labels.json",
        "run_summary.json",
        "thresholds.json",
        "training_manifest.json",
        "validation_metrics.json",
    )
    missing = [name for name in required_run_files if not (source_run / name).is_file()]
    if missing:
        raise FinalizationError(f"Training run is missing required artifacts: {missing}")
    source_config_path = source_run / "config.yaml"
    config_sha256 = _sha256(settings.config_path)
    if _sha256(source_config_path) != config_sha256:
        raise FinalizationError(
            "Finalization config must be byte-for-byte identical to the run's frozen config.yaml."
        )
    test_metrics_path = source_run / "test_metrics.json"
    bundle_dir = source_run / "model_bundle"
    staging_dir = source_run / ".model_bundle.tmp"
    if test_metrics_path.exists() or bundle_dir.exists() or staging_dir.exists():
        raise FinalizationError(
            "Test metrics or model-bundle output already exists; reserved test is not rerun."
        )

    run_summary = json.loads((source_run / "run_summary.json").read_text(encoding="utf-8"))
    if run_summary.get("test_split_evaluated") is not False:
        raise FinalizationError("Training run does not prove that test data remained reserved.")
    thresholds = json.loads((source_run / "thresholds.json").read_text(encoding="utf-8"))
    if set(thresholds) != set(settings.labels):
        raise FinalizationError("Saved threshold keys do not match the configured labels.")

    contract = load_manifest_contract(settings.manifest_path, settings.labels)
    training_contract_sha256 = _training_contract_sha256(settings)
    preprocessing_contract = classification_preprocessing_contract(settings.image_size)
    preprocessing_contract_sha256 = classification_preprocessing_sha256(settings.image_size)
    run_contract = {
        "config_sha256": config_sha256,
        "training_contract_sha256": training_contract_sha256,
        "preprocessing_contract_sha256": preprocessing_contract_sha256,
        "manifest_sha256": contract.sha256,
        "image_size": settings.image_size,
        "loss": settings.loss_name,
    }
    run_mismatches = [
        key for key, expected in run_contract.items() if run_summary.get(key) != expected
    ]
    if run_mismatches:
        raise FinalizationError(
            f"Run summary is incompatible with the finalization contract: {run_mismatches}"
        )
    training_manifest = json.loads(
        (source_run / "training_manifest.json").read_text(encoding="utf-8")
    )
    expected_training_manifest = {
        "manifest_sha256": contract.sha256,
        "config_sha256": config_sha256,
        "training_contract_sha256": training_contract_sha256,
        "preprocessing_contract": preprocessing_contract,
        "preprocessing_contract_sha256": preprocessing_contract_sha256,
        "label_order": list(settings.labels),
        "test_split_evaluated": False,
    }
    manifest_mismatches = [
        key
        for key, expected in expected_training_manifest.items()
        if training_manifest.get(key) != expected
    ]
    if manifest_mismatches:
        raise FinalizationError(
            "Training manifest is incompatible with the finalization contract: "
            f"{manifest_mismatches}"
        )
    checkpoint = torch.load(
        source_run / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    expected_checkpoint = {
        "checkpoint_schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
        "architecture": settings.architecture,
        "model_version": settings.model_version,
        "labels": list(settings.labels),
        "manifest_sha256": contract.sha256,
        "training_contract_sha256": training_contract_sha256,
        "config_sha256": config_sha256,
        "preprocessing_contract_sha256": preprocessing_contract_sha256,
        "dropout": settings.dropout,
        "validation_loss_name": settings.loss_name,
    }
    mismatches = [
        key for key, expected in expected_checkpoint.items() if checkpoint.get(key) != expected
    ]
    if mismatches:
        raise FinalizationError(f"Best checkpoint is incompatible: {mismatches}")
    if checkpoint.get("thresholds") != thresholds:
        raise FinalizationError("Best checkpoint thresholds differ from the frozen threshold file.")

    device = resolve_device(settings.requested_device)
    model = _build_frozen_classifier(settings)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    criterion = _build_configured_loss(settings, contract.frame, device)
    test_dataset = ChestXrayManifestDataset(
        contract,
        images_dir=settings.images_dir,
        split="test",
        labels=settings.labels,
        image_size=settings.image_size,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=settings.num_workers,
        pin_memory=device.type == "cuda",
    )
    optimization_loss, targets, probabilities, patient_ids, image_filenames = _evaluate_test(
        model,
        test_loader,
        criterion,
        device,
    )
    fixed_sources = dict.fromkeys(settings.labels, "validation_frozen")
    metrics = calculate_multilabel_metrics_at_thresholds(
        targets,
        probabilities,
        settings.labels,
        thresholds,
        threshold_sources=fixed_sources,
    )
    comparison_loss = metrics["macro"]["log_loss"]
    if comparison_loss is None:
        raise FinalizationError("Test comparison loss is unexpectedly undefined.")
    test_metrics = {
        "split": "test",
        "image_count": len(targets),
        "loss": comparison_loss,
        "loss_name": "mean_binary_cross_entropy",
        "optimization_loss": optimization_loss,
        "optimization_loss_name": settings.loss_name,
        "threshold_policy": "Frozen per-label thresholds derived only from validation.",
        "manifest_sha256": contract.sha256,
        "training_contract_sha256": training_contract_sha256,
        "preprocessing_contract_sha256": preprocessing_contract_sha256,
        **metrics,
    }

    staging_dir.mkdir()
    try:
        source_checkpoint_sha256 = _sha256(source_run / "best_model.pt")
        torch.save(
            {
                "bundle_schema_version": 1,
                "architecture": settings.architecture,
                "dropout": settings.dropout,
                "model_version": settings.model_version,
                "model_state_dict": {
                    name: value.detach().cpu() for name, value in model.state_dict().items()
                },
                "labels": list(settings.labels),
                "thresholds": thresholds,
                "manifest_sha256": contract.sha256,
                "config_sha256": config_sha256,
                "training_contract_sha256": training_contract_sha256,
                "preprocessing_contract_sha256": preprocessing_contract_sha256,
                "source_checkpoint_sha256": source_checkpoint_sha256,
            },
            staging_dir / "model.pt",
        )
        model_artifact_sha256 = _sha256(staging_dir / "model.pt")
        for name in (
            "config.yaml",
            "labels.json",
            "thresholds.json",
            "validation_metrics.json",
            "environment.txt",
        ):
            shutil.copy2(source_run / name, staging_dir / name)
        test_metrics["model_artifact_sha256"] = model_artifact_sha256
        test_metrics["source_checkpoint_sha256"] = source_checkpoint_sha256
        _write_json(staging_dir / "test_metrics.json", test_metrics)
        prediction_frame = prediction_frame_from_arrays(
            image_filenames=image_filenames,
            patient_ids=patient_ids,
            split="test",
            targets=targets,
            probabilities=probabilities,
            labels=settings.labels,
        )
        prediction_artifact = write_prediction_artifact(
            prediction_frame,
            staging_dir / "test_predictions",
            labels=settings.labels,
            model_version=settings.model_version,
            architecture=settings.architecture,
            split="test",
            source_manifest_sha256=contract.sha256,
            model_artifact_sha256=model_artifact_sha256,
        )

        training_manifest["training_phase_test_split_evaluated"] = training_manifest.pop(
            "test_split_evaluated", False
        )
        training_manifest["final_test_evaluated_after_threshold_freeze"] = True
        training_manifest["source_checkpoint_sha256"] = source_checkpoint_sha256
        training_manifest["model_artifact_sha256"] = model_artifact_sha256
        _write_json(staging_dir / "training_manifest.json", training_manifest)

        verifier = _build_frozen_classifier(settings)
        saved_model = torch.load(staging_dir / "model.pt", map_location="cpu", weights_only=True)
        expected_saved_model = {
            "config_sha256": config_sha256,
            "training_contract_sha256": training_contract_sha256,
            "preprocessing_contract_sha256": preprocessing_contract_sha256,
            "source_checkpoint_sha256": source_checkpoint_sha256,
        }
        saved_model_mismatches = [
            key
            for key, expected in expected_saved_model.items()
            if saved_model.get(key) != expected
        ]
        if saved_model_mismatches:
            raise FinalizationError(
                f"Staged model provenance is incompatible: {saved_model_mismatches}"
            )
        verifier.load_state_dict(saved_model["model_state_dict"], strict=True)
        del verifier

        file_hashes = {name: _sha256(staging_dir / name) for name in BUNDLE_REQUIRED_FILES}
        test_prediction_hashes = {
            name: _sha256(staging_dir / name) for name in BUNDLE_TEST_PREDICTION_FILES
        }
        bundle_manifest = {
            "schema_version": 1,
            "educational_only": True,
            "clinical_use": False,
            "model_version": settings.model_version,
            "architecture": settings.architecture,
            "manifest_sha256": contract.sha256,
            "config_sha256": config_sha256,
            "training_contract_sha256": training_contract_sha256,
            "preprocessing_contract": preprocessing_contract,
            "preprocessing_contract_sha256": preprocessing_contract_sha256,
            "source_checkpoint_sha256": source_checkpoint_sha256,
            "model_artifact_sha256": model_artifact_sha256,
            "test_evaluated_after_threshold_freeze": True,
            "required_files": list(BUNDLE_REQUIRED_FILES),
            "file_sha256": file_hashes,
            "test_prediction_artifact": {
                "directory": "test_predictions",
                "prediction_manifest_sha256": prediction_artifact.manifest_sha256,
                "predictions_sha256": prediction_artifact.manifest.predictions_sha256,
                "model_artifact_sha256": model_artifact_sha256,
                "required_files": list(BUNDLE_TEST_PREDICTION_FILES),
                "file_sha256": test_prediction_hashes,
            },
        }
        _write_json(staging_dir / "bundle_manifest.json", bundle_manifest)
        bundle_manifest_sha256 = _sha256(staging_dir / "bundle_manifest.json")
        staging_dir.replace(bundle_dir)
        shutil.copy2(bundle_dir / "test_metrics.json", test_metrics_path)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise

    return FinalizationOutputs(
        test_metrics_path=test_metrics_path,
        bundle_dir=bundle_dir,
        bundle_manifest_path=bundle_dir / "bundle_manifest.json",
        bundle_manifest_sha256=bundle_manifest_sha256,
        test_predictions_dir=bundle_dir / "test_predictions",
    )
