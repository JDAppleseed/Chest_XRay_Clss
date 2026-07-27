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

from cxr_poc.data.dataset import ChestXrayManifestDataset, load_manifest_contract
from cxr_poc.model.metrics import calculate_multilabel_metrics_at_thresholds
from cxr_poc.model.network import build_densenet121
from cxr_poc.model.train import load_training_settings, resolve_device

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


class FinalizationError(RuntimeError):
    """Raised when final test evaluation or bundle verification cannot proceed."""


@dataclass(frozen=True)
class FinalizationOutputs:
    """Final test metrics and verified model-bundle locations."""

    test_metrics_path: Path
    bundle_dir: Path
    bundle_manifest_path: Path
    bundle_manifest_sha256: str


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
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_loss = 0.0
    sample_count = 0
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            batch_targets = batch["target"].to(device)
            logits = model(images)
            batch_size = len(images)
            total_loss += float(criterion(logits, batch_targets).detach().cpu()) * batch_size
            sample_count += batch_size
            targets.append(batch_targets.detach().cpu().numpy())
            probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
    if not sample_count:
        raise FinalizationError("Reserved test split contains no samples.")
    return total_loss / sample_count, np.concatenate(targets), np.concatenate(probabilities)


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
    checkpoint = torch.load(
        source_run / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    expected_checkpoint = {
        "architecture": "densenet121",
        "model_version": settings.model_version,
        "labels": list(settings.labels),
        "manifest_sha256": contract.sha256,
    }
    mismatches = [
        key for key, expected in expected_checkpoint.items() if checkpoint.get(key) != expected
    ]
    if mismatches:
        raise FinalizationError(f"Best checkpoint is incompatible: {mismatches}")
    if checkpoint.get("thresholds") != thresholds:
        raise FinalizationError("Best checkpoint thresholds differ from the frozen threshold file.")

    device = resolve_device(settings.requested_device)
    model = build_densenet121(
        len(settings.labels),
        imagenet_pretrained=False,
        freeze_backbone=settings.freeze_backbone,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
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
    test_loss, targets, probabilities = _evaluate_test(model, test_loader, device)
    fixed_sources = dict.fromkeys(settings.labels, "validation_frozen")
    metrics = calculate_multilabel_metrics_at_thresholds(
        targets,
        probabilities,
        settings.labels,
        thresholds,
        threshold_sources=fixed_sources,
    )
    test_metrics = {
        "split": "test",
        "image_count": len(targets),
        "loss": test_loss,
        "threshold_policy": "Frozen per-label thresholds derived only from validation.",
        "manifest_sha256": contract.sha256,
        **metrics,
    }

    staging_dir.mkdir()
    try:
        torch.save(
            {
                "bundle_schema_version": 1,
                "architecture": "densenet121",
                "model_version": settings.model_version,
                "model_state_dict": {
                    name: value.detach().cpu() for name, value in model.state_dict().items()
                },
                "labels": list(settings.labels),
                "thresholds": thresholds,
                "manifest_sha256": contract.sha256,
            },
            staging_dir / "model.pt",
        )
        for name in (
            "config.yaml",
            "labels.json",
            "thresholds.json",
            "validation_metrics.json",
            "environment.txt",
        ):
            shutil.copy2(source_run / name, staging_dir / name)
        _write_json(staging_dir / "test_metrics.json", test_metrics)

        training_manifest = json.loads(
            (source_run / "training_manifest.json").read_text(encoding="utf-8")
        )
        training_manifest["training_phase_test_split_evaluated"] = training_manifest.pop(
            "test_split_evaluated", False
        )
        training_manifest["final_test_evaluated_after_threshold_freeze"] = True
        _write_json(staging_dir / "training_manifest.json", training_manifest)

        verifier = build_densenet121(len(settings.labels), imagenet_pretrained=False)
        saved_model = torch.load(staging_dir / "model.pt", map_location="cpu", weights_only=True)
        verifier.load_state_dict(saved_model["model_state_dict"], strict=True)
        del verifier

        file_hashes = {name: _sha256(staging_dir / name) for name in BUNDLE_REQUIRED_FILES}
        bundle_manifest = {
            "schema_version": 1,
            "educational_only": True,
            "clinical_use": False,
            "model_version": settings.model_version,
            "manifest_sha256": contract.sha256,
            "test_evaluated_after_threshold_freeze": True,
            "required_files": list(BUNDLE_REQUIRED_FILES),
            "file_sha256": file_hashes,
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
    )
