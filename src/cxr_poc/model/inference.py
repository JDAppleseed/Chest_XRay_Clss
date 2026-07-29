"""Strict local inference from a complete, checksummed model bundle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from cxr_poc import SAFETY_NOTICE
from cxr_poc.data.dataset import (
    build_image_transform,
    classification_preprocessing_contract,
    classification_preprocessing_sha256,
)
from cxr_poc.model.finalize import BUNDLE_REQUIRED_FILES, BUNDLE_TEST_PREDICTION_FILES
from cxr_poc.model.localization import (
    BoundingBoxCandidate,
    run_dense_classifier_with_cam,
)
from cxr_poc.model.network import (
    SUPPORTED_ARCHITECTURES,
    build_classifier,
    build_densenet121,
)


class BundleError(RuntimeError):
    """Raised when an inference bundle or image cannot satisfy its contract."""


class FindingPrediction(BaseModel):
    """One label's independent probability and frozen decision threshold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label_index: int = Field(ge=0)
    label: str = Field(min_length=1)
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    predicted_positive: bool


class InferenceResult(BaseModel):
    """Validated inference output with model and input provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    educational_only: Literal[True] = True
    clinical_use: Literal[False] = False
    safety_notice: str = SAFETY_NOTICE
    model_version: str = Field(min_length=1)
    architecture: Literal[
        "densenet121",
        "convnext_tiny",
        "swin_v2_t",
        "efficientnet_v2_s",
    ] = "densenet121"
    bundle_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_path: str = Field(min_length=1)
    input_filename: str = Field(min_length=1)
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    device: Literal["cpu", "mps", "cuda"]
    created_at_utc: datetime
    label_order: tuple[str, ...] = Field(min_length=1)
    findings: tuple[FindingPrediction, ...] = Field(min_length=1)
    localization_candidates: tuple[BoundingBoxCandidate, ...] = ()

    @property
    def positive_labels(self) -> tuple[str, ...]:
        """Return threshold-positive labels without assigning clinical meaning."""

        return tuple(finding.label for finding in self.findings if finding.predicted_positive)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"Could not read valid JSON from {path}: {error}") from error


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BundleError(f"Bundle value '{name}' must be a mapping.")
    return value


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _resolve_device(requested: str) -> torch.device:
    if requested not in {"auto", "cpu", "mps", "cuda"}:
        raise BundleError("Inference device must be auto, cpu, mps, or cuda.")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise BundleError("CUDA inference was requested but CUDA is unavailable.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise BundleError("MPS inference was requested but MPS is unavailable.")
    return torch.device(requested)


@dataclass
class LocalModelBundle:
    """Loaded classifier and immutable inference metadata."""

    bundle_dir: Path
    model: nn.Module
    device: torch.device
    labels: tuple[str, ...]
    thresholds: dict[str, float]
    image_size: int
    model_version: str
    architecture: str
    dropout: float
    training_manifest_sha256: str
    bundle_manifest_sha256: str

    @classmethod
    def load(
        cls,
        bundle_dir: str | Path,
        *,
        device: str = "auto",
    ) -> LocalModelBundle:
        """Verify every bundle file and strictly load the saved classifier."""

        resolved_dir = Path(bundle_dir).expanduser().resolve()
        if not resolved_dir.is_dir():
            raise BundleError(f"Model bundle directory does not exist: {resolved_dir}")

        bundle_manifest_path = resolved_dir / "bundle_manifest.json"
        bundle_manifest = _require_mapping(_load_json(bundle_manifest_path), "bundle_manifest")
        if bundle_manifest.get("schema_version") != 1:
            raise BundleError("Unsupported bundle-manifest schema version.")
        if (
            bundle_manifest.get("educational_only") is not True
            or bundle_manifest.get("clinical_use") is not False
        ):
            raise BundleError("Bundle safety flags are missing or invalid.")

        required_files = bundle_manifest.get("required_files")
        if required_files != list(BUNDLE_REQUIRED_FILES):
            raise BundleError("Bundle required-file list does not match the inference contract.")
        file_hashes = _require_mapping(
            bundle_manifest.get("file_sha256"), "bundle_manifest.file_sha256"
        )
        if set(file_hashes) != set(BUNDLE_REQUIRED_FILES):
            raise BundleError("Bundle file-hash keys do not match the required files.")
        for filename in BUNDLE_REQUIRED_FILES:
            file_path = resolved_dir / filename
            if not file_path.is_file():
                raise BundleError(f"Required bundle file is missing: {file_path}")
            expected_hash = file_hashes[filename]
            if not isinstance(expected_hash, str) or _sha256(file_path) != expected_hash:
                raise BundleError(f"Bundle file checksum mismatch: {filename}")

        labels_value = _load_json(resolved_dir / "labels.json")
        if (
            not isinstance(labels_value, list)
            or len(labels_value) != 14
            or any(not isinstance(label, str) or not label for label in labels_value)
            or len(set(labels_value)) != len(labels_value)
        ):
            raise BundleError("Bundle must contain exactly 14 unique non-empty labels.")
        labels = tuple(labels_value)

        thresholds_value = _require_mapping(
            _load_json(resolved_dir / "thresholds.json"), "thresholds"
        )
        if set(thresholds_value) != set(labels):
            raise BundleError("Threshold keys do not match the bundle label order.")
        thresholds: dict[str, float] = {}
        for label in labels:
            threshold = thresholds_value[label]
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not np.isfinite(threshold)
                or not 0 <= threshold <= 1
            ):
                raise BundleError(f"Invalid frozen threshold for label: {label}")
            thresholds[label] = float(threshold)

        try:
            raw_config = yaml.safe_load((resolved_dir / "config.yaml").read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise BundleError(f"Could not load bundle configuration: {error}") from error
        config = _require_mapping(raw_config, "config")
        model_config = _require_mapping(config.get("model"), "config.model")
        architecture = model_config.get("architecture")
        if architecture not in SUPPORTED_ARCHITECTURES:
            raise BundleError(
                "Bundle configuration architecture must be one of "
                f"{', '.join(SUPPORTED_ARCHITECTURES)}."
            )
        if model_config.get("grayscale_to_rgb") is not True:
            raise BundleError("Bundle must preserve grayscale-to-RGB preprocessing.")
        image_size = model_config.get("image_size")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
            raise BundleError("Bundle image size must be a positive integer.")
        freeze_backbone = model_config.get("freeze_backbone")
        if not isinstance(freeze_backbone, bool):
            raise BundleError("Bundle freeze_backbone setting must be boolean.")
        dropout_value = model_config.get("dropout", 0.0)
        if (
            isinstance(dropout_value, bool)
            or not isinstance(dropout_value, (int, float))
            or not 0 <= float(dropout_value) < 1
        ):
            raise BundleError("Bundle classifier dropout must be in [0, 1).")
        dropout = float(dropout_value)

        training_manifest = _require_mapping(
            _load_json(resolved_dir / "training_manifest.json"), "training_manifest"
        )
        manifest_sha256 = bundle_manifest.get("manifest_sha256")
        if (
            not isinstance(manifest_sha256, str)
            or training_manifest.get("manifest_sha256") != manifest_sha256
        ):
            raise BundleError("Bundle and training manifest checksums do not agree.")

        provenance_fields = (
            "config_sha256",
            "training_contract_sha256",
            "preprocessing_contract",
            "preprocessing_contract_sha256",
            "source_checkpoint_sha256",
            "model_artifact_sha256",
            "test_prediction_artifact",
        )
        has_provenance_contract = any(field in bundle_manifest for field in provenance_fields)
        if has_provenance_contract and not all(
            field in bundle_manifest for field in provenance_fields
        ):
            raise BundleError("Bundle has an incomplete exact-provenance contract.")
        if has_provenance_contract:
            expected_preprocessing = classification_preprocessing_contract(image_size)
            expected_preprocessing_sha256 = classification_preprocessing_sha256(image_size)
            config_sha256 = bundle_manifest["config_sha256"]
            training_contract_sha256 = bundle_manifest["training_contract_sha256"]
            preprocessing_contract_sha256 = bundle_manifest["preprocessing_contract_sha256"]
            source_checkpoint_sha256 = bundle_manifest["source_checkpoint_sha256"]
            model_artifact_sha256 = bundle_manifest["model_artifact_sha256"]
            if not all(
                _is_sha256(value)
                for value in (
                    config_sha256,
                    training_contract_sha256,
                    preprocessing_contract_sha256,
                    source_checkpoint_sha256,
                    model_artifact_sha256,
                )
            ):
                raise BundleError("Bundle exact-provenance SHA-256 values are invalid.")
            if (
                bundle_manifest["preprocessing_contract"] != expected_preprocessing
                or preprocessing_contract_sha256 != expected_preprocessing_sha256
            ):
                raise BundleError("Bundle preprocessing contract differs from runtime behavior.")
            if config_sha256 != _sha256(resolved_dir / "config.yaml"):
                raise BundleError("Bundle config SHA-256 differs from config.yaml.")
            if model_artifact_sha256 != _sha256(resolved_dir / "model.pt"):
                raise BundleError("Bundle model SHA-256 differs from model.pt.")
            expected_training_provenance = {
                "config_sha256": config_sha256,
                "training_contract_sha256": training_contract_sha256,
                "preprocessing_contract": expected_preprocessing,
                "preprocessing_contract_sha256": preprocessing_contract_sha256,
                "source_checkpoint_sha256": source_checkpoint_sha256,
                "model_artifact_sha256": model_artifact_sha256,
            }
            training_provenance_mismatches = [
                key
                for key, expected in expected_training_provenance.items()
                if training_manifest.get(key) != expected
            ]
            if training_provenance_mismatches:
                raise BundleError(
                    "Training manifest differs from exact bundle provenance: "
                    f"{training_provenance_mismatches}"
                )

            prediction_contract = _require_mapping(
                bundle_manifest["test_prediction_artifact"],
                "bundle_manifest.test_prediction_artifact",
            )
            expected_prediction_files = list(BUNDLE_TEST_PREDICTION_FILES)
            if (
                prediction_contract.get("directory") != "test_predictions"
                or prediction_contract.get("required_files") != expected_prediction_files
            ):
                raise BundleError("Bundle test-prediction inventory is invalid.")
            prediction_hashes = _require_mapping(
                prediction_contract.get("file_sha256"),
                "bundle_manifest.test_prediction_artifact.file_sha256",
            )
            if set(prediction_hashes) != set(expected_prediction_files):
                raise BundleError("Bundle test-prediction hashes are incomplete.")
            for relative_name in expected_prediction_files:
                expected_hash = prediction_hashes[relative_name]
                prediction_path = resolved_dir / relative_name
                if (
                    not prediction_path.is_file()
                    or not _is_sha256(expected_hash)
                    or _sha256(prediction_path) != expected_hash
                ):
                    raise BundleError(f"Bundle test-prediction checksum mismatch: {relative_name}")
            prediction_manifest_path = (
                resolved_dir / "test_predictions" / "prediction_manifest.json"
            )
            prediction_manifest = _require_mapping(
                _load_json(prediction_manifest_path),
                "test_predictions.prediction_manifest",
            )
            if (
                prediction_contract.get("prediction_manifest_sha256")
                != _sha256(prediction_manifest_path)
                or prediction_contract.get("predictions_sha256")
                != prediction_manifest.get("predictions_sha256")
                or prediction_contract.get("model_artifact_sha256") != model_artifact_sha256
                or prediction_manifest.get("model_artifact_sha256") != model_artifact_sha256
                or prediction_manifest.get("source_manifest_sha256") != manifest_sha256
                or prediction_manifest.get("split") != "test"
            ):
                raise BundleError("Bundle test-prediction provenance is inconsistent.")

        try:
            checkpoint = torch.load(
                resolved_dir / "model.pt",
                map_location="cpu",
                weights_only=True,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise BundleError(f"Could not load model.pt: {error}") from error
        checkpoint = _require_mapping(checkpoint, "model.pt")
        expected_checkpoint = {
            "bundle_schema_version": 1,
            "architecture": architecture,
            "model_version": bundle_manifest.get("model_version"),
            "labels": list(labels),
            "thresholds": thresholds,
            "manifest_sha256": manifest_sha256,
        }
        if has_provenance_contract:
            expected_checkpoint.update(
                {
                    "config_sha256": config_sha256,
                    "training_contract_sha256": training_contract_sha256,
                    "preprocessing_contract_sha256": preprocessing_contract_sha256,
                    "source_checkpoint_sha256": source_checkpoint_sha256,
                }
            )
        mismatches = [
            key for key, expected in expected_checkpoint.items() if checkpoint.get(key) != expected
        ]
        if mismatches:
            raise BundleError(f"Model checkpoint disagrees with bundle metadata: {mismatches}")

        if architecture == "densenet121" and dropout == 0:
            model = build_densenet121(
                len(labels),
                imagenet_pretrained=False,
                freeze_backbone=freeze_backbone,
            )
        else:
            model = build_classifier(
                architecture,
                len(labels),
                imagenet_pretrained=False,
                freeze_backbone=freeze_backbone,
                dropout=dropout,
            )
        try:
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        except (KeyError, RuntimeError) as error:
            raise BundleError(f"Model state dictionary failed strict loading: {error}") from error
        resolved_device = _resolve_device(device)
        model.to(resolved_device)
        model.eval()

        model_version = bundle_manifest.get("model_version")
        if not isinstance(model_version, str) or not model_version:
            raise BundleError("Bundle model version is missing.")
        return cls(
            bundle_dir=resolved_dir,
            model=model,
            device=resolved_device,
            labels=labels,
            thresholds=thresholds,
            image_size=image_size,
            model_version=model_version,
            architecture=architecture,
            dropout=dropout,
            training_manifest_sha256=manifest_sha256,
            bundle_manifest_sha256=_sha256(bundle_manifest_path),
        )

    def predict(self, image_path: str | Path) -> InferenceResult:
        """Run one-image multilabel inference without assigning severity."""

        resolved_image = Path(image_path).expanduser().resolve()
        if not resolved_image.is_file():
            raise BundleError(f"Inference image does not exist: {resolved_image}")
        try:
            with Image.open(resolved_image) as source_image:
                image_width, image_height = source_image.size
                image = build_image_transform(self.image_size)(source_image.convert("L"))
        except (OSError, ValueError) as error:
            raise BundleError(f"Could not decode inference image: {resolved_image}") from error

        with torch.inference_mode():
            logits, localization_candidates = run_dense_classifier_with_cam(
                self.model,
                image.unsqueeze(0).to(self.device),
                labels=self.labels,
                thresholds=self.thresholds,
                image_width=image_width,
                image_height=image_height,
            )
            probabilities = torch.sigmoid(logits).detach().cpu().numpy()
        if probabilities.shape != (1, len(self.labels)):
            raise BundleError(
                f"Model output shape does not match the bundle label order: {probabilities.shape}"
            )
        if not np.isfinite(probabilities).all():
            raise BundleError("Model produced non-finite probabilities.")

        findings = tuple(
            FindingPrediction(
                label_index=index,
                label=label,
                probability=float(probabilities[0, index]),
                threshold=self.thresholds[label],
                predicted_positive=bool(probabilities[0, index] >= self.thresholds[label]),
            )
            for index, label in enumerate(self.labels)
        )
        return InferenceResult(
            model_version=self.model_version,
            architecture=self.architecture,
            bundle_manifest_sha256=self.bundle_manifest_sha256,
            training_manifest_sha256=self.training_manifest_sha256,
            input_path=str(resolved_image),
            input_filename=resolved_image.name,
            input_sha256=_sha256(resolved_image),
            device=self.device.type,
            created_at_utc=datetime.now(UTC),
            label_order=self.labels,
            findings=findings,
            localization_candidates=localization_candidates,
        )
