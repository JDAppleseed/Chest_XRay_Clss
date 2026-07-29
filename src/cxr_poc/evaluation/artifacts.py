"""Creation and strict loading of immutable per-image prediction artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from cxr_poc.evaluation.contracts import (
    LEGACY_MODEL_PROVENANCE_CONTEXT_KEY,
    PredictionArtifactManifest,
    canonical_json_bytes,
    sha256_bytes,
)


class EvaluationArtifactError(ValueError):
    """Raised when an evaluation artifact is incomplete, mutable, or invalid."""


@dataclass(frozen=True)
class PredictionArtifact:
    """Verified prediction table plus its provenance contract."""

    directory: Path
    frame: pd.DataFrame
    manifest: PredictionArtifactManifest
    manifest_sha256: str


def sha256_path(path: Path) -> str:
    """Hash one file without loading it entirely into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_prediction_columns(labels: Sequence[str]) -> tuple[str, ...]:
    """Return the ordered schema for a classification prediction table."""

    return (
        "image_filename",
        "patient_id",
        "split",
        *(f"target_{label}" for label in labels),
        *(f"probability_{label}" for label in labels),
    )


def validate_prediction_frame(
    frame: pd.DataFrame,
    labels: Sequence[str],
    *,
    expected_split: str | None = None,
) -> pd.DataFrame:
    """Validate and normalize a per-image prediction table."""

    label_order = tuple(labels)
    if not label_order or len(set(label_order)) != len(label_order):
        raise EvaluationArtifactError("Labels must be non-empty and unique.")
    required = required_prediction_columns(label_order)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise EvaluationArtifactError(f"Prediction table is missing required columns: {missing}")
    if frame.empty:
        raise EvaluationArtifactError("Prediction table contains no rows.")

    normalized = frame.loc[:, required].copy()
    for column in ("image_filename", "patient_id", "split"):
        normalized[column] = normalized[column].astype("string").str.strip()
        if normalized[column].isna().any() or normalized[column].eq("").any():
            raise EvaluationArtifactError(f"Prediction column '{column}' contains empty values.")
    unsafe_names = normalized["image_filename"].map(
        lambda value: Path(str(value)).name != str(value) or "/" in str(value) or "\\" in str(value)
    )
    if unsafe_names.any():
        raise EvaluationArtifactError("Prediction image filenames must be safe basenames.")
    if normalized["image_filename"].duplicated().any():
        raise EvaluationArtifactError("Prediction table contains duplicate image filenames.")

    observed_splits = set(normalized["split"].astype(str))
    if len(observed_splits) != 1:
        raise EvaluationArtifactError("A prediction artifact must contain exactly one split.")
    if expected_split is not None and observed_splits != {expected_split}:
        raise EvaluationArtifactError(
            f"Prediction split {sorted(observed_splits)} does not match {expected_split}."
        )

    for label in label_order:
        target_column = f"target_{label}"
        probability_column = f"probability_{label}"
        targets = pd.to_numeric(normalized[target_column], errors="coerce")
        probabilities = pd.to_numeric(normalized[probability_column], errors="coerce")
        if targets.isna().any() or not targets.isin([0, 1]).all():
            raise EvaluationArtifactError(f"{target_column} must contain only binary values.")
        invalid_probabilities = (
            probabilities.isna().any()
            or not np.isfinite(probabilities.to_numpy(dtype=np.float64)).all()
            or not probabilities.between(0, 1, inclusive="both").all()
        )
        if invalid_probabilities:
            raise EvaluationArtifactError(
                f"{probability_column} must contain finite probabilities from 0 to 1."
            )
        normalized[target_column] = targets.astype("int8")
        normalized[probability_column] = probabilities.astype("float64")
    return normalized


def prediction_frame_from_arrays(
    *,
    image_filenames: Sequence[str],
    patient_ids: Sequence[str],
    split: str,
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str],
) -> pd.DataFrame:
    """Build the standard prediction table from batched model outputs."""

    if targets.shape != probabilities.shape or targets.ndim != 2:
        raise EvaluationArtifactError(
            "Targets and probabilities must have identical [images, labels] shapes."
        )
    if targets.shape != (len(image_filenames), len(labels)):
        raise EvaluationArtifactError("Array dimensions do not match filenames and labels.")
    if len(patient_ids) != len(image_filenames):
        raise EvaluationArtifactError("Patient IDs must align one-to-one with image filenames.")
    values: dict[str, object] = {
        "image_filename": list(image_filenames),
        "patient_id": list(patient_ids),
        "split": [split] * len(image_filenames),
    }
    for label_index, label in enumerate(labels):
        values[f"target_{label}"] = targets[:, label_index]
    for label_index, label in enumerate(labels):
        values[f"probability_{label}"] = probabilities[:, label_index]
    return validate_prediction_frame(pd.DataFrame(values), labels, expected_split=split)


def write_prediction_artifact(
    frame: pd.DataFrame,
    output_dir: str | Path,
    *,
    labels: Sequence[str],
    model_version: str,
    architecture: str,
    model_artifact_sha256: str,
    split: str,
    source_manifest_sha256: str,
) -> PredictionArtifact:
    """Atomically create a checksummed artifact, refusing any overwrite."""

    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise EvaluationArtifactError(f"Refusing to overwrite prediction artifact: {destination}")
    normalized = validate_prediction_frame(frame, labels, expected_split=split)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    try:
        predictions_path = staging / "predictions.csv"
        normalized.to_csv(
            predictions_path,
            index=False,
            lineterminator="\n",
            float_format="%.10g",
        )
        predictions_sha256 = sha256_path(predictions_path)
        manifest = PredictionArtifactManifest(
            created_at_utc=datetime.now(UTC),
            model_version=model_version.strip(),
            architecture=architecture.strip(),
            model_artifact_sha256=model_artifact_sha256,
            split=split,
            source_manifest_sha256=source_manifest_sha256,
            label_order=tuple(labels),
            row_count=len(normalized),
            patient_count=int(normalized["patient_id"].nunique()),
            required_columns=required_prediction_columns(labels),
            predictions_sha256=predictions_sha256,
        )
        manifest_bytes = canonical_json_bytes(manifest)
        manifest_sha256 = sha256_bytes(manifest_bytes)
        (staging / "prediction_manifest.json").write_bytes(manifest_bytes)
        (staging / "prediction_manifest.sha256").write_text(
            f"{manifest_sha256}  prediction_manifest.json\n",
            encoding="utf-8",
        )
        (staging / "predictions.sha256").write_text(
            f"{predictions_sha256}  predictions.csv\n",
            encoding="utf-8",
        )
        staging.replace(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return load_prediction_artifact(destination)


def _read_sidecar_digest(path: Path, expected_name: str) -> str:
    parts = path.read_text(encoding="utf-8").strip().split()
    if len(parts) != 2 or parts[1] != expected_name:
        raise EvaluationArtifactError(f"Malformed checksum sidecar: {path.name}")
    return parts[0]


def load_prediction_artifact(
    artifact_dir: str | Path,
    *,
    allow_legacy_without_model_provenance: bool = False,
) -> PredictionArtifact:
    """Strictly verify an artifact, with explicit opt-in for provenance-poor schema v1."""

    directory = Path(artifact_dir).expanduser().resolve()
    required_paths = {
        "predictions": directory / "predictions.csv",
        "manifest": directory / "prediction_manifest.json",
        "manifest_checksum": directory / "prediction_manifest.sha256",
        "predictions_checksum": directory / "predictions.sha256",
    }
    missing = [path.name for path in required_paths.values() if not path.is_file()]
    if missing:
        raise EvaluationArtifactError(f"Prediction artifact is missing files: {missing}")
    actual_manifest_sha256 = sha256_path(required_paths["manifest"])
    sidecar_manifest_sha256 = _read_sidecar_digest(
        required_paths["manifest_checksum"], "prediction_manifest.json"
    )
    if actual_manifest_sha256 != sidecar_manifest_sha256:
        raise EvaluationArtifactError("Prediction manifest checksum verification failed.")
    try:
        manifest = PredictionArtifactManifest.model_validate_json(
            required_paths["manifest"].read_text(encoding="utf-8"),
            context={
                LEGACY_MODEL_PROVENANCE_CONTEXT_KEY: allow_legacy_without_model_provenance,
            },
        )
    except (ValidationError, json.JSONDecodeError) as error:
        raise EvaluationArtifactError(f"Invalid prediction manifest: {error}") from error

    actual_predictions_sha256 = sha256_path(required_paths["predictions"])
    sidecar_predictions_sha256 = _read_sidecar_digest(
        required_paths["predictions_checksum"], "predictions.csv"
    )
    if (
        actual_predictions_sha256 != sidecar_predictions_sha256
        or actual_predictions_sha256 != manifest.predictions_sha256
    ):
        raise EvaluationArtifactError("Prediction CSV checksum verification failed.")
    frame = pd.read_csv(
        required_paths["predictions"],
        dtype={"image_filename": str, "patient_id": str, "split": str},
    )
    normalized = validate_prediction_frame(
        frame,
        manifest.label_order,
        expected_split=manifest.split,
    )
    if len(normalized) != manifest.row_count:
        raise EvaluationArtifactError("Prediction row count differs from its manifest.")
    if normalized["patient_id"].nunique() != manifest.patient_count:
        raise EvaluationArtifactError("Prediction patient count differs from its manifest.")
    if tuple(normalized.columns) != manifest.required_columns:
        raise EvaluationArtifactError("Prediction columns differ from the frozen schema.")
    return PredictionArtifact(
        directory=directory,
        frame=normalized,
        manifest=manifest,
        manifest_sha256=actual_manifest_sha256,
    )
