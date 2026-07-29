"""Orchestration and atomic output for the versioned research evaluation suite."""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from cxr_poc import SAFETY_NOTICE
from cxr_poc.evaluation.artifacts import (
    EvaluationArtifactError,
    PredictionArtifact,
    load_prediction_artifact,
    sha256_path,
)
from cxr_poc.evaluation.bootstrap import patient_cluster_bootstrap_confidence_intervals
from cxr_poc.evaluation.calibration import calculate_per_label_calibration
from cxr_poc.evaluation.contracts import (
    EvaluationConfigurationContract,
    EvaluationRunManifest,
    canonical_json_bytes,
    sha256_bytes,
)
from cxr_poc.evaluation.demographics import enrich_with_nih_demographics
from cxr_poc.evaluation.operating_points import calculate_sensitivity_at_specificity
from cxr_poc.evaluation.report import render_markdown_report
from cxr_poc.evaluation.subgroups import evaluate_demographic_subgroups
from cxr_poc.model.metrics import calculate_multilabel_metrics_at_thresholds

NIH_CHESTXRAY14_LABEL_ORDER = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)
ThresholdProjection = Literal["strict", "nih-chestxray14"]


@dataclass(frozen=True)
class ResearchEvaluationOutputs:
    """Paths and identity for one immutable evaluation report directory."""

    evaluation_id: str
    output_dir: Path
    report_path: Path
    manifest_path: Path
    manifest_sha256: str
    artifact_index_path: Path


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _arrays(artifact: PredictionArtifact) -> tuple[np.ndarray, np.ndarray]:
    labels = artifact.manifest.label_order
    targets = artifact.frame[[f"target_{label}" for label in labels]].to_numpy(dtype=np.int64)
    probabilities = artifact.frame[[f"probability_{label}" for label in labels]].to_numpy(
        dtype=np.float64
    )
    return targets, probabilities


def _normalize_thresholds(
    thresholds: dict[str, float], labels: tuple[str, ...]
) -> dict[str, float]:
    if set(thresholds) != set(labels):
        raise EvaluationArtifactError("Frozen threshold keys must exactly match artifact labels.")
    normalized: dict[str, float] = {}
    for label in labels:
        value = thresholds[label]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise EvaluationArtifactError(
                f"Frozen threshold for {label} must be finite and between 0 and 1."
            )
        normalized[label] = float(value)
    return normalized


def project_nih_thresholds_to_artifact_labels(
    thresholds: Mapping[str, float],
    artifact_labels: Sequence[str],
) -> dict[str, float]:
    """Project a known NIH ChestX-ray14 threshold map onto an ordered label subset."""

    label_order = tuple(artifact_labels)
    if (
        not label_order
        or any(not isinstance(label, str) or not label.strip() for label in label_order)
        or len(set(label_order)) != len(label_order)
    ):
        raise EvaluationArtifactError("Artifact labels must be non-empty and unique.")
    known_labels = set(NIH_CHESTXRAY14_LABEL_ORDER)
    unknown_artifact_labels = sorted(set(label_order) - known_labels)
    if unknown_artifact_labels:
        raise EvaluationArtifactError(
            "NIH threshold projection cannot interpret artifact labels outside the documented "
            f"ChestX-ray14 label set: {unknown_artifact_labels}"
        )
    if any(not isinstance(label, str) for label in thresholds):
        raise EvaluationArtifactError("Frozen threshold keys must be strings.")
    unknown_threshold_labels = sorted(set(thresholds) - known_labels)
    if unknown_threshold_labels:
        raise EvaluationArtifactError(
            f"NIH threshold projection refuses unknown threshold labels: {unknown_threshold_labels}"
        )
    missing_labels = [label for label in label_order if label not in thresholds]
    if missing_labels:
        raise EvaluationArtifactError(
            f"Frozen thresholds are missing artifact labels: {missing_labels}"
        )

    normalized_source: dict[str, float] = {}
    for label, value in thresholds.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise EvaluationArtifactError(
                f"Frozen threshold for {label} must be finite and between 0 and 1."
            )
        normalized_source[label] = float(value)
    return {label: normalized_source[label] for label in label_order}


def _evaluation_id(
    artifact: PredictionArtifact,
    thresholds: dict[str, float],
    threshold_source: str,
    configuration: EvaluationConfigurationContract,
    source_metadata_sha256: str | None,
) -> str:
    identity = {
        "suite_version": "research-evaluation-v1",
        "model_artifact_sha256": artifact.manifest.model_artifact_sha256,
        "prediction_manifest_sha256": artifact.manifest_sha256,
        "predictions_sha256": artifact.manifest.predictions_sha256,
        "thresholds": thresholds,
        "threshold_source": threshold_source,
        "configuration": configuration.model_dump(mode="json"),
        "source_metadata_sha256": source_metadata_sha256,
    }
    return f"eval-{sha256_bytes(canonical_json_bytes(identity))[:16]}"


def run_research_evaluation(
    prediction_artifact_dir: str | Path,
    thresholds: dict[str, float],
    output_root: str | Path,
    *,
    threshold_source: str = "validation_frozen",
    threshold_projection: ThresholdProjection = "strict",
    metadata_csv: str | Path | None = None,
    bootstrap_replicates: int = 1000,
    bootstrap_seed: int = 20260729,
    confidence_level: float = 0.95,
    calibration_bins: int = 10,
    subgroup_min_images: int = 100,
    subgroup_min_patients: int = 50,
    valid_age_years_min: int = 0,
    valid_age_years_max: int = 120,
) -> ResearchEvaluationOutputs:
    """Generate an atomic, checksummed, content-addressed research report."""

    artifact = load_prediction_artifact(prediction_artifact_dir)
    labels = artifact.manifest.label_order
    if threshold_projection == "strict":
        frozen_thresholds = _normalize_thresholds(thresholds, labels)
    elif threshold_projection == "nih-chestxray14":
        if artifact.manifest.split not in {"external_validation", "external_test"}:
            raise EvaluationArtifactError(
                "NIH threshold projection is allowed only for external prediction artifacts."
            )
        frozen_thresholds = project_nih_thresholds_to_artifact_labels(thresholds, labels)
    else:
        raise EvaluationArtifactError(
            f"Unsupported threshold projection policy: {threshold_projection!r}"
        )
    configuration = EvaluationConfigurationContract(
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
        calibration_bins=calibration_bins,
        subgroup_min_images=subgroup_min_images,
        subgroup_min_patients=subgroup_min_patients,
        valid_age_years_min=valid_age_years_min,
        valid_age_years_max=valid_age_years_max,
    )

    if metadata_csv is not None:
        demographics = enrich_with_nih_demographics(
            artifact.frame,
            metadata_csv,
            valid_age_years_min=valid_age_years_min,
            valid_age_years_max=valid_age_years_max,
        )
        evaluation_frame = demographics.frame
        quarantine = demographics.quarantine
        data_quality = demographics.quality_report
        source_metadata_sha256 = demographics.source_metadata_sha256
        subgroups = evaluate_demographic_subgroups(
            evaluation_frame,
            labels,
            frozen_thresholds,
            minimum_images=subgroup_min_images,
            minimum_patients=subgroup_min_patients,
        )
    else:
        evaluation_frame = artifact.frame
        quarantine = pd.DataFrame(columns=("image_filename", "patient_id", "raw_age", "reason"))
        source_metadata_sha256 = None
        data_quality = {
            "schema_version": 1,
            "status": "not_evaluated",
            "reason": "NIH demographic metadata CSV was not supplied.",
            "demographics_used_as_model_inputs": False,
        }
        subgroups = {
            "schema_version": 1,
            "status": "not_evaluated",
            "reason": "NIH demographic metadata CSV was not supplied.",
        }

    evaluation_id = _evaluation_id(
        artifact,
        frozen_thresholds,
        threshold_source,
        configuration,
        source_metadata_sha256,
    )
    destination_root = Path(output_root).expanduser().resolve()
    destination = destination_root / evaluation_id
    if destination.exists():
        raise EvaluationArtifactError(
            f"Refusing to overwrite immutable evaluation run: {destination}"
        )
    destination_root.mkdir(parents=True, exist_ok=True)
    staging = destination_root / f".{evaluation_id}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()

    targets, probabilities = _arrays(artifact)
    classification_metrics = calculate_multilabel_metrics_at_thresholds(
        targets,
        probabilities,
        labels,
        frozen_thresholds,
        threshold_sources=dict.fromkeys(labels, threshold_source),
    )
    classification = {
        "schema_version": 1,
        "safety_notice": SAFETY_NOTICE,
        "clinical_use": False,
        "split": artifact.manifest.split,
        "image_count": len(artifact.frame),
        "patient_count": int(artifact.frame["patient_id"].nunique()),
        "primary_research_objective": "macro_auprc",
        "threshold_policy": f"Per-label thresholds with source: {threshold_source}.",
        **classification_metrics,
    }
    classification["operating_point_sensitivity_at_90_percent_specificity"] = (
        calculate_sensitivity_at_specificity(
            targets,
            probabilities,
            labels,
            minimum_specificity=0.90,
        )
    )
    calibration = calculate_per_label_calibration(
        targets,
        probabilities,
        labels,
        bins=calibration_bins,
    )
    bootstrap = patient_cluster_bootstrap_confidence_intervals(
        targets,
        probabilities,
        artifact.frame["patient_id"].astype(str).tolist(),
        labels,
        frozen_thresholds,
        replicates=bootstrap_replicates,
        confidence_level=confidence_level,
        seed=bootstrap_seed,
    )
    manifest = EvaluationRunManifest(
        evaluation_id=evaluation_id,
        created_at_utc=datetime.now(UTC),
        model_version=artifact.manifest.model_version,
        architecture=artifact.manifest.architecture,
        model_artifact_sha256=artifact.manifest.model_artifact_sha256,
        split=artifact.manifest.split,
        label_order=labels,
        frozen_thresholds=frozen_thresholds,
        threshold_source=threshold_source,
        prediction_manifest_sha256=artifact.manifest_sha256,
        predictions_sha256=artifact.manifest.predictions_sha256,
        source_manifest_sha256=artifact.manifest.source_manifest_sha256,
        source_metadata_sha256=source_metadata_sha256,
        configuration=configuration,
    )

    try:
        manifest_bytes = canonical_json_bytes(manifest)
        manifest_sha256 = sha256_bytes(manifest_bytes)
        (staging / "evaluation_manifest.json").write_bytes(manifest_bytes)
        (staging / "evaluation_manifest.sha256").write_text(
            f"{manifest_sha256}  evaluation_manifest.json\n",
            encoding="utf-8",
        )
        _write_json(staging / "classification_metrics.json", classification)
        _write_json(staging / "bootstrap_confidence_intervals.json", bootstrap)
        _write_json(staging / "calibration.json", calibration)
        _write_json(staging / "data_quality.json", data_quality)
        _write_json(staging / "subgroup_metrics.json", subgroups)
        quarantine.to_csv(
            staging / "demographic_age_quarantine.csv",
            index=False,
            lineterminator="\n",
        )
        report = render_markdown_report(
            manifest,
            classification,
            bootstrap,
            calibration,
            data_quality,
            subgroups,
        )
        (staging / "report.md").write_text(report, encoding="utf-8")
        indexed_files = sorted(
            path.name
            for path in staging.iterdir()
            if path.is_file() and path.name != "artifact_index.json"
        )
        artifact_index = {
            "schema_version": 1,
            "evaluation_id": evaluation_id,
            "immutable": True,
            "educational_only": True,
            "clinical_use": False,
            "files": indexed_files,
            "file_sha256": {
                filename: sha256_path(staging / filename) for filename in indexed_files
            },
        }
        _write_json(staging / "artifact_index.json", artifact_index)
        staging.replace(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return ResearchEvaluationOutputs(
        evaluation_id=evaluation_id,
        output_dir=destination,
        report_path=destination / "report.md",
        manifest_path=destination / "evaluation_manifest.json",
        manifest_sha256=manifest_sha256,
        artifact_index_path=destination / "artifact_index.json",
    )
