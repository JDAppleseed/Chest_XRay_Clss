import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cxr_poc.evaluation.artifacts import (
    EvaluationArtifactError,
    load_prediction_artifact,
    prediction_frame_from_arrays,
    write_prediction_artifact,
)
from cxr_poc.evaluation.bootstrap import (
    patient_cluster_bootstrap_confidence_intervals,
)
from cxr_poc.evaluation.calibration import calculate_per_label_calibration
from cxr_poc.evaluation.contracts import (
    LEGACY_MODEL_PROVENANCE_CONTEXT_KEY,
    EvaluationRunManifest,
    canonical_json_bytes,
    sha256_bytes,
)
from cxr_poc.evaluation.demographics import enrich_with_nih_demographics
from cxr_poc.evaluation.operating_points import calculate_sensitivity_at_specificity
from cxr_poc.evaluation.runner import (
    NIH_CHESTXRAY14_LABEL_ORDER,
    project_nih_thresholds_to_artifact_labels,
    run_research_evaluation,
)

LABELS = ("FindingA", "FindingB")
SOURCE_MANIFEST_SHA256 = "a" * 64
MODEL_ARTIFACT_SHA256 = "b" * 64


def _prediction_frame() -> pd.DataFrame:
    targets = np.asarray(
        [
            [1, 0],
            [0, 1],
            [1, 1],
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1],
            [0, 0],
        ],
        dtype=np.int64,
    )
    probabilities = np.asarray(
        [
            [0.90, 0.10],
            [0.20, 0.80],
            [0.75, 0.70],
            [0.10, 0.30],
            [0.65, 0.20],
            [0.30, 0.75],
            [0.80, 0.65],
            [0.25, 0.15],
        ],
        dtype=np.float64,
    )
    return prediction_frame_from_arrays(
        image_filenames=[f"image_{index:03d}.png" for index in range(len(targets))],
        patient_ids=[str(index // 2 + 1) for index in range(len(targets))],
        split="test",
        targets=targets,
        probabilities=probabilities,
        labels=LABELS,
    )


def _write_artifact(tmp_path: Path) -> Path:
    artifact = write_prediction_artifact(
        _prediction_frame(),
        tmp_path / "predictions-v1",
        labels=LABELS,
        model_version="example-model-v1",
        architecture="example-network",
        model_artifact_sha256=MODEL_ARTIFACT_SHA256,
        split="test",
        source_manifest_sha256=SOURCE_MANIFEST_SHA256,
    )
    return artifact.directory


def _write_metadata(tmp_path: Path) -> Path:
    rows = []
    ages = ("17", "17", "35", "35", "60", "60", "414", "72")
    sexes = ("F", "F", "M", "M", "F", "F", "M", "M")
    views = ("PA", "AP", "PA", "AP", "PA", "AP", "PA", "AP")
    for index, (age, sex, view) in enumerate(zip(ages, sexes, views, strict=True)):
        rows.append(
            {
                "Image Index": f"image_{index:03d}.png",
                "Patient ID": str(index // 2 + 1),
                "Patient Age": age,
                "Patient Gender": sex,
                "View Position": view,
            }
        )
    metadata_path = tmp_path / "Data_Entry_2017.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    return metadata_path


def test_prediction_artifact_is_checksummed_and_immutable(tmp_path: Path) -> None:
    artifact_dir = _write_artifact(tmp_path)
    loaded = load_prediction_artifact(artifact_dir)

    assert loaded.manifest.schema_version == 2
    assert loaded.manifest.model_artifact_sha256 == MODEL_ARTIFACT_SHA256
    assert loaded.manifest.row_count == 8
    assert loaded.manifest.patient_count == 4
    assert loaded.manifest.label_order == LABELS
    assert tuple(loaded.frame.columns) == loaded.manifest.required_columns

    with pytest.raises(EvaluationArtifactError, match="Refusing to overwrite"):
        write_prediction_artifact(
            _prediction_frame(),
            artifact_dir,
            labels=LABELS,
            model_version="example-model-v1",
            architecture="example-network",
            model_artifact_sha256=MODEL_ARTIFACT_SHA256,
            split="test",
            source_manifest_sha256=SOURCE_MANIFEST_SHA256,
        )

    predictions_path = artifact_dir / "predictions.csv"
    predictions_path.write_text(
        predictions_path.read_text(encoding="utf-8").replace("0.9", "0.8", 1),
        encoding="utf-8",
    )
    with pytest.raises(EvaluationArtifactError, match="checksum verification failed"):
        load_prediction_artifact(artifact_dir)


def test_legacy_prediction_artifact_requires_explicit_provenance_opt_in(
    tmp_path: Path,
) -> None:
    artifact_dir = _write_artifact(tmp_path)
    manifest_path = artifact_dir / "prediction_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 1
    del manifest["model_artifact_sha256"]
    manifest_bytes = canonical_json_bytes(manifest)
    manifest_sha256 = sha256_bytes(manifest_bytes)
    manifest_path.write_bytes(manifest_bytes)
    (artifact_dir / "prediction_manifest.sha256").write_text(
        f"{manifest_sha256}  prediction_manifest.json\n",
        encoding="utf-8",
    )

    with pytest.raises(EvaluationArtifactError, match="exact model provenance"):
        load_prediction_artifact(artifact_dir)

    loaded = load_prediction_artifact(
        artifact_dir,
        allow_legacy_without_model_provenance=True,
    )
    assert loaded.manifest.schema_version == 1
    assert loaded.manifest.model_artifact_sha256 is None


def test_per_label_calibration_reports_reliability_bins() -> None:
    targets = np.asarray([[0, 1], [1, 0]], dtype=np.int64)
    probabilities = targets.astype(np.float64)

    report = calculate_per_label_calibration(targets, probabilities, LABELS, bins=5)

    assert report["per_label"]["FindingA"]["brier_score"] == 0
    assert report["per_label"]["FindingA"]["expected_calibration_error"] == 0
    assert sum(row["count"] for row in report["per_label"]["FindingB"]["reliability_bins"]) == 2


def test_patient_cluster_bootstrap_is_deterministic() -> None:
    frame = _prediction_frame()
    targets = frame[[f"target_{label}" for label in LABELS]].to_numpy()
    probabilities = frame[[f"probability_{label}" for label in LABELS]].to_numpy()
    kwargs = {
        "replicates": 20,
        "confidence_level": 0.90,
        "seed": 123,
    }

    first = patient_cluster_bootstrap_confidence_intervals(
        targets,
        probabilities,
        frame["patient_id"].tolist(),
        LABELS,
        dict.fromkeys(LABELS, 0.5),
        **kwargs,
    )
    second = patient_cluster_bootstrap_confidence_intervals(
        targets,
        probabilities,
        frame["patient_id"].tolist(),
        LABELS,
        dict.fromkeys(LABELS, 0.5),
        **kwargs,
    )

    assert first == second
    assert first["resampling_unit"] == "patient"
    assert first["patient_count"] == 4
    macro_auprc = first["intervals"]["macro"]["auprc"]
    assert macro_auprc["valid_replicates"] == 20
    assert macro_auprc["lower"] <= macro_auprc["point_estimate"] <= macro_auprc["upper"]


def test_sensitivity_at_specificity_is_descriptive_and_per_label() -> None:
    frame = _prediction_frame()
    targets = frame[[f"target_{label}" for label in LABELS]].to_numpy()
    probabilities = frame[[f"probability_{label}" for label in LABELS]].to_numpy()

    result = calculate_sensitivity_at_specificity(
        targets,
        probabilities,
        LABELS,
        minimum_specificity=0.90,
    )

    assert result["target_minimum_specificity"] == 0.90
    assert result["defined_label_count"] == 2
    assert result["per_label"]["FindingA"]["specificity"] >= 0.90
    assert "must not replace" in result["threshold_policy"]


def test_nih_age_errors_are_quarantined_from_age_subgroups(tmp_path: Path) -> None:
    metadata_path = _write_metadata(tmp_path)

    enriched = enrich_with_nih_demographics(_prediction_frame(), metadata_path)

    assert enriched.quality_report["quarantined_age_images"] == 1
    assert enriched.quality_report["age_quarantine_reason_counts"] == {"age_out_of_range": 1}
    assert enriched.quarantine.iloc[0]["raw_age"] == "414"
    invalid_row = enriched.frame.loc[enriched.frame["image_filename"] == "image_006.png"].iloc[0]
    assert pd.isna(invalid_row["age_years"])
    assert invalid_row["age_group"] == "quarantined_or_missing"


def test_research_evaluation_writes_versioned_report_and_refuses_rerun(
    tmp_path: Path,
) -> None:
    artifact_dir = _write_artifact(tmp_path)
    metadata_path = _write_metadata(tmp_path)
    output_root = tmp_path / "evaluations"

    outputs = run_research_evaluation(
        artifact_dir,
        dict.fromkeys(LABELS, 0.5),
        output_root,
        metadata_csv=metadata_path,
        bootstrap_replicates=20,
        bootstrap_seed=123,
        confidence_level=0.90,
        calibration_bins=5,
        subgroup_min_images=2,
        subgroup_min_patients=1,
    )

    assert outputs.evaluation_id.startswith("eval-")
    assert outputs.report_path.is_file()
    assert "Educational research only" in outputs.report_path.read_text(encoding="utf-8")
    manifest = json.loads(outputs.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["model_artifact_sha256"] == MODEL_ARTIFACT_SHA256
    assert manifest["prediction_manifest_sha256"]
    assert manifest["source_metadata_sha256"]
    legacy_manifest = dict(manifest)
    legacy_manifest["schema_version"] = 1
    del legacy_manifest["model_artifact_sha256"]
    with pytest.raises(ValueError, match="exact model provenance"):
        EvaluationRunManifest.model_validate(legacy_manifest)
    loaded_legacy_manifest = EvaluationRunManifest.model_validate(
        legacy_manifest,
        context={LEGACY_MODEL_PROVENANCE_CONTEXT_KEY: True},
    )
    assert loaded_legacy_manifest.model_artifact_sha256 is None
    index = json.loads(outputs.artifact_index_path.read_text(encoding="utf-8"))
    assert index["immutable"] is True
    assert "classification_metrics.json" in index["file_sha256"]
    quarantine = pd.read_csv(outputs.output_dir / "demographic_age_quarantine.csv")
    assert len(quarantine) == 1

    with pytest.raises(EvaluationArtifactError, match="Refusing to overwrite"):
        run_research_evaluation(
            artifact_dir,
            dict.fromkeys(LABELS, 0.5),
            output_root,
            metadata_csv=metadata_path,
            bootstrap_replicates=20,
            bootstrap_seed=123,
            confidence_level=0.90,
            calibration_bins=5,
            subgroup_min_images=2,
            subgroup_min_patients=1,
        )


def test_nih_threshold_projection_preserves_artifact_order_and_ignores_only_known_extras() -> None:
    full_thresholds = {
        label: 0.05 + index * 0.01 for index, label in enumerate(NIH_CHESTXRAY14_LABEL_ORDER)
    }
    artifact_labels = ("Pneumothorax", "Atelectasis", "Effusion")

    projected = project_nih_thresholds_to_artifact_labels(full_thresholds, artifact_labels)

    assert tuple(projected) == artifact_labels
    assert projected == {
        "Pneumothorax": full_thresholds["Pneumothorax"],
        "Atelectasis": full_thresholds["Atelectasis"],
        "Effusion": full_thresholds["Effusion"],
    }


@pytest.mark.parametrize(
    ("thresholds", "artifact_labels", "message"),
    [
        (
            {"Atelectasis": 0.5},
            ("Atelectasis", "Effusion"),
            "missing artifact labels",
        ),
        (
            {"Atelectasis": 0.5, "Not_A_ChestXray14_Label": 0.5},
            ("Atelectasis",),
            "unknown threshold labels",
        ),
        (
            {"Atelectasis": 0.5, "Effusion": float("nan")},
            ("Atelectasis",),
            "must be finite",
        ),
        (
            {"Atelectasis": 0.5},
            ("Atelectasis", "Lung Opacity"),
            "outside the documented",
        ),
    ],
)
def test_nih_threshold_projection_fails_closed(
    thresholds: dict[str, float],
    artifact_labels: tuple[str, ...],
    message: str,
) -> None:
    with pytest.raises(EvaluationArtifactError, match=message):
        project_nih_thresholds_to_artifact_labels(thresholds, artifact_labels)


def test_external_evaluation_can_project_full_nih_threshold_file(tmp_path: Path) -> None:
    labels = ("Effusion", "Atelectasis")
    source_frame = _prediction_frame()
    targets = source_frame[[f"target_{label}" for label in LABELS]].to_numpy()
    probabilities = source_frame[[f"probability_{label}" for label in LABELS]].to_numpy()
    external_frame = prediction_frame_from_arrays(
        image_filenames=source_frame["image_filename"].tolist(),
        patient_ids=source_frame["patient_id"].tolist(),
        split="external_validation",
        targets=targets,
        probabilities=probabilities,
        labels=labels,
    )
    artifact = write_prediction_artifact(
        external_frame,
        tmp_path / "external-predictions",
        labels=labels,
        model_version="example-model-v1",
        architecture="example-network",
        model_artifact_sha256=MODEL_ARTIFACT_SHA256,
        split="external_validation",
        source_manifest_sha256=SOURCE_MANIFEST_SHA256,
    )
    full_thresholds = dict.fromkeys(NIH_CHESTXRAY14_LABEL_ORDER, 0.5)

    with pytest.raises(EvaluationArtifactError, match="exactly match"):
        run_research_evaluation(
            artifact.directory,
            full_thresholds,
            tmp_path / "strict-evaluations",
            bootstrap_replicates=10,
        )

    outputs = run_research_evaluation(
        artifact.directory,
        full_thresholds,
        tmp_path / "external-evaluations",
        threshold_projection="nih-chestxray14",
        bootstrap_replicates=10,
    )

    manifest = json.loads(outputs.manifest_path.read_text(encoding="utf-8"))
    assert manifest["label_order"] == list(labels)
    assert manifest["frozen_thresholds"] == dict.fromkeys(labels, 0.5)


def test_nih_threshold_projection_is_rejected_for_internal_artifact(tmp_path: Path) -> None:
    with pytest.raises(EvaluationArtifactError, match="only for external"):
        run_research_evaluation(
            _write_artifact(tmp_path),
            dict.fromkeys(NIH_CHESTXRAY14_LABEL_ORDER, 0.5),
            tmp_path / "evaluations",
            threshold_projection="nih-chestxray14",
            bootstrap_replicates=10,
        )
