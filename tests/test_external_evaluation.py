from pathlib import Path

import pandas as pd
import pytest

from cxr_poc.evaluation.artifacts import EvaluationArtifactError
from cxr_poc.evaluation.external import (
    CHEXPERT_TO_NIH_DIRECT_LABEL_MAP,
    assert_external_patient_isolation,
    build_chexpert_external_manifest,
    build_vindr_external_localization_manifest,
    load_external_adapter_artifact,
)


def _chexpert_row(
    path: str,
    *,
    frontal_lateral: str = "Frontal",
    uncertain_label: str | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "Path": path,
        "Frontal/Lateral": frontal_lateral,
        "AP/PA": "PA",
    }
    row.update(dict.fromkeys(CHEXPERT_TO_NIH_DIRECT_LABEL_MAP, 0))
    row["Cardiomegaly"] = 1
    if uncertain_label is not None:
        row[uncertain_label] = -1
    return row


def _touch_external_images(root: Path, paths: list[str]) -> None:
    for relative_path in paths:
        image_path = root / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"local fixture only")


def test_chexpert_adapter_records_policies_and_excludes_uncertain_and_lateral_rows(
    tmp_path: Path,
) -> None:
    paths = [
        "CheXpert-v1.0/valid/patient00001/study1/view1_frontal.jpg",
        "CheXpert-v1.0/valid/patient00002/study1/view1_frontal.jpg",
        "CheXpert-v1.0/valid/patient00003/study1/view1_lateral.jpg",
        "CheXpert-v1.0/valid/patient00004/study1/view1_frontal.jpg",
    ]
    rows = [
        _chexpert_row(paths[0]),
        _chexpert_row(paths[1], uncertain_label="Atelectasis"),
        _chexpert_row(paths[2], frontal_lateral="Lateral"),
        _chexpert_row(paths[3]),
    ]
    csv_path = tmp_path / "valid.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    _touch_external_images(tmp_path, paths)

    artifact = build_chexpert_external_manifest(
        csv_path,
        tmp_path,
        tmp_path / "chexpert-adapter",
        split="external_validation",
    )

    assert artifact.manifest.uncertain_policy == "exclude_rows"
    assert artifact.manifest.missing_label_policy == "negative"
    assert artifact.manifest.excluded_rows == {
        "nonfrontal_rows": 1,
        "uncertain_rows": 1,
        "missing_label_rows": 0,
    }
    assert artifact.manifest.image_count == 2
    assert artifact.manifest.patient_count == 2
    assert set(artifact.frame["patient_id"]) == {
        "chexpert-patient00001",
        "chexpert-patient00004",
    }
    assert artifact.frame["image_filename"].map(lambda value: Path(value).name == value).all()
    assert sorted(path.name for path in artifact.directory.iterdir()) == [
        "external_adapter_manifest.json",
        "external_adapter_manifest.sha256",
        "external_manifest.csv",
        "external_manifest.sha256",
    ]
    assert load_external_adapter_artifact(artifact.directory).manifest == artifact.manifest


def test_external_patient_isolation_detects_chexpert_leakage(tmp_path: Path) -> None:
    validation_path = "CheXpert-v1.0/valid/patient00001/study1/view1_frontal.jpg"
    test_path = "CheXpert-v1.0/test/patient00001/study2/view1_frontal.jpg"
    _touch_external_images(tmp_path, [validation_path, test_path])
    validation_csv = tmp_path / "valid.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame([_chexpert_row(validation_path)]).to_csv(validation_csv, index=False)
    pd.DataFrame([_chexpert_row(test_path)]).to_csv(test_csv, index=False)
    validation = build_chexpert_external_manifest(
        validation_csv,
        tmp_path,
        tmp_path / "validation-adapter",
        split="external_validation",
    )
    test = build_chexpert_external_manifest(
        test_csv,
        tmp_path,
        tmp_path / "test-adapter",
        split="external_test",
    )

    with pytest.raises(EvaluationArtifactError, match="patient leakage"):
        assert_external_patient_isolation(validation, test)


def test_vindr_adapter_preserves_radiologist_boxes_and_marks_patient_ids_unavailable(
    tmp_path: Path,
) -> None:
    annotations = pd.DataFrame(
        [
            {
                "image_id": "image-a",
                "class_name": "Atelectasis",
                "rad_id": "R1",
                "x_min": 10,
                "y_min": 20,
                "x_max": 100,
                "y_max": 120,
            },
            {
                "image_id": "image-a",
                "class_name": "Atelectasis",
                "rad_id": "R2",
                "x_min": 12,
                "y_min": 22,
                "x_max": 102,
                "y_max": 122,
            },
            {
                "image_id": "image-b",
                "class_name": "Pleural effusion",
                "rad_id": "R1",
                "x_min": 5,
                "y_min": 8,
                "x_max": 55,
                "y_max": 88,
            },
            {
                "image_id": "image-c",
                "class_name": "Nodule/Mass",
                "rad_id": "R1",
                "x_min": 1,
                "y_min": 2,
                "x_max": 10,
                "y_max": 12,
            },
        ]
    )
    annotations_path = tmp_path / "annotations.csv"
    annotations.to_csv(annotations_path, index=False)
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "image-a.dicom").write_bytes(b"fixture")
    (images_dir / "image-b.dicom").write_bytes(b"fixture")

    validation = build_vindr_external_localization_manifest(
        annotations_path,
        images_dir,
        tmp_path / "vindr-validation",
        split="external_validation",
    )
    test = build_vindr_external_localization_manifest(
        annotations_path,
        images_dir,
        tmp_path / "vindr-test",
        split="external_test",
    )

    assert validation.manifest.annotation_policy == "preserve_per_radiologist_no_box_fusion"
    assert validation.manifest.patient_id_source == "unavailable"
    assert validation.manifest.patient_count is None
    assert validation.manifest.excluded_rows["unmapped_or_no_finding_rows"] == 1
    assert len(validation.frame) == 3
    assert set(validation.frame["annotator_id"]) == {"R1", "R2"}
    assert set(validation.frame["label"]) == {"Atelectasis", "Effusion"}
    with pytest.raises(EvaluationArtifactError, match="Patient isolation is unverifiable"):
        assert_external_patient_isolation(validation, test)
