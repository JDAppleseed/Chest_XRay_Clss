import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

from cxr_poc.data.manifest import ManifestError, build_manifest, main

ROOT = Path(__file__).resolve().parents[1]
TARGET_LABELS = [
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
]


def example_rows() -> list[dict[str, str]]:
    return [
        {
            "Image Index": "image_001.png",
            "Patient ID": "1",
            "Finding Labels": "No Finding",
            "View Position": "PA",
        },
        {
            "Image Index": "image_002.png",
            "Patient ID": "1",
            "Finding Labels": "Effusion|Atelectasis",
            "View Position": "AP",
        },
        {
            "Image Index": "image_003.png",
            "Patient ID": "2",
            "Finding Labels": "Cardiomegaly",
            "View Position": "PA",
        },
        {
            "Image Index": "image_004.png",
            "Patient ID": "3",
            "Finding Labels": "Mass|Nodule",
            "View Position": "AP",
        },
        {
            "Image Index": "image_005.png",
            "Patient ID": "4",
            "Finding Labels": "Pneumonia",
            "View Position": "PA",
        },
        {
            "Image Index": "image_006.png",
            "Patient ID": "5",
            "Finding Labels": "Pneumothorax",
            "View Position": "AP",
        },
        {
            "Image Index": "image_007.png",
            "Patient ID": "6",
            "Finding Labels": "Edema",
            "View Position": "PA",
        },
    ]


def create_fixture_project(
    tmp_path: Path,
    rows: list[dict[str, str]],
    *,
    sample_size: int | None = None,
) -> tuple[Path, Path]:
    project_root = tmp_path / "project"
    config_dir = project_root / "configs"
    images_dir = project_root / "data" / "raw" / "images"
    metadata_path = project_root / "data" / "raw" / "Data_Entry_2017.csv"
    config_dir.mkdir(parents=True)
    images_dir.mkdir(parents=True)

    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    for row in rows:
        filename = row["Image Index"]
        if Path(filename).name == filename and "/" not in filename and "\\" not in filename:
            Image.new("L", (4, 4), color=127).save(images_dir / filename)

    with (ROOT / "configs" / "smoke.yaml").open(encoding="utf-8") as source_config:
        config = yaml.safe_load(source_config)
    config["paths"] = {
        "metadata_csv": "data/raw/Data_Entry_2017.csv",
        "images_dir": "data/raw/images",
        "manifests_dir": "data/manifests",
        "artifacts_dir": "artifacts/test",
    }
    config["data"]["sample_size"] = sample_size
    config["reproducibility"]["seed"] = 1234
    config_path = config_dir / "test.yaml"
    with config_path.open("w", encoding="utf-8", newline="\n") as config_file:
        yaml.safe_dump(config, config_file, sort_keys=False)

    return config_path, images_dir


def test_build_manifest_encodes_labels_and_isolates_patients(tmp_path: Path) -> None:
    config_path, _ = create_fixture_project(tmp_path, example_rows())

    outputs = build_manifest(config_path)
    first_manifest_bytes = outputs.manifest_path.read_bytes()
    manifest = pd.read_csv(outputs.manifest_path, dtype={"patient_id": str})
    metadata = json.loads(outputs.metadata_path.read_text(encoding="utf-8"))

    assert set(manifest["split"]) == {"train", "validation", "test"}
    assert manifest.groupby("patient_id")["split"].nunique().max() == 1
    manifest_labels = [
        column.removeprefix("target_")
        for column in manifest.columns
        if column.startswith("target_")
    ]
    assert manifest_labels == TARGET_LABELS

    no_finding = manifest.loc[manifest["image_filename"] == "image_001.png"].iloc[0]
    assert int(no_finding[[f"target_{label}" for label in TARGET_LABELS]].sum()) == 0

    multilabel = manifest.loc[manifest["image_filename"] == "image_002.png"].iloc[0]
    assert multilabel["finding_labels"] == "Atelectasis|Effusion"
    assert multilabel["target_Atelectasis"] == 1
    assert multilabel["target_Effusion"] == 1

    expected_checksum = hashlib.sha256(first_manifest_bytes).hexdigest()
    assert outputs.manifest_sha256 == expected_checksum
    assert metadata["manifest_sha256"] == expected_checksum
    assert metadata["label_order"] == TARGET_LABELS
    assert metadata["patient_isolation_verified"] is True
    assert metadata["all_images_available"] is True
    assert metadata["split_summary"]["test"]["label_statistics_withheld"] is True
    assert "label_prevalence" not in metadata["split_summary"]["test"]
    assert outputs.checksum_path.read_text(encoding="utf-8") == (
        f"{expected_checksum}  split_manifest_v1.csv\n"
    )

    repeated_outputs = build_manifest(config_path, overwrite=True)
    assert repeated_outputs.manifest_path.read_bytes() == first_manifest_bytes
    assert repeated_outputs.manifest_sha256 == expected_checksum


def test_smoke_sampling_keeps_complete_patient_groups(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    for patient_id in range(1, 7):
        for study_index in range(2):
            rows.append(
                {
                    "Image Index": f"patient_{patient_id}_{study_index}.png",
                    "Patient ID": str(patient_id),
                    "Finding Labels": "No Finding",
                    "View Position": "PA",
                }
            )
    config_path, _ = create_fixture_project(tmp_path, rows, sample_size=5)

    outputs = build_manifest(config_path)
    manifest = pd.read_csv(outputs.manifest_path, dtype={"patient_id": str})

    assert len(manifest) == 6
    assert manifest["patient_id"].nunique() == 3
    assert set(manifest.groupby("patient_id").size()) == {2}
    assert manifest.groupby("patient_id")["split"].nunique().max() == 1


@pytest.mark.parametrize(
    ("column", "invalid_value", "message"),
    [
        ("Image Index", "nested/image.png", "basenames"),
        ("Patient ID", "synthetic-A", "Invalid patient ID"),
        ("Finding Labels", "Not A Label", "Unknown finding label"),
        ("Finding Labels", "No Finding|Mass", "cannot be combined"),
        ("View Position", "LL", "Invalid view position"),
    ],
)
def test_manifest_rejects_invalid_metadata(
    tmp_path: Path, column: str, invalid_value: str, message: str
) -> None:
    rows = example_rows()
    rows[0][column] = invalid_value
    config_path, _ = create_fixture_project(tmp_path, rows)

    with pytest.raises(ManifestError, match=message):
        build_manifest(config_path)


def test_manifest_rejects_missing_images(tmp_path: Path) -> None:
    config_path, images_dir = create_fixture_project(tmp_path, example_rows())
    (images_dir / "image_004.png").unlink()

    with pytest.raises(ManifestError, match="1 metadata image.*missing"):
        build_manifest(config_path)


def test_manifest_refuses_unversioned_overwrite(tmp_path: Path) -> None:
    config_path, _ = create_fixture_project(tmp_path, example_rows())
    build_manifest(config_path)

    with pytest.raises(ManifestError, match="Refusing to overwrite"):
        build_manifest(config_path)


def test_manifest_cli_reports_created_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path, _ = create_fixture_project(tmp_path, example_rows())

    assert main(["--config", str(config_path)]) == 0

    output = capsys.readouterr().out
    assert "split_manifest_v1.csv" in output
    assert "Images: 7; patients: 6" in output
    assert "Manifest SHA-256:" in output
