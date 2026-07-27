import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

from cxr_poc.data.archive_subset import ArchiveSubsetError, prepare_archive_subset
from cxr_poc.data.manifest import build_manifest

ROOT = Path(__file__).resolve().parents[1]


def _png_bytes(value: int) -> bytes:
    output = io.BytesIO()
    Image.new("L", (8, 8), color=value).save(output, format="PNG")
    return output.getvalue()


def _create_download_fixture(tmp_path: Path) -> tuple[Path, Path]:
    project_root = tmp_path / "project"
    config_dir = project_root / "configs"
    dataset_root = tmp_path / "full_download"
    config_dir.mkdir(parents=True)
    dataset_root.mkdir()

    rows = [
        {
            "Image Index": f"image_{patient_id:03d}.png",
            "Patient ID": str(patient_id),
            "Finding Labels": "Atelectasis" if patient_id == 1 else "No Finding",
            "View Position": "PA" if patient_id % 2 else "AP",
        }
        for patient_id in range(1, 7)
    ]
    pd.DataFrame(rows).to_csv(dataset_root / "Data_Entry_2017.csv", index=False)
    with zipfile.ZipFile(dataset_root / "images_001.zip", "w") as archive:
        for patient_id in range(1, 7):
            archive.writestr(
                f"images/image_{patient_id:03d}.png",
                _png_bytes(20 * patient_id),
            )

    config = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    config["paths"] = {
        "metadata_csv": "data/raw/Data_Entry_2017.csv",
        "images_dir": "data/raw/images",
        "manifests_dir": "data/manifests",
        "artifacts_dir": "artifacts/smoke",
    }
    config["data"]["sample_size"] = 4
    config["reproducibility"]["seed"] = 42
    config_path = config_dir / "archive_smoke.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path, dataset_root


def test_archive_subset_extracts_only_reproducible_complete_patient_sample(
    tmp_path: Path,
) -> None:
    config_path, dataset_root = _create_download_fixture(tmp_path)

    provenance = prepare_archive_subset(config_path, dataset_root)
    project_root = config_path.parent.parent
    images_dir = project_root / "data" / "raw" / "images"
    extracted_names = {path.name for path in images_dir.glob("*.png")}

    assert provenance["selected_image_count"] == 4
    assert provenance["selected_patient_count"] == 4
    assert len(extracted_names) == 4
    assert all(record["source_type"] == "zip" for record in provenance["records"])
    assert len(pd.read_csv(project_root / "data" / "raw" / "Data_Entry_2017.csv")) == 6

    manifest_outputs = build_manifest(config_path)
    manifest = pd.read_csv(manifest_outputs.manifest_path)
    assert set(manifest["image_filename"]) == extracted_names
    assert set(manifest["split"]) == {"train", "validation", "test"}

    provenance_file = project_root / "data" / "raw" / "archive_subset_source.json"
    assert json.loads(provenance_file.read_text(encoding="utf-8"))["seed"] == 42
    with pytest.raises(ArchiveSubsetError, match="Refusing to overwrite"):
        prepare_archive_subset(config_path, dataset_root)
