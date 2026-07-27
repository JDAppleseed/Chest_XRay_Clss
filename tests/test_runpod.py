import hashlib
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest
import torch
import torchvision
import yaml
from PIL import Image

from cxr_poc.data.manifest import build_manifest
from cxr_poc.model.runpod_preflight import PreflightError, run_preflight
from cxr_poc.model.snapshot import REQUIRED_RUN_FILES, SnapshotError, create_run_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _create_preflight_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    workspace = tmp_path / "workspace"
    project = workspace / "chest-xray-cds-poc"
    dataset = workspace / "chest-xray14"
    images = dataset / "images_001" / "images"
    config_dir = project / "configs"
    runtime_dir = project / "runpod"
    images.mkdir(parents=True)
    config_dir.mkdir(parents=True)
    runtime_dir.mkdir(parents=True)

    rows = [
        {
            "Image Index": f"image_{patient_id:03d}.png",
            "Patient ID": str(patient_id),
            "Finding Labels": "Atelectasis" if patient_id == 1 else "No Finding",
            "View Position": "PA",
        }
        for patient_id in range(1, 5)
    ]
    metadata_path = dataset / "Data_Entry_2017.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False, lineterminator="\n")
    for patient_id in range(1, 5):
        Image.new("L", (8, 8), color=20 * patient_id).save(images / f"image_{patient_id:03d}.png")

    training = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    training["paths"] = {
        "metadata_csv": str(metadata_path),
        "images_dir": str(dataset),
        "manifests_dir": str(project / "manifests"),
        "artifacts_dir": str(project / "artifacts"),
    }
    training["data"]["sample_size"] = None
    training["training"]["device"] = "cpu"
    training_config = config_dir / "full_train.yaml"
    training_config.write_text(yaml.safe_dump(training, sort_keys=False), encoding="utf-8")
    manifest_outputs = build_manifest(training_config)

    lock_path = runtime_dir / "requirements-runpod.lock"
    lock_path.write_text("pytest==9.1.1\n", encoding="utf-8")
    lock_sha256 = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    metadata_sha256 = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    runtime = {
        "schema_version": 1,
        "container": {
            "image": "fixture/image@sha256:abc",
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "torch_version": torch.__version__.split("+")[0],
            "torchvision_version": torchvision.__version__.split("+")[0],
        },
        "workspace": {"root": str(workspace), "minimum_free_gb": 0.001},
        "dataset": {
            "expected_image_count": 4,
            "expected_patient_count": 4,
            "metadata_sha256": metadata_sha256,
            "manifest_sha256": manifest_outputs.manifest_sha256,
        },
        "environment": {
            "requirements_lock": lock_path.name,
            "requirements_lock_sha256": lock_sha256,
        },
    }
    runtime_config = runtime_dir / "runtime.yaml"
    runtime_config.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    return runtime_config, training_config, images


def test_training_preflight_verifies_complete_dataset_and_manifest(tmp_path: Path) -> None:
    runtime_config, training_config, images = _create_preflight_fixture(tmp_path)

    report = run_preflight(
        runtime_config,
        training_config,
        phase="training",
        enforce_cuda=False,
        enforce_container=False,
    )

    assert report["status"] == "passed"
    assert report["dataset"]["image_count"] == 4
    assert report["dataset"]["patient_count"] == 4
    assert report["dataset"]["patient_isolation_verified"] is True
    assert report["dataset"]["test_statistics_withheld"] is True

    (images / "image_004.png").unlink()
    with pytest.raises(PreflightError, match="inventory does not match"):
        run_preflight(
            runtime_config,
            training_config,
            phase="training",
            enforce_cuda=False,
            enforce_container=False,
        )


def test_preflight_rejects_installed_version_that_differs_from_lock(tmp_path: Path) -> None:
    runtime_config, training_config, _images = _create_preflight_fixture(tmp_path)
    runtime = yaml.safe_load(runtime_config.read_text(encoding="utf-8"))
    lock_path = runtime_config.parent / runtime["environment"]["requirements_lock"]
    lock_path.write_text("pytest==0.0.0\n", encoding="utf-8")
    runtime["environment"]["requirements_lock_sha256"] = hashlib.sha256(
        lock_path.read_bytes()
    ).hexdigest()
    runtime_config.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")

    with pytest.raises(PreflightError, match="Locked environment mismatch"):
        run_preflight(
            runtime_config,
            training_config,
            phase="environment",
            enforce_cuda=False,
            enforce_container=False,
        )


def test_snapshot_is_content_addressed_and_requires_training_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "artifacts" / "example-run"
    run_dir.mkdir(parents=True)
    for index, name in enumerate(REQUIRED_RUN_FILES):
        (run_dir / name).write_bytes(f"artifact-{index}".encode())
    tensorboard = run_dir / "tensorboard"
    tensorboard.mkdir()
    (tensorboard / "events.fixture").write_text("events", encoding="utf-8")

    outputs = create_run_snapshot(
        run_dir,
        tmp_path / "backups",
        timestamp="20260722T120000Z",
    )

    assert outputs.archive_path.is_file()
    assert outputs.archive_sha256 == hashlib.sha256(outputs.archive_path.read_bytes()).hexdigest()
    assert outputs.checksum_path.read_text(encoding="utf-8").startswith(outputs.archive_sha256)
    manifest = json.loads(outputs.manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["files"]) == len(REQUIRED_RUN_FILES) + 1
    with tarfile.open(outputs.archive_path, mode="r:gz") as archive:
        assert f"{run_dir.name}/SNAPSHOT_MANIFEST.json" in archive.getnames()

    with pytest.raises(SnapshotError, match="Final model bundle is incomplete"):
        create_run_snapshot(
            run_dir,
            tmp_path / "final-backups",
            require_final_bundle=True,
        )

    (run_dir / "thresholds.json").unlink()
    with pytest.raises(SnapshotError, match="missing required artifacts"):
        create_run_snapshot(run_dir, tmp_path / "other-backups")
