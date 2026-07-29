from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch import nn

from cxr_poc.data.localization_dataset import (
    ChestXrayLocalizationDataset,
    load_localization_manifest_contract,
)
from cxr_poc.data.localization_manifest import (
    NIH_BBOX_LABELS,
    ManifestError,
    build_localization_manifest,
)
from cxr_poc.model.detection import (
    SupervisedDetection,
    SupervisedLocalizationResult,
    checkpoint_sidecar_path,
    run_supervised_localizer,
    verify_detector_checkpoint,
)
from cxr_poc.model.detection_artifacts import create_supervised_detection_artifacts
from cxr_poc.model.detection_metrics import calculate_detection_metrics
from scripts.cxr_cli import _parser
from scripts.cxr_cli import main as cli_main


def _fixture_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    config_dir = root / "configs"
    images_dir = root / "data" / "images"
    manifest_dir = root / "data" / "classification"
    config_dir.mkdir(parents=True)
    images_dir.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)

    source_rows: list[dict[str, str]] = []
    bbox_rows: list[dict[str, object]] = []
    classification_rows: list[dict[str, object]] = []
    for index, label in enumerate(NIH_BBOX_LABELS):
        filename = f"{index + 1:08d}_000.png"
        source_label = "Infiltrate" if label == "Infiltration" else label
        split = ("train", "validation", "test")[index % 3]
        Image.new("L", (1024, 1024), color=100 + index).save(images_dir / filename)
        source_rows.append(
            {
                "Image Index": filename,
                "Patient ID": str(index + 1),
                "Finding Labels": label,
            }
        )
        bbox_rows.append(
            {
                "Image Index": filename,
                "Finding Label": source_label,
                "Bbox [x": 10.0 + index,
                "y": 20.0,
                "w": 100.0,
                "h]": 80.0,
            }
        )
        classification_rows.append(
            {
                "split": split,
                "patient_id": str(index + 1),
                "image_filename": filename,
                "image_rel_path": filename,
                "finding_labels": label,
            }
        )

    metadata_csv = root / "data" / "Data_Entry_2017.csv"
    bbox_csv = root / "data" / "BBox_List_2017.csv"
    pd.DataFrame(source_rows).to_csv(metadata_csv, index=False)
    pd.DataFrame(bbox_rows).to_csv(bbox_csv, index=False)

    classification_path = manifest_dir / "split_manifest_v1.csv"
    pd.DataFrame(classification_rows).to_csv(
        classification_path,
        index=False,
        lineterminator="\n",
    )
    classification_sha256 = hashlib.sha256(classification_path.read_bytes()).hexdigest()
    classification_path.with_suffix(".metadata.json").write_text(
        json.dumps({"manifest_sha256": classification_sha256}) + "\n",
        encoding="utf-8",
    )
    classification_path.with_suffix(".sha256").write_text(
        f"{classification_sha256}  {classification_path.name}\n",
        encoding="utf-8",
    )

    config = {
        "project": {
            "name": "test",
            "profile": "localization-test",
            "educational_only": True,
            "seed": 1234,
        },
        "paths": {
            "bbox_csv": "data/BBox_List_2017.csv",
            "metadata_csv": "data/Data_Entry_2017.csv",
            "images_dir": "data/images",
            "classification_manifest": "data/classification/split_manifest_v1.csv",
            "localization_manifests_dir": "data/localization",
            "localization_artifacts_dir": "artifacts/localization",
        },
        "localization": {
            "manifest_version": 1,
            "expected_image_width": 1024,
            "expected_image_height": 1024,
            "source_label_aliases": {"Infiltrate": "Infiltration"},
            "labels": list(NIH_BBOX_LABELS),
        },
        "detector": {
            "version": "test-detector",
            "architecture": "retinanet_resnet50_fpn",
            "image_size": 1024,
            "imagenet_pretrained_backbone": False,
            "trainable_backbone_layers": 3,
        },
        "training": {
            "epochs": 1,
            "batch_size": 1,
            "num_workers": 0,
            "device": "cpu",
            "optimizer": "adamw",
            "learning_rate": 0.0001,
            "weight_decay": 0.0001,
            "gradient_clip_norm": 5.0,
            "mixed_precision_on_cuda": False,
            "horizontal_flip": False,
            "model_selection_metric": "macro_map_50_95",
            "evaluation_score_floor": 0.001,
            "early_stopping_patience": 1,
            "max_train_batches": 1,
            "max_validation_batches": 1,
        },
    }
    config_path = config_dir / "localization.yaml"
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def test_localization_manifest_maps_coordinates_and_binds_patient_split(
    tmp_path: Path,
) -> None:
    config_path = _fixture_project(tmp_path)

    outputs = build_localization_manifest(config_path)
    frame = pd.read_csv(outputs.manifest_path, dtype={"patient_id": str})
    metadata = json.loads(outputs.metadata_path.read_text(encoding="utf-8"))

    assert outputs.box_count == 8
    assert outputs.image_count == 8
    assert set(frame["split"]) == {"train", "validation", "test"}
    assert frame.groupby("patient_id")["split"].nunique().max() == 1
    infiltrate = frame[frame["source_label"] == "Infiltrate"].iloc[0]
    assert infiltrate["label"] == "Infiltration"
    assert infiltrate["label_index"] == 4
    assert infiltrate["x_max"] == pytest.approx(infiltrate["x_min"] + 100)
    assert infiltrate["y_max"] == pytest.approx(infiltrate["y_min"] + 80)
    assert metadata["classification_manifest_sha256"]
    assert metadata["patient_isolation_verified"] is True
    assert metadata["split_summary"]["test"]["label_statistics_withheld"] is True

    contract = load_localization_manifest_contract(outputs.manifest_path)
    dataset = ChestXrayLocalizationDataset(
        contract,
        images_dir=config_path.parent.parent / "data" / "images",
        split="train",
        image_size=1024,
    )
    image, target = dataset[0]
    assert image.shape == (3, 1024, 1024)
    assert image.dtype == torch.float32
    assert target["boxes"].shape[1] == 4
    assert target["labels"].min() >= 0
    assert target["labels"].max() < len(NIH_BBOX_LABELS)


def test_localization_manifest_fails_on_out_of_bounds_box(tmp_path: Path) -> None:
    config_path = _fixture_project(tmp_path)
    bbox_path = config_path.parent.parent / "data" / "BBox_List_2017.csv"
    frame = pd.read_csv(bbox_path)
    frame.loc[0, "w"] = 2000
    frame.to_csv(bbox_path, index=False)

    with pytest.raises(ManifestError, match="outside image"):
        build_localization_manifest(config_path)


def test_localization_contract_detects_manifest_tampering(tmp_path: Path) -> None:
    config_path = _fixture_project(tmp_path)
    outputs = build_localization_manifest(config_path)
    outputs.manifest_path.write_text(
        outputs.manifest_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ManifestError, match="checksum"):
        load_localization_manifest_contract(outputs.manifest_path)


def test_detection_metrics_are_class_matched_and_perfect_for_exact_boxes() -> None:
    targets = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            "labels": torch.tensor([1]),
        }
    ]
    exact_predictions = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            "labels": torch.tensor([1]),
            "scores": torch.tensor([0.9]),
        }
    ]
    wrong_class_predictions = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            "labels": torch.tensor([2]),
            "scores": torch.tensor([0.9]),
        }
    ]

    perfect = calculate_detection_metrics(targets, exact_predictions)
    wrong_class = calculate_detection_metrics(targets, wrong_class_predictions)

    assert perfect["macro"]["mean_ap_50_95"] == pytest.approx(1.0)
    assert perfect["micro"]["ap_iobb_50"] == pytest.approx(1.0)
    assert perfect["per_label"]["Atelectasis"]["froc_sensitivity_at_fp_per_image"][
        "0.25"
    ] == pytest.approx(1.0)
    assert wrong_class["macro"]["mean_ap_50_95"] == pytest.approx(0.0)
    assert wrong_class["micro"]["best_class_matched_overlap"]["mean_best_iou"] == pytest.approx(0.0)


def test_detector_checkpoint_sidecar_is_required_and_verified(tmp_path: Path) -> None:
    checkpoint = tmp_path / "detector.pt"
    checkpoint.write_bytes(b"detector checkpoint fixture")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    checkpoint_sidecar_path(checkpoint).write_text(
        f"{digest}  {checkpoint.name}\n",
        encoding="utf-8",
    )

    resolved, actual = verify_detector_checkpoint(checkpoint)

    assert resolved == checkpoint.resolve()
    assert actual == digest
    checkpoint.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        verify_detector_checkpoint(checkpoint)


class _FakeDetector(nn.Module):
    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        assert images[0].shape == (3, 1024, 1024)
        return [
            {
                "boxes": torch.tensor([[100.0, 200.0, 500.0, 700.0]]),
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.8]),
            }
        ]


def test_supervised_inference_maps_retinanet_zero_based_label_and_pixels() -> None:
    result = run_supervised_localizer(
        _FakeDetector(),
        Image.new("L", (2048, 1024), color=127),
        device=torch.device("cpu"),
        model_version="fixture-v1",
        checkpoint_sha256="a" * 64,
        image_size=1024,
        score_threshold=0.25,
    )

    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.label_index == 1
    assert candidate.label == "Atelectasis"
    assert candidate.x_min == pytest.approx(200)
    assert candidate.x_max == pytest.approx(1000)
    assert candidate.y_min == pytest.approx(200)


def test_cli_parses_optional_supervised_detector_flags() -> None:
    arguments = _parser().parse_args(
        (
            "demo",
            "--patient-key",
            "SYN-000004",
            "--detector-checkpoint",
            "artifacts/detector.pt",
            "--detector-score-threshold",
            "0.35",
            "--detector-device",
            "mps",
        )
    )

    assert arguments.detector_checkpoint == Path("artifacts/detector.pt")
    assert arguments.detector_score_threshold == pytest.approx(0.35)
    assert arguments.detector_device == "mps"


def test_cli_rejects_detector_settings_without_explicit_checkpoint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        cli_main(("demo", "--detector-device", "mps"))

    assert error.value.code == 2
    assert "require --detector-checkpoint" in capsys.readouterr().err


def test_detector_artifacts_preserve_source_and_write_checksummed_separate_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "source.png"
    Image.new("L", (1024, 1024), color=80).save(image_path)
    source_bytes = image_path.read_bytes()
    result = SupervisedLocalizationResult(
        model_version="fixture-v1",
        checkpoint_sha256="c" * 64,
        label_order=NIH_BBOX_LABELS,
        score_threshold=0.25,
        candidates=(
            SupervisedDetection(
                label_index=1,
                label="Atelectasis",
                score=0.8,
                x_min=100,
                y_min=120,
                x_max=400,
                y_max=500,
                image_width=1024,
                image_height=1024,
            ),
        ),
    )
    monkeypatch.setattr(
        "cxr_poc.model.detection_artifacts.resolve_detection_device",
        lambda _requested: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "cxr_poc.model.detection_artifacts.load_supervised_localizer",
        lambda *_args, **_kwargs: (
            nn.Identity(),
            {"model_version": "fixture-v1", "image_size": 1024},
            "c" * 64,
        ),
    )
    monkeypatch.setattr(
        "cxr_poc.model.detection_artifacts.run_supervised_localizer",
        lambda *_args, **_kwargs: result,
    )

    artifacts = create_supervised_detection_artifacts(
        checkpoint_path=tmp_path / "fixture.pt",
        image_path=image_path,
        output_dir=tmp_path / "ignored-artifacts",
        artifact_stem="study-123",
        requested_device="cpu",
        score_threshold=0.25,
    )

    assert image_path.read_bytes() == source_bytes
    assert artifacts.overlay_path != image_path
    assert artifacts.overlay_path.is_file()
    assert artifacts.report_path.is_file()
    assert artifacts.report_checksum_path.is_file()
    report = json.loads(artifacts.report_path.read_text(encoding="utf-8"))
    assert report["persisted_to_workflow_database"] is False
    assert report["source_image"]["filename"] == "source.png"
    assert str(tmp_path) not in json.dumps(report)
    assert (
        report["overlay"]["sha256"]
        == hashlib.sha256(artifacts.overlay_path.read_bytes()).hexdigest()
    )
    report_sha256 = hashlib.sha256(artifacts.report_path.read_bytes()).hexdigest()
    assert artifacts.report_checksum_path.read_text(encoding="utf-8").startswith(report_sha256)
    with Image.open(artifacts.overlay_path) as overlay:
        assert overlay.getpixel((100, 120)) == (255, 0, 0)
