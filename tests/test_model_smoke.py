import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch import nn

import cxr_poc.model.finalize as finalization_module
import cxr_poc.model.train as training_module
from cxr_poc.data.dataset import ChestXrayManifestDataset, load_manifest_contract
from cxr_poc.data.manifest import ManifestError
from cxr_poc.model.finalize import BUNDLE_REQUIRED_FILES, FinalizationError
from cxr_poc.model.inference import BundleError, LocalModelBundle
from cxr_poc.model.metrics import (
    calculate_multilabel_metrics,
    calculate_multilabel_metrics_at_thresholds,
)
from cxr_poc.model.network import build_densenet121
from cxr_poc.model.train import TrainingError, load_training_settings, resolve_device

ROOT = Path(__file__).resolve().parents[1]
LABELS = [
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


def create_manifest_contract(tmp_path: Path) -> tuple[Path, Path]:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    rows = []
    for index, split in enumerate(("train", "validation", "test"), start=1):
        filename = f"image_{index}.png"
        Image.new("L", (12, 8), color=40 * index).save(images_dir / filename)
        row = {
            "manifest_version": 1,
            "split": split,
            "patient_id": str(index),
            "image_filename": filename,
            "image_rel_path": filename,
            "view_position": "PA",
            "finding_labels": "Atelectasis" if index == 1 else "No Finding",
        }
        row.update(
            {f"target_{label}": int(label == "Atelectasis" and index == 1) for label in LABELS}
        )
        rows.append(row)

    manifest_path = tmp_path / "split_manifest_v1.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False, lineterminator="\n")
    checksum = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest_path.with_suffix(".metadata.json").write_text(
        json.dumps({"manifest_sha256": checksum, "label_order": LABELS}),
        encoding="utf-8",
    )
    manifest_path.with_suffix(".sha256").write_text(
        f"{checksum}  {manifest_path.name}\n", encoding="utf-8"
    )
    return manifest_path, images_dir


def test_manifest_dataset_returns_three_channel_tensor_and_targets(tmp_path: Path) -> None:
    manifest_path, images_dir = create_manifest_contract(tmp_path)
    contract = load_manifest_contract(manifest_path, LABELS)

    dataset = ChestXrayManifestDataset(
        contract,
        images_dir=images_dir,
        split="train",
        labels=LABELS,
        image_size=64,
    )
    sample = dataset[0]

    assert sample["image"].shape == (3, 64, 64)
    assert sample["image"].dtype == torch.float32
    assert sample["target"].shape == (14,)
    assert sample["target"][0] == 1
    assert sample["target"][1:].sum() == 0
    assert sample["patient_id"] == "1"


def test_manifest_contract_rejects_checksum_mismatch(tmp_path: Path) -> None:
    manifest_path, _ = create_manifest_contract(tmp_path)
    with manifest_path.open("a", encoding="utf-8") as manifest_file:
        manifest_file.write("tampered\n")

    with pytest.raises(ManifestError, match="checksum"):
        load_manifest_contract(manifest_path, LABELS)


def test_densenet_has_fourteen_independent_logits() -> None:
    model = build_densenet121(14, imagenet_pretrained=False)
    model.eval()

    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 64, 64))

    assert logits.shape == (2, 14)


def test_validation_metrics_handle_sparse_labels_without_inventing_scores() -> None:
    targets = np.array([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=np.int64)
    probabilities = np.array([[0.1, 0.2], [0.2, 0.4], [0.8, 0.1], [0.9, 0.3]], dtype=np.float64)

    metrics, thresholds = calculate_multilabel_metrics(
        targets, probabilities, ["Atelectasis", "Hernia"]
    )

    assert metrics["per_label"]["Atelectasis"]["auroc"] == 1.0
    assert metrics["per_label"]["Atelectasis"]["auprc"] == 1.0
    assert metrics["per_label"]["Atelectasis"]["threshold_source"] == "validation_max_f1"
    assert metrics["per_label"]["Hernia"]["auroc"] is None
    assert metrics["per_label"]["Hernia"]["auprc"] is None
    assert metrics["per_label"]["Hernia"]["threshold_source"].startswith("default_")
    assert thresholds["Hernia"] == 0.5


def test_frozen_test_thresholds_are_not_reoptimized() -> None:
    targets = np.array([[0], [0], [1], [1]], dtype=np.int64)
    probabilities = np.array([[0.1], [0.2], [0.8], [0.9]], dtype=np.float64)

    metrics = calculate_multilabel_metrics_at_thresholds(
        targets,
        probabilities,
        ["Atelectasis"],
        {"Atelectasis": 0.95},
        threshold_sources={"Atelectasis": "validation_frozen"},
    )

    assert metrics["per_label"]["Atelectasis"]["threshold"] == 0.95
    assert metrics["per_label"]["Atelectasis"]["threshold_source"] == "validation_frozen"
    assert metrics["per_label"]["Atelectasis"]["f1"] == 0.0


def test_extended_metrics_report_discrimination_calibration_and_error_counts() -> None:
    targets = np.array(
        [[1, 0], [1, 0], [0, 1], [0, 1]],
        dtype=np.int64,
    )
    probabilities = np.array(
        [[0.9, 0.1], [0.8, 0.7], [0.6, 0.8], [0.2, 0.4]],
        dtype=np.float64,
    )

    metrics = calculate_multilabel_metrics_at_thresholds(
        targets,
        probabilities,
        ["Atelectasis", "Effusion"],
        {"Atelectasis": 0.5, "Effusion": 0.5},
    )

    atelectasis = metrics["per_label"]["Atelectasis"]
    assert atelectasis["true_positive"] == 2
    assert atelectasis["true_negative"] == 1
    assert atelectasis["false_positive"] == 1
    assert atelectasis["false_negative"] == 0
    assert atelectasis["accuracy"] == 0.75
    assert atelectasis["sensitivity"] == 1.0
    assert atelectasis["specificity"] == 0.5
    assert atelectasis["balanced_accuracy"] == 0.75
    assert atelectasis["negative_predictive_value"] == 1.0
    assert atelectasis["matthews_correlation_coefficient"] == pytest.approx(1 / np.sqrt(3))
    assert atelectasis["brier_score"] == pytest.approx(0.1125)
    assert atelectasis["log_loss"] > 0

    assert metrics["micro"]["accuracy"] == 0.625
    assert metrics["samples"]["exact_match_accuracy"] == 0.25
    assert metrics["samples"]["hamming_loss"] == 0.375
    assert metrics["samples"]["hamming_accuracy"] == 0.625
    assert metrics["calibration"]["brier_score"] == pytest.approx(0.16875)
    assert 0 <= metrics["calibration"]["expected_calibration_error_10_bin"] <= 1


def test_extended_metrics_leave_undefined_rates_null_for_missing_classes() -> None:
    targets = np.zeros((3, 1), dtype=np.int64)
    probabilities = np.array([[0.1], [0.2], [0.9]], dtype=np.float64)

    metrics = calculate_multilabel_metrics_at_thresholds(
        targets,
        probabilities,
        ["Hernia"],
        {"Hernia": 0.5},
    )

    hernia = metrics["per_label"]["Hernia"]
    assert hernia["sensitivity"] is None
    assert hernia["balanced_accuracy"] is None
    assert hernia["specificity"] == pytest.approx(2 / 3)
    assert hernia["positive_support"] == 0
    assert hernia["negative_support"] == 3


def test_smoke_training_configuration_uses_required_contract() -> None:
    settings = load_training_settings(ROOT / "configs" / "smoke.yaml")

    assert settings.labels == tuple(LABELS)
    assert settings.model_version == "densenet121-smoke-v1"
    assert settings.imagenet_pretrained is True
    assert settings.image_size == 224
    assert settings.epochs == 1
    assert settings.batch_size == 4
    assert settings.resume_from_checkpoint is None
    assert resolve_device("cpu") == torch.device("cpu")


def test_interrupted_training_resumes_in_place_from_completed_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path, images_dir = create_manifest_contract(tmp_path)
    metadata_path = tmp_path / "Data_Entry_2017.csv"
    metadata_path.write_text("fixture\n", encoding="utf-8")
    config = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    config["paths"] = {
        "metadata_csv": str(metadata_path),
        "images_dir": str(images_dir),
        "manifests_dir": str(manifest_path.parent),
        "artifacts_dir": str(tmp_path / "artifacts"),
    }
    config["model"]["imagenet_pretrained"] = False
    config["model"]["image_size"] = 64
    config["training"]["epochs"] = 2
    config["training"]["batch_size"] = 1
    config["training"]["device"] = "cpu"
    config["training"]["early_stopping_patience"] = 3
    config_path = tmp_path / "resume.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    monkeypatch.setattr(
        training_module,
        "build_densenet121",
        lambda *_args, **_kwargs: nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 14)),
    )
    original_train_epoch = training_module._train_epoch
    calls = 0

    def interrupt_on_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TrainingError("simulated interruption")
        return original_train_epoch(*args, **kwargs)

    monkeypatch.setattr(training_module, "_train_epoch", interrupt_on_second_epoch)
    with pytest.raises(TrainingError, match="simulated interruption"):
        training_module.train_from_config(config_path, run_name="resume-test")

    run_dir = tmp_path / "artifacts" / "resume-test"
    last_checkpoint = run_dir / "last_checkpoint.pt"
    assert last_checkpoint.is_file()
    interrupted = torch.load(last_checkpoint, map_location="cpu", weights_only=True)
    assert interrupted["epoch"] == 1

    monkeypatch.setattr(training_module, "_train_epoch", original_train_epoch)
    outputs = training_module.train_from_config(
        config_path,
        resume_from_checkpoint=last_checkpoint,
    )

    history = pd.read_csv(run_dir / "history.csv")
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    resumed = torch.load(last_checkpoint, map_location="cpu", weights_only=True)
    assert list(history["epoch"]) == [1, 2]
    assert resumed["epoch"] == 2
    assert outputs.run_dir == run_dir
    assert summary["completed_epochs"] == 2
    assert summary["resumed_from_checkpoint"] == str(last_checkpoint.resolve())
    assert summary["test_split_evaluated"] is False


def test_reserved_test_is_evaluated_once_after_freeze_and_bundle_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path, images_dir = create_manifest_contract(tmp_path)
    metadata_path = tmp_path / "Data_Entry_2017.csv"
    metadata_path.write_text("fixture\n", encoding="utf-8")
    config = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    config["paths"] = {
        "metadata_csv": str(metadata_path),
        "images_dir": str(images_dir),
        "manifests_dir": str(manifest_path.parent),
        "artifacts_dir": str(tmp_path / "artifacts"),
    }
    config["model"]["imagenet_pretrained"] = False
    config["model"]["image_size"] = 64
    config["training"]["epochs"] = 1
    config["training"]["batch_size"] = 1
    config["training"]["device"] = "cpu"
    config["training"]["loss"] = "asymmetric"
    config_path = tmp_path / "finalize.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    def tiny_builder(*_args, **_kwargs):
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 14))

    monkeypatch.setattr(training_module, "build_densenet121", tiny_builder)
    monkeypatch.setattr(finalization_module, "build_densenet121", tiny_builder)
    training_outputs = training_module.train_from_config(config_path, run_name="finalize-test")

    with pytest.raises(FinalizationError, match="explicit confirmation"):
        finalization_module.evaluate_and_bundle(
            config_path,
            training_outputs.run_dir,
            confirm_test_evaluation=False,
        )

    mismatched_config = dict(config)
    mismatched_config["model"] = dict(config["model"])
    mismatched_config["model"]["image_size"] = 32
    mismatched_config_path = tmp_path / "mismatched-finalize.yaml"
    mismatched_config_path.write_text(
        yaml.safe_dump(mismatched_config, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(FinalizationError, match="byte-for-byte identical"):
        finalization_module.evaluate_and_bundle(
            mismatched_config_path,
            training_outputs.run_dir,
            confirm_test_evaluation=True,
        )

    best_checkpoint_path = training_outputs.run_dir / "best_model.pt"
    original_checkpoint_bytes = best_checkpoint_path.read_bytes()
    incompatible_checkpoint = torch.load(
        best_checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    incompatible_checkpoint["training_contract_sha256"] = "0" * 64
    torch.save(incompatible_checkpoint, best_checkpoint_path)
    try:
        with pytest.raises(FinalizationError, match="Best checkpoint is incompatible"):
            finalization_module.evaluate_and_bundle(
                config_path,
                training_outputs.run_dir,
                confirm_test_evaluation=True,
            )
    finally:
        best_checkpoint_path.write_bytes(original_checkpoint_bytes)

    outputs = finalization_module.evaluate_and_bundle(
        config_path,
        training_outputs.run_dir,
        confirm_test_evaluation=True,
    )

    assert outputs.test_metrics_path.is_file()
    assert set(BUNDLE_REQUIRED_FILES).issubset(
        {path.name for path in outputs.bundle_dir.iterdir() if path.is_file()}
    )
    test_metrics = json.loads(outputs.test_metrics_path.read_text(encoding="utf-8"))
    validation_metrics = json.loads(
        (outputs.bundle_dir / "validation_metrics.json").read_text(encoding="utf-8")
    )
    bundle_manifest = json.loads(
        (outputs.bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    prediction_manifest = json.loads(
        (outputs.test_predictions_dir / "prediction_manifest.json").read_text(encoding="utf-8")
    )
    bundle_training_manifest = json.loads(
        (outputs.bundle_dir / "training_manifest.json").read_text(encoding="utf-8")
    )
    assert test_metrics["image_count"] == 1
    assert validation_metrics["loss_name"] == "mean_binary_cross_entropy"
    assert validation_metrics["optimization_loss_name"] == "asymmetric"
    assert validation_metrics["loss"] == pytest.approx(validation_metrics["macro"]["log_loss"])
    assert test_metrics["loss_name"] == "mean_binary_cross_entropy"
    assert test_metrics["optimization_loss_name"] == "asymmetric"
    assert test_metrics["loss"] == pytest.approx(test_metrics["macro"]["log_loss"])
    assert test_metrics["optimization_loss"] != pytest.approx(test_metrics["loss"])
    assert all(
        values["threshold_source"] == "validation_frozen"
        for values in test_metrics["per_label"].values()
    )
    assert bundle_training_manifest["training_phase_test_split_evaluated"] is False
    assert bundle_training_manifest["final_test_evaluated_after_threshold_freeze"] is True
    model_sha256 = hashlib.sha256((outputs.bundle_dir / "model.pt").read_bytes()).hexdigest()
    assert bundle_manifest["model_artifact_sha256"] == model_sha256
    assert prediction_manifest["model_artifact_sha256"] == model_sha256
    assert (
        bundle_manifest["test_prediction_artifact"]["prediction_manifest_sha256"]
        == hashlib.sha256(
            (outputs.test_predictions_dir / "prediction_manifest.json").read_bytes()
        ).hexdigest()
    )
    assert set(bundle_manifest["test_prediction_artifact"]["file_sha256"]) == set(
        bundle_manifest["test_prediction_artifact"]["required_files"]
    )

    with pytest.raises(FinalizationError, match="not rerun"):
        finalization_module.evaluate_and_bundle(
            config_path,
            training_outputs.run_dir,
            confirm_test_evaluation=True,
        )

    predictions_path = outputs.test_predictions_dir / "predictions.csv"
    predictions_path.write_text(
        predictions_path.read_text(encoding="utf-8").replace("0.", "0.1", 1),
        encoding="utf-8",
    )
    with pytest.raises(BundleError, match="test-prediction checksum mismatch"):
        LocalModelBundle.load(outputs.bundle_dir, device="cpu")
