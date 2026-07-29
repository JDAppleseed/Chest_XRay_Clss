"""Evaluate a checksummed supervised detector on one locked manifest split."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from torch.utils.data import DataLoader

from cxr_poc.data.localization_dataset import (
    ChestXrayLocalizationDataset,
    detection_collate,
    load_localization_manifest_contract,
)
from cxr_poc.model.detection import load_supervised_localizer
from cxr_poc.model.detection_metrics import calculate_detection_metrics
from cxr_poc.model.detection_train import (
    DetectionTrainingError,
    collect_detection_predictions,
    load_detection_training_settings,
    resolve_detection_device,
)


def evaluate_bbox_detector(
    config_path: str | Path,
    checkpoint_path: str | Path,
    *,
    split: Literal["validation", "test"],
    output_path: str | Path,
    acknowledge_locked_test: bool = False,
    score_floor: float = 0.001,
) -> dict[str, Any]:
    """Evaluate validation or explicitly acknowledged locked-test annotations."""

    if split == "test" and not acknowledge_locked_test:
        raise DetectionTrainingError(
            "Test evaluation requires acknowledge_locked_test=True. Run it once only "
            "after model and thresholds are frozen."
        )
    if split not in {"validation", "test"}:
        raise DetectionTrainingError("Detector evaluation split must be validation or test.")
    settings = load_detection_training_settings(config_path)
    device = resolve_detection_device(settings.requested_device)
    contract = load_localization_manifest_contract(settings.localization_manifest_path)
    model, checkpoint, checkpoint_sha256 = load_supervised_localizer(
        checkpoint_path,
        device=device,
        score_threshold=score_floor,
    )
    if checkpoint["localization_manifest_sha256"] != contract.sha256:
        raise DetectionTrainingError(
            "Detector checkpoint was trained against a different localization manifest."
        )
    dataset = ChestXrayLocalizationDataset(
        contract,
        images_dir=settings.images_dir,
        split=split,
        image_size=int(checkpoint["image_size"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=settings.num_workers,
        collate_fn=detection_collate,
        persistent_workers=settings.num_workers > 0,
    )
    targets, predictions = collect_detection_predictions(model, loader, device)
    metrics = calculate_detection_metrics(
        targets,
        predictions,
        score_floor=score_floor,
    )
    report = {
        "schema_version": 1,
        "split": split,
        "locked_test_acknowledged": split == "test" and acknowledge_locked_test,
        "model_version": checkpoint["model_version"],
        "checkpoint_sha256": checkpoint_sha256,
        "localization_manifest_sha256": contract.sha256,
        "image_size": checkpoint["image_size"],
        "device": str(device),
        "metrics": metrics,
        "clinical_validation_status": "not_clinically_validated",
    }
    resolved_output = Path(output_path).expanduser().resolve()
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for detector evaluation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--score-floor", type=float, default=0.001)
    parser.add_argument("--acknowledge-locked-test", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        report = evaluate_bbox_detector(
            arguments.config,
            arguments.checkpoint,
            split=arguments.split,
            output_path=arguments.output,
            acknowledge_locked_test=arguments.acknowledge_locked_test,
            score_floor=arguments.score_floor,
        )
    except (DetectionTrainingError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Detector evaluation failed: {error}\n")
    macro = report["metrics"]["macro"]
    print(f"Split: {report['split']}")
    print(f"Macro AP50: {macro['ap_by_iou']['0.50']:.6f}")
    print(f"Macro mAP 50:95: {macro['mean_ap_50_95']:.6f}")
    print(f"Report: {Path(arguments.output).expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
