"""Run optional supervised localization and write separate research artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from cxr_poc.model.detection import (
    SupervisedLocalizationResult,
    load_supervised_localizer,
    run_supervised_localizer,
)
from cxr_poc.model.detection_train import resolve_detection_device


class DetectionArtifactError(ValueError):
    """Raised when optional supervised-detector artifacts cannot be produced."""


@dataclass(frozen=True)
class DetectionArtifacts:
    """Ignored local outputs from one explicitly requested detector run."""

    result: SupervisedLocalizationResult
    report_path: Path
    report_checksum_path: Path
    overlay_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_stem(value: str) -> str:
    if not value or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for character in value
    ):
        raise DetectionArtifactError("Detector artifact stem contains unsafe characters.")
    return value


def _render_overlay(
    image: Image.Image,
    result: SupervisedLocalizationResult,
    output_path: Path,
) -> None:
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    line_width = max(3, round(min(overlay.size) / 256))
    for candidate in result.candidates:
        box = (candidate.x_min, candidate.y_min, candidate.x_max, candidate.y_max)
        draw.rectangle(box, outline=(255, 0, 0), width=line_width)
        text = f"{candidate.label} {candidate.score:.3f}"
        text_box = draw.textbbox((candidate.x_min, candidate.y_min), text)
        draw.rectangle(text_box, fill=(255, 0, 0))
        draw.text((candidate.x_min, candidate.y_min), text, fill=(255, 255, 255))
    warning = "SUPERVISED RESEARCH DETECTOR - NOT CLINICALLY VALIDATED"
    warning_box = draw.textbbox((8, 8), warning)
    draw.rectangle(warning_box, fill=(170, 0, 0))
    draw.text((8, 8), warning, fill=(255, 255, 255))
    temporary = output_path.with_name(f".{output_path.name}.tmp.png")
    overlay.save(temporary, format="PNG")
    temporary.replace(output_path)


def create_supervised_detection_artifacts(
    *,
    checkpoint_path: str | Path,
    image_path: str | Path,
    output_dir: str | Path,
    artifact_stem: str,
    requested_device: str,
    score_threshold: float,
) -> DetectionArtifacts:
    """Run the explicit detector without modifying classifier or workflow records."""

    safe_stem = _safe_stem(artifact_stem)
    resolved_image = Path(image_path).expanduser().resolve()
    resolved_output_dir = Path(output_dir).expanduser().resolve()
    if not resolved_image.is_file():
        raise DetectionArtifactError(f"Detector input image does not exist: {resolved_image}")
    if not 0 <= score_threshold <= 1:
        raise DetectionArtifactError("Detector score threshold must be in [0, 1].")
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    try:
        device = resolve_detection_device(requested_device)
        model, checkpoint, checkpoint_sha256 = load_supervised_localizer(
            checkpoint_path,
            device=device,
            score_threshold=score_threshold,
        )
        with Image.open(resolved_image) as source:
            image = source.copy()
        result = run_supervised_localizer(
            model,
            image,
            device=device,
            model_version=str(checkpoint["model_version"]),
            checkpoint_sha256=checkpoint_sha256,
            image_size=int(checkpoint["image_size"]),
            score_threshold=score_threshold,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise DetectionArtifactError(f"Supervised detector failed: {error}") from error

    overlay_path = resolved_output_dir / f"{safe_stem}_retinanet_boxes.png"
    report_path = resolved_output_dir / f"{safe_stem}_retinanet_detections.json"
    report_checksum_path = report_path.with_name(f"{report_path.name}.sha256")
    _render_overlay(image, result, overlay_path)
    report = {
        "schema_version": 1,
        "artifact_type": "supervised_localization_research_result",
        "persisted_to_workflow_database": False,
        "source_image": {
            "filename": resolved_image.name,
            "sha256": _sha256(resolved_image),
            "width": image.width,
            "height": image.height,
        },
        "overlay": {
            "filename": overlay_path.name,
            "sha256": _sha256(overlay_path),
        },
        "device": str(device),
        "result": result.model_dump(mode="json"),
        "separation_notice": (
            "These are trained RetinaNet research detections. They are separate from "
            "weakly supervised CAM candidates and are not clinically validated."
        ),
    }
    temporary_report = report_path.with_name(f".{report_path.name}.tmp")
    temporary_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_report.replace(report_path)
    report_sha256 = _sha256(report_path)
    report_checksum_path.write_text(
        f"{report_sha256}  {report_path.name}\n",
        encoding="utf-8",
    )
    return DetectionArtifacts(
        result=result,
        report_path=report_path,
        report_checksum_path=report_checksum_path,
        overlay_path=overlay_path,
    )
