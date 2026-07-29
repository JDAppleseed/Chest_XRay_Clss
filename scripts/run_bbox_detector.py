#!/usr/bin/env python3
"""Run checksummed supervised box inference and optionally render a red overlay."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from PIL import Image, ImageDraw

from cxr_poc.model.detection import (
    load_supervised_localizer,
    run_supervised_localizer,
)
from cxr_poc.model.detection_train import (
    DetectionTrainingError,
    resolve_detection_device,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _render_overlay(
    source: Image.Image,
    result: dict[str, object],
    output_path: Path,
) -> None:
    overlay = source.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    line_width = max(3, round(min(overlay.size) / 256))
    candidates = result["candidates"]
    if not isinstance(candidates, list):
        raise ValueError("Serialized candidates must be a list.")
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        box = (
            float(candidate["x_min"]),
            float(candidate["y_min"]),
            float(candidate["x_max"]),
            float(candidate["y_max"]),
        )
        draw.rectangle(box, outline=(255, 0, 0), width=line_width)
        label = f"{candidate['label']} {float(candidate['score']):.3f}"
        text_box = draw.textbbox((box[0], box[1]), label)
        draw.rectangle(text_box, fill=(255, 0, 0))
        draw.text((box[0], box[1]), label, fill=(255, 255, 255))
    warning = "RESEARCH RETINANET BOXES - NOT CLINICALLY VALIDATED"
    warning_box = draw.textbbox((8, 8), warning)
    draw.rectangle(warning_box, fill=(170, 0, 0))
    draw.text((8, 8), warning, fill=(255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for supervised detector inference."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--overlay", type=Path)
    arguments = parser.parse_args(argv)
    try:
        image_path = arguments.image.expanduser().resolve()
        if not image_path.is_file():
            raise ValueError(f"Input image does not exist: {image_path}")
        device = resolve_detection_device(arguments.device)
        model, checkpoint, checkpoint_sha256 = load_supervised_localizer(
            arguments.checkpoint,
            device=device,
            score_threshold=arguments.score_threshold,
        )
        with Image.open(image_path) as source:
            image = source.copy()
        result = run_supervised_localizer(
            model,
            image,
            device=device,
            model_version=str(checkpoint["model_version"]),
            checkpoint_sha256=checkpoint_sha256,
            image_size=int(checkpoint["image_size"]),
            score_threshold=arguments.score_threshold,
        )
        serialized = result.model_dump(mode="json")
        report = {
            "input_image_filename": image_path.name,
            "input_image_sha256": _sha256(image_path),
            "device": str(device),
            **serialized,
        }
        output_json = arguments.output_json.expanduser().resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if arguments.overlay is not None:
            _render_overlay(
                image,
                serialized,
                arguments.overlay.expanduser().resolve(),
            )
    except (DetectionTrainingError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Supervised localization failed: {error}\n")
    print(f"Detections: {len(result.candidates)}")
    print(f"Result: {output_json}")
    if arguments.overlay is not None:
        print(f"Overlay: {arguments.overlay.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
