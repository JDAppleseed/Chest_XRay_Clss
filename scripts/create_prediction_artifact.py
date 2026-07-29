"""Create a checksummed research prediction artifact from a per-image CSV."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from cxr_poc.evaluation.artifacts import EvaluationArtifactError, write_prediction_artifact


def _artifacts_root() -> Path:
    return (Path(__file__).resolve().parents[1] / "artifacts").resolve()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--labels-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--architecture", required=True)
    parser.add_argument(
        "--model-artifact-sha256",
        required=True,
        help="SHA-256 of the exact checkpoint or model artifact that produced the probabilities.",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test", "external_validation", "external_test"),
        required=True,
    )
    parser.add_argument("--source-manifest-sha256", required=True)
    arguments = parser.parse_args(argv)

    input_csv = arguments.input_csv.expanduser().resolve()
    labels_json = arguments.labels_json.expanduser().resolve()
    output_dir = arguments.output_dir.expanduser().resolve()
    if not input_csv.is_file() or not labels_json.is_file():
        parser.error("--input-csv and --labels-json must be existing files.")
    if not output_dir.is_relative_to(_artifacts_root()):
        parser.error("--output-dir must remain under ignored artifacts/.")
    try:
        labels = json.loads(labels_json.read_text(encoding="utf-8"))
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
            raise ValueError("labels JSON must contain a list of strings.")
        frame = pd.read_csv(input_csv, dtype={"image_filename": str, "patient_id": str})
        artifact = write_prediction_artifact(
            frame,
            output_dir,
            labels=labels,
            model_version=arguments.model_version,
            architecture=arguments.architecture,
            model_artifact_sha256=arguments.model_artifact_sha256,
            split=arguments.split,
            source_manifest_sha256=arguments.source_manifest_sha256,
        )
    except (
        EvaluationArtifactError,
        ValidationError,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        parser.exit(2, f"Prediction artifact creation failed: {error}\n")
    print(f"Prediction artifact: {artifact.directory}")
    print(f"Prediction manifest SHA-256: {artifact.manifest_sha256}")
    print(f"Images: {artifact.manifest.row_count}; patients: {artifact.manifest.patient_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
