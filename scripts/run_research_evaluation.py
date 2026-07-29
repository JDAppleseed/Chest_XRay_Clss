"""Run the immutable classification, calibration, and subgroup evaluation suite."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from cxr_poc.evaluation.artifacts import EvaluationArtifactError
from cxr_poc.evaluation.runner import run_research_evaluation


def _artifacts_root() -> Path:
    return (Path(__file__).resolve().parents[1] / "artifacts").resolve()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/evaluations"),
    )
    parser.add_argument("--metadata-csv", type=Path)
    parser.add_argument("--threshold-source", default="validation_frozen")
    parser.add_argument(
        "--threshold-projection",
        choices=("strict", "nih-chestxray14"),
        default="strict",
        help=(
            "Keep exact label matching (strict), or safely project known NIH ChestX-ray14 "
            "thresholds onto an external artifact label subset."
        ),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260729)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--subgroup-min-images", type=int, default=100)
    parser.add_argument("--subgroup-min-patients", type=int, default=50)
    arguments = parser.parse_args(argv)

    thresholds_path = arguments.thresholds.expanduser().resolve()
    output_root = arguments.output_root.expanduser().resolve()
    if not thresholds_path.is_file():
        parser.error("--thresholds must be an existing JSON file.")
    if not output_root.is_relative_to(_artifacts_root()):
        parser.error("--output-root must remain under ignored artifacts/.")
    try:
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        if not isinstance(thresholds, dict):
            raise ValueError("thresholds JSON must contain an object.")
        outputs = run_research_evaluation(
            arguments.predictions,
            thresholds,
            output_root,
            threshold_source=arguments.threshold_source,
            threshold_projection=arguments.threshold_projection,
            metadata_csv=arguments.metadata_csv,
            bootstrap_replicates=arguments.bootstrap_replicates,
            bootstrap_seed=arguments.bootstrap_seed,
            confidence_level=arguments.confidence_level,
            calibration_bins=arguments.calibration_bins,
            subgroup_min_images=arguments.subgroup_min_images,
            subgroup_min_patients=arguments.subgroup_min_patients,
        )
    except (
        EvaluationArtifactError,
        ValidationError,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        parser.exit(2, f"Research evaluation failed: {error}\n")

    print(f"Evaluation ID: {outputs.evaluation_id}")
    print(f"Report: {outputs.report_path}")
    print(f"Evaluation manifest: {outputs.manifest_path}")
    print(f"Evaluation manifest SHA-256: {outputs.manifest_sha256}")
    print(f"Artifact index: {outputs.artifact_index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
