"""Adapt an already-local CheXpert CSV for external classification evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cxr_poc.evaluation.artifacts import EvaluationArtifactError
from cxr_poc.evaluation.external import build_chexpert_external_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Local directory against which paths in the CheXpert CSV resolve",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("external_validation", "external_test"),
        required=True,
    )
    parser.add_argument(
        "--uncertain-policy",
        choices=("exclude_rows", "negative", "positive"),
        default="exclude_rows",
    )
    parser.add_argument(
        "--missing-policy",
        choices=("exclude_rows", "negative"),
        default="negative",
    )
    parser.add_argument("--skip-image-verification", action="store_true")
    arguments = parser.parse_args(argv)

    artifacts_root = (Path(__file__).resolve().parents[1] / "artifacts").resolve()
    output_dir = arguments.output_dir.expanduser().resolve()
    if not output_dir.is_relative_to(artifacts_root):
        parser.error("--output-dir must remain under ignored artifacts/.")
    try:
        artifact = build_chexpert_external_manifest(
            arguments.csv,
            arguments.dataset_root,
            output_dir,
            split=arguments.split,
            uncertain_policy=arguments.uncertain_policy,
            missing_policy=arguments.missing_policy,
            verify_images=not arguments.skip_image_verification,
        )
    except (EvaluationArtifactError, OSError, ValueError) as error:
        parser.exit(2, f"CheXpert adapter failed: {error}\n")
    print(f"External manifest: {artifact.directory}")
    print(f"Adapter manifest SHA-256: {artifact.manifest_sha256}")
    print(f"Images: {artifact.manifest.image_count}; patients: {artifact.manifest.patient_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
