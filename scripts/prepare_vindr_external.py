"""Adapt already-local VinDr-CXR boxes for external localization evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cxr_poc.evaluation.artifacts import EvaluationArtifactError
from cxr_poc.evaluation.external import build_vindr_external_localization_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-csv", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("external_validation", "external_test"),
        required=True,
    )
    parser.add_argument("--image-extension", default=".dicom")
    parser.add_argument(
        "--patient-map-csv",
        type=Path,
        help="Optional local image_id,patient_id map when provenance permits it",
    )
    parser.add_argument("--skip-image-verification", action="store_true")
    arguments = parser.parse_args(argv)

    artifacts_root = (Path(__file__).resolve().parents[1] / "artifacts").resolve()
    output_dir = arguments.output_dir.expanduser().resolve()
    if not output_dir.is_relative_to(artifacts_root):
        parser.error("--output-dir must remain under ignored artifacts/.")
    try:
        artifact = build_vindr_external_localization_manifest(
            arguments.annotations_csv,
            arguments.images_dir,
            output_dir,
            split=arguments.split,
            image_extension=arguments.image_extension,
            patient_map_csv=arguments.patient_map_csv,
            verify_images=not arguments.skip_image_verification,
        )
    except (EvaluationArtifactError, OSError, ValueError) as error:
        parser.exit(2, f"VinDr-CXR adapter failed: {error}\n")
    print(f"External localization manifest: {artifact.directory}")
    print(f"Adapter manifest SHA-256: {artifact.manifest_sha256}")
    print(
        f"Images: {artifact.manifest.image_count}; "
        f"patient isolation: {artifact.manifest.patient_isolation_status}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
