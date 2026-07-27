"""Evaluate the reserved test split once and create the final inference bundle."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cxr_poc.data.manifest import ManifestError
from cxr_poc.model.finalize import FinalizationError, evaluate_and_bundle
from cxr_poc.model.train import TrainingError


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--confirm-test-evaluation",
        action="store_true",
        help="Confirm that training choices and validation thresholds are frozen",
    )
    arguments = parser.parse_args(argv)

    try:
        outputs = evaluate_and_bundle(
            arguments.config,
            arguments.run_dir,
            confirm_test_evaluation=arguments.confirm_test_evaluation,
        )
    except (FinalizationError, ManifestError, TrainingError, OSError, ValueError) as error:
        parser.exit(2, f"Final evaluation failed: {error}\n")

    print(f"Test metrics: {outputs.test_metrics_path}")
    print(f"Model bundle: {outputs.bundle_dir}")
    print(f"Bundle manifest: {outputs.bundle_manifest_path}")
    print(f"Bundle manifest SHA-256: {outputs.bundle_manifest_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
