"""Create a verified backup archive for a training run before Pod termination."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cxr_poc.model.snapshot import SnapshotError, create_run_snapshot


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/backups"))
    parser.add_argument(
        "--require-final-bundle",
        action="store_true",
        help="Refuse to snapshot until final test metrics and the complete model bundle exist.",
    )
    arguments = parser.parse_args(argv)

    try:
        outputs = create_run_snapshot(
            arguments.run_dir,
            arguments.output_dir,
            require_final_bundle=arguments.require_final_bundle,
        )
    except (SnapshotError, OSError) as error:
        parser.exit(2, f"Snapshot failed: {error}\n")

    print(f"Archive: {outputs.archive_path}")
    print(f"SHA-256: {outputs.archive_sha256}")
    print(f"Checksum: {outputs.checksum_path}")
    print(f"Inventory: {outputs.manifest_path}")
    print("Copy this verified snapshot off RunPod before terminating storage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
