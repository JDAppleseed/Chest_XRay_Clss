"""Prepare a deterministic patient-complete subset from a full NIH download."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from cxr_poc.data.archive_subset import ArchiveSubsetError, prepare_archive_subset


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args(argv)

    try:
        provenance = prepare_archive_subset(
            arguments.config,
            arguments.dataset_root,
            overwrite=arguments.overwrite,
        )
    except (ArchiveSubsetError, OSError, pd.errors.ParserError) as error:
        parser.exit(2, f"Archive subset preparation failed: {error}\n")

    print(f"Prepared images: {provenance['selected_image_count']}")
    print(f"Unique patients: {provenance['selected_patient_count']}")
    print(f"Source metadata SHA-256: {provenance['source_metadata_sha256']}")
    print("Run scripts/build_manifest.py next; no split membership was assigned here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
