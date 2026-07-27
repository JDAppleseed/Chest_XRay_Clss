"""Download the complete NIH ChestX-ray14 Kaggle package to persistent RunPod storage."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import kagglehub

KAGGLE_HANDLE = "nih-chest-xrays/data"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=Path("/workspace"))
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/chest-xray14"))
    arguments = parser.parse_args(argv)

    workspace_root = arguments.workspace_root.expanduser().resolve()
    output_dir = arguments.output_dir.expanduser().resolve()
    if not output_dir.is_relative_to(workspace_root):
        parser.error(f"Dataset output must remain under persistent {workspace_root}.")
    if not workspace_root.is_dir():
        parser.error(f"Persistent workspace is unavailable: {workspace_root}")

    downloaded_path = Path(
        kagglehub.dataset_download(KAGGLE_HANDLE, output_dir=str(output_dir))
    ).resolve()
    source_record = {
        "schema_version": 1,
        "dataset": KAGGLE_HANDLE,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "downloaded_path": str(downloaded_path),
        "educational_only": True,
    }
    (output_dir / "download_source.json").write_text(
        json.dumps(source_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Full Kaggle dataset path: {downloaded_path}")
    print("Run the training preflight before any GPU smoke test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
