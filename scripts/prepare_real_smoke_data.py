"""Prepare a tiny real NIH-derived smoke set without downloading image archives."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import kagglehub
import pandas as pd
import requests
from PIL import Image

KAGGLE_HANDLE = "nih-chest-xrays/data"
KAGGLE_METADATA_FILE = "Data_Entry_2017.csv"
HF_DATASET = "shrinusn77/nih-chest-xray"
HF_CONFIG = "default"
HF_SPLIT = "train"
HF_FIRST_ROWS_URL = "https://datasets-server.huggingface.co/first-rows"
HF_DATASET_API_URL = f"https://huggingface.co/api/datasets/{HF_DATASET}"


class SmokeDataError(RuntimeError):
    """Raised when the real smoke subset cannot be prepared safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matching_metadata_rows(metadata: pd.DataFrame, mirror_row: dict[str, Any]) -> pd.DataFrame:
    labels = "|".join(mirror_row["label"])
    return metadata[
        (metadata["Patient ID"].astype(str) == str(mirror_row["Patient ID"]))
        & (metadata["Finding Labels"] == labels)
        & (metadata["Patient Age"] == mirror_row["Patient Age"])
        & (metadata["Patient Gender"] == mirror_row["Patient Gender"])
        & (metadata["View Position"] == mirror_row["View Position"])
    ]


def prepare_real_smoke_data(
    output_root: Path, *, sample_size: int, overwrite: bool = False
) -> dict[str, Any]:
    """Download metadata and a uniquely matched real-image smoke subset."""

    if sample_size < 3:
        raise SmokeDataError("sample_size must be at least 3 for patient-isolated splits.")

    output_root = output_root.resolve()
    images_dir = output_root / "images"
    metadata_output = output_root / KAGGLE_METADATA_FILE
    provenance_output = output_root / "smoke_source.json"
    if not overwrite and (metadata_output.exists() or provenance_output.exists()):
        raise SmokeDataError(
            f"Refusing to overwrite existing smoke metadata under {output_root}; "
            "pass --overwrite to rebuild it explicitly."
        )

    metadata_download_dir = output_root / "kaggle_metadata"
    downloaded_metadata = Path(
        kagglehub.dataset_download(
            KAGGLE_HANDLE,
            path=KAGGLE_METADATA_FILE,
            output_dir=str(metadata_download_dir),
        )
    ).resolve()
    metadata = pd.read_csv(downloaded_metadata)

    session = requests.Session()
    rows_response = session.get(
        HF_FIRST_ROWS_URL,
        params={"dataset": HF_DATASET, "config": HF_CONFIG, "split": HF_SPLIT},
        timeout=60,
    )
    rows_response.raise_for_status()
    mirror_payload = rows_response.json()
    if "rows" not in mirror_payload:
        raise SmokeDataError(f"Mirror row API did not return rows: {mirror_payload.get('error')}")

    dataset_response = session.get(HF_DATASET_API_URL, timeout=30)
    dataset_response.raise_for_status()
    mirror_revision = dataset_response.json().get("sha")

    selected: list[tuple[dict[str, Any], pd.Series]] = []
    selected_patients: set[str] = set()
    for item in mirror_payload["rows"]:
        mirror_row = item["row"]
        patient_id = str(mirror_row["Patient ID"])
        if patient_id in selected_patients:
            continue
        candidates = _matching_metadata_rows(metadata, mirror_row)
        if len(candidates) != 1:
            continue
        selected.append((item, candidates.iloc[0]))
        selected_patients.add(patient_id)
        if len(selected) == sample_size:
            break

    if len(selected) < sample_size:
        raise SmokeDataError(
            f"Only {len(selected)} uniquely matched rows were available; requested {sample_size}."
        )

    images_dir.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    for item, metadata_row in selected:
        image_url = item["row"]["image"]["src"]
        image_response = session.get(image_url, timeout=60)
        image_response.raise_for_status()
        filename = str(metadata_row["Image Index"])
        image_path = images_dir / filename
        if image_path.exists() and not overwrite:
            raise SmokeDataError(f"Refusing to overwrite existing image: {image_path}")
        with Image.open(io.BytesIO(image_response.content)) as image:
            image.convert("L").save(image_path, format="PNG")

        output_row = metadata_row.to_dict()
        output_row["Source Dataset"] = HF_DATASET
        output_row["Source Split"] = HF_SPLIT
        output_row["Source Row"] = int(item["row_idx"])
        output_rows.append(output_row)
        source_records.append(
            {
                "image_filename": filename,
                "patient_id": str(metadata_row["Patient ID"]),
                "source_row": int(item["row_idx"]),
            }
        )

    output_frame = pd.DataFrame(output_rows)
    output_frame.to_csv(metadata_output, index=False, lineterminator="\n")
    provenance = {
        "schema_version": 1,
        "educational_only": True,
        "image_count": len(output_frame),
        "patient_count": int(output_frame["Patient ID"].nunique()),
        "kaggle_dataset": KAGGLE_HANDLE,
        "kaggle_metadata_file": KAGGLE_METADATA_FILE,
        "kaggle_metadata_sha256": _sha256(downloaded_metadata),
        "mirror_dataset": HF_DATASET,
        "mirror_revision": mirror_revision,
        "mirror_config": HF_CONFIG,
        "mirror_split": HF_SPLIT,
        "source_records": source_records,
        "pixel_provenance_note": (
            "Images are NIH-derived mirror representations decoded and re-saved as grayscale PNG; "
            "they are not byte-identical copies of the official NIH archive files."
        ),
    }
    provenance_output.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return provenance


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--sample-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args(argv)

    try:
        provenance = prepare_real_smoke_data(
            arguments.output_root,
            sample_size=arguments.sample_size,
            overwrite=arguments.overwrite,
        )
    except (SmokeDataError, OSError, requests.RequestException) as error:
        parser.exit(2, f"Smoke-data preparation failed: {error}\n")

    print(f"Prepared {provenance['image_count']} real NIH-derived images.")
    print(f"Unique NIH patient IDs: {provenance['patient_count']}")
    print(f"Output root: {arguments.output_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
