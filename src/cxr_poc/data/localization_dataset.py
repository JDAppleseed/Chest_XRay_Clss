"""Verified 1024-pixel object-detection dataset for NIH localization boxes."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from cxr_poc.data.localization_manifest import NIH_BBOX_LABELS
from cxr_poc.data.manifest import SPLIT_NAMES, ManifestError, assert_patient_isolation


@dataclass(frozen=True)
class LocalizationManifestContract:
    """Checksummed box manifest and provenance required for detector training."""

    frame: pd.DataFrame
    metadata: dict[str, Any]
    sha256: str
    manifest_path: Path
    label_order: tuple[str, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_localization_manifest_contract(
    manifest_path: str | Path,
    labels: Sequence[str] = NIH_BBOX_LABELS,
) -> LocalizationManifestContract:
    """Load box annotations only after schema, provenance, and sidecars agree."""

    resolved = Path(manifest_path).expanduser().resolve()
    metadata_path = resolved.with_suffix(".metadata.json")
    checksum_path = resolved.with_suffix(".sha256")
    for required in (resolved, metadata_path, checksum_path):
        if not required.is_file():
            raise ManifestError(f"Required localization manifest file is missing: {required}")

    actual_sha256 = _sha256(resolved)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sidecar_parts = checksum_path.read_text(encoding="utf-8").split()
    if metadata.get("manifest_sha256") != actual_sha256:
        raise ManifestError("Localization manifest checksum disagrees with metadata.")
    if not sidecar_parts or sidecar_parts[0] != actual_sha256:
        raise ManifestError("Localization manifest checksum disagrees with SHA-256 sidecar.")
    if tuple(metadata.get("label_order", [])) != tuple(labels):
        raise ManifestError("Detector label order disagrees with localization manifest.")

    frame = pd.read_csv(resolved, dtype={"patient_id": str}, keep_default_na=False)
    required_columns = {
        "manifest_version",
        "box_id",
        "split",
        "patient_id",
        "image_filename",
        "image_rel_path",
        "label",
        "label_index",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "image_width",
        "image_height",
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ManifestError(f"Localization manifest is missing columns: {missing}")
    if frame.empty:
        raise ManifestError("Localization manifest has no boxes.")
    if frame["box_id"].duplicated().any():
        raise ManifestError("Localization manifest contains duplicate box IDs.")
    if set(frame["split"]) != set(SPLIT_NAMES):
        raise ManifestError("Localization manifest must contain all three splits.")
    if set(frame["label"]) - set(labels):
        raise ManifestError("Localization manifest contains labels outside its contract.")

    expected_indices = {label: index + 1 for index, label in enumerate(labels)}
    invalid_indices = frame.apply(
        lambda row: int(row["label_index"]) != expected_indices[str(row["label"])],
        axis=1,
    )
    if invalid_indices.any():
        raise ManifestError("Localization manifest contains inconsistent label indices.")
    coordinate_columns = ["x_min", "y_min", "x_max", "y_max"]
    try:
        coordinates = frame[coordinate_columns].astype(float)
        widths = frame["image_width"].astype(int)
        heights = frame["image_height"].astype(int)
    except (TypeError, ValueError) as error:
        raise ManifestError("Localization manifest coordinates must be numeric.") from error
    finite_coordinates = coordinates.map(math.isfinite).all(axis=1)
    invalid_geometry = (
        ~finite_coordinates
        | (coordinates["x_min"] < 0)
        | (coordinates["y_min"] < 0)
        | (coordinates["x_min"] >= coordinates["x_max"])
        | (coordinates["y_min"] >= coordinates["y_max"])
        | (coordinates["x_max"] > widths)
        | (coordinates["y_max"] > heights)
    )
    if invalid_geometry.any():
        raise ManifestError("Localization manifest contains invalid box geometry.")

    patient_split = frame[["patient_id", "split"]].drop_duplicates()
    assert_patient_isolation(patient_split)
    per_image_split = frame.groupby("image_filename")["split"].nunique()
    if (per_image_split != 1).any():
        raise ManifestError("An annotated image occurs in more than one split.")
    for column in (
        "patient_id",
        "image_rel_path",
        "image_width",
        "image_height",
        "manifest_version",
    ):
        per_image_values = frame.groupby("image_filename")[column].nunique()
        if (per_image_values != 1).any():
            raise ManifestError(
                f"Localization manifest has inconsistent per-image values for {column}."
            )
    return LocalizationManifestContract(
        frame=frame,
        metadata=metadata,
        sha256=actual_sha256,
        manifest_path=resolved,
        label_order=tuple(labels),
    )


class ChestXrayLocalizationDataset(Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    """Return 1024-resolution radiographs and torchvision detection targets."""

    def __init__(
        self,
        contract: LocalizationManifestContract,
        *,
        images_dir: str | Path,
        split: str,
        image_size: int = 1024,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise ManifestError(f"Unknown localization split: {split}")
        if image_size != 1024:
            raise ManifestError("Supervised NIH localization requires 1024-pixel inputs.")
        frame = contract.frame[contract.frame["split"] == split].copy()
        if frame.empty:
            raise ManifestError(f"Localization split '{split}' contains no boxes.")
        self.groups = [
            group.reset_index(drop=True) for _, group in frame.groupby("image_filename", sort=True)
        ]
        self.images_dir = Path(images_dir).expanduser().resolve()
        if not self.images_dir.is_dir():
            raise ManifestError(f"Localization image directory does not exist: {self.images_dir}")
        self.image_size = image_size
        self.image_paths: list[Path] = []
        self.image_filenames: list[str] = []
        self.patient_ids: list[str] = []
        for group in self.groups:
            relative_path = str(group.iloc[0]["image_rel_path"])
            image_path = (self.images_dir / relative_path).resolve()
            if not image_path.is_relative_to(self.images_dir):
                raise ManifestError(f"Localization image path escapes image root: {relative_path}")
            if not image_path.is_file():
                raise ManifestError(f"Localization image is unavailable: {image_path}")
            if group["patient_id"].nunique() != 1:
                raise ManifestError("One localization image is assigned to multiple patients.")
            self.image_paths.append(image_path)
            self.image_filenames.append(str(group.iloc[0]["image_filename"]))
            self.patient_ids.append(str(group.iloc[0]["patient_id"]))

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        group = self.groups[index]
        with Image.open(self.image_paths[index]) as source:
            image = source.convert("RGB")
            source_width, source_height = image.size
            if (source_width, source_height) != (self.image_size, self.image_size):
                image = TF.resize(
                    image,
                    [self.image_size, self.image_size],
                    interpolation=InterpolationMode.BILINEAR,
                    antialias=True,
                )
            image_tensor = TF.pil_to_tensor(image).to(dtype=torch.float32).div_(255.0)

        scale_x = self.image_size / source_width
        scale_y = self.image_size / source_height
        boxes = torch.tensor(
            group[["x_min", "y_min", "x_max", "y_max"]].to_numpy(dtype="float32"),
            dtype=torch.float32,
        )
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y
        # RetinaNet uses independent sigmoid logits and therefore has no explicit
        # background logit. Convert the manifest's human-facing 1..8 indices to
        # torchvision RetinaNet's 0..7 class indices at this boundary.
        labels = torch.tensor(
            group["label_index"].to_numpy(dtype="int64") - 1,
            dtype=torch.int64,
        )
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros(len(group), dtype=torch.int64),
            "source_size": torch.tensor([source_height, source_width], dtype=torch.int64),
        }
        return image_tensor, target


def detection_collate(
    batch: Sequence[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Keep variable-length box targets as lists for torchvision detectors."""

    images, targets = zip(*batch, strict=True)
    return list(images), list(targets)
