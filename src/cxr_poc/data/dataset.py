"""PyTorch dataset backed by a validated, checksummed split manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from cxr_poc.data.manifest import SPLIT_NAMES, ManifestError, assert_patient_isolation

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASSIFICATION_PREPROCESSING_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ManifestContract:
    """Verified manifest content and provenance needed by training."""

    frame: pd.DataFrame
    metadata: dict[str, Any]
    sha256: str
    manifest_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classification_preprocessing_contract(image_size: int) -> dict[str, Any]:
    """Return the frozen inference-time image preprocessing contract."""

    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
        raise ValueError("Classification preprocessing image size must be positive.")
    return {
        "schema_version": CLASSIFICATION_PREPROCESSING_SCHEMA_VERSION,
        "source_color_mode": "grayscale_l",
        "resize": {
            "height": image_size,
            "width": image_size,
            "interpolation": "bilinear",
            "antialias": True,
        },
        "output_channels": 3,
        "tensor_scale": "uint8_to_unit_float",
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "standard_deviation": list(IMAGENET_STD),
        },
    }


def classification_preprocessing_sha256(image_size: int) -> str:
    """Content-address the frozen inference-time image preprocessing contract."""

    payload = json.dumps(
        classification_preprocessing_contract(image_size),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def load_manifest_contract(manifest_path: str | Path, labels: Sequence[str]) -> ManifestContract:
    """Load a manifest only after its metadata, checksum, and schema agree."""

    resolved_path = Path(manifest_path).expanduser().resolve()
    metadata_path = resolved_path.with_suffix(".metadata.json")
    checksum_path = resolved_path.with_suffix(".sha256")
    for required_path in (resolved_path, metadata_path, checksum_path):
        if not required_path.is_file():
            raise ManifestError(f"Required manifest file does not exist: {required_path}")

    actual_checksum = _sha256(resolved_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sidecar_checksum = checksum_path.read_text(encoding="utf-8").split(maxsplit=1)[0]
    if metadata.get("manifest_sha256") != actual_checksum:
        raise ManifestError("Manifest CSV checksum does not match its metadata JSON.")
    if sidecar_checksum != actual_checksum:
        raise ManifestError("Manifest CSV checksum does not match its SHA-256 sidecar.")
    if metadata.get("label_order") != list(labels):
        raise ManifestError("Configured label order does not match the manifest contract.")

    frame = pd.read_csv(resolved_path, dtype={"patient_id": str})
    target_columns = [f"target_{label}" for label in labels]
    required_columns = {
        "split",
        "patient_id",
        "image_filename",
        "image_rel_path",
        *target_columns,
    }
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ManifestError(f"Training manifest is missing columns: {missing_columns}")
    unexpected_splits = sorted(set(frame["split"]) - set(SPLIT_NAMES))
    if unexpected_splits:
        raise ManifestError(f"Training manifest contains invalid splits: {unexpected_splits}")
    if frame["image_filename"].duplicated().any():
        raise ManifestError("Training manifest contains duplicate image filenames.")
    if not frame[target_columns].isin([0, 1]).all().all():
        raise ManifestError("Training manifest target columns must contain only 0 or 1.")
    assert_patient_isolation(frame)

    return ManifestContract(
        frame=frame,
        metadata=metadata,
        sha256=actual_checksum,
        manifest_path=resolved_path,
    )


def build_image_transform(
    image_size: int,
    *,
    training: bool = False,
    rotation_degrees: float = 0.0,
    translate_fraction: float = 0.0,
    scale_range: tuple[float, float] = (1.0, 1.0),
    brightness: float = 0.0,
    contrast: float = 0.0,
) -> transforms.Compose:
    """Create split-specific preprocessing without laterality-changing flips."""

    preprocessing = classification_preprocessing_contract(image_size)
    resize = preprocessing["resize"]
    normalization = preprocessing["normalization"]
    operations: list[Any] = [
        transforms.Resize(
            (resize["height"], resize["width"]),
            interpolation=InterpolationMode.BILINEAR,
            antialias=resize["antialias"],
        )
    ]
    if training and (rotation_degrees > 0 or translate_fraction > 0 or scale_range != (1.0, 1.0)):
        operations.append(
            transforms.RandomAffine(
                degrees=rotation_degrees,
                translate=(translate_fraction, translate_fraction),
                scale=scale_range,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
        )
    if training and (brightness > 0 or contrast > 0):
        operations.append(
            transforms.ColorJitter(
                brightness=brightness,
                contrast=contrast,
            )
        )
    operations.extend(
        (
            transforms.Grayscale(num_output_channels=preprocessing["output_channels"]),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=normalization["mean"],
                std=normalization["standard_deviation"],
            ),
        )
    )
    return transforms.Compose(operations)


class ChestXrayManifestDataset(Dataset[dict[str, Any]]):
    """Load one manifest split as normalized three-channel tensors."""

    def __init__(
        self,
        contract: ManifestContract,
        *,
        images_dir: str | Path,
        split: str,
        labels: Sequence[str],
        image_size: int,
        training: bool = False,
        augmentation: dict[str, Any] | None = None,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise ManifestError(f"Unknown dataset split: {split}")
        self.frame = contract.frame[contract.frame["split"] == split].reset_index(drop=True)
        if self.frame.empty:
            raise ManifestError(f"Manifest split '{split}' contains no images.")

        self.images_dir = Path(images_dir).expanduser().resolve()
        if not self.images_dir.is_dir():
            raise ManifestError(f"Image directory does not exist: {self.images_dir}")
        self.labels = tuple(labels)
        self.target_columns = [f"target_{label}" for label in labels]
        augmentation = augmentation or {}
        self.transform = build_image_transform(
            image_size,
            training=training,
            rotation_degrees=float(augmentation.get("rotation_degrees", 0.0)),
            translate_fraction=float(augmentation.get("translate_fraction", 0.0)),
            scale_range=tuple(augmentation.get("scale_range", (1.0, 1.0))),
            brightness=float(augmentation.get("brightness", 0.0)),
            contrast=float(augmentation.get("contrast", 0.0)),
        )

        self.image_paths: list[Path] = []
        for relative_path in self.frame["image_rel_path"]:
            image_path = (self.images_dir / str(relative_path)).resolve()
            if not image_path.is_relative_to(self.images_dir):
                raise ManifestError(
                    f"Manifest image path escapes the configured image root: {relative_path}"
                )
            if not image_path.is_file():
                raise ManifestError(f"Manifest image is unavailable: {image_path}")
            self.image_paths.append(image_path)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        with Image.open(self.image_paths[index]) as source_image:
            image = self.transform(source_image.convert("L"))
        target = torch.tensor(row[self.target_columns].to_numpy(dtype="float32"))
        return {
            "image": image,
            "target": target,
            "image_filename": str(row["image_filename"]),
            "patient_id": str(row["patient_id"]),
        }
