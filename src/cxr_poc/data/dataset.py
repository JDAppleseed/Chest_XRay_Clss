"""PyTorch dataset backed by a validated, checksummed split manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from cxr_poc.data.manifest import SPLIT_NAMES, ManifestError, assert_patient_isolation

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def build_image_transform(image_size: int) -> transforms.Compose:
    """Create deterministic ImageNet preprocessing without laterality-changing flips."""

    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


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
        self.transform = build_image_transform(image_size)

        self.image_paths: list[Path] = []
        for relative_path in self.frame["image_rel_path"]:
            image_path = (self.images_dir / str(relative_path)).resolve()
            if not image_path.is_relative_to(self.images_dir):
                raise ManifestError(f"Manifest image path escapes the configured image root: {relative_path}")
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
