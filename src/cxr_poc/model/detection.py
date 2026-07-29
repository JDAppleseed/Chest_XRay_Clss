"""RetinaNet ResNet50-FPN construction and supervised localization inference."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from cxr_poc.data.localization_manifest import NIH_BBOX_LABELS

DETECTOR_ARCHITECTURE = "retinanet_resnet50_fpn"


class SupervisedDetection(BaseModel):
    """One trained detector output in original-image pixel coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label_index: int = Field(ge=1, le=len(NIH_BBOX_LABELS))
    label: str = Field(min_length=1)
    score: float = Field(ge=0, le=1)
    x_min: float = Field(ge=0)
    y_min: float = Field(ge=0)
    x_max: float = Field(gt=0)
    y_max: float = Field(gt=0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    method: Literal["supervised_retinanet_resnet50_fpn"] = "supervised_retinanet_resnet50_fpn"
    validation_status: Literal["trained_research_model_not_clinically_validated"] = (
        "trained_research_model_not_clinically_validated"
    )
    coordinate_space: Literal["original_image_pixels"] = "original_image_pixels"

    @model_validator(mode="after")
    def _validate_geometry_and_label(self) -> SupervisedDetection:
        if self.label != NIH_BBOX_LABELS[self.label_index - 1]:
            raise ValueError("Detection label and label index disagree.")
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("Detection box must enclose a positive area.")
        if self.x_max > self.image_width or self.y_max > self.image_height:
            raise ValueError("Detection box must remain inside the original image.")
        return self


class SupervisedLocalizationResult(BaseModel):
    """Versioned detector inference result with checkpoint provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    model_version: str = Field(min_length=1)
    architecture: Literal["retinanet_resnet50_fpn"] = DETECTOR_ARCHITECTURE
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    label_order: tuple[str, ...]
    score_threshold: float = Field(ge=0, le=1)
    candidates: tuple[SupervisedDetection, ...]
    limitation: Literal[
        "Research detector trained on the limited NIH eight-label bounding-box subset; "
        "not clinically validated."
    ] = (
        "Research detector trained on the limited NIH eight-label bounding-box subset; "
        "not clinically validated."
    )


def build_retinanet_resnet50_fpn(
    *,
    labels: Sequence[str] = NIH_BBOX_LABELS,
    image_size: int = 1024,
    imagenet_pretrained_backbone: bool,
    trainable_backbone_layers: int = 3,
    score_threshold: float = 0.001,
    detections_per_image: int = 300,
) -> nn.Module:
    """Build an eight-finding RetinaNet with a 1024-pixel FPN input contract."""

    if tuple(labels) != NIH_BBOX_LABELS:
        raise ValueError(f"Detector labels must be exactly {list(NIH_BBOX_LABELS)}.")
    if image_size != 1024:
        raise ValueError("The supervised NIH detector requires 1024-pixel inputs.")
    if not 0 <= trainable_backbone_layers <= 5:
        raise ValueError("trainable_backbone_layers must be between 0 and 5.")
    if not 0 <= score_threshold <= 1:
        raise ValueError("score_threshold must be in [0, 1].")
    if detections_per_image < 1:
        raise ValueError("detections_per_image must be positive.")
    backbone_weights = ResNet50_Weights.IMAGENET1K_V2 if imagenet_pretrained_backbone else None
    return retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=backbone_weights,
        # RetinaNet uses sigmoid focal loss and has no explicit background logit.
        # Dataset targets are converted from manifest indices 1..8 to model
        # indices 0..7.
        num_classes=len(labels),
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=image_size,
        max_size=image_size,
        score_thresh=score_threshold,
        detections_per_img=detections_per_image,
    )


def checkpoint_sidecar_path(checkpoint_path: str | Path) -> Path:
    """Return the unambiguous SHA-256 sidecar path for a detector checkpoint."""

    path = Path(checkpoint_path).expanduser().resolve()
    return path.with_name(f"{path.name}.sha256")


def sha256_file(path: str | Path) -> str:
    """Hash a checkpoint without loading untrusted pickle content."""

    resolved = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_detector_checkpoint(checkpoint_path: str | Path) -> tuple[Path, str]:
    """Require the detector checkpoint and explicit SHA-256 sidecar to agree."""

    resolved = Path(checkpoint_path).expanduser().resolve()
    sidecar = checkpoint_sidecar_path(resolved)
    for required in (resolved, sidecar):
        if not required.is_file():
            raise ValueError(f"Required detector checkpoint file is missing: {required}")
    actual = sha256_file(resolved)
    parts = sidecar.read_text(encoding="utf-8").split()
    if not parts or parts[0] != actual:
        raise ValueError("Detector checkpoint SHA-256 sidecar does not match checkpoint.")
    return resolved, actual


def load_supervised_localizer(
    checkpoint_path: str | Path,
    *,
    device: torch.device,
    score_threshold: float = 0.05,
) -> tuple[nn.Module, dict[str, Any], str]:
    """Load a checksummed, contract-validated RetinaNet research checkpoint."""

    resolved, checkpoint_sha256 = verify_detector_checkpoint(checkpoint_path)
    payload = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Detector checkpoint payload must be a mapping.")
    required_keys = {
        "schema_version",
        "architecture",
        "model_version",
        "label_order",
        "image_size",
        "model_state_dict",
        "localization_manifest_sha256",
    }
    missing = sorted(required_keys - set(payload))
    if missing:
        raise ValueError(f"Detector checkpoint is missing contract keys: {missing}")
    if payload["schema_version"] != 1:
        raise ValueError("Unsupported detector checkpoint schema version.")
    if payload["architecture"] != DETECTOR_ARCHITECTURE:
        raise ValueError("Unsupported detector architecture.")
    if tuple(payload["label_order"]) != NIH_BBOX_LABELS:
        raise ValueError("Detector checkpoint label order is incompatible.")
    image_size = payload["image_size"]
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size != 1024:
        raise ValueError("Detector checkpoint image size is invalid.")
    model = build_retinanet_resnet50_fpn(
        image_size=image_size,
        imagenet_pretrained_backbone=False,
        trainable_backbone_layers=int(payload.get("trainable_backbone_layers", 3)),
        score_threshold=score_threshold,
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, payload, checkpoint_sha256


def _prepare_image(image: Image.Image, image_size: int) -> torch.Tensor:
    rgb = image.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = TF.resize(
            rgb,
            [image_size, image_size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
    return TF.pil_to_tensor(rgb).to(dtype=torch.float32).div_(255.0)


def run_supervised_localizer(
    model: nn.Module,
    image: Image.Image,
    *,
    device: torch.device,
    model_version: str,
    checkpoint_sha256: str,
    image_size: int = 1024,
    score_threshold: float = 0.05,
) -> SupervisedLocalizationResult:
    """Run trained box inference and map outputs back to original pixels."""

    if not 0 <= score_threshold <= 1:
        raise ValueError("score_threshold must be in [0, 1].")
    original_width, original_height = image.size
    image_tensor = _prepare_image(image, image_size).to(device)
    model.eval()
    with torch.inference_mode():
        raw = model([image_tensor])
    if not isinstance(raw, list) or len(raw) != 1:
        raise RuntimeError("Detector must return exactly one image result.")
    detection = raw[0]
    boxes = detection["boxes"].detach().cpu()
    labels = detection["labels"].detach().cpu()
    scores = detection["scores"].detach().cpu()
    scale_x = original_width / image_size
    scale_y = original_height / image_size
    candidates: list[SupervisedDetection] = []
    for box, label_tensor, score_tensor in zip(boxes, labels, scores, strict=True):
        score = float(score_tensor)
        if score < score_threshold:
            continue
        model_label_index = int(label_tensor)
        if not 0 <= model_label_index < len(NIH_BBOX_LABELS):
            raise RuntimeError(f"Detector emitted out-of-contract label index {model_label_index}.")
        label_index = model_label_index + 1
        x_min = max(0.0, min(float(box[0]) * scale_x, original_width))
        y_min = max(0.0, min(float(box[1]) * scale_y, original_height))
        x_max = max(0.0, min(float(box[2]) * scale_x, original_width))
        y_max = max(0.0, min(float(box[3]) * scale_y, original_height))
        if x_min >= x_max or y_min >= y_max:
            continue
        candidates.append(
            SupervisedDetection(
                label_index=label_index,
                label=NIH_BBOX_LABELS[label_index - 1],
                score=score,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                image_width=original_width,
                image_height=original_height,
            )
        )
    return SupervisedLocalizationResult(
        model_version=model_version,
        checkpoint_sha256=checkpoint_sha256,
        label_order=NIH_BBOX_LABELS,
        score_threshold=score_threshold,
        candidates=tuple(candidates),
    )
