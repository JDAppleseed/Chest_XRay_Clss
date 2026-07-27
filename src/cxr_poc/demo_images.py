"""Deterministic local X-ray assignment for the synthetic CLI demonstration."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from cxr_poc.database.repository import SYNTHETIC_ASSOCIATION_NOTICE

REQUIRED_MANIFEST_COLUMNS = {
    "manifest_version",
    "split",
    "patient_id",
    "image_filename",
    "view_position",
}


class DemoImageCatalogError(RuntimeError):
    """Raised when a safe local demonstration image cannot be assigned."""


class DemoImageAssignment(BaseModel):
    """Technical metadata for one synthetic subject's local demonstration image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    synthetic_patient_key: str = Field(pattern=r"^SYN-[0-9]{6}$")
    image_path: Path
    image_filename: str
    width_pixels: int = Field(ge=32, le=8192)
    height_pixels: int = Field(ge=32, le=8192)
    image_mode: str = Field(min_length=1, max_length=16)
    view_position: Literal["PA", "AP"]
    source_dataset: str = Field(min_length=1, max_length=128)
    source_group_id: str = Field(min_length=1, max_length=64)
    manifest_version: str = Field(min_length=1, max_length=32)
    manifest_split: Literal["train"]
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    association_notice: Literal[
        "Dataset image associated with a synthetic demonstration patient only."
    ] = SYNTHETIC_ASSOCIATION_NOTICE
    reference_labels_withheld: Literal[True] = True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _patient_sort_key(value: str) -> tuple[int, str]:
    return (int(value), value) if value.isdigit() else (2**31 - 1, value)


def assign_local_demo_image(
    *,
    synthetic_patient_key: str,
    manifest_path: Path,
    image_dir: Path,
    source_dataset: str,
    image_filename_override: str | None = None,
) -> DemoImageAssignment:
    """Map a synthetic subject to one local training-split image deterministically."""

    try:
        subject_number = int(synthetic_patient_key.removeprefix("SYN-"))
    except ValueError as error:
        raise DemoImageCatalogError("Synthetic patient key is invalid.") from error
    if subject_number < 1 or f"SYN-{subject_number:06d}" != synthetic_patient_key:
        raise DemoImageCatalogError("Synthetic patient key is invalid.")

    resolved_manifest = manifest_path.expanduser().resolve()
    resolved_image_dir = image_dir.expanduser().resolve()
    if not resolved_manifest.is_file():
        raise DemoImageCatalogError(f"Demo image manifest does not exist: {resolved_manifest}")
    if not resolved_image_dir.is_dir():
        raise DemoImageCatalogError(f"Demo image directory does not exist: {resolved_image_dir}")

    try:
        with resolved_manifest.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            missing = REQUIRED_MANIFEST_COLUMNS - set(reader.fieldnames or ())
            if missing:
                raise DemoImageCatalogError(
                    f"Demo image manifest is missing columns: {sorted(missing)}"
                )
            candidates = [
                row
                for row in reader
                if row["split"].strip().lower() == "train"
                and row["view_position"].strip().upper() in {"PA", "AP"}
            ]
    except (OSError, csv.Error) as error:
        raise DemoImageCatalogError(f"Could not read demo image manifest: {error}") from error

    candidates.sort(
        key=lambda row: (
            _patient_sort_key(row["patient_id"].strip()),
            row["image_filename"].strip(),
        )
    )
    unique_local_rows: list[dict[str, str]] = []
    seen_source_groups: set[str] = set()
    for row in candidates:
        source_group = row["patient_id"].strip()
        filename = row["image_filename"].strip()
        if (
            not source_group
            or not filename
            or filename != Path(filename).name
            or Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg"}
            or source_group in seen_source_groups
        ):
            continue
        image_path = (resolved_image_dir / filename).resolve()
        if not image_path.is_relative_to(resolved_image_dir) or not image_path.is_file():
            continue
        seen_source_groups.add(source_group)
        unique_local_rows.append(row)

    if not unique_local_rows:
        raise DemoImageCatalogError(
            "No readable local training-split X-rays were found in the configured catalog."
        )

    if image_filename_override is None:
        row = unique_local_rows[(subject_number - 1) % len(unique_local_rows)]
    else:
        if image_filename_override != Path(image_filename_override).name or Path(
            image_filename_override
        ).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise DemoImageCatalogError("Configured subject image override is invalid.")
        row = next(
            (
                candidate
                for candidate in candidates
                if candidate["image_filename"].strip() == image_filename_override
                and (resolved_image_dir / image_filename_override).resolve().is_file()
            ),
            None,
        )
        if row is None:
            raise DemoImageCatalogError(
                "Configured subject image override is not a readable training-split image: "
                f"{image_filename_override}"
            )
    image_path = (resolved_image_dir / row["image_filename"].strip()).resolve()
    try:
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
            image_mode = image.mode
    except (UnidentifiedImageError, OSError) as error:
        raise DemoImageCatalogError(f"Assigned X-ray is not readable: {image_path}") from error
    if not 32 <= width <= 8192 or not 32 <= height <= 8192:
        raise DemoImageCatalogError("Assigned X-ray dimensions must be between 32 and 8192 pixels.")

    return DemoImageAssignment(
        synthetic_patient_key=synthetic_patient_key,
        image_path=image_path,
        image_filename=image_path.name,
        width_pixels=width,
        height_pixels=height,
        image_mode=image_mode,
        view_position=row["view_position"].strip().upper(),
        source_dataset=source_dataset,
        source_group_id=row["patient_id"].strip(),
        manifest_version=row["manifest_version"].strip(),
        manifest_split="train",
        source_sha256=_sha256(image_path),
    )


def render_terminal_xray(
    image_path: Path,
    *,
    width: int,
    use_ansi_color: bool,
) -> tuple[str, ...]:
    """Render an actual local grayscale image with terminal-native characters."""

    render_width = max(24, min(width, 80))
    try:
        with Image.open(image_path) as source:
            grayscale = source.convert("L")
            if use_ansi_color:
                pixel_height = max(
                    2,
                    round(grayscale.height / grayscale.width * render_width),
                )
                if pixel_height % 2:
                    pixel_height += 1
                rendered = grayscale.resize(
                    (render_width, pixel_height),
                    Image.Resampling.LANCZOS,
                )
                lines: list[str] = []
                for y_position in range(0, pixel_height, 2):
                    pieces: list[str] = []
                    for x_position in range(render_width):
                        upper = rendered.getpixel((x_position, y_position))
                        lower = rendered.getpixel((x_position, y_position + 1))
                        pieces.append(
                            f"\x1b[38;2;{upper};{upper};{upper}m\x1b[48;2;{lower};{lower};{lower}m▀"
                        )
                    lines.append("".join(pieces) + "\x1b[0m")
                return tuple(lines)

            character_height = max(
                1,
                round(grayscale.height / grayscale.width * render_width * 0.5),
            )
            rendered = grayscale.resize(
                (render_width, character_height),
                Image.Resampling.LANCZOS,
            )
            ramp = " .:-=+*#%@"
            return tuple(
                "".join(
                    ramp[min(len(ramp) - 1, rendered.getpixel((x, y)) * len(ramp) // 256)]
                    for x in range(render_width)
                )
                for y in range(character_height)
            )
    except (UnidentifiedImageError, OSError) as error:
        raise DemoImageCatalogError(f"Could not render terminal X-ray: {image_path}") from error
