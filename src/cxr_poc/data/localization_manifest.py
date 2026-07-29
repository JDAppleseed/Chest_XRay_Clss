"""Fail-closed NIH ChestX-ray14 bounding-box manifest construction."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image

from cxr_poc.data.manifest import SPLIT_NAMES, ManifestError, assert_patient_isolation

NIH_BBOX_LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
)
NIH_BBOX_LABEL_ALIASES = {"Infiltrate": "Infiltration"}


@dataclass(frozen=True)
class LocalizationManifestSettings:
    """Validated inputs for a versioned localization annotation manifest."""

    config_path: Path
    bbox_csv: Path
    source_metadata_csv: Path
    classification_manifest: Path
    images_dir: Path
    manifests_dir: Path
    version: int
    expected_image_width: int
    expected_image_height: int
    labels: tuple[str, ...]
    label_aliases: dict[str, str]


@dataclass(frozen=True)
class LocalizationManifestOutputs:
    """Paths and identity of a generated localization manifest."""

    manifest_path: Path
    metadata_path: Path
    checksum_path: Path
    manifest_sha256: str
    box_count: int
    image_count: int
    patient_count: int


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManifestError(f"Configuration section '{name}' must be a mapping.")
    return value


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"Configuration value '{name}' must be a non-empty string.")
    return value.strip()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ManifestError(f"Configuration value '{name}' must be a positive integer.")
    return value


def _resolve_path(value: Any, name: str, project_root: Path) -> Path:
    path = Path(_require_string(value, name)).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


def load_localization_manifest_settings(
    config_path: str | Path,
) -> LocalizationManifestSettings:
    """Load the dedicated localization manifest contract from YAML."""

    resolved_config = Path(config_path).expanduser().resolve()
    if not resolved_config.is_file():
        raise ManifestError(f"Configuration file does not exist: {resolved_config}")
    config = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
    config = _require_mapping(config, "root")
    paths = _require_mapping(config.get("paths"), "paths")
    localization = _require_mapping(config.get("localization"), "localization")
    project_root = resolved_config.parent.parent

    labels_value = localization.get("labels")
    if not isinstance(labels_value, list):
        raise ManifestError("Configuration value 'localization.labels' must be a list.")
    labels = tuple(_require_string(label, "localization.labels[]") for label in labels_value)
    if labels != NIH_BBOX_LABELS:
        raise ManifestError(
            f"The NIH supervised localization label order must be exactly {list(NIH_BBOX_LABELS)}."
        )

    aliases_value = localization.get("source_label_aliases")
    aliases_mapping = _require_mapping(aliases_value, "localization.source_label_aliases")
    aliases = {
        _require_string(source, "localization.source_label_aliases key"): _require_string(
            target, "localization.source_label_aliases value"
        )
        for source, target in aliases_mapping.items()
    }
    if aliases != NIH_BBOX_LABEL_ALIASES:
        raise ManifestError(
            "The NIH source-label alias must be exactly {'Infiltrate': 'Infiltration'}."
        )
    expected_width = _positive_int(
        localization.get("expected_image_width"),
        "localization.expected_image_width",
    )
    expected_height = _positive_int(
        localization.get("expected_image_height"),
        "localization.expected_image_height",
    )
    if (expected_width, expected_height) != (1024, 1024):
        raise ManifestError("The NIH supervised localization contract requires 1024x1024 PNGs.")

    return LocalizationManifestSettings(
        config_path=resolved_config,
        bbox_csv=_resolve_path(paths.get("bbox_csv"), "paths.bbox_csv", project_root),
        source_metadata_csv=_resolve_path(
            paths.get("metadata_csv"), "paths.metadata_csv", project_root
        ),
        classification_manifest=_resolve_path(
            paths.get("classification_manifest"),
            "paths.classification_manifest",
            project_root,
        ),
        images_dir=_resolve_path(paths.get("images_dir"), "paths.images_dir", project_root),
        manifests_dir=_resolve_path(
            paths.get("localization_manifests_dir"),
            "paths.localization_manifests_dir",
            project_root,
        ),
        version=_positive_int(
            localization.get("manifest_version"),
            "localization.manifest_version",
        ),
        expected_image_width=expected_width,
        expected_image_height=expected_height,
        labels=labels,
        label_aliases=aliases,
    )


def _read_verified_classification_manifest(path: Path) -> tuple[pd.DataFrame, str]:
    """Read the patient split only after both checksum sidecars verify."""

    metadata_path = path.with_suffix(".metadata.json")
    checksum_path = path.with_suffix(".sha256")
    for required in (path, metadata_path, checksum_path):
        if not required.is_file():
            raise ManifestError(f"Required classification manifest file is missing: {required}")

    actual_sha256 = _sha256_file(path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checksum_parts = checksum_path.read_text(encoding="utf-8").split()
    if metadata.get("manifest_sha256") != actual_sha256:
        raise ManifestError("Classification manifest checksum disagrees with metadata.")
    if not checksum_parts or checksum_parts[0] != actual_sha256:
        raise ManifestError("Classification manifest checksum disagrees with SHA-256 sidecar.")

    frame = pd.read_csv(path, dtype={"patient_id": str}, keep_default_na=False)
    required_columns = {
        "split",
        "patient_id",
        "image_filename",
        "image_rel_path",
        "finding_labels",
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ManifestError(f"Classification manifest is missing columns: {missing}")
    if frame["image_filename"].duplicated().any():
        raise ManifestError("Classification manifest has duplicate image filenames.")
    if set(frame["split"]) != set(SPLIT_NAMES):
        raise ManifestError("Classification manifest must contain train, validation, and test.")
    assert_patient_isolation(frame)
    return frame, actual_sha256


def _index_images(images_dir: Path, filenames: set[str]) -> dict[str, Path]:
    if not images_dir.is_dir():
        raise ManifestError(f"Configured image directory does not exist: {images_dir}")
    matches: dict[str, list[Path]] = {filename: [] for filename in filenames}
    for directory, child_directories, child_filenames in os.walk(images_dir):
        child_directories.sort()
        child_filenames.sort()
        for filename in child_filenames:
            if filename in matches:
                matches[filename].append(Path(directory) / filename)
    missing = sorted(filename for filename, paths in matches.items() if not paths)
    if missing:
        raise ManifestError(
            f"{len(missing)} annotated image(s) are missing; examples: {missing[:5]}"
        )
    ambiguous = sorted(filename for filename, paths in matches.items() if len(paths) != 1)
    if ambiguous:
        raise ManifestError(f"Annotated image filenames are ambiguous: {ambiguous[:5]}")
    return {filename: paths[0] for filename, paths in matches.items()}


def _read_source_annotations(
    settings: LocalizationManifestSettings,
) -> tuple[pd.DataFrame, str, str]:
    if not settings.bbox_csv.is_file():
        raise ManifestError(f"Bounding-box CSV does not exist: {settings.bbox_csv}")
    if not settings.source_metadata_csv.is_file():
        raise ManifestError(
            f"NIH source metadata CSV does not exist: {settings.source_metadata_csv}"
        )

    bbox = pd.read_csv(settings.bbox_csv, dtype=str, keep_default_na=False)
    bbox_columns = ("Image Index", "Finding Label", "Bbox [x", "y", "w", "h]")
    missing_bbox_columns = sorted(set(bbox_columns) - set(bbox.columns))
    if missing_bbox_columns:
        raise ManifestError(f"Bounding-box CSV is missing columns: {missing_bbox_columns}")
    if bbox.empty:
        raise ManifestError("Bounding-box CSV contains no annotations.")
    bbox = bbox.loc[:, list(bbox_columns)].copy()
    bbox.columns = ("image_filename", "source_label", "x", "y", "width", "height")
    bbox["source_row"] = range(2, len(bbox) + 2)

    unsafe_filenames = bbox["image_filename"].map(
        lambda value: (
            not value
            or Path(value).name != value
            or "/" in value
            or "\\" in value
            or Path(value).suffix.lower() != ".png"
        )
    )
    if unsafe_filenames.any():
        rows = bbox.loc[unsafe_filenames, "source_row"].head().tolist()
        raise ManifestError(f"Unsafe image filename in bounding-box CSV row(s): {rows}")

    bbox["label"] = bbox["source_label"].replace(settings.label_aliases)
    unknown_labels = sorted(set(bbox["label"]) - set(settings.labels))
    if unknown_labels:
        raise ManifestError(f"Bounding-box CSV contains unsupported labels: {unknown_labels}")
    accepted_source_labels = set(settings.labels) | set(settings.label_aliases)
    unexpected_source_labels = sorted(set(bbox["source_label"]) - accepted_source_labels)
    if unexpected_source_labels:
        raise ManifestError(
            f"Bounding-box CSV contains unexpected source labels: {unexpected_source_labels}"
        )

    for column in ("x", "y", "width", "height"):
        bbox[column] = pd.to_numeric(bbox[column], errors="coerce")
    finite_coordinates = bbox[["x", "y", "width", "height"]].map(
        lambda value: bool(math.isfinite(value))
    )
    invalid_numeric = ~finite_coordinates.all(axis=1)
    invalid_geometry = (
        (bbox["x"] < 0) | (bbox["y"] < 0) | (bbox["width"] <= 0) | (bbox["height"] <= 0)
    )
    if invalid_numeric.any() or invalid_geometry.any():
        rows = bbox.loc[invalid_numeric | invalid_geometry, "source_row"].head().tolist()
        raise ManifestError(f"Invalid bounding-box geometry in source row(s): {rows}")
    duplicate_boxes = bbox.duplicated(
        subset=["image_filename", "source_label", "x", "y", "width", "height"],
        keep=False,
    )
    if duplicate_boxes.any():
        rows = bbox.loc[duplicate_boxes, "source_row"].head().tolist()
        raise ManifestError(f"Duplicate source bounding box in row(s): {rows}")

    source_metadata = pd.read_csv(
        settings.source_metadata_csv,
        dtype={"Patient ID": str},
        keep_default_na=False,
    )
    required_metadata_columns = {"Image Index", "Patient ID", "Finding Labels"}
    missing_metadata = sorted(required_metadata_columns - set(source_metadata.columns))
    if missing_metadata:
        raise ManifestError(f"NIH metadata CSV is missing columns: {missing_metadata}")
    if source_metadata["Image Index"].duplicated().any():
        raise ManifestError("NIH metadata CSV contains duplicate image filenames.")
    metadata_subset = source_metadata[["Image Index", "Patient ID", "Finding Labels"]].rename(
        columns={
            "Image Index": "image_filename",
            "Patient ID": "source_patient_id",
            "Finding Labels": "source_finding_labels",
        }
    )
    try:
        joined = bbox.merge(
            metadata_subset,
            on="image_filename",
            how="left",
            validate="many_to_one",
        )
    except pd.errors.MergeError as error:
        raise ManifestError(f"Unable to join NIH bounding boxes to metadata: {error}") from error
    missing_metadata_rows = joined["source_patient_id"].isna() | joined["source_patient_id"].eq("")
    if missing_metadata_rows.any():
        examples = joined.loc[missing_metadata_rows, "image_filename"].head().tolist()
        raise ManifestError(f"Annotated images are absent from NIH metadata: {examples}")

    mismatched_label = ~joined.apply(
        lambda row: row["label"] in str(row["source_finding_labels"]).split("|"),
        axis=1,
    )
    if mismatched_label.any():
        rows = joined.loc[mismatched_label, "source_row"].head().tolist()
        raise ManifestError(
            f"Bounding-box labels must agree with NIH image-level labels; source row(s): {rows}"
        )
    return (
        joined,
        _sha256_file(settings.bbox_csv),
        _sha256_file(settings.source_metadata_csv),
    )


def _split_summary(frame: pd.DataFrame, labels: Sequence[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split in SPLIT_NAMES:
        subset = frame[frame["split"] == split]
        entry: dict[str, Any] = {
            "box_count": int(len(subset)),
            "image_count": int(subset["image_filename"].nunique()),
            "patient_count": int(subset["patient_id"].nunique()),
        }
        if split == "test":
            entry["label_statistics_withheld"] = True
        else:
            entry["box_count_by_label"] = {
                label: int((subset["label"] == label).sum()) for label in labels
            }
        summary[split] = entry
    return summary


def build_localization_manifest(
    config_path: str | Path,
    *,
    overwrite: bool = False,
) -> LocalizationManifestOutputs:
    """Validate NIH boxes and bind them to the checksummed patient split."""

    settings = load_localization_manifest_settings(config_path)
    source, bbox_sha256, source_metadata_sha256 = _read_source_annotations(settings)
    classification, classification_sha256 = _read_verified_classification_manifest(
        settings.classification_manifest
    )
    split_columns = classification[
        ["image_filename", "patient_id", "split", "image_rel_path", "finding_labels"]
    ]
    try:
        frame = source.merge(
            split_columns,
            on="image_filename",
            how="left",
            validate="many_to_one",
        )
    except pd.errors.MergeError as error:
        raise ManifestError(f"Unable to bind localization annotations to split: {error}") from error
    missing_split = frame["split"].isna() | frame["split"].eq("")
    if missing_split.any():
        examples = frame.loc[missing_split, "image_filename"].head().tolist()
        raise ManifestError(f"Annotated images are absent from classification manifest: {examples}")
    patient_mismatch = frame["source_patient_id"] != frame["patient_id"]
    if patient_mismatch.any():
        examples = frame.loc[patient_mismatch, "image_filename"].head().tolist()
        raise ManifestError(f"Patient IDs disagree between source and split manifest: {examples}")
    label_mismatch = ~frame.apply(
        lambda row: row["label"] in str(row["finding_labels"]).split("|"),
        axis=1,
    )
    if label_mismatch.any():
        examples = frame.loc[label_mismatch, "image_filename"].head().tolist()
        raise ManifestError(
            f"Localization labels disagree with classification manifest: {examples}"
        )

    image_paths = _index_images(settings.images_dir, set(frame["image_filename"]))
    relative_paths: dict[str, str] = {}
    dimensions: dict[str, tuple[int, int]] = {}
    for filename, image_path in image_paths.items():
        resolved_path = image_path.resolve()
        if not resolved_path.is_relative_to(settings.images_dir):
            raise ManifestError(f"Annotated image escapes configured image root: {filename}")
        with Image.open(resolved_path) as image:
            dimensions[filename] = image.size
        if dimensions[filename] != (
            settings.expected_image_width,
            settings.expected_image_height,
        ):
            raise ManifestError(
                f"Annotated image {filename} has dimensions {dimensions[filename]}, expected "
                f"{settings.expected_image_width}x{settings.expected_image_height}."
            )
        relative_paths[filename] = resolved_path.relative_to(settings.images_dir).as_posix()
    frame["image_rel_path"] = frame["image_filename"].map(relative_paths)
    frame["image_width"] = settings.expected_image_width
    frame["image_height"] = settings.expected_image_height
    frame["x_min"] = frame["x"]
    frame["y_min"] = frame["y"]
    frame["x_max"] = frame["x"] + frame["width"]
    frame["y_max"] = frame["y"] + frame["height"]
    outside_image = (frame["x_max"] > frame["image_width"]) | (
        frame["y_max"] > frame["image_height"]
    )
    if outside_image.any():
        rows = frame.loc[outside_image, "source_row"].head().tolist()
        raise ManifestError(f"Bounding box extends outside image in source row(s): {rows}")

    if set(frame["split"]) != set(SPLIT_NAMES):
        raise ManifestError("Localization annotations must occur in all three patient splits.")
    patient_split_frame = frame[["patient_id", "split"]].drop_duplicates()
    assert_patient_isolation(patient_split_frame)
    if set(frame["label"]) != set(settings.labels):
        missing_labels = sorted(set(settings.labels) - set(frame["label"]))
        raise ManifestError(f"Localization source is missing configured labels: {missing_labels}")

    label_indices = {label: index + 1 for index, label in enumerate(settings.labels)}
    frame["label_index"] = frame["label"].map(label_indices)
    frame["manifest_version"] = settings.version
    frame["box_id"] = frame["source_row"].map(
        lambda row: f"nih-bbox-v{settings.version}-{int(row):06d}"
    )
    split_order = dict(zip(SPLIT_NAMES, range(len(SPLIT_NAMES)), strict=True))
    frame["_split_order"] = frame["split"].map(split_order)
    frame = frame.sort_values(
        ["_split_order", "patient_id", "image_filename", "label_index", "source_row"],
        kind="stable",
    )

    columns = [
        "manifest_version",
        "box_id",
        "source_row",
        "split",
        "patient_id",
        "image_filename",
        "image_rel_path",
        "source_label",
        "label",
        "label_index",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "image_width",
        "image_height",
    ]
    manifest = frame[columns].reset_index(drop=True)
    csv_buffer = io.StringIO(newline="")
    manifest.to_csv(csv_buffer, index=False, lineterminator="\n", float_format="%.8f")
    csv_content = csv_buffer.getvalue()
    manifest_sha256 = _sha256_bytes(csv_content.encode("utf-8"))

    stem = f"localization_manifest_v{settings.version}"
    manifest_path = settings.manifests_dir / f"{stem}.csv"
    metadata_path = settings.manifests_dir / f"{stem}.metadata.json"
    checksum_path = settings.manifests_dir / f"{stem}.sha256"
    outputs = (manifest_path, metadata_path, checksum_path)
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise ManifestError(
            "Refusing to overwrite versioned localization manifest output(s): "
            + ", ".join(str(path) for path in existing)
        )

    metadata: Mapping[str, Any] = {
        "schema_version": 1,
        "manifest_version": settings.version,
        "source_dataset": "NIH ChestX-ray14 BBox_List_2017",
        "source_coordinate_format": "x_y_width_height",
        "manifest_coordinate_format": "x_min_y_min_x_max_y_max",
        "coordinate_space": "1024x1024_dataset_png_pixels",
        "bbox_csv": str(settings.bbox_csv),
        "bbox_csv_sha256": bbox_sha256,
        "config_sha256": _sha256_file(settings.config_path),
        "source_metadata_csv": str(settings.source_metadata_csv),
        "source_metadata_csv_sha256": source_metadata_sha256,
        "classification_manifest": str(settings.classification_manifest),
        "classification_manifest_sha256": classification_sha256,
        "manifest_csv": manifest_path.name,
        "manifest_sha256": manifest_sha256,
        "label_order": list(settings.labels),
        "label_to_index": label_indices,
        "source_label_aliases": settings.label_aliases,
        "box_count": int(len(manifest)),
        "image_count": int(manifest["image_filename"].nunique()),
        "patient_count": int(manifest["patient_id"].nunique()),
        "split_summary": _split_summary(manifest, settings.labels),
        "patient_isolation_verified": True,
        "all_images_available": True,
        "image_dimensions_verified": [
            settings.expected_image_width,
            settings.expected_image_height,
        ],
        "annotation_scope": (
            "Only the eight NIH findings with supplied box annotations are supervised. "
            "Missing boxes must not be interpreted as negative findings."
        ),
        "test_split_policy": (
            "Locked: do not use test boxes for model selection, architecture decisions, "
            "threshold selection, or debugging."
        ),
    }

    settings.manifests_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(manifest_path, csv_content)
    _atomic_write(
        metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(checksum_path, f"{manifest_sha256}  {manifest_path.name}\n")
    return LocalizationManifestOutputs(
        manifest_path=manifest_path,
        metadata_path=metadata_path,
        checksum_path=checksum_path,
        manifest_sha256=manifest_sha256,
        box_count=len(manifest),
        image_count=int(manifest["image_filename"].nunique()),
        patient_count=int(manifest["patient_id"].nunique()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for importing the official NIH localization annotations."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        outputs = build_localization_manifest(arguments.config, overwrite=arguments.overwrite)
    except (ManifestError, OSError, ValueError, pd.errors.ParserError) as error:
        parser.exit(2, f"Localization manifest build failed: {error}\n")
    print(f"Manifest: {outputs.manifest_path}")
    print(f"Boxes: {outputs.box_count}")
    print(f"Images: {outputs.image_count}; patients: {outputs.patient_count}")
    print(f"Manifest SHA-256: {outputs.manifest_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
