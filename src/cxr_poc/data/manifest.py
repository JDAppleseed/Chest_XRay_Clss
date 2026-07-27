"""Validated, deterministic NIH ChestX-ray14 split-manifest construction."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import yaml

SPLIT_NAMES = ("train", "validation", "test")


class ManifestError(ValueError):
    """Raised when configuration or dataset validation prevents a safe manifest."""


@dataclass(frozen=True)
class ManifestSettings:
    """Validated settings needed to build a split manifest."""

    config_path: Path
    metadata_csv: Path
    images_dir: Path
    manifests_dir: Path
    seed: int
    sample_size: int | None
    patient_id_column: str
    patient_id_pattern: str
    filename_column: str
    allowed_image_extensions: tuple[str, ...]
    labels_column: str
    label_separator: str
    view_position_column: str
    allowed_view_positions: tuple[str, ...]
    no_finding_value: str
    labels: tuple[str, ...]
    split_ratios: dict[str, float]
    manifest_version: int


@dataclass(frozen=True)
class ManifestOutputs:
    """Paths and identifying information for a generated manifest."""

    manifest_path: Path
    metadata_path: Path
    checksum_path: Path
    manifest_sha256: str
    row_count: int
    patient_count: int


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManifestError(f"Configuration section '{name}' must be a mapping.")
    return value


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"Configuration value '{name}' must be a non-empty string.")
    return value.strip()


def _resolve_path(value: Any, name: str, project_root: Path) -> Path:
    configured = Path(_require_string(value, name)).expanduser()
    if not configured.is_absolute():
        configured = project_root / configured
    return configured.resolve()


def load_manifest_settings(config_path: str | Path) -> ManifestSettings:
    """Load and validate the manifest-related portion of a YAML profile."""

    resolved_config_path = Path(config_path).expanduser().resolve()
    if not resolved_config_path.is_file():
        raise ManifestError(f"Configuration file does not exist: {resolved_config_path}")

    with resolved_config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    config = _require_mapping(config, "root")
    paths = _require_mapping(config.get("paths"), "paths")
    data = _require_mapping(config.get("data"), "data")
    reproducibility = _require_mapping(config.get("reproducibility"), "reproducibility")
    manifest = _require_mapping(config.get("manifest"), "manifest")
    split = _require_mapping(data.get("split"), "data.split")

    project_root = resolved_config_path.parent.parent

    seed = reproducibility.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ManifestError("Configuration value 'reproducibility.seed' must be an integer.")

    sample_size = data.get("sample_size")
    if sample_size is not None:
        if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 3:
            raise ManifestError(
                "Configuration value 'data.sample_size' must be null or at least 3."
            )

    labels_value = data.get("labels")
    if not isinstance(labels_value, list) or not labels_value:
        raise ManifestError("Configuration value 'data.labels' must be a non-empty list.")
    labels = tuple(_require_string(label, "data.labels[]") for label in labels_value)
    if len(labels) != len(set(labels)):
        raise ManifestError("Configuration value 'data.labels' contains duplicates.")

    no_finding_value = _require_string(data.get("no_finding_value"), "data.no_finding_value")
    if no_finding_value in labels:
        raise ManifestError("'No Finding' (or its configured equivalent) cannot be a target label.")

    split_ratios: dict[str, float] = {}
    for split_name in SPLIT_NAMES:
        ratio = split.get(split_name)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or ratio <= 0:
            raise ManifestError(f"Configuration value 'data.split.{split_name}' must be positive.")
        split_ratios[split_name] = float(ratio)
    if not math.isclose(sum(split_ratios.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ManifestError("Configured train, validation, and test ratios must sum to 1.0.")
    if split.get("strategy") != "patient":
        raise ManifestError("Configuration value 'data.split.strategy' must be 'patient'.")

    extensions_value = data.get("allowed_image_extensions")
    if not isinstance(extensions_value, list) or not extensions_value:
        raise ManifestError("'data.allowed_image_extensions' must be a non-empty list.")
    allowed_image_extensions = tuple(
        _require_string(extension, "data.allowed_image_extensions[]").lower()
        for extension in extensions_value
    )
    if any(not extension.startswith(".") for extension in allowed_image_extensions):
        raise ManifestError("Allowed image extensions must begin with a period.")

    views_value = data.get("allowed_view_positions")
    if not isinstance(views_value, list) or not views_value:
        raise ManifestError("'data.allowed_view_positions' must be a non-empty list.")
    allowed_view_positions = tuple(
        _require_string(view, "data.allowed_view_positions[]") for view in views_value
    )

    patient_id_pattern = _require_string(data.get("patient_id_pattern"), "data.patient_id_pattern")
    try:
        re.compile(patient_id_pattern)
    except re.error as error:
        raise ManifestError(f"Invalid patient ID regular expression: {error}") from error

    manifest_version = manifest.get("version")
    if (
        isinstance(manifest_version, bool)
        or not isinstance(manifest_version, int)
        or manifest_version < 1
    ):
        raise ManifestError("Configuration value 'manifest.version' must be a positive integer.")

    return ManifestSettings(
        config_path=resolved_config_path,
        metadata_csv=_resolve_path(paths.get("metadata_csv"), "paths.metadata_csv", project_root),
        images_dir=_resolve_path(paths.get("images_dir"), "paths.images_dir", project_root),
        manifests_dir=_resolve_path(
            paths.get("manifests_dir"), "paths.manifests_dir", project_root
        ),
        seed=seed,
        sample_size=sample_size,
        patient_id_column=_require_string(data.get("patient_id_column"), "data.patient_id_column"),
        patient_id_pattern=patient_id_pattern,
        filename_column=_require_string(data.get("filename_column"), "data.filename_column"),
        allowed_image_extensions=allowed_image_extensions,
        labels_column=_require_string(data.get("labels_column"), "data.labels_column"),
        label_separator=_require_string(data.get("label_separator"), "data.label_separator"),
        view_position_column=_require_string(
            data.get("view_position_column"), "data.view_position_column"
        ),
        allowed_view_positions=allowed_view_positions,
        no_finding_value=no_finding_value,
        labels=labels,
        split_ratios=split_ratios,
        manifest_version=manifest_version,
    )


def _row_numbers(mask: pd.Series) -> str:
    rows = [str(index + 2) for index in mask[mask].index[:5]]
    suffix = "..." if int(mask.sum()) > 5 else ""
    return ", ".join(rows) + suffix


def _read_and_validate_metadata(settings: ManifestSettings) -> pd.DataFrame:
    if not settings.metadata_csv.is_file():
        raise ManifestError(f"Metadata CSV does not exist: {settings.metadata_csv}")
    if not settings.images_dir.is_dir():
        raise ManifestError(f"Image directory does not exist: {settings.images_dir}")

    source = pd.read_csv(settings.metadata_csv, dtype=str, keep_default_na=False)
    required_columns = {
        settings.filename_column,
        settings.patient_id_column,
        settings.labels_column,
        settings.view_position_column,
    }
    missing_columns = sorted(required_columns - set(source.columns))
    if missing_columns:
        raise ManifestError(f"Metadata CSV is missing required columns: {missing_columns}")
    if source.empty:
        raise ManifestError("Metadata CSV contains no image records.")

    frame = pd.DataFrame(
        {
            "image_filename": source[settings.filename_column].str.strip(),
            "patient_id": source[settings.patient_id_column].str.strip(),
            "raw_finding_labels": source[settings.labels_column].str.strip(),
            "view_position": source[settings.view_position_column].str.strip(),
        }
    )

    empty_filenames = frame["image_filename"].eq("")
    if empty_filenames.any():
        raise ManifestError(f"Empty image filename at CSV row(s): {_row_numbers(empty_filenames)}")
    unsafe_filenames = frame["image_filename"].map(
        lambda value: Path(value).name != value or "/" in value or "\\" in value
    )
    if unsafe_filenames.any():
        raise ManifestError(
            "Image filenames must be basenames without path separators; invalid CSV row(s): "
            f"{_row_numbers(unsafe_filenames)}"
        )
    invalid_extensions = ~frame["image_filename"].map(
        lambda value: Path(value).suffix.lower() in settings.allowed_image_extensions
    )
    if invalid_extensions.any():
        raise ManifestError(
            f"Unsupported image extension at CSV row(s): {_row_numbers(invalid_extensions)}"
        )
    duplicate_filenames = frame["image_filename"].duplicated(keep=False)
    if duplicate_filenames.any():
        names = sorted(frame.loc[duplicate_filenames, "image_filename"].unique())[:5]
        raise ManifestError(f"Duplicate image filename(s) in metadata: {names}")

    patient_pattern = re.compile(settings.patient_id_pattern)
    invalid_patients = ~frame["patient_id"].map(
        lambda value: bool(patient_pattern.fullmatch(value))
    )
    if invalid_patients.any():
        raise ManifestError(f"Invalid patient ID at CSV row(s): {_row_numbers(invalid_patients)}")

    invalid_views = ~frame["view_position"].isin(settings.allowed_view_positions)
    if invalid_views.any():
        values = sorted(frame.loc[invalid_views, "view_position"].unique())[:5]
        raise ManifestError(
            f"Invalid view position(s) {values}; allowed values are "
            f"{list(settings.allowed_view_positions)}."
        )

    normalized_labels: list[str] = []
    encoded_targets: list[tuple[int, ...]] = []
    allowed_labels = set(settings.labels)
    for row_index, raw_labels in frame["raw_finding_labels"].items():
        parts = [part.strip() for part in raw_labels.split(settings.label_separator)]
        csv_row = row_index + 2
        if not raw_labels or any(not part for part in parts):
            raise ManifestError(f"Empty finding label at CSV row {csv_row}.")
        if len(parts) != len(set(parts)):
            raise ManifestError(f"Duplicate finding label at CSV row {csv_row}: {parts}")
        unknown_labels = sorted(set(parts) - allowed_labels - {settings.no_finding_value})
        if unknown_labels:
            raise ManifestError(f"Unknown finding label(s) at CSV row {csv_row}: {unknown_labels}")
        if settings.no_finding_value in parts and len(parts) != 1:
            raise ManifestError(
                f"'{settings.no_finding_value}' cannot be combined with positive labels "
                f"at CSV row {csv_row}."
            )

        positives = set() if parts == [settings.no_finding_value] else set(parts)
        normalized_labels.append(
            settings.no_finding_value
            if not positives
            else settings.label_separator.join(
                label for label in settings.labels if label in positives
            )
        )
        encoded_targets.append(tuple(int(label in positives) for label in settings.labels))

    frame["finding_labels"] = normalized_labels
    for label_index, label in enumerate(settings.labels):
        frame[f"target_{label}"] = [targets[label_index] for targets in encoded_targets]
    return frame.drop(columns=["raw_finding_labels"])


def sample_complete_patients(
    frame: pd.DataFrame, sample_size: int | None, seed: int
) -> pd.DataFrame:
    """Select a deterministic image target while retaining complete patients."""

    if sample_size is None or len(frame) <= sample_size:
        return frame.copy()

    patient_ids = sorted(frame["patient_id"].unique())
    random.Random(seed).shuffle(patient_ids)
    rows_by_patient = frame.groupby("patient_id", sort=False).size().to_dict()

    selected_patients: list[str] = []
    selected_rows = 0
    for patient_id in patient_ids:
        selected_patients.append(patient_id)
        selected_rows += int(rows_by_patient[patient_id])
        if len(selected_patients) >= len(SPLIT_NAMES) and selected_rows >= sample_size:
            break

    return frame[frame["patient_id"].isin(selected_patients)].copy()


def _allocate_split_counts(patient_count: int, ratios: dict[str, float]) -> dict[str, int]:
    if patient_count < len(SPLIT_NAMES):
        raise ManifestError(
            f"At least {len(SPLIT_NAMES)} patients are required for non-empty train, "
            f"validation, and test splits; found {patient_count}."
        )

    raw_counts = [patient_count * ratios[name] for name in SPLIT_NAMES]
    counts = [math.floor(count) for count in raw_counts]
    remainder = patient_count - sum(counts)
    remainder_order = sorted(
        range(len(SPLIT_NAMES)),
        key=lambda index: (-(raw_counts[index] - counts[index]), index),
    )
    for index in remainder_order[:remainder]:
        counts[index] += 1

    for empty_index, count in enumerate(counts):
        if count != 0:
            continue
        donors = [index for index, donor_count in enumerate(counts) if donor_count > 1]
        if not donors:
            raise ManifestError("Unable to allocate a non-empty patient-level split.")
        donor_index = max(donors, key=lambda index: (counts[index], ratios[SPLIT_NAMES[index]]))
        counts[donor_index] -= 1
        counts[empty_index] += 1

    return dict(zip(SPLIT_NAMES, counts, strict=True))


def _assign_patient_splits(
    patient_ids: Sequence[str], ratios: dict[str, float], seed: int
) -> dict[str, str]:
    shuffled_patients = sorted(patient_ids)
    random.Random(seed).shuffle(shuffled_patients)
    counts = _allocate_split_counts(len(shuffled_patients), ratios)

    assignments: dict[str, str] = {}
    start = 0
    for split_name in SPLIT_NAMES:
        end = start + counts[split_name]
        assignments.update(dict.fromkeys(shuffled_patients[start:end], split_name))
        start = end
    return assignments


def assert_patient_isolation(manifest: pd.DataFrame) -> None:
    """Raise if any patient identifier occurs in more than one split."""

    split_counts = manifest.groupby("patient_id")["split"].nunique()
    leaked_patients = split_counts[split_counts > 1].index.tolist()
    if leaked_patients:
        raise ManifestError(f"Patient leakage detected across splits: {leaked_patients[:5]}")


def _index_required_images(images_dir: Path, filenames: set[str]) -> dict[str, str]:
    matches: dict[str, list[Path]] = {filename: [] for filename in filenames}
    for directory, child_directories, child_filenames in os.walk(images_dir):
        child_directories.sort()
        child_filenames.sort()
        for filename in child_filenames:
            if filename in matches:
                candidate = Path(directory) / filename
                if candidate.is_file():
                    matches[filename].append(candidate)

    missing = sorted(filename for filename, paths in matches.items() if not paths)
    if missing:
        raise ManifestError(
            f"{len(missing)} metadata image(s) are missing under {images_dir}; "
            f"examples: {missing[:5]}"
        )
    ambiguous = sorted(filename for filename, paths in matches.items() if len(paths) > 1)
    if ambiguous:
        raise ManifestError(
            f"Image filename(s) resolve to multiple files under {images_dir}: {ambiguous[:5]}"
        )

    return {
        filename: paths[0].relative_to(images_dir).as_posix() for filename, paths in matches.items()
    }


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _settings_checksum(settings: ManifestSettings) -> str:
    relevant_settings = {
        "allowed_image_extensions": settings.allowed_image_extensions,
        "allowed_view_positions": settings.allowed_view_positions,
        "filename_column": settings.filename_column,
        "label_separator": settings.label_separator,
        "labels": settings.labels,
        "labels_column": settings.labels_column,
        "manifest_version": settings.manifest_version,
        "no_finding_value": settings.no_finding_value,
        "patient_id_column": settings.patient_id_column,
        "patient_id_pattern": settings.patient_id_pattern,
        "sample_size": settings.sample_size,
        "seed": settings.seed,
        "split_ratios": settings.split_ratios,
        "view_position_column": settings.view_position_column,
    }
    canonical_json = json.dumps(relevant_settings, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(canonical_json.encode("utf-8"))


def _split_summary(manifest: pd.DataFrame, labels: Sequence[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split_name in SPLIT_NAMES:
        split_frame = manifest[manifest["split"] == split_name]
        image_count = len(split_frame)
        split_details: dict[str, Any] = {
            "image_count": image_count,
            "patient_count": int(split_frame["patient_id"].nunique()),
        }
        if split_name == "test":
            split_details["label_statistics_withheld"] = True
            summary[split_name] = split_details
            continue

        positive_counts = {label: int(split_frame[f"target_{label}"].sum()) for label in labels}
        split_details["label_positive_counts"] = positive_counts
        split_details["label_prevalence"] = {
            label: round(count / image_count, 8) if image_count else 0.0
            for label, count in positive_counts.items()
        }
        summary[split_name] = split_details
    return summary


def _atomic_write_text(path: Path, content: str) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(content, encoding="utf-8", newline="\n")
    temporary_path.replace(path)


def build_manifest(config_path: str | Path, *, overwrite: bool = False) -> ManifestOutputs:
    """Validate inputs and write a deterministic patient-level split manifest."""

    settings = load_manifest_settings(config_path)
    frame = _read_and_validate_metadata(settings)
    frame = sample_complete_patients(frame, settings.sample_size, settings.seed)

    patient_ids = frame["patient_id"].unique().tolist()
    patient_assignments = _assign_patient_splits(patient_ids, settings.split_ratios, settings.seed)
    frame["split"] = frame["patient_id"].map(patient_assignments)
    assert_patient_isolation(frame)

    image_paths = _index_required_images(settings.images_dir, set(frame["image_filename"]))
    frame["image_rel_path"] = frame["image_filename"].map(image_paths)
    frame["manifest_version"] = settings.manifest_version
    frame["_split_order"] = frame["split"].map(dict(zip(SPLIT_NAMES, range(3), strict=True)))
    frame = frame.sort_values(
        ["_split_order", "patient_id", "image_filename"], kind="stable"
    ).reset_index(drop=True)

    target_columns = [f"target_{label}" for label in settings.labels]
    manifest_columns = [
        "manifest_version",
        "split",
        "patient_id",
        "image_filename",
        "image_rel_path",
        "view_position",
        "finding_labels",
        *target_columns,
    ]
    manifest = frame[manifest_columns]

    csv_buffer = io.StringIO(newline="")
    manifest.to_csv(csv_buffer, index=False, lineterminator="\n")
    csv_content = csv_buffer.getvalue()
    manifest_sha256 = _sha256_bytes(csv_content.encode("utf-8"))

    stem = f"split_manifest_v{settings.manifest_version}"
    manifest_path = settings.manifests_dir / f"{stem}.csv"
    metadata_path = settings.manifests_dir / f"{stem}.metadata.json"
    checksum_path = settings.manifests_dir / f"{stem}.sha256"
    output_paths = (manifest_path, metadata_path, checksum_path)
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs and not overwrite:
        raise ManifestError(
            "Refusing to overwrite versioned manifest output(s): "
            + ", ".join(str(path) for path in existing_outputs)
        )

    metadata = {
        "schema_version": 1,
        "manifest_version": settings.manifest_version,
        "seed": settings.seed,
        "sample_size_target": settings.sample_size,
        "source_metadata_csv": str(settings.metadata_csv),
        "source_metadata_sha256": _sha256_file(settings.metadata_csv),
        "images_dir": str(settings.images_dir),
        "data_settings_sha256": _settings_checksum(settings),
        "manifest_csv": manifest_path.name,
        "manifest_sha256": manifest_sha256,
        "image_count": len(manifest),
        "patient_count": int(manifest["patient_id"].nunique()),
        "label_order": list(settings.labels),
        "target_columns": target_columns,
        "split_ratios": settings.split_ratios,
        "split_summary": _split_summary(manifest, settings.labels),
        "patient_isolation_verified": True,
        "all_images_available": True,
        "test_split_policy": (
            "Reserved: do not use test rows for training decisions or threshold selection."
        ),
    }
    metadata_content = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    checksum_content = f"{manifest_sha256}  {manifest_path.name}\n"

    settings.manifests_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(manifest_path, csv_content)
    _atomic_write_text(metadata_path, metadata_content)
    _atomic_write_text(checksum_path, checksum_content)

    return ManifestOutputs(
        manifest_path=manifest_path,
        metadata_path=metadata_path,
        checksum_path=checksum_path,
        manifest_sha256=manifest_sha256,
        row_count=len(manifest),
        patient_count=int(manifest["patient_id"].nunique()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for manifest construction."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML profile to use")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace outputs for the configured manifest version",
    )
    arguments = parser.parse_args(argv)

    try:
        outputs = build_manifest(arguments.config, overwrite=arguments.overwrite)
    except (ManifestError, OSError, pd.errors.ParserError) as error:
        parser.exit(2, f"Manifest build failed: {error}\n")

    print(f"Manifest: {outputs.manifest_path}")
    print(f"Metadata: {outputs.metadata_path}")
    print(f"Checksum: {outputs.checksum_path}")
    print(f"Images: {outputs.row_count}; patients: {outputs.patient_count}")
    print(f"Manifest SHA-256: {outputs.manifest_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
