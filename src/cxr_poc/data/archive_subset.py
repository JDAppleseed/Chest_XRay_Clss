"""Selectively extract deterministic patient-complete images from a full download."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cxr_poc.data.manifest import (
    ManifestError,
    load_manifest_settings,
    sample_complete_patients,
)


class ArchiveSubsetError(RuntimeError):
    """Raised when a safe, reproducible archive subset cannot be prepared."""


@dataclass(frozen=True)
class LocatedImage:
    """One selected image located loose or inside a supported archive."""

    kind: str
    container: Path
    member: str | None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_one_metadata_csv(dataset_root: Path, expected_name: str) -> Path:
    candidates = sorted(
        path.resolve() for path in dataset_root.rglob(expected_name) if path.is_file()
    )
    if len(candidates) != 1:
        raise ArchiveSubsetError(
            f"Expected exactly one {expected_name} under {dataset_root}; found {len(candidates)}."
        )
    return candidates[0]


def _select_required_filenames(
    metadata_path: Path,
    *,
    patient_column: str,
    filename_column: str,
    sample_size: int,
    seed: int,
) -> tuple[pd.DataFrame, set[str]]:
    metadata = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    missing_columns = sorted({patient_column, filename_column} - set(metadata.columns))
    if missing_columns:
        raise ArchiveSubsetError(f"Metadata CSV is missing columns: {missing_columns}")

    selection_frame = pd.DataFrame(
        {
            "patient_id": metadata[patient_column].str.strip(),
            "image_filename": metadata[filename_column].str.strip(),
        }
    )
    if selection_frame["patient_id"].eq("").any():
        raise ArchiveSubsetError("Metadata contains an empty patient identifier.")
    if selection_frame["image_filename"].eq("").any():
        raise ArchiveSubsetError("Metadata contains an empty image filename.")
    if selection_frame["image_filename"].duplicated().any():
        raise ArchiveSubsetError("Metadata contains duplicate image filenames.")

    selected = sample_complete_patients(selection_frame, sample_size, seed)
    if selected["patient_id"].nunique() < 3:
        raise ArchiveSubsetError("A selective subset requires at least three patients.")
    return metadata, set(selected["image_filename"])


def _add_location(
    locations: dict[str, LocatedImage], filename: str, location: LocatedImage
) -> None:
    if filename in locations:
        previous = locations[filename]
        raise ArchiveSubsetError(
            f"Selected image {filename} occurs more than once: "
            f"{previous.container} and {location.container}."
        )
    locations[filename] = location


def _locate_loose_images(
    dataset_root: Path, required: set[str], locations: dict[str, LocatedImage]
) -> None:
    for directory, child_directories, child_filenames in os.walk(dataset_root):
        child_directories.sort()
        child_filenames.sort()
        for filename in child_filenames:
            if filename in required:
                path = (Path(directory) / filename).resolve()
                _add_location(locations, filename, LocatedImage("loose", path, None))


def _locate_zip_images(
    archive_path: Path, required: set[str], locations: dict[str, LocatedImage]
) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            filename = Path(member.filename).name
            if not member.is_dir() and filename in required:
                _add_location(
                    locations,
                    filename,
                    LocatedImage("zip", archive_path.resolve(), member.filename),
                )


def _locate_tar_images(
    archive_path: Path, required: set[str], locations: dict[str, LocatedImage]
) -> None:
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            filename = Path(member.name).name
            if member.isfile() and filename in required:
                _add_location(
                    locations,
                    filename,
                    LocatedImage("tar", archive_path.resolve(), member.name),
                )


def _locate_selected_images(dataset_root: Path, required: set[str]) -> dict[str, LocatedImage]:
    locations: dict[str, LocatedImage] = {}
    _locate_loose_images(dataset_root, required, locations)
    remaining = required - set(locations)
    if not remaining:
        return locations

    zip_paths = sorted(path for path in dataset_root.rglob("*.zip") if path.is_file())
    for archive_path in zip_paths:
        _locate_zip_images(archive_path, remaining, locations)
        remaining = required - set(locations)
        if not remaining:
            return locations

    tar_paths = sorted(
        path
        for pattern in ("*.tar", "*.tar.gz", "*.tgz")
        for path in dataset_root.rglob(pattern)
        if path.is_file()
    )
    for archive_path in dict.fromkeys(tar_paths):
        _locate_tar_images(archive_path, remaining, locations)
        remaining = required - set(locations)
        if not remaining:
            return locations

    raise ArchiveSubsetError(
        f"Could not locate {len(remaining)} selected image(s) under {dataset_root}; "
        f"examples: {sorted(remaining)[:5]}"
    )


def _copy_location(location: LocatedImage, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp")
    if location.kind == "loose":
        shutil.copyfile(location.container, temporary)
    elif location.kind == "zip":
        assert location.member is not None
        with zipfile.ZipFile(location.container) as archive:
            with archive.open(location.member) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
    elif location.kind == "tar":
        assert location.member is not None
        with tarfile.open(location.container) as archive:
            source = archive.extractfile(location.member)
            if source is None:
                raise ArchiveSubsetError(
                    f"Could not read {location.member} from {location.container}."
                )
            with source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
    else:  # pragma: no cover - defensive branch for internal invariants
        raise ArchiveSubsetError(f"Unsupported source type: {location.kind}")
    temporary.replace(destination)


def prepare_archive_subset(
    config_path: str | Path,
    dataset_root: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract the config-selected complete patients and preserve source provenance."""

    try:
        settings = load_manifest_settings(config_path)
    except ManifestError as error:
        raise ArchiveSubsetError(str(error)) from error
    if settings.sample_size is None:
        raise ArchiveSubsetError(
            "Selective archive preparation requires a finite data.sample_size in the config."
        )

    resolved_root = Path(dataset_root).expanduser().resolve()
    if not resolved_root.is_dir():
        raise ArchiveSubsetError(f"Downloaded dataset directory does not exist: {resolved_root}")
    source_metadata = _find_one_metadata_csv(resolved_root, settings.metadata_csv.name)
    metadata, required = _select_required_filenames(
        source_metadata,
        patient_column=settings.patient_id_column,
        filename_column=settings.filename_column,
        sample_size=settings.sample_size,
        seed=settings.seed,
    )

    provenance_path = settings.metadata_csv.parent / "archive_subset_source.json"
    protected_outputs = [settings.metadata_csv, provenance_path]
    if not overwrite:
        protected_outputs.extend(settings.images_dir / filename for filename in required)
        existing = [path for path in protected_outputs if path.exists()]
        if existing:
            raise ArchiveSubsetError(
                f"Refusing to overwrite {len(existing)} existing output(s); pass --overwrite."
            )

    locations = _locate_selected_images(resolved_root, required)
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for filename in sorted(required):
        destination = settings.images_dir / filename
        _copy_location(locations[filename], destination)
        location = locations[filename]
        records.append(
            {
                "image_filename": filename,
                "source_type": location.kind,
                "source_container": location.container.relative_to(resolved_root).as_posix(),
                "source_member": location.member,
                "output_sha256": _sha256(destination),
            }
        )

    settings.metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    metadata_temporary = settings.metadata_csv.with_name(f".{settings.metadata_csv.name}.tmp")
    shutil.copyfile(source_metadata, metadata_temporary)
    metadata_temporary.replace(settings.metadata_csv)

    selected_rows = metadata[metadata[settings.filename_column].isin(required)]
    provenance = {
        "schema_version": 1,
        "educational_only": True,
        "dataset_root": str(resolved_root),
        "source_metadata": str(source_metadata),
        "source_metadata_sha256": _sha256(source_metadata),
        "seed": settings.seed,
        "sample_size_target": settings.sample_size,
        "selected_image_count": len(required),
        "selected_patient_count": int(selected_rows[settings.patient_id_column].nunique()),
        "records": records,
    }
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return provenance
