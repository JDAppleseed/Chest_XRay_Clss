"""No-download external-dataset adapter contracts for CheXpert and VinDr-CXR."""

from __future__ import annotations

import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cxr_poc.evaluation.artifacts import EvaluationArtifactError, sha256_path
from cxr_poc.evaluation.contracts import Sha256, canonical_json_bytes, sha256_bytes

ExternalSplit = Literal["external_validation", "external_test"]

CHEXPERT_TO_NIH_DIRECT_LABEL_MAP: dict[str, str] = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pleural Effusion": "Effusion",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
}

VINDR_TO_NIH_DIRECT_LABEL_MAP: dict[str, str] = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Emphysema": "Emphysema",
    "Infiltration": "Infiltration",
    "Pleural effusion": "Effusion",
    "Pleural thickening": "Pleural_Thickening",
    "Pneumothorax": "Pneumothorax",
    "Pulmonary fibrosis": "Fibrosis",
}


class ExternalAdapterManifest(BaseModel):
    """Frozen provenance for a local external adapter output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    artifact_type: Literal["external_prediction_ready_manifest"]
    dataset: Literal["chexpert", "vindr_cxr"]
    task: Literal["multilabel_classification", "bounding_box_localization"]
    split: ExternalSplit
    created_at_utc: datetime
    source_annotations_filename: str = Field(min_length=1)
    source_annotations_sha256: Sha256
    source_patient_map_filename: str | None = None
    source_patient_map_sha256: Sha256 | None = None
    label_mapping: dict[str, str]
    label_order: tuple[str, ...]
    uncertain_policy: str | None = None
    missing_label_policy: str | None = None
    annotation_policy: str | None = None
    patient_id_source: Literal["parsed_from_image_path", "provided_map", "unavailable"]
    patient_isolation_status: Literal[
        "patient_ids_available_not_cross_split_checked",
        "unverifiable_source_has_no_patient_id",
    ]
    row_count: int = Field(gt=0)
    image_count: int = Field(gt=0)
    patient_count: int | None = Field(default=None, gt=0)
    excluded_rows: dict[str, int]
    required_columns: tuple[str, ...]
    manifest_csv: Literal["external_manifest.csv"] = "external_manifest.csv"
    manifest_csv_sha256: Sha256
    local_images_verified: bool
    images_bundled: Literal[False] = False
    credentials_bundled: Literal[False] = False
    download_performed: Literal[False] = False
    educational_only: Literal[True] = True
    clinical_use: Literal[False] = False

    @model_validator(mode="after")
    def _validate_patient_provenance(self) -> ExternalAdapterManifest:
        unavailable = self.patient_id_source == "unavailable"
        if unavailable != (self.patient_count is None):
            raise ValueError("Patient count must be null exactly when patient IDs are unavailable.")
        if unavailable != (
            self.patient_isolation_status == "unverifiable_source_has_no_patient_id"
        ):
            raise ValueError("Patient-isolation status conflicts with patient ID provenance.")
        return self


@dataclass(frozen=True)
class ExternalAdapterArtifact:
    """Verified external manifest table and its adapter contract."""

    directory: Path
    frame: pd.DataFrame
    manifest: ExternalAdapterManifest
    manifest_sha256: str


def _safe_relative_path(value: object) -> str:
    text = str(value).strip().replace("\\", "/")
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts:
        raise EvaluationArtifactError(f"External image path is unsafe: {text!r}")
    return path.as_posix()


def _external_image_filename(dataset: str, relative_path: str) -> str:
    suffix = PurePosixPath(relative_path).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".img"
    digest = sha256_bytes(relative_path.encode("utf-8"))[:24]
    return f"{dataset}-{digest}{suffix}"


def _verify_local_images(frame: pd.DataFrame, dataset_root: Path) -> None:
    missing: list[str] = []
    for relative_path in frame["image_rel_path"].drop_duplicates():
        candidate = (dataset_root / str(relative_path)).resolve()
        if not candidate.is_relative_to(dataset_root) or not candidate.is_file():
            missing.append(str(relative_path))
            if len(missing) == 5:
                break
    if missing:
        raise EvaluationArtifactError(
            f"External manifest references unavailable local images: {missing}"
        )


def _write_external_artifact(
    frame: pd.DataFrame,
    output_dir: str | Path,
    manifest_fields: dict[str, Any],
) -> ExternalAdapterArtifact:
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise EvaluationArtifactError(f"Refusing to overwrite external adapter: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    try:
        csv_path = staging / "external_manifest.csv"
        frame.to_csv(csv_path, index=False, lineterminator="\n", float_format="%.8g")
        csv_sha256 = sha256_path(csv_path)
        manifest = ExternalAdapterManifest(
            **manifest_fields,
            created_at_utc=datetime.now(UTC),
            row_count=len(frame),
            image_count=int(frame["image_filename"].nunique()),
            required_columns=tuple(frame.columns),
            manifest_csv_sha256=csv_sha256,
        )
        manifest_bytes = canonical_json_bytes(manifest)
        manifest_sha256 = sha256_bytes(manifest_bytes)
        (staging / "external_adapter_manifest.json").write_bytes(manifest_bytes)
        (staging / "external_adapter_manifest.sha256").write_text(
            f"{manifest_sha256}  external_adapter_manifest.json\n",
            encoding="utf-8",
        )
        (staging / "external_manifest.sha256").write_text(
            f"{csv_sha256}  external_manifest.csv\n",
            encoding="utf-8",
        )
        staging.replace(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return load_external_adapter_artifact(destination)


def load_external_adapter_artifact(
    artifact_dir: str | Path,
) -> ExternalAdapterArtifact:
    """Verify an external adapter without accessing source images or credentials."""

    directory = Path(artifact_dir).expanduser().resolve()
    csv_path = directory / "external_manifest.csv"
    manifest_path = directory / "external_adapter_manifest.json"
    manifest_sidecar = directory / "external_adapter_manifest.sha256"
    csv_sidecar = directory / "external_manifest.sha256"
    missing = [
        path.name
        for path in (csv_path, manifest_path, manifest_sidecar, csv_sidecar)
        if not path.is_file()
    ]
    if missing:
        raise EvaluationArtifactError(f"External adapter is missing files: {missing}")
    manifest_sha256 = sha256_path(manifest_path)
    if manifest_sidecar.read_text(encoding="utf-8").strip() != (
        f"{manifest_sha256}  external_adapter_manifest.json"
    ):
        raise EvaluationArtifactError("External adapter manifest checksum failed.")
    try:
        manifest = ExternalAdapterManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except ValidationError as error:
        raise EvaluationArtifactError(f"Invalid external adapter manifest: {error}") from error
    csv_sha256 = sha256_path(csv_path)
    if (
        csv_sha256 != manifest.manifest_csv_sha256
        or csv_sidecar.read_text(encoding="utf-8").strip() != f"{csv_sha256}  external_manifest.csv"
    ):
        raise EvaluationArtifactError("External adapter CSV checksum failed.")
    frame = pd.read_csv(
        csv_path,
        dtype={
            "image_filename": str,
            "patient_id": str,
            "group_id": str,
            "split": str,
        },
    )
    if tuple(frame.columns) != manifest.required_columns or len(frame) != manifest.row_count:
        raise EvaluationArtifactError("External adapter table differs from its frozen contract.")
    if frame["image_filename"].nunique() != manifest.image_count:
        raise EvaluationArtifactError("External adapter image count differs from its contract.")
    if manifest.patient_count is not None:
        if "patient_id" not in frame or frame["patient_id"].nunique() != manifest.patient_count:
            raise EvaluationArtifactError(
                "External adapter patient count differs from its contract."
            )
    return ExternalAdapterArtifact(
        directory=directory,
        frame=frame,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
    )


def _parse_chexpert_value(
    value: object,
    *,
    uncertain_policy: Literal["exclude_rows", "negative", "positive"],
    missing_policy: Literal["exclude_rows", "negative"],
) -> tuple[int | None, str | None]:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return (None, "missing_label") if missing_policy == "exclude_rows" else (0, None)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise EvaluationArtifactError(f"Invalid CheXpert label value: {value!r}") from error
    if numeric == -1:
        if uncertain_policy == "exclude_rows":
            return None, "uncertain_label"
        return int(uncertain_policy == "positive"), None
    if numeric not in {0, 1}:
        raise EvaluationArtifactError(f"Invalid CheXpert label value: {value!r}")
    return int(numeric), None


def build_chexpert_external_manifest(
    csv_path: str | Path,
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    split: ExternalSplit,
    uncertain_policy: Literal["exclude_rows", "negative", "positive"] = "exclude_rows",
    missing_policy: Literal["exclude_rows", "negative"] = "negative",
    label_mapping: dict[str, str] | None = None,
    verify_images: bool = True,
) -> ExternalAdapterArtifact:
    """Adapt an already-local frontal CheXpert CSV without downloading any data."""

    source_path = Path(csv_path).expanduser().resolve()
    image_root = Path(dataset_root).expanduser().resolve()
    if not source_path.is_file() or not image_root.is_dir():
        raise EvaluationArtifactError("CheXpert CSV and local dataset root must exist.")
    mapping = dict(label_mapping or CHEXPERT_TO_NIH_DIRECT_LABEL_MAP)
    if not mapping or len(set(mapping.values())) != len(mapping):
        raise EvaluationArtifactError("CheXpert mapping must be non-empty and one-to-one.")
    source = pd.read_csv(source_path, keep_default_na=False)
    required = {"Path", *mapping}
    missing_columns = sorted(required - set(source.columns))
    if missing_columns:
        raise EvaluationArtifactError(f"CheXpert CSV is missing columns: {missing_columns}")
    frontal_mask = (
        source["Frontal/Lateral"].astype(str).str.strip().eq("Frontal")
        if "Frontal/Lateral" in source
        else pd.Series(True, index=source.index)
    )
    excluded_lateral = int((~frontal_mask).sum())
    source = source[frontal_mask].copy()
    source["image_rel_path"] = source["Path"].map(_safe_relative_path)
    patient_ids = source["image_rel_path"].str.extract(
        r"(?:^|/)(patient\d+)(?:/|$)",
        expand=False,
    )
    if patient_ids.isna().any():
        raise EvaluationArtifactError("CheXpert image paths must contain a patientNNNNN component.")
    source["_patient_id"] = patient_ids

    encoded: dict[str, list[int | None]] = {target: [] for target in mapping.values()}
    row_reasons: list[str | None] = []
    for _index, row in source.iterrows():
        reason: str | None = None
        row_values: dict[str, int | None] = {}
        for source_label, target_label in mapping.items():
            target, target_reason = _parse_chexpert_value(
                row[source_label],
                uncertain_policy=uncertain_policy,
                missing_policy=missing_policy,
            )
            row_values[target_label] = target
            reason = reason or target_reason
        row_reasons.append(reason)
        for target_label, target in row_values.items():
            encoded[target_label].append(target)
    source["_exclusion_reason"] = row_reasons
    for target_label, values in encoded.items():
        source[f"target_{target_label}"] = values
    excluded_counts = {
        "nonfrontal_rows": excluded_lateral,
        "uncertain_rows": int(source["_exclusion_reason"].eq("uncertain_label").sum()),
        "missing_label_rows": int(source["_exclusion_reason"].eq("missing_label").sum()),
    }
    source = source[source["_exclusion_reason"].isna()].copy().reset_index(drop=True)
    if source.empty:
        raise EvaluationArtifactError("CheXpert policies excluded every frontal row.")
    relative_paths = source["image_rel_path"].astype(str).tolist()
    view_positions: list[str]
    if "AP/PA" in source:
        view_positions = source["AP/PA"].astype(str).str.strip().replace("", "unknown").tolist()
    else:
        view_positions = ["unknown"] * len(source)
    output = pd.DataFrame(
        {
            "image_filename": [
                _external_image_filename("chexpert", path) for path in relative_paths
            ],
            "patient_id": [
                f"chexpert-{patient_id}" for patient_id in source["_patient_id"].astype(str)
            ],
            "split": split,
            "image_rel_path": relative_paths,
            "view_position": view_positions,
        }
    )
    for target_label in mapping.values():
        output[f"target_{target_label}"] = source[f"target_{target_label}"].to_numpy(dtype="int8")
    if output["image_filename"].duplicated().any():
        raise EvaluationArtifactError("CheXpert external image identifiers collided.")
    if verify_images:
        _verify_local_images(output, image_root)
    return _write_external_artifact(
        output,
        output_dir,
        {
            "artifact_type": "external_prediction_ready_manifest",
            "dataset": "chexpert",
            "task": "multilabel_classification",
            "split": split,
            "source_annotations_filename": source_path.name,
            "source_annotations_sha256": sha256_path(source_path),
            "label_mapping": mapping,
            "label_order": tuple(mapping.values()),
            "uncertain_policy": uncertain_policy,
            "missing_label_policy": missing_policy,
            "patient_id_source": "parsed_from_image_path",
            "patient_isolation_status": "patient_ids_available_not_cross_split_checked",
            "patient_count": int(output["patient_id"].nunique()),
            "excluded_rows": excluded_counts,
            "local_images_verified": verify_images,
        },
    )


def build_vindr_external_localization_manifest(
    annotations_csv: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    *,
    split: ExternalSplit,
    image_extension: str = ".dicom",
    patient_map_csv: str | Path | None = None,
    label_mapping: dict[str, str] | None = None,
    verify_images: bool = True,
) -> ExternalAdapterArtifact:
    """Adapt local VinDr boxes while preserving each radiologist annotation."""

    annotations_path = Path(annotations_csv).expanduser().resolve()
    image_root = Path(images_dir).expanduser().resolve()
    if not annotations_path.is_file() or not image_root.is_dir():
        raise EvaluationArtifactError("VinDr annotation CSV and local image root must exist.")
    if not re.fullmatch(r"\.[a-zA-Z0-9]{1,8}", image_extension):
        raise EvaluationArtifactError("VinDr image extension must include a safe leading period.")
    mapping = dict(label_mapping or VINDR_TO_NIH_DIRECT_LABEL_MAP)
    if not mapping:
        raise EvaluationArtifactError("VinDr label mapping must not be empty.")
    source = pd.read_csv(annotations_path, keep_default_na=False)
    required = {"image_id", "class_name", "x_min", "y_min", "x_max", "y_max"}
    missing_columns = sorted(required - set(source.columns))
    if missing_columns:
        raise EvaluationArtifactError(f"VinDr annotations are missing columns: {missing_columns}")
    source["class_name"] = source["class_name"].astype(str).str.strip()
    mapped = source[source["class_name"].isin(mapping)].copy()
    excluded_rows = {
        "unmapped_or_no_finding_rows": int(len(source) - len(mapped)),
    }
    if mapped.empty:
        raise EvaluationArtifactError("VinDr mapping selected no bounding-box rows.")
    for coordinate in ("x_min", "y_min", "x_max", "y_max"):
        mapped[coordinate] = pd.to_numeric(mapped[coordinate], errors="coerce")
    coordinates = mapped[["x_min", "y_min", "x_max", "y_max"]].to_numpy(dtype=float)
    invalid = (
        ~np.isfinite(coordinates).all(axis=1)
        | (coordinates[:, 0] < 0)
        | (coordinates[:, 1] < 0)
        | (coordinates[:, 2] <= coordinates[:, 0])
        | (coordinates[:, 3] <= coordinates[:, 1])
    )
    if invalid.any():
        raise EvaluationArtifactError("VinDr annotations contain invalid bounding boxes.")
    mapped["image_id"] = mapped["image_id"].astype(str).str.strip()
    if mapped["image_id"].eq("").any():
        raise EvaluationArtifactError("VinDr annotations contain empty image IDs.")
    unsafe_image_ids = mapped["image_id"].map(
        lambda value: Path(value).name != value or "/" in value or "\\" in value
    )
    if unsafe_image_ids.any():
        raise EvaluationArtifactError("VinDr image IDs must be safe filename stems.")
    mapped["image_rel_path"] = mapped["image_id"].map(
        lambda image_id: _safe_relative_path(f"{image_id}{image_extension.lower()}")
    )
    mapped["image_filename"] = mapped["image_rel_path"].map(
        lambda path: _external_image_filename("vindr", path)
    )
    mapped["label"] = mapped["class_name"].map(mapping)
    mapped["annotator_id"] = (
        mapped["rad_id"].astype(str).str.strip().replace("", "unknown")
        if "rad_id" in mapped
        else "unknown"
    )

    patient_map_path: Path | None = None
    if patient_map_csv is not None:
        patient_map_path = Path(patient_map_csv).expanduser().resolve()
        if not patient_map_path.is_file():
            raise EvaluationArtifactError("VinDr patient-map CSV does not exist.")
        patient_map = pd.read_csv(patient_map_path, dtype=str, keep_default_na=False)
        if not {"image_id", "patient_id"}.issubset(patient_map.columns):
            raise EvaluationArtifactError("VinDr patient map must contain image_id and patient_id.")
        patient_map["image_id"] = patient_map["image_id"].astype(str).str.strip()
        patient_map["patient_id"] = patient_map["patient_id"].astype(str).str.strip()
        if (
            patient_map["image_id"].duplicated().any()
            or patient_map["image_id"].eq("").any()
            or patient_map["patient_id"].eq("").any()
        ):
            raise EvaluationArtifactError(
                "VinDr patient map must contain unique non-empty image and patient IDs."
            )
        mapped = mapped.merge(
            patient_map[["image_id", "patient_id"]],
            on="image_id",
            how="left",
            validate="many_to_one",
        )
        if mapped["patient_id"].isna().any():
            raise EvaluationArtifactError("VinDr patient map does not cover every selected image.")
        mapped["patient_id"] = "vindr-" + mapped["patient_id"].astype(str)
        patient_id_source = "provided_map"
        patient_isolation_status = "patient_ids_available_not_cross_split_checked"
        patient_count: int | None = int(mapped["patient_id"].nunique())
    else:
        patient_id_source = "unavailable"
        patient_isolation_status = "unverifiable_source_has_no_patient_id"
        patient_count = None

    output_columns = [
        "image_filename",
        *(["patient_id"] if patient_map_path is not None else []),
        "image_id",
        "split",
        "image_rel_path",
        "label",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "annotator_id",
    ]
    mapped["split"] = split
    output = mapped[output_columns].copy()
    if verify_images:
        _verify_local_images(output, image_root)
    return _write_external_artifact(
        output,
        output_dir,
        {
            "artifact_type": "external_prediction_ready_manifest",
            "dataset": "vindr_cxr",
            "task": "bounding_box_localization",
            "split": split,
            "source_annotations_filename": annotations_path.name,
            "source_annotations_sha256": sha256_path(annotations_path),
            "source_patient_map_filename": (
                patient_map_path.name if patient_map_path is not None else None
            ),
            "source_patient_map_sha256": (
                sha256_path(patient_map_path) if patient_map_path is not None else None
            ),
            "label_mapping": mapping,
            "label_order": tuple(dict.fromkeys(mapping.values())),
            "annotation_policy": "preserve_per_radiologist_no_box_fusion",
            "patient_id_source": patient_id_source,
            "patient_isolation_status": patient_isolation_status,
            "patient_count": patient_count,
            "excluded_rows": excluded_rows,
            "local_images_verified": verify_images,
        },
    )


def assert_external_patient_isolation(
    *artifacts: ExternalAdapterArtifact,
) -> dict[str, Any]:
    """Verify that available external patient IDs never cross supplied splits."""

    if len(artifacts) < 2:
        raise EvaluationArtifactError("Cross-split isolation requires at least two artifacts.")
    datasets = {artifact.manifest.dataset for artifact in artifacts}
    if len(datasets) != 1:
        raise EvaluationArtifactError("Patient isolation can only compare one external dataset.")
    splits = [artifact.manifest.split for artifact in artifacts]
    if len(set(splits)) != len(splits):
        raise EvaluationArtifactError("Patient isolation inputs must represent distinct splits.")
    unavailable = [
        artifact.manifest.split
        for artifact in artifacts
        if artifact.manifest.patient_id_source == "unavailable"
    ]
    if unavailable:
        raise EvaluationArtifactError(
            "Patient isolation is unverifiable because patient IDs are unavailable for "
            f"split(s): {unavailable}"
        )
    patients_by_split = {
        artifact.manifest.split: set(artifact.frame["patient_id"].astype(str))
        for artifact in artifacts
    }
    overlaps: dict[str, int] = {}
    split_names = sorted(patients_by_split)
    for first_index, first_split in enumerate(split_names):
        for second_split in split_names[first_index + 1 :]:
            overlap = patients_by_split[first_split] & patients_by_split[second_split]
            if overlap:
                overlaps[f"{first_split}__{second_split}"] = len(overlap)
    if overlaps:
        raise EvaluationArtifactError(
            f"External patient leakage detected across splits: {overlaps}"
        )
    return {
        "schema_version": 1,
        "dataset": next(iter(datasets)),
        "patient_isolation_verified": True,
        "splits": split_names,
        "patient_counts": {split: len(patients) for split, patients in patients_by_split.items()},
    }
