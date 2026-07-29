"""NIH demographic cleaning with explicit invalid-age quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cxr_poc.evaluation.artifacts import EvaluationArtifactError, sha256_path

NIH_FILENAME_COLUMN = "Image Index"
NIH_PATIENT_ID_COLUMN = "Patient ID"
NIH_AGE_COLUMN = "Patient Age"
NIH_SEX_COLUMN = "Patient Gender"
NIH_VIEW_COLUMN = "View Position"


@dataclass(frozen=True)
class DemographicEnrichment:
    """Evaluation rows, quarantined ages, and aggregate data-quality findings."""

    frame: pd.DataFrame
    quarantine: pd.DataFrame
    quality_report: dict[str, Any]
    source_metadata_sha256: str


def _clean_age(
    raw_value: object,
    *,
    metadata_present: bool,
    minimum: int,
    maximum: int,
) -> tuple[int | None, str | None]:
    if not metadata_present:
        return None, "metadata_row_missing"
    raw_text = str(raw_value).strip()
    if not raw_text:
        return None, "age_missing"
    try:
        numeric = float(raw_text)
    except ValueError:
        return None, "age_non_numeric"
    if not np.isfinite(numeric):
        return None, "age_non_numeric"
    if not numeric.is_integer():
        return None, "age_non_integer"
    age = int(numeric)
    if not minimum <= age <= maximum:
        return None, "age_out_of_range"
    return age, None


def _age_group(age: object) -> str:
    if pd.isna(age):
        return "quarantined_or_missing"
    numeric_age = int(age)
    if numeric_age < 18:
        return "under_18"
    if numeric_age < 40:
        return "18_to_39"
    if numeric_age < 65:
        return "40_to_64"
    return "65_and_over"


def _normalize_sex(value: object) -> str:
    normalized = str(value).strip().upper()
    if normalized in {"M", "MALE"}:
        return "male"
    if normalized in {"F", "FEMALE"}:
        return "female"
    return "unknown"


def _normalize_view(value: object) -> str:
    normalized = str(value).strip().upper()
    return normalized if normalized in {"AP", "PA"} else "unknown"


def enrich_with_nih_demographics(
    prediction_frame: pd.DataFrame,
    metadata_csv: str | Path,
    *,
    valid_age_years_min: int = 0,
    valid_age_years_max: int = 120,
) -> DemographicEnrichment:
    """Join NIH metadata by image and quarantine invalid ages from age analyses."""

    if valid_age_years_min < 0 or valid_age_years_max > 120:
        raise ValueError("Configured NIH age bounds must remain within 0 to 120 years.")
    if valid_age_years_min >= valid_age_years_max:
        raise ValueError("Configured NIH age range must have positive width.")
    metadata_path = Path(metadata_csv).expanduser().resolve()
    if not metadata_path.is_file():
        raise EvaluationArtifactError(f"NIH metadata CSV does not exist: {metadata_path}")
    required_columns = (
        NIH_FILENAME_COLUMN,
        NIH_PATIENT_ID_COLUMN,
        NIH_AGE_COLUMN,
        NIH_SEX_COLUMN,
        NIH_VIEW_COLUMN,
    )
    try:
        metadata = pd.read_csv(
            metadata_path,
            dtype=str,
            keep_default_na=False,
            usecols=list(required_columns),
        )
    except ValueError as error:
        raise EvaluationArtifactError(
            f"NIH metadata is missing required demographic columns: {error}"
        ) from error
    metadata = metadata.rename(
        columns={
            NIH_FILENAME_COLUMN: "image_filename",
            NIH_PATIENT_ID_COLUMN: "_metadata_patient_id",
            NIH_AGE_COLUMN: "_raw_age",
            NIH_SEX_COLUMN: "_raw_sex",
            NIH_VIEW_COLUMN: "_raw_view",
        }
    )
    for column in metadata.columns:
        metadata[column] = metadata[column].astype("string").str.strip()
    if metadata["image_filename"].eq("").any():
        raise EvaluationArtifactError("NIH metadata contains empty image filenames.")
    if metadata["image_filename"].duplicated().any():
        raise EvaluationArtifactError("NIH metadata contains duplicate image filenames.")
    metadata["_metadata_present"] = True

    enriched = prediction_frame.merge(
        metadata,
        on="image_filename",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    enriched["_metadata_present"] = enriched["_metadata_present"].fillna(False).astype(bool)
    cleaned_age = [
        _clean_age(
            raw_age,
            metadata_present=metadata_present,
            minimum=valid_age_years_min,
            maximum=valid_age_years_max,
        )
        for raw_age, metadata_present in zip(
            enriched["_raw_age"], enriched["_metadata_present"], strict=True
        )
    ]
    enriched["age_years"] = pd.array(
        [age for age, _reason in cleaned_age],
        dtype="Int64",
    )
    enriched["age_quarantine_reason"] = pd.array(
        [reason for _age, reason in cleaned_age],
        dtype="string",
    )
    enriched["age_group"] = enriched["age_years"].map(_age_group).astype("string")
    enriched["sex"] = enriched["_raw_sex"].map(_normalize_sex).astype("string")
    enriched["view_position"] = enriched["_raw_view"].map(_normalize_view).astype("string")

    quarantined = enriched[enriched["age_quarantine_reason"].notna()].copy()
    quarantine = pd.DataFrame(
        {
            "image_filename": quarantined["image_filename"].astype(str),
            "patient_id": quarantined["patient_id"].astype(str),
            "raw_age": quarantined["_raw_age"].fillna("").astype(str),
            "reason": quarantined["age_quarantine_reason"].astype(str),
        }
    )
    patient_mismatch = (
        enriched["_metadata_present"]
        & enriched["_metadata_patient_id"].notna()
        & (enriched["patient_id"].astype(str) != enriched["_metadata_patient_id"].astype(str))
    )
    valid_sex = enriched[enriched["sex"].isin(["male", "female"])]
    inconsistent_sex = (
        valid_sex.groupby("patient_id")["sex"].nunique().gt(1).sum() if not valid_sex.empty else 0
    )
    valid_age = enriched[enriched["age_years"].notna()]
    multiple_ages = (
        valid_age.groupby("patient_id")["age_years"].nunique().gt(1).sum()
        if not valid_age.empty
        else 0
    )
    quality_report = {
        "schema_version": 1,
        "demographic_source": "NIH ChestX-ray14 Data_Entry_2017.csv",
        "demographics_used_as_model_inputs": False,
        "demographics_used_for_evaluation_only": True,
        "image_count": len(enriched),
        "patient_count": int(enriched["patient_id"].nunique()),
        "metadata_matched_images": int(enriched["_metadata_present"].sum()),
        "metadata_missing_images": int((~enriched["_metadata_present"]).sum()),
        "patient_id_mismatch_images": int(patient_mismatch.sum()),
        "valid_age_images": int(enriched["age_years"].notna().sum()),
        "quarantined_age_images": len(quarantine),
        "age_quarantine_reason_counts": {
            str(reason): int(count)
            for reason, count in quarantine["reason"].value_counts().sort_index().items()
        },
        "valid_age_range_inclusive": [valid_age_years_min, valid_age_years_max],
        "unknown_sex_images": int(enriched["sex"].eq("unknown").sum()),
        "unknown_view_images": int(enriched["view_position"].eq("unknown").sum()),
        "patients_with_inconsistent_recorded_sex": int(inconsistent_sex),
        "patients_with_multiple_valid_recorded_ages": int(multiple_ages),
        "interpretation": (
            "Invalid ages are excluded from age subgroup analysis but images remain in "
            "overall classification evaluation."
        ),
    }
    return DemographicEnrichment(
        frame=enriched,
        quarantine=quarantine,
        quality_report=quality_report,
        source_metadata_sha256=sha256_path(metadata_path),
    )
