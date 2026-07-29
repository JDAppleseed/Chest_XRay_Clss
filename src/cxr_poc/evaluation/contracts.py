"""Immutable schema contracts for research evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

PREDICTION_ARTIFACT_SCHEMA_VERSION = 2
EVALUATION_MANIFEST_SCHEMA_VERSION = 2
RESEARCH_EVALUATION_SUITE_VERSION = "research-evaluation-v1"
LEGACY_MODEL_PROVENANCE_CONTEXT_KEY = "allow_legacy_without_model_provenance"

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def canonical_json_bytes(value: BaseModel | dict[str, object]) -> bytes:
    """Serialize a contract deterministically for hashing and sidecars."""

    payload = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    """Return a lowercase SHA-256 digest."""

    return hashlib.sha256(value).hexdigest()


class PredictionArtifactManifest(BaseModel):
    """Provenance and schema for one immutable per-image prediction table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2] = PREDICTION_ARTIFACT_SCHEMA_VERSION
    artifact_type: Literal["multilabel_classification_predictions"] = (
        "multilabel_classification_predictions"
    )
    created_at_utc: datetime
    model_version: str = Field(min_length=1, max_length=200)
    architecture: str = Field(min_length=1, max_length=200)
    model_artifact_sha256: Sha256 | None = None
    split: Literal["validation", "test", "external_validation", "external_test"]
    source_manifest_sha256: Sha256
    label_order: tuple[str, ...]
    row_count: int = Field(gt=0)
    patient_count: int = Field(gt=0)
    required_columns: tuple[str, ...]
    predictions_csv: Literal["predictions.csv"] = "predictions.csv"
    predictions_sha256: Sha256
    educational_only: Literal[True] = True
    clinical_use: Literal[False] = False

    @field_validator("created_at_utc")
    @classmethod
    def _require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at_utc must be timezone-aware.")
        return value

    @field_validator("label_order")
    @classmethod
    def _validate_labels(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or any(not label.strip() for label in value):
            raise ValueError("label_order must contain non-empty labels.")
        if len(set(value)) != len(value):
            raise ValueError("label_order must not contain duplicates.")
        return value

    @model_validator(mode="after")
    def _require_exact_model_provenance(
        self,
        info: ValidationInfo,
    ) -> PredictionArtifactManifest:
        if self.model_artifact_sha256 is not None:
            return self
        allow_legacy = bool(info.context and info.context.get(LEGACY_MODEL_PROVENANCE_CONTEXT_KEY))
        if self.schema_version == 1 and allow_legacy:
            return self
        raise ValueError(
            "model_artifact_sha256 is required. Schema-v1 data without exact model "
            "provenance may only be loaded through an explicit legacy-read path."
        )


class EvaluationConfigurationContract(BaseModel):
    """Frozen settings that determine an evaluation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bootstrap_replicates: int = Field(ge=10, le=100_000)
    bootstrap_seed: int
    confidence_level: float = Field(gt=0.5, lt=1.0)
    calibration_bins: int = Field(ge=2, le=100)
    subgroup_min_images: int = Field(ge=1)
    subgroup_min_patients: int = Field(ge=1)
    valid_age_years_min: int = Field(ge=0, le=120)
    valid_age_years_max: int = Field(ge=0, le=120)

    @model_validator(mode="after")
    def _validate_age_range(self) -> EvaluationConfigurationContract:
        if self.valid_age_years_min >= self.valid_age_years_max:
            raise ValueError("The valid age range must have a positive width.")
        return self


class EvaluationRunManifest(BaseModel):
    """Content-addressed contract for a complete research evaluation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2] = EVALUATION_MANIFEST_SCHEMA_VERSION
    suite_version: Literal["research-evaluation-v1"] = RESEARCH_EVALUATION_SUITE_VERSION
    evaluation_id: Annotated[str, StringConstraints(pattern=r"^eval-[0-9a-f]{16}$")]
    created_at_utc: datetime
    model_version: str = Field(min_length=1, max_length=200)
    architecture: str = Field(min_length=1, max_length=200)
    model_artifact_sha256: Sha256 | None = None
    split: Literal["validation", "test", "external_validation", "external_test"]
    label_order: tuple[str, ...]
    frozen_thresholds: dict[str, float]
    threshold_source: str = Field(min_length=1, max_length=200)
    prediction_manifest_sha256: Sha256
    predictions_sha256: Sha256
    source_manifest_sha256: Sha256
    source_metadata_sha256: Sha256 | None = None
    configuration: EvaluationConfigurationContract
    educational_only: Literal[True] = True
    clinical_use: Literal[False] = False

    @field_validator("created_at_utc")
    @classmethod
    def _require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at_utc must be timezone-aware.")
        return value

    @model_validator(mode="after")
    def _validate_contract(self, info: ValidationInfo) -> EvaluationRunManifest:
        if self.model_artifact_sha256 is None:
            allow_legacy = bool(
                info.context and info.context.get(LEGACY_MODEL_PROVENANCE_CONTEXT_KEY)
            )
            if self.schema_version != 1 or not allow_legacy:
                raise ValueError(
                    "model_artifact_sha256 is required. Schema-v1 data without exact model "
                    "provenance may only be loaded through an explicit legacy-read path."
                )
        if not self.label_order or len(set(self.label_order)) != len(self.label_order):
            raise ValueError("label_order must contain unique labels.")
        if set(self.frozen_thresholds) != set(self.label_order):
            raise ValueError("Frozen threshold keys must exactly match label_order.")
        for label, threshold in self.frozen_thresholds.items():
            if isinstance(threshold, bool) or not 0 <= threshold <= 1:
                raise ValueError(f"Threshold for {label} must be between 0 and 1.")
        return self
