"""Validated inputs for synthetic records and simulated clinician review."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class SyntheticSex(StrEnum):
    """Small synthetic demographic vocabulary used by the demonstration."""

    FEMALE = "female"
    MALE = "male"
    OTHER = "other"
    UNKNOWN = "unknown"


class SmokingStatus(StrEnum):
    """Synthetic smoking-context vocabulary."""

    NEVER = "never"
    FORMER = "former"
    CURRENT = "current"
    UNKNOWN = "unknown"


class Severity(StrEnum):
    """Only allowed manually assigned simulated-clinician severity values."""

    NOT_ASSESSED = "not_assessed"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class ReviewDecision(StrEnum):
    """Supported simulated-clinician dispositions."""

    ACCEPT = "accept"
    EDIT = "edit"
    REJECT = "reject"


class SyntheticPatientCreate(BaseModel):
    """Clearly synthetic patient content; no real-person fields are accepted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    patient_key: str = Field(pattern=r"^SYN-[0-9]{6}$")
    display_name: str = Field(pattern=r"^Synthetic Patient [0-9]{6}$")
    age_years: int = Field(ge=18, le=90)
    sex: SyntheticSex
    smoking_status: SmokingStatus
    symptoms: tuple[str, ...]
    history: tuple[str, ...]
    generator_seed: int
    generator_version: str = Field(min_length=1, max_length=64)


class ClinicianReviewCreate(BaseModel):
    """Append-only review input with explicitly manual severity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reviewer_id: str = Field(
        pattern=r"^SIM-CLINICIAN-[A-Za-z0-9_-]+$",
        max_length=80,
    )
    decision: ReviewDecision
    reviewed_findings: tuple[str, ...]
    severity: Severity
    notes: str = Field(default="", max_length=2000)
