"""Structured, safety-validated records for LLM and workflow boundaries."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RECORD_ID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"


class WorkflowState(StrEnum):
    """Enforced workflow states."""

    PREDICTED = "PREDICTED"
    CLINICIAN_REVIEWED = "CLINICIAN_REVIEWED"
    CLINICIAN_SUMMARY_APPROVED = "CLINICIAN_SUMMARY_APPROVED"
    PATIENT_MESSAGE_CREATED = "PATIENT_MESSAGE_CREATED"


def _validate_text(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} cannot contain empty text.")
    if len(normalized) > 2000:
        raise ValueError(f"{field_name} text exceeds the 2000-character limit.")
    return normalized


def _validate_text_tuple(
    value: tuple[str, ...],
    field_name: str,
) -> tuple[str, ...]:
    normalized = tuple(_validate_text(item, field_name) for item in value)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field_name} cannot contain duplicate entries.")
    if len(normalized) > 30:
        raise ValueError(f"{field_name} exceeds the 30-item limit.")
    return normalized


class CaseContext(BaseModel):
    """Minimum synthetic context exposed through the approved tool boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    patient_record_id: str = Field(pattern=RECORD_ID_PATTERN)
    patient_key: str = Field(pattern=r"^SYN-[0-9]{6}$")
    study_id: str = Field(pattern=RECORD_ID_PATTERN)
    age_years: int = Field(ge=18, le=90)
    sex: str = Field(min_length=1, max_length=16)
    smoking_status: str = Field(min_length=1, max_length=16)
    symptoms: tuple[str, ...]
    history: tuple[str, ...]
    image_filename: str = Field(min_length=1, max_length=255)
    view_position: Literal["PA", "AP"]
    source_dataset: str = Field(min_length=1, max_length=128)
    image_association_notice: str = Field(min_length=1, max_length=255)
    missing_information: tuple[str, ...]
    synthetic_only: Literal[True] = True


class ModelFindingContext(BaseModel):
    """One unconfirmed model output returned by a read-only workflow tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(min_length=1, max_length=64)
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    threshold_positive: bool


class ModelPredictionContext(BaseModel):
    """Bounded model context; probabilities remain explicitly unconfirmed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str = Field(pattern=RECORD_ID_PATTERN)
    prediction_id: str = Field(pattern=RECORD_ID_PATTERN)
    model_version: str = Field(min_length=1, max_length=128)
    inference_timestamp: datetime
    findings: tuple[ModelFindingContext, ...] = Field(min_length=1, max_length=14)
    unconfirmed_output_notice: Literal[
        "Probabilities are unconfirmed model outputs, not diagnoses."
    ] = "Probabilities are unconfirmed model outputs, not diagnoses."


class ClinicianReviewContext(BaseModel):
    """Latest append-only simulated-clinician review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str = Field(pattern=RECORD_ID_PATTERN)
    prediction_id: str = Field(pattern=RECORD_ID_PATTERN)
    review_id: str = Field(pattern=RECORD_ID_PATTERN)
    decision: Literal["accept", "edit", "reject"]
    reviewed_findings: tuple[str, ...]
    clinician_assigned_severity: Literal["not_assessed", "mild", "moderate", "severe"]
    severity_source: Literal["manual_simulated_clinician"] = "manual_simulated_clinician"
    clinician_notes: str


class ClinicalDraft(BaseModel):
    """Structured output for a synthetic, explicitly nonclinical simulation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str = Field(pattern=RECORD_ID_PATTERN)
    potential_imaging_findings: tuple[str, ...]
    relevant_synthetic_patient_context: tuple[str, ...]
    uncertainty_notes: tuple[str, ...] = Field(min_length=1)
    missing_or_conflicting_information: tuple[str, ...] = Field(min_length=1)
    clinician_considerations: tuple[str, ...] = Field(min_length=1)
    general_educational_options: tuple[str, ...] = Field(min_length=1)
    patient_friendly_explanation: str = Field(min_length=1, max_length=2000)
    limitations: tuple[str, ...] = Field(min_length=1)
    source_record_identifiers: tuple[str, ...] = Field(min_length=4)
    requires_clinician_review: Literal[True]

    @field_validator(
        "potential_imaging_findings",
        "relevant_synthetic_patient_context",
        "uncertainty_notes",
        "missing_or_conflicting_information",
        "limitations",
    )
    @classmethod
    def _safe_tuple(cls, value: tuple[str, ...], info: object) -> tuple[str, ...]:
        field_name = getattr(info, "field_name", "structured field")
        return _validate_text_tuple(value, field_name)

    @field_validator("clinician_considerations", "general_educational_options")
    @classmethod
    def _safe_action_tuple(cls, value: tuple[str, ...], info: object) -> tuple[str, ...]:
        field_name = getattr(info, "field_name", "structured field")
        return _validate_text_tuple(value, field_name)

    @field_validator("patient_friendly_explanation")
    @classmethod
    def _safe_explanation(cls, value: str) -> str:
        return _validate_text(value, "patient_friendly_explanation")

    @field_validator("source_record_identifiers")
    @classmethod
    def _unique_source_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("source_record_identifiers cannot contain duplicates.")
        for record_id in value:
            if re.fullmatch(RECORD_ID_PATTERN, record_id) is None:
                raise ValueError("source_record_identifiers contains an invalid ID.")
        return value


class ApprovedSummaryContext(BaseModel):
    """Only content permitted to enter patient-message generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str = Field(pattern=RECORD_ID_PATTERN)
    approval_id: str = Field(pattern=RECORD_ID_PATTERN)
    approved_summary: str = Field(min_length=1, max_length=2000)
    approved_next_steps: tuple[str, ...]

    @field_validator("approved_summary")
    @classmethod
    def _safe_summary(cls, value: str) -> str:
        return _validate_text(value, "approved_summary")

    @field_validator("approved_next_steps")
    @classmethod
    def _safe_steps(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_text_tuple(value, "approved_next_steps")


class ClinicianApprovalInput(BaseModel):
    """Explicit simulated-clinician approval or edit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approver_id: str = Field(
        pattern=r"^SIM-CLINICIAN-[A-Za-z0-9_-]+$",
        max_length=80,
    )
    approved_summary: str = Field(min_length=1, max_length=2000)
    approved_next_steps: tuple[str, ...] = Field(min_length=1)

    @field_validator("approved_summary")
    @classmethod
    def _safe_approved_summary(cls, value: str) -> str:
        return _validate_text(value, "approved_summary")

    @field_validator("approved_next_steps")
    @classmethod
    def _safe_approved_steps(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_text_tuple(value, "approved_next_steps")


class PatientMessageDraft(BaseModel):
    """Approval-sourced, patient-friendly output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str = Field(pattern=RECORD_ID_PATTERN)
    approval_id: str = Field(pattern=RECORD_ID_PATTERN)
    summary: str = Field(min_length=1, max_length=2000)
    approved_next_steps: tuple[str, ...]
    questions_for_clinician: tuple[str, ...] = Field(min_length=1)
    safety_disclaimer: str = Field(min_length=1, max_length=500)

    @field_validator("summary")
    @classmethod
    def _safe_message_text(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "message")
        return _validate_text(value, field_name)

    @field_validator("safety_disclaimer")
    @classmethod
    def _safe_disclaimer(cls, value: str) -> str:
        return _validate_text(value, "safety_disclaimer")

    @field_validator("approved_next_steps", "questions_for_clinician")
    @classmethod
    def _safe_message_lists(
        cls,
        value: tuple[str, ...],
        info: object,
    ) -> tuple[str, ...]:
        field_name = getattr(info, "field_name", "message list")
        return _validate_text_tuple(value, field_name)


def content_warnings(
    payload: BaseModel,
    *,
    patient_facing: bool,
) -> tuple[str, ...]:
    """Compatibility hook; simulation mode uses only the global disclaimer."""

    del payload, patient_facing
    return ()


class ToolExecution(BaseModel):
    """Sanitized in-run tool execution log."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    arguments: dict[str, str]
    result_status: Literal["success", "error"]
    executed_at_utc: datetime
