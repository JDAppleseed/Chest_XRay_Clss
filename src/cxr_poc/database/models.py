"""SQLAlchemy tables for synthetic patients, inference, and append-only review."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _new_id() -> str:
    return str(uuid4())


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative database base."""


class SyntheticPatient(Base):
    """A deliberately non-identifying generated patient."""

    __tablename__ = "synthetic_patients"
    __table_args__ = (
        CheckConstraint("is_synthetic = 1", name="ck_patient_is_synthetic"),
        CheckConstraint("age_years BETWEEN 18 AND 90", name="ck_patient_age"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    patient_key: Mapped[str] = mapped_column(String(10), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(64), nullable=False)
    age_years: Mapped[int] = mapped_column(Integer, nullable=False)
    sex: Mapped[str] = mapped_column(String(16), nullable=False)
    smoking_status: Mapped[str] = mapped_column(String(16), nullable=False)
    symptoms: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    history: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    generator_seed: Mapped[int] = mapped_column(Integer, nullable=False)
    generator_version: Mapped[str] = mapped_column(String(64), nullable=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )

    studies: Mapped[list[ImagingStudy]] = relationship(back_populates="patient")


class ImagingStudy(Base):
    """An image associated only with a synthetic demo patient."""

    __tablename__ = "imaging_studies"
    __table_args__ = (
        CheckConstraint("view_position IN ('PA', 'AP')", name="ck_study_view_position"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    patient_id: Mapped[str] = mapped_column(
        ForeignKey("synthetic_patients.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    image_path: Mapped[str] = mapped_column(String(2048), nullable=False)
    image_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    input_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    view_position: Mapped[str] = mapped_column(String(2), nullable=False)
    source_dataset: Mapped[str] = mapped_column(String(128), nullable=False)
    association_notice: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )

    patient: Mapped[SyntheticPatient] = relationship(back_populates="studies")
    predictions: Mapped[list[ModelPrediction]] = relationship(back_populates="study")
    clinical_drafts: Mapped[list[ClinicalDraftRecord]] = relationship(back_populates="study")
    summary_approvals: Mapped[list[ClinicianSummaryApproval]] = relationship(back_populates="study")
    patient_messages: Mapped[list[PatientMessage]] = relationship(back_populates="study")


class ModelPrediction(Base):
    """Immutable prediction with model/input provenance."""

    __tablename__ = "model_predictions"
    __table_args__ = (
        CheckConstraint("educational_only = 1", name="ck_prediction_educational_only"),
        CheckConstraint("clinical_use = 0", name="ck_prediction_not_clinical"),
        UniqueConstraint(
            "study_id",
            "model_version",
            "bundle_manifest_sha256",
            name="uq_prediction_study_bundle",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    study_id: Mapped[str] = mapped_column(
        ForeignKey("imaging_studies.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    architecture: Mapped[str] = mapped_column(String(64), nullable=False)
    bundle_manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    training_manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    model_input_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    label_order: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    runtime_device: Mapped[str] = mapped_column(String(16), nullable=False)
    safety_notice: Mapped[str] = mapped_column(String(255), nullable=False)
    educational_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    clinical_use: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    study: Mapped[ImagingStudy] = relationship(back_populates="predictions")
    findings: Mapped[list[PredictionFinding]] = relationship(
        back_populates="prediction",
        order_by="PredictionFinding.label_index",
    )
    localizations: Mapped[list[PredictionLocalization]] = relationship(
        back_populates="prediction",
        order_by="PredictionLocalization.label_index",
    )
    reviews: Mapped[list[ClinicianReview]] = relationship(
        back_populates="prediction",
        order_by="ClinicianReview.created_at_utc",
    )


class PredictionFinding(Base):
    """Immutable per-label output from one model prediction."""

    __tablename__ = "prediction_findings"
    __table_args__ = (
        CheckConstraint("probability BETWEEN 0 AND 1", name="ck_finding_probability"),
        CheckConstraint("threshold BETWEEN 0 AND 1", name="ck_finding_threshold"),
        UniqueConstraint("prediction_id", "label_index", name="uq_finding_label_index"),
        UniqueConstraint("prediction_id", "label", name="uq_finding_label"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("model_predictions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    label_index: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_positive: Mapped[bool] = mapped_column(Boolean, nullable=False)

    prediction: Mapped[ModelPrediction] = relationship(back_populates="findings")


class PredictionLocalization(Base):
    """Immutable coarse localization candidate derived from classifier features."""

    __tablename__ = "prediction_localizations"
    __table_args__ = (
        CheckConstraint("classification_probability BETWEEN 0 AND 1"),
        CheckConstraint("classification_threshold BETWEEN 0 AND 1"),
        CheckConstraint("heatmap_threshold > 0 AND heatmap_threshold < 1"),
        CheckConstraint("x_min >= 0 AND x_min < x_max"),
        CheckConstraint("y_min >= 0 AND y_min < y_max"),
        CheckConstraint("x_max <= image_width AND y_max <= image_height"),
        CheckConstraint("method = 'weakly_supervised_cam'"),
        CheckConstraint("validation_status = 'unvalidated_candidate'"),
        UniqueConstraint("prediction_id", "label", name="uq_localization_prediction_label"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("model_predictions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    label_index: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    classification_probability: Mapped[float] = mapped_column(Float, nullable=False)
    classification_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    x_min: Mapped[int] = mapped_column(Integer, nullable=False)
    y_min: Mapped[int] = mapped_column(Integer, nullable=False)
    x_max: Mapped[int] = mapped_column(Integer, nullable=False)
    y_max: Mapped[int] = mapped_column(Integer, nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    heatmap_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    feature_map_width: Mapped[int] = mapped_column(Integer, nullable=False)
    feature_map_height: Mapped[int] = mapped_column(Integer, nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    validation_status: Mapped[str] = mapped_column(String(64), nullable=False)
    coordinate_space: Mapped[str] = mapped_column(String(64), nullable=False)

    prediction: Mapped[ModelPrediction] = relationship(back_populates="localizations")


class ClinicianReview(Base):
    """Append-only simulated-clinician disposition and manual severity."""

    __tablename__ = "clinician_reviews"
    __table_args__ = (
        CheckConstraint(
            "decision IN ('accept', 'edit', 'reject')",
            name="ck_review_decision",
        ),
        CheckConstraint(
            "severity IN ('not_assessed', 'mild', 'moderate', 'severe')",
            name="ck_review_severity",
        ),
        CheckConstraint(
            "severity_source = 'manual_simulated_clinician'",
            name="ck_review_manual_severity",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("model_predictions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    reviewer_id: Mapped[str] = mapped_column(String(80), nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    reviewed_findings: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    severity_source: Mapped[str] = mapped_column(String(40), nullable=False)
    notes: Mapped[str] = mapped_column(String(2000), nullable=False, default="")
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )

    prediction: Mapped[ModelPrediction] = relationship(back_populates="reviews")
    clinical_drafts: Mapped[list[ClinicalDraftRecord]] = relationship(
        back_populates="clinician_review"
    )


class ClinicalDraftRecord(Base):
    """Append-only structured LLM draft with source provenance."""

    __tablename__ = "llm_drafts"
    __table_args__ = (
        CheckConstraint("educational_only = 1", name="ck_draft_educational_only"),
        CheckConstraint("clinical_use = 0", name="ck_draft_not_clinical"),
        CheckConstraint(
            "requires_clinician_review = 1",
            name="ck_draft_requires_review",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    agent_run_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        nullable=False,
    )
    study_id: Mapped[str] = mapped_column(
        ForeignKey("imaging_studies.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("model_predictions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    clinician_review_id: Mapped[str] = mapped_column(
        ForeignKey("clinician_reviews.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    draft_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    source_record_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    requires_clinician_review: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
    educational_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    clinical_use: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )

    study: Mapped[ImagingStudy] = relationship(back_populates="clinical_drafts")
    clinician_review: Mapped[ClinicianReview] = relationship(back_populates="clinical_drafts")
    tool_logs: Mapped[list[ToolExecutionLog]] = relationship(
        back_populates="draft",
        order_by="ToolExecutionLog.executed_at_utc",
    )
    approval: Mapped[ClinicianSummaryApproval | None] = relationship(
        back_populates="draft",
        uselist=False,
    )


class ToolExecutionLog(Base):
    """Sanitized approved-tool execution record for one isolated agent run."""

    __tablename__ = "llm_tool_logs"
    __table_args__ = (
        CheckConstraint(
            "result_status IN ('success', 'error')",
            name="ck_tool_log_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    draft_id: Mapped[str] = mapped_column(
        ForeignKey("llm_drafts.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    agent_run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    study_id: Mapped[str] = mapped_column(
        ForeignKey("imaging_studies.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    arguments: Mapped[dict[str, str]] = mapped_column(JSON, nullable=False)
    result_status: Mapped[str] = mapped_column(String(16), nullable=False)
    executed_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    draft: Mapped[ClinicalDraftRecord] = relationship(back_populates="tool_logs")


class ClinicianSummaryApproval(Base):
    """Append-only clinician approval or edit of a structured draft."""

    __tablename__ = "clinician_summary_approvals"
    __table_args__ = (
        UniqueConstraint("draft_id", name="uq_approval_draft"),
        CheckConstraint("educational_only = 1", name="ck_approval_educational_only"),
        CheckConstraint("clinical_use = 0", name="ck_approval_not_clinical"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    draft_id: Mapped[str] = mapped_column(
        ForeignKey("llm_drafts.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    study_id: Mapped[str] = mapped_column(
        ForeignKey("imaging_studies.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    approver_id: Mapped[str] = mapped_column(String(80), nullable=False)
    approved_summary: Mapped[str] = mapped_column(String(2000), nullable=False)
    approved_next_steps: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    was_edited: Mapped[bool] = mapped_column(Boolean, nullable=False)
    educational_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    clinical_use: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )

    draft: Mapped[ClinicalDraftRecord] = relationship(back_populates="approval")
    study: Mapped[ImagingStudy] = relationship(back_populates="summary_approvals")
    patient_message: Mapped[PatientMessage | None] = relationship(
        back_populates="approval",
        uselist=False,
    )


class PatientMessage(Base):
    """Append-only patient-friendly message sourced from one approval."""

    __tablename__ = "patient_messages"
    __table_args__ = (
        UniqueConstraint("approval_id", name="uq_message_approval"),
        CheckConstraint("educational_only = 1", name="ck_message_educational_only"),
        CheckConstraint("clinical_use = 0", name="ck_message_not_clinical"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    study_id: Mapped[str] = mapped_column(
        ForeignKey("imaging_studies.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    approval_id: Mapped[str] = mapped_column(
        ForeignKey("clinician_summary_approvals.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    message_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    educational_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    clinical_use: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )

    study: Mapped[ImagingStudy] = relationship(back_populates="patient_messages")
    approval: Mapped[ClinicianSummaryApproval] = relationship(back_populates="patient_message")


class ImmutableRecordError(RuntimeError):
    """Raised when code tries to overwrite append-only provenance."""


def _prevent_immutable_change(
    _mapper: Any,
    _connection: Any,
    target: Any,
) -> None:
    raise ImmutableRecordError(
        f"{type(target).__name__} records are append-only and cannot be changed or deleted."
    )


for _immutable_model in (
    ImagingStudy,
    ModelPrediction,
    PredictionFinding,
    PredictionLocalization,
    ClinicianReview,
    ClinicalDraftRecord,
    ToolExecutionLog,
    ClinicianSummaryApproval,
    PatientMessage,
):
    event.listen(_immutable_model, "before_update", _prevent_immutable_change)
    event.listen(_immutable_model, "before_delete", _prevent_immutable_change)
