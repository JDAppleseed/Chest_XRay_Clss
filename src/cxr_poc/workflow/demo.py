"""Presentation-neutral read models and actions for the CLI demonstration."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from cxr_poc.database.models import (
    ClinicalDraftRecord,
    ClinicianReview,
    ClinicianSummaryApproval,
    ImagingStudy,
    ModelPrediction,
    PatientMessage,
    SyntheticPatient,
)
from cxr_poc.database.repository import (
    Database,
    create_imaging_study,
    record_clinician_review,
    record_model_prediction,
    seed_synthetic_patients,
)
from cxr_poc.database.schemas import (
    ClinicianReviewCreate,
    ReviewDecision,
    Severity,
    SyntheticPatientCreate,
)
from cxr_poc.llm.agent import ClinicalDraftAgent, PatientMessageAgent
from cxr_poc.llm.providers import LLMProvider
from cxr_poc.llm.schemas import (
    ClinicalDraft,
    ClinicianApprovalInput,
    PatientMessageDraft,
    WorkflowState,
)
from cxr_poc.model.inference import InferenceResult
from cxr_poc.model.localization import BoundingBoxCandidate
from cxr_poc.workflow.service import WorkflowError, WorkflowService

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_UPLOAD_SUFFIXES = {".jpg", ".jpeg", ".png"}


class DemoServiceError(RuntimeError):
    """Raised when a command-line demonstration action is invalid or unsafe."""


class InferenceBundle(Protocol):
    """Small bundle boundary used by upload inference and tests."""

    def predict(self, image_path: str | Path) -> InferenceResult:
        """Run one verified model-bundle inference."""


class PatientListItem(BaseModel):
    """Synthetic patient list value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    patient_key: str
    display_name: str
    age_years: int
    sex: str
    study_count: int = Field(ge=0)


class StudyListItem(BaseModel):
    """Imaging-study list value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    image_filename: str
    view_position: str
    created_at_utc: datetime


class FindingSnapshot(BaseModel):
    """One all-label model output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    threshold_positive: bool


class PredictionSnapshot(BaseModel):
    """Latest immutable prediction and provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    model_version: str
    bundle_manifest_sha256: str
    training_manifest_sha256: str
    runtime_device: str
    created_at_utc: datetime
    findings: tuple[FindingSnapshot, ...]
    localization_candidates: tuple[BoundingBoxCandidate, ...] = ()

    @property
    def threshold_positive_labels(self) -> tuple[str, ...]:
        return tuple(item.label for item in self.findings if item.threshold_positive)


class ReviewSnapshot(BaseModel):
    """Latest append-only simulated-clinician review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    decision: str
    reviewed_findings: tuple[str, ...]
    severity: str
    severity_source: str
    reviewer_id: str
    notes: str
    created_at_utc: datetime


class DraftSnapshot(BaseModel):
    """Latest persisted structured draft."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    provider_name: str
    model_name: str
    prompt_version: str
    payload: ClinicalDraft
    created_at_utc: datetime


class ApprovalSnapshot(BaseModel):
    """Latest explicit summary approval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    approver_id: str
    approved_summary: str
    approved_next_steps: tuple[str, ...]
    was_edited: bool
    created_at_utc: datetime


class MessageSnapshot(BaseModel):
    """Latest approved-only patient message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    provider_name: str
    model_name: str
    prompt_version: str
    payload: PatientMessageDraft
    created_at_utc: datetime


class HistoryEvent(BaseModel):
    """One compact append-only workflow event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    created_at_utc: datetime
    event_type: Literal[
        "prediction",
        "clinician_review",
        "llm_draft",
        "clinician_approval",
        "patient_message",
    ]
    record_id: str
    summary: str


class StudyWorkflowSnapshot(BaseModel):
    """Detached state needed to serialize one complete study workflow."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str
    patient_id: str
    patient_key: str
    patient_display_name: str
    age_years: int
    sex: str
    smoking_status: str
    symptoms: tuple[str, ...]
    history: tuple[str, ...]
    image_path: str
    image_filename: str
    view_position: str
    input_sha256: str
    source_dataset: str
    association_notice: str
    workflow_state: WorkflowState
    prediction: PredictionSnapshot
    review: ReviewSnapshot | None
    draft: DraftSnapshot | None
    approval: ApprovalSnapshot | None
    message: MessageSnapshot | None
    events: tuple[HistoryEvent, ...]


class DemoService:
    """Keep CLI serialization separate from persistence and workflow rules."""

    def __init__(
        self,
        *,
        database: Database,
        provider: LLMProvider,
        prompt_version: str,
        max_agent_turns: int,
    ) -> None:
        self.database = database
        self.workflow = WorkflowService(database)
        self.provider = provider
        self.prompt_version = prompt_version
        self.max_agent_turns = max_agent_turns

    def initialize(
        self,
        synthetic_patients: tuple[SyntheticPatientCreate, ...],
    ) -> None:
        """Create tables and idempotently seed the configured synthetic cohort."""

        self.workflow.initialize()
        with self.database.session() as session, session.begin():
            seed_synthetic_patients(session, synthetic_patients)

    def list_patients(self) -> tuple[PatientListItem, ...]:
        """List only explicitly synthetic patients."""

        with self.database.session() as session:
            patients = session.scalars(
                select(SyntheticPatient)
                .where(SyntheticPatient.is_synthetic.is_(True))
                .options(selectinload(SyntheticPatient.studies))
                .order_by(SyntheticPatient.patient_key)
            ).all()
            return tuple(
                PatientListItem(
                    id=patient.id,
                    patient_key=patient.patient_key,
                    display_name=patient.display_name,
                    age_years=patient.age_years,
                    sex=patient.sex,
                    study_count=len(patient.studies),
                )
                for patient in patients
            )

    def list_studies(self, patient_id: str) -> tuple[StudyListItem, ...]:
        """List saved X-rays for one synthetic patient."""

        with self.database.session() as session:
            patient = session.get(SyntheticPatient, patient_id)
            if patient is None or patient.is_synthetic is not True:
                raise DemoServiceError(f"Synthetic patient does not exist: {patient_id}")
            studies = session.scalars(
                select(ImagingStudy)
                .where(ImagingStudy.patient_id == patient.id)
                .order_by(
                    ImagingStudy.created_at_utc.desc(),
                    ImagingStudy.id.desc(),
                )
            ).all()
            return tuple(
                StudyListItem(
                    id=study.id,
                    image_filename=study.image_filename,
                    view_position=study.view_position,
                    created_at_utc=study.created_at_utc,
                )
                for study in studies
            )

    def run_uploaded_inference(
        self,
        *,
        patient_id: str,
        original_filename: str,
        image_bytes: bytes,
        view_position: str,
        upload_dir: Path,
        bundle: InferenceBundle,
        source_dataset: str = "User-provided local demo image",
    ) -> tuple[str, str]:
        """Normalize a safe upload, run inference, and atomically persist provenance."""

        if view_position not in {"PA", "AP"}:
            raise DemoServiceError("View position must be PA or AP.")
        safe_name = Path(original_filename).name
        if (
            safe_name != original_filename
            or "/" in original_filename
            or "\\" in original_filename
            or Path(safe_name).suffix.lower() not in ALLOWED_UPLOAD_SUFFIXES
        ):
            raise DemoServiceError("Upload must be a PNG or JPEG filename without a path.")
        if not image_bytes or len(image_bytes) > MAX_UPLOAD_BYTES:
            raise DemoServiceError("Upload must contain 1 byte to 25 MiB.")

        with self.database.session() as session:
            patient = session.get(SyntheticPatient, patient_id)
            if patient is None or patient.is_synthetic is not True:
                raise DemoServiceError(f"Synthetic patient does not exist: {patient_id}")
            patient_key = patient.patient_key

        try:
            with Image.open(BytesIO(image_bytes)) as source:
                source.load()
                width, height = source.size
                if not 32 <= width <= 8192 or not 32 <= height <= 8192:
                    raise DemoServiceError("Image dimensions must be between 32 and 8192 pixels.")
                normalized = source.convert("L")
        except (UnidentifiedImageError, OSError) as error:
            raise DemoServiceError("Upload is not a readable PNG or JPEG image.") from error

        resolved_upload_dir = upload_dir.expanduser().resolve()
        if not resolved_upload_dir.is_relative_to(self.database.path.parent):
            raise DemoServiceError(
                "Normalized uploads must remain beside the ignored demo database."
            )
        resolved_upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = resolved_upload_dir / f"{uuid4()}.png"
        try:
            normalized.save(stored_path, format="PNG")
            inference = bundle.predict(stored_path)
            with self.database.session() as session, session.begin():
                study = create_imaging_study(
                    session,
                    patient_key=patient_key,
                    image_path=stored_path,
                    view_position=view_position,
                    source_dataset=source_dataset,
                    image_filename=original_filename,
                )
                prediction = record_model_prediction(
                    session,
                    study_id=study.id,
                    result=inference,
                )
                study_id = study.id
                prediction_id = prediction.id
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise
        return study_id, prediction_id

    def record_review(
        self,
        *,
        study_id: str,
        reviewer_id: str,
        decision: str,
        reviewed_findings: tuple[str, ...],
        severity: str,
        notes: str,
    ) -> str:
        """Record one manual review for the study's immutable prediction."""

        snapshot = self.get_study_workflow(study_id)
        if snapshot.review is not None:
            raise DemoServiceError("This prediction already has a clinician review.")
        try:
            review_input = ClinicianReviewCreate(
                reviewer_id=reviewer_id,
                decision=ReviewDecision(decision),
                reviewed_findings=reviewed_findings,
                severity=Severity(severity),
                notes=notes,
            )
        except ValueError as error:
            raise DemoServiceError(f"Invalid clinician review: {error}") from error
        with self.database.session() as session, session.begin():
            record = record_clinician_review(
                session,
                prediction_id=snapshot.prediction.id,
                review=review_input,
            )
            return record.id

    def generate_draft(self, study_id: str) -> str:
        """Generate only one draft for the current clinician review."""

        snapshot = self.get_study_workflow(study_id)
        if snapshot.review is None:
            raise DemoServiceError("A clinician review is required before draft generation.")
        if snapshot.draft is not None:
            raise DemoServiceError("This clinician review already has a saved draft.")
        record = ClinicalDraftAgent(
            service=self.workflow,
            provider=self.provider,
            prompt_version=self.prompt_version,
            max_agent_turns=self.max_agent_turns,
        ).generate(study_id)
        return record.id

    def approve_draft(
        self,
        *,
        study_id: str,
        draft_id: str,
        approver_id: str,
        approved_summary: str,
        approved_next_steps: tuple[str, ...],
    ) -> str:
        """Approve or edit the current draft without overwriting it."""

        snapshot = self.get_study_workflow(study_id)
        if snapshot.draft is None or snapshot.draft.id != draft_id:
            raise DemoServiceError("The selected draft is not current for this study.")
        if snapshot.approval is not None:
            raise DemoServiceError("This draft already has a clinician approval.")
        approval = self.workflow.approve_clinician_summary(
            draft_id=draft_id,
            approval=ClinicianApprovalInput(
                approver_id=approver_id,
                approved_summary=approved_summary,
                approved_next_steps=approved_next_steps,
            ),
        )
        return approval.id

    def generate_patient_message(self, study_id: str) -> str:
        """Generate exactly one patient message after approval."""

        snapshot = self.get_study_workflow(study_id)
        if snapshot.approval is None:
            raise WorkflowError("Patient messaging is blocked until clinician summary approval.")
        if snapshot.message is not None:
            raise DemoServiceError("This approval already has a patient message.")
        record = PatientMessageAgent(
            service=self.workflow,
            provider=self.provider,
            prompt_version=self.prompt_version,
        ).generate(study_id)
        return record.id

    def get_study_workflow(self, study_id: str) -> StudyWorkflowSnapshot:
        """Load and detach the latest workflow records plus complete event history."""

        with self.database.session() as session:
            study = session.scalar(
                select(ImagingStudy)
                .where(ImagingStudy.id == study_id)
                .options(
                    selectinload(ImagingStudy.patient),
                    selectinload(ImagingStudy.predictions).selectinload(ModelPrediction.findings),
                    selectinload(ImagingStudy.predictions).selectinload(
                        ModelPrediction.localizations
                    ),
                    selectinload(ImagingStudy.predictions).selectinload(ModelPrediction.reviews),
                    selectinload(ImagingStudy.clinical_drafts).selectinload(
                        ClinicalDraftRecord.approval
                    ),
                    selectinload(ImagingStudy.summary_approvals).selectinload(
                        ClinicianSummaryApproval.patient_message
                    ),
                    selectinload(ImagingStudy.patient_messages),
                )
            )
            if study is None or study.patient.is_synthetic is not True:
                raise DemoServiceError(f"Synthetic study does not exist: {study_id}")
            if not study.predictions:
                raise DemoServiceError("The selected study has no model prediction.")

            prediction = max(
                study.predictions,
                key=lambda item: (item.created_at_utc, item.id),
            )
            reviews = list(prediction.reviews)
            review = (
                max(reviews, key=lambda item: (item.created_at_utc, item.id)) if reviews else None
            )
            drafts = [
                item
                for item in study.clinical_drafts
                if review is not None and item.clinician_review_id == review.id
            ]
            draft = max(drafts, key=lambda item: (item.created_at_utc, item.id)) if drafts else None
            approval = draft.approval if draft is not None else None
            message = approval.patient_message if approval is not None else None

            events = self._history_events(
                prediction=prediction,
                reviews=reviews,
                drafts=study.clinical_drafts,
                approvals=study.summary_approvals,
                messages=study.patient_messages,
            )
            return StudyWorkflowSnapshot(
                study_id=study.id,
                patient_id=study.patient.id,
                patient_key=study.patient.patient_key,
                patient_display_name=study.patient.display_name,
                age_years=study.patient.age_years,
                sex=study.patient.sex,
                smoking_status=study.patient.smoking_status,
                symptoms=tuple(study.patient.symptoms),
                history=tuple(study.patient.history),
                image_path=study.image_path,
                image_filename=study.image_filename,
                view_position=study.view_position,
                input_sha256=study.input_sha256,
                source_dataset=study.source_dataset,
                association_notice=study.association_notice,
                workflow_state=self.workflow.workflow_state(study.id),
                prediction=PredictionSnapshot(
                    id=prediction.id,
                    model_version=prediction.model_version,
                    bundle_manifest_sha256=prediction.bundle_manifest_sha256,
                    training_manifest_sha256=prediction.training_manifest_sha256,
                    runtime_device=prediction.runtime_device,
                    created_at_utc=prediction.created_at_utc,
                    findings=tuple(
                        FindingSnapshot(
                            label=finding.label,
                            probability=finding.probability,
                            threshold=finding.threshold,
                            threshold_positive=finding.predicted_positive,
                        )
                        for finding in prediction.findings
                    ),
                    localization_candidates=tuple(
                        BoundingBoxCandidate(
                            label_index=item.label_index,
                            label=item.label,
                            classification_probability=item.classification_probability,
                            classification_threshold=item.classification_threshold,
                            x_min=item.x_min,
                            y_min=item.y_min,
                            x_max=item.x_max,
                            y_max=item.y_max,
                            image_width=item.image_width,
                            image_height=item.image_height,
                            heatmap_threshold=item.heatmap_threshold,
                            feature_map_width=item.feature_map_width,
                            feature_map_height=item.feature_map_height,
                            method=item.method,
                            validation_status=item.validation_status,
                            coordinate_space=item.coordinate_space,
                        )
                        for item in prediction.localizations
                    ),
                ),
                review=self._review_snapshot(review),
                draft=self._draft_snapshot(draft),
                approval=self._approval_snapshot(approval),
                message=self._message_snapshot(message),
                events=events,
            )

    @staticmethod
    def _review_snapshot(review: ClinicianReview | None) -> ReviewSnapshot | None:
        if review is None:
            return None
        return ReviewSnapshot(
            id=review.id,
            decision=review.decision,
            reviewed_findings=tuple(review.reviewed_findings),
            severity=review.severity,
            severity_source=review.severity_source,
            reviewer_id=review.reviewer_id,
            notes=review.notes,
            created_at_utc=review.created_at_utc,
        )

    @staticmethod
    def _draft_snapshot(draft: ClinicalDraftRecord | None) -> DraftSnapshot | None:
        if draft is None:
            return None
        return DraftSnapshot(
            id=draft.id,
            provider_name=draft.provider_name,
            model_name=draft.model_name,
            prompt_version=draft.prompt_version,
            payload=ClinicalDraft.model_validate(draft.draft_payload),
            created_at_utc=draft.created_at_utc,
        )

    @staticmethod
    def _approval_snapshot(
        approval: ClinicianSummaryApproval | None,
    ) -> ApprovalSnapshot | None:
        if approval is None:
            return None
        return ApprovalSnapshot(
            id=approval.id,
            approver_id=approval.approver_id,
            approved_summary=approval.approved_summary,
            approved_next_steps=tuple(approval.approved_next_steps),
            was_edited=approval.was_edited,
            created_at_utc=approval.created_at_utc,
        )

    @staticmethod
    def _message_snapshot(message: PatientMessage | None) -> MessageSnapshot | None:
        if message is None:
            return None
        return MessageSnapshot(
            id=message.id,
            provider_name=message.provider_name,
            model_name=message.model_name,
            prompt_version=message.prompt_version,
            payload=PatientMessageDraft.model_validate(message.message_payload),
            created_at_utc=message.created_at_utc,
        )

    @staticmethod
    def _history_events(
        *,
        prediction: ModelPrediction,
        reviews: list[ClinicianReview],
        drafts: list[ClinicalDraftRecord],
        approvals: list[ClinicianSummaryApproval],
        messages: list[PatientMessage],
    ) -> tuple[HistoryEvent, ...]:
        events = [
            HistoryEvent(
                created_at_utc=prediction.created_at_utc,
                event_type="prediction",
                record_id=prediction.id,
                summary=(
                    f"Saved 14-label output from {prediction.model_version}; "
                    "outputs remain unconfirmed."
                ),
            )
        ]
        events.extend(
            HistoryEvent(
                created_at_utc=review.created_at_utc,
                event_type="clinician_review",
                record_id=review.id,
                summary=(
                    f"Decision {review.decision}; manual severity {review.severity}; "
                    f"{len(review.reviewed_findings)} reviewed finding(s)."
                ),
            )
            for review in reviews
        )
        events.extend(
            HistoryEvent(
                created_at_utc=draft.created_at_utc,
                event_type="llm_draft",
                record_id=draft.id,
                summary=(
                    f"Structured draft from {draft.provider_name}/{draft.model_name}; "
                    "clinician approval required."
                ),
            )
            for draft in drafts
        )
        events.extend(
            HistoryEvent(
                created_at_utc=approval.created_at_utc,
                event_type="clinician_approval",
                record_id=approval.id,
                summary=(
                    "Clinician summary approved"
                    + (" with edits." if approval.was_edited else " without edits.")
                ),
            )
            for approval in approvals
        )
        events.extend(
            HistoryEvent(
                created_at_utc=message.created_at_utc,
                event_type="patient_message",
                record_id=message.id,
                summary="Approval-sourced patient-friendly message created.",
            )
            for message in messages
        )
        return tuple(
            sorted(
                events,
                key=lambda item: (str(item.created_at_utc), item.record_id),
            )
        )
