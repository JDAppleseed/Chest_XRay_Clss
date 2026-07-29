"""Validated workflow service between approved tools and SQLAlchemy."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from cxr_poc.database.models import (
    ClinicalDraftRecord,
    ClinicianReview,
    ClinicianSummaryApproval,
    ImagingStudy,
    ModelPrediction,
    PatientMessage,
    ToolExecutionLog,
)
from cxr_poc.database.repository import Database
from cxr_poc.llm.schemas import (
    ApprovedSummaryContext,
    CaseContext,
    ClinicalDraft,
    ClinicianApprovalInput,
    ClinicianReviewContext,
    ModelFindingContext,
    ModelPredictionContext,
    PatientMessageDraft,
    ToolExecution,
    WorkflowState,
    build_grounded_claims,
)


class WorkflowError(RuntimeError):
    """Raised when a requested workflow transition is not permitted."""


class WorkflowService:
    """Narrow service API; LLM providers never receive a database session."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def initialize(self) -> None:
        """Create new milestone tables without changing existing rows."""

        self.database.initialize()

    def get_case_context(self, study_id: str) -> CaseContext:
        """Return minimum explicitly synthetic context for one study."""

        with self.database.session() as session:
            study = session.scalar(
                select(ImagingStudy)
                .where(ImagingStudy.id == study_id)
                .options(selectinload(ImagingStudy.patient))
            )
            if study is None or study.patient.is_synthetic is not True:
                raise WorkflowError(f"Synthetic study does not exist: {study_id}")
            return CaseContext(
                patient_record_id=study.patient.id,
                patient_key=study.patient.patient_key,
                study_id=study.id,
                age_years=study.patient.age_years,
                sex=study.patient.sex,
                smoking_status=study.patient.smoking_status,
                symptoms=tuple(study.patient.symptoms),
                history=tuple(study.patient.history),
                image_filename=study.image_filename,
                view_position=study.view_position,
                source_dataset=study.source_dataset,
                image_association_notice=study.association_notice,
                missing_information=(
                    "Medication information is not recorded in this synthetic case.",
                    "Allergy information is not recorded in this synthetic case.",
                    "Vital signs are not recorded in this synthetic case.",
                    "No real clinical examination or corroborating test data are available.",
                ),
            )

    def get_model_predictions(self, study_id: str) -> ModelPredictionContext:
        """Return the latest immutable prediction as explicitly unconfirmed output."""

        with self.database.session() as session:
            prediction = session.scalar(
                select(ModelPrediction)
                .where(ModelPrediction.study_id == study_id)
                .options(selectinload(ModelPrediction.findings))
                .order_by(
                    ModelPrediction.created_at_utc.desc(),
                    ModelPrediction.id.desc(),
                )
            )
            if prediction is None:
                raise WorkflowError(f"Study has no model prediction: {study_id}")
            return ModelPredictionContext(
                study_id=study_id,
                prediction_id=prediction.id,
                model_version=prediction.model_version,
                inference_timestamp=prediction.created_at_utc,
                findings=tuple(
                    ModelFindingContext(
                        label=finding.label,
                        probability=finding.probability,
                        threshold=finding.threshold,
                        threshold_positive=finding.predicted_positive,
                    )
                    for finding in prediction.findings
                ),
            )

    def get_clinician_review(self, study_id: str) -> ClinicianReviewContext:
        """Return the latest manual review for the latest prediction."""

        predictions = self.get_model_predictions(study_id)
        with self.database.session() as session:
            review = session.scalar(
                select(ClinicianReview)
                .where(ClinicianReview.prediction_id == predictions.prediction_id)
                .order_by(
                    ClinicianReview.created_at_utc.desc(),
                    ClinicianReview.id.desc(),
                )
            )
            if review is None:
                raise WorkflowError("A clinician review is required before draft generation.")
            return ClinicianReviewContext(
                study_id=study_id,
                prediction_id=review.prediction_id,
                review_id=review.id,
                decision=review.decision,
                reviewed_findings=tuple(review.reviewed_findings),
                clinician_assigned_severity=review.severity,
                severity_source=review.severity_source,
                clinician_notes=review.notes,
            )

    def save_clinical_draft(
        self,
        *,
        agent_run_id: str,
        draft: ClinicalDraft,
        provider_name: str,
        model_name: str,
        prompt_version: str,
        prediction_id: str,
        clinician_review_id: str,
        tool_executions: tuple[ToolExecution, ...],
    ) -> ClinicalDraftRecord:
        """Persist a validated draft and sanitized logs in one transaction."""

        case_context = self.get_case_context(draft.study_id)
        prediction_context = self.get_model_predictions(draft.study_id)
        review_context = self.get_clinician_review(draft.study_id)
        if prediction_context.prediction_id != prediction_id:
            raise WorkflowError("Draft prediction is not the latest validated prediction.")
        if review_context.review_id != clinician_review_id:
            raise WorkflowError("Draft review is not the latest validated clinician review.")
        if draft.grounded_claims != build_grounded_claims(
            case=case_context,
            predictions=prediction_context,
            review=review_context,
        ):
            raise WorkflowError(
                "Draft grounded-claim ledger does not match validated source records."
            )

        with self.database.session() as session, session.begin():
            study = session.scalar(
                select(ImagingStudy)
                .where(ImagingStudy.id == draft.study_id)
                .options(selectinload(ImagingStudy.patient))
            )
            prediction = session.get(ModelPrediction, prediction_id)
            review = session.get(ClinicianReview, clinician_review_id)
            if study is None or prediction is None or review is None:
                raise WorkflowError("Draft source records are missing.")
            if prediction.study_id != study.id or review.prediction_id != prediction.id:
                raise WorkflowError("Draft source records do not describe one study.")
            expected_sources = (
                study.patient.id,
                study.id,
                prediction.id,
                review.id,
            )
            if draft.source_record_identifiers != expected_sources:
                raise WorkflowError("Draft source identifiers do not match persisted records.")
            expected_tools = (
                "get_case_context",
                "get_model_predictions",
                "get_clinician_review",
            )
            if tuple(item.tool_name for item in tool_executions) != expected_tools:
                raise WorkflowError(
                    "Draft tool audit must contain exactly the approved read sequence."
                )
            if any(
                item.result_status != "success" or item.arguments != {"study_id": study.id}
                for item in tool_executions
            ):
                raise WorkflowError("Draft tool audit contains a failed or mismatched execution.")

            record = ClinicalDraftRecord(
                agent_run_id=agent_run_id,
                study_id=study.id,
                prediction_id=prediction.id,
                clinician_review_id=review.id,
                provider_name=provider_name,
                model_name=model_name,
                prompt_version=prompt_version,
                draft_payload=draft.model_dump(mode="json"),
                source_record_ids=list(draft.source_record_identifiers),
                requires_clinician_review=True,
                educational_only=True,
                clinical_use=False,
                tool_logs=[
                    ToolExecutionLog(
                        agent_run_id=agent_run_id,
                        study_id=study.id,
                        tool_name=execution.tool_name,
                        arguments=execution.arguments,
                        result_status=execution.result_status,
                        executed_at_utc=execution.executed_at_utc,
                    )
                    for execution in tool_executions
                ],
            )
            session.add(record)
            session.flush()
            return record

    def approve_clinician_summary(
        self,
        *,
        draft_id: str,
        approval: ClinicianApprovalInput,
    ) -> ClinicianSummaryApproval:
        """Append an explicit clinician approval or edited approval."""

        with self.database.session() as session, session.begin():
            draft_record = session.get(ClinicalDraftRecord, draft_id)
            if draft_record is None:
                raise WorkflowError(f"Clinical draft does not exist: {draft_id}")
            existing = session.scalar(
                select(ClinicianSummaryApproval).where(
                    ClinicianSummaryApproval.draft_id == draft_record.id
                )
            )
            if existing is not None:
                raise WorkflowError("This clinical draft already has an approval.")
            draft = ClinicalDraft.model_validate(draft_record.draft_payload)
            was_edited = (
                approval.approved_summary != draft.patient_friendly_explanation
                or approval.approved_next_steps != draft.general_educational_options
            )
            persisted = ClinicianSummaryApproval(
                draft_id=draft_record.id,
                study_id=draft_record.study_id,
                approver_id=approval.approver_id,
                approved_summary=approval.approved_summary,
                approved_next_steps=list(approval.approved_next_steps),
                was_edited=was_edited,
                educational_only=True,
                clinical_use=False,
            )
            session.add(persisted)
            session.flush()
            return persisted

    def get_approved_summary(self, study_id: str) -> ApprovedSummaryContext:
        """Return approved content only, failing closed before approval."""

        with self.database.session() as session:
            approval = session.scalar(
                select(ClinicianSummaryApproval)
                .where(ClinicianSummaryApproval.study_id == study_id)
                .order_by(
                    ClinicianSummaryApproval.created_at_utc.desc(),
                    ClinicianSummaryApproval.id.desc(),
                )
            )
            if approval is None:
                raise WorkflowError(
                    "Patient messaging is blocked until clinician summary approval."
                )
            return ApprovedSummaryContext(
                study_id=approval.study_id,
                approval_id=approval.id,
                approved_summary=approval.approved_summary,
                approved_next_steps=tuple(approval.approved_next_steps),
            )

    def save_patient_message(
        self,
        *,
        message: PatientMessageDraft,
        provider_name: str,
        model_name: str,
        prompt_version: str,
    ) -> PatientMessage:
        """Persist a patient message only from its referenced approval."""

        with self.database.session() as session, session.begin():
            approval = session.get(ClinicianSummaryApproval, message.approval_id)
            if approval is None or approval.study_id != message.study_id:
                raise WorkflowError(
                    "Patient message approval is missing or belongs to another study."
                )
            existing = session.scalar(
                select(PatientMessage).where(PatientMessage.approval_id == approval.id)
            )
            if existing is not None:
                raise WorkflowError("This approval already has a patient message.")
            if message.summary != approval.approved_summary or message.approved_next_steps != tuple(
                approval.approved_next_steps
            ):
                raise WorkflowError("Patient message content differs from the approved summary.")
            persisted = PatientMessage(
                study_id=approval.study_id,
                approval_id=approval.id,
                provider_name=provider_name,
                model_name=model_name,
                prompt_version=prompt_version,
                message_payload=message.model_dump(mode="json"),
                educational_only=True,
                clinical_use=False,
            )
            session.add(persisted)
            session.flush()
            return persisted

    def workflow_state(self, study_id: str) -> WorkflowState:
        """Compute the furthest valid persisted workflow state."""

        with self.database.session() as session:
            if session.scalar(
                select(PatientMessage.id).where(PatientMessage.study_id == study_id).limit(1)
            ):
                return WorkflowState.PATIENT_MESSAGE_CREATED
            if session.scalar(
                select(ClinicianSummaryApproval.id)
                .where(ClinicianSummaryApproval.study_id == study_id)
                .limit(1)
            ):
                return WorkflowState.CLINICIAN_SUMMARY_APPROVED
            if session.scalar(
                select(ClinicianReview.id)
                .join(ModelPrediction)
                .where(ModelPrediction.study_id == study_id)
                .limit(1)
            ):
                return WorkflowState.CLINICIAN_REVIEWED
            if session.scalar(
                select(ModelPrediction.id).where(ModelPrediction.study_id == study_id).limit(1)
            ):
                return WorkflowState.PREDICTED
        raise WorkflowError(f"Study has no prediction workflow: {study_id}")
