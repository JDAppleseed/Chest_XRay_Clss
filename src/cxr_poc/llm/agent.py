"""Bounded agents for structured drafts and approval-gated patient messages."""

from __future__ import annotations

from uuid import uuid4

from pydantic import ValidationError

from cxr_poc.database.models import ClinicalDraftRecord, PatientMessage
from cxr_poc.llm.providers import (
    LLMProvider,
    ToolCallingLLMProvider,
    format_case_context,
)
from cxr_poc.llm.schemas import (
    CaseContext,
    ClinicalDraft,
    ClinicianReviewContext,
    ModelPredictionContext,
    PatientMessageDraft,
    build_grounded_claims,
)
from cxr_poc.llm.tools import ToolRegistry
from cxr_poc.workflow.service import WorkflowService


class AgentError(RuntimeError):
    """Raised when provider output violates a bounded workflow contract."""

    def __init__(self, message: str, *, display_content: str | None = None) -> None:
        super().__init__(message)
        self.display_content = display_content


class ClinicalDraftAgent:
    """One-shot agent with isolated context and three approved read tools."""

    def __init__(
        self,
        *,
        service: WorkflowService,
        provider: LLMProvider,
        prompt_version: str,
        max_agent_turns: int = 3,
    ) -> None:
        if not 1 <= max_agent_turns <= 5:
            raise ValueError("max_agent_turns must be between 1 and 5.")
        self._service = service
        self._provider = provider
        self._prompt_version = prompt_version
        self._max_agent_turns = max_agent_turns

    def generate(self, study_id: str) -> ClinicalDraftRecord:
        """Generate, validate, and transactionally persist one isolated draft."""

        registry = ToolRegistry(self._service, max_calls=3)
        if isinstance(self._provider, ToolCallingLLMProvider):
            generated_draft = self._provider.generate_clinical_draft_with_tools(
                study_id=study_id,
                registry=registry,
                max_turns=self._max_agent_turns,
            )
            results = registry.results
            case_result = results.get("get_case_context")
            prediction_result = results.get("get_model_predictions")
            review_result = results.get("get_clinician_review")
        else:
            case_result = registry.execute("get_case_context", {"study_id": study_id})
            prediction_result = registry.execute(
                "get_model_predictions",
                {"study_id": study_id},
            )
            review_result = registry.execute("get_clinician_review", {"study_id": study_id})
            generated_draft = self._provider.generate_clinical_draft(
                case=case_result,
                predictions=prediction_result,
                review=review_result,
            )
        if not isinstance(case_result, CaseContext):
            raise AgentError("Case-context tool returned an unexpected result.")
        if not isinstance(prediction_result, ModelPredictionContext):
            raise AgentError("Prediction tool returned an unexpected result.")
        if not isinstance(review_result, ClinicianReviewContext):
            raise AgentError("Review tool returned an unexpected result.")

        if self._max_agent_turns < 1:
            raise AgentError("No provider turns are available.")
        try:
            draft = ClinicalDraft.model_validate(generated_draft.model_dump(mode="python"))
        except (AttributeError, ValidationError) as error:
            raise AgentError("Provider returned an invalid clinical draft.") from error
        try:
            self._validate_draft(
                draft=draft,
                case=case_result,
                predictions=prediction_result,
                review=review_result,
            )
        except AgentError as error:
            raise AgentError(
                str(error),
                display_content=draft.model_dump_json(indent=2),
            ) from error
        return self._service.save_clinical_draft(
            agent_run_id=str(uuid4()),
            draft=draft,
            provider_name=self._provider.provider_name,
            model_name=self._provider.model_name,
            prompt_version=self._prompt_version,
            prediction_id=prediction_result.prediction_id,
            clinician_review_id=review_result.review_id,
            tool_executions=registry.executions,
        )

    @staticmethod
    def _validate_draft(
        *,
        draft: ClinicalDraft,
        case: CaseContext,
        predictions: ModelPredictionContext,
        review: ClinicianReviewContext,
    ) -> None:
        """Fail closed when provider content diverges from approved sources."""

        if draft.study_id != case.study_id:
            raise AgentError("Draft study ID differs from the requested study.")
        if draft.potential_imaging_findings != review.reviewed_findings:
            raise AgentError(
                "Draft findings must exactly match simulated-clinician-reviewed findings."
            )
        if draft.relevant_synthetic_patient_context != format_case_context(case):
            raise AgentError("Draft synthetic context differs from the approved case context.")
        if draft.missing_or_conflicting_information != case.missing_information:
            raise AgentError("Draft missing-information list differs from the case context.")
        expected_sources = (
            case.patient_record_id,
            case.study_id,
            predictions.prediction_id,
            review.review_id,
        )
        if draft.source_record_identifiers != expected_sources:
            raise AgentError("Draft source identifiers are incomplete or inconsistent.")
        expected_claims = build_grounded_claims(
            case=case,
            predictions=predictions,
            review=review,
        )
        if draft.grounded_claims != expected_claims:
            raise AgentError(
                "Draft grounded-claim ledger differs from the application-built source ledger."
            )
        severity_statement = (
            f"Simulated clinician-assigned severity: {review.clinician_assigned_severity}."
        )
        if severity_statement not in draft.clinician_considerations:
            raise AgentError("Draft does not preserve manually assigned severity.")


class PatientMessageAgent:
    """Generate only from an already-approved summary context."""

    def __init__(
        self,
        *,
        service: WorkflowService,
        provider: LLMProvider,
        prompt_version: str,
    ) -> None:
        self._service = service
        self._provider = provider
        self._prompt_version = prompt_version

    def generate(self, study_id: str) -> PatientMessage:
        """Fail closed before approval, otherwise persist approved-only content."""

        approved = self._service.get_approved_summary(study_id)
        try:
            generated_message = self._provider.generate_patient_message(approved)
            message = PatientMessageDraft.model_validate(
                generated_message.model_dump(mode="python")
            )
        except (AttributeError, ValidationError) as error:
            raise AgentError("Provider returned an invalid patient message.") from error
        return self._service.save_patient_message(
            message=message,
            provider_name=self._provider.provider_name,
            model_name=self._provider.model_name,
            prompt_version=self._prompt_version,
        )
