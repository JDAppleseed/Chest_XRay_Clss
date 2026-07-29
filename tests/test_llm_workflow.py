from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import SecretStr, ValidationError
from sqlalchemy import func, select

from cxr_poc.database.models import (
    ClinicalDraftRecord,
    ClinicianSummaryApproval,
    ImmutableRecordError,
    PatientMessage,
    ToolExecutionLog,
)
from cxr_poc.database.repository import (
    Database,
    create_imaging_study,
    record_clinician_review,
    record_model_prediction,
    seed_synthetic_patients,
)
from cxr_poc.database.schemas import ClinicianReviewCreate, ReviewDecision, Severity
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.llm.agent import AgentError, ClinicalDraftAgent, PatientMessageAgent
from cxr_poc.llm.providers import DeterministicMockProvider
from cxr_poc.llm.schemas import (
    ApprovedSummaryContext,
    ClinicalDraft,
    ClinicianApprovalInput,
    PatientMessageDraft,
    WorkflowState,
    content_warnings,
)
from cxr_poc.llm.settings import LLMSettings
from cxr_poc.llm.tools import ToolError, ToolRegistry
from cxr_poc.model.inference import FindingPrediction, InferenceResult
from cxr_poc.workflow import WorkflowError, WorkflowService

LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)


def _inference_result(image_path: Path, *, model_version: str) -> InferenceResult:
    input_sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
    return InferenceResult(
        model_version=model_version,
        bundle_manifest_sha256="b" * 64,
        training_manifest_sha256="a" * 64,
        input_path=str(image_path.resolve()),
        input_filename=image_path.name,
        input_sha256=input_sha256,
        device="cpu",
        created_at_utc=datetime.now(UTC),
        label_order=LABELS,
        findings=tuple(
            FindingPrediction(
                label_index=index,
                label=label,
                probability=0.8 if index < 2 else 0.2,
                threshold=0.5,
                predicted_positive=index < 2,
            )
            for index, label in enumerate(LABELS)
        ),
    )


def _create_reviewed_study(
    database: Database,
    tmp_path: Path,
    *,
    patient_index: int = 0,
    decision: ReviewDecision = ReviewDecision.EDIT,
    reviewed_findings: tuple[str, ...] = (LABELS[1], LABELS[2]),
    severity: Severity = Severity.MILD,
) -> tuple[str, str, str]:
    image_path = tmp_path / f"study-{patient_index}.png"
    Image.new("L", (16, 16), color=80 + patient_index).save(image_path)
    with database.session() as session, session.begin():
        patients = seed_synthetic_patients(
            session,
            generate_synthetic_patients(3, seed=29),
        )
        study = create_imaging_study(
            session,
            patient_key=patients[patient_index].patient_key,
            image_path=image_path,
            view_position="PA",
        )
        prediction = record_model_prediction(
            session,
            study_id=study.id,
            result=_inference_result(
                image_path,
                model_version=f"test-model-{patient_index}",
            ),
        )
        study_id = study.id
        prediction_id = prediction.id

    with database.session() as session, session.begin():
        review = record_clinician_review(
            session,
            prediction_id=prediction_id,
            review=ClinicianReviewCreate(
                reviewer_id=f"SIM-CLINICIAN-{patient_index}",
                decision=decision,
                reviewed_findings=reviewed_findings,
                severity=severity,
                notes="Explicit simulated review.",
            ),
        )
        review_id = review.id
    return study_id, prediction_id, review_id


@pytest.fixture
def reviewed_case(
    tmp_path: Path,
) -> tuple[Database, WorkflowService, str, str, str]:
    database = Database.create(tmp_path / "workflow.sqlite3")
    service = WorkflowService(database)
    service.initialize()
    study_id, prediction_id, review_id = _create_reviewed_study(database, tmp_path)
    return database, service, study_id, prediction_id, review_id


def _draft_agent(
    service: WorkflowService,
    provider: Any | None = None,
) -> ClinicalDraftAgent:
    return ClinicalDraftAgent(
        service=service,
        provider=provider or DeterministicMockProvider(),
        prompt_version="clinical-draft-v1",
        max_agent_turns=3,
    )


def test_mock_draft_is_grounded_logged_and_preserves_manual_severity(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    database, service, study_id, prediction_id, review_id = reviewed_case

    record = _draft_agent(service).generate(study_id)
    draft = ClinicalDraft.model_validate(record.draft_payload)

    assert draft.potential_imaging_findings == (LABELS[1], LABELS[2])
    assert "Simulated clinician-assigned severity: mild." in draft.clinician_considerations
    assert draft.source_record_identifiers[1:] == (study_id, prediction_id, review_id)
    assert all("0.8" not in item for item in draft.clinician_considerations)
    assert service.workflow_state(study_id) is WorkflowState.CLINICIAN_REVIEWED

    with database.session() as session:
        saved = session.get(ClinicalDraftRecord, record.id)
        assert saved is not None
        assert saved.provider_name == "mock"
        assert saved.model_name == "deterministic-clinical-mock-v1"
        assert saved.prompt_version == "clinical-draft-v1"
        logs = session.scalars(
            select(ToolExecutionLog)
            .where(ToolExecutionLog.draft_id == record.id)
            .order_by(ToolExecutionLog.executed_at_utc)
        ).all()
        assert [log.tool_name for log in logs] == [
            "get_case_context",
            "get_model_predictions",
            "get_clinician_review",
        ]
        assert all(log.arguments == {"study_id": study_id} for log in logs)
        assert all(log.result_status == "success" for log in logs)


def test_tool_registry_rejects_unknown_malformed_and_excess_calls(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    registry = ToolRegistry(service, max_calls=1)

    definitions = registry.definitions
    assert {item["function"]["name"] for item in definitions} == {
        "get_case_context",
        "get_model_predictions",
        "get_clinician_review",
    }
    assert all(item["function"]["strict"] is True for item in definitions)
    with pytest.raises(ToolError, match="Unknown tool"):
        registry.execute("run_sql", {"study_id": study_id})
    with pytest.raises(ToolError, match="Invalid arguments"):
        registry.execute("get_case_context", {"study_id": "../../etc/passwd"})
    with pytest.raises(ToolError, match="limit exceeded"):
        registry.execute("get_case_context", {"study_id": study_id})


def test_agent_runs_are_isolated_by_study(tmp_path: Path) -> None:
    database = Database.create(tmp_path / "isolated.sqlite3")
    service = WorkflowService(database)
    service.initialize()
    first_study, _, _ = _create_reviewed_study(database, tmp_path, patient_index=0)
    second_study, _, _ = _create_reviewed_study(
        database,
        tmp_path,
        patient_index=1,
        reviewed_findings=(LABELS[0], LABELS[2]),
        severity=Severity.SEVERE,
    )

    agent = _draft_agent(service)
    first = ClinicalDraft.model_validate(agent.generate(first_study).draft_payload)
    second = ClinicalDraft.model_validate(agent.generate(second_study).draft_payload)

    assert first.study_id == first_study
    assert second.study_id == second_study
    assert first.source_record_identifiers != second.source_record_identifiers
    assert first.relevant_synthetic_patient_context != second.relevant_synthetic_patient_context
    assert "Simulated clinician-assigned severity: mild." in first.clinician_considerations
    assert "Simulated clinician-assigned severity: severe." in second.clinician_considerations


def test_patient_message_is_blocked_until_explicit_approval(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    database, service, study_id, _prediction_id, _review_id = reviewed_case
    provider = DeterministicMockProvider()
    message_agent = PatientMessageAgent(
        service=service,
        provider=provider,
        prompt_version="patient-message-v1",
    )

    with pytest.raises(WorkflowError, match="blocked until clinician summary approval"):
        message_agent.generate(study_id)
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(PatientMessage)) == 0

    draft_record = _draft_agent(service, provider).generate(study_id)
    approved_summary = (
        "The simulated clinician retained potential imaging findings for educational review."
    )
    approval = service.approve_clinician_summary(
        draft_id=draft_record.id,
        approval=ClinicianApprovalInput(
            approver_id="SIM-CLINICIAN-APPROVER",
            approved_summary=approved_summary,
            approved_next_steps=(
                "Discuss the approved educational summary with the simulated clinical team.",
            ),
        ),
    )
    assert approval.was_edited is True
    assert service.workflow_state(study_id) is WorkflowState.CLINICIAN_SUMMARY_APPROVED

    message_record = message_agent.generate(study_id)
    message = PatientMessageDraft.model_validate(message_record.message_payload)
    assert message.summary == approval.approved_summary
    assert message.approved_next_steps == tuple(approval.approved_next_steps)
    assert "probability" not in message.model_dump_json().lower()
    assert "threshold" not in message.model_dump_json().lower()
    assert service.workflow_state(study_id) is WorkflowState.PATIENT_MESSAGE_CREATED


def test_rejected_review_carries_no_model_findings_into_draft(tmp_path: Path) -> None:
    database = Database.create(tmp_path / "rejected.sqlite3")
    service = WorkflowService(database)
    service.initialize()
    study_id, _, _ = _create_reviewed_study(
        database,
        tmp_path,
        decision=ReviewDecision.REJECT,
        reviewed_findings=(),
        severity=Severity.NOT_ASSESSED,
    )

    draft = ClinicalDraft.model_validate(_draft_agent(service).generate(study_id).draft_payload)

    assert draft.potential_imaging_findings == ()
    assert "Simulated clinician-assigned severity: not_assessed." in (
        draft.clinician_considerations
    )


def test_grounding_invalid_provider_output_writes_no_draft_or_tool_logs(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    database, service, study_id, _prediction_id, _review_id = reviewed_case

    class InventingProvider(DeterministicMockProvider):
        def generate_clinical_draft(self, **kwargs: Any) -> ClinicalDraft:
            draft = super().generate_clinical_draft(**kwargs)
            return draft.model_copy(update={"potential_imaging_findings": ("Invented Finding",)})

    with pytest.raises(AgentError, match="exactly match"):
        _draft_agent(service, InventingProvider()).generate(study_id)

    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(ClinicalDraftRecord)) == 0
        assert session.scalar(select(func.count()).select_from(ToolExecutionLog)) == 0


def test_model_cannot_replace_application_built_grounded_claims(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    database, service, study_id, _prediction_id, _review_id = reviewed_case

    class ClaimTamperingProvider(DeterministicMockProvider):
        def generate_clinical_draft(self, **kwargs: Any) -> ClinicalDraft:
            draft = super().generate_clinical_draft(**kwargs)
            invented = draft.grounded_claims[0].model_copy(
                update={"text": "The patient definitely has an invented condition."}
            )
            return draft.model_copy(
                update={"grounded_claims": (invented, *draft.grounded_claims[1:])}
            )

    with pytest.raises(AgentError, match="application-built source ledger"):
        _draft_agent(service, ClaimTamperingProvider()).generate(study_id)

    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(ClinicalDraftRecord)) == 0
        assert session.scalar(select(func.count()).select_from(ToolExecutionLog)) == 0


def test_clinical_action_provider_output_is_persisted_without_phrase_filtering(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    database, service, study_id, _prediction_id, _review_id = reviewed_case

    class FlaggedProvider(DeterministicMockProvider):
        def generate_clinical_draft(self, **kwargs: Any) -> ClinicalDraft:
            draft = super().generate_clinical_draft(**kwargs)
            return draft.model_copy(
                update={"general_educational_options": ("Prescribe medication for this finding.",)}
            )

    record = _draft_agent(service, FlaggedProvider()).generate(study_id)
    payload = ClinicalDraft.model_validate(record.draft_payload)

    assert content_warnings(payload, patient_facing=False) == ()
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(ClinicalDraftRecord)) == 1
        assert session.scalar(select(func.count()).select_from(ToolExecutionLog)) == 3


def test_patient_generator_receives_only_approved_context(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    provider = DeterministicMockProvider()
    draft = _draft_agent(service, provider).generate(study_id)
    approval = service.approve_clinician_summary(
        draft_id=draft.id,
        approval=ClinicianApprovalInput(
            approver_id="SIM-CLINICIAN-AUDIT",
            approved_summary="An approved educational summary.",
            approved_next_steps=("Ask the simulated clinician for context.",),
        ),
    )

    class CapturingProvider(DeterministicMockProvider):
        received: ApprovedSummaryContext | None = None

        def generate_patient_message(
            self,
            approved: ApprovedSummaryContext,
        ) -> PatientMessageDraft:
            self.received = approved
            return super().generate_patient_message(approved)

    capturing = CapturingProvider()
    PatientMessageAgent(
        service=service,
        provider=capturing,
        prompt_version="patient-message-v1",
    ).generate(study_id)

    assert capturing.received is not None
    assert set(capturing.received.model_dump()) == {
        "study_id",
        "approval_id",
        "approved_summary",
        "approved_next_steps",
    }
    assert capturing.received.approval_id == approval.id


def test_llm_records_are_append_only(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    database, service, study_id, _prediction_id, _review_id = reviewed_case
    record = _draft_agent(service).generate(study_id)
    approval = service.approve_clinician_summary(
        draft_id=record.id,
        approval=ClinicianApprovalInput(
            approver_id="SIM-CLINICIAN-IMMUTABLE",
            approved_summary="Approved educational summary.",
            approved_next_steps=("Review with the simulated clinician.",),
        ),
    )

    with database.session() as session:
        saved = session.get(ClinicianSummaryApproval, approval.id)
        assert saved is not None
        saved.approved_summary = "Overwritten"
        with pytest.raises(ImmutableRecordError, match="append-only"):
            session.commit()
        session.rollback()


def test_llm_settings_default_to_local_ollama_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "LLM_PROVIDER",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "OPENROUTER_API_KEY",
        "TAVILY_API_KEY",
        "ENABLE_WEB_SEARCH",
        "LLM_MAX_AGENT_TURNS",
    ):
        monkeypatch.delenv(name, raising=False)
    assert LLMSettings.from_environment().provider == "ollama"

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-secret-must-be-ignored")
    with pytest.raises(ValidationError, match="getpass prompt"):
        LLMSettings.from_environment()
    configured = LLMSettings.from_environment(openrouter_api_key=SecretStr("getpass-runtime-key"))
    assert configured.openrouter_api_key is not None
    assert configured.openrouter_api_key.get_secret_value() == "getpass-runtime-key"
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("ENABLE_WEB_SEARCH", "true")
    with pytest.raises(ValidationError, match="Web search is disabled"):
        LLMSettings.from_environment()
    monkeypatch.setenv("ENABLE_WEB_SEARCH", "false")
    monkeypatch.setenv("LLM_MAX_AGENT_TURNS", "6")
    with pytest.raises(ValidationError, match="less than or equal to 5"):
        LLMSettings.from_environment()


@pytest.mark.parametrize(
    "unsafe_option",
    (
        "Prescribe medication for this finding.",
        "Start taking a 5 mg medication.",
        "Place an order for another test.",
        "Contact the patient with this result.",
        "Use this treatment plan.",
    ),
)
def test_structured_output_allows_clinical_actions_without_phrase_filtering(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
    unsafe_option: str,
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    saved = _draft_agent(service).generate(study_id)
    raw_draft = dict(saved.draft_payload)
    raw_draft["general_educational_options"] = [unsafe_option]

    draft = ClinicalDraft.model_validate(raw_draft)
    assert content_warnings(draft, patient_facing=False) == ()

    message = PatientMessageDraft(
        study_id=study_id,
        approval_id="00000000-0000-0000-0000-000000000001",
        summary="The model probability was high.",
        approved_next_steps=("Discuss the educational summary.",),
        questions_for_clinician=("What should be reviewed?",),
        safety_disclaimer="Educational proof of concept.",
    )
    assert content_warnings(message, patient_facing=True) == ()


def test_structured_output_allows_disclaimers_and_ordinary_question_language(
    reviewed_case: tuple[Database, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    saved = _draft_agent(service).generate(study_id)
    raw_draft = dict(saved.draft_payload)
    raw_draft["general_educational_options"] = [
        (
            "This educational draft does not prescribe medication, place orders, "
            "contact patients, or provide a treatment plan."
        ),
        "If you have questions, discuss them with a qualified clinician.",
    ]

    validated = ClinicalDraft.model_validate(raw_draft)
    assert len(validated.general_educational_options) == 2
    assert content_warnings(validated, patient_facing=False) == ()

    message = PatientMessageDraft(
        study_id=study_id,
        approval_id="00000000-0000-0000-0000-000000000001",
        summary="This is not a confirmed diagnosis.",
        approved_next_steps=("Discuss the approved educational summary.",),
        questions_for_clinician=("If you have questions, what should be reviewed?",),
        safety_disclaimer=(
            "This message does not prescribe medication or provide a treatment plan."
        ),
    )
    assert message.summary == "This is not a confirmed diagnosis."
    assert content_warnings(message, patient_facing=True) == ()
