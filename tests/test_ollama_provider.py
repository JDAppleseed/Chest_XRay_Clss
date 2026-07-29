from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from cxr_poc.llm.providers import (
    DeterministicMockProvider,
    OllamaClinicalNarrative,
    OllamaPatientMessageNarrative,
    OllamaProvider,
    _ollama_generation_schema,
    format_case_context,
)
from cxr_poc.llm.schemas import (
    ApprovedSummaryContext,
    CaseContext,
    ClinicalDraft,
    ClinicianReviewContext,
    ModelFindingContext,
    ModelPredictionContext,
)
from cxr_poc.llm.settings import LLMSettings

PATIENT_ID = "11111111-1111-4111-8111-111111111111"
STUDY_ID = "22222222-2222-4222-8222-222222222222"
PREDICTION_ID = "33333333-3333-4333-8333-333333333333"
REVIEW_ID = "44444444-4444-4444-8444-444444444444"


def _records() -> tuple[CaseContext, ModelPredictionContext, ClinicianReviewContext]:
    case = CaseContext(
        patient_record_id=PATIENT_ID,
        patient_key="SYN-000001",
        study_id=STUDY_ID,
        age_years=52,
        sex="female",
        smoking_status="never",
        symptoms=("synthetic cough",),
        history=("synthetic hypertension",),
        image_filename="study.png",
        view_position="PA",
        source_dataset="NIH ChestX-ray14",
        image_association_notice="Synthetic association only.",
        missing_information=("No real clinical examination is available.",),
    )
    predictions = ModelPredictionContext(
        study_id=STUDY_ID,
        prediction_id=PREDICTION_ID,
        model_version="test-model",
        inference_timestamp=datetime.now(UTC),
        findings=(
            ModelFindingContext(
                label="Effusion",
                probability=0.8,
                threshold=0.5,
                threshold_positive=True,
            ),
        ),
    )
    review = ClinicianReviewContext(
        study_id=STUDY_ID,
        prediction_id=PREDICTION_ID,
        review_id=REVIEW_ID,
        decision="accept",
        reviewed_findings=("Effusion",),
        clinician_assigned_severity="mild",
        clinician_notes="Synthetic review.",
    )
    return case, predictions, review


def test_ollama_provider_uses_loopback_structured_output() -> None:
    case, predictions, review = _records()
    expected = DeterministicMockProvider().generate_clinical_draft(
        case=case,
        predictions=predictions,
        review=review,
    )
    narrative = OllamaClinicalNarrative(
        uncertainty_notes=expected.uncertainty_notes,
        clinician_considerations=expected.clinician_considerations,
        general_educational_options=expected.general_educational_options,
        patient_friendly_explanation=expected.patient_friendly_explanation,
        limitations=expected.limitations,
    )
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def transport(
        method: str,
        path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        calls.append((method, path, payload))
        if path == "/api/tags":
            return {"models": [{"name": "local-cxr:latest"}]}
        return {"message": {"role": "assistant", "content": narrative.model_dump_json()}}

    settings = LLMSettings(
        provider="ollama",
        ollama_model="local-cxr:latest",
    )
    provider = OllamaProvider(settings, transport=transport)

    connection = provider.check_connection()
    generated = provider.generate_clinical_draft(
        case=case,
        predictions=predictions,
        review=review,
    )

    assert connection.provider == "ollama"
    assert connection.credential_source == "not_required"
    assert connection.endpoint == "http://127.0.0.1:11434"
    assert generated == expected
    structured_payload = calls[-1][2]
    assert structured_payload is not None
    assert structured_payload["stream"] is False
    assert structured_payload["format"] == _ollama_generation_schema(OllamaClinicalNarrative)
    assert structured_payload["options"]["temperature"] == 0
    assert structured_payload["options"]["num_predict"] == 2048
    assert format_case_context(case) == generated.relevant_synthetic_patient_context


def test_ollama_generation_schema_defers_large_limits_to_pydantic() -> None:
    full_schema = ClinicalDraft.model_json_schema()
    generation_schema = _ollama_generation_schema(ClinicalDraft)

    assert "maxLength" in json.dumps(full_schema)
    assert "maxLength" not in json.dumps(generation_schema)
    assert generation_schema["required"] == full_schema["required"]
    assert generation_schema["additionalProperties"] is False


def test_ollama_repairs_one_invalid_structured_response() -> None:
    case, predictions, review = _records()
    valid = OllamaClinicalNarrative(
        uncertainty_notes=("Unconfirmed output.",),
        clinician_considerations=("Correlate with the synthetic context.",),
        general_educational_options=("Discuss educational follow-up.",),
        patient_friendly_explanation="This is an unconfirmed synthetic result.",
        limitations=("Synthetic demonstration only.",),
    )
    payloads: list[dict[str, Any]] = []

    def transport(
        _method: str,
        _path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        assert payload is not None
        payloads.append(payload)
        if len(payloads) == 1:
            return {
                "message": {
                    "content": valid.model_copy(
                        update={"general_educational_options": ("",)}
                    ).model_dump_json()
                }
            }
        return {"message": {"content": valid.model_dump_json()}}

    provider = OllamaProvider(
        LLMSettings(provider="ollama", ollama_model="local-cxr:latest"),
        transport=transport,
    )

    generated = provider.generate_clinical_draft(
        case=case,
        predictions=predictions,
        review=review,
    )

    assert generated.study_id == STUDY_ID
    assert generated.general_educational_options == ("Discuss educational follow-up.",)
    assert len(payloads) == 2
    assert payloads[1]["messages"][-2]["role"] == "assistant"
    assert "Repair the JSON" in payloads[1]["messages"][-1]["content"]


def test_ollama_patient_message_preserves_approved_content_in_code() -> None:
    approved = ApprovedSummaryContext(
        study_id=STUDY_ID,
        approval_id="55555555-5555-4555-8555-555555555555",
        approved_summary="Exact approved summary.",
        approved_next_steps=("Exact approved step.",),
    )
    narrative = OllamaPatientMessageNarrative(
        questions_for_clinician=("What should I ask about this educational summary?",)
    )

    def transport(
        _method: str,
        _path: str,
        _payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return {"message": {"content": narrative.model_dump_json()}}

    provider = OllamaProvider(
        LLMSettings(provider="ollama", ollama_model="local-cxr:latest"),
        transport=transport,
    )
    message = provider.generate_patient_message(approved)

    assert message.study_id == approved.study_id
    assert message.approval_id == approved.approval_id
    assert message.summary == approved.approved_summary
    assert message.approved_next_steps == approved.approved_next_steps
    assert message.questions_for_clinician == narrative.questions_for_clinician
    assert "Not for clinical use" in message.safety_disclaimer


def test_ollama_configuration_rejects_non_loopback_endpoints() -> None:
    with pytest.raises(ValidationError, match="loopback"):
        LLMSettings(
            provider="ollama",
            ollama_base_url="http://192.168.1.50:11434",
        )
