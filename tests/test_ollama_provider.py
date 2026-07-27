from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from cxr_poc.llm.providers import (
    DeterministicMockProvider,
    OllamaProvider,
    format_case_context,
)
from cxr_poc.llm.schemas import (
    CaseContext,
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
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def transport(
        method: str,
        path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        calls.append((method, path, payload))
        if path == "/api/tags":
            return {"models": [{"name": "local-cxr:latest"}]}
        return {"message": {"role": "assistant", "content": expected.model_dump_json()}}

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
    assert structured_payload["format"] == expected.model_json_schema()
    assert structured_payload["options"]["temperature"] == 0
    assert format_case_context(case) == generated.relevant_synthetic_patient_context


def test_ollama_configuration_rejects_non_loopback_endpoints() -> None:
    with pytest.raises(ValidationError, match="loopback"):
        LLMSettings(
            provider="ollama",
            ollama_base_url="http://192.168.1.50:11434",
        )
