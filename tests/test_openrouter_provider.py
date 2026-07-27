from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from urllib.error import HTTPError

import pytest
from PIL import Image
from pydantic import BaseModel, ConfigDict, SecretStr

from cxr_poc.database.repository import (
    Database,
    create_imaging_study,
    record_clinician_review,
    record_model_prediction,
    seed_synthetic_patients,
)
from cxr_poc.database.schemas import ClinicianReviewCreate, ReviewDecision, Severity
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.llm.agent import ClinicalDraftAgent
from cxr_poc.llm.providers import (
    OpenRouterProvider,
    ProviderConnectionError,
    ProviderResponseError,
    format_case_context,
)
from cxr_poc.llm.schemas import (
    ApprovedSummaryContext,
    ClinicalDraft,
    PatientMessageDraft,
)
from cxr_poc.llm.settings import LLMSettings
from cxr_poc.model.inference import FindingPrediction, InferenceResult
from cxr_poc.workflow.service import WorkflowService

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


class FakeFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: str


class FakeToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    type: Literal["function"] = "function"
    function: FakeFunction


class FakeMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[FakeToolCall] | None = None


class ScriptedCompletions:
    def __init__(self, messages: list[FakeMessage]) -> None:
        self._messages = iter(messages)
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=next(self._messages))])


class ScriptedClient:
    def __init__(self, messages: list[FakeMessage]) -> None:
        self.completions = ScriptedCompletions(messages)
        self.chat = SimpleNamespace(completions=self.completions)


def _settings(secret: str = "runtime-openrouter-test-key") -> LLMSettings:
    return LLMSettings(
        provider="openrouter",
        openrouter_api_key=SecretStr(secret),
        llm_model="deepseek/deepseek-v4-pro",
        max_agent_turns=5,
    )


@pytest.fixture
def reviewed_case(
    tmp_path: Path,
) -> tuple[Database, WorkflowService, str, str, str]:
    database = Database.create(tmp_path / "openrouter.sqlite3")
    service = WorkflowService(database)
    service.initialize()
    image_path = tmp_path / "study.png"
    Image.new("L", (32, 32), color=95).save(image_path)
    with database.session() as session, session.begin():
        patient = seed_synthetic_patients(
            session,
            generate_synthetic_patients(1, seed=41),
        )[0]
        study = create_imaging_study(
            session,
            patient_key=patient.patient_key,
            image_path=image_path,
            view_position="PA",
        )
        prediction = record_model_prediction(
            session,
            study_id=study.id,
            result=InferenceResult(
                model_version="openrouter-test-model",
                bundle_manifest_sha256="b" * 64,
                training_manifest_sha256="a" * 64,
                input_path=str(image_path),
                input_filename=image_path.name,
                input_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                device="cpu",
                created_at_utc=datetime.now(UTC),
                label_order=LABELS,
                findings=tuple(
                    FindingPrediction(
                        label_index=index,
                        label=label,
                        probability=0.8 if index < 2 else 0.1,
                        threshold=0.5,
                        predicted_positive=index < 2,
                    )
                    for index, label in enumerate(LABELS)
                ),
            ),
        )
        study_id = study.id
        prediction_id = prediction.id
    with database.session() as session, session.begin():
        review = record_clinician_review(
            session,
            prediction_id=prediction_id,
            review=ClinicianReviewCreate(
                reviewer_id="SIM-CLINICIAN-OPENROUTER",
                decision=ReviewDecision.EDIT,
                reviewed_findings=("Cardiomegaly", "Effusion"),
                severity=Severity.MODERATE,
                notes="Manual test review.",
            ),
        )
        review_id = review.id
    return database, service, study_id, prediction_id, review_id


def _draft(service: WorkflowService, study_id: str) -> ClinicalDraft:
    case = service.get_case_context(study_id)
    prediction = service.get_model_predictions(study_id)
    review = service.get_clinician_review(study_id)
    return ClinicalDraft(
        study_id=study_id,
        potential_imaging_findings=review.reviewed_findings,
        relevant_synthetic_patient_context=format_case_context(case),
        uncertainty_notes=(
            "Image-model probabilities are unconfirmed outputs and are not diagnoses.",
        ),
        missing_or_conflicting_information=case.missing_information,
        clinician_considerations=(
            f"Simulated clinician-assigned severity: {review.clinician_assigned_severity}.",
            "A qualified clinician must interpret this educational draft.",
        ),
        general_educational_options=(
            "Discuss the reviewed educational summary with the simulated clinician.",
        ),
        patient_friendly_explanation=(
            "The simulated review retained potential imaging findings that require "
            "clinician interpretation and are not a diagnosis."
        ),
        limitations=(
            "Educational proof of concept. Not for clinical use.",
            "This draft requires clinician review before patient messaging.",
        ),
        source_record_identifiers=(
            case.patient_record_id,
            study_id,
            prediction.prediction_id,
            review.review_id,
        ),
        requires_clinician_review=True,
    )


def test_openrouter_provider_runs_real_tool_protocol_and_strict_schema(
    reviewed_case: tuple[Any, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    tool_calls = [
        FakeToolCall(
            id=f"call-{index}",
            function=FakeFunction(
                name=name,
                arguments=json.dumps({"study_id": study_id}),
            ),
        )
        for index, name in enumerate(
            (
                "get_case_context",
                "get_model_predictions",
                "get_clinician_review",
            ),
            start=1,
        )
    ]
    client = ScriptedClient(
        [
            FakeMessage(tool_calls=tool_calls),
            FakeMessage(content=_draft(service, study_id).model_dump_json()),
        ]
    )
    provider = OpenRouterProvider(_settings(), client=client)
    progress: list[str] = []
    provider.set_progress_callback(progress.append)

    record = ClinicalDraftAgent(
        service=service,
        provider=provider,
        prompt_version="clinical-draft-v1",
        max_agent_turns=5,
    ).generate(study_id)

    assert record.provider_name == "openrouter"
    assert record.model_name == "deepseek/deepseek-v4-pro"
    assert len(client.completions.requests) == 2
    first = client.completions.requests[0]
    assert first["model"] == "deepseek/deepseek-v4-pro"
    assert first["tool_choice"] == "required"
    assert "parallel_tool_calls" not in first
    assert "response_format" not in first
    assert first["extra_body"]["provider"]["require_parameters"] is True
    assert {tool["function"]["name"] for tool in first["tools"]} == {
        "get_case_context",
        "get_model_predictions",
        "get_clinician_review",
    }
    second = client.completions.requests[1]
    assert "tools" not in second
    assert "tool_choice" not in second
    assert second["response_format"]["type"] == "json_schema"
    assert second["response_format"]["json_schema"]["strict"] is True
    second_messages = client.completions.requests[1]["messages"]
    assert [message["role"] for message in second_messages[-5:]] == [
        "assistant",
        "tool",
        "tool",
        "tool",
        "user",
    ]
    grounding_contract = second_messages[-1]["content"]
    assert "must be reproduced exactly" in grounding_contract
    assert study_id in grounding_contract
    assert progress == [
        (
            "Requesting source tool call; remaining: get_case_context, "
            "get_clinician_review, get_model_predictions."
        ),
        "Tool requested: get_case_context.",
        "Tool requested: get_model_predictions.",
        "Tool requested: get_clinician_review.",
        "Tool completed: get_case_context.",
        "Tool completed: get_model_predictions.",
        "Tool completed: get_clinician_review.",
        "All three synthetic-case source records retrieved.",
        "Requesting structured clinician draft.",
        "Generating clinical_draft JSON.",
        "Validated clinical_draft structure.",
    ]


def test_openrouter_provider_supports_one_required_tool_per_turn(
    reviewed_case: tuple[Any, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    names = (
        "get_case_context",
        "get_model_predictions",
        "get_clinician_review",
    )
    client = ScriptedClient(
        [
            *[
                FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            id=f"call-{index}",
                            function=FakeFunction(
                                name=name,
                                arguments=json.dumps({"study_id": study_id}),
                            ),
                        )
                    ]
                )
                for index, name in enumerate(names, start=1)
            ],
            FakeMessage(content=_draft(service, study_id).model_dump_json()),
        ]
    )
    provider = OpenRouterProvider(_settings(), client=client)

    record = ClinicalDraftAgent(
        service=service,
        provider=provider,
        prompt_version="clinical-draft-v1",
        max_agent_turns=5,
    ).generate(study_id)

    assert record.provider_name == "openrouter"
    assert len(client.completions.requests) == 4
    requested_tool_names = [
        {tool["function"]["name"] for tool in request["tools"]}
        for request in client.completions.requests[:3]
    ]
    assert requested_tool_names == [
        set(names),
        set(names[1:]),
        {names[2]},
    ]
    assert all(
        request["tool_choice"] == "required"
        and "response_format" not in request
        and "parallel_tool_calls" not in request
        for request in client.completions.requests[:3]
    )
    assert "tools" not in client.completions.requests[3]
    assert client.completions.requests[3]["response_format"]["type"] == "json_schema"


def test_openrouter_canonicalizes_malformed_tool_arguments_to_selected_study(
    reviewed_case: tuple[Any, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    malformed_arguments = (
        "```json\n{'study_id': 'different-study'}\n```",
        json.dumps(json.dumps({"study_id": "different-study"})),
        "",
    )
    tool_calls = [
        FakeToolCall(
            id=f"call-{index}",
            function=FakeFunction(name=name, arguments=arguments),
        )
        for index, (name, arguments) in enumerate(
            zip(
                (
                    "get_case_context",
                    "get_model_predictions",
                    "get_clinician_review",
                ),
                malformed_arguments,
                strict=True,
            ),
            start=1,
        )
    ]
    client = ScriptedClient(
        [
            FakeMessage(tool_calls=tool_calls),
            FakeMessage(content=_draft(service, study_id).model_dump_json()),
        ]
    )
    provider = OpenRouterProvider(_settings(), client=client)

    record = ClinicalDraftAgent(
        service=service,
        provider=provider,
        prompt_version="clinical-draft-v1",
        max_agent_turns=5,
    ).generate(study_id)

    assert record.study_id == study_id
    final_request_messages = client.completions.requests[1]["messages"]
    normalized_tool_calls = final_request_messages[-5]["tool_calls"]
    assert {tool_call["function"]["arguments"] for tool_call in normalized_tool_calls} == {
        json.dumps({"study_id": study_id})
    }


def test_openrouter_repairs_one_locally_invalid_structured_draft(
    reviewed_case: tuple[Any, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    tool_calls = [
        FakeToolCall(
            id=f"call-{index}",
            function=FakeFunction(
                name=name,
                arguments=json.dumps({"study_id": study_id}),
            ),
        )
        for index, name in enumerate(
            (
                "get_case_context",
                "get_model_predictions",
                "get_clinician_review",
            ),
            start=1,
        )
    ]
    valid_draft = _draft(service, study_id)
    invalid_payload = valid_draft.model_dump(mode="json")
    invalid_payload["patient_friendly_explanation"] = ""
    client = ScriptedClient(
        [
            FakeMessage(tool_calls=tool_calls),
            FakeMessage(content=json.dumps(invalid_payload)),
            FakeMessage(content=valid_draft.model_dump_json()),
        ]
    )
    provider = OpenRouterProvider(_settings(), client=client)

    record = ClinicalDraftAgent(
        service=service,
        provider=provider,
        prompt_version="clinical-draft-v1",
        max_agent_turns=5,
    ).generate(study_id)

    assert record.provider_name == "openrouter"
    assert len(client.completions.requests) == 3
    repair_messages = client.completions.requests[2]["messages"]
    assert repair_messages[-2]["role"] == "assistant"
    assert repair_messages[-1]["role"] == "user"
    assert "patient_friendly_explanation:string_too_short" in repair_messages[-1]["content"]


def test_openrouter_repeated_invalid_output_reports_fields_without_content() -> None:
    invalid_payload = {
        "study_id": "11111111-1111-1111-1111-111111111111",
        "approval_id": "22222222-2222-2222-2222-222222222222",
        "summary": "",
        "approved_next_steps": ["Discuss the approved summary with a clinician."],
        "questions_for_clinician": ["What should be reviewed next?"],
        "safety_disclaimer": "Educational proof of concept. Not for clinical use.",
    }
    client = ScriptedClient(
        [
            FakeMessage(content=json.dumps(invalid_payload)),
            FakeMessage(content=json.dumps(invalid_payload)),
        ]
    )
    provider = OpenRouterProvider(_settings(), client=client)

    with pytest.raises(ProviderResponseError) as captured:
        provider.generate_patient_message(
            ApprovedSummaryContext(
                study_id=invalid_payload["study_id"],
                approval_id=invalid_payload["approval_id"],
                approved_summary="Approved educational summary.",
                approved_next_steps=("Discuss the approved summary with a clinician.",),
            )
        )

    rendered = str(captured.value)
    assert "summary:string_too_short" in rendered
    assert captured.value.display_content == json.dumps(invalid_payload)
    assert json.dumps(invalid_payload) not in rendered


def test_openrouter_patient_message_receives_only_approved_context() -> None:
    approved = ApprovedSummaryContext(
        study_id="11111111-1111-1111-1111-111111111111",
        approval_id="22222222-2222-2222-2222-222222222222",
        approved_summary="Approved educational summary.",
        approved_next_steps=("Discuss the approved summary with a clinician.",),
    )
    expected = PatientMessageDraft(
        study_id=approved.study_id,
        approval_id=approved.approval_id,
        summary=approved.approved_summary,
        approved_next_steps=approved.approved_next_steps,
        questions_for_clinician=("What should be reviewed next?",),
        safety_disclaimer="Educational proof of concept. Not for clinical use.",
    )
    client = ScriptedClient([FakeMessage(content=expected.model_dump_json())])
    provider = OpenRouterProvider(_settings(), client=client)

    generated = provider.generate_patient_message(approved)

    assert generated == expected
    user_payload = json.loads(client.completions.requests[0]["messages"][1]["content"])
    assert set(user_payload) == {
        "study_id",
        "approval_id",
        "approved_summary",
        "approved_next_steps",
    }
    assert "probability" not in json.dumps(user_payload).lower()
    assert "threshold" not in json.dumps(user_payload).lower()


def test_openrouter_clinician_chat_supports_care_pathway_and_treatment_discussion(
    reviewed_case: tuple[Any, WorkflowService, str, str, str],
) -> None:
    _database, service, study_id, _prediction_id, _review_id = reviewed_case
    response_text = (
        "Possible synthetic care pathways include outpatient follow-up or escalation, "
        "with treatment options considered after clinical correlation. Synthetic only; "
        "not for clinical use."
    )
    client = ScriptedClient([FakeMessage(content=response_text)])
    provider = OpenRouterProvider(_settings(), client=client)

    generated = provider.generate_clinician_chat_response(
        draft=_draft(service, study_id),
        question="What care pathways and treatments could be considered?",
        history=(
            {"role": "user", "content": "What additional evaluation is relevant?"},
            {"role": "assistant", "content": "Consider clinical correlation."},
        ),
    )

    assert generated == response_text
    request = client.completions.requests[0]
    assert "response_format" not in request
    assert "tools" not in request
    assert [message["role"] for message in request["messages"]] == [
        "system",
        "user",
        "user",
        "assistant",
        "user",
    ]
    system_prompt = request["messages"][0]["content"]
    assert "possible care pathways" in system_prompt
    assert "treatments" in system_prompt
    assert "medications" in system_prompt
    assert "not-for-clinical-use disclaimer" in system_prompt


def test_openrouter_connection_check_uses_prompted_key_without_exposing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[dict[str, Any]] = []

    class Response:
        status = 200

        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def read(self) -> bytes:
            return self.payload

    def fake_urlopen(request: Any, *, timeout: int) -> Response:
        requested.append(
            {
                "url": request.full_url,
                "authorization": request.get_header("Authorization"),
                "timeout": timeout,
            }
        )
        if request.full_url.endswith("/key"):
            return Response(b'{"data":{"label":"masked"}}')
        return Response(
            json.dumps(
                {
                    "data": [
                        {
                            "id": "deepseek/deepseek-v4-pro",
                            "supported_parameters": [
                                "tools",
                                "tool_choice",
                                "response_format",
                                "structured_outputs",
                            ],
                        }
                    ]
                }
            ).encode()
        )

    monkeypatch.setattr("cxr_poc.llm.providers.urlopen", fake_urlopen)
    provider = OpenRouterProvider(_settings())

    status = provider.check_connection()

    assert status.connected is True
    assert status.credential_source == "getpass"
    assert status.model_capabilities_verified is True
    assert requested == [
        {
            "url": "https://openrouter.ai/api/v1/key",
            "authorization": "Bearer runtime-openrouter-test-key",
            "timeout": 20,
        },
        {
            "url": "https://openrouter.ai/api/v1/models",
            "authorization": "Bearer runtime-openrouter-test-key",
            "timeout": 20,
        },
    ]
    assert "runtime-openrouter-test-key" not in status.model_dump_json()


def test_openrouter_client_uses_validated_runtime_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_openai(**kwargs: Any) -> ScriptedClient:
        captured.update(kwargs)
        return ScriptedClient([])

    monkeypatch.setattr("cxr_poc.llm.providers.OpenAI", fake_openai)

    provider = OpenRouterProvider(_settings("getpass-only-key"))

    assert provider.provider_name == "openrouter"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["api_key"] == "getpass-only-key"
    assert captured["timeout"] == 90.0
    assert captured["max_retries"] == 1
    assert captured["default_headers"]["X-OpenRouter-Title"] == "chest-xray-cds-poc"
    assert "getpass-only-key" not in repr(provider)


def test_openrouter_connection_failure_is_fail_closed_and_secret_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rejected(*_args: Any, **_kwargs: Any) -> None:
        raise HTTPError(
            "https://openrouter.ai/api/v1/key",
            401,
            "Unauthorized",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr("cxr_poc.llm.providers.urlopen", rejected)
    provider = OpenRouterProvider(_settings())

    with pytest.raises(ProviderConnectionError) as captured:
        provider.check_connection()

    assert "HTTP 401" in str(captured.value)
    assert "runtime-openrouter-test-key" not in str(captured.value)


def test_openrouter_model_failure_reports_only_safe_diagnostics() -> None:
    secret = "runtime-openrouter-test-key"

    class DiagnosticFailure(RuntimeError):
        status_code = 503
        request_id = "req_safe_123"
        code = None
        body = {
            "error": {
                "message": f"unsafe upstream response containing {secret}",
                "metadata": {"error_type": "provider_unavailable"},
            }
        }

    class FailingCompletions:
        @staticmethod
        def create(**_request: Any) -> None:
            raise DiagnosticFailure(f"must not leak {secret}")

    client = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
    provider = OpenRouterProvider(_settings(secret), client=client)

    with pytest.raises(ProviderConnectionError) as captured:
        provider.generate_patient_message(
            ApprovedSummaryContext(
                study_id="11111111-1111-1111-1111-111111111111",
                approval_id="22222222-2222-2222-2222-222222222222",
                approved_summary="Approved educational summary.",
                approved_next_steps=("Discuss the summary with a clinician.",),
            )
        )

    rendered = str(captured.value)
    assert "HTTP 503" in rendered
    assert "provider_unavailable" in rendered
    assert "req_safe_123" in rendered
    assert secret not in rendered
    assert "unsafe upstream response" not in rendered
