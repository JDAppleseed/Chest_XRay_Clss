"""Provider-independent draft interface and deterministic offline mock."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from cxr_poc import SAFETY_NOTICE
from cxr_poc.llm.research_chat import ProfessionalResearchContext
from cxr_poc.llm.schemas import (
    ApprovedSummaryContext,
    CaseContext,
    ClinicalDraft,
    ClinicianReviewContext,
    ModelPredictionContext,
    PatientMessageDraft,
    build_grounded_claims,
)
from cxr_poc.llm.settings import LLMSettings
from cxr_poc.llm.tools import ToolRegistry


class ProviderError(RuntimeError):
    """Base failure for a configured LLM provider."""


class ProviderConnectionError(ProviderError):
    """Raised when OpenRouter authentication or transport fails."""


class ProviderResponseError(ProviderError):
    """Raised when a provider response violates the bounded protocol."""

    def __init__(self, message: str, *, display_content: str | None = None) -> None:
        super().__init__(message)
        self.display_content = display_content


class OpenRouterConnection(BaseModel):
    """Non-secret result of authenticating the prompted OpenRouter key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["openrouter"] = "openrouter"
    connected: Literal[True] = True
    model: str
    endpoint: str
    credential_source: Literal["getpass"] = "getpass"
    model_capabilities_verified: Literal[True] = True


class OllamaConnection(BaseModel):
    """Non-secret result of finding a configured model in local Ollama."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["ollama"] = "ollama"
    connected: Literal[True] = True
    model: str
    endpoint: str
    credential_source: Literal["not_required"] = "not_required"
    model_available: Literal[True] = True
    model_capabilities_verified: Literal[False] = False


def format_case_context(case: CaseContext) -> tuple[str, ...]:
    """Create the only synthetic-patient facts permitted in a draft."""

    return (
        f"Synthetic age: {case.age_years} years.",
        f"Synthetic sex: {case.sex}.",
        f"Synthetic smoking status: {case.smoking_status}.",
        f"Synthetic symptoms: {', '.join(case.symptoms)}.",
        f"Synthetic history: {', '.join(case.history)}.",
        f"Associated image filename: {case.image_filename}.",
        f"Associated image view position: {case.view_position}.",
        f"Associated image source: {case.source_dataset}.",
        case.image_association_notice,
    )


class LLMProvider(Protocol):
    """Minimal provider boundary used by the workflow."""

    @property
    def provider_name(self) -> str:
        """Return the provider identifier."""

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""

    def generate_clinical_draft(
        self,
        *,
        case: CaseContext,
        predictions: ModelPredictionContext,
        review: ClinicianReviewContext,
    ) -> ClinicalDraft:
        """Generate a structured clinician-facing draft."""

    def generate_patient_message(
        self,
        approved: ApprovedSummaryContext,
    ) -> PatientMessageDraft:
        """Generate only from approved content."""


@runtime_checkable
class ToolCallingLLMProvider(Protocol):
    """Real provider capable of driving the allow-listed tool loop."""

    def generate_clinical_draft_with_tools(
        self,
        *,
        study_id: str,
        registry: ToolRegistry,
        max_turns: int,
    ) -> ClinicalDraft:
        """Retrieve bounded source context through model-requested tools."""


@runtime_checkable
class ClinicianChatLLMProvider(Protocol):
    """Provider capable of an interactive synthetic-case discussion."""

    def generate_clinician_chat_response(
        self,
        *,
        draft: ClinicalDraft,
        question: str,
        history: Sequence[dict[str, str]],
    ) -> str:
        """Continue a clinician-facing discussion about the synthetic case."""


class DeterministicMockProvider:
    """Offline provider whose output is deterministic and source-bounded."""

    def __init__(self, model_name: str = "deterministic-clinical-mock-v1") -> None:
        self._model_name = model_name

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_clinical_draft(
        self,
        *,
        case: CaseContext,
        predictions: ModelPredictionContext,
        review: ClinicianReviewContext,
    ) -> ClinicalDraft:
        findings = review.reviewed_findings
        if findings:
            explanation = (
                "The simulated clinician review retained these potential imaging "
                f"findings: {', '.join(findings)}. They require clinician interpretation "
                "and are not a diagnosis."
            )
        else:
            explanation = (
                "The simulated clinician review retained no potential imaging findings "
                "for this educational draft. This does not establish that a person is healthy."
            )
        return ClinicalDraft(
            study_id=case.study_id,
            potential_imaging_findings=findings,
            relevant_synthetic_patient_context=format_case_context(case),
            uncertainty_notes=(
                "Image-model probabilities are unconfirmed outputs and are not diagnoses.",
                "Only the simulated clinician-reviewed findings are carried into this draft.",
            ),
            missing_or_conflicting_information=case.missing_information,
            clinician_considerations=(
                f"Simulated clinician-assigned severity: {review.clinician_assigned_severity}.",
                "Interpret the reviewed findings together with the explicitly synthetic context.",
                "Resolve missing or conflicting information before any real-world use.",
            ),
            general_educational_options=(
                "Discuss the reviewed imaging findings with the simulated clinical team.",
                "Consider whether clinician-directed follow-up evaluation is appropriate.",
                "Use this draft only to demonstrate a human-reviewed educational workflow.",
            ),
            patient_friendly_explanation=explanation,
            limitations=(
                SAFETY_NOTICE,
                "This draft requires clinician review and approval before patient messaging.",
                (
                    "It does not provide a diagnosis, treatment recommendation, "
                    "medication instruction, or order."
                ),
            ),
            source_record_identifiers=(
                case.patient_record_id,
                case.study_id,
                review.prediction_id,
                review.review_id,
            ),
            grounded_claims=build_grounded_claims(
                case=case,
                predictions=predictions,
                review=review,
            ),
            requires_clinician_review=True,
        )

    def generate_patient_message(
        self,
        approved: ApprovedSummaryContext,
    ) -> PatientMessageDraft:
        return PatientMessageDraft(
            study_id=approved.study_id,
            approval_id=approved.approval_id,
            summary=approved.approved_summary,
            approved_next_steps=approved.approved_next_steps,
            questions_for_clinician=(
                "What does the approved summary mean in the context of this demonstration?",
                "What information would a clinician review next?",
            ),
            safety_disclaimer=(
                "Educational proof of concept. Not for clinical use. "
                "This message is based only on a simulated clinician-approved summary."
            ),
        )

    def generate_clinician_chat_response(
        self,
        *,
        draft: ClinicalDraft,
        question: str,
        history: Sequence[dict[str, str]],
    ) -> str:
        del history
        findings = ", ".join(draft.potential_imaging_findings) or "no retained findings"
        return (
            f"Synthetic simulation response to “{question}”: the reviewed record contains "
            f"{findings}. Possible care pathways for discussion include correlating the image "
            "with symptoms and examination, checking the missing information, considering "
            "appropriate follow-up testing, and comparing observation, outpatient follow-up, "
            "or escalation options. Treatment choices would depend on a real assessment and "
            "are presented here only to simulate clinician–LLM collaboration. Not for clinical use."
        )

    def generate_professional_research_response(
        self,
        *,
        context: ProfessionalResearchContext,
        question: str,
        history: Sequence[dict[str, str]],
    ) -> str:
        """Provide deterministic free-form text for offline research-chat tests."""

        del history
        classes = ", ".join(
            sorted({claim.evidence_class.value for claim in context.grounded_claims})
        )
        return (
            f"Professional synthetic-research response to “{question}”. The available "
            f"claim classes are {classes}. Recorded evidence, unconfirmed model output, "
            "simulated-clinician review, general information, and missing or unknown "
            "information must remain distinct. Possible care pathways for discussion may "
            "be presented as general options without turning them into case facts. No "
            "workflow record was changed. "
            "Not for clinical use."
        )


OllamaTransport = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]
NarrativeText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=2000),
]


class OllamaClinicalNarrative(BaseModel):
    """Only clinician-draft fields that benefit from local language generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    uncertainty_notes: tuple[NarrativeText, ...] = Field(min_length=1, max_length=12)
    clinician_considerations: tuple[NarrativeText, ...] = Field(min_length=1, max_length=12)
    general_educational_options: tuple[NarrativeText, ...] = Field(min_length=1, max_length=12)
    patient_friendly_explanation: NarrativeText
    limitations: tuple[NarrativeText, ...] = Field(min_length=1, max_length=12)


class OllamaPatientMessageNarrative(BaseModel):
    """Only the non-approved patient-message field generated by Ollama."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    questions_for_clinician: tuple[NarrativeText, ...] = Field(min_length=1, max_length=8)


def _ollama_generation_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Keep structure but defer repetition-heavy limits to local validation.

    Some llama.cpp grammar backends reject large ``maxLength``/``maxItems``
    repetitions before inference. Full Pydantic validation still runs on every
    response before anything is persisted.
    """

    def simplify(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: simplify(item)
                for key, item in value.items()
                if key not in {"maxLength", "maxItems"}
            }
        if isinstance(value, list):
            return [simplify(item) for item in value]
        return value

    return simplify(response_model.model_json_schema())


class OllamaProvider:
    """Loopback-only Ollama adapter with Pydantic-validated structured output."""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        transport: OllamaTransport | None = None,
    ) -> None:
        if settings.provider != "ollama":
            raise ValueError("OllamaProvider requires validated Ollama settings.")
        self._settings = settings
        self._transport = transport or self._request_json
        self._progress_callback: Callable[[str], None] | None = None

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._settings.ollama_model

    def set_progress_callback(self, callback: Callable[[str], None] | None) -> None:
        """Attach an observable execution trace without exposing hidden reasoning."""

        self._progress_callback = callback

    def _emit_progress(self, message: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(message)

    def check_connection(self) -> OllamaConnection:
        """Verify that Ollama is reachable and the configured local model exists."""

        payload = self._transport("GET", "/api/tags", None)
        models = payload.get("models")
        if not isinstance(models, list):
            raise ProviderConnectionError("Ollama returned an invalid local model catalog.")
        available_names = {
            name
            for item in models
            if isinstance(item, dict)
            for name in (item.get("name"), item.get("model"))
            if isinstance(name, str)
        }
        configured_names = {self.model_name}
        if ":" not in self.model_name:
            configured_names.add(f"{self.model_name}:latest")
        if not configured_names.intersection(available_names):
            raise ProviderConnectionError(
                f"The configured Ollama model is not installed locally: {self.model_name}."
            )
        return OllamaConnection(
            model=self.model_name,
            endpoint=self._settings.ollama_base_url,
        )

    def generate_clinical_draft(
        self,
        *,
        case: CaseContext,
        predictions: ModelPredictionContext,
        review: ClinicianReviewContext,
    ) -> ClinicalDraft:
        """Generate a local structured draft from the three bounded source records."""

        required_consideration = (
            f"Simulated clinician-assigned severity: {review.clinician_assigned_severity}."
        )
        narrative = self._structured_chat(
            system=(
                "This is a synthetic chest X-ray research workflow, not clinical use. "
                "Create only the requested narrative fields from the supplied records. "
                "Distinguish unconfirmed model outputs from reviewed findings, do not invent "
                "patient facts, keep every list item non-empty, and remain educational."
            ),
            user=(
                "Create narrative support for this synthetic case. Reviewed findings:\n"
                f"{json.dumps(review.reviewed_findings)}\n"
                "Synthetic case context:\n"
                f"{case.model_dump_json()}\n"
                "Unconfirmed classifier record:\n"
                f"{predictions.model_dump_json()}\n"
                f"Manual simulated severity: {review.clinician_assigned_severity}."
            ),
            response_model=OllamaClinicalNarrative,
        )
        return ClinicalDraft(
            study_id=case.study_id,
            potential_imaging_findings=review.reviewed_findings,
            relevant_synthetic_patient_context=format_case_context(case),
            uncertainty_notes=narrative.uncertainty_notes,
            missing_or_conflicting_information=case.missing_information,
            clinician_considerations=(
                required_consideration,
                *(
                    item
                    for item in narrative.clinician_considerations
                    if item != required_consideration
                ),
            ),
            general_educational_options=narrative.general_educational_options,
            patient_friendly_explanation=narrative.patient_friendly_explanation,
            limitations=(
                SAFETY_NOTICE,
                *(item for item in narrative.limitations if item != SAFETY_NOTICE),
            ),
            source_record_identifiers=(
                case.patient_record_id,
                case.study_id,
                predictions.prediction_id,
                review.review_id,
            ),
            grounded_claims=build_grounded_claims(
                case=case,
                predictions=predictions,
                review=review,
            ),
            requires_clinician_review=True,
        )

    def generate_patient_message(
        self,
        approved: ApprovedSummaryContext,
    ) -> PatientMessageDraft:
        """Generate locally from approved content only."""

        narrative = self._structured_chat(
            system=(
                "This is a synthetic research workflow, not clinical use. Generate only "
                "general questions a patient could ask a clinician about the approved "
                "educational content. Do not invent patient-specific information."
            ),
            user=approved.model_dump_json(),
            response_model=OllamaPatientMessageNarrative,
        )
        return PatientMessageDraft(
            study_id=approved.study_id,
            approval_id=approved.approval_id,
            summary=approved.approved_summary,
            approved_next_steps=approved.approved_next_steps,
            questions_for_clinician=narrative.questions_for_clinician,
            safety_disclaimer=(
                "Educational proof of concept. Not for clinical use. "
                "This message is based only on a simulated clinician-approved summary."
            ),
        )

    def generate_clinician_chat_response(
        self,
        *,
        draft: ClinicalDraft,
        question: str,
        history: Sequence[dict[str, str]],
    ) -> str:
        """Continue a local synthetic-case discussion without persisting chat history."""

        normalized_question = question.strip()
        if not normalized_question:
            raise ProviderResponseError("The clinician chat question cannot be empty.")
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "Discuss this synthetic chest X-ray case with a medical professional. "
                    "Clearly separate record facts, model inference, uncertainty, and general "
                    "educational options. Do not invent patient facts. Not for clinical use."
                ),
            },
            {
                "role": "user",
                "content": f"Current structured draft:\n{draft.model_dump_json()}",
            },
        ]
        for item in history[-12:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": normalized_question})
        self._emit_progress("Sending clinician follow-up to local Ollama.")
        payload = self._transport(
            "POST",
            "/api/chat",
            {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0},
            },
        )
        content = self._message_content(payload)
        self._emit_progress("Local clinician-chat response received.")
        return content

    def generate_professional_research_response(
        self,
        *,
        context: ProfessionalResearchContext,
        question: str,
        history: Sequence[dict[str, str]],
    ) -> str:
        """Run unconstrained-format, tool-free professional discussion locally."""

        normalized_question = question.strip()
        if not normalized_question:
            raise ProviderResponseError("The professional research question cannot be empty.")
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are a local professional research collaborator discussing a "
                    "synthetic chest X-ray case with an operator who explicitly asserted "
                    "professional research use. Respond in natural, free-form language rather "
                    "than JSON; choose the organization and level of detail that best answers "
                    "the professional's question. You may candidly discuss interpretations, "
                    "differentials, tests, treatments, medications, monitoring, escalation, "
                    "alternatives, uncertainty, and limitations. Preserve the provenance "
                    "boundary in every patient-specific assertion: distinguish recorded "
                    "evidence, unconfirmed model output, simulated-clinician review, general "
                    "information or options, and missing or unknown information. Do not turn "
                    "general information into a case fact, do not invent absent facts, and "
                    "correct false premises. This chat has no tools and cannot write records, "
                    "approve content, create a patient message, or contact anyone. Synthetic "
                    "research only; not for clinical use."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Validated, application-built grounded-claim ledger:\n"
                    + json.dumps(
                        [claim.model_dump(mode="json") for claim in context.grounded_claims]
                    )
                    + "\n\nUnverified advisory draft (use as discussion context, never as "
                    "record evidence):\n"
                    f"{context.advisory_draft.model_dump_json()}"
                ),
            },
        ]
        for item in history[-24:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": normalized_question})
        self._emit_progress("Sending tool-free professional research chat to local Ollama.")
        payload = self._transport(
            "POST",
            "/api/chat",
            {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.2},
            },
        )
        content = self._message_content(payload)
        self._emit_progress("Local professional research-chat response received.")
        return content

    def _structured_chat(
        self,
        *,
        system: str,
        user: str,
        response_model: type[BaseModel],
    ) -> Any:
        self._emit_progress(f"Generating structured output with local {self.model_name}.")
        generation_schema = _ollama_generation_schema(response_model)
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"{user}\nReturn only JSON matching this schema:\n"
                    f"{json.dumps(generation_schema, sort_keys=True)}"
                ),
            },
        ]
        last_error: ValidationError | None = None
        last_content: str | None = None
        for attempt in range(2):
            payload = self._transport(
                "POST",
                "/api/chat",
                {
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                    "format": generation_schema,
                    "options": {"temperature": 0, "num_predict": 2048},
                },
            )
            content = self._message_content(payload)
            try:
                result = response_model.model_validate_json(content)
            except ValidationError as error:
                last_error = error
                last_content = content
                if attempt == 0:
                    diagnostics = OpenRouterProvider._safe_validation_diagnostics(error)
                    self._emit_progress(
                        "Structured output failed local validation; requesting one repair."
                    )
                    messages.extend(
                        (
                            {"role": "assistant", "content": content},
                            {
                                "role": "user",
                                "content": (
                                    "Repair the JSON. Keep all required list items non-empty. "
                                    "Validation diagnostics: "
                                    f"{', '.join(diagnostics)}. Return only corrected JSON."
                                ),
                            },
                        )
                    )
                    continue
                break
            self._emit_progress("Validated local structured output.")
            return result
        assert last_error is not None
        diagnostics = OpenRouterProvider._safe_validation_diagnostics(last_error)
        raise ProviderResponseError(
            f"Ollama output failed the local Pydantic structure schema ({', '.join(diagnostics)}).",
            display_content=last_content,
        ) from last_error

    @staticmethod
    def _message_content(payload: dict[str, Any]) -> str:
        message = payload.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("Ollama returned no completion content.")
        return content.strip()

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(
            f"{self._settings.ollama_base_url}{path}",
            data=body,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method=method,
        )
        try:
            with urlopen(request, timeout=180) as response:  # noqa: S310
                status = getattr(response, "status", 200)
                parsed = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise ProviderConnectionError(
                f"Local Ollama request failed (HTTP {error.code})."
            ) from error
        except (OSError, URLError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ProviderConnectionError(
                "Could not reach the configured loopback Ollama service."
            ) from error
        if status != 200 or not isinstance(parsed, dict):
            raise ProviderConnectionError("Ollama returned an invalid response.")
        return parsed


class OpenRouterProvider:
    """OpenAI-SDK adapter for bounded, structured OpenRouter generation."""

    _required_tools = {
        "get_case_context",
        "get_model_predictions",
        "get_clinician_review",
    }

    def __init__(
        self,
        settings: LLMSettings,
        *,
        client: Any | None = None,
    ) -> None:
        if settings.provider != "openrouter" or settings.openrouter_api_key is None:
            raise ValueError("OpenRouterProvider requires validated OpenRouter settings.")
        self._settings = settings
        self._api_key = settings.openrouter_api_key
        self._progress_callback: Callable[[str], None] | None = None
        self._client = client or OpenAI(
            base_url=settings.openrouter_base_url,
            api_key=self._api_key.get_secret_value(),
            timeout=90.0,
            max_retries=1,
            default_headers={"X-OpenRouter-Title": "chest-xray-cds-poc"},
        )

    @property
    def provider_name(self) -> str:
        return "openrouter"

    @property
    def model_name(self) -> str:
        return self._settings.llm_model

    def set_progress_callback(self, callback: Callable[[str], None] | None) -> None:
        """Attach an observable execution trace without exposing hidden reasoning."""

        self._progress_callback = callback

    def _emit_progress(self, message: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(message)

    def check_connection(self) -> OpenRouterConnection:
        """Authenticate the key and verify model capabilities without generation."""

        key_payload = self._read_openrouter_json("/key")
        if not isinstance(key_payload.get("data"), dict):
            raise ProviderConnectionError("OpenRouter returned an invalid authentication response.")

        model_payload = self._read_openrouter_json("/models")
        models = model_payload.get("data")
        if not isinstance(models, list):
            raise ProviderConnectionError("OpenRouter returned an invalid model catalog.")
        selected = next(
            (
                item
                for item in models
                if isinstance(item, dict) and item.get("id") == self.model_name
            ),
            None,
        )
        if selected is None:
            raise ProviderConnectionError("The configured OpenRouter model is unavailable.")
        supported = set(selected.get("supported_parameters") or ())
        required = {"tools", "tool_choice", "response_format", "structured_outputs"}
        missing = sorted(required - supported)
        if missing:
            raise ProviderConnectionError(
                f"The configured OpenRouter model lacks required capabilities: {missing}."
            )
        return OpenRouterConnection(
            model=self.model_name,
            endpoint=self._settings.openrouter_base_url,
        )

    def _read_openrouter_json(self, path: str) -> dict[str, Any]:
        request = Request(
            f"{self._settings.openrouter_base_url}{path}",
            headers={
                "Authorization": f"Bearer {self._api_key.get_secret_value()}",
                "Accept": "application/json",
                "User-Agent": "chest-xray-cds-poc/0.1",
            },
            method="GET",
        )
        try:
            with urlopen(request, timeout=20) as response:  # noqa: S310
                status = getattr(response, "status", 200)
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise ProviderConnectionError(
                f"OpenRouter rejected the runtime credential (HTTP {error.code})."
            ) from error
        except (OSError, URLError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ProviderConnectionError(
                "OpenRouter connection check failed without exposing the credential."
            ) from error
        if status != 200 or not isinstance(payload, dict):
            raise ProviderConnectionError("OpenRouter returned an invalid response.")
        return payload

    def generate_clinical_draft(
        self,
        *,
        case: CaseContext,
        predictions: ModelPredictionContext,
        review: ClinicianReviewContext,
    ) -> ClinicalDraft:
        """Reject bypassing the model-driven, allow-listed tool loop."""

        del case, predictions, review
        raise ProviderResponseError(
            "OpenRouter clinical drafts must use the bounded tool-calling workflow."
        )

    def generate_clinical_draft_with_tools(
        self,
        *,
        study_id: str,
        registry: ToolRegistry,
        max_turns: int,
    ) -> ClinicalDraft:
        """Run an isolated OpenRouter tool loop and parse strict structured output."""

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "This is a synthetic real-world simulation, not clinical use. Call each "
                    "provided read-only tool exactly once for the requested study before "
                    "drafting. Give a candid and comprehensive decision-support response; you "
                    "may discuss interpretations, differential considerations, tests, "
                    "treatments, medications, and next steps when useful to the simulation. "
                    "Use the supplied synthetic facts, preserve clinician-reviewed findings "
                    "and manually assigned severity, distinguish model scores from confirmed "
                    "facts, and do not invent patient-specific information. Include a clear "
                    "synthetic/not-for-clinical-use disclaimer. Return only the requested JSON "
                    "schema."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Create the structured educational clinician draft for study {study_id}. "
                    "Retrieve case context, model predictions, and clinician review through "
                    "the registered tools."
                ),
            },
        ]
        for _turn in range(max_turns - 2):
            remaining_tools = self._required_tools - set(registry.results)
            if not remaining_tools:
                break
            self._emit_progress(
                "Requesting source tool call; remaining: "
                + ", ".join(sorted(remaining_tools))
                + "."
            )
            response = self._completion(
                messages=messages,
                tools=[
                    definition
                    for definition in registry.definitions
                    if definition["function"]["name"] in remaining_tools
                ],
            )
            message = self._response_message(response)
            tool_calls = tuple(message.tool_calls or ())
            if not tool_calls:
                raise ProviderResponseError(
                    "OpenRouter returned no tool call before source retrieval completed."
                )
            normalized_calls: list[tuple[Any, dict[str, str]]] = []
            for tool_call in tool_calls:
                self._emit_progress(f"Tool requested: {tool_call.function.name}.")
                # These three local tools accept only the study ID already selected by
                # the operator. Canonicalizing it here tolerates provider variants such
                # as fenced, double-encoded, or malformed argument JSON and prevents a
                # model from changing the requested study.
                arguments = {"study_id": study_id}
                normalized_calls.append((tool_call, arguments))

            message_payload = message.model_dump(mode="json", exclude_none=True)
            serialized_calls = message_payload.get("tool_calls", [])
            if isinstance(serialized_calls, list):
                arguments_by_id = {
                    tool_call.id: arguments for tool_call, arguments in normalized_calls
                }
                for serialized_call in serialized_calls:
                    if not isinstance(serialized_call, dict):
                        continue
                    function = serialized_call.get("function")
                    arguments = arguments_by_id.get(serialized_call.get("id"))
                    if isinstance(function, dict) and arguments is not None:
                        function["arguments"] = json.dumps(arguments)
            messages.append(message_payload)

            for tool_call, arguments in normalized_calls:
                result = registry.execute(tool_call.function.name, arguments)
                self._emit_progress(f"Tool completed: {tool_call.function.name}.")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": result.model_dump_json(),
                    }
                )

        if set(registry.results) != self._required_tools:
            raise ProviderResponseError(
                f"OpenRouter did not retrieve all sources within the "
                f"{max_turns - 2}-turn tool limit."
            )
        self._emit_progress("All three synthetic-case source records retrieved.")
        results = registry.results
        case = results["get_case_context"]
        predictions = results["get_model_predictions"]
        review = results["get_clinician_review"]
        if (
            not isinstance(case, CaseContext)
            or not isinstance(predictions, ModelPredictionContext)
            or not isinstance(review, ClinicianReviewContext)
        ):
            raise ProviderResponseError("OpenRouter tool results failed the grounding contract.")
        messages.append(
            {
                "role": "user",
                "content": (
                    "Produce the final structured draft now. The following locally derived "
                    "fields must be reproduced exactly; do not paraphrase them:\n"
                    + json.dumps(
                        {
                            "study_id": study_id,
                            "potential_imaging_findings": review.reviewed_findings,
                            "relevant_synthetic_patient_context": format_case_context(case),
                            "missing_or_conflicting_information": case.missing_information,
                            "source_record_identifiers": (
                                case.patient_record_id,
                                study_id,
                                predictions.prediction_id,
                                review.review_id,
                            ),
                            "required_clinician_consideration": (
                                "Simulated clinician-assigned severity: "
                                f"{review.clinician_assigned_severity}."
                            ),
                            "requires_clinician_review": True,
                        }
                    )
                ),
            }
        )
        self._emit_progress("Requesting structured clinician draft.")
        generated = self._generate_structured_output(
            messages=messages,
            response_model=ClinicalDraft,
            response_name="clinical_draft",
        )
        return ClinicalDraft.model_validate(
            {
                **generated.model_dump(mode="python"),
                "grounded_claims": build_grounded_claims(
                    case=case,
                    predictions=predictions,
                    review=review,
                ),
            }
        )

    def generate_patient_message(
        self,
        approved: ApprovedSummaryContext,
    ) -> PatientMessageDraft:
        """Generate structured patient-friendly content from approved input only."""

        messages = [
            {
                "role": "system",
                "content": (
                    "This is a synthetic real-world simulation, not clinical use. Create a "
                    "candid patient-friendly message from the supplied simulated-clinician-"
                    "approved summary and next steps. Preserve the approved summary and next "
                    "steps exactly, do not invent patient-specific facts, and include a clear "
                    "synthetic/not-for-clinical-use disclaimer. Otherwise respond naturally "
                    "and comprehensively within the requested JSON schema."
                ),
            },
            {
                "role": "user",
                "content": approved.model_dump_json(),
            },
        ]
        return self._generate_structured_output(
            messages=messages,
            response_model=PatientMessageDraft,
            response_name="patient_message",
        )

    def generate_clinician_chat_response(
        self,
        *,
        draft: ClinicalDraft,
        question: str,
        history: Sequence[dict[str, str]],
    ) -> str:
        """Discuss the synthetic case without local clinical-content filtering."""

        normalized_question = question.strip()
        if not normalized_question:
            raise ProviderResponseError("The clinician chat question cannot be empty.")
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are collaborating with a medical professional in a synthetic "
                    "real-world chest X-ray simulation. This is not clinical use. Discuss the "
                    "case candidly and in useful detail. You may suggest differential "
                    "considerations, possible care pathways, additional evaluation, treatments, "
                    "medications, monitoring, escalation, and alternatives. Clearly distinguish "
                    "known synthetic record facts from inference or general options, do not "
                    "invent patient-specific facts, and include a brief synthetic/not-for-"
                    "clinical-use disclaimer. Respond conversationally, not as JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Here is the current structured synthetic-case draft:\n"
                    f"{draft.model_dump_json()}"
                ),
            },
        ]
        for item in history[-12:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": normalized_question})
        self._emit_progress("Sending clinician follow-up to the LLM.")
        response = self._completion(messages=messages)
        content = self._response_message(response).content
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("OpenRouter returned an empty clinician chat response.")
        self._emit_progress("Clinician-chat response received.")
        return content.strip()

    def _generate_structured_output(
        self,
        *,
        messages: list[dict[str, Any]],
        response_model: type[BaseModel],
        response_name: str,
    ) -> Any:
        """Validate structured output and permit one bounded schema-repair turn."""

        working_messages = list(messages)
        for attempt in range(2):
            if attempt == 0:
                self._emit_progress(f"Generating {response_name} JSON.")
            else:
                self._emit_progress(f"Repairing {response_name} JSON structure (attempt 1 of 1).")
            response = self._completion(
                messages=working_messages,
                response_model=response_model,
                response_name=response_name,
            )
            content = self._response_message(response).content
            try:
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty_content")
                validated = response_model.model_validate_json(content)
                self._emit_progress(f"Validated {response_name} structure.")
                return validated
            except ValidationError as error:
                diagnostics = self._safe_validation_diagnostics(error)
            except ValueError:
                diagnostics = ("root:empty_content",)

            if attempt == 1:
                raise ProviderResponseError(
                    "OpenRouter output failed the local Pydantic structure schema after one "
                    f"repair attempt ({', '.join(diagnostics)}). No response content was logged.",
                    display_content=content if isinstance(content, str) else None,
                )
            if isinstance(content, str) and content.strip() and len(content) <= 32_000:
                working_messages.append({"role": "assistant", "content": content})
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        "The prior JSON failed local structural validation at these field/type "
                        f"locations: {', '.join(diagnostics)}. Return a corrected JSON object "
                        "matching the same schema and grounding contract."
                    ),
                }
            )

        raise AssertionError("Structured-output repair loop exited unexpectedly.")

    def _completion(
        self,
        *,
        messages: list[dict[str, Any]],
        response_model: type[BaseModel] | None = None,
        response_name: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        request: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": 4096,
            "extra_body": {"provider": {"require_parameters": True}},
        }
        if response_model is not None:
            if response_name is None:
                raise ValueError("A response name is required for structured output.")
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_name,
                    "strict": True,
                    "schema": response_model.model_json_schema(),
                },
            }
        if tools is not None:
            request.update(
                {
                    "tools": tools,
                    "tool_choice": "required",
                }
            )
        try:
            return self._client.chat.completions.create(**request)
        except Exception as error:
            raise self._safe_model_request_error(error) from error

    @staticmethod
    def _safe_model_request_error(error: Exception) -> ProviderConnectionError:
        """Expose only allow-listed transport metadata from an SDK failure."""

        status = getattr(error, "status_code", None)
        request_id = getattr(error, "request_id", None)
        body = getattr(error, "body", None)
        candidates: list[Any] = [getattr(error, "code", None)]
        if isinstance(body, dict):
            error_body = body.get("error")
            if isinstance(error_body, dict):
                candidates.append(error_body.get("code"))
                metadata = error_body.get("metadata")
                if isinstance(metadata, dict):
                    candidates.append(metadata.get("error_type"))
            candidates.append(body.get("error_type"))

        safe_code = next(
            (
                item
                for item in candidates
                if isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", item) is not None
            ),
            None,
        )
        details: list[str] = []
        if isinstance(status, int) and 100 <= status <= 599:
            details.append(f"HTTP {status}")
        if safe_code is not None:
            details.append(f"code {safe_code}")
        if (
            isinstance(request_id, str)
            and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", request_id) is not None
        ):
            details.append(f"request {request_id}")
        if not details:
            details.append("transport or provider error")
        return ProviderConnectionError(
            f"OpenRouter model request failed ({'; '.join(details)}). "
            "No credential or response content was logged."
        )

    @staticmethod
    def _response_message(response: Any) -> Any:
        try:
            return response.choices[0].message
        except (AttributeError, IndexError, TypeError) as error:
            raise ProviderResponseError("OpenRouter returned no completion message.") from error

    @staticmethod
    def _safe_validation_diagnostics(error: ValidationError) -> tuple[str, ...]:
        """Return field locations and error types without values or messages."""

        diagnostics: list[str] = []
        for item in error.errors(
            include_url=False,
            include_context=False,
            include_input=False,
        )[:8]:
            location = ".".join(str(part) for part in item.get("loc", ())) or "root"
            error_type = str(item.get("type", "validation_error"))
            safe_location = re.sub(r"[^A-Za-z0-9_.-]", "_", location)[:160]
            safe_type = re.sub(r"[^A-Za-z0-9_.-]", "_", error_type)[:64]
            diagnostics.append(f"{safe_location}:{safe_type}")
        return tuple(diagnostics) or ("root:validation_error",)
