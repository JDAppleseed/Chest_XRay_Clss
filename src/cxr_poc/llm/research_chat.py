"""Ephemeral, read-only professional research-chat boundary."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cxr_poc.llm.schemas import RECORD_ID_PATTERN, ClinicalDraft, GroundedClaim

PROFESSIONAL_OPERATOR_ASSERTION = "PROFESSIONAL-SYNTHETIC-RESEARCH"
PROFESSIONAL_RESEARCH_BANNER = (
    "PROFESSIONAL RESEARCH CHAT — SYNTHETIC DATA ONLY. "
    "Free-form local model discussion is advisory and may be incorrect. "
    "It cannot write workflow records, approve content, create patient messages, "
    "or contact anyone. Do not enter real patient information."
)


class ProfessionalResearchChatError(RuntimeError):
    """Raised when the isolated professional-chat contract is violated."""


class ProfessionalResearchContext(BaseModel):
    """Read-only context copied into an isolated research-chat session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str = Field(pattern=RECORD_ID_PATTERN)
    grounded_claims: tuple[GroundedClaim, ...] = Field(min_length=1, max_length=64)
    advisory_draft: ClinicalDraft
    synthetic_only: Literal[True] = True
    persistence_allowed: Literal[False] = False
    approval_allowed: Literal[False] = False
    patient_message_allowed: Literal[False] = False

    @model_validator(mode="after")
    def _one_study(self) -> ProfessionalResearchContext:
        if self.study_id != self.advisory_draft.study_id:
            raise ValueError("Research-chat context contains mismatched study IDs.")
        if self.grounded_claims != self.advisory_draft.grounded_claims:
            raise ValueError("Research-chat claims differ from the validated draft ledger.")
        return self

    @classmethod
    def from_draft(cls, draft: ClinicalDraft) -> ProfessionalResearchContext:
        """Copy a validated draft into the non-persisting chat plane."""

        if not draft.grounded_claims:
            raise ProfessionalResearchChatError(
                "Professional chat requires a source-linked grounded-claim ledger."
            )
        return cls(
            study_id=draft.study_id,
            grounded_claims=draft.grounded_claims,
            advisory_draft=draft,
        )


@runtime_checkable
class ProfessionalResearchChatProvider(Protocol):
    """Free-form text capability with no workflow mutation methods."""

    @property
    def provider_name(self) -> str:
        """Return the provider identifier."""

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""

    def generate_professional_research_response(
        self,
        *,
        context: ProfessionalResearchContext,
        question: str,
        history: Sequence[dict[str, str]],
    ) -> str:
        """Discuss the synthetic case without tools or structured-output constraints."""


class ProfessionalChatMessage(BaseModel):
    """One in-memory free-form turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=32_000)


class ProfessionalChatExport(BaseModel):
    """Explicit, ignored local export; never a workflow or approval record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["professional-research-chat-v1"] = "professional-research-chat-v1"
    created_at_utc: datetime
    study_id: str
    provider_name: str
    model_name: str
    synthetic_only: Literal[True] = True
    workflow_record: Literal[False] = False
    operator_assertion: Literal["PROFESSIONAL-SYNTHETIC-RESEARCH"]
    banner: str
    messages: tuple[ProfessionalChatMessage, ...]


class ProfessionalResearchChatSession:
    """In-memory session that deliberately has no workflow-service dependency."""

    def __init__(
        self,
        *,
        provider: ProfessionalResearchChatProvider,
        context: ProfessionalResearchContext,
        operator_assertion: str,
    ) -> None:
        if operator_assertion != PROFESSIONAL_OPERATOR_ASSERTION:
            raise ProfessionalResearchChatError(
                "The professional synthetic-research operator assertion is required."
            )
        if not isinstance(provider, ProfessionalResearchChatProvider):
            raise ProfessionalResearchChatError(
                "The configured provider lacks professional research-chat capability."
            )
        self._provider = provider
        self._context = context
        self._messages: list[ProfessionalChatMessage] = []

    @property
    def messages(self) -> tuple[ProfessionalChatMessage, ...]:
        """Return an immutable view of ephemeral in-process history."""

        return tuple(self._messages)

    def ask(self, question: str) -> str:
        """Generate one free-form response without any persistence capability."""

        normalized = question.strip()
        if not normalized:
            raise ProfessionalResearchChatError("Professional-chat question cannot be empty.")
        if len(normalized) > 32_000:
            raise ProfessionalResearchChatError(
                "Professional-chat question exceeds the 32,000-character local limit."
            )
        history = tuple(message.model_dump() for message in self._messages[-24:])
        response = self._provider.generate_professional_research_response(
            context=self._context,
            question=normalized,
            history=history,
        ).strip()
        if not response:
            raise ProfessionalResearchChatError(
                "Professional research provider returned an empty response."
            )
        if len(response) > 32_000:
            raise ProfessionalResearchChatError(
                "Professional research response exceeds the 32,000-character local limit."
            )
        self._messages.extend(
            (
                ProfessionalChatMessage(role="user", content=normalized),
                ProfessionalChatMessage(role="assistant", content=response),
            )
        )
        return response

    def export_transcript(
        self,
        *,
        export_dir: Path,
        filename: str | None = None,
    ) -> Path:
        """Explicitly export an otherwise ephemeral transcript to an ignored directory."""

        if not self._messages:
            raise ProfessionalResearchChatError("Cannot export an empty chat transcript.")
        safe_filename = filename or f"{self._context.study_id}_{uuid4().hex}.json"
        if Path(safe_filename).name != safe_filename or not safe_filename.endswith(".json"):
            raise ProfessionalResearchChatError(
                "Research-chat export filename must be one local JSON basename."
            )
        resolved_dir = export_dir.expanduser().resolve()
        resolved_dir.mkdir(parents=True, exist_ok=True)
        destination = (resolved_dir / safe_filename).resolve()
        if not destination.is_relative_to(resolved_dir):
            raise ProfessionalResearchChatError(
                "Research-chat export must remain inside the selected export directory."
            )
        payload = ProfessionalChatExport(
            created_at_utc=datetime.now(UTC),
            study_id=self._context.study_id,
            provider_name=self._provider.provider_name,
            model_name=self._provider.model_name,
            operator_assertion=PROFESSIONAL_OPERATOR_ASSERTION,
            banner=PROFESSIONAL_RESEARCH_BANNER,
            messages=self.messages,
        )
        destination.write_text(
            json.dumps(payload.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return destination
