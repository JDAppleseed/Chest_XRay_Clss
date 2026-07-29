"""Validated non-secret configuration for local and remote LLM providers."""

from __future__ import annotations

import os
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


def _environment_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false.")


class LLMSettings(BaseModel):
    """Provider settings without credential logging."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["mock", "ollama", "openrouter"] = "ollama"
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "deepseek/deepseek-v4-pro"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gemma3:4b"
    mock_model: str = "deterministic-clinical-mock-v1"
    prompt_version: str = "synthetic-clinician-chat-v2"
    tavily_api_key: SecretStr | None = None
    enable_web_search: bool = False
    max_agent_turns: int = Field(default=5, ge=1, le=5)

    @field_validator("openrouter_base_url")
    @classmethod
    def _official_openrouter_endpoint(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        parsed = urlparse(normalized)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "openrouter.ai"
            or parsed.path != "/api/v1"
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "OPENROUTER_BASE_URL must be the official https://openrouter.ai/api/v1 endpoint."
            )
        return normalized

    @field_validator("ollama_base_url")
    @classmethod
    def _local_ollama_endpoint(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        parsed = urlparse(normalized)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("OLLAMA_BASE_URL must be an unauthenticated loopback HTTP endpoint.")
        try:
            port = parsed.port
        except ValueError as error:
            raise ValueError("OLLAMA_BASE_URL contains an invalid port.") from error
        if port is None or not 1 <= port <= 65535:
            raise ValueError("OLLAMA_BASE_URL must include a valid explicit port.")
        return normalized

    @model_validator(mode="after")
    def _provider_requirements(self) -> LLMSettings:
        if self.provider == "openrouter" and self.openrouter_api_key is None:
            raise ValueError("An in-memory OpenRouter API key from the getpass prompt is required.")
        if self.enable_web_search:
            raise ValueError("Web search is disabled for the initial proof of concept.")
        return self

    @classmethod
    def from_environment(
        cls,
        *,
        openrouter_api_key: SecretStr | None = None,
        provider_default: Literal["mock", "ollama", "openrouter"] = "ollama",
    ) -> LLMSettings:
        """Load non-secret settings; credentials must be supplied in memory."""

        return cls(
            provider=os.environ.get("LLM_PROVIDER", provider_default).strip().lower(),
            openrouter_api_key=openrouter_api_key,
            openrouter_base_url=os.environ.get(
                "OPENROUTER_BASE_URL",
                "https://openrouter.ai/api/v1",
            ).strip(),
            llm_model=os.environ.get(
                "LLM_MODEL",
                "deepseek/deepseek-v4-pro",
            ).strip(),
            ollama_base_url=os.environ.get(
                "OLLAMA_BASE_URL",
                "http://127.0.0.1:11434",
            ).strip(),
            ollama_model=os.environ.get(
                "OLLAMA_MODEL",
                "gemma3:4b",
            ).strip(),
            mock_model=os.environ.get(
                "MOCK_LLM_MODEL",
                "deterministic-clinical-mock-v1",
            ).strip(),
            prompt_version=os.environ.get(
                "LLM_PROMPT_VERSION",
                "synthetic-clinician-chat-v2",
            ).strip(),
            enable_web_search=_environment_bool("ENABLE_WEB_SEARCH", False),
            max_agent_turns=int(os.environ.get("LLM_MAX_AGENT_TURNS", "5")),
        )
