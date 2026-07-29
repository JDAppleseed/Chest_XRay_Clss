"""Hidden, process-only secret collection for interactive CLI services."""

from __future__ import annotations

import getpass
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, SecretStr

SecretPrompt = Callable[[str], str]


class RuntimeSecretError(RuntimeError):
    """Raised when a configured external service has no runtime credential."""


class RuntimeSecrets(BaseModel):
    """Secrets collected interactively and never serialized by the application."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    openrouter_api_key: SecretStr | None = None


def collect_runtime_secrets(
    *,
    llm_provider: str,
    prompt: SecretPrompt | None = None,
) -> RuntimeSecrets:
    """Collect only secrets required by enabled application services."""

    if llm_provider in {"mock", "ollama"}:
        return RuntimeSecrets()
    if llm_provider != "openrouter":
        raise RuntimeSecretError(f"Unsupported LLM provider: {llm_provider}")

    secret_prompt = prompt or getpass.getpass
    entered = secret_prompt("OpenRouter API key (hidden, process memory only): ").strip()
    if not entered:
        raise RuntimeSecretError(
            "An OpenRouter API key is required. The key must be entered through "
            "the hidden startup prompt."
        )
    return RuntimeSecrets(openrouter_api_key=SecretStr(entered))
