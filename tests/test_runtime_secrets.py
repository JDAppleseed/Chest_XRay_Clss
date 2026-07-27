from __future__ import annotations

import pytest

from cxr_poc.runtime_secrets import (
    RuntimeSecretError,
    collect_runtime_secrets,
)


def test_mock_mode_does_not_request_an_external_secret() -> None:
    def unexpected_prompt(_message: str) -> str:
        raise AssertionError("Offline mock mode must not prompt for an API key.")

    secrets = collect_runtime_secrets(
        llm_provider="mock",
        prompt=unexpected_prompt,
    )

    assert secrets.openrouter_api_key is None


def test_ollama_mode_does_not_request_an_external_secret() -> None:
    def unexpected_prompt(_message: str) -> str:
        raise AssertionError("Local Ollama mode must not prompt for an API key.")

    secrets = collect_runtime_secrets(
        llm_provider="ollama",
        prompt=unexpected_prompt,
    )

    assert secrets.openrouter_api_key is None


def test_openrouter_secret_is_required_hidden_and_not_serialized() -> None:
    prompted: list[str] = []
    raw_key = "runtime-only-test-credential"

    secrets = collect_runtime_secrets(
        llm_provider="openrouter",
        prompt=lambda message: prompted.append(message) or raw_key,
    )

    assert prompted == ["OpenRouter API key (hidden, process memory only): "]
    assert secrets.openrouter_api_key is not None
    assert secrets.openrouter_api_key.get_secret_value() == raw_key
    assert raw_key not in repr(secrets)
    assert raw_key not in secrets.model_dump_json()


def test_openrouter_empty_hidden_prompt_fails_closed() -> None:
    with pytest.raises(RuntimeSecretError, match="hidden startup prompt"):
        collect_runtime_secrets(
            llm_provider="openrouter",
            prompt=lambda _message: "   ",
        )


def test_unknown_secret_bearing_service_fails_before_startup() -> None:
    with pytest.raises(RuntimeSecretError, match="Unsupported LLM provider"):
        collect_runtime_secrets(
            llm_provider="unknown",
            prompt=lambda _message: "unused",
        )
