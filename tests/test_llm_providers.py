from unittest.mock import Mock

import pytest

from src.llm.provider_factory import get_llm_provider
from src.llm.providers import hosted, local
from src.llm.providers.hosted import OpenAIProvider
from src.llm.providers.local import OllamaProvider


def test_openai_provider_sends_json_request(monkeypatch):
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(content='{"result": "success"}'),
        )
    ]

    monkeypatch.setattr(hosted, "OpenAI", lambda **kwargs: client)

    provider = OpenAIProvider(api_key="test-key")
    result = provider.generate(
        system_prompt="Return JSON.",
        user_prompt="Test prompt.",
    )

    assert result == '{"result": "success"}'
    client.chat.completions.create.assert_called_once()


def test_openai_provider_rejects_missing_api_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIProvider(api_key="")


def test_openai_provider_rejects_truncated_response(monkeypatch):
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        Mock(finish_reason="length", message=Mock(content="{}"))
    ]

    monkeypatch.setattr(hosted, "OpenAI", lambda **kwargs: client)

    provider = OpenAIProvider(api_key="test-key")

    with pytest.raises(RuntimeError, match="truncated"):
        provider.generate(system_prompt="Test", user_prompt="Test")


def test_ollama_provider_sends_non_streaming_json_request(monkeypatch):
    response = Mock()
    response.json.return_value = {
        "message": {"content": '{"result": "success"}'}
    }

    post = Mock(return_value=response)
    monkeypatch.setattr(local.httpx, "post", post)

    provider = OllamaProvider()
    result = provider.generate(
        system_prompt="Return JSON.",
        user_prompt="Test prompt.",
    )

    assert result == '{"result": "success"}'
    response.raise_for_status.assert_called_once()

    request = post.call_args.kwargs["json"]
    assert request["model"] == "qwen2.5:3b"
    assert request["stream"] is False
    assert request["format"] == "json"


def test_ollama_provider_uses_configured_url_and_model(monkeypatch):
    response = Mock()
    response.json.return_value = {
        "message": {"content": "{}"}
    }

    post = Mock(return_value=response)
    monkeypatch.setattr(local.httpx, "post", post)

    provider = OllamaProvider(
        base_url="http://localhost:11434/",
        model="custom-model",
    )

    provider.generate(system_prompt="Test", user_prompt="Test")

    assert post.call_args.args[0] == "http://localhost:11434/api/chat"
    assert post.call_args.kwargs["json"]["model"] == "custom-model"


def test_factory_selects_hosted_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "hosted")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    provider = get_llm_provider()

    assert isinstance(provider, OpenAIProvider)


def test_factory_selects_local_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")

    provider = get_llm_provider()

    assert isinstance(provider, OllamaProvider)


def test_factory_rejects_invalid_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "unsupported")

    with pytest.raises(ValueError, match="Invalid LLM_PROVIDER"):
        get_llm_provider()


def test_factory_rejects_invalid_timeout(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0")

    with pytest.raises(ValueError, match="must be positive"):
        get_llm_provider()