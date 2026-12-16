import os
from pathlib import Path

from dotenv import load_dotenv

from src.llm.base import LLMProvider
from src.llm.providers.hosted import OpenAIProvider
from src.llm.providers.local import OllamaProvider


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def get_llm_provider() -> LLMProvider:
    """Create the LLM provider selected through environment settings."""

    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

    if timeout <= 0:
        raise ValueError("LLM_TIMEOUT_SECONDS must be positive.")

    if provider == "hosted":
        return OpenAIProvider(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            timeout=timeout,
        )

    if provider == "local":
        return OllamaProvider(
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ),
            model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
            timeout=timeout,
        )

    raise ValueError("Invalid LLM_PROVIDER. Choose 'hosted' or 'local'.")