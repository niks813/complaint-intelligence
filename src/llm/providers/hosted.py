from openai import OpenAI

from src.llm.base import LLMProvider


class OpenAIProvider(LLMProvider):
    """Hosted LLM provider using the OpenAI API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        timeout: float = 120,
    ):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required.")

        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            timeout=timeout,
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )

        choice = response.choices[0]

        if choice.finish_reason == "length":
            raise RuntimeError("LLM response was truncated.")

        content = choice.message.content

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI returned an empty response.")

        return content