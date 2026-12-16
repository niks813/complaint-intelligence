from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """
    Abstract interface for Large Language Model providers.

    Every provider implementation must follow this interface.
    This allows the application to switch between hosted and
    locally running LLMs without changing the assistant service.
    """

    @abstractmethod
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Generate a text response using an LLM.

        Args:
            system_prompt: Instructions defining the assistant's
                role, behaviour, and response requirements.
            user_prompt: The user-specific input sent to the LLM.

        Returns:
            str: Generated response from the LLM.

        Raises:
            NotImplementedError: If a subclass does not implement
                this method.
        """
        raise NotImplementedError