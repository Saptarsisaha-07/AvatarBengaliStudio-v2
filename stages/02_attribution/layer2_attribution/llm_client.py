"""
Google Gemini API client facade for Layer 2.

Stage 2 is isolated behind `LLMClient`, backed by `GeminiProvider` in
`layer2_attribution.providers.gemini`.
"""

import httpx

from . import config
from .providers import (
    APIRequestError,
    GeminiProvider,
    GenerationAborted,
    ProviderConfigError,
    build_provider,
)


class LLMClient:
    """Google Gemini API client for Bengali character, emotion & gender attribution."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: httpx.Client | None = None,
    ):
        self._backend: GeminiProvider = build_provider(
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
        )
        self.provider_name: str = self._backend.provider_name
        self.model_name: str = self._backend.model_name
        self.base_url: str = self._backend.base_url
        self._on_progress = None

    def set_emotions(self, emotions: list[str] | None) -> None:
        self._backend.emotions = list(emotions) if emotions else None

    @property
    def on_progress(self):
        return self._on_progress

    @on_progress.setter
    def on_progress(self, callback) -> None:
        self._on_progress = callback
        self._backend.on_progress = callback

    def warm_up(self) -> None:
        """Verify Gemini credentials once per session before processing chunks."""
        self._backend.warm_up()

    def complete(self, prompt: str) -> tuple[str, float]:
        """Run chunk attribution and return `(raw_json_array_text, elapsed_seconds)`."""
        return self._backend.complete(prompt)

    def complete_short(self, prompt: str, max_tokens: int | None = None) -> tuple[str, float]:
        """Run a short gender-classification call and return `(text, elapsed_seconds)`."""
        return self._backend.complete_short(prompt, max_tokens=max_tokens)

    def close(self) -> None:
        self._backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


__all__ = [
    "APIRequestError",
    "GenerationAborted",
    "LLMClient",
    "ProviderConfigError",
    "config",
]
