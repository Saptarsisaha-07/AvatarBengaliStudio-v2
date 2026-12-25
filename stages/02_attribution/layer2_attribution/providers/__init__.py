"""
Provider factory and exports for Layer 2 (Google Gemini + offline test stubs).
"""

import httpx

from .. import config
from .base import APIRequestError, BaseAPIProvider, GenerationAborted, ProviderConfigError
from .gemini import GeminiProvider
from .offline import ReplayLLMClient, StubLLMClient, stub_segments


def build_provider(
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    http_client: httpx.Client | None = None,
) -> GeminiProvider:
    """Instantiate the configured Google Gemini provider."""
    resolved = config.resolve_gemini_settings(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
    )
    return GeminiProvider(
        model_name=resolved["model_name"],
        api_key=resolved["api_key"],
        base_url=resolved["base_url"],
        http_client=http_client,
    )


__all__ = [
    "APIRequestError",
    "BaseAPIProvider",
    "GenerationAborted",
    "GeminiProvider",
    "ProviderConfigError",
    "ReplayLLMClient",
    "StubLLMClient",
    "build_provider",
    "stub_segments",
]
