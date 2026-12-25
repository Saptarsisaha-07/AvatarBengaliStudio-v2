"""
Layer 2: Bengali Character, Emotion & Gender Attribution.
"""

from . import config
from .attribute import attribute
from .llm_client import GenerationAborted, LLMClient, ProviderConfigError
from .schema import AttributedSegment, AttributionResult

__all__ = [
    "AttributedSegment",
    "AttributionResult",
    "GenerationAborted",
    "LLMClient",
    "ProviderConfigError",
    "attribute",
    "config",
]
