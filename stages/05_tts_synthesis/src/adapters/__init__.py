"""TTS Adapters Package — Layer 5 (Gemini 2.5 Flash TTS, ElevenLabs v3 & IndicParler-TTS)."""

from src.adapters.base_api import BaseAPITTSAdapter
from src.adapters.elevenlabs import ElevenLabsAdapter
from src.adapters.gemini import GeminiTTSAdapter
from src.adapters.local_indic_parler import IndicParlerAdapter

__all__ = [
    "BaseAPITTSAdapter",
    "GeminiTTSAdapter",
    "ElevenLabsAdapter",
    "IndicParlerAdapter",
]
