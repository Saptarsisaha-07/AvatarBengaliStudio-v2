"""Layer 3 -- Prosody annotation (rule-based pauses and pacing)."""

from .annotate import annotate
from .config import ProsodyConfig, DEFAULT_CONFIG, EMOTION_VOCAB
from .schema import ProsodyChunk, ProsodyResult

__all__ = [
    "annotate", "ProsodyConfig", "DEFAULT_CONFIG", "EMOTION_VOCAB",
    "ProsodyChunk", "ProsodyResult",
]
