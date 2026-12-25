"""Build the per-segment Parler description. Only the emotion token varies."""
import hashlib

from .config import (DESCRIPTION_TEMPLATE, EMOTION_TOKEN_CHARACTER,
                     EMOTION_TOKEN_NARRATOR, PACE_PHRASES)


def emotion_token(emotion: str, is_narrator: bool) -> str:
    table = EMOTION_TOKEN_NARRATOR if is_narrator else EMOTION_TOKEN_CHARACTER
    return table.get(emotion, table["neutral"])   # unknown emotion -> neutral


def build_description(voice, emotion: str, pace: str = None) -> str:
    """pace=None (or an unknown label) -> the moderate phrase, i.e. the v1 text."""
    return DESCRIPTION_TEMPLATE.format(
        speaker=voice.speaker,
        token=emotion_token(emotion, voice.is_narrator),
        pace_phrase=PACE_PHRASES.get(pace, PACE_PHRASES["moderate"]),
        descriptor=voice.descriptor,
    )


def segment_cache_key(text: str, description: str, seed: int, model_id: str) -> str:
    raw = f"{model_id}\x1f{text}\x1f{description}\x1f{seed}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
