"""
Defensive parsing of the LLM's JSON output, plus per-segment validation.
LLMs occasionally wrap JSON in markdown fences or add commentary -- this
module strips that before parsing, and never lets a malformed or
out-of-vocabulary field silently reach downstream layers.
"""

import json
import re

from .config import EMOTION_VOCAB

# Real failure observed: Qwen attributed a pure action/scene-description
# sentence (no quoted dialogue at all -- "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে
# এগিয়ে গেল।") to the collective pronoun "সবাই" ("everyone") as if it were
# an individual speaker. This is wrong for two reasons: (1) a group
# reference isn't a specific person who can be voice-cast in Layer 4 --
# there's no single voice for "everyone" -- and (2) with no dialogue
# quoted, the sentence is narration by definition.
#
# Kept deliberately small and conservative: only words that are
# UNAMBIGUOUSLY collective/plural and never used as a personal name in
# Bengali. Words like তারা/এরা ("they") are deliberately left OUT of this
# list -- তারা in particular is also a common personal name (Tara), so
# auto-correcting it here risks wrongly overwriting a real character.
_COLLECTIVE_SPEAKER_TERMS = {
    "সবাই", "সবাইকে", "সবার", "সকলে", "সকলেই", "সকলকে", "ওরা", "ওদের",
}


# When the model ignores "use one of the 7 labels" and writes its own word
# (observed: "curious"), the old behaviour was to flatten it to neutral and
# flag the segment -- which loses real information for obvious cases like
# "excited" (that's joy, not neutral). This maps common out-of-vocabulary
# words to the closest label we actually have. Deliberately conservative:
# milder states (annoyed, impatient, curious...) go to neutral rather than
# to a stronger label, matching the EMOTION CALIBRATION rule in the prompt.
# Anything NOT in this table still falls back to neutral + low-confidence.
_EMOTION_SYNONYMS = {
    # -> joy
    "happy": "joy", "joyful": "joy", "excited": "joy", "delighted": "joy",
    "cheerful": "joy", "amused": "joy", "playful": "joy", "hopeful": "joy",
    "relieved": "joy", "proud": "joy", "grateful": "joy", "affectionate": "joy",
    "warm": "joy", "thrilled": "joy", "elated": "joy", "enthusiastic": "joy",
    # -> sadness
    "sad": "sadness", "sorrowful": "sadness", "melancholy": "sadness",
    "nostalgic": "sadness", "wistful": "sadness", "disappointed": "sadness",
    "regretful": "sadness", "lonely": "sadness", "grief": "sadness",
    "tearful": "sadness", "heartbroken": "sadness", "emotional": "sadness",
    # -> anger (strong forms only)
    "angry": "anger", "furious": "anger", "enraged": "anger", "outraged": "anger",
    # -> fear
    "scared": "fear", "afraid": "fear", "fearful": "fear", "terrified": "fear",
    "frightened": "fear", "panicked": "fear", "anxious": "fear",
    "nervous": "fear", "uneasy": "fear",
    # -> surprise
    "surprised": "surprise", "shocked": "surprise", "astonished": "surprise",
    "amazed": "surprise", "startled": "surprise", "stunned": "surprise",
    # -> disgust
    "disgusted": "disgust", "revolted": "disgust", "repulsed": "disgust",
    # -> subtle literary emotions
    "sarcastic": "sarcasm", "ironic": "sarcasm", "mocking": "sarcasm", "taunting": "sarcasm",
    "tense": "tension", "suspense": "tension", "suspenseful": "tension", "strained": "tension",
    "whispered": "whisper", "whispering": "whisper", "hushed": "whisper", "softly": "whisper",
    "tender": "affection", "loving": "affection", "fond": "affection", "caring": "affection",
    "worried": "worry", "concerned": "worry", "troubled": "worry",
    "longing": "nostalgia", "reminiscent": "nostalgia",
    "begging": "pleading", "imploring": "pleading", "beseeching": "pleading",
    # -> neutral (milder states -- never escalated to a stronger label)
    "calm": "neutral", "serious": "neutral", "thoughtful": "neutral",
    "reflective": "neutral", "pensive": "neutral", "curious": "neutral",
    "contemplative": "neutral", "determined": "neutral", "confused": "neutral",
    "annoyed": "neutral", "irritated": "neutral", "frustrated": "neutral",
    "impatient": "neutral", "hesitant": "neutral", "puzzled": "neutral",
}

_SYNONYM_ISSUE_PREFIX = "emotion_synonym:"


def has_low_confidence_issue(issues) -> bool:
    """A segment is low-confidence if anything had to be GUESSED. Mapping a
    known synonym ("excited" -> joy) is a deterministic normalization, not a
    guess, so it doesn't count."""
    return any(not i.startswith(_SYNONYM_ISSUE_PREFIX) for i in issues)


def strip_json_wrapper(raw: str) -> str:
    """Removes markdown code fences and any leading/trailing prose around
    the JSON array, by slicing between the first '[' and the last ']'."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text.strip()


def parse_llm_json(raw: str):
    """Returns a list on success, or None if it could not be parsed as a
    JSON array. Never raises -- callers check for None."""
    cleaned = strip_json_wrapper(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    return data


def validate_segment(item, allowed_emotions=None):
    """
    Validates one parsed JSON object against the schema.
    Returns (cleaned_dict_or_None, issues_list).
    A None return means the segment is unusable and should be skipped
    entirely (not force-fit) -- e.g. missing speaker or missing text.
    An invalid (but present) emotion is coerced to "neutral" and flagged
    in issues, rather than discarding the whole segment. A collective/group
    pronoun used as "speaker" (see _COLLECTIVE_SPEAKER_TERMS above) is
    corrected to "narrator" and flagged the same way.
    """
    issues = []

    if not isinstance(item, dict):
        return None, ["not_a_dict"]

    speaker = item.get("speaker")
    emotion = item.get("emotion")
    text = item.get("text")

    if not speaker or not isinstance(speaker, str) or not speaker.strip():
        return None, ["empty_or_missing_speaker"]

    if not text or not isinstance(text, str) or not text.strip():
        return None, ["empty_or_missing_text"]

    speaker = speaker.strip()

    if speaker in _COLLECTIVE_SPEAKER_TERMS:
        issues.append(f"collective_speaker:{speaker!r}_corrected_to_narrator")
        speaker = "narrator"

    vocab = list(allowed_emotions) if allowed_emotions is not None else EMOTION_VOCAB

    if isinstance(emotion, str):
        emotion = emotion.strip().lower()   # "Joy" / " sadness " are fine

    if emotion not in vocab:
        mapped = _EMOTION_SYNONYMS.get(emotion) if isinstance(emotion, str) else None
        if mapped is not None and mapped in vocab:
            issues.append(f"{_SYNONYM_ISSUE_PREFIX}{emotion!r}->{mapped}")
            emotion = mapped
        else:
            fallback = "neutral" if "neutral" in vocab else vocab[0]
            issues.append(f"invalid_emotion:{emotion!r}_coerced_to_{fallback}")
            emotion = fallback

    return {"speaker": speaker, "emotion": emotion, "text": text.strip()}, issues
