"""
Layer 4 configuration: voice pool, voice variants, emotion->Parler tokens,
and the knobs for the casting algorithm.

!! VERIFY BEFORE TRUSTING: DEFAULT_POOL uses the Bengali speaker names I
!! believe Indic Parler-TTS lists on its model card (Aditi, Riya, Rashmi,
!! Arjun, Tapan, Arnav). I could not check the model card from here. Open
!! https://huggingface.co/ai4bharat/indic-parler-tts, confirm the names,
!! genders and which ones are recommended for Bengali, then edit this list
!! (or pass a JSON file with --pool). Order inside each gender = preference.
"""

from dataclasses import dataclass
from typing import Optional

NARRATOR = "narrator"

# Must match layer2_attribution/config.py EMOTION_VOCAB.
EMOTION_VOCAB = [
    "neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust",
    "sarcasm", "tension", "whisper", "affection", "worry", "nostalgia", "pleading",
]

# Emotion/style token placed in the description's emotion slot.
# "neutral" depends on who is speaking: narration style for the narrator,
# conversational style for characters.
EMOTION_TOKEN_NARRATOR = {
    "neutral": "Narration", "joy": "Happy", "sadness": "Sad", "anger": "Anger",
    "fear": "Fear", "surprise": "Surprise", "disgust": "Disgust",
    "sarcasm": "Sarcastic", "tension": "Tense", "whisper": "Whispering",
    "affection": "Affectionate", "worry": "Worried", "nostalgia": "Nostalgic",
    "pleading": "Pleading",
}
EMOTION_TOKEN_CHARACTER = dict(EMOTION_TOKEN_NARRATOR, neutral="Conversation")

# Only the {token} slot changes between a character's lines. Everything else
# in the description is fixed per character, which is what keeps the voice
# recognisable across emotions.
DESCRIPTION_TEMPLATE = (
    "{speaker} speaks in Bengali with {token} emotion, {pace_phrase}. "
    "{descriptor}The recording is of very high quality with no background noise."
)

# The pace slot. "moderate" is the phrase every v1 description used, so descriptions
# (and therefore cache keys and saved voices) are byte-identical to v1 unless
# CastingOptions.use_pace=True AND a chunk is labelled slow/fast by Layer 3.
PACE_PHRASES = {
    "slow": "at a slow, deliberate pace",
    "moderate": "at a clear, moderate pace",
    "fast": "at a quick, lively pace",
}

# (id, Parler speaker name, gender). Order = preference within a gender.
DEFAULT_POOL = [
    {"id": "aditi", "speaker": "Aditi", "gender": "female"},
    {"id": "riya", "speaker": "Riya", "gender": "female"},
    {"id": "rashmi", "speaker": "Rashmi", "gender": "female"},
    {"id": "arjun", "speaker": "Arjun", "gender": "male"},
    {"id": "tapan", "speaker": "Tapan", "gender": "male"},
    {"id": "arnav", "speaker": "Arnav", "gender": "male"},
]

# Variants let one Parler speaker act as several different-sounding people.
# pitch/speed are applied AFTER synthesis (Layer 5/6) and are deterministic.
# Keep |pitch| <= 3 semitones; larger shifts start to sound robotic.
VARIANTS = [
    {"key": "v0", "pitch": 0.0, "speed": 1.00, "descriptor": ""},
    {"key": "v1", "pitch": 2.0, "speed": 1.04,
     "descriptor": "The voice is slightly higher and lighter. "},
    {"key": "v2", "pitch": -2.0, "speed": 0.96,
     "descriptor": "The voice is slightly deeper and calmer. "},
]


@dataclass
class CastingOptions:
    narrator_voice_id: str = "aditi"   # reserved for the narrator (variant v0)
    main_max: int = 4                  # at most this many "main" characters
    min_main_share: float = 0.05       # ...each with >=5% of character text
    cooccur_window: int = 8            # segments; characters speaking within
                                       # this window of each other must sound different
    max_distinct_voices: Optional[int] = 6   # total incl. narrator; None = no cap
    model_id: str = "indic_parler_bengali"   # goes into the cache key
    # Use Layer 3's per-chunk `pace` label (slow/moderate/fast) in the description.
    # OFF by default: it makes a character's description vary per line, which can
    # add voice drift. Turn on only after listening (see README).
    use_pace: bool = False
