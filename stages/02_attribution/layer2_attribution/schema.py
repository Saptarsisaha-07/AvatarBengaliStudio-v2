"""
Layer 2 output schema -- the contract with Layers 3 (prosody), 4 (voice
casting), and 5 (TTS). Do not change field names without updating those
layers too, once they exist.
"""

from dataclasses import dataclass, field

# The only values character_genders may contain.
GENDER_MALE, GENDER_FEMALE, GENDER_UNKNOWN = "male", "female", "unknown"
GENDERS = (GENDER_MALE, GENDER_FEMALE, GENDER_UNKNOWN)


@dataclass
class AttributedSegment:
    segment_id: int
    speaker: str          # "narrator" OR a character's canonical name --
                           # exact string match required across the whole document
    emotion: str           # one of config.EMOTION_VOCAB
    text: str               # the exact original Bengali text for this segment
    chunk_id: int             # which input chunk this came from -- traceability
    low_confidence: bool = False  # True if this segment needed a fallback,
                                   # a coerced emotion, or came from a
                                   # JSON-parse-failure whole-chunk fallback


@dataclass
class AttributionResult:
    segments: list          # list[AttributedSegment]
    character_registry: list  # list[str] -- every canonical character name,
                                # in first-appearance order (excludes "narrator"
                                # BY DESIGN -- see the note below, this matters
                                # for Layer 4)
    diagnostic_summary: dict  # total_segments, unique_characters,
                                # low_confidence_count, json_parse_failures,
                                # total_chunks
    character_genders: dict = field(default_factory=dict)
                                # dict[str, str] -- character name -> exactly
                                # one of "male" / "female" / "unknown".
                                # Has an entry for EVERY name in
                                # character_registry (same spelling) and never
                                # for "narrator". "unknown" is a real,
                                # expected answer -- not an error -- whenever
                                # the story gives no gender cue. Consumed by
                                # Layer 4 (voice casting).


# NOTE FOR LAYER 4 (voice casting) -- READ BEFORE WIRING THIS UP:
# character_registry deliberately never includes "narrator" -- registry.py's
# register() skips it explicitly. This means:
#   number of voices needed = len(character_registry) + 1
# The "+1" is the narrator's own voice, which is always required and is
# never optional -- every story has narration even if it has zero named
# characters. Do not derive voice count from len(character_registry) alone,
# or the narrator will silently end up with no assigned voice.
