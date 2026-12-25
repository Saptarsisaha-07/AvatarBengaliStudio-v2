"""
Layer 3 configuration -- every number that shapes pauses and pace lives here.

Nothing in Layer 3 calls a model. Every value below is a plain, inspectable
rule, so you can tune the delivery by editing numbers rather than prompts.
All of it is overridable per call: annotate(segments, config=ProsodyConfig(...)).

The values are sensible starting points for narrated Bengali prose. They are
NOT yet tuned against how Indic Parler-TTS actually sounds -- that needs
listening tests on your machine (see README, "Tuning").
"""

from dataclasses import dataclass, field

# Same vocabulary Layer 2 emits (layer2_attribution/config.py). Duplicated on
# purpose so Layer 3 does not import Layer 2 -- the layers stay independent.
EMOTION_VOCAB = [
    "neutral",
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
    "sarcasm",
    "tension",
    "whisper",
    "affection",
    "worry",
    "nostalgia",
    "pleading",
]


def _emotion_pace():
    # 1.0 = normal speaking rate. Only a hint for Layer 4/5 (it becomes
    # "slow" / "moderate" / "fast" in the voice description); Layer 6 never
    # time-stretches audio with it.
    return {
        "neutral": 1.00,
        "joy": 1.05,
        "sadness": 0.85,
        "anger": 1.10,
        "fear": 1.10,
        "surprise": 1.10,
        "disgust": 0.95,
        "sarcasm": 0.95,
        "tension": 1.05,
        "whisper": 0.90,
        "affection": 0.92,
        "worry": 0.96,
        "nostalgia": 0.90,
        "pleading": 0.94,
    }


def _emotion_pause_scale():
    # Multiplies every pause that FOLLOWS a chunk of that emotion.
    # Sad speech lingers; angry speech is clipped.
    return {
        "neutral": 1.00,
        "joy": 0.95,
        "sadness": 1.20,
        "anger": 0.85,
        "fear": 0.95,
        "surprise": 0.90,
        "disgust": 1.05,
        "sarcasm": 1.05,
        "tension": 1.05,
        "whisper": 1.15,
        "affection": 1.10,
        "worry": 1.05,
        "nostalgia": 1.15,
        "pleading": 1.05,
    }


@dataclass
class ProsodyConfig:
    # ------------------------------------------------------------------
    # Pause after a chunk, by the punctuation it ends with (milliseconds)
    # ------------------------------------------------------------------
    pause_sentence_ms: int = 500        # ।
    pause_question_ms: int = 550        # ?
    pause_exclaim_ms: int = 500         # !
    pause_double_danda_ms: int = 650    # ॥  (verse / section end)
    pause_ellipsis_ms: int = 850        # … / ……  trailing off, hesitation
    pause_dash_ms: int = 300            # —  cut-off speech
    pause_semicolon_ms: int = 300       # ;  :
    pause_comma_ms: int = 220           # ,
    pause_unterminated_ms: int = 350    # chunk ends with no punctuation at all
    pause_forced_split_ms: int = 80     # a too-long sentence cut at a space

    # ------------------------------------------------------------------
    # Structural pauses (these take the LARGER of themselves and the
    # punctuation pause, they are not added on top of it)
    # ------------------------------------------------------------------
    pause_line_break_ms: int = 650      # single newline in the source
    pause_paragraph_ms: int = 800       # blank line in the source

    # "মিতা আস্তে বলল," -> “বাবা, ...”  : a short beat, not a full stop.
    pause_lead_in_ms: int = 250
    # Added when the next segment is spoken by a different voice.
    speaker_change_extra_ms: int = 150
    # Silence after the very last chunk (Layer 6 may trim or extend it).
    pause_end_ms: int = 600

    # ------------------------------------------------------------------
    # Chunking for the TTS model
    # ------------------------------------------------------------------
    # A sentence longer than this is cut at clause punctuation (, ; : —),
    # and only if there is none, at a space. Raising this slightly (260) and
    # packing consecutive same-segment sentences reduces TTS API roundtrips
    # while improving natural multi-sentence phrasing.
    max_chunk_chars: int = 260

    # Chunks shorter than this many characters (of tts_text) are merged into
    # a neighbour in the same segment -- 0 turns merging/packing off.
    min_chunk_chars: int = 12

    # Pack consecutive sentences within the SAME segment (same speaker & emotion,
    # no line/paragraph/ellipsis/dash break) up to this length when min_chunk_chars > 0.
    pack_sentences: bool = True
    pack_target_chars: int = 240

    # ------------------------------------------------------------------
    # Text cleaning for TTS (tts_text is cleaned; `text` keeps the wording)
    # ------------------------------------------------------------------
    # A chunk with no terminal punctuation gets "।" appended in tts_text only.
    # TTS models tend to trail off or ramble without a sentence end.
    append_danda_if_unterminated: bool = True
    # Runs of "…", "……", "..." become this single mark in tts_text.
    ellipsis_tts: str = "…"

    # ------------------------------------------------------------------
    # Pace
    # ------------------------------------------------------------------
    emotion_pace: dict = field(default_factory=_emotion_pace)
    emotion_pause_scale: dict = field(default_factory=_emotion_pause_scale)
    # The narrator's emotion is applied at this fraction of its strength --
    # narration should colour the story, not perform it like a character.
    narrator_pace_damping: float = 0.5
    ellipsis_pace_factor: float = 0.90   # trailing-off lines are slower
    exclaim_pace_factor: float = 1.05
    slow_below: float = 0.93             # pace_factor < this  -> "slow"
    fast_above: float = 1.07             # pace_factor > this  -> "fast"
    pace_min: float = 0.70
    pace_max: float = 1.30

    # What a SINGLE newline in the text means:
    #   "auto"   (default) a real line break only when the next line starts a
    #            dialogue (— – ― “ ‘ "). Otherwise it is a soft wrap: PDFs and
    #            OCR output (Layer 1's too) break lines mid-sentence, and
    #            pausing there would chop sentences at the page margin.
    #   "always" every newline is a line break (verse, one-line-per-thought).
    #   "never"  every single newline is a soft wrap.
    # A blank line (paragraph break) is always real, in every mode.
    line_break_mode: str = "auto"

    # ------------------------------------------------------------------
    # Aligning segments back to the source text (paragraph detection)
    # ------------------------------------------------------------------
    # A segment is looked for within this many letters ahead of where the
    # previous one ended. Wide enough to survive one paraphrased segment,
    # narrow enough that a common short word can't match far away.
    alignment_slack_chars: int = 400


DEFAULT_CONFIG = ProsodyConfig()
