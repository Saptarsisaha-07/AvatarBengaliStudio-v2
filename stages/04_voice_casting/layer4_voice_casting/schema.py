"""
Layer 4 output schema -- the contract with Layers 5 and 6.
Do not rename fields without updating those layers.
"""
import json
from dataclasses import dataclass, field, asdict, fields


def _from_dict(cls, d):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class VoiceProfile:
    """One speaker's voice RECIPE (Parler has no voice embedding to save)."""
    name: str                 # canonical name from Layer 2, or "narrator"
    is_narrator: bool
    voice_id: str             # pool entry id, e.g. "aditi"
    speaker: str              # Parler speaker name used in the description
    variant: str              # "v0" / "v1" / "v2"
    gender: str               # "male" | "female" (the pool voice's gender)
    gender_known: bool        # False = Layer 2 gave no gender; Layer 4 balanced it
    tier: str                 # "narrator" | "main" | "minor"
    descriptor: str           # fixed timbre wording inside the description
    pitch_semitones: float    # post-process offset (Layer 5/6)
    speed_factor: float       # post-process offset (Layer 5/6)
    seed: int                 # set before each generate call (Layer 5)
    line_count: int = 0       # informational, refreshed every run
    char_count: int = 0

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


@dataclass
class ResolvedSegment:
    """One Layer 2 segment plus everything Layer 5 needs to synthesise it."""
    segment_id: int
    speaker: str
    emotion: str
    text: str                 # unchanged from Layer 2
    chunk_id: int
    low_confidence: bool
    voice_id: str
    description: str          # full Parler description for THIS segment
    seed: int
    pitch_semitones: float
    speed_factor: float
    cache_key: str            # sha256(model|text|description|seed); excludes pitch/speed
                              # because those are applied after the cached raw audio

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


@dataclass
class CastingResult:
    segments: list            # list[ResolvedSegment], same order as Layer 2
    voices: dict              # name -> VoiceProfile (includes "narrator")
    diagnostic_summary: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "segments": [asdict(s) for s in self.segments],
            "voices": {k: asdict(v) for k, v in self.voices.items()},
            "diagnostic_summary": self.diagnostic_summary,
        }

    def to_json(self, **kw):
        kw.setdefault("ensure_ascii", False)
        kw.setdefault("indent", 2)
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_dict(cls, d):
        return cls(
            segments=[ResolvedSegment.from_dict(s) for s in d["segments"]],
            voices={k: VoiceProfile.from_dict(v) for k, v in d["voices"].items()},
            diagnostic_summary=d.get("diagnostic_summary", {}),
        )


@dataclass
class ResolvedChunk:
    """One Layer 3 chunk plus everything Layers 5 and 6 need.

    `text` is the text Layer 5 SYNTHESISES (Layer 3's tts_text), so Layer 5's
    runner can read these records unchanged. `original_text` is Layer 3's `text`
    (traceability only). `cache_key` is per CHUNK: it is built from `text`, so two
    sentences of one segment can never share it."""
    index: int
    segment_id: int
    sub_index: int
    sub_count: int
    speaker: str
    emotion: str
    text: str                 # what Layer 5 synthesises (tts_text)
    original_text: str        # Layer 3's `text`
    voice_id: str
    description: str
    seed: int
    pitch_semitones: float    # Layer 6 applies these
    speed_factor: float
    cache_key: str            # sha256(model|text|description|seed); no pitch/speed,
                              # no temperature (Layer 5 appends a _t<temp> suffix)
    pause_after_ms: int       # passed through from Layer 3 for Layer 6
    pause_reason: str
    pace: str                 # Layer 3's label; only used in `description` when
                              # CastingOptions.use_pace is True
    low_confidence: bool = False

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


@dataclass
class ChunkCastingResult:
    chunks: list              # list[ResolvedChunk], Layer 3 playback order
    voices: dict              # name -> VoiceProfile (includes "narrator")
    diagnostic_summary: dict = field(default_factory=dict)

    def to_runner_list(self):
        """Bare list of chunk dicts. Layer 5's runner accepts a bare list as-is
        (text/description/seed/cache_key), and Layer 6 accepts it as a manifest
        once audio_path has been added."""
        return [asdict(c) for c in self.chunks]

    def to_dict(self):
        return {
            "chunks": self.to_runner_list(),
            "voices": {k: asdict(v) for k, v in self.voices.items()},
            "diagnostic_summary": self.diagnostic_summary,
        }

    def to_json(self, **kw):
        kw.setdefault("ensure_ascii", False)
        kw.setdefault("indent", 2)
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_dict(cls, d):
        return cls(
            chunks=[ResolvedChunk.from_dict(c) for c in d["chunks"]],
            voices={k: VoiceProfile.from_dict(v) for k, v in d["voices"].items()},
            diagnostic_summary=d.get("diagnostic_summary", {}),
        )
