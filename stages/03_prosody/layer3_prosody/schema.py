"""
Layer 3 output schema -- the contract with Layer 4 (voice casting),
Layer 5 (TTS) and Layer 6 (audio stitching). Do not change field names
without updating those layers too, once they exist.

The unit of output is a ProsodyChunk: one piece of speech that Layer 5
synthesizes in a single call (normally one sentence), together with the
silence Layer 6 must insert AFTER it.
"""

from dataclasses import dataclass, asdict
import json


@dataclass
class ProsodyChunk:
    index: int                # position in the whole story, 0-based, gap-free
    segment_id: int           # the Layer 2 segment this came from (several
                              # chunks can share one segment_id). This is the
                              # key to join Layer 4's per-segment output to
                              # Layer 3's chunks.
    sub_index: int            # this chunk's position INSIDE its segment,
                              # 0-based: (segment_id, sub_index) is unique
    sub_count: int            # how many chunks the segment was cut into
                              # (1 = the segment was not split)
    speaker: str              # copied from Layer 2: "narrator" or a character
                              # name -- Layer 4 maps this to a voice
    emotion: str              # one of config.EMOTION_VOCAB
    text: str                 # this piece's text from Layer 2, for
                              # traceability. Not byte-identical: Chinese-style
                              # punctuation is mapped back (。->।  ？->?  ！->!
                              # ，->,  ；->;  ：->:) and a line wrap or a merge
                              # of short pieces becomes a single space. No
                              # letter or word is ever added, dropped or
                              # changed (tests check this).
    tts_text: str             # what Layer 5 should actually speak: quotes and
                              # dialogue dashes removed, spacing tidied, a
                              # sentence end added if missing. Same words as
                              # `text`; only punctuation/spacing differ.
    pause_after_ms: int       # silence Layer 6 inserts after this chunk's
                              # audio. The only pause field: no "pause before",
                              # so a gap is never counted twice.
    pause_reason: str         # why that pause: sentence_end | question |
                              # exclamation | ellipsis | dash | comma |
                              # semicolon | double_danda | unterminated |
                              # forced_split | line_break | paragraph_break |
                              # lead_in | end_of_text
    pace: str                 # "slow" | "moderate" | "fast"  (for Layer 4's
                              # voice description)
    pace_factor: float        # the number behind `pace` (1.0 = normal)
    speaker_change_after: bool  # the next chunk is a different voice
    is_question: bool
    is_exclamation: bool
    low_confidence: bool = False   # inherited from Layer 2, or set here when
                                   # an unknown emotion was coerced to neutral


@dataclass
class ProsodyResult:
    chunks: list              # list[ProsodyChunk], in playback order
    diagnostic_summary: dict  # see annotate.py for the keys

    def by_segment(self) -> dict:
        """{segment_id: [chunks in order]} -- the join with Layer 4's output,
        which is keyed by the same Layer 2 segment_id."""
        out = {}
        for c in self.chunks:
            out.setdefault(c.segment_id, []).append(c)
        return out

    def to_dict(self) -> dict:
        return {
            "chunks": [asdict(c) for c in self.chunks],
            "diagnostic_summary": self.diagnostic_summary,
        }

    def to_json(self, **kwargs) -> str:
        kwargs.setdefault("ensure_ascii", False)   # keep Bengali readable
        kwargs.setdefault("indent", 2)
        return json.dumps(self.to_dict(), **kwargs)

    @staticmethod
    def from_dict(data: dict) -> "ProsodyResult":
        return ProsodyResult(
            chunks=[ProsodyChunk(**c) for c in data["chunks"]],
            diagnostic_summary=data.get("diagnostic_summary", {}),
        )


# NOTE FOR LAYER 6 (stitching):
#   gap between chunk i and chunk i+1  ==  chunks[i].pause_after_ms
#   The last chunk's pause_after_ms is the trailing silence at the end.
#
# NOTE FOR LAYER 4 / 5:
#   Synthesize `tts_text`, not `text`. `pace` / `pace_factor` and `emotion`
#   are hints for the voice description; Layer 3 itself never touches audio.
