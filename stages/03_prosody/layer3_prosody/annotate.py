"""
Layer 3 entry point: Layer 2's attributed segments in, TTS-ready chunks with
pauses and pace out.

    from layer3_prosody import annotate
    result = annotate(layer2_result, source_text=story_text)
    for chunk in result.chunks:
        ...  # synthesize chunk.tts_text, then wait chunk.pause_after_ms

No model is called anywhere in this layer. Same input -> same output, always.
"""

import re
import unicodedata

from .config import ProsodyConfig, DEFAULT_CONFIG, EMOTION_VOCAB
from .schema import ProsodyChunk, ProsodyResult
from .rules import (
    split_segment, terminal_kind, base_pause, clean_for_tts, pace_for,
    content_only, normalize_punctuation, GAP_DIALOGUE_RE, merge_short_pieces,
)


# ---------------------------------------------------------------------------
# Accepting Layer 2's output in any of its natural shapes
# ---------------------------------------------------------------------------

def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _coerce_segments(segments_or_result) -> list:
    """
    Accepts: an AttributionResult (has .segments), a list of AttributedSegment,
    or a list of plain dicts like expected_attribution.json. Returns a list of
    (segment_id, speaker, emotion, text, low_confidence) tuples. Duck-typed on
    purpose, so Layer 3 does not need Layer 2 installed.
    """
    segs = _get(segments_or_result, "segments", segments_or_result)
    out = []
    for i, s in enumerate(segs):
        sid = _get(s, "segment_id", i)
        out.append((
            i if sid is None else sid,
            str(_get(s, "speaker", "narrator") or "narrator"),
            str(_get(s, "emotion", "neutral") or "neutral"),
            str(_get(s, "text", "") or ""),
            bool(_get(s, "low_confidence", False)),
        ))
    return out


# ---------------------------------------------------------------------------
# Finding paragraph / line breaks by aligning segments to the source text
# ---------------------------------------------------------------------------

def _content_index(s: str):
    chars, idx = [], []
    for i, ch in enumerate(s):
        if unicodedata.category(ch)[0] in ("L", "M", "N"):
            chars.append(ch)
            idx.append(i)
    return "".join(chars), idx


def align_boundaries(segment_texts: list, source: str, slack: int,
                     line_mode: str = "auto") -> tuple:
    """
    Layer 2 does not keep paragraph breaks in its segments, so to know where
    the author started a new paragraph we walk the source text in step with
    the segments. Matching ignores spacing and punctuation (letters only),
    so Layer 2's tidied punctuation can't break it.

    Returns (boundaries, located) where boundaries[i] is 'paragraph', 'line'
    or '' -- the break that FOLLOWS segment i in the source. A segment that
    cannot be found (the model paraphrased it) gets '' and is skipped over;
    the rest still align. Never raises.
    """
    cs, idx = _content_index(source)
    boundaries = [""] * len(segment_texts)
    located = 0
    cursor = 0
    for i, text in enumerate(segment_texts):
        ct = content_only(normalize_punctuation(text))
        if not ct:
            continue
        pos = cs.find(ct, cursor, cursor + slack + len(ct))
        if pos < 0:
            continue
        end = pos + len(ct)
        end_src = idx[end - 1] + 1
        next_src = idx[end] if end < len(idx) else len(source)
        gap = source[end_src:next_src]
        if re.search(r"\n[^\S\n]*\n", gap):
            boundaries[i] = "paragraph"
        elif "\n" in gap and (
            line_mode == "always"
            or (line_mode == "auto" and GAP_DIALOGUE_RE.search(gap))
        ):
            boundaries[i] = "line"
        cursor = end
        located += 1
    return boundaries, located


# ---------------------------------------------------------------------------
# The pause decision
# ---------------------------------------------------------------------------

def _round10(ms: float) -> int:
    return int(round(ms / 10.0)) * 10


def decide_pause(kind, forced, struct, speaker_changes, emotion, cfg):
    """
    Returns (pause_ms, reason). Rules, in order:
      1. punctuation gives the base pause (forced cut -> a tiny one);
      2. a paragraph / line break raises it to at least the structural pause
         -- except a lead-in ("... বলল,") before a different speaker, which
         stays a short beat even across a line break (not across a paragraph);
      3. a different speaker next adds a little extra (not on top of a
         paragraph break, which already marks a change of turn);
      4. the emotion of the chunk scales the whole thing.
    """
    if forced:
        base, reason = cfg.pause_forced_split_ms, "forced_split"
    else:
        base, reason = base_pause(kind, cfg)

    lead_in = speaker_changes and kind in ("comma", "semicolon") and not forced

    if struct == "paragraph":
        if cfg.pause_paragraph_ms > base:
            base, reason = cfg.pause_paragraph_ms, "paragraph_break"
    elif lead_in:
        base, reason = cfg.pause_lead_in_ms, "lead_in"
    elif struct == "line":
        if cfg.pause_line_break_ms > base:
            base, reason = cfg.pause_line_break_ms, "line_break"

    pause = float(base)
    # A paragraph break already marks a change of turn, so it is not padded.
    if speaker_changes and reason not in ("lead_in", "paragraph_break"):
        pause += cfg.speaker_change_extra_ms
    pause *= cfg.emotion_pause_scale.get(emotion, 1.0)
    return max(0, _round10(pause)), reason


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def annotate(segments, source_text: str = None, config: ProsodyConfig = None) -> ProsodyResult:
    """
    segments: Layer 2's AttributionResult, a list of its AttributedSegment, or
              a list of {"speaker", "emotion", "text"} dicts.
    source_text: the original story text Layer 2 was given. OPTIONAL but
              recommended -- without it Layer 3 cannot see paragraph breaks
              (Layer 2 strips them), so a new paragraph gets only a normal
              sentence pause.
    """
    cfg = config or DEFAULT_CONFIG
    segs = _coerce_segments(segments)

    boundaries = [""] * len(segs)
    located = 0
    if source_text:
        boundaries, located = align_boundaries(
            [s[3] for s in segs], source_text, cfg.alignment_slack_chars,
            cfg.line_break_mode,
        )

    chunks = []
    merged_idx = []              # chunk indices that absorbed short neighbours
    lost_pause_total = 0
    emotions_coerced = 0
    empty_skipped = 0
    unterminated_fixed = 0

    all_pieces = []
    short_merged = 0
    for s in segs:
        pcs = split_segment(s[3], cfg.max_chunk_chars, cfg.line_break_mode)
        pcs, n = merge_short_pieces(pcs, cfg)
        short_merged += n
        all_pieces.append(pcs)

    for i, (seg_id, speaker, emotion, text, low_conf) in enumerate(segs):
        pieces = all_pieces[i]
        if not pieces:
            empty_skipped += 1
            continue

        if emotion not in EMOTION_VOCAB:
            emotion, low_conf = "neutral", True
            emotions_coerced += 1

        # The voice that speaks next (skipping segments with no text).
        next_speaker = None
        for j in range(i + 1, len(segs)):
            if all_pieces[j]:
                next_speaker = segs[j][1]
                break
        changes = next_speaker is not None and next_speaker != speaker

        # Filter out pure-punctuation pieces whose cleaned tts_text is empty
        # (e.g. a lone closing quote "”" separated across a paragraph break).
        valid_pieces = []
        for piece in pieces:
            tts = clean_for_tts(piece.raw, cfg)
            if tts.strip():
                valid_pieces.append((piece, tts))

        if not valid_pieces:
            empty_skipped += 1
            continue

        for k, (piece, tts) in enumerate(valid_pieces):
            is_last = k == len(valid_pieces) - 1
            kind = terminal_kind(piece.raw)
            struct = piece.struct or (boundaries[i] if is_last else "")
            pause, reason = decide_pause(
                kind, piece.forced, struct,
                changes and is_last, emotion, cfg,
            )
            if cfg.append_danda_if_unterminated and kind == "none" and tts.endswith("।"):
                unterminated_fixed += 1
            label, factor = pace_for(emotion, speaker, kind, cfg)
            if piece.merged_from > 1:
                merged_idx.append(len(chunks))
                lost_pause_total += piece.lost_pause_ms
            chunks.append(ProsodyChunk(
                index=len(chunks),
                segment_id=seg_id,
                sub_index=k,
                sub_count=len(valid_pieces),
                speaker=speaker,
                emotion=emotion,
                text=normalize_punctuation(piece.raw),
                tts_text=tts,
                pause_after_ms=pause,
                pause_reason=reason,
                pace=label,
                pace_factor=factor,
                speaker_change_after=bool(changes and is_last),
                is_question=kind == "question",
                is_exclamation=kind == "exclaim",
                low_confidence=low_conf,
            ))

    if chunks:
        chunks[-1].pause_after_ms = cfg.pause_end_ms
        chunks[-1].pause_reason = "end_of_text"
        chunks[-1].speaker_change_after = False

    reasons = {}
    for c in chunks:
        reasons[c.pause_reason] = reasons.get(c.pause_reason, 0) + 1

    summary = {
        "segments_in": len(segs),
        "empty_segments_skipped": empty_skipped,
        "total_chunks": len(chunks),
        "total_pause_ms": sum(c.pause_after_ms for c in chunks),
        "pause_reason_counts": reasons,
        "forced_splits": reasons.get("forced_split", 0),
        "short_chunks_merged": short_merged,
        "merged_away_pause_ms": lost_pause_total,
        "pace_counts": {
            label: sum(1 for c in chunks if c.pace == label)
            for label in ("slow", "moderate", "fast")},
        # Which chunks to listen to, for each assumption nobody has verified
        # yet (see README, "Not verified"). Indices are ProsodyChunk.index.
        "review": {
            "merged_chunks": merged_idx,
            "short_chunks": [c.index for c in chunks
                             if len(c.tts_text) < cfg.min_chunk_chars],
            "latin_script_chunks": [c.index for c in chunks
                                    if re.search(r"[A-Za-z]", c.tts_text)],
            "ellipsis_chunks": [c.index for c in chunks
                                if cfg.ellipsis_tts in c.tts_text],
        },
        "short_chunks_remaining": sum(
            1 for c in chunks if len(c.tts_text) < cfg.min_chunk_chars),
        "longest_chunk_chars": max((len(c.tts_text) for c in chunks), default=0),
        "danda_appended_to_unterminated": unterminated_fixed,
        "emotions_coerced_to_neutral": emotions_coerced,
        "low_confidence_chunks": sum(1 for c in chunks if c.low_confidence),
        "paragraph_alignment": {
            "used": bool(source_text),
            "segments_located": located,
            "segments_not_located": (len(segs) - located) if source_text else 0,
        },
    }
    return ProsodyResult(chunks=chunks, diagnostic_summary=summary)
