"""
cast_chunks(): voice casting for Layer 3's chunks.

Layer 3 cuts each Layer 2 segment into sentence-level chunks, and Layer 5
synthesises one chunk per call, so the cache key, the description and the
text to speak must be resolved per CHUNK, not per segment.

Voices are still cast per SEGMENT (that is what the "who talks near whom"
clash rules are defined on); every chunk then inherits its speaker's voice.
The voice recipes are exactly those cast() produces for the same inputs.
"""
from collections import Counter
from typing import Optional

from .config import NARRATOR, CastingOptions
from .emotion_styles import build_description, segment_cache_key
from .resolver import _get, cast, normalize_attribution
from .schema import ChunkCastingResult, ResolvedChunk


def _normalize_chunks(prosody):
    """Accept a ProsodyResult, {"chunks": [...]}, or a list of chunk dicts/objects."""
    if isinstance(prosody, list):
        raw = prosody
    else:
        raw = _get(prosody, "chunks")
    if raw is None:
        raise ValueError("prosody input has no 'chunks'")
    out, notes = [], []
    for pos, c in enumerate(raw):
        tts = _get(c, "tts_text")
        if tts is None:
            tts = _get(c, "text", "")
            notes.append(f"chunk {pos} has no tts_text; its text was used instead")
        idx = _get(c, "index", pos)
        out.append({
            "index": pos if idx is None else idx,
            "segment_id": _get(c, "segment_id", pos),
            "sub_index": _get(c, "sub_index", 0),
            "sub_count": _get(c, "sub_count", 1),
            "speaker": _get(c, "speaker") or NARRATOR,
            "emotion": _get(c, "emotion") or "neutral",
            "tts_text": tts,
            "original_text": _get(c, "text", tts),
            "pause_after_ms": int(_get(c, "pause_after_ms", 0) or 0),
            "pause_reason": _get(c, "pause_reason", "") or "",
            "pace": _get(c, "pace", "moderate") or "moderate",
            "low_confidence": bool(_get(c, "low_confidence", False)),
        })
    return out, notes


def _segments_for_casting(attribution, chunks, notes):
    """Layer 2's segments if given (plus a stub for any chunk speaker it lacks),
    otherwise segments rebuilt from the chunks by grouping on segment_id."""
    if attribution is None:
        segs, order = {}, []
        for c in chunks:
            sid = c["segment_id"]
            if sid not in segs:
                segs[sid] = {"segment_id": sid, "speaker": c["speaker"],
                             "emotion": c["emotion"], "text": [], "low_confidence": False}
                order.append(sid)
            segs[sid]["text"].append(c["original_text"])
        seg_list = []
        for sid in order:
            s = dict(segs[sid]); s["text"] = " ".join(s["text"]); seg_list.append(s)
        return {"segments": seg_list}, set(order)

    seg_objs, registry, genders = normalize_attribution(attribution)
    seg_list = [{"segment_id": s.segment_id, "speaker": s.speaker, "emotion": s.emotion,
                 "text": s.text, "chunk_id": s.chunk_id,
                 "low_confidence": s.low_confidence} for s in seg_objs]
    known = {s["speaker"] for s in seg_list}
    next_id = max([s["segment_id"] for s in seg_list if isinstance(s["segment_id"], int)],
                  default=-1) + 1
    for c in chunks:
        if c["speaker"] not in known:
            known.add(c["speaker"])
            notes.append(f"speaker {c['speaker']!r} appears in the chunks but not in the "
                         f"attribution; cast as an extra speaker (are Layer 2 and Layer 3 "
                         f"from the same run?)")
            seg_list.append({"segment_id": next_id, "speaker": c["speaker"],
                             "emotion": c["emotion"], "text": c["original_text"]})
            next_id += 1
    return ({"segments": seg_list, "character_registry": registry,
             "character_genders": genders},
            {s.segment_id for s in seg_objs})


def cast_chunks(prosody, story_id: str, attribution=None,
                registry_path: Optional[str] = None, genders: Optional[dict] = None,
                options: Optional[CastingOptions] = None,
                pool: Optional[list] = None) -> ChunkCastingResult:
    """
    prosody:     Layer 3's ProsodyResult, its dict, or a list of chunk dicts.
    attribution: Layer 2's result (recommended). If None, voices are cast from the
                 chunks themselves (grouped back into segments by segment_id).
    Everything else is as for cast().
    """
    opts = options or CastingOptions()
    chunks, notes = _normalize_chunks(prosody)
    casting_input, known_segment_ids = _segments_for_casting(attribution, chunks, notes)

    seg_result = cast(casting_input, story_id, registry_path=registry_path,
                      genders=genders, options=opts, pool=pool)
    voices = seg_result.voices

    resolved = []
    for c in chunks:
        v = voices[c["speaker"]]
        desc = build_description(v, c["emotion"], c["pace"] if opts.use_pace else None)
        resolved.append(ResolvedChunk(
            index=c["index"], segment_id=c["segment_id"], sub_index=c["sub_index"],
            sub_count=c["sub_count"], speaker=c["speaker"], emotion=c["emotion"],
            text=c["tts_text"], original_text=c["original_text"],
            voice_id=v.voice_id, description=desc, seed=v.seed,
            pitch_semitones=v.pitch_semitones, speed_factor=v.speed_factor,
            cache_key=segment_cache_key(c["tts_text"], desc, v.seed, opts.model_id),
            pause_after_ms=c["pause_after_ms"], pause_reason=c["pause_reason"],
            pace=c["pace"], low_confidence=c["low_confidence"]))

    summary = dict(seg_result.diagnostic_summary)
    summary.pop("total_segments", None)
    summary.pop("low_confidence_segments", None)
    summary["warnings"] = list(summary.get("warnings", [])) + notes

    keys = Counter(r.cache_key for r in resolved)
    orphan = sorted({c["segment_id"] for c in chunks} - known_segment_ids,
                    key=str) if attribution is not None else []
    if orphan:
        summary["warnings"].append(
            f"{len(orphan)} chunk segment_id(s) are not in the attribution "
            f"(e.g. {orphan[:3]}): Layer 2 and Layer 3 may come from different runs")
    summary.update({
        "total_chunks": len(resolved),
        "unique_cache_keys": len(keys),
        # chunks whose text, voice, emotion (and pace) are identical to an earlier
        # chunk: they legitimately share one cached audio file
        "chunks_reusing_cached_audio": sum(n - 1 for n in keys.values()),
        "pace_in_description": bool(opts.use_pace),
        "chunks_with_non_moderate_pace_phrase": sum(
            1 for r in resolved if opts.use_pace and r.pace in ("slow", "fast")),
        "low_confidence_chunks": sum(1 for r in resolved if r.low_confidence),
        "chunk_segment_ids_not_in_attribution": len(orphan),
    })
    return ChunkCastingResult(chunks=resolved, voices=voices, diagnostic_summary=summary)
