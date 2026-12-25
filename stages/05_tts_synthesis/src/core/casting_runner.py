"""
Layer 5 driver: read Layer 4's casting.json and synthesize every segment, in order.

Assumed casting.json shape (adjust REQUIRED_FIELDS if Layer 4 differs):
{
  "segments": [
    {"text": "...", "description": "Warm storytelling tone", "seed": 1234, "cache_key": "a1b2c3",
     "speaker": "...", "pause_after_ms": 400, "pitch_semitones": 0.0, "speed_factor": 1.0},
    ...
  ]
}
(a bare top-level list of segments is also accepted)

Layer 5 uses text/description/seed/cache_key (plus previous_text/next_text when an
adapter declares supports_continuity=True). Every other field on a segment
(speaker, pause_after_ms, pitch_semitones, speed_factor, anything Layer 4 adds later)
is passed through untouched to the result so Layer 6 receives it. Layer 5 does not
apply pitch/speed/pause itself, and those fields are not part of the cache name.

Generation runs sequentially so adjacent segments preserve order and continuity.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from typing import Callable, List, Optional

from src.core.engine import TTSEngine

REQUIRED_FIELDS = ("text", "description", "seed", "cache_key")


def load_segments(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    segs = data["segments"] if isinstance(data, dict) else data
    for i, s in enumerate(segs):
        for field in REQUIRED_FIELDS:
            if field not in s:
                raise KeyError(f"segment {i} is missing '{field}'")
    return segs


def run_casting(engine: TTSEngine,
                model_id: str,
                casting_path: str,
                temperature: Optional[float] = None,
                voice: Optional[str] = None,
                session_id: str = "",
                progress: Optional[Callable[[int, int, dict], None]] = None,
                max_workers: int = 1) -> List[dict]:
    """
    Synthesize all segments in casting.json order. Each segment is seeded
    right before generate() and cached by its cache_key (plus a temperature suffix
    when temperature != default). Returns one result dict per segment, same order:
    all of the segment's original fields plus index, audio_path, success, error,
    cache_hit and duration.

    When `max_workers > 1` (recommended for cloud API adapters), chunks run
    concurrently in a bounded thread pool while preserving exact output order.
    """
    segments = load_segments(casting_path)
    total = len(segments)
    if total == 0:
        return []

    adapter = engine.registry.get_adapter(model_id) if hasattr(engine.registry, "get_adapter") else None
    supports_continuity = bool(getattr(adapter, "supports_continuity", False))
    is_api_adapter = getattr(getattr(adapter, "config", None), "type", None) == "api"

    def _build_params(idx: int, seg: dict) -> dict:
        params = {
            "description": seg["description"],
            "seed": seg["seed"],
            "cache_key": seg["cache_key"],
        }
        if temperature is not None:
            params["temperature"] = temperature
        if voice:
            params["voice"] = voice
        elif is_api_adapter and seg.get("voice_id"):
            params["voice"] = seg["voice_id"]
        if is_api_adapter and seg.get("emotion"):
            params["emotion"] = seg["emotion"]
        if supports_continuity:
            prev_text = seg.get("previous_text") or (segments[idx - 1]["text"] if idx > 0 else "")
            next_text = seg.get("next_text") or (segments[idx + 1]["text"] if idx + 1 < total else "")
            if prev_text:
                params["previous_text"] = prev_text
            if next_text:
                params["next_text"] = next_text
        return params

    def _run_one(idx: int) -> dict:
        seg = segments[idx]
        params = _build_params(idx, seg)
        res = engine.synthesize_single(
            model_id, seg["text"], session_id=session_id, save_to_db=True, **params)
        return {
            **seg,
            "index": seg.get("index", idx),
            "position": idx,
            "cache_key": seg["cache_key"],
            "audio_path": res.audio_file_path if res.success else None,
            "success": res.success,
            "error": res.error_message,
            "cache_hit": bool(res.metadata.get("cache_hit")),
            "duration": res.duration_seconds,
        }

    workers = max(1, min(int(max_workers or 1), total))
    if workers == 1:
        results: List[dict] = []
        for idx in range(total):
            item = _run_one(idx)
            results.append(item)
            if progress:
                progress(idx + 1, total, item)
        return results

    ordered: List[Optional[dict]] = [None] * total
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_idx = {executor.submit(_run_one, idx): idx for idx in range(total)}
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            item = fut.result()
            ordered[idx] = item
            completed += 1
            if progress:
                progress(completed, total, item)

    return [item for item in ordered if item is not None]
