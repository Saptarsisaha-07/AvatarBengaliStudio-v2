"""
Layer 6 data contract: the manifest it reads and the results it writes.

The manifest is JSON only -- Layer 6 never imports another layer. It accepts
either a bare list of chunk dicts or an object with a "chunks" list (the shape
of Layer 3's ProsodyResult), in PLAYBACK ORDER. Unknown extra keys are ignored,
so the merged Layer 3+4+5 file can carry more than Layer 6 needs.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Optional


class StitchError(Exception):
    """Raised for fatal problems (bad manifest, --strict failure, nothing to stitch).
    `.report` carries whatever report was built so far, so the CLI can still write it."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report or {}


@dataclass
class ManifestChunk:
    index: int
    speaker: str
    audio_path: Optional[str] = None      # None / missing = synthesis failed
    pause_after_ms: int = 0               # silence appended AFTER this chunk only
    pitch_semitones: float = 0.0
    speed_factor: float = 1.0
    segment_id: Optional[int] = None
    sub_index: Optional[int] = None


@dataclass
class StitchResult:
    out_path: str
    timeline_path: str
    report_path: str
    report: dict
    timeline: dict
    audio: object = field(repr=False, default=None)   # final float32 mono array
    sample_rate: int = 0


def _num(value, default, name, warn, idx, cast):
    if value is None:
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        warn(f"chunk {idx}: bad {name}={value!r}, using {default}")
        return default


def load_manifest(path, warn):
    """Read the manifest JSON -> (list[ManifestChunk], manifest_dir). `warn(msg)` is a callable.
    Relative audio_path values are resolved against the manifest's folder."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise StitchError(f"cannot read manifest {path}: {e}")
    items = data.get("chunks") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise StitchError("manifest must be a list of chunks or an object with a 'chunks' list")

    chunks, last_index = [], None
    for pos, d in enumerate(items):
        if not isinstance(d, dict):
            raise StitchError(f"manifest entry {pos} is not an object")
        idx = _num(d.get("index"), pos, "index", warn, pos, int)
        if last_index is not None and idx <= last_index:
            warn(f"chunk {idx}: 'index' does not increase after {last_index}; "
                 "manifest order (not index) is used as playback order")
        last_index = idx
        pause = _num(d.get("pause_after_ms"), 0, "pause_after_ms", warn, idx, float)
        if pause < 0:
            warn(f"chunk {idx}: negative pause_after_ms={pause}, using 0")
            pause = 0
        chunks.append(ManifestChunk(
            index=idx,
            speaker=str(d.get("speaker") if d.get("speaker") is not None else "narrator"),
            audio_path=d.get("audio_path") or None,
            pause_after_ms=pause,
            pitch_semitones=_num(d.get("pitch_semitones"), 0.0, "pitch_semitones", warn, idx, float),
            speed_factor=_num(d.get("speed_factor"), 1.0, "speed_factor", warn, idx, float),
            segment_id=d.get("segment_id"),
            sub_index=d.get("sub_index"),
        ))
    return chunks, os.path.dirname(os.path.abspath(path))
