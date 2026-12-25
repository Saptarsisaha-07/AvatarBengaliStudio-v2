"""
pipeline/contracts.py
---------------------
Contract validators for each stage of the Bengali Audiobook TTS Pipeline.
Raises ContractError (subclass of ValueError) with the specific field name on violation.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Union


class ContractError(ValueError):
    """Raised when an intermediate artifact violates its file contract."""
    pass


_BENGALI_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
DEFAULT_MIN_BENGALI_RATIO = 0.4


def validate_text(text: str, min_bengali_ratio: float = DEFAULT_MIN_BENGALI_RATIO) -> None:
    """Validates 01_text.txt (non-empty and sufficient Bengali Unicode script ratio)."""
    if not isinstance(text, str):
        raise ContractError(f"'text' must be a str, got {type(text).__name__}")
    if not text.strip():
        raise ContractError("'text' must not be empty or whitespace-only")
    non_ws = [c for c in text if not c.isspace()]
    bn_count = len(_BENGALI_CHAR_RE.findall(text))
    ratio = bn_count / len(non_ws) if non_ws else 0.0
    if ratio < min_bengali_ratio:
        raise ContractError(
            f"'text' Bengali script ratio {ratio:.2f} is below minimum {min_bengali_ratio:.2f}"
        )


def validate_attribution(data: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validates 02_attribution.json:
    - segments[{segment_id, speaker, emotion, text, chunk_id, low_confidence}]
    - character_registry (list of names)
    - character_genders (dict: name -> male/female/unknown, never 'narrator')
    - diagnostic_summary (dict)
    """
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception as e:
            raise ContractError(f"02_attribution.json is not valid JSON: {e}")

    if not isinstance(data, dict):
        raise ContractError(f"02_attribution.json root must be a dict, got {type(data).__name__}")

    for key in ("segments", "character_registry", "character_genders", "diagnostic_summary"):
        if key not in data:
            raise ContractError(f"02_attribution.json missing required top-level field '{key}'")

    if not isinstance(data["segments"], list):
        raise ContractError("02_attribution.json field 'segments' must be a list")

    registry = data["character_registry"]
    if not isinstance(registry, list):
        raise ContractError("02_attribution.json field 'character_registry' must be a list")
    for idx, name in enumerate(registry):
        if not isinstance(name, str) or not name.strip():
            raise ContractError(f"character_registry[{idx}] must be a non-empty str")
        if name == "narrator":
            raise ContractError("02_attribution.json 'character_registry' must never contain 'narrator'")
    registry_set = set(registry)

    required_segment_keys = ("segment_id", "speaker", "emotion", "text", "chunk_id", "low_confidence")
    for idx, seg in enumerate(data["segments"]):
        if not isinstance(seg, dict):
            raise ContractError(f"segment at index {idx} must be a dict")
        for k in required_segment_keys:
            if k not in seg:
                raise ContractError(f"segment {idx} missing required field '{k}'")
        if not isinstance(seg["segment_id"], int):
            raise ContractError(f"segment {idx} field 'segment_id' must be int")
        if not isinstance(seg["speaker"], str) or not seg["speaker"].strip():
            raise ContractError(f"segment {idx} field 'speaker' must be non-empty str")
        if seg["speaker"] != "narrator" and seg["speaker"] not in registry_set:
            raise ContractError(
                f"segment {idx} speaker '{seg['speaker']}' is missing from 'character_registry'"
            )
        if not isinstance(seg["text"], str):
            raise ContractError(f"segment {idx} field 'text' must be str")

    # Character genders validation
    genders = data["character_genders"]
    if not isinstance(genders, dict):
        raise ContractError("02_attribution.json field 'character_genders' must be a dict")
    if "narrator" in genders:
        raise ContractError("02_attribution.json field 'character_genders' must never contain an entry for 'narrator'")

    for name in registry:
        if name not in genders:
            raise ContractError(
                f"character '{name}' from 'character_registry' is missing from 'character_genders'"
            )

    valid_genders = {"male", "female", "unknown"}
    for name, gen in genders.items():
        if gen not in valid_genders:
            raise ContractError(f"character '{name}' has invalid gender '{gen}', must be one of {valid_genders}")

    return data


def validate_prosody(data: Union[str, Dict[str, Any]], attribution_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Validates 03_prosody.json:
    - chunks[{index, segment_id, sub_index, sub_count, speaker, emotion, text, tts_text, pause_after_ms, pause_reason, pace, low_confidence}]
    - diagnostic_summary (dict)
    - order and index continuity
    - text content preservation from Layer 2
    """
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception as e:
            raise ContractError(f"03_prosody.json is not valid JSON: {e}")

    if not isinstance(data, dict):
        raise ContractError(f"03_prosody.json root must be a dict, got {type(data).__name__}")

    for key in ("chunks", "diagnostic_summary"):
        if key not in data:
            raise ContractError(f"03_prosody.json missing required top-level field '{key}'")

    chunks = data["chunks"]
    if not isinstance(chunks, list):
        raise ContractError("03_prosody.json field 'chunks' must be a list")

    required_chunk_keys = (
        "index", "segment_id", "sub_index", "sub_count", "speaker", "emotion",
        "text", "tts_text", "pause_after_ms", "pause_reason", "pace", "low_confidence",
    )

    for i, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ContractError(f"chunk at index {i} must be a dict")
        for k in required_chunk_keys:
            if k not in chunk:
                raise ContractError(f"chunk {i} missing required field '{k}'")
        if chunk["index"] != i:
            raise ContractError(f"chunk at position {i} has unexpected index {chunk['index']} (must be {i})")
        if not isinstance(chunk["pause_after_ms"], int) or chunk["pause_after_ms"] < 0:
            raise ContractError(f"chunk {i} field 'pause_after_ms' must be non-negative int")
        if not isinstance(chunk["tts_text"], str):
            raise ContractError(f"chunk {i} field 'tts_text' must be str")

    # If attribution data is provided, verify letter preservation
    if attribution_data and "segments" in attribution_data:
        l2_text = "".join(re.findall(r"[\u0980-\u09FF\w]", "".join(s["text"] for s in attribution_data["segments"])))
        l3_text = "".join(re.findall(r"[\u0980-\u09FF\w]", "".join(c["text"] for c in chunks)))
        if l2_text != l3_text:
            raise ContractError("Letters from Layer 2 attribution text were not preserved in Layer 3 chunks")

    return data


def validate_casting(
    casting_data: Union[str, Dict[str, Any]],
    chunks_data: Union[str, List[Dict[str, Any]]],
    prosody_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validates 04_casting.json and 04_casting_chunks.json:
    - casting_data has voices and diagnostic_summary
    - chunks_data has per chunk text (= tts_text), original_text, voice_id, description,
      seed, cache_key, pitch_semitones, speed_factor, pause_after_ms
    - sub-chunks of one segment never share a cache_key
    - every chunk speaker has a cast voice
    """
    if isinstance(casting_data, str):
        try:
            casting_data = json.loads(casting_data)
        except Exception as e:
            raise ContractError(f"04_casting.json is not valid JSON: {e}")

    if isinstance(chunks_data, str):
        try:
            chunks_data = json.loads(chunks_data)
        except Exception as e:
            raise ContractError(f"04_casting_chunks.json is not valid JSON: {e}")

    if not isinstance(casting_data, dict):
        raise ContractError("04_casting.json root must be a dict")
    if not isinstance(chunks_data, list):
        raise ContractError("04_casting_chunks.json root must be a list")

    for key in ("voices", "chunks", "diagnostic_summary"):
        if key not in casting_data:
            raise ContractError(f"04_casting.json missing required top-level field '{key}'")

    voices = casting_data["voices"]
    if not isinstance(voices, dict):
        raise ContractError("04_casting.json field 'voices' must be a dict")

    required_chunk_fields = (
        "index", "segment_id", "sub_index", "sub_count", "speaker", "emotion",
        "text", "original_text", "voice_id", "description", "seed", "cache_key",
        "pitch_semitones", "speed_factor", "pause_after_ms",
    )

    # Check chunks in chunks_data
    seen_segment_keys = {}
    for i, c in enumerate(chunks_data):
        if not isinstance(c, dict):
            raise ContractError(f"casting chunk {i} must be a dict")
        for k in required_chunk_fields:
            if k not in c:
                raise ContractError(f"casting chunk {i} missing required field '{k}'")

        spk = c["speaker"]
        if spk not in voices:
            raise ContractError(f"casting chunk {i} speaker '{spk}' has no assigned voice in voices registry")

        # Sub-chunks of one segment never share a cache_key
        sid = c["segment_id"]
        ckey = c["cache_key"]
        if sid in seen_segment_keys:
            if ckey in seen_segment_keys[sid]:
                raise ContractError(
                    f"Sub-chunks of segment {sid} share identical cache_key '{ckey}'; sub-chunks must resolve unique keys"
                )
            seen_segment_keys[sid].add(ckey)
        else:
            seen_segment_keys[sid] = {ckey}

    if prosody_data and "chunks" in prosody_data:
        if len(chunks_data) != len(prosody_data["chunks"]):
            raise ContractError(
                f"Casting chunk count ({len(chunks_data)}) does not match prosody chunk count ({len(prosody_data['chunks'])})"
            )

    return casting_data


def validate_manifest(data: Union[str, List[Dict[str, Any]]], casting_chunks: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """
    Validates 05_manifest.json:
    - list of chunk dicts
    - contains audio_path, cache_hit, duration, success, error, index, position
    - has audio_path for every successful chunk (or recorded error)
    """
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception as e:
            raise ContractError(f"05_manifest.json is not valid JSON: {e}")

    if not isinstance(data, list):
        raise ContractError("05_manifest.json root must be a list")

    required_manifest_fields = ("index", "position", "audio_path", "cache_hit", "duration", "success", "error")
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ContractError(f"manifest item {i} must be a dict")
        for k in required_manifest_fields:
            if k not in item:
                raise ContractError(f"manifest item {i} missing required field '{k}'")
        if item["success"]:
            audio_path = item.get("audio_path")
            if not audio_path or not isinstance(audio_path, str):
                raise ContractError(f"manifest item {i} marked success=True but has no audio_path")
            if not os.path.isfile(audio_path):
                raise ContractError(
                    f"manifest item {i} audio_path does not exist on disk: {audio_path!r}"
                )
        else:
            if not item.get("error"):
                raise ContractError(f"manifest item {i} marked success=False but has no error message")

    if casting_chunks:
        if len(data) != len(casting_chunks):
            raise ContractError(
                f"Manifest item count ({len(data)}) does not match casting chunk count ({len(casting_chunks)})"
            )

    return data


def validate_stitch_output(output_dir: str) -> Dict[str, str]:
    """
    Validates Layer 6 output artifacts in output_dir:
    - story.mp3 or story.wav exists
    - timeline.json exists and valid
    - report.json exists and valid
    """
    mp3_path = os.path.join(output_dir, "06_story.mp3")
    wav_path = os.path.join(output_dir, "06_story.wav")
    alt_mp3 = os.path.join(output_dir, "story.mp3")

    audio_path = None
    for p in (mp3_path, alt_mp3, wav_path):
        if os.path.isfile(p):
            audio_path = p
            break

    if not audio_path:
        raise ContractError(f"Stitch output audio file not found in {output_dir} (expected 06_story.mp3/wav)")

    timeline_path = os.path.join(output_dir, "timeline.json")
    if not os.path.isfile(timeline_path):
        raise ContractError(f"Stitch output 'timeline.json' not found in {output_dir}")

    with open(timeline_path, "r", encoding="utf-8") as f:
        try:
            tl = json.load(f)
        except Exception as e:
            raise ContractError(f"timeline.json invalid JSON: {e}")

    for k in ("sample_rate", "total_ms", "complete", "chunks"):
        if k not in tl:
            raise ContractError(f"timeline.json missing field '{k}'")

    report_path = os.path.join(output_dir, "report.json")
    if not os.path.isfile(report_path):
        raise ContractError(f"Stitch output 'report.json' not found in {output_dir}")

    with open(report_path, "r", encoding="utf-8") as f:
        try:
            rep = json.load(f)
        except Exception as e:
            raise ContractError(f"report.json invalid JSON: {e}")

    for k in ("complete", "total_duration_ms", "limiter", "chunks_skipped_count"):
        if k not in rep:
            raise ContractError(f"report.json missing field '{k}'")

    return {
        "audio_path": audio_path,
        "timeline_path": timeline_path,
        "report_path": report_path,
    }

