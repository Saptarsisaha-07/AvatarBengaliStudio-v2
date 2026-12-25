"""
pipeline/tests/test_contracts.py
--------------------------------
Tests contract validation functions in pipeline/contracts.py.
"""

import json
import os
import tempfile
import pytest

from pipeline.contracts import (
    ContractError,
    validate_text,
    validate_attribution,
    validate_prosody,
    validate_casting,
    validate_manifest,
    validate_stitch_output,
)


def test_validate_text():
    # Valid
    validate_text("একদা এক বাঘ ছিল।")

    # Invalid: non-string
    with pytest.raises(ContractError, match="'text' must be a str"):
        validate_text(123)  # type: ignore

    # Invalid: empty string
    with pytest.raises(ContractError, match="'text' must not be empty"):
        validate_text("")

    # Invalid: whitespace only
    with pytest.raises(ContractError, match="'text' must not be empty"):
        validate_text("   \n\t  ")

    # Invalid: low Bengali ratio (ASCII / non-Bengali text)
    with pytest.raises(ContractError, match="Bengali script ratio"):
        validate_text("This is purely English text with no Bengali script.")


def test_validate_attribution():
    valid_attr = {
        "segments": [
            {
                "segment_id": 0,
                "speaker": "narrator",
                "emotion": "neutral",
                "text": "মিতা জানালার দিকে তাকিয়ে আস্তে বলল,",
                "chunk_id": 0,
                "low_confidence": False,
            },
            {
                "segment_id": 1,
                "speaker": "মিতা",
                "emotion": "sadness",
                "text": "বাবা, তুমি যাবে না?",
                "chunk_id": 0,
                "low_confidence": False,
            },
        ],
        "character_registry": ["মিতা"],
        "character_genders": {"মিতা": "female"},
        "diagnostic_summary": {"total_segments": 2},
    }

    # Valid dict
    validate_attribution(valid_attr)
    # Valid JSON string
    validate_attribution(json.dumps(valid_attr))

    # Invalid JSON string
    with pytest.raises(ContractError, match="not valid JSON"):
        validate_attribution("{invalid_json")

    # Missing top-level key
    bad = dict(valid_attr)
    del bad["segments"]
    with pytest.raises(ContractError, match="missing required top-level field 'segments'"):
        validate_attribution(bad)

    # Missing segment field
    bad_seg = dict(valid_attr)
    bad_seg["segments"] = [dict(valid_attr["segments"][0])]
    del bad_seg["segments"][0]["emotion"]
    with pytest.raises(ContractError, match="missing required field 'emotion'"):
        validate_attribution(bad_seg)

    # narrator in character_genders is strictly forbidden
    bad_narrator = dict(valid_attr)
    bad_narrator["character_genders"] = {"মিতা": "female", "narrator": "male"}
    with pytest.raises(ContractError, match="must never contain an entry for 'narrator'"):
        validate_attribution(bad_narrator)

    # Invalid gender value
    bad_gen = dict(valid_attr)
    bad_gen["character_genders"] = {"মিতা": "robot"}
    with pytest.raises(ContractError, match="invalid gender 'robot'"):
        validate_attribution(bad_gen)

    # Segment speaker missing from character_registry
    missing_reg = dict(valid_attr)
    missing_reg["character_registry"] = []
    with pytest.raises(ContractError, match="missing from 'character_registry'"):
        validate_attribution(missing_reg)

    # Character in registry missing from character_genders
    missing_gen = dict(valid_attr)
    missing_gen["character_genders"] = {}
    with pytest.raises(ContractError, match="missing from 'character_genders'"):
        validate_attribution(missing_gen)


def test_validate_prosody():
    valid_prosody = {
        "chunks": [
            {
                "index": 0,
                "segment_id": 0,
                "sub_index": 0,
                "sub_count": 1,
                "speaker": "narrator",
                "emotion": "neutral",
                "text": "মিতা জানালার দিকে তাকিয়ে আস্তে বলল,",
                "tts_text": "মিতা জানালার দিকে তাকিয়ে আস্তে বলল,",
                "pause_after_ms": 300,
                "pause_reason": "dialogue_intro",
                "pace": "moderate",
                "low_confidence": False,
            },
            {
                "index": 1,
                "segment_id": 1,
                "sub_index": 0,
                "sub_count": 1,
                "speaker": "মিতা",
                "emotion": "sadness",
                "text": "বাবা তুমি যাবে না",
                "tts_text": "বাবা তুমি যাবে না",
                "pause_after_ms": 500,
                "pause_reason": "sentence_boundary",
                "pace": "moderate",
                "low_confidence": False,
            },
        ],
        "diagnostic_summary": {"total_chunks": 2},
    }

    validate_prosody(valid_prosody)

    # Chunk index gap
    bad_idx = {
        "chunks": [
            dict(valid_prosody["chunks"][0]),
            dict(valid_prosody["chunks"][1], index=5),
        ],
        "diagnostic_summary": {},
    }
    with pytest.raises(ContractError, match="unexpected index"):
        validate_prosody(bad_idx)

    # Negative pause
    bad_pause = {
        "chunks": [
            dict(valid_prosody["chunks"][0], pause_after_ms=-100),
        ],
        "diagnostic_summary": {},
    }
    with pytest.raises(ContractError, match="must be non-negative int"):
        validate_prosody(bad_pause)

    # Letter preservation test with attribution data
    l2_attr = {
        "segments": [
            {"text": "মিতা জানালার দিকে তাকিয়ে আস্তে বলল,"},
            {"text": "বাবা তুমি যাবে না?"},
        ]
    }
    # Should pass because letters match
    validate_prosody(valid_prosody, attribution_data=l2_attr)

    # If Layer 3 altered words / letters:
    corrupt_prosody = {
        "chunks": [
            dict(valid_prosody["chunks"][0], text="সম্পূর্ণ ভিন্ন টেক্সট"),
        ],
        "diagnostic_summary": {},
    }
    with pytest.raises(ContractError, match="Letters from Layer 2 attribution text were not preserved"):
        validate_prosody(corrupt_prosody, attribution_data=l2_attr)


def test_validate_casting():
    casting = {
        "voices": {
            "narrator": {"voice_id": "v_narrator"},
            "মিতা": {"voice_id": "v_female_0"},
        },
        "chunks": [],
        "diagnostic_summary": {},
    }

    chunks = [
        {
            "index": 0,
            "segment_id": 0,
            "sub_index": 0,
            "sub_count": 2,
            "speaker": "narrator",
            "emotion": "neutral",
            "text": "মিতা বলল,",
            "original_text": "মিতা বলল,",
            "voice_id": "v_narrator",
            "description": "desc",
            "seed": 42,
            "cache_key": "k_0",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "pause_after_ms": 300,
        },
        {
            "index": 1,
            "segment_id": 0,
            "sub_index": 1,
            "sub_count": 2,
            "speaker": "narrator",
            "emotion": "neutral",
            "text": "খুব আস্তে করে।",
            "original_text": "খুব আস্তে করে।",
            "voice_id": "v_narrator",
            "description": "desc",
            "seed": 42,
            "cache_key": "k_1",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "pause_after_ms": 500,
        },
    ]

    validate_casting(casting, chunks)

    # Speaker not in voices
    unassigned_chunks = [dict(chunks[0], speaker="অচেনা")]
    with pytest.raises(ContractError, match="has no assigned voice"):
        validate_casting(casting, unassigned_chunks)

    # Sub-chunks of one segment sharing cache_key (must never happen!)
    duplicate_key_chunks = [
        chunks[0],
        dict(chunks[1], cache_key="k_0"),  # same cache key as chunk 0 of segment 0!
    ]
    with pytest.raises(ContractError, match="share identical cache_key"):
        validate_casting(casting, duplicate_key_chunks)


def test_validate_manifest():
    with tempfile.TemporaryDirectory() as td:
        wav_file = os.path.join(td, "c0.wav")
        with open(wav_file, "wb") as f:
            f.write(b"RIFFdummydata")

        manifest = [
            {
                "index": 0,
                "position": 0,
                "audio_path": wav_file,
                "cache_hit": False,
                "duration": 1.5,
                "success": True,
                "error": None,
            }
        ]

        validate_manifest(manifest)

        # Missing audio_path when success=True
        bad_manifest = [
            dict(manifest[0], audio_path=None)
        ]
        with pytest.raises(ContractError, match="marked success=True but has no audio_path"):
            validate_manifest(bad_manifest)

        # Non-existent audio_path file on disk when success=True
        missing_file_manifest = [
            dict(manifest[0], audio_path=os.path.join(td, "does_not_exist.wav"))
        ]
        with pytest.raises(ContractError, match="does not exist on disk"):
            validate_manifest(missing_file_manifest)

        # Success=False without error
        bad_error = [
            dict(manifest[0], success=False, error=None)
        ]
        with pytest.raises(ContractError, match="marked success=False but has no error"):
            validate_manifest(bad_error)


def test_validate_stitch_output():
    with tempfile.TemporaryDirectory() as td:
        # Empty dir -> fail
        with pytest.raises(ContractError, match="Stitch output audio file not found"):
            validate_stitch_output(td)

        # Add audio file
        wav_path = os.path.join(td, "06_story.wav")
        with open(wav_path, "wb") as f:
            f.write(b"RIFFdummydata")

        # Missing timeline -> fail
        with pytest.raises(ContractError, match="timeline.json' not found"):
            validate_stitch_output(td)

        # Add timeline
        with open(os.path.join(td, "timeline.json"), "w", encoding="utf-8") as f:
            json.dump({"sample_rate": 24000, "total_ms": 1000, "complete": True, "chunks": []}, f)

        # Missing report -> fail
        with pytest.raises(ContractError, match="report.json' not found"):
            validate_stitch_output(td)

        # Add report
        with open(os.path.join(td, "report.json"), "w", encoding="utf-8") as f:
            json.dump({"complete": True, "total_duration_ms": 1000, "limiter": {}, "chunks_skipped_count": 0}, f)

        # Now it passes!
        res = validate_stitch_output(td)
        assert res["audio_path"] == wav_path

