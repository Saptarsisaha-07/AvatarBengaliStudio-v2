"""
pipeline/tests/test_connection.py
---------------------------------
Connection and integration tests for the Bengali Audiobook TTS Pipeline.
Verifies stage-to-stage data contracts, gender flow, partial re-runs,
and full end-to-end execution using stubs (no model, no GPU, no Ollama).
"""

import json
import os
import shutil
import tempfile
from pathlib import Path
import pytest

from pipeline.run import run_pipeline
from pipeline.contracts import (
    validate_text,
    validate_attribution,
    validate_prosody,
    validate_casting,
    validate_manifest,
    validate_stitch_output,
)

_ROOT = Path(__file__).resolve().parent.parent.parent
_L3_FIXTURE = _ROOT / "stages" / "03_prosody" / "layer3_prosody" / "tests" / "fixtures" / "expected_attribution.json"


@pytest.fixture
def tmp_runs_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


def test_connection_l1_to_l2(tmp_runs_dir):
    """Test L1 -> L2: text in, attribution out."""
    run_id = "test_l1_l2"
    res = run_pipeline(
        text_content="বাইরে প্রচণ্ড বৃষ্টি। মিতা বলল, বাবা তুমি যাবে না?",
        from_stage=1,
        to_stage=2,
        run_id=run_id,
        runs_dir=tmp_runs_dir,
        stub_llm=True,
    )
    run_dir = Path(res["run_dir"])
    assert (run_dir / "01_text.txt").is_file()
    assert (run_dir / "02_attribution.json").is_file()

    with open(run_dir / "01_text.txt", "r", encoding="utf-8") as f:
        validate_text(f.read())

    with open(run_dir / "02_attribution.json", "r", encoding="utf-8") as f:
        attr = json.load(f)
        validate_attribution(attr)
        assert len(attr["segments"]) >= 1


def test_connection_l2_to_l3(tmp_runs_dir):
    """Test L2 -> L3: attribution in, prosody chunks out."""
    run_id = "test_l2_l3"
    run_dir = Path(tmp_runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Seed 01_text.txt and 02_attribution.json from bundled fixture
    with open(_L3_FIXTURE, "r", encoding="utf-8") as f:
        fixture_segs = json.load(f)

    story_text = "\n\n".join(s["text"] for s in fixture_segs)
    (run_dir / "01_text.txt").write_text(story_text, encoding="utf-8")

    attr_data = {
        "segments": [
            {
                "segment_id": i,
                "speaker": s["speaker"],
                "emotion": s["emotion"],
                "text": s["text"],
                "chunk_id": 0,
                "low_confidence": False,
            }
            for i, s in enumerate(fixture_segs)
        ],
        "character_registry": ["মিতা", "বাবা", "রাহুল"],
        "character_genders": {"মিতা": "female", "বাবা": "male", "রাহুল": "male"},
        "diagnostic_summary": {"total_segments": len(fixture_segs)},
    }
    with open(run_dir / "02_attribution.json", "w", encoding="utf-8") as f:
        json.dump(attr_data, f, ensure_ascii=False, indent=2)

    res = run_pipeline(
        from_stage=3,
        to_stage=3,
        run_id=run_id,
        runs_dir=tmp_runs_dir,
    )
    assert (run_dir / "03_prosody.json").is_file()
    with open(run_dir / "03_prosody.json", "r", encoding="utf-8") as f:
        prosody = json.load(f)
        validate_prosody(prosody, attribution_data=attr_data)
        assert len(prosody["chunks"]) > 0


def test_connection_l3_to_l4(tmp_runs_dir):
    """Test L3 -> L4: prosody in, casting json + chunks list out."""
    run_id = "test_l3_l4"
    run_dir = Path(tmp_runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Prepare L2 attribution and L3 prosody
    with open(_L3_FIXTURE, "r", encoding="utf-8") as f:
        fixture_segs = json.load(f)

    attr_data = {
        "segments": [
            {
                "segment_id": i,
                "speaker": s["speaker"],
                "emotion": s["emotion"],
                "text": s["text"],
                "chunk_id": 0,
                "low_confidence": False,
            }
            for i, s in enumerate(fixture_segs)
        ],
        "character_registry": ["মিতা", "বাবা", "রাহুল"],
        "character_genders": {"মিতা": "female", "বাবা": "male", "রাহুল": "male"},
        "diagnostic_summary": {"total_segments": len(fixture_segs)},
    }
    with open(run_dir / "02_attribution.json", "w", encoding="utf-8") as f:
        json.dump(attr_data, f, ensure_ascii=False, indent=2)

    prosody_chunks = [
        {
            "index": i,
            "segment_id": i,
            "sub_index": 0,
            "sub_count": 1,
            "speaker": s["speaker"],
            "emotion": s["emotion"],
            "text": s["text"],
            "tts_text": s["text"],
            "pause_after_ms": 300,
            "pause_reason": "dialogue_intro",
            "pace": "moderate",
            "low_confidence": False,
        }
        for i, s in enumerate(fixture_segs[:5])
    ]
    prosody_data = {
        "chunks": prosody_chunks,
        "diagnostic_summary": {"total_chunks": len(prosody_chunks)},
    }
    with open(run_dir / "03_prosody.json", "w", encoding="utf-8") as f:
        json.dump(prosody_data, f, ensure_ascii=False, indent=2)

    run_pipeline(
        from_stage=4,
        to_stage=4,
        run_id=run_id,
        runs_dir=tmp_runs_dir,
    )
    assert (run_dir / "04_casting.json").is_file()
    assert (run_dir / "04_casting_chunks.json").is_file()

    with open(run_dir / "04_casting.json", "r", encoding="utf-8") as fc, \
         open(run_dir / "04_casting_chunks.json", "r", encoding="utf-8") as fch:
        validate_casting(json.load(fc), json.load(fch), prosody_data)


def test_connection_l4_to_l5(tmp_runs_dir):
    """Test L4 -> L5: casting chunks in, stub synthesis producing manifest."""
    run_id = "test_l4_l5"
    run_dir = Path(tmp_runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    casting_chunks = [
        {
            "index": 0,
            "segment_id": 0,
            "sub_index": 0,
            "sub_count": 1,
            "speaker": "narrator",
            "emotion": "neutral",
            "text": "বাইরে তখন বৃষ্টি।",
            "original_text": "বাইরে তখন বৃষ্টি।",
            "voice_id": "v_narrator",
            "description": "calm narration",
            "seed": 42,
            "cache_key": "k0",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "pause_after_ms": 300,
        },
        {
            "index": 1,
            "segment_id": 1,
            "sub_index": 0,
            "sub_count": 1,
            "speaker": "মিতা",
            "emotion": "sadness",
            "text": "বাবা তুমি যাবে না?",
            "original_text": "বাবা তুমি যাবে না?",
            "voice_id": "v_female_0",
            "description": "sad female voice",
            "seed": 100,
            "cache_key": "k1",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "pause_after_ms": 500,
        }
    ]
    with open(run_dir / "04_casting_chunks.json", "w", encoding="utf-8") as f:
        json.dump(casting_chunks, f, ensure_ascii=False, indent=2)

    run_pipeline(
        from_stage=5,
        to_stage=5,
        run_id=run_id,
        runs_dir=tmp_runs_dir,
        stub_tts=True,
    )
    assert (run_dir / "05_manifest.json").is_file()
    with open(run_dir / "05_manifest.json", "r", encoding="utf-8") as fm:
        manifest = json.load(fm)
        validate_manifest(manifest, casting_chunks)
        assert len(manifest) == 2
        for item in manifest:
            assert item["success"] is True
            assert os.path.isfile(item["audio_path"])


def test_connection_l5_to_l6(tmp_runs_dir):
    """Test L5 -> L6: manifest in, stitched audio + timeline + report out."""
    run_id = "test_l5_l6"
    run_dir = Path(tmp_runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # First generate manifest with stub L5
    casting_chunks = [
        {
            "index": 0,
            "segment_id": 0,
            "sub_index": 0,
            "sub_count": 1,
            "speaker": "narrator",
            "emotion": "neutral",
            "text": "বাইরে তখন বৃষ্টি।",
            "original_text": "বাইরে তখন বৃষ্টি।",
            "voice_id": "v_narrator",
            "description": "calm narration",
            "seed": 42,
            "cache_key": "k0",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "pause_after_ms": 300,
        },
        {
            "index": 1,
            "segment_id": 1,
            "sub_index": 0,
            "sub_count": 1,
            "speaker": "মিতা",
            "emotion": "sadness",
            "text": "বাবা তুমি যাবে না?",
            "original_text": "বাবা তুমি যাবে না?",
            "voice_id": "v_female_0",
            "description": "sad female voice",
            "seed": 100,
            "cache_key": "k1",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "pause_after_ms": 500,
        }
    ]
    with open(run_dir / "04_casting_chunks.json", "w", encoding="utf-8") as f:
        json.dump(casting_chunks, f, ensure_ascii=False, indent=2)

    run_pipeline(from_stage=5, to_stage=6, run_id=run_id, runs_dir=tmp_runs_dir, stub_tts=True)

    stitch_artifacts = validate_stitch_output(str(run_dir))
    assert os.path.isfile(stitch_artifacts["audio_path"])
    with open(stitch_artifacts["report_path"], "r", encoding="utf-8") as f:
        report = json.load(f)
        assert report["complete"] is True


def test_full_chain_with_stubs(tmp_runs_dir):
    """Full end-to-end pipeline run (Stages 1 through 6) with stubs."""
    run_id = "test_full_chain"
    # Quoted dialogue on separate lines so the stub LLM finds real characters
    # (the old one-line text produced a narrator-only "story").
    text = ("বাইরে তখন প্রচণ্ড বৃষ্টি পড়ছিল।\n"
            "মিতা বলল, \u201cবাবা, তুমি আজ যাবে না?\u201d\n"
            "বাবা বললেন, \u201cনা মা, আজ যাব না।\u201d\n"
            "রাহুল হেসে বলল, \u201cতাহলে আমরা সবাই মিলে খেলব!\u201d\n")

    run_pipeline(
        text_content=text,
        from_stage=1,
        to_stage=6,
        run_id=run_id,
        runs_dir=tmp_runs_dir,
        stub_tts=True,
        stub_llm=True,
    )

    run_dir = Path(tmp_runs_dir) / run_id
    assert (run_dir / "01_text.txt").is_file()
    assert (run_dir / "02_attribution.json").is_file()
    assert (run_dir / "03_prosody.json").is_file()
    assert (run_dir / "04_casting.json").is_file()
    assert (run_dir / "04_casting_chunks.json").is_file()
    assert (run_dir / "05_manifest.json").is_file()

    stitch_artifacts = validate_stitch_output(str(run_dir))
    assert os.path.isfile(stitch_artifacts["audio_path"])

    with open(stitch_artifacts["report_path"], "r", encoding="utf-8") as f:
        report = json.load(f)
        assert report["complete"] is True
        # Check no severe limiter cuts or clipping
        assert report["chunks_skipped_count"] == 0

    with open(run_dir / "03_prosody.json", "r", encoding="utf-8") as fp, \
         open(run_dir / "05_manifest.json", "r", encoding="utf-8") as fm, \
         open(stitch_artifacts["timeline_path"], "r", encoding="utf-8") as ft:
        prosody = json.load(fp)
        manifest = json.load(fm)
        timeline = json.load(ft)

        # Chunk counts match end-to-end
        assert len(prosody["chunks"]) == len(manifest) == len(timeline["chunks"])

        # Several speakers really flowed through casting, synthesis and stitching
        speakers = {c["speaker"] for c in prosody["chunks"]}
        assert {"narrator", "মিতা", "বাবা", "রাহুল"} <= speakers
        assert len(report["speaker_gain_db"]) >= 4

        # Timeline is contiguous: start_ms strictly ascending
        last_end = 0
        for entry in timeline["chunks"]:
            assert entry["start_ms"] >= last_end
            last_end = entry["end_ms"]


def test_gender_flow(tmp_runs_dir):
    """Test that Layer 2 'unknown' gender is flagged in Layer 4 and overridden by genders.json."""
    run_id_no_override = "gender_flow_no_override"
    run_dir_1 = Path(tmp_runs_dir) / run_id_no_override
    run_dir_1.mkdir(parents=True, exist_ok=True)

    # Attribution with an unknown gender character 'অচেনা'
    attr_data = {
        "segments": [
            {"segment_id": 0, "speaker": "narrator", "emotion": "neutral", "text": "একজন অচেনা মানুষ এগিয়ে এলো।", "chunk_id": 0, "low_confidence": False},
            {"segment_id": 1, "speaker": "অচেনা", "emotion": "neutral", "text": "আপনি কেমন আছেন?", "chunk_id": 0, "low_confidence": False},
        ],
        "character_registry": ["অচেনা"],
        "character_genders": {"অচেনা": "unknown"},
        "diagnostic_summary": {"total_segments": 2},
    }
    with open(run_dir_1 / "02_attribution.json", "w", encoding="utf-8") as f:
        json.dump(attr_data, f, ensure_ascii=False, indent=2)

    prosody_data = {
        "chunks": [
            {
                "index": 0, "segment_id": 0, "sub_index": 0, "sub_count": 1,
                "speaker": "narrator", "emotion": "neutral", "text": "একজন অচেনা মানুষ এগিয়ে এলো।",
                "tts_text": "একজন অচেনা মানুষ এগিয়ে এলো।", "pause_after_ms": 300, "pause_reason": "dialogue_intro",
                "pace": "moderate", "low_confidence": False,
            },
            {
                "index": 1, "segment_id": 1, "sub_index": 0, "sub_count": 1,
                "speaker": "অচেনা", "emotion": "neutral", "text": "আপনি কেমন আছেন?",
                "tts_text": "আপনি কেমন আছেন?", "pause_after_ms": 400, "pause_reason": "sentence_boundary",
                "pace": "moderate", "low_confidence": False,
            }
        ],
        "diagnostic_summary": {"total_chunks": 2},
    }
    with open(run_dir_1 / "03_prosody.json", "w", encoding="utf-8") as f:
        json.dump(prosody_data, f, ensure_ascii=False, indent=2)

    # Run Layer 4 without override: unknown character must be flagged in diagnostics
    run_pipeline(from_stage=4, to_stage=4, run_id=run_id_no_override, runs_dir=tmp_runs_dir)
    with open(run_dir_1 / "04_casting.json", "r", encoding="utf-8") as fc:
        casting_1 = json.load(fc)
        assert "অচেনা" in casting_1["diagnostic_summary"].get("unknown_gender_characters", [])

    # Now create genders.json override
    override_file = Path(tmp_runs_dir) / "override_genders.json"
    with open(override_file, "w", encoding="utf-8") as f:
        json.dump({"অচেনা": "female"}, f)

    run_id_override = "gender_flow_override"
    run_dir_2 = Path(tmp_runs_dir) / run_id_override
    run_dir_2.mkdir(parents=True, exist_ok=True)
    shutil.copy(run_dir_1 / "02_attribution.json", run_dir_2 / "02_attribution.json")
    shutil.copy(run_dir_1 / "03_prosody.json", run_dir_2 / "03_prosody.json")

    # Run Layer 4 with genders.json override: 'অচেনা' must now be treated as female!
    run_pipeline(
        from_stage=4,
        to_stage=4,
        run_id=run_id_override,
        runs_dir=tmp_runs_dir,
        genders_file=str(override_file),
    )
    with open(run_dir_2 / "04_casting.json", "r", encoding="utf-8") as fc:
        casting_2 = json.load(fc)
        # Should not be in unknown_gender_characters anymore
        assert "অচেনা" not in casting_2["diagnostic_summary"].get("unknown_gender_characters", [])
        # Voice assigned must be female
        assert casting_2["voices"]["অচেনা"]["gender"] == "female"


def test_partial_reruns(tmp_runs_dir):
    """Test partial re-runs starting from stage 3 and stage 4."""
    base_run = "base_run"
    text = "বাইরে তখন প্রচণ্ড বৃষ্টি। স্টেশনের ঘরে বসে ছিল মিতা।"

    # Step 1: Run stages 1-2
    run_pipeline(
        text_content=text,
        from_stage=1,
        to_stage=2,
        run_id=base_run,
        runs_dir=tmp_runs_dir,
        stub_llm=True,
    )
    run_dir = Path(tmp_runs_dir) / base_run
    assert (run_dir / "02_attribution.json").is_file()

    # Step 2: Partial re-run from Stage 3 to 6
    run_pipeline(
        from_stage=3,
        to_stage=6,
        run_id=base_run,
        runs_dir=tmp_runs_dir,
        stub_tts=True,
    )
    assert (run_dir / "03_prosody.json").is_file()
    assert (run_dir / "04_casting.json").is_file()
    assert (run_dir / "05_manifest.json").is_file()
    validate_stitch_output(str(run_dir))

    # Step 3: Partial re-run from Stage 4 to 6 with use_pace enabled
    run_pipeline(
        from_stage=4,
        to_stage=6,
        run_id=base_run,
        runs_dir=tmp_runs_dir,
        stub_tts=True,
        use_pace=True,
    )
    validate_stitch_output(str(run_dir))



def test_stub_audio_never_lands_in_real_cache(tmp_runs_dir):
    """Stub tones are named by the real Layer 4 cache keys, so they must live in
    audio_cache/stub/ and never where a --real-tts run would look (audio_cache/real/)."""
    run_id = "cache_isolation"
    run_dir = Path(tmp_runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    chunk = {
        "index": 0, "segment_id": 0, "sub_index": 0, "sub_count": 1,
        "speaker": "narrator", "emotion": "neutral",
        "text": "বাইরে তখন বৃষ্টি।", "original_text": "বাইরে তখন বৃষ্টি।",
        "voice_id": "v_narrator", "description": "calm narration", "seed": 42,
        "cache_key": "isolationkey", "pitch_semitones": 0.0, "speed_factor": 1.0,
        "pause_after_ms": 300,
    }
    (run_dir / "04_casting_chunks.json").write_text(json.dumps([chunk], ensure_ascii=False), encoding="utf-8")

    run_pipeline(from_stage=5, to_stage=5, run_id=run_id, runs_dir=tmp_runs_dir, stub_tts=True)
    manifest = json.loads((run_dir / "05_manifest.json").read_text(encoding="utf-8"))
    stub_dir = (run_dir / "audio_cache" / "stub").resolve()
    assert all(Path(m["audio_path"]).resolve().parent == stub_dir for m in manifest)
    assert not (run_dir / "audio_cache" / "real").exists()
    assert not (run_dir / "audio_cache" / "isolationkey.wav").exists()


def test_llm_replay_reproduces_labelled_speakers(tmp_runs_dir):
    """--llm-replay feeds a hand-labelled attribution through the real Layer 2 code:
    the golden-file way to verify Layer 2 -> 6 without Ollama."""
    fixtures = _ROOT / "stages" / "02_attribution" / "layer2_attribution" / "tests" / "fixtures"
    story = (fixtures / "multi_character_story.txt").read_text(encoding="utf-8")
    labelled = json.loads((fixtures / "expected_attribution.json").read_text(encoding="utf-8"))

    run_id = "replay_run"
    run_pipeline(text_content=story, from_stage=1, to_stage=3, run_id=run_id,
                 runs_dir=tmp_runs_dir, llm_replay=str(fixtures / "expected_attribution.json"))
    attr = json.loads((Path(tmp_runs_dir) / run_id / "02_attribution.json").read_text(encoding="utf-8"))
    assert [s["speaker"] for s in attr["segments"]] == [s["speaker"] for s in labelled]
    assert set(attr["character_registry"]) == {"মিতা", "বাবা", "রাহুল"}


def test_shared_book_voice_registry_across_runs(tmp_runs_dir):
    """Two separate chapter runs with the same book_id share runs/voice_registry.json
    and reuse exact voice recipes and seeds for returning characters."""
    ch1_text = (
        "বাইরে তখন প্রচণ্ড বৃষ্টি পড়ছিল।\n"
        "মিতা বলল, \u201cবাবা, তুমি আজ যাবে না?\u201d\n"
    )
    ch2_text = (
        "পরদিন সকালে রোদ উঠল।\n"
        "মিতা হেসে বলল, \u201cবাবা, আজ আকাশটা খুব সুন্দর!\u201d\n"
    )
    book = "rainy_station_book"

    run_pipeline(
        text_content=ch1_text, from_stage=1, to_stage=4,
        run_id="chapter_01", book_id=book, runs_dir=tmp_runs_dir, stub_llm=True,
    )
    run_pipeline(
        text_content=ch2_text, from_stage=1, to_stage=4,
        run_id="chapter_02", book_id=book, runs_dir=tmp_runs_dir, stub_llm=True,
    )

    shared_reg = Path(tmp_runs_dir) / "voice_registry.json"
    assert shared_reg.is_file()
    reg_data = json.loads(shared_reg.read_text(encoding="utf-8"))
    assert book in reg_data["stories"]

    c1 = json.loads((Path(tmp_runs_dir) / "chapter_01" / "04_casting.json").read_text(encoding="utf-8"))
    c2 = json.loads((Path(tmp_runs_dir) / "chapter_02" / "04_casting.json").read_text(encoding="utf-8"))
    assert c2["voices"]["মিতা"]["voice_id"] == c1["voices"]["মিতা"]["voice_id"]
    assert c2["voices"]["মিতা"]["seed"] == c1["voices"]["মিতা"]["seed"]
    assert "মিতা" in c2["diagnostic_summary"]["kept_from_registry"]


def test_gender_recasting_updates_saved_voice(tmp_runs_dir):
    """Editing a character's gender in genders.json recasts their saved voice in
    the shared book registry rather than keeping the wrong-gender saved voice."""
    text = "অচেনা বলল, \u201cআপনি কেমন আছেন?\u201d\n"
    book = "recast_book"

    g1 = Path(tmp_runs_dir) / "g1.json"
    g1.write_text(json.dumps({"অচেনা": "male"}, ensure_ascii=False), encoding="utf-8")
    run_pipeline(
        text_content=text, from_stage=1, to_stage=4,
        run_id="run_male", book_id=book, runs_dir=tmp_runs_dir,
        genders_file=str(g1), stub_llm=True,
    )
    c_male = json.loads((Path(tmp_runs_dir) / "run_male" / "04_casting.json").read_text(encoding="utf-8"))
    assert c_male["voices"]["অচেনা"]["gender"] == "male"

    g2 = Path(tmp_runs_dir) / "g2.json"
    g2.write_text(json.dumps({"অচেনা": "female"}, ensure_ascii=False), encoding="utf-8")
    run_pipeline(
        text_content=text, from_stage=1, to_stage=4,
        run_id="run_female", book_id=book, runs_dir=tmp_runs_dir,
        genders_file=str(g2), stub_llm=True,
    )
    c_female = json.loads((Path(tmp_runs_dir) / "run_female" / "04_casting.json").read_text(encoding="utf-8"))
    assert c_female["voices"]["অচেনা"]["gender"] == "female"
    assert "অচেনা" in c_female["diagnostic_summary"]["recast_for_gender"]
