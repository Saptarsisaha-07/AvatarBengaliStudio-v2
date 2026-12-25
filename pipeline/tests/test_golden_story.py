"""
pipeline/tests/test_golden_story.py
-----------------------------------
End-to-end golden story test across Stages 1 through 6.
Uses a hand-checked story featuring:
  - 3 characters (মিতা, বাবা, রাহুল) + narrator
  - Mixed genders (female + male)
  - Bengali ellipsis (…)
  - English loanword in Latin script ("station")
"""

import json
import os
import tempfile
from pathlib import Path

from pipeline.run import run_pipeline
from pipeline.contracts import validate_stitch_output

_GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "golden_story"


def test_golden_story_all_stages():
    with tempfile.TemporaryDirectory() as tmp_dir:
        run_id = "golden_run"
        book_id = "golden_story"
        run_pipeline(
            input_source=str(_GOLDEN_DIR / "story.txt"),
            from_stage=1,
            to_stage=6,
            run_id=run_id,
            book_id=book_id,
            runs_dir=tmp_dir,
            genders_file=str(_GOLDEN_DIR / "genders.json"),
            llm_replay=str(_GOLDEN_DIR / "expected_stage2_attribution.json"),
            stub_tts=True,
        )

        run_dir = Path(tmp_dir) / run_id

        # Stage 1: Exact extracted text
        actual_text = (run_dir / "01_text.txt").read_text(encoding="utf-8").strip()
        expected_text = (_GOLDEN_DIR / "expected_stage1_text.txt").read_text(encoding="utf-8").strip()
        assert actual_text == expected_text

        # Stage 2: Exact attribution, characters, emotions, genders
        actual_attr = json.loads((run_dir / "02_attribution.json").read_text(encoding="utf-8"))
        expected_attr = json.loads((_GOLDEN_DIR / "expected_stage2_attribution.json").read_text(encoding="utf-8"))
        assert len(actual_attr["segments"]) == len(expected_attr["segments"])
        for act, exp in zip(actual_attr["segments"], expected_attr["segments"]):
            assert act["speaker"] == exp["speaker"]
            assert act["emotion"] == exp["emotion"]
            assert act["text"] == exp["text"]
        assert actual_attr["character_registry"] == expected_attr["character_registry"]
        assert actual_attr["character_genders"] == expected_attr["character_genders"]

        # Stage 3: Exact prosody chunks, pauses, pace, ellipsis & Latin review flags
        actual_prosody = json.loads((run_dir / "03_prosody.json").read_text(encoding="utf-8"))
        expected_prosody = json.loads((_GOLDEN_DIR / "expected_stage3_prosody.json").read_text(encoding="utf-8"))
        assert len(actual_prosody["chunks"]) == len(expected_prosody["chunks"])
        for act, exp in zip(actual_prosody["chunks"], expected_prosody["chunks"]):
            for field in ("index", "segment_id", "sub_index", "sub_count",
                          "speaker", "emotion", "text", "tts_text",
                          "pause_after_ms", "pause_reason", "pace"):
                assert act[field] == exp[field], f"Chunk {exp['index']} mismatch on '{field}'"

        p_diag = actual_prosody["diagnostic_summary"]
        exp_p_diag = expected_prosody["diagnostic_summary"]
        assert p_diag["total_chunks"] == exp_p_diag["total_chunks"]
        assert p_diag["total_pause_ms"] == exp_p_diag["total_pause_ms"]
        assert p_diag["pause_reason_counts"] == exp_p_diag["pause_reason_counts"]
        assert p_diag["review"]["ellipsis_chunks"] == exp_p_diag["review"]["ellipsis_chunks"]
        assert p_diag["review"]["latin_script_chunks"] == exp_p_diag["review"]["latin_script_chunks"]

        # Stage 4: Exact voice casting, seeds, zero clashes, unique cache keys
        actual_casting = json.loads((run_dir / "04_casting.json").read_text(encoding="utf-8"))
        expected_casting = json.loads((_GOLDEN_DIR / "expected_stage4_casting.json").read_text(encoding="utf-8"))
        for spk, exp_v in expected_casting["voices"].items():
            act_v = actual_casting["voices"][spk]
            for field in ("voice_id", "speaker", "gender", "gender_known", "seed"):
                assert act_v[field] == exp_v[field], f"Voice '{spk}' mismatch on '{field}'"
        for k, v in expected_casting["diagnostic_summary"].items():
            assert actual_casting["diagnostic_summary"][k] == v

        # Stage 5: Exact manifest sequence and generated stub WAV files on disk
        actual_manifest = json.loads((run_dir / "05_manifest.json").read_text(encoding="utf-8"))
        expected_manifest = json.loads((_GOLDEN_DIR / "expected_stage5_manifest.json").read_text(encoding="utf-8"))
        assert len(actual_manifest) == expected_manifest["count"]
        for act, exp in zip(actual_manifest, expected_manifest["items"]):
            assert act["index"] == exp["index"]
            assert act["position"] == exp["position"]
            assert act["speaker"] == exp["speaker"]
            assert act["success"] is exp["success"]
            assert os.path.isfile(act["audio_path"])

        # Stage 6: Stitched audio, contiguous timeline, and mastering report
        stitch_out = validate_stitch_output(str(run_dir))
        assert os.path.isfile(stitch_out["audio_path"])

        actual_timeline = json.loads(Path(stitch_out["timeline_path"]).read_text(encoding="utf-8"))
        actual_report = json.loads(Path(stitch_out["report_path"]).read_text(encoding="utf-8"))
        expected_s6 = json.loads((_GOLDEN_DIR / "expected_stage6_summary.json").read_text(encoding="utf-8"))

        assert actual_timeline["sample_rate"] == expected_s6["timeline"]["sample_rate"]
        assert actual_timeline["complete"] is expected_s6["timeline"]["complete"]
        assert [c["speaker"] for c in actual_timeline["chunks"]] == expected_s6["timeline"]["speakers_in_order"]

        cursor = 0
        for entry in actual_timeline["chunks"]:
            assert entry["start_ms"] == cursor
            assert entry["speech_end_ms"] > entry["start_ms"]
            assert entry["end_ms"] >= entry["speech_end_ms"]
            cursor = entry["end_ms"]
        assert actual_timeline["total_ms"] == cursor

        assert actual_report["complete"] is expected_s6["report"]["complete"]
        assert actual_report["chunks_skipped_count"] == expected_s6["report"]["chunks_skipped_count"]
        assert actual_report["chunks_in_manifest"] == expected_s6["report"]["chunks_in_manifest"]
        assert actual_report["chunks_stitched"] == expected_s6["report"]["chunks_stitched"]
        assert set(actual_report["speaker_gain_db"].keys()) == set(expected_s6["report"]["speakers"])


def test_golden_story_stub_llm_attributes_all_characters():
    with tempfile.TemporaryDirectory() as tmp_dir:
        run_id = "golden_stub_run"
        run_pipeline(
            input_source=str(_GOLDEN_DIR / "story.txt"),
            from_stage=1,
            to_stage=6,
            run_id=run_id,
            book_id="golden_stub_book",
            runs_dir=tmp_dir,
            genders_file=str(_GOLDEN_DIR / "genders.json"),
            stub_llm=True,
            stub_tts=True,
        )
        run_dir = Path(tmp_dir) / run_id
        attr = json.loads((run_dir / "02_attribution.json").read_text(encoding="utf-8"))
        assert set(attr["character_registry"]) == {"মিতা", "বাবা", "রাহুল"}
        stitch_out = validate_stitch_output(str(run_dir))
        assert os.path.isfile(stitch_out["audio_path"])
