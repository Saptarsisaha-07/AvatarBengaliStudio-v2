import json
import os
import tempfile
import unittest
from collections import Counter

from layer4_voice_casting import CastingOptions, cast, cast_chunks
from layer4_voice_casting.emotion_styles import segment_cache_key
from layer4_voice_casting.schema import ChunkCastingResult

FX = os.path.join(os.path.dirname(__file__), "fixtures")


def _load(name):
    with open(os.path.join(FX, name), encoding="utf-8") as f:
        return json.load(f)


SEGS = _load("expected_attribution.json")
PRO = _load("prosody_chunks.json")             # real Layer 3 output for those segments
GEN = {"মিতা": "female", "বাবা": "male", "রাহুল": "male"}


def chunk(i, seg, sub, n, speaker, text, emotion="neutral", pace="moderate", pause=500):
    return {"index": i, "segment_id": seg, "sub_index": sub, "sub_count": n,
            "speaker": speaker, "emotion": emotion, "text": text, "tts_text": text,
            "pause_after_ms": pause, "pause_reason": "sentence_end", "pace": pace,
            "low_confidence": False}


class TestPerChunkKeys(unittest.TestCase):
    def setUp(self):
        self.r = cast_chunks(PRO, "s", attribution=SEGS, genders=GEN)

    def test_the_fixture_really_has_split_segments(self):
        by = Counter(c["segment_id"] for c in PRO["chunks"])
        self.assertTrue(any(n > 1 for n in by.values()))

    def test_every_distinct_chunk_has_its_own_key(self):
        # v1 problem: 23 of 40 chunks shared a key with another chunk
        distinct = {(c.text, c.description, c.seed) for c in self.r.chunks}
        self.assertEqual(self.r.diagnostic_summary["unique_cache_keys"], len(distinct))
        self.assertEqual(len(distinct), len(self.r.chunks))

    def test_sentences_of_one_segment_never_share_a_key(self):
        by = {}
        for c in self.r.chunks:
            by.setdefault(c.segment_id, []).append(c.cache_key)
        for keys in by.values():
            self.assertEqual(len(keys), len(set(keys)))

    def test_key_is_built_from_the_chunks_tts_text(self):
        for c in self.r.chunks:
            self.assertEqual(c.cache_key,
                             segment_cache_key(c.text, c.description, c.seed,
                                               "indic_parler_bengali"))

    def test_identical_chunks_share_one_key_on_purpose(self):
        chunks = [chunk(0, 0, 0, 1, "রবি", "না।"), chunk(1, 1, 0, 1, "narrator", "সে চুপ।"),
                  chunk(2, 2, 0, 1, "রবি", "না।")]
        r = cast_chunks(chunks, "s")
        self.assertEqual(r.chunks[0].cache_key, r.chunks[2].cache_key)
        self.assertEqual(r.diagnostic_summary["chunks_reusing_cached_audio"], 1)


class TestOutputContract(unittest.TestCase):
    def setUp(self):
        self.r = cast_chunks(PRO, "s", attribution=SEGS, genders=GEN)

    def test_text_is_what_layer5_synthesises(self):
        for c, p in zip(self.r.chunks, PRO["chunks"]):
            self.assertEqual(c.text, p["tts_text"])
            self.assertEqual(c.original_text, p["text"])

    def test_order_and_layer3_fields_passed_through(self):
        for c, p in zip(self.r.chunks, PRO["chunks"]):
            for f in ("index", "segment_id", "sub_index", "sub_count", "speaker",
                      "emotion", "pause_after_ms", "pause_reason", "pace"):
                self.assertEqual(getattr(c, f), p[f], f)

    def test_runner_list_has_what_layer5_requires(self):
        for item in self.r.to_runner_list():
            for f in ("text", "description", "seed", "cache_key"):
                self.assertIn(f, item)

    def test_runner_list_has_what_layer6_requires(self):
        for item in self.r.to_runner_list():
            for f in ("index", "segment_id", "sub_index", "speaker", "pause_after_ms",
                      "pitch_semitones", "speed_factor"):
                self.assertIn(f, item)

    def test_json_round_trip(self):
        r2 = ChunkCastingResult.from_dict(json.loads(self.r.to_json()))
        self.assertEqual(r2.to_dict(), self.r.to_dict())


class TestVoicesMatchSegmentCasting(unittest.TestCase):
    def test_same_voices_as_cast(self):
        a = cast(SEGS, "s", genders=GEN)
        b = cast_chunks(PRO, "s", attribution=SEGS, genders=GEN)
        self.assertEqual({k: v.__dict__ for k, v in a.voices.items()},
                         {k: v.__dict__ for k, v in b.voices.items()})

    def test_descriptions_match_segment_level_descriptions(self):
        seg_res = cast(SEGS, "s", genders=GEN)
        by_seg = {s.segment_id: s for s in seg_res.segments}
        for c in cast_chunks(PRO, "s", attribution=SEGS, genders=GEN).chunks:
            self.assertEqual(c.description, by_seg[c.segment_id].description)

    def test_default_description_is_byte_identical_to_v1(self):
        r = cast_chunks([chunk(0, 0, 0, 1, "ক", "ক কথা।", emotion="sadness")], "s",
                        genders={"ক": "female"})
        v = r.voices["ক"]
        self.assertEqual(
            r.chunks[0].description,
            f"{v.speaker} speaks in Bengali with Sad emotion, at a clear, moderate pace. "
            f"{v.descriptor}The recording is of very high quality with no background noise.")

    def test_registry_keeps_voices_across_runs(self):
        reg = os.path.join(tempfile.mkdtemp(), "reg.json")
        a = cast_chunks(PRO, "s", attribution=SEGS, genders=GEN, registry_path=reg)
        b = cast_chunks(PRO, "s", attribution=SEGS, genders=GEN, registry_path=reg)
        self.assertEqual([c.cache_key for c in a.chunks], [c.cache_key for c in b.chunks])
        self.assertEqual(b.diagnostic_summary["newly_cast"], [])

    def test_clash_rules_still_hold(self):
        names = [f"চ{i}" for i in range(6)]
        chunks, i = [], 0
        for _ in range(2):
            for n in names:
                chunks.append(chunk(i, i, 0, 1, "narrator", "সে বলল,")); i += 1
                chunks.append(chunk(i, i, 0, 1, n, f"{n} কথা।")); i += 1
        r = cast_chunks(chunks, "s", genders={n: "female" for n in names})
        self.assertEqual(r.diagnostic_summary["clash_pairs"], 0)


class TestPace(unittest.TestCase):
    CH = [chunk(0, 0, 0, 1, "narrator", "ধীরে।", pace="slow"),
          chunk(1, 1, 0, 1, "narrator", "স্বাভাবিক।", pace="moderate"),
          chunk(2, 2, 0, 1, "narrator", "তাড়াতাড়ি!", pace="fast")]

    def test_off_by_default_every_chunk_uses_the_moderate_phrase(self):
        r = cast_chunks(self.CH, "s")
        for c in r.chunks:
            self.assertIn("at a clear, moderate pace", c.description)
        self.assertEqual(r.chunks[0].pace, "slow")            # still reported

    def test_on_slow_and_fast_change_only_their_own_chunks(self):
        off = cast_chunks(self.CH, "s")
        on = cast_chunks(self.CH, "s", options=CastingOptions(use_pace=True))
        self.assertIn("slow, deliberate pace", on.chunks[0].description)
        self.assertIn("quick, lively pace", on.chunks[2].description)
        self.assertEqual(on.chunks[1].description, off.chunks[1].description)
        self.assertEqual(on.chunks[1].cache_key, off.chunks[1].cache_key)
        self.assertNotEqual(on.chunks[0].cache_key, off.chunks[0].cache_key)
        self.assertEqual(on.diagnostic_summary["chunks_with_non_moderate_pace_phrase"], 2)

    def test_unknown_pace_label_falls_back_to_moderate(self):
        ch = [chunk(0, 0, 0, 1, "narrator", "হুম।", pace="turbo")]
        r = cast_chunks(ch, "s", options=CastingOptions(use_pace=True))
        self.assertIn("at a clear, moderate pace", r.chunks[0].description)


class TestInputs(unittest.TestCase):
    def test_works_without_attribution(self):
        r = cast_chunks(PRO, "s", genders=GEN)
        self.assertEqual(len(r.chunks), len(PRO["chunks"]))
        self.assertEqual(set(r.voices), {"narrator", "মিতা", "বাবা", "রাহুল"})

    def test_accepts_dict_list_and_object(self):
        class P:
            chunks = [type("C", (), c)() for c in PRO["chunks"]]
        for form in (PRO, PRO["chunks"], P()):
            self.assertEqual(len(cast_chunks(form, "s").chunks), len(PRO["chunks"]))

    def test_speaker_missing_from_attribution_is_cast_with_warning(self):
        ch = PRO["chunks"] + [chunk(99, 99, 0, 1, "ভূত", "উহু।")]
        r = cast_chunks(ch, "s", attribution=SEGS)
        self.assertIn("ভূত", r.voices)
        self.assertTrue(any("ভূত" in w for w in r.diagnostic_summary["warnings"]))

    def test_mismatched_runs_are_flagged(self):
        other = [chunk(i, 500 + i, 0, 1, "narrator", "অন্য গল্প।") for i in range(3)]
        r = cast_chunks(other, "s", attribution=SEGS)
        self.assertEqual(r.diagnostic_summary["chunk_segment_ids_not_in_attribution"], 3)
        self.assertTrue(any("different runs" in w for w in r.diagnostic_summary["warnings"]))

    def test_missing_tts_text_falls_back_with_warning(self):
        ch = [{"index": 0, "segment_id": 0, "speaker": "narrator", "emotion": "neutral",
               "text": "শুধু টেক্সট।"}]
        r = cast_chunks(ch, "s")
        self.assertEqual(r.chunks[0].text, "শুধু টেক্সট।")
        self.assertTrue(any("no tts_text" in w for w in r.diagnostic_summary["warnings"]))

    def test_no_chunks_key_raises(self):
        with self.assertRaises(ValueError):
            cast_chunks({"segments": []}, "s")

    def test_empty_chunk_list_is_fine(self):
        r = cast_chunks([], "s")
        self.assertEqual(r.chunks, [])
        self.assertIn("narrator", r.voices)


if __name__ == "__main__":
    unittest.main()
