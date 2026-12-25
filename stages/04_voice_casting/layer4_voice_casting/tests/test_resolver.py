import json
import os
import tempfile
import unittest

from layer4_voice_casting import cast, CastingOptions
from layer4_voice_casting.emotion_styles import build_description, segment_cache_key
from layer4_voice_casting.profiles import RegistryStore
from layer4_voice_casting.schema import CastingResult

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "expected_attribution.json")


def seg(speaker, text="লাইন", emotion="neutral"):
    return {"speaker": speaker, "emotion": emotion, "text": text}


def talk(*names, rounds=2):
    """Characters speaking in turn, with narrator tags between."""
    out = []
    for _ in range(rounds):
        for n in names:
            out += [seg("narrator", "সে বলল,"), seg(n, f"{n} কথা")]
    return out


class TestNarrator(unittest.TestCase):
    def test_zero_characters_still_gets_narrator_voice(self):
        r = cast({"segments": [seg("narrator")], "character_registry": []}, "s")
        self.assertIn("narrator", r.voices)
        self.assertEqual(r.diagnostic_summary["voices_needed"], 1)
        self.assertTrue(r.segments[0].description.startswith("Aditi speaks"))

    def test_voices_needed_is_registry_plus_one(self):
        r = cast(talk("ক", "খ"), "s")
        self.assertEqual(r.diagnostic_summary["voices_needed"], 3)
        self.assertEqual(len(r.voices), 3)

    def test_no_character_shares_narrators_exact_voice(self):
        names = [f"চ{i}" for i in range(9)]
        r = cast(talk(*names, rounds=1), "s")
        nv = r.voices["narrator"]
        for n in names:
            v = r.voices[n]
            self.assertNotEqual((v.voice_id, v.variant), (nv.voice_id, nv.variant))


class TestClashAvoidance(unittest.TestCase):
    def test_cooccurring_characters_never_identical(self):
        names = [f"চ{i}" for i in range(7)]       # all talk together
        r = cast(talk(*names), "s", genders={n: "female" for n in names})
        self.assertEqual(r.diagnostic_summary["clash_pairs"], 0)
        keys = [(r.voices[n].voice_id, r.voices[n].variant) for n in names]
        self.assertEqual(len(set(keys)), len(keys))

    def test_non_overlapping_minor_characters_reuse_voices_under_cap(self):
        # three scenes, far apart, one pair talking in each
        segs = []
        for a, b in [("ক", "খ"), ("গ", "ঘ"), ("ঙ", "চ")]:
            segs += talk(a, b, rounds=3)
            segs += [seg("narrator", "অনেক পরে...")] * 12   # separate the scenes
        opts = CastingOptions(max_distinct_voices=4, cooccur_window=4)
        r = cast(segs, "s", options=opts)
        self.assertEqual(r.diagnostic_summary["clash_pairs"], 0)
        self.assertLessEqual(r.diagnostic_summary["distinct_voice_recipes"], 4)
        self.assertGreater(r.diagnostic_summary["reused_recipe_count"], 0)

    def test_budget_is_exceeded_rather_than_clashing(self):
        names = [f"চ{i}" for i in range(5)]
        r = cast(talk(*names), "s", options=CastingOptions(max_distinct_voices=3))
        self.assertEqual(r.diagnostic_summary["clash_pairs"], 0)
        self.assertTrue(any("budget" in w for w in r.diagnostic_summary["warnings"]))

    def test_tiny_pool_reports_unavoidable_clash(self):
        pool = [{"id": "a", "speaker": "A", "gender": "female"}]
        names = ["ক", "খ", "গ", "ঘ", "ঙ", "চ", "ছ"]    # 3 variants + narrator = 4 slots
        r = cast(talk(*names), "s", pool=pool,
                 genders={n: "female" for n in names},
                 options=CastingOptions(narrator_voice_id="a", max_distinct_voices=None))
        self.assertTrue(r.diagnostic_summary["warnings"])


class TestGender(unittest.TestCase):
    def test_declared_gender_respected(self):
        r = cast(talk("ক", "খ", "গ"), "s",
                 genders={"ক": "male", "খ": "female", "গ": "m"})
        self.assertEqual(r.voices["ক"].gender, "male")
        self.assertEqual(r.voices["খ"].gender, "female")
        self.assertEqual(r.voices["গ"].gender, "male")
        self.assertTrue(r.voices["ক"].gender_known)

    def test_layer2_embedded_genders_used_and_override_wins(self):
        attr = {"segments": talk("ক", "খ"), "character_registry": ["ক", "খ"],
                "character_genders": {"ক": "male", "খ": "male"}}
        r = cast(attr, "s", genders={"খ": "female"})
        self.assertEqual(r.voices["ক"].gender, "male")
        self.assertEqual(r.voices["খ"].gender, "female")

    def test_unknown_gender_is_balanced_and_flagged(self):
        r = cast(talk("ক", "খ", "গ", "ঘ"), "s")
        genders = [r.voices[n].gender for n in "কখগঘ"]
        self.assertEqual(sorted(genders), ["female", "female", "male", "male"])
        self.assertEqual(len(r.diagnostic_summary["unknown_gender_characters"]), 4)
        self.assertFalse(r.voices["ক"].gender_known)


class TestPersistence(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.reg = os.path.join(self.dir, "reg.json")

    def test_rerun_gives_identical_result(self):
        a = cast(talk("ক", "খ", "গ"), "s", registry_path=self.reg)
        b = cast(talk("ক", "খ", "গ"), "s", registry_path=self.reg)
        self.assertEqual(a.to_dict()["voices"], b.to_dict()["voices"])
        self.assertEqual([s.cache_key for s in a.segments],
                         [s.cache_key for s in b.segments])
        self.assertEqual(b.diagnostic_summary["newly_cast"], [])

    def test_existing_voices_never_change_when_story_grows(self):
        a = cast(talk("ক", "খ"), "s", registry_path=self.reg)
        b = cast(talk("ক", "খ", "গ", "ঘ", "ঙ"), "s", registry_path=self.reg)
        for n in ("narrator", "ক", "খ"):
            self.assertEqual((a.voices[n].voice_id, a.voices[n].variant, a.voices[n].seed),
                             (b.voices[n].voice_id, b.voices[n].variant, b.voices[n].seed))
        self.assertEqual(set(b.diagnostic_summary["newly_cast"]), {"গ", "ঘ", "ঙ"})

    def test_stories_are_independent(self):
        cast(talk("ক"), "one", registry_path=self.reg)
        r = cast(talk("ক"), "two", registry_path=self.reg)
        self.assertEqual(r.diagnostic_summary["newly_cast"], ["ক"])

    def test_corrupt_registry_is_not_overwritten(self):
        with open(self.reg, "w") as f:
            f.write("{not json")
        with self.assertRaises(ValueError):
            cast(talk("ক"), "s", registry_path=self.reg)
        with open(self.reg) as f:
            self.assertEqual(f.read(), "{not json")

    def test_changed_gender_recasts_saved_voice_and_persists(self):
        first = cast(talk("ক"), "s", registry_path=self.reg, genders={"ক": "male"})
        self.assertEqual(first.voices["ক"].gender, "male")

        recast = cast(talk("ক"), "s", registry_path=self.reg, genders={"ক": "female"})
        self.assertEqual(recast.voices["ক"].gender, "female")
        self.assertTrue(recast.voices["ক"].gender_known)
        self.assertIn("ক", recast.diagnostic_summary["recast_for_gender"])
        self.assertIn("ক", recast.diagnostic_summary["newly_cast"])
        self.assertNotIn("ক", recast.diagnostic_summary["kept_from_registry"])

        # Subsequent run without overriding gender keeps the newly recast female voice
        follow_up = cast(talk("ক"), "s", registry_path=self.reg)
        self.assertEqual(follow_up.voices["ক"].gender, "female")
        self.assertEqual(follow_up.voices["ক"].voice_id, recast.voices["ক"].voice_id)
        self.assertEqual(follow_up.diagnostic_summary["recast_for_gender"], [])


class TestDescriptionAndKeys(unittest.TestCase):
    def test_only_emotion_token_varies_between_a_characters_lines(self):
        r = cast([seg("ক", "ক১", "joy"), seg("ক", "ক২", "anger")], "s")
        d1, d2 = r.segments[0].description, r.segments[1].description
        self.assertIn("Happy", d1)
        self.assertIn("Anger", d2)
        self.assertEqual(d1.replace("Happy", "X"), d2.replace("Anger", "X"))

    def test_neutral_token_depends_on_narrator_vs_character(self):
        r = cast([seg("narrator"), seg("ক")], "s")
        self.assertIn("Narration emotion", r.segments[0].description)
        self.assertIn("Conversation emotion", r.segments[1].description)

    def test_unknown_emotion_falls_back_to_neutral(self):
        r = cast([seg("narrator", emotion="ecstatic")], "s")
        self.assertIn("Narration", r.segments[0].description)

    def test_seed_stable_and_per_character(self):
        a = cast(talk("ক", "খ"), "s")
        b = cast(talk("ক", "খ"), "s")
        self.assertEqual(a.voices["ক"].seed, b.voices["ক"].seed)
        self.assertNotEqual(a.voices["ক"].seed, a.voices["খ"].seed)
        self.assertNotEqual(cast(talk("ক"), "other").voices["ক"].seed, a.voices["ক"].seed)

    def test_cache_key_sensitivity(self):
        k = segment_cache_key("টেক্সট", "d", 1, "m")
        self.assertEqual(k, segment_cache_key("টেক্সট", "d", 1, "m"))
        for other in (("অন্য", "d", 1, "m"), ("টেক্সট", "e", 1, "m"),
                      ("টেক্সট", "d", 2, "m"), ("টেক্সট", "d", 1, "n")):
            self.assertNotEqual(k, segment_cache_key(*other))

    def test_pitch_offset_does_not_change_cache_key(self):
        # pitch/speed are applied after the cached raw audio
        r = cast(talk("ক", "খ", "গ", "ঘ", "ঙ"), "s")
        for s in r.segments:
            v = r.voices[s.speaker]
            self.assertEqual(s.cache_key,
                             segment_cache_key(s.text, s.description, v.seed, "indic_parler_bengali"))


class TestPassThrough(unittest.TestCase):
    def test_text_order_and_count_unchanged(self):
        segs = json.load(open(FIX, encoding="utf-8"))
        r = cast(segs, "s", genders={"মিতা": "female", "বাবা": "male", "রাহুল": "male"})
        self.assertEqual([s.text for s in r.segments], [s["text"] for s in segs])
        self.assertEqual([s.speaker for s in r.segments], [s["speaker"] for s in segs])
        self.assertEqual(r.diagnostic_summary["clash_pairs"], 0)

    def test_speaker_missing_from_registry_is_cast_with_warning(self):
        attr = {"segments": [seg("narrator"), seg("ভূত")], "character_registry": []}
        r = cast(attr, "s")
        self.assertIn("ভূত", r.voices)
        self.assertTrue(r.diagnostic_summary["warnings"])

    def test_dataclass_style_input(self):
        class S:  # duck-typed like Layer 2's AttributedSegment
            def __init__(self, i, sp, t):
                self.segment_id, self.speaker, self.emotion = i, sp, "neutral"
                self.text, self.chunk_id, self.low_confidence = t, 0, True
        class A:
            segments = [S(0, "narrator", "ক"), S(1, "রবি", "খ")]
            character_registry = ["রবি"]
        r = cast(A(), "s")
        self.assertEqual(r.diagnostic_summary["low_confidence_segments"], 2)

    def test_json_round_trip(self):
        r = cast(talk("ক", "খ"), "s")
        r2 = CastingResult.from_dict(json.loads(r.to_json()))
        self.assertEqual(r2.to_dict(), r.to_dict())

    def test_main_tier_prefers_heavy_speakers(self):
        segs = [seg("ক", "ক" * 500)] + [seg("খ", "খ" * 400), seg("গ", "গ" * 300),
                                          seg("ঘ", "ঘ" * 200), seg("ঙ", "ঙ" * 100),
                                          seg("চ", "চ")]
        r = cast(segs, "s")
        self.assertEqual(r.voices["ক"].tier, "main")
        self.assertEqual(r.voices["চ"].tier, "minor")
        self.assertLessEqual(len(r.diagnostic_summary["main_characters"]), 4)


if __name__ == "__main__":
    unittest.main()
