"""
Tests for seed plumbing, cache_key caching (incl. temperature) and the casting runner.
Uses a stub adapter / fake model, so no model download is needed.
Run: python -m unittest tests.test_casting_runner -v
"""
import json
import os
import tempfile
import unittest

import numpy as np

from src.core.base_adapter import AudioResult
from src.core.casting_runner import run_casting
from src.core.engine import TTSEngine, effective_cache_name
from src.utils.audio_utils import AudioUtils


class StubAdapter:
    """Records every synthesize() call; returns a short silent WAV."""
    def __init__(self):
        self.calls = []

    def synthesize(self, text, **params):
        self.calls.append(params)
        wav = AudioUtils.numpy_to_wav_bytes(np.zeros(4410, dtype=np.float32), 44100)
        return AudioResult("stub", "stub", "local", "test", audio_bytes=wav,
                           sample_rate=44100, success=True)


class StubRegistry:
    def __init__(self, adapter):
        self.adapter = adapter

    def get_adapter(self, model_id):
        return self.adapter


class StubDB:
    def save_run(self, record):
        pass


def make_engine(tmp):
    adapter = StubAdapter()
    engine = TTSEngine(registry=StubRegistry(adapter), db=StubDB(),
                       cache_dir=os.path.join(tmp, "cache"))
    return engine, adapter


class TestCacheKey(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.engine, self.adapter = make_engine(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_saved_as_cache_key_wav_and_second_call_is_a_hit(self):
        r1 = self.engine.synthesize_single("m", "আমি", cache_key="abc123", seed=1)
        self.assertTrue(r1.audio_file_path.endswith("abc123.wav"))
        self.assertFalse(r1.metadata["cache_hit"])
        r2 = self.engine.synthesize_single("m", "আমি", cache_key="abc123", seed=1)
        self.assertTrue(r2.metadata["cache_hit"])
        self.assertEqual(len(self.adapter.calls), 1)   # model not called again
        self.assertEqual(r1.audio_bytes, r2.audio_bytes)

    def test_cache_key_is_not_forwarded_to_adapter(self):
        self.engine.synthesize_single("m", "আমি", cache_key="abc123", seed=7)
        self.assertNotIn("cache_key", self.adapter.calls[0])
        self.assertEqual(self.adapter.calls[0]["seed"], 7)

    def test_changed_temperature_is_a_miss_with_its_own_file(self):
        self.engine.synthesize_single("m", "আমি", cache_key="k", seed=1)                    # default
        r = self.engine.synthesize_single("m", "আমি", cache_key="k", seed=1, temperature=0.8)
        self.assertFalse(r.metadata["cache_hit"])
        self.assertEqual(len(self.adapter.calls), 2)
        self.assertTrue(r.audio_file_path.endswith("k_t0p8.wav"))
        # and 0.8 is cached afterwards, separately from 0.9
        self.assertTrue(self.engine.synthesize_single(
            "m", "আমি", cache_key="k", seed=1, temperature=0.8).metadata["cache_hit"])
        self.assertFalse(self.engine.synthesize_single(
            "m", "আমি", cache_key="k", seed=1, temperature=0.9).metadata["cache_hit"])

    def test_explicit_default_temperature_shares_the_plain_file(self):
        self.engine.synthesize_single("m", "আমি", cache_key="k", seed=1)
        r = self.engine.synthesize_single("m", "আমি", cache_key="k", seed=1, temperature=1.0)
        self.assertTrue(r.metadata["cache_hit"])

    def test_effective_cache_name(self):
        self.assertEqual(effective_cache_name("k"), "k")
        self.assertEqual(effective_cache_name("k", 1.0), "k")
        self.assertEqual(effective_cache_name("k", 0.8), "k_t0p8")
        self.assertEqual(effective_cache_name("a.b", 0.75), "a.b_t0p75")  # dots in key untouched

    def test_unsafe_cache_key_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.synthesize_single("m", "আমি", cache_key="../evil", seed=1)


class TestRunner(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.engine, self.adapter = make_engine(self.tmp)
        # NOTE: no 'voice' field -- the runner must not need one.
        self.segments = [
            {"text": "এক", "description": "desc A", "seed": 11, "cache_key": "k0"},
            {"text": "দুই", "description": "desc B", "seed": 22, "cache_key": "k1"},
            {"text": "তিন", "description": "desc A", "seed": 33, "cache_key": "k2"},
        ]
        self.path = os.path.join(self.tmp, "casting.json")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"segments": self.segments}, f, ensure_ascii=False)

    def tearDown(self):
        self._tmp.cleanup()

    def test_sequential_in_order_and_passes_description_seed(self):
        out = run_casting(self.engine, "m", self.path)
        self.assertEqual([r["cache_key"] for r in out], ["k0", "k1", "k2"])
        self.assertEqual([c["seed"] for c in self.adapter.calls], [11, 22, 33])  # call order = file order
        self.assertEqual([c["description"] for c in self.adapter.calls], ["desc A", "desc B", "desc A"])
        self.assertTrue(all(r["success"] for r in out))
        self.assertNotIn("temperature", self.adapter.calls[0])   # not forced when unset

    def test_layer4_fields_are_passed_through_for_layer6(self):
        segs = [
            {"text": "এক", "description": "d", "seed": 1, "cache_key": "p0",
             "speaker": "narrator", "pause_after_ms": 400,
             "pitch_semitones": -1.5, "speed_factor": 0.95, "future_field": "x"},
            {"text": "দুই", "description": "d", "seed": 2, "cache_key": "p1",
             "speaker": "rani", "pause_after_ms": 0,
             "pitch_semitones": 2.0, "speed_factor": 1.1},
        ]
        path = os.path.join(self.tmp, "meta.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"segments": segs}, f, ensure_ascii=False)
        for _ in range(2):   # fresh run, then all-cache-hit run: fields survive both
            out = run_casting(self.engine, "m", path)
            for seg, r in zip(segs, out):
                for k in ("speaker", "pause_after_ms", "pitch_semitones", "speed_factor"):
                    self.assertEqual(r[k], seg[k], k)
                self.assertEqual(r["text"], seg["text"])
            self.assertEqual(out[0]["future_field"], "x")
            self.assertTrue(out[0]["audio_path"].endswith("p0.wav"))
            self.assertEqual(out[1]["index"], 1)
        # pitch/speed/pause are not synthesis inputs: they must not reach the adapter
        for c in self.adapter.calls:
            for k in ("speaker", "pause_after_ms", "pitch_semitones", "speed_factor"):
                self.assertNotIn(k, c)

    def test_rerun_is_all_cache_hits(self):
        run_casting(self.engine, "m", self.path)
        self.adapter.calls.clear()
        out = run_casting(self.engine, "m", self.path)
        self.assertEqual(self.adapter.calls, [])
        self.assertTrue(all(r["cache_hit"] for r in out))

    def test_temperature_is_forwarded_and_regenerates(self):
        run_casting(self.engine, "m", self.path)
        self.adapter.calls.clear()
        out = run_casting(self.engine, "m", self.path, temperature=0.8)
        self.assertEqual(len(self.adapter.calls), 3)
        self.assertTrue(all(c["temperature"] == 0.8 for c in self.adapter.calls))
        self.assertFalse(any(r["cache_hit"] for r in out))

    def test_missing_field_raises(self):
        bad = os.path.join(self.tmp, "bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            json.dump([{"text": "x", "description": "d", "seed": 1}], f)  # no cache_key
        with self.assertRaises(KeyError):
            run_casting(self.engine, "m", bad)

    def test_accepts_bare_list(self):
        bare = os.path.join(self.tmp, "bare.json")
        with open(bare, "w", encoding="utf-8") as f:
            json.dump(self.segments, f, ensure_ascii=False)
        self.assertEqual(len(run_casting(self.engine, "m", bare)), 3)

    def test_partial_shuffled_list_preserves_index_and_sets_position(self):
        shuffled_segs = [
            {"index": 5, "text": "পাঁচ", "description": "desc A", "seed": 55, "cache_key": "k5"},
            {"index": 2, "text": "দুই", "description": "desc B", "seed": 22, "cache_key": "k2"},
            {"index": 8, "text": "আট", "description": "desc A", "seed": 88, "cache_key": "k8"},
        ]
        path = os.path.join(self.tmp, "shuffled.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(shuffled_segs, f, ensure_ascii=False)

        out = run_casting(self.engine, "m", path)
        self.assertEqual(len(out), 3)
        self.assertEqual([r["index"] for r in out], [5, 2, 8])
        self.assertEqual([r["position"] for r in out], [0, 1, 2])
        self.assertTrue(all(r["success"] for r in out))



if __name__ == "__main__":
    unittest.main()
