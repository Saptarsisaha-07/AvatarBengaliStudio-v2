"""Tests for scripts/run_casting_cli.py --stub: cache isolation and determinism."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

_LAYER5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPT = os.path.join(_LAYER5, "scripts", "run_casting_cli.py")

_CHUNK = {
    "index": 0, "segment_id": 0, "sub_index": 0, "sub_count": 1,
    "speaker": "narrator", "emotion": "neutral",
    "text": "বাইরে তখন বৃষ্টি।", "original_text": "বাইরে তখন বৃষ্টি।",
    "voice_id": "v_narrator", "description": "calm narration", "seed": 1234,
    "cache_key": "stubtestkey0", "pitch_semitones": 0.0, "speed_factor": 1.0,
    "pause_after_ms": 300,
}


def _run(args):
    return subprocess.run([sys.executable, _SCRIPT] + args, cwd=_LAYER5,
                          capture_output=True, text=True, encoding="utf-8")


class TestRunCastingCliStub(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.casting = os.path.join(self.td, "casting.json")
        with open(self.casting, "w", encoding="utf-8") as f:
            json.dump([_CHUNK], f, ensure_ascii=False)

    def tearDown(self):
        self._td.cleanup()

    def test_stub_refuses_the_real_audio_cache(self):
        real = os.path.join(_LAYER5, "data", "audio_cache")
        proc = _run(["--casting", self.casting, "--out", os.path.join(self.td, "m.json"),
                     "--stub", "--cache-dir", real])
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertFalse(os.path.exists(os.path.join(real, "stubtestkey0.wav")))

    def test_stub_tone_is_identical_across_processes(self):
        outs = []
        for i in range(2):
            cache = os.path.join(self.td, f"cache{i}")
            proc = _run(["--casting", self.casting, "--out", os.path.join(self.td, f"m{i}.json"),
                         "--stub", "--cache-dir", cache])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(os.path.join(cache, "stubtestkey0.wav"), "rb") as f:
                outs.append(f.read())
        # hash() is salted per process; crc32 is not.
        self.assertEqual(outs[0], outs[1])


if __name__ == "__main__":
    unittest.main()
