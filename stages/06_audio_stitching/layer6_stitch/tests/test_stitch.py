import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from layer6_stitch import StitchConfig, StitchError, audio_io, cli, dsp, loudness, stitch
from layer6_stitch.tests.synth import entry, make_voice, write_manifest, write_wav

SR = 24000
HAVE_FFMPEG = audio_io.have_ffmpeg()
HAVE_LIBROSA = dsp.librosa is not None


def build_story(folder, levels=(-24.0, -16.0), pauses=(300, 500, 250, 800), pitch=0.0):
    """Two speakers, four chunks of 1.5 s voiced audio. Returns manifest path."""
    entries = []
    for i, pause in enumerate(pauses):
        speaker = ("narrator", "mita")[i % 2]
        y, _ = make_voice(SR, 1.5, f0=150 + 60 * (i % 2), rms_dbfs=levels[i % 2], seed=i)
        p = os.path.join(folder, f"c{i}.wav")
        write_wav(p, y, SR)
        entries.append(entry(i, speaker, f"c{i}.wav", pause=pause,
                             pitch=pitch if i % 2 else 0.0))
    return write_manifest(folder, entries)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def run_stitch(self, manifest, name="story.wav", cfg=None):
        return stitch(manifest, os.path.join(self.dir, name), cfg, keep_audio=True)


class TestLengthAndTimeline(Base):
    def test_total_length_is_trimmed_chunks_plus_all_pauses(self):
        res = self.run_stitch(build_story(self.dir))
        r = res.report
        expected_pauses = sum(round(p * SR / 1000) for p in (300, 500, 250, 800))
        self.assertEqual(r["pause_samples"], expected_pauses)
        self.assertEqual(len(res.audio), r["trimmed_speech_samples"] + expected_pauses)
        # each trimmed chunk = voiced audio + a 30 ms margin on both sides (+-1 frame)
        per_chunk = r["trimmed_speech_samples"] / 4
        want = 1.5 * SR + 2 * 0.030 * SR
        self.assertLess(abs(per_chunk - want), 2 * 0.005 * SR)

    def test_timeline_is_increasing_and_gap_free(self):
        res = self.run_stitch(build_story(self.dir))
        tl = res.timeline["chunks"]
        self.assertEqual(len(tl), 4)
        self.assertEqual(tl[0]["start_ms"], 0)
        for a, b in zip(tl, tl[1:]):
            self.assertLess(a["start_ms"], b["start_ms"])
            self.assertEqual(a["end_ms"], b["start_ms"])          # no gap, no overlap
        for c in tl:
            self.assertLessEqual(c["speech_end_ms"], c["end_ms"])
            self.assertGreater(c["speech_end_ms"], c["start_ms"])
        self.assertEqual(tl[-1]["end_ms"], res.timeline["total_ms"])
        self.assertEqual([c["speaker"] for c in tl], ["narrator", "mita", "narrator", "mita"])
        with open(res.timeline_path, encoding="utf-8") as f:       # file matches the object
            self.assertEqual(json.load(f), res.timeline)

    def test_pause_only_after_never_before(self):
        res = self.run_stitch(build_story(self.dir))
        first = res.timeline["chunks"][0]
        self.assertEqual(first["start_ms"], 0)
        # the first 5 ms of the file are already the first chunk's (faded-in) margin
        self.assertLess(float(np.max(np.abs(res.audio[: int(0.005 * SR)]))), 0.01)

    def test_trim_final_pause_option(self):
        m = build_story(self.dir)
        full = self.run_stitch(m, "a.wav").report["total_samples"]
        cut = self.run_stitch(m, "b.wav", StitchConfig(trim_final_pause=True)).report["total_samples"]
        self.assertEqual(full - cut, round(800 * SR / 1000))


class TestLoudnessAndPeaks(Base):
    def test_speakers_end_up_within_1db(self):
        res = self.run_stitch(build_story(self.dir, levels=(-24.0, -16.0)))
        meas = {}
        for c in res.timeline["chunks"]:
            a = int(c["start_ms"] * SR / 1000)
            b = int(c["speech_end_ms"] * SR / 1000)
            meas.setdefault(c["speaker"], []).append(loudness.measure(res.audio[a:b], SR))
        med = {s: float(np.median(v)) for s, v in meas.items()}
        self.assertLess(abs(med["narrator"] - med["mita"]), 1.0, med)
        match = {s: v["match_gain_db"] for s, v in res.report["speaker_loudness"].items()}
        self.assertGreater(match["narrator"], 0)       # quiet speaker boosted
        self.assertLess(match["mita"], 0)              # loud speaker lowered

    def test_very_quiet_parler_like_speakers_end_up_at_target_and_matched(self):
        """Three speakers near -40 dBFS (what real Parler clips measure): the book must be
        brought up to the target, with the speakers matched, under the DEFAULT config."""
        entries = []
        for i, (spk, lvl) in enumerate([("narrator", -40.0), ("mita", -38.0), ("baba", -43.0)] * 2):
            y, _ = make_voice(SR, 1.5, f0=120 + 40 * (i % 3), rms_dbfs=lvl, seed=i)
            write_wav(os.path.join(self.dir, f"q{i}.wav"), y, SR)
            entries.append(entry(i, spk, f"q{i}.wav", pause=300))
        cfg = StitchConfig()
        res = self.run_stitch(write_manifest(self.dir, entries), cfg=cfg)
        meas = {}
        for c in res.timeline["chunks"]:
            a, b = int(c["start_ms"] * SR / 1000), int(c["speech_end_ms"] * SR / 1000)
            meas.setdefault(c["speaker"], []).append(loudness.measure(res.audio[a:b], SR))
        med = {s: float(np.median(v)) for s, v in meas.items()}
        self.assertLess(max(med.values()) - min(med.values()), 1.0, med)       # matched
        overall = float(np.median([m for v in meas.values() for m in v]))
        self.assertLess(abs(overall - loudness.target_db(cfg)), 1.5, overall)  # at target
        self.assertGreater(res.report["global_gain"]["global_gain_db"], 10)    # was boosted
        self.assertFalse(res.report["limiter"]["applied"])
        for v in res.report["speaker_loudness"].values():
            self.assertLessEqual(abs(v["match_gain_db"]), 6.0)                 # stage (a) clamp

    def test_speaker_matching_is_clamped_to_6db(self):
        res = self.run_stitch(build_story(self.dir, levels=(-45.0, -16.0)))
        sl = res.report["speaker_loudness"]
        self.assertEqual(sl["narrator"]["match_gain_db"], 6.0)
        self.assertEqual(sl["mita"]["match_gain_db"], -6.0)
        self.assertTrue(sl["narrator"]["clamped"])
        self.assertTrue(any("clamped" in w for w in res.report["warnings"]))

    def test_global_gain_boost_is_capped(self):
        cfg = StitchConfig(global_gain_max_db=10.0, trim_threshold_dbfs=-90.0)
        res = self.run_stitch(build_story(self.dir, levels=(-50.0, -50.0)), cfg=cfg)
        self.assertTrue(res.report["global_gain"]["capped"])
        self.assertEqual(res.report["global_gain"]["global_gain_db"], 10.0)

    def test_wider_clamp_matches_even_far_apart_speakers(self):
        m = build_story(self.dir, levels=(-45.0, -16.0))
        res = self.run_stitch(m, cfg=StitchConfig(gain_clamp_db=30.0))
        self.assertFalse(any(v["clamped"] for v in res.report["speaker_loudness"].values()))

    def _six_chunk_story(self, with_click=False):
        """Six chunks of 1.5 s speech, optionally with a single click sample at 0.95."""
        entries = []
        for i in range(6):
            speaker = ("narrator", "mita", "baba")[i % 3]
            y, _ = make_voice(SR, 1.5, f0=120 + 30 * (i % 3), rms_dbfs=-24.0, seed=i)
            if with_click and i == 2:
                y = y.copy()
                y[int(0.5 * SR)] = 0.95
            p = os.path.join(self.dir, f"six_{i}_{with_click}.wav")
            write_wav(p, y, SR)
            entries.append(entry(i, speaker, f"six_{i}_{with_click}.wav", pause=300))
        return write_manifest(self.dir, entries)

    def test_single_sample_click_in_six_chunk_file_lowers_loudness_under_1db(self):
        clean_manifest = self._six_chunk_story(with_click=False)
        click_manifest = self._six_chunk_story(with_click=True)

        res_clean = self.run_stitch(clean_manifest, "clean.wav", StitchConfig(limiter="percentile"))
        loud_clean = loudness.measure(res_clean.audio, SR)

        res_click_percentile = self.run_stitch(click_manifest, "click_p.wav", StitchConfig(limiter="percentile"))
        loud_percentile = loudness.measure(res_click_percentile.audio, SR)

        # Single click lowers loudness by no more than ~1 dB (in fact < 0.1 dB)
        self.assertLess(abs(loud_clean - loud_percentile), 1.0)
        self.assertEqual(res_click_percentile.report["limiter"]["mode"], "percentile")
        self.assertGreater(res_click_percentile.report["limiter"]["outlier_samples"], 0)
        self.assertTrue(any("outlier" in w for w in res_click_percentile.report["warnings"]))

        # For comparison, with --limiter peak:
        res_click_peak = self.run_stitch(click_manifest, "click_peak.wav", StitchConfig(limiter="peak"))
        loud_peak = loudness.measure(res_click_peak.audio, SR)
        self.assertEqual(res_click_peak.report["limiter"]["mode"], "peak")
        self.assertGreater(loud_clean - loud_peak, 3.0)

    def test_normal_file_unchanged_between_limiter_modes(self):
        m = build_story(self.dir)
        res_percentile = self.run_stitch(m, "norm_perc.wav", StitchConfig(limiter="percentile"))
        res_peak = self.run_stitch(m, "norm_peak.wav", StitchConfig(limiter="peak"))

        loud_perc = loudness.measure(res_percentile.audio, SR)
        loud_pk = loudness.measure(res_peak.audio, SR)
        self.assertLess(abs(loud_perc - loud_pk), 0.1)

    def _spiky_story(self):
        """Quiet speech with one loud click: gain is boosted, the click would clip."""
        y, _ = make_voice(SR, 2.0, rms_dbfs=-30.0)
        y = y.copy()
        y[int(1.0 * SR)] = 0.9
        write_wav(os.path.join(self.dir, "s.wav"), y, SR)
        return write_manifest(self.dir, [entry(0, "narrator", "s.wav", pause=200)])

    def test_no_clipping_after_peak_limit(self):
        res = self.run_stitch(self._spiky_story())
        self.assertGreater(res.report["clipping_events"], 0)       # it WOULD have clipped
        self.assertTrue(res.report["limiter"]["applied"])
        ceiling = 10 ** (-1.0 / 20)
        self.assertLessEqual(float(np.max(np.abs(res.audio))), ceiling + 1e-6)

    def test_mp3_gets_one_db_more_headroom_than_wav(self):
        wav = self.run_stitch(self._spiky_story(), "h.wav").report["limiter"]
        self.assertEqual(wav["ceiling_dbfs"], -1.0)
        if HAVE_FFMPEG:
            mp3 = self.run_stitch(self._spiky_story(), "h.mp3").report["limiter"]
            self.assertEqual(mp3["ceiling_dbfs"], -2.0)

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
    def test_decoded_mp3_does_not_clip(self):
        res = self.run_stitch(self._spiky_story(), "story.mp3")
        out = res.report["output"]
        self.assertEqual(out["mp3_clipping_samples"], 0)
        self.assertLess(out["decoded_peak_dbfs"], -1.0)       # -2 dBFS ceiling + overshoot
        decoded, sr = audio_io.read_audio(res.out_path)
        self.assertEqual(sr, SR)
        self.assertLess(float(np.max(np.abs(decoded))), 1.0)
        # decode-back length agrees with the timeline (encoder delay compensated)
        self.assertLessEqual(abs(out["decoded_vs_timeline_ms"]), 30)


class TestEffects(Base):
    @unittest.skipUnless(HAVE_LIBROSA, "librosa not installed -- pitch test needs it")
    def test_pitch_shift_changes_duration_by_less_than_1_percent(self):
        a = self.run_stitch(build_story(self.dir, pitch=0.0), "a.wav").report
        b = self.run_stitch(build_story(self.dir, pitch=2.0), "b.wav").report
        self.assertEqual(b["effects_applied"]["pitch"], 2)
        self.assertLess(abs(b["trimmed_speech_samples"] - a["trimmed_speech_samples"])
                        / a["trimmed_speech_samples"], 0.01)

    def test_missing_librosa_skips_effects_and_warns(self):
        saved = dsp.librosa
        dsp.librosa = None
        try:
            res = self.run_stitch(build_story(self.dir, pitch=2.0))
        finally:
            dsp.librosa = saved
        self.assertEqual(res.report["effects_applied"], {"pitch": 0, "speed": 0})
        self.assertEqual(sum("librosa" in w for w in res.report["warnings"]), 1)  # once

    def test_zero_offsets_never_touch_audio(self):
        # pitch 0 / speed 1.0 must not call librosa at all (works even if it's broken)
        saved = dsp.librosa

        class Boom:
            def __getattr__(self, name):
                raise AssertionError("librosa must not be called for zero offsets")
        dsp.librosa = Boom()
        try:
            res = self.run_stitch(build_story(self.dir, pitch=0.0))
        finally:
            dsp.librosa = saved
        self.assertEqual(res.report["effects_applied"], {"pitch": 0, "speed": 0})


class TestRobustInput(Base):
    def _mixed_manifest(self):
        y, n = make_voice(SR, 1.2, seed=1)
        write_wav(os.path.join(self.dir, "ok.wav"), y, SR)
        y2, _ = make_voice(44100, 1.2, seed=2)
        write_wav(os.path.join(self.dir, "stereo44.wav"), y2, 44100, channels=2)
        y3, _ = make_voice(16000, 1.2, seed=3)
        write_wav(os.path.join(self.dir, "mono16.wav"), y3, 16000)
        with open(os.path.join(self.dir, "garbage.wav"), "wb") as f:
            f.write(b"this is not audio")
        return write_manifest(self.dir, [
            entry(0, "narrator", "ok.wav", 200),
            entry(1, "mita", "stereo44.wav", 200),
            entry(2, "narrator", "mono16.wav", 200),
            entry(3, "mita", "does_not_exist.wav", 700),
            entry(4, "narrator", None, 700),
            entry(5, "mita", "garbage.wav", 700),
        ])

    def test_missing_stereo_and_other_rates_are_handled(self):
        res = self.run_stitch(self._mixed_manifest())
        r = res.report
        self.assertEqual(r["chunks_stitched"], 3)
        reasons = {s["index"]: s["reason"] for s in r["chunks_skipped"]}
        self.assertEqual(sorted(reasons), [3, 4, 5])
        self.assertIn("not found", reasons[3])
        self.assertIn("null", reasons[4])
        self.assertIn("unreadable", reasons[5])
        # skipped chunks add neither audio nor their pause
        self.assertEqual(len(res.audio), r["trimmed_speech_samples"] + round(3 * 200 * SR / 1000))
        # stereo 44.1k and mono 16k chunks come out at the SAME length as the 24k one
        lens = [int((c["speech_end_ms"] - c["start_ms"]) * SR / 1000) for c in res.timeline["chunks"]]
        self.assertLess(max(lens) - min(lens), 0.02 * SR)

    def test_skips_are_flagged_loudly(self):
        m = self._mixed_manifest()
        res = self.run_stitch(m)
        self.assertFalse(res.report["complete"])
        self.assertEqual(res.report["chunks_skipped_count"], 3)
        self.assertFalse(res.timeline["complete"])
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            code = cli.main(["--manifest", m, "--out", os.path.join(self.dir, "c.wav")])
        self.assertEqual(code, cli.EXIT_SKIPPED)
        self.assertIn("3 of 6 CHUNKS WERE SKIPPED", err.getvalue())
        self.assertIn("chunk 3", err.getvalue())

    def test_complete_story_exits_zero_and_is_flagged_complete(self):
        m = build_story(self.dir)
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            code = cli.main(["--manifest", m, "--out", os.path.join(self.dir, "ok.wav")])
        self.assertEqual(code, 0)
        self.assertNotIn("SKIPPED", err.getvalue())
        with open(os.path.join(self.dir, "report.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["complete"])

    def test_strict_stops_with_error(self):
        with self.assertRaises(StitchError) as cm:
            self.run_stitch(self._mixed_manifest(), cfg=StitchConfig(strict=True))
        self.assertIn("--strict", str(cm.exception))
        self.assertIn("chunk 3", str(cm.exception))

    def test_all_chunks_skipped_is_an_error(self):
        m = write_manifest(self.dir, [entry(0, "narrator", None)])
        with self.assertRaises(StitchError):
            self.run_stitch(m)

    def test_silent_chunk_is_skipped(self):
        write_wav(os.path.join(self.dir, "sil.wav"), np.zeros(SR), SR)
        y, _ = make_voice(SR, 1.2)
        write_wav(os.path.join(self.dir, "ok.wav"), y, SR)
        m = write_manifest(self.dir, [entry(0, "narrator", "sil.wav"), entry(1, "narrator", "ok.wav")])
        res = self.run_stitch(m)
        self.assertEqual(res.report["chunks_stitched"], 1)
        self.assertIn("silent", res.report["chunks_skipped"][0]["reason"])

    def test_bad_manifest_values_warn_instead_of_crashing(self):
        y, _ = make_voice(SR, 1.2)
        write_wav(os.path.join(self.dir, "ok.wav"), y, SR)
        a, b = entry(5, "narrator", "ok.wav", pause=-50), entry(2, "narrator", "ok.wav")
        b["speed_factor"] = "fast"                       # not a number
        res = self.run_stitch(write_manifest(self.dir, [a, b]))
        w = " | ".join(res.report["warnings"])
        self.assertIn("does not increase", w)
        self.assertIn("negative pause_after_ms", w)
        self.assertIn("bad speed_factor", w)
        self.assertEqual(res.report["chunks_stitched"], 2)
        self.assertEqual(res.report["pause_samples"], round(300 * SR / 1000))   # -50 -> 0, default 300

    def test_manifest_object_form_with_extra_keys(self):
        y, _ = make_voice(SR, 1.2)
        write_wav(os.path.join(self.dir, "ok.wav"), y, SR)
        e = entry(0, "narrator", "ok.wav")
        e.update({"text": "বাইরে বৃষ্টি", "pace": "fast", "pace_factor": 1.5})   # pace is ignored
        path = os.path.join(self.dir, "m.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chunks": [e], "diagnostic_summary": {}}, f, ensure_ascii=False)
        res = self.run_stitch(path)
        self.assertEqual(res.report["chunks_stitched"], 1)
        self.assertEqual(res.report["effects_applied"], {"pitch": 0, "speed": 0})


class TestStreaming(Base):
    def test_no_audio_kept_by_default_and_no_work_files_left_behind(self):
        m = build_story(self.dir)
        res = stitch(m, os.path.join(self.dir, "s.wav"))
        self.assertIsNone(res.audio)
        self.assertEqual([n for n in os.listdir(self.dir) if n.startswith(".l6_")], [])

    def test_work_files_removed_even_when_everything_fails(self):
        m = write_manifest(self.dir, [entry(0, "narrator", None)])
        with self.assertRaises(StitchError):
            stitch(m, os.path.join(self.dir, "s.wav"))
        self.assertEqual([n for n in os.listdir(self.dir) if n.startswith(".l6_")], [])

    def test_small_blocks_give_the_same_audio_as_one_big_block(self):
        m = build_story(self.dir)
        a = stitch(m, os.path.join(self.dir, "a.wav"), StitchConfig(block_samples=1 << 20),
                   keep_audio=True)
        b = stitch(m, os.path.join(self.dir, "b.wav"), StitchConfig(block_samples=997),
                   keep_audio=True)
        self.assertTrue(np.array_equal(a.audio, b.audio))
        with open(a.out_path, "rb") as fa, open(b.out_path, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
    def test_mp3_is_identical_whatever_the_block_size(self):
        m = build_story(self.dir)
        os.makedirs(os.path.join(self.dir, "x")), os.makedirs(os.path.join(self.dir, "y"))
        stitch(m, os.path.join(self.dir, "x", "s.mp3"), StitchConfig(block_samples=1 << 20))
        stitch(m, os.path.join(self.dir, "y", "s.mp3"), StitchConfig(block_samples=1001))
        with open(os.path.join(self.dir, "x", "s.mp3"), "rb") as fa, \
                open(os.path.join(self.dir, "y", "s.mp3"), "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


class TestDeterminism(Base):
    def test_two_runs_give_identical_wav(self):
        m = build_story(self.dir)
        a = self.run_stitch(m, "a.wav")
        b = self.run_stitch(m, "b.wav")
        self.assertTrue(np.array_equal(a.audio, b.audio))
        with open(a.out_path, "rb") as fa, open(b.out_path, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
    def test_two_runs_give_byte_identical_mp3(self):
        m = build_story(self.dir)
        os.makedirs(os.path.join(self.dir, "r1")), os.makedirs(os.path.join(self.dir, "r2"))
        a = stitch(m, os.path.join(self.dir, "r1", "story.mp3"))
        b = stitch(m, os.path.join(self.dir, "r2", "story.mp3"))
        with open(a.out_path, "rb") as fa, open(b.out_path, "rb") as fb:
            da, db = fa.read(), fb.read()
        self.assertGreater(len(da), 1000)
        self.assertEqual(da, db)
        with open(a.timeline_path, "rb") as fa, open(b.timeline_path, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


class TestPrimitives(unittest.TestCase):
    def test_trim_keeps_margin_and_detects_silence(self):
        cfg = StitchConfig()
        y, n = make_voice(SR, 1.0, lead_ms=500, tail_ms=700)
        t = dsp.trim_silence(y, SR, cfg)
        want = n + 2 * dsp.ms_to_samples(cfg.trim_margin_ms, SR)
        self.assertLess(abs(len(t) - want), 2 * dsp.ms_to_samples(cfg.trim_frame_ms, SR))
        self.assertIsNone(dsp.trim_silence(np.zeros(SR, np.float32), SR, cfg))

    def test_fade_zeroes_the_edges_and_keeps_length(self):
        y = dsp.apply_fades(np.ones(SR // 2, np.float32), SR, 8.0)
        self.assertEqual(len(y), SR // 2)
        self.assertEqual(y[0], 0.0)
        self.assertLess(y[-1], 0.01)
        self.assertEqual(y[len(y) // 2], 1.0)

    def test_fade_on_tiny_clip_does_not_crash(self):
        self.assertEqual(len(dsp.apply_fades(np.ones(5, np.float32), SR, 8.0)), 5)

    def test_limiter_never_boosts(self):
        gain, info = dsp.limiter_gain(0.1, -1.0)
        self.assertEqual(gain, 1.0)
        self.assertFalse(info["applied"])
        gain, info = dsp.limiter_gain(2.0, -1.0)
        self.assertAlmostEqual(2.0 * gain, 10 ** (-1 / 20))
        self.assertTrue(info["applied"])
