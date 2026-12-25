"""Synthetic test audio: harmonic 'voices' with silence around them. Standard library
(wave) + numpy only, so the tests do not depend on soundfile."""
import json
import os
import wave

import numpy as np


def make_voice(sr, dur_s, f0=180.0, rms_dbfs=-20.0, lead_ms=250, tail_ms=400, seed=0):
    """Return (samples float32, voiced_samples). The voiced part has exactly the
    requested RMS; the padding is near-silent noise at about -75 dBFS."""
    n = int(round(dur_s * sr))
    t = np.arange(n) / sr
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    y *= 0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t) ** 2        # slow syllable-like wobble
    y = y / np.sqrt(np.mean(y ** 2)) * 10 ** (rms_dbfs / 20)
    rng = np.random.default_rng(seed)

    def pad(ms):
        return (rng.standard_normal(int(round(ms * sr / 1000))) * 10 ** (-75 / 20)).astype(np.float32)

    return np.concatenate([pad(lead_ms), y.astype(np.float32), pad(tail_ms)]), n


def write_wav(path, y, sr, channels=1):
    y = np.asarray(y, dtype=np.float64)
    pcm = np.clip(y, -1, 1) * 32767.0
    if channels == 2:
        pcm = np.stack([pcm, pcm * 0.8], axis=1).reshape(-1)
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.round(pcm).astype("<i2").tobytes())


def write_manifest(folder, entries):
    path = os.path.join(folder, "manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    return path


def entry(i, speaker, audio_path, pause=300, pitch=0.0, speed=1.0):
    return {"index": i, "segment_id": i // 2, "sub_index": i % 2, "speaker": speaker,
            "audio_path": audio_path, "pause_after_ms": pause,
            "pitch_semitones": pitch, "speed_factor": speed}
