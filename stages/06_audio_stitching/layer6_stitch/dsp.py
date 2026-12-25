"""
Per-chunk signal processing: trim (step 2), pitch/speed offsets (step 3),
fades (step 5), and the whole-file peak limiter (final pass).
"""

import numpy as np

try:                                   # only needed for pitch/speed offsets
    import librosa
except Exception:
    librosa = None


def db_to_lin(db):
    return 10.0 ** (db / 20.0)


def lin_to_db(x):
    return 20.0 * np.log10(max(float(x), 1e-12))


def ms_to_samples(ms, sr):
    return int(round(ms * sr / 1000.0))


def trim_silence(y, sr, cfg):
    """Cut leading/trailing silence, keeping cfg.trim_margin_ms on each side.
    Returns None if the whole clip is silent."""
    n = len(y)
    if n == 0:
        return None
    frame = max(1, ms_to_samples(cfg.trim_frame_ms, sr))
    n_full, rem = divmod(n, frame)
    if n_full > 0:
        full_sq = np.square(y[: n_full * frame].reshape(n_full, frame), dtype=np.float64)
        mean_sq = full_sq.mean(axis=1)
        if rem:
            tail_sq = float(np.sum(np.square(y[n_full * frame :], dtype=np.float64))) / frame
            mean_sq = np.append(mean_sq, tail_sq)
    else:
        tail_sq = float(np.sum(np.square(y, dtype=np.float64))) / frame
        mean_sq = np.array([tail_sq], dtype=np.float64)
    rms = np.sqrt(mean_sq)
    active = np.flatnonzero(rms >= db_to_lin(cfg.trim_threshold_dbfs))
    if active.size == 0:
        return None
    margin = ms_to_samples(cfg.trim_margin_ms, sr)
    start = max(0, int(active[0]) * frame - margin)
    end = min(n, (int(active[-1]) + 1) * frame + margin)
    return y[start:end]


def apply_offsets(y, sr, pitch_semitones, speed_factor, cfg, warn, idx):
    """Apply Layer 4's per-character offsets. Returns (audio, list of effects applied).
    Skips (with ONE warning per kind per run) when librosa is missing."""
    applied = []
    do_pitch = abs(pitch_semitones) > cfg.effect_epsilon
    do_speed = speed_factor > 0 and abs(speed_factor - 1.0) > cfg.effect_epsilon
    if speed_factor <= 0:
        warn(f"chunk {idx}: speed_factor={speed_factor} is not positive; ignored")
    if not (do_pitch or do_speed):
        return y, applied
    if librosa is None:
        warn("librosa is not installed: pitch_semitones/speed_factor offsets were NOT applied",
             once_key="no-librosa")
        return y, applied
    try:
        if do_pitch:
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=float(pitch_semitones))
            applied.append("pitch")
        if do_speed:
            y = librosa.effects.time_stretch(y, rate=float(speed_factor))
            applied.append("speed")
    except Exception as e:                         # very short clips etc.
        warn(f"chunk {idx}: could not apply pitch/speed ({e}); left unchanged")
        return y, []
    return np.ascontiguousarray(y, dtype=np.float32), applied


def apply_fades(y, sr, fade_ms):
    """Half-cosine fade in and out (never longer than half the clip)."""
    n = len(y)
    k = min(ms_to_samples(fade_ms, sr), n // 2)
    if k <= 0:
        return y
    ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)).astype(np.float32)
    y = y.copy()
    y[:k] *= ramp
    y[n - k:] *= ramp[::-1]
    return y


def soft_limit(y, ceiling):
    """
    Smoothly limit samples above ceiling so that rare outliers don't clip,
    without requiring a global gain reduction.
    Samples with |y| <= 0.9 * ceiling are untouched (100% bit-exact).
    Samples with |y| > 0.9 * ceiling are smoothly compressed below ceiling using tanh.
    """
    c = float(ceiling)
    t = 0.9 * c
    abs_y = np.abs(y)
    mask = abs_y > t
    if not np.any(mask):
        return y
    out = y.copy()
    diff = abs_y[mask] - t
    out[mask] = np.sign(y[mask]) * (t + (c - t) * np.tanh(diff / (c - t)))
    return out


def limiter_gain(peak, ceiling_dbfs, mode="percentile", outlier_count=0):
    """Whole-file peak limit gain calculation.
    Returns (linear gain to multiply the whole file by, info dict)."""
    ceil = db_to_lin(ceiling_dbfs)
    gain = ceil / peak if peak > ceil else 1.0
    applied = (gain < 1.0) or (outlier_count > 0)
    info = {
        "mode": mode,
        "ceiling_dbfs": ceiling_dbfs,
        "peak_before_dbfs": round(lin_to_db(peak), 3),
        "applied": applied,
        "gain_db": round(lin_to_db(gain), 3) if gain < 1.0 else 0.0,
        "peak_after_dbfs": round(lin_to_db(min(peak * gain, ceil)), 3),
        "outlier_samples": outlier_count,
    }
    return gain, info
