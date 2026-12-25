"""
Loudness (step 4), in two stages so a quiet source never leaves the book quiet:

  (a) MATCH: each speaker's level = median loudness of that speaker's chunks that are at
      least cfg.min_measure_ms long (short clips measure unreliably). Speakers are pulled
      toward the median of those levels, each gain clamped to +/- cfg.gain_clamp_db.
  (b) GLOBAL: after matching, ONE gain moves the whole book's median chunk level to the
      target (capped at cfg.global_gain_max_db when boosting). The peak limiter in the
      final pass is the ceiling for this gain.

Uses pyloudnorm (integrated LUFS) when installed, otherwise RMS dBFS. Works on measured
numbers only, so it never needs the audio in memory.
"""

import threading

import numpy as np

try:
    import pyloudnorm as pyln
except Exception:
    pyln = None

_THREAD_METERS = threading.local()


def _get_meter(sr):
    meters = getattr(_THREAD_METERS, "by_sr", None)
    if meters is None:
        meters = {}
        _THREAD_METERS.by_sr = meters
    meter = meters.get(sr)
    if meter is None:
        meter = pyln.Meter(sr)
        meters[sr] = meter
    return meter


def method():
    return "lufs" if pyln is not None else "rms_dbfs"


def target_db(cfg):
    return cfg.target_lufs if pyln is not None else cfg.target_rms_dbfs


def measure(y, sr):
    """Loudness of one clip in dB (LUFS or RMS dBFS), or None if unmeasurable."""
    if len(y) == 0:
        return None
    if pyln is not None:
        try:
            v = float(_get_meter(sr).integrated_loudness(y.astype(np.float64)))
        except Exception:
            return None
    else:
        rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
        v = 20.0 * np.log10(rms) if rms > 0 else float("-inf")
    return v if np.isfinite(v) else None


def plan_gains(items, cfg, warn):
    """items: list of (speaker, measured_db or None, n_samples) in playback order.
    Returns (speakers, global_info):
      speakers[name] = {match_gain_db, total_gain_db, measured_db, clamped,
                        chunks_measured, chunks_total}
      global_info    = {global_gain_db, level_before_db, target_db, capped}"""
    if pyln is None:
        warn("pyloudnorm is not installed: loudness measured as RMS dBFS instead of LUFS",
             once_key="no-pyloudnorm")
    target = target_db(cfg)
    by_spk = {}
    for spk, m, _n in items:
        d = by_spk.setdefault(spk, {"vals": [], "total": 0})
        d["total"] += 1
        if m is not None:
            d["vals"].append(m)

    medians = {s: float(np.median(d["vals"])) for s, d in by_spk.items() if d["vals"]}
    speakers = {}
    for spk, d in by_spk.items():
        if spk not in medians:
            warn(f"speaker '{spk}': no chunk of at least {cfg.min_measure_ms:.0f} ms to "
                 "measure; not matched to the other speakers")
        speakers[spk] = {"match_gain_db": 0.0, "total_gain_db": 0.0,
                         "measured_db": round(medians[spk], 3) if spk in medians else None,
                         "clamped": False, "chunks_measured": len(d["vals"]),
                         "chunks_total": d["total"]}

    glob = {"global_gain_db": 0.0, "level_before_db": None, "target_db": target,
            "capped": False}
    if not medians:
        warn("no chunk was long enough to measure: loudness left unchanged")
        return speakers, glob

    # stage (a): match speakers to each other
    ref = float(np.median(list(medians.values())))
    for spk, med in medians.items():
        wanted = ref - med
        g = float(np.clip(wanted, -cfg.gain_clamp_db, cfg.gain_clamp_db))
        speakers[spk]["match_gain_db"] = round(g, 3)
        if abs(wanted) > cfg.gain_clamp_db:
            speakers[spk]["clamped"] = True
            warn(f"speaker '{spk}': needs {wanted:+.1f} dB to match the other speakers but "
                 f"is clamped to {g:+.1f} dB (levels stay unequal)")

    # stage (b): one global gain for the whole book
    after = [m + speakers[spk]["match_gain_db"] for spk, m, _n in items if m is not None]
    level = float(np.median(after))
    gain = target - level
    if gain > cfg.global_gain_max_db:
        gain, glob["capped"] = cfg.global_gain_max_db, True
        warn(f"global gain capped at +{cfg.global_gain_max_db:.0f} dB (wanted "
             f"{target - level:+.1f} dB): the input is extremely quiet")
    glob.update(global_gain_db=round(gain, 3), level_before_db=round(level, 3))
    for v in speakers.values():
        v["total_gain_db"] = round(v["match_gain_db"] + gain, 3)
    return speakers, glob
