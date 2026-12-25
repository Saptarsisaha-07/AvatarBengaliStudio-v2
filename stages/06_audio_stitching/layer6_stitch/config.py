"""
Layer 6 configuration. Every number the stitcher uses lives here.

Change a value by passing your own StitchConfig to stitch(), or from the
command line where a flag exists (see cli.py).
"""

from dataclasses import dataclass

# Sample rates the MP3 format (MPEG-1/2 Layer III) can carry.
MP3_SAMPLE_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


@dataclass
class StitchConfig:
    # ---- output ---------------------------------------------------------
    output_sr: int = 24000             # every chunk is resampled to this rate
    mp3_bitrate_kbps: int = 128        # constant bitrate; mono speech is fine at 128
    mp3_headroom_db: float = 1.0       # extra dB below peak_ceiling_dbfs for MP3 only,
                                       # absorbing encoder overshoot (so the effective
                                       # MP3 ceiling is -2 dBFS by default)
    timeline_name: str = "timeline.json"   # written next to the audio file
    report_name: str = "report.json"

    # ---- step 2: trim silence at chunk edges -----------------------------
    trim_threshold_dbfs: float = -45.0  # a frame quieter than this is "silence"
    trim_frame_ms: float = 5.0          # frame size used to find the edges
    trim_margin_ms: float = 30.0        # silence kept on each side of the speech

    # ---- step 3: per-character offsets (from Layer 4) ---------------------
    effect_epsilon: float = 1e-6        # |pitch| or |speed - 1| below this = no-op

    # ---- step 4: loudness, in two stages ------------------------------------
    # (a) MATCH speakers to each other: one gain per speaker, clamped to +/- gain_clamp_db
    # (b) ONE global gain moves the whole book to the target; the final peak limiter is
    #     its ceiling (it can only turn the whole file down, never distort)
    target_lufs: float = -20.0          # target when pyloudnorm is installed
    target_rms_dbfs: float = -20.0      # target for the RMS fallback
    gain_clamp_db: float = 6.0          # stage (a) limit per speaker, +/- dB
    global_gain_max_db: float = 30.0    # stage (b) sanity cap on boosting (a near-silent
                                        # input must not be boosted by 80 dB)
    min_measure_ms: float = 1000.0      # only chunks at least this long are measured

    # ---- step 5: click prevention -----------------------------------------
    fade_ms: float = 8.0                # applied to both ends of every chunk (5-10)

    # ---- final pass --------------------------------------------------------
    peak_ceiling_dbfs: float = -1.0     # whole-file peak limit
    limiter: str = "percentile"         # "percentile" (default) or "peak"
    limiter_percentile: float = 99.99   # percentile of |x| used to estimate peak

    # ---- behaviour ----------------------------------------------------------
    strict: bool = False                # True: a missing/failed chunk is an error
    trim_final_pause: bool = False      # True: the last chunk's pause is not appended
    block_samples: int = 1 << 20        # streaming block size for the final pass
    in_memory_budget_samples: int = 16_000_000  # ~64 MB float32 kept in RAM before spilling to disk
    pass1_workers: int = 0              # 0 = auto parallel Pass 1 for >=4 chunks
