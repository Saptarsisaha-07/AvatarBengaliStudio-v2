"""
Audio file input/output for Layer 6.

Reading: soundfile first (WAV, FLAC...), ffmpeg as the fallback and for MP3.
Everything comes back as mono float32 at the requested rate.
Writing: MP3 through ffmpeg/libmp3lame with fixed flags (so two runs give the
same bytes), or WAV when the output name ends in .wav.
"""

import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

try:                                   # required in production, optional here so the
    import soundfile as sf             # ffmpeg path still works if it is missing
except Exception:                      # pragma: no cover
    sf = None

try:
    from scipy.signal import resample_poly
except Exception:                      # pragma: no cover
    resample_poly = None

from .config import MP3_SAMPLE_RATES
from .schema import StitchError


def have_ffmpeg():
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _read_with_ffmpeg(path, target_sr=None):
    """Decode any audio file to (channels x frames float32, native or target rate)."""
    if not have_ffmpeg():
        raise RuntimeError("ffmpeg/ffprobe not found on PATH")
    if target_sr is not None:
        # Direct mono + resample in a single ffmpeg process (skips ffprobe)
        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-acodec", "pcm_f32le",
             "-ac", "1", "-ar", str(int(target_sr)), "-"],
            capture_output=True)
        if dec.returncode != 0 or not dec.stdout:
            raise RuntimeError("ffmpeg could not decode the file")
        data = np.frombuffer(dec.stdout, dtype="<f4").reshape(-1, 1)
        return data, int(target_sr)

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels", "-of", "json", path],
        capture_output=True)
    try:
        info = json.loads(probe.stdout)["streams"][0]
        sr, ch = int(info["sample_rate"]), int(info["channels"])
    except Exception:
        raise RuntimeError("not a readable audio file")
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-acodec", "pcm_f32le", "-"],
        capture_output=True)
    if dec.returncode != 0 or not dec.stdout:
        raise RuntimeError("ffmpeg could not decode the file")
    data = np.frombuffer(dec.stdout, dtype="<f4")
    data = data[: (len(data) // ch) * ch].reshape(-1, ch)
    return data, sr


def read_audio(path, target_sr=None):
    """Return (mono float32 1-D array, sample rate). Raises RuntimeError."""
    data = sr = None
    if sf is not None:
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception:
            data = None
    if data is None:
        data, sr = _read_with_ffmpeg(path, target_sr=target_sr)
    mono = data.mean(axis=1, dtype=np.float32) if data.shape[1] > 1 else data[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr)


def resample(y, sr_in, sr_out, warn):
    """Deterministic polyphase resample (scipy). Falls back to linear interpolation."""
    if sr_in == sr_out or len(y) == 0:
        return y
    if resample_poly is not None:
        g = math.gcd(int(sr_in), int(sr_out))
        return resample_poly(y, sr_out // g, sr_in // g).astype(np.float32)
    warn("scipy missing: resampling with linear interpolation (lower quality)",
         once_key="no-scipy")
    n_out = int(round(len(y) * sr_out / sr_in))
    x_new = np.linspace(0, len(y) - 1, n_out)
    return np.interp(x_new, np.arange(len(y)), y).astype(np.float32)


def _tmp_path(out_path):
    d = os.path.dirname(os.path.abspath(out_path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".l6_", suffix=os.path.splitext(out_path)[1])
    os.close(fd)
    return tmp


class Mp3Writer:
    """Streams float32 blocks into ffmpeg/libmp3lame. Fixed flags and no metadata give
    reproducible bytes. The file appears under its final name only after a clean close."""

    def __init__(self, out_path, sr, bitrate_kbps):
        if sr not in MP3_SAMPLE_RATES:
            raise StitchError(f"MP3 cannot use sample rate {sr}; choose one of {MP3_SAMPLE_RATES}")
        if not have_ffmpeg():
            raise StitchError("ffmpeg is required to write MP3 but was not found on PATH")
        self.out_path, self.tmp = out_path, _tmp_path(out_path)
        self._err = tempfile.TemporaryFile()
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
               "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", "-ar", str(sr), "-ac", "1",
               "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact",
               "-f", "mp3", self.tmp]
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._err)

    def write(self, block):
        self._p.stdin.write(np.ascontiguousarray(block, dtype="<f4").tobytes())

    def close(self):
        try:
            self._p.stdin.close()
        except Exception:
            pass
        rc = self._p.wait()
        if rc != 0:
            self._err.seek(0)
            msg = self._err.read().decode("utf-8", "replace")
            self.abort()
            raise StitchError("ffmpeg MP3 encode failed: " + msg)
        os.replace(self.tmp, self.out_path)
        self._err.close()

    def abort(self):
        try:
            self._p.kill()
        except Exception:
            pass
        if os.path.exists(self.tmp):
            os.remove(self.tmp)


class WavWriter:
    """16-bit PCM WAV, streamed (used only when --out ends in .wav, e.g. for debugging)."""

    def __init__(self, out_path, sr):
        self.out_path, self.tmp = out_path, _tmp_path(out_path)
        if sf is not None:
            self._f = sf.SoundFile(self.tmp, mode="w", samplerate=sr, channels=1,
                                   format="WAV", subtype="PCM_16")
            self._write = self._f.write
        else:
            import wave
            self._f = wave.open(self.tmp, "wb")
            self._f.setnchannels(1)
            self._f.setsampwidth(2)
            self._f.setframerate(sr)
            self._write = lambda b: self._f.writeframes(
                (np.clip(b, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())

    def write(self, block):
        self._write(block)

    def close(self):
        self._f.close()
        os.replace(self.tmp, self.out_path)

    def abort(self):
        try:
            self._f.close()
        except Exception:
            pass
        if os.path.exists(self.tmp):
            os.remove(self.tmp)


def open_writer(out_path, sr, bitrate_kbps):
    if os.path.splitext(out_path)[1].lower() == ".mp3":
        return Mp3Writer(out_path, sr, bitrate_kbps)
    return WavWriter(out_path, sr)


def decode_stats(path, sr, block_bytes=1 << 22):
    """Stream-decode a finished file with ffmpeg without holding it in memory.
    Returns (n_samples, peak, samples_at_full_scale)."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(sr), "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n, peak, full, rest = 0, 0.0, 0, b""
    while True:
        buf = p.stdout.read(block_bytes)
        if not buf:
            break
        buf = rest + buf
        usable = (len(buf) // 4) * 4
        rest = buf[usable:]
        a = np.abs(np.frombuffer(buf[:usable], dtype="<f4"))
        if a.size:
            n += a.size
            peak = max(peak, float(a.max()))
            full += int(np.count_nonzero(a >= 0.9999))
    if p.wait() != 0:
        raise RuntimeError("ffmpeg could not decode the output")
    return n, peak, full
