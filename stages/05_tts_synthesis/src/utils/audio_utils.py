"""
Audio processing and persistence utilities.
Handles saving audio files, calculating duration, waveform data, and merging chunks.
"""

import os
import io
import wave
import hashlib
import time
import numpy as np
import soundfile as sf
from typing import Tuple, Optional, List


class AudioUtils:
    """Helper utilities for audio format handling, duration, and disk caching."""

    @staticmethod
    def ensure_dir(dir_path: str):
        """Ensure directory exists."""
        os.makedirs(dir_path, exist_ok=True)

    @staticmethod
    def get_audio_duration(audio_bytes: bytes, audio_format: str = "wav", sample_rate: int = 24000) -> float:
        """Calculate audio duration in seconds from raw bytes."""
        if not audio_bytes:
            return 0.0

        try:
            bio = io.BytesIO(audio_bytes)
            data, sr = sf.read(bio)
            return round(len(data) / float(sr), 3)
        except Exception:
            pass

        # Fallback for standard WAV header
        try:
            bio = io.BytesIO(audio_bytes)
            with wave.open(bio, 'rb') as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return round(frames / float(rate), 3)
        except Exception:
            pass

        # Rough estimate fallback for MP3 if header couldn't be parsed
        # Approx 128 kbps = 16,000 bytes/sec
        if audio_format.lower() == 'mp3':
            return round(len(audio_bytes) / 16000.0, 3)

        return 0.0

    @staticmethod
    def save_audio(audio_bytes: bytes, output_dir: str, prefix: str = "tts", ext: str = "wav") -> str:
        """
        Save audio bytes to disk with a timestamp and short hash.
        Returns the absolute filepath.
        """
        AudioUtils.ensure_dir(output_dir)
        ts = int(time.time() * 1000)
        h = hashlib.md5(audio_bytes[:1024]).hexdigest()[:6]
        filename = f"{prefix}_{ts}_{h}.{ext}"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "wb") as f:
            f.write(audio_bytes)

        return filepath

    @staticmethod
    def get_sample_rate(audio_bytes: bytes) -> int:
        try:
            return int(sf.info(io.BytesIO(audio_bytes)).samplerate)
        except Exception:
            return 24000

    @staticmethod
    def save_audio_named(audio_bytes: bytes, output_dir: str, name: str, ext: str = "wav") -> str:
        """Save audio as <name>.<ext> (deterministic, so it can be looked up later).
        Writes to a temp file then renames, so a crash never leaves a half-written cache hit."""
        AudioUtils.ensure_dir(output_dir)
        filepath = os.path.join(output_dir, f"{name}.{ext}")
        tmp = f"{filepath}.{os.getpid()}.{time.time_ns()}.tmp"
        with open(tmp, "wb") as f:
            f.write(audio_bytes)
        os.replace(tmp, filepath)
        return filepath

    @staticmethod
    def pcm16_to_wav_bytes(
        pcm_bytes: bytes,
        sample_rate: int = 24000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> bytes:
        """Wrap raw signed 16-bit PCM bytes into a standard RIFF WAV container."""
        bio = io.BytesIO()
        with wave.open(bio, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return bio.getvalue()

    @staticmethod
    def convert_to_wav_bytes(audio_bytes: bytes) -> Tuple[bytes, int]:
        """Decode any soundfile-supported audio buffer (e.g. MP3) into PCM_16 WAV bytes."""
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        return AudioUtils.numpy_to_wav_bytes(data, sample_rate=int(sr)), int(sr)

    @staticmethod
    def numpy_to_wav_bytes(audio_array: np.ndarray, sample_rate: int = 16000) -> bytes:
        """Convert numpy float or int audio array to WAV bytes."""
        bio = io.BytesIO()
        # Normalize float array if needed
        if np.issubdtype(audio_array.dtype, np.floating):
            max_val = np.max(np.abs(audio_array))
            if max_val > 1.0:
                audio_array = audio_array / max_val

        sf.write(bio, audio_array, sample_rate, format='WAV', subtype='PCM_16')
        bio.seek(0)
        return bio.read()

    @staticmethod
    def merge_wav_bytes(wav_bytes_list: List[bytes]) -> bytes:
        """Concatenate multiple WAV byte buffers into a single WAV buffer."""
        if not wav_bytes_list:
            return b""
        if len(wav_bytes_list) == 1:
            return wav_bytes_list[0]

        arrays = []
        target_sr = None

        for wb in wav_bytes_list:
            if not wb:
                continue
            try:
                bio = io.BytesIO(wb)
                data, sr = sf.read(bio)
                if target_sr is None:
                    target_sr = sr
                arrays.append(data)
            except Exception:
                continue

        if not arrays or target_sr is None:
            return wav_bytes_list[0]

        concatenated = np.concatenate(arrays, axis=0)
        return AudioUtils.numpy_to_wav_bytes(concatenated, sample_rate=target_sr)
