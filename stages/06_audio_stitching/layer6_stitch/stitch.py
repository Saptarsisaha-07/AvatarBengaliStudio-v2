"""
Layer 6 core: manifest -> one audiobook file + timeline.json + report.json.

Memory stays flat however long the book is: no pass holds more than one chunk (plus one
streaming block) in memory; everything else lives in a work folder next to the output.

Pass 1 (per chunk):  load -> mono float32 -> resample -> trim -> pitch/speed
                     -> spill to disk, remember only its length and measured loudness
Between passes:      loudness plan: match speakers, then one global gain (from numbers only)
Pass 2 (per chunk):  read back -> gain -> fade in/out -> write to the mix file, then
                     exactly round(pause_after_ms*sr/1000) zero samples; track the peak
Pass 3 (streaming):  mix file x limiter gain -> MP3 encoder (or WAV), then stream-decode the
                     result for the verification numbers in the report

Rules kept here: Layer 3's `pace` is never used; a pause only ever follows its chunk; a
missing/failed chunk is skipped and reported (or an error with strict); no timestamps or
randomness, so the same input gives the same bytes.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import tempfile

import numpy as np

from . import audio_io, dsp, loudness
from .config import StitchConfig
from .schema import StitchError, StitchResult, load_manifest


class _Warnings:
    """Collects warnings; `once_key` collapses repeats of the same warning."""

    def __init__(self):
        self.items, self._seen = [], set()

    def __call__(self, msg, once_key=None):
        if once_key is not None:
            if once_key in self._seen:
                return
            self._seen.add(once_key)
        self.items.append(msg)


def _ms(samples, sr):
    return int(round(samples * 1000.0 / sr))


def _resolve(path, manifest_dir):
    if os.path.isabs(path):
        return path
    for base in (manifest_dir, os.getcwd()):
        cand = os.path.join(base, path)
        if os.path.exists(cand):
            return cand
    return os.path.join(manifest_dir, path)


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _blocks(fh, block):
    while True:
        buf = fh.read(block * 4)
        if not buf:
            return
        yield np.frombuffer(buf, dtype=np.float32)


def stitch(manifest_path, out_path, cfg=None, keep_audio=False):
    """Run Layer 6. Returns a StitchResult; raises StitchError on fatal problems.
    keep_audio=True also returns the final float32 array in result.audio (it needs
    memory for the whole book, so leave it off for long stories)."""
    cfg = cfg or StitchConfig()
    warn = _Warnings()
    sr = cfg.output_sr
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    chunks, manifest_dir = load_manifest(manifest_path, warn)
    is_mp3 = os.path.splitext(out_path)[1].lower() == ".mp3"
    min_len = dsp.ms_to_samples(cfg.min_measure_ms, sr)

    skipped, loaded = [], []          # loaded: chunk + spill file + length + loudness
    effects_applied = {"pitch": 0, "speed": 0}

    def skip(c, reason):
        entry = {"index": c.index, "segment_id": c.segment_id, "sub_index": c.sub_index,
                 "speaker": c.speaker, "audio_path": c.audio_path, "reason": reason}
        if cfg.strict:
            raise StitchError(f"--strict: chunk {c.index} ({c.speaker}) skipped: {reason}",
                              report={"aborted": True, "complete": False,
                                      "chunks_skipped": [entry], "warnings": warn.items})
        skipped.append(entry)

    work = tempfile.mkdtemp(dir=out_dir, prefix=".l6_work_")
    writer = None
    try:
        # ---------------- pass 1: load, resample, trim, effects (parallel) ----------------
        def _process_one(c):
            local_warns = []

            def w(msg, once_key=None):
                local_warns.append((msg, once_key))

            if not c.audio_path:
                return ("skip", c, "synthesis failed (audio_path is null)", local_warns)
            path = _resolve(c.audio_path, manifest_dir)
            if not os.path.isfile(path):
                return ("skip", c, "audio file not found", local_warns)
            try:
                y, native_sr = audio_io.read_audio(path, target_sr=sr)
            except Exception as e:
                return ("skip", c, f"unreadable audio: {e}", local_warns)
            if not np.all(np.isfinite(y)):
                w(f"chunk {c.index}: NaN/Inf samples replaced with silence")
                y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            y = audio_io.resample(y, native_sr, sr, w)
            y = dsp.trim_silence(y, sr, cfg)
            if y is None:
                return ("skip", c, "empty or silent audio", local_warns)
            y, applied = dsp.apply_offsets(y, sr, c.pitch_semitones, c.speed_factor,
                                           cfg, w, c.index)
            measured = loudness.measure(y, sr) if len(y) >= min_len else None
            return ("ok", c, np.ascontiguousarray(y, dtype=np.float32), applied, measured, local_warns)

        workers = cfg.pass1_workers if cfg.pass1_workers > 0 else (
            min(os.cpu_count() or 4, 6) if len(chunks) >= 4 else 1
        )
        if workers > 1 and len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as executor:
                processed = list(executor.map(_process_one, chunks))
        else:
            processed = [_process_one(c) for c in chunks]

        in_mem_samples = 0
        mem_budget = getattr(cfg, "in_memory_budget_samples", 16_000_000)
        for res in processed:
            for msg, once_key in res[-1]:
                warn(msg, once_key=once_key)
            if res[0] == "skip":
                skip(res[1], res[2])
                continue
            _, c, y, applied, measured, _ = res
            for name in applied:
                effects_applied[name] += 1
            if in_mem_samples + len(y) <= mem_budget:
                in_mem_samples += len(y)
                loaded.append({"chunk": c, "data": y, "file": None, "n": len(y),
                               "measured": measured})
            else:
                spill = os.path.join(work, f"chunk_{len(loaded):07d}.f32")
                y.tofile(spill)
                loaded.append({"chunk": c, "data": None, "file": spill, "n": len(y),
                               "measured": measured})
                del y

        if not loaded:
            raise StitchError("nothing to stitch: every chunk was skipped",
                              report={"aborted": True, "complete": False,
                                      "chunks_skipped": skipped, "warnings": warn.items})

        # ---------------- loudness plan (numbers only) ----------------
        speakers, glob = loudness.plan_gains(
            [(i["chunk"].speaker, i["measured"], i["n"]) for i in loaded], cfg, warn)

        # ---------------- pass 2: gain, fades, pause -> mix file ----------------
        mix_path = os.path.join(work, "mix.f32")
        timeline_chunks, cursor = [], 0
        trimmed_total = pause_total = clipping_events = 0
        raw_peak = 0.0
        hist_max = 20.0
        n_bins = 10000
        hist = np.zeros(n_bins, dtype=np.int64)
        overflow_samples = 0
        total_speech_samples = 0
        last = len(loaded) - 1
        with open(mix_path, "wb") as mix:
            for k, item in enumerate(loaded):
                c = item["chunk"]
                if item["data"] is not None:
                    y = item["data"]
                    item["data"] = None
                else:
                    y = np.fromfile(item["file"], dtype=np.float32)
                    os.remove(item["file"])
                g = dsp.db_to_lin(speakers[c.speaker]["total_gain_db"])
                y = dsp.apply_fades((y * np.float32(g)).astype(np.float32), sr, cfg.fade_ms)
                pause = dsp.ms_to_samples(c.pause_after_ms, sr)
                if k == last and cfg.trim_final_pause:
                    pause = 0
                a = np.abs(y)
                if len(a) > 0:
                    raw_peak = max(raw_peak, float(a.max()))
                    bin_indices = (a * (n_bins / hist_max)).astype(np.int32)
                    valid = bin_indices < n_bins
                    hist += np.bincount(bin_indices[valid], minlength=n_bins)
                    overflow_samples += int(np.count_nonzero(~valid))
                    total_speech_samples += len(a)
                clipping_events += int(np.count_nonzero(a > 1.0))
                y.tofile(mix)
                if pause:
                    np.zeros(pause, dtype=np.float32).tofile(mix)
                start, speech_end = cursor, cursor + len(y)
                end = speech_end + pause
                timeline_chunks.append({
                    "index": c.index, "segment_id": c.segment_id, "sub_index": c.sub_index,
                    "speaker": c.speaker,
                    "start_ms": _ms(start, sr), "speech_end_ms": _ms(speech_end, sr),
                    "end_ms": _ms(end, sr)})
                trimmed_total += len(y)
                pause_total += pause
                cursor = end
        total_samples = cursor
        if clipping_events:
            warn(f"{clipping_events} samples exceeded full scale before the peak limiter")

        # ---------------- pass 3: limiter + encode, streamed ----------------
        ceiling = cfg.peak_ceiling_dbfs - (cfg.mp3_headroom_db if is_mp3 else 0.0)
        ceil_lin = dsp.db_to_lin(ceiling)

        if cfg.limiter == "peak":
            lim_gain = ceil_lin / raw_peak if raw_peak > ceil_lin else 1.0
        else:
            if total_speech_samples > 0:
                target_count = (cfg.limiter_percentile / 100.0) * total_speech_samples
                cumsum = np.cumsum(hist)
                bin_idx = int(np.searchsorted(cumsum, target_count))
                if bin_idx < n_bins:
                    est_peak = (bin_idx + 1) * (hist_max / n_bins)
                else:
                    est_peak = raw_peak
            else:
                est_peak = raw_peak
            lim_gain = ceil_lin / est_peak if est_peak > ceil_lin else 1.0

        outlier_samples = 0
        kept = [] if keep_audio else None
        writer = audio_io.open_writer(out_path, sr, cfg.mp3_bitrate_kbps)
        with open(mix_path, "rb") as fh:
            for block in _blocks(fh, cfg.block_samples):
                scaled = (block * np.float32(lim_gain)).astype(np.float32)
                outliers = np.count_nonzero(np.abs(scaled) > ceil_lin)
                outlier_samples += int(outliers)
                if cfg.limiter == "peak":
                    block_out = np.clip(scaled, -1.0, 1.0).astype(np.float32)
                else:
                    block_out = dsp.soft_limit(scaled, ceil_lin).astype(np.float32)
                writer.write(block_out)
                if kept is not None:
                    kept.append(block_out)
        writer.close()
        writer = None

        lim_gain_db = dsp.lin_to_db(lim_gain) if lim_gain < 1.0 else 0.0
        limiter = {
            "mode": cfg.limiter,
            "ceiling_dbfs": ceiling,
            "peak_before_dbfs": round(dsp.lin_to_db(raw_peak), 3),
            "applied": bool(lim_gain < 1.0 or outlier_samples > 0),
            "gain_db": round(lim_gain_db, 3),
            "peak_after_dbfs": round(dsp.lin_to_db(min(raw_peak * lim_gain, ceil_lin)), 3),
            "outlier_samples": outlier_samples,
        }

        if lim_gain < 1.0:
            warn(f"peak limiter turned the whole file down by {-limiter['gain_db']:.2f} dB "
                 "(the loudness target could not be reached without clipping)")

        if outlier_samples > 0:
            raw_gain_db = dsp.lin_to_db(ceil_lin / raw_peak) if raw_peak > ceil_lin else 0.0
            diff_db = abs(raw_gain_db - lim_gain_db)
            if diff_db >= 1.0:
                warn(f"limiter: {outlier_samples} outlier sample(s) were soft-limited, avoiding a "
                     f"{diff_db:.1f} dB whole-file gain cut from stray peaks")
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)

    # ---------------- verification of the written file ----------------
    output_info = {"file": os.path.basename(out_path), "format": "mp3" if is_mp3 else "wav",
                   "sample_rate": sr, "channels": 1}
    if is_mp3:
        output_info["bitrate_kbps"] = cfg.mp3_bitrate_kbps
        try:
            n, dpeak, full = audio_io.decode_stats(out_path, sr)
            output_info.update({
                "decoded_duration_ms": _ms(n, sr),
                "decoded_vs_timeline_ms": _ms(n, sr) - _ms(total_samples, sr),
                "decoded_peak_dbfs": round(dsp.lin_to_db(dpeak), 3),
                "mp3_clipping_samples": full})
            if full:
                warn("the decoded MP3 clips; raise mp3_headroom_db in config.py")
        except Exception as e:
            warn(f"could not decode the MP3 back for verification: {e}")

    # ---------------- timeline + report ----------------
    total_ms = _ms(total_samples, sr)
    complete = not skipped
    timeline = {"sample_rate": sr, "total_ms": total_ms, "complete": complete,
                "chunks": timeline_chunks}
    report = {
        "complete": complete,
        "chunks_skipped_count": len(skipped),
        "total_duration_ms": total_ms,
        "total_samples": int(total_samples),
        "chunks_in_manifest": len(chunks),
        "chunks_stitched": len(loaded),
        "chunks_skipped": skipped,
        "trimmed_speech_samples": int(trimmed_total),
        "pause_samples": int(pause_total),
        "loudness_method": loudness.method(),
        "global_gain": glob,
        "speaker_gain_db": {s: v["total_gain_db"] for s, v in speakers.items()},
        "speaker_loudness": speakers,
        "effects_applied": effects_applied,
        "clipping_events": clipping_events,
        "limiter": limiter,
        "output": output_info,
        "warnings": warn.items,
    }
    timeline_path = os.path.join(out_dir, cfg.timeline_name)
    report_path = os.path.join(out_dir, cfg.report_name)
    _write_json(timeline_path, timeline)
    _write_json(report_path, report)
    audio = np.concatenate(kept) if kept else (np.zeros(0, np.float32) if keep_audio else None)
    return StitchResult(out_path=out_path, timeline_path=timeline_path, report_path=report_path,
                        report=report, timeline=timeline, audio=audio, sample_rate=sr)
