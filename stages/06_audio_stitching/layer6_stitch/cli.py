"""
python -m layer6_stitch --manifest manifest.json --out story.mp3 [--strict]

--manifest   chunk list in playback order (see README for the fields)
--out        output file; .mp3 (default) or .wav. timeline.json and report.json
             are written next to it.
--strict     stop with an error instead of skipping a missing/failed chunk

Exit codes: 0 = complete audiobook, 1 = error, 3 = file written but chunks were skipped
(it has gaps: see the banner and report.json "chunks_skipped").
"""
import argparse
import json
import os
import sys

from .config import StitchConfig
from .schema import StitchError
from .stitch import stitch

EXIT_SKIPPED = 3


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):          # Bengali text on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    d = StitchConfig()
    ap = argparse.ArgumentParser(prog="layer6_stitch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="story.mp3")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--sr", type=int, default=d.output_sr, help="output sample rate")
    ap.add_argument("--bitrate", type=int, default=d.mp3_bitrate_kbps, help="MP3 kbps")
    ap.add_argument("--target-lufs", type=float, default=d.target_lufs)
    ap.add_argument("--gain-clamp-db", type=float, default=d.gain_clamp_db,
                    help="max per-speaker loudness gain, +/- dB")
    ap.add_argument("--limiter", choices=["percentile", "peak"], default=d.limiter,
                    help="peak limiter mode: 'percentile' (default) or 'peak'")
    ap.add_argument("--trim-final-pause", action="store_true",
                    help="do not append the last chunk's pause (no trailing silence)")
    a = ap.parse_args(argv)

    cfg = StitchConfig(output_sr=a.sr, mp3_bitrate_kbps=a.bitrate, target_lufs=a.target_lufs,
                       gain_clamp_db=a.gain_clamp_db, limiter=a.limiter,
                       strict=a.strict, trim_final_pause=a.trim_final_pause)
    try:
        res = stitch(a.manifest, a.out, cfg)
    except StitchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if e.report:                                 # still leave a report to read
            path = os.path.join(os.path.dirname(os.path.abspath(a.out)), cfg.report_name)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(e.report, f, ensure_ascii=False, indent=2)
            print(f"wrote {path}", file=sys.stderr)
        return 1

    r = res.report
    if r["chunks_skipped"]:                      # loud on purpose: this means gaps in the audio
        n = len(r["chunks_skipped"])
        bar = "!" * 70
        print(bar, file=sys.stderr)
        print(f"!! {n} of {r['chunks_in_manifest']} CHUNKS WERE SKIPPED -- the audiobook has "
              f"missing sentences", file=sys.stderr)
        for s in r["chunks_skipped"]:
            print(f"!!   chunk {s['index']} ({s['speaker']}): {s['reason']}", file=sys.stderr)
        print("!! Fix them and re-run, or use --strict to refuse to build incomplete audio.",
              file=sys.stderr)
        print(bar, file=sys.stderr)

    g = r["global_gain"]
    print(f"{'speaker':<14}{'match dB':>9}{'total dB':>9}{'measured':>10}{'chunks':>8}")
    for s, v in r["speaker_loudness"].items():
        m = "n/a" if v["measured_db"] is None else f"{v['measured_db']:.1f}"
        print(f"{s[:13]:<14}{v['match_gain_db']:>9.2f}{v['total_gain_db']:>9.2f}"
              f"{m:>10}{v['chunks_total']:>8}")
    print(f"\nglobal gain {g['global_gain_db']:+.2f} dB toward {g['target_db']:.1f} "
          f"({r['loudness_method']}); limiter "
          f"{'reduced by %.2f dB' % -r['limiter']['gain_db'] if r['limiter']['applied'] else 'not needed'}")
    print(f"stitched {r['chunks_stitched']}/{r['chunks_in_manifest']} chunks, "
          f"{r['total_duration_ms'] / 1000:.2f} s, clipping_events={r['clipping_events']}")
    for w in r["warnings"]:
        print("WARNING:", w)
    print(f"wrote {res.out_path}, {res.timeline_path}, {res.report_path}")
    return EXIT_SKIPPED if r["chunks_skipped"] else 0


if __name__ == "__main__":
    sys.exit(main())
