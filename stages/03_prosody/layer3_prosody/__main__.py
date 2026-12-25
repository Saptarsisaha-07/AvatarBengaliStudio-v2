"""
Run Layer 3 on its own, with no other layer installed:

    python -m layer3_prosody attribution.json
    python -m layer3_prosody attribution.json --source story.txt -o prosody.json

attribution.json: a list of {"speaker", "emotion", "text"} objects (or an
object with a "segments" list) -- e.g. Layer 2's output saved as JSON.
"""

import argparse
import json
import sys

from . import annotate, ProsodyConfig


def main(argv=None):
    ap = argparse.ArgumentParser(prog="layer3_prosody", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("attribution_json")
    ap.add_argument("--source", help="the original story .txt (enables paragraph detection)")
    ap.add_argument("-o", "--output", help="write the full result as JSON here")
    ap.add_argument("--min-chunk-chars", type=int, default=None,
                    help="merge chunks shorter than this (default 12; 0 = never merge) "
                         "-- for A/B listening tests")
    ap.add_argument("--max-chunk-chars", type=int, default=None,
                    help="cut sentences longer than this (default 200)")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles

    with open(args.attribution_json, encoding="utf-8") as f:
        data = json.load(f)
    source = None
    if args.source:
        with open(args.source, encoding="utf-8") as f:
            source = f.read()

    overrides = {}
    if args.min_chunk_chars is not None:
        overrides["min_chunk_chars"] = args.min_chunk_chars
    if args.max_chunk_chars is not None:
        overrides["max_chunk_chars"] = args.max_chunk_chars
    result = annotate(data, source_text=source, config=ProsodyConfig(**overrides))

    print(f"{'#':>3}  {'speaker':<10} {'emotion':<8} {'pace':<9} {'pause':>6}  reason / text")
    for c in result.chunks:
        print(f"{c.index:>3}  {c.speaker[:10]:<10} {c.emotion:<8} {c.pace:<9} "
              f"{c.pause_after_ms:>5}ms  [{c.pause_reason}] {c.tts_text}")
    print("\n" + json.dumps(result.diagnostic_summary, ensure_ascii=False, indent=2))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(result.to_json())
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
