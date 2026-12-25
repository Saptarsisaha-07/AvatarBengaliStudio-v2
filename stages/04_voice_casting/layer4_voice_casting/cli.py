"""
Segments only (v1 behaviour):
  python -m layer4_voice_casting.cli --input attribution.json --story-id my_story

Layer 3 chunks (what Layers 5 and 6 should use):
  python -m layer4_voice_casting.cli --chunks prosody.json --input attribution.json \
      --story-id my_story [--use-pace]

--input     Layer 2 result as JSON ({"segments":[...], "character_registry":[...],
            "character_genders": {...}} or a bare list of segment dicts).
            Optional with --chunks (voices are then cast from the chunks).
--chunks    Layer 3 result as JSON ({"chunks":[...]} or a bare list).
--genders   optional {"name": "male"|"female"} overrides (win over Layer 2).
--out       full result (voices + diagnostics), default casting.json
--out-list  with --chunks: bare list of chunks, default casting_chunks.json.
            Layer 5's runner reads this file as it is.
--use-pace  put Layer 3's slow/moderate/fast label into the description (default off)
"""
import argparse
import json
import sys

from .chunks import cast_chunks
from .config import CastingOptions
from .profiles import load_pool
from .resolver import cast


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _print_voices(result):
    print(f"{'speaker':<14}{'tier':<9}{'lines':>5}  {'voice':<10}{'var':<4}{'gender':<8}"
          f"{'pitch':>6}{'speed':>6}  seed")
    for p in result.voices.values():
        g = p.gender + ("" if p.gender_known else "?")
        print(f"{p.name:<14}{p.tier:<9}{p.line_count:>5}  {p.speaker:<10}{p.variant:<4}"
              f"{g:<8}{p.pitch_semitones:>6.1f}{p.speed_factor:>6.2f}  {p.seed}")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):      # Bengali names on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input")
    ap.add_argument("--chunks")
    ap.add_argument("--story-id", required=True)
    ap.add_argument("--registry", default="voice_registry.json")
    ap.add_argument("--genders")
    ap.add_argument("--pool")
    ap.add_argument("--out", default="casting.json")
    ap.add_argument("--out-list", default="casting_chunks.json")
    ap.add_argument("--max-voices", type=int, default=6,
                    help="distinct voices incl. narrator (0 = no cap)")
    ap.add_argument("--model-id", default=None,
                    help="TTS model ID included in cache_key (optional)")
    ap.add_argument("--use-pace", action="store_true")
    a = ap.parse_args(argv)
    if not a.input and not a.chunks:
        ap.error("give --input (Layer 2 result) and/or --chunks (Layer 3 result)")

    genders = _load(a.genders) if a.genders else None
    opts_kw = {"max_distinct_voices": a.max_voices or None, "use_pace": a.use_pace}
    if a.model_id:
        opts_kw["model_id"] = a.model_id
    opts = CastingOptions(**opts_kw)
    pool = load_pool(a.pool) if a.pool else None
    attribution = _load(a.input) if a.input else None

    if a.chunks:
        result = cast_chunks(_load(a.chunks), a.story_id, attribution=attribution,
                             registry_path=a.registry, genders=genders,
                             options=opts, pool=pool)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(result.to_json())
        with open(a.out_list, "w", encoding="utf-8") as f:
            json.dump(result.to_runner_list(), f, ensure_ascii=False, indent=2)
        outputs = f"{a.out}, {a.out_list} and {a.registry}"
    else:
        result = cast(attribution, a.story_id, registry_path=a.registry, genders=genders,
                      options=opts, pool=pool)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(result.to_json())
        outputs = f"{a.out} and {a.registry}"

    _print_voices(result)
    d = result.diagnostic_summary
    extra = (f" chunks={d['total_chunks']} unique_keys={d['unique_cache_keys']}"
             if a.chunks else "")
    print(f"\nvoices needed={d['voices_needed']} distinct recipes={d['distinct_voice_recipes']} "
          f"clash_pairs={d['clash_pairs']} similar_pairs={d['similar_pairs']}{extra}")
    for w in d["warnings"]:
        print("WARNING:", w)
    print(f"wrote {outputs}")


if __name__ == "__main__":
    main()
