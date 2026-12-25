"""
Layer 4 core: assign every speaker a persistent voice recipe, then resolve a
full synthesis instruction for every segment. Pure rules -- no model calls.

Rules, in order of priority:
  1. Narrator always gets a voice (voices needed = len(character_registry)+1).
  2. Characters who speak close together (and everyone vs. the narrator)
     must never share an identical voice.
  3. Main characters choose first, so they get the most distinct voices;
     minor characters reuse voices once the budget is spent.
  4. A recipe, once assigned for a story, is never changed (consistency
     across re-runs, edits and later chapters).
"""
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from .config import NARRATOR, VARIANTS, CastingOptions
from .emotion_styles import build_description, segment_cache_key
from .profiles import RegistryStore, load_pool, normalize_gender
from .schema import CastingResult, ResolvedSegment, VoiceProfile

_HARD, _SOFT_SAME_SPEAKER, _GLOBAL_IDENTICAL, _GLOBAL_SPEAKER = 1000, 10, 3, 1


@dataclass
class _Seg:
    segment_id: int
    speaker: str
    emotion: str
    text: str
    chunk_id: int
    low_confidence: bool


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def normalize_attribution(attribution):
    """Accept an AttributionResult, its dict form, or a bare list of segment
    dicts (like Layer 2's test fixture). Returns (segs, registry, genders)."""
    if isinstance(attribution, list):
        raw_segments, registry, genders = attribution, None, {}
    else:
        raw_segments = _get(attribution, "segments")
        registry = _get(attribution, "character_registry")
        genders = _get(attribution, "character_genders") or {}
    if raw_segments is None:
        raise ValueError("attribution has no 'segments'")
    segs = []
    for i, s in enumerate(raw_segments):
        segs.append(_Seg(
            segment_id=_get(s, "segment_id", i),
            speaker=(_get(s, "speaker") or NARRATOR),
            emotion=(_get(s, "emotion") or "neutral"),
            text=_get(s, "text", ""),
            chunk_id=_get(s, "chunk_id", 0),
            low_confidence=bool(_get(s, "low_confidence", False)),
        ))
    if registry is None:     # derive in first-appearance order
        registry = []
        for s in segs:
            if s.speaker != NARRATOR and s.speaker not in registry:
                registry.append(s.speaker)
    return segs, list(registry), dict(genders)


def _stable_seed(story_id: str, name: str) -> int:
    return zlib.crc32(f"{story_id}:{name}".encode("utf-8")) & 0x7FFFFFFF


def _conflict_graph(segs, window):
    conflicts = {}
    for i, s in enumerate(segs):
        if s.speaker == NARRATOR:
            continue
        for t in segs[i + 1:i + 1 + window]:
            if t.speaker != NARRATOR and t.speaker != s.speaker:
                conflicts.setdefault(s.speaker, set()).add(t.speaker)
                conflicts.setdefault(t.speaker, set()).add(s.speaker)
    return conflicts


def _make_profile(name, entry, variant, tier, gender_known, story_id):
    return VoiceProfile(
        name=name, is_narrator=(name == NARRATOR), voice_id=entry["id"],
        speaker=entry["speaker"], variant=variant["key"], gender=entry["gender"],
        gender_known=gender_known, tier=tier, descriptor=variant["descriptor"],
        pitch_semitones=variant["pitch"], speed_factor=variant["speed"],
        seed=_stable_seed(story_id, name),
    )


def _candidates(pool, gender):
    out = []
    for pi, entry in enumerate(pool):
        if entry["gender"] != gender:
            continue
        for vi, variant in enumerate(VARIANTS):
            out.append((entry, variant, pi, vi))
    return out


def _cost(cand, neighbors, used_keys, used_speakers):
    entry, variant, pi, vi = cand
    key = (entry["id"], variant["key"])
    hard = sum(1 for n in neighbors if (n.voice_id, n.variant) == key)
    soft = sum(1 for n in neighbors
               if n.voice_id == entry["id"] and n.variant != variant["key"])
    cost = (_HARD * hard + _SOFT_SAME_SPEAKER * soft
            + _GLOBAL_IDENTICAL * used_keys.get(key, 0)
            + _GLOBAL_SPEAKER * used_speakers.get(entry["id"], 0)
            + 0.1 * vi + 0.01 * pi)
    return cost, hard


def _pick_gender(declared, voices, narrator_gender):
    if declared in ("male", "female"):
        return declared, True
    counts = Counter(v.gender for v in voices.values() if not v.is_narrator)
    if counts["male"] != counts["female"]:
        return ("male" if counts["male"] < counts["female"] else "female"), False
    return ("male" if narrator_gender == "female" else "female"), False


def _assign(name, tier, declared_gender, voices, conflicts, pool, opts,
            story_id, warnings):
    narrator = voices[NARRATOR]
    gender, known = _pick_gender(declared_gender, voices, narrator.gender)
    cands = _candidates(pool, gender)
    if not cands:
        # Pool has nobody of that gender -> fall back to the whole pool.
        warnings.append(f"no pool voice with gender {gender!r} for {name!r}; using any")
        cands = [c for g in ("female", "male") for c in _candidates(pool, g)]
    neighbors = [voices[n] for n in (set(conflicts.get(name, ())) | {NARRATOR})
                 if n in voices]
    used_keys = Counter((v.voice_id, v.variant) for v in voices.values())
    used_speakers = Counter(v.voice_id for v in voices.values())

    pool_of_cands = cands
    capped = (opts.max_distinct_voices is not None
              and len(used_keys) >= opts.max_distinct_voices)
    if capped:
        reuse = [c for c in cands if (c[0]["id"], c[1]["key"]) in used_keys]
        if reuse and min(_cost(c, neighbors, used_keys, used_speakers)[1]
                         for c in reuse) == 0:
            pool_of_cands = reuse
        elif reuse:
            warnings.append(f"voice budget ({opts.max_distinct_voices}) exceeded "
                            f"to avoid a clash for {name!r}")
    best = None
    best_score = None
    best_hard = 0
    for c in pool_of_cands:
        cost_val, hard_val = _cost(c, neighbors, used_keys, used_speakers)
        score = (cost_val, c[2], c[3])
        if best_score is None or score < best_score:
            best_score = score
            best = c
            best_hard = hard_val
    if best_hard > 0:
        warnings.append(f"could not avoid an identical voice for {name!r} next to "
                        f"a character who speaks nearby (pool too small)")
    return _make_profile(name, best[0], best[1], tier, known, story_id)


def _tiers(characters, stats, opts):
    total = sum(stats[c]["chars"] for c in characters) or 1
    order = sorted(characters, key=lambda c: (-stats[c]["chars"], characters.index(c)))
    tiers = {}
    for rank, c in enumerate(order):
        share = stats[c]["chars"] / total
        tiers[c] = "main" if rank < opts.main_max and (rank == 0 or share >= opts.min_main_share) else "minor"
    return order, tiers


def cast(attribution, story_id: str, registry_path: Optional[str] = None,
         genders: Optional[dict] = None, options: Optional[CastingOptions] = None,
         pool: Optional[list] = None) -> CastingResult:
    opts = options or CastingOptions()
    pool = pool or load_pool()
    segs, registry, embedded_genders = normalize_attribution(attribution)
    warnings = []

    declared = {k: normalize_gender(v) for k, v in embedded_genders.items()}
    declared.update({k: normalize_gender(v) for k, v in (genders or {}).items()})

    characters = list(registry)
    for s in segs:
        if s.speaker != NARRATOR and s.speaker not in characters:
            characters.append(s.speaker)
            warnings.append(f"speaker {s.speaker!r} appears in segments but not in "
                            f"character_registry (added)")

    stats = {c: {"lines": 0, "chars": 0} for c in characters + [NARRATOR]}
    for s in segs:
        stats[s.speaker]["lines"] += 1
        stats[s.speaker]["chars"] += len(s.text)

    store = RegistryStore(registry_path)
    voices = {k: VoiceProfile.from_dict(v) for k, v in store.get_voices(story_id).items()}
    pre_existing = set(voices)

    # 1. Narrator -- always.
    if NARRATOR not in voices:
        entry = next((p for p in pool if p["id"] == opts.narrator_voice_id), pool[0])
        if entry["id"] != opts.narrator_voice_id:
            warnings.append(f"narrator_voice_id {opts.narrator_voice_id!r} not in pool; "
                            f"using {entry['id']!r}")
        voices[NARRATOR] = _make_profile(NARRATOR, entry, VARIANTS[0], "narrator",
                                         True, story_id)

    # 2. Characters, most important first.
    conflicts = _conflict_graph(segs, opts.cooccur_window)
    order, tiers = _tiers(characters, stats, opts)
    new_chars = []
    recast_chars = []
    for name in order:
        if name in voices:
            have = voices[name].gender
            want = declared.get(name, "unknown")
            if want in ("male", "female"):
                if want != have:
                    voices.pop(name)
                    pre_existing.discard(name)
                    voices[name] = _assign(
                        name, tiers[name], want,
                        voices, conflicts, pool, opts, story_id, warnings,
                    )
                    recast_chars.append(name)
                    new_chars.append(name)
                elif not voices[name].gender_known:
                    voices[name].gender_known = True
            continue
        voices[name] = _assign(name, tiers[name], declared.get(name, "unknown"),
                               voices, conflicts, pool, opts, story_id, warnings)
        new_chars.append(name)

    for name, prof in voices.items():
        prof.line_count = stats.get(name, {"lines": 0})["lines"]
        prof.char_count = stats.get(name, {"chars": 0})["chars"]

    # 3. Resolve every segment.
    resolved = []
    for s in segs:
        v = voices[s.speaker]
        desc = build_description(v, s.emotion)
        resolved.append(ResolvedSegment(
            segment_id=s.segment_id, speaker=s.speaker, emotion=s.emotion,
            text=s.text, chunk_id=s.chunk_id, low_confidence=s.low_confidence,
            voice_id=v.voice_id, description=desc, seed=v.seed,
            pitch_semitones=v.pitch_semitones, speed_factor=v.speed_factor,
            cache_key=segment_cache_key(s.text, desc, v.seed, opts.model_id),
        ))

    # 4. Diagnostics.
    recipe = lambda p: (p.voice_id, p.variant)
    clash = similar = 0
    pairs = {(a, b) for a, ns in conflicts.items() for b in ns if a < b}
    pairs |= {(NARRATOR, c) for c in characters}
    for a, b in pairs:
        if a in voices and b in voices:
            if recipe(voices[a]) == recipe(voices[b]):
                clash += 1
            elif voices[a].voice_id == voices[b].voice_id:
                similar += 1
    distinct = len({recipe(p) for p in voices.values()})
    summary = {
        "total_segments": len(resolved),
        "voices_needed": len(characters) + 1,          # characters + narrator
        "voices_assigned": len(voices),
        "distinct_voice_recipes": distinct,
        "distinct_base_speakers": len({p.voice_id for p in voices.values()}),
        "reused_recipe_count": len(voices) - distinct,
        "clash_pairs": clash,                           # identical voice, speak nearby
        "similar_pairs": similar,                       # same speaker, different variant
        "main_characters": [c for c in order if tiers[c] == "main"],
        "unknown_gender_characters": [c for c in characters
                                      if not voices[c].gender_known],
        "newly_cast": new_chars,
        "recast_for_gender": recast_chars,
        "kept_from_registry": sorted(pre_existing & set(characters)),
        "low_confidence_segments": sum(1 for s in resolved if s.low_confidence),
        "warnings": warnings,
    }

    store.put_voices(story_id, {k: v.__dict__ for k, v in voices.items()})
    store.save()
    return CastingResult(segments=resolved, voices=voices, diagnostic_summary=summary)
