"""
Layer 2 main entry point.

attribute(text) -> AttributionResult

Processes chunks strictly in document order since each chunk's prompt depends on
the character registry left by the previous one. Supports long documents (200+
A4 pages) via adaptive chunk sizing, fault-tolerant retries/halving, bounded
registry prompts, and optional incremental JSONL checkpoint/resume.
"""

import hashlib
import json
from pathlib import Path

from . import config
from .chunker import chunk_text, split_chunk_in_two
from .config import MAX_RETRIES_ON_PARSE_FAILURE, MAX_SPLIT_DEPTH
from .dialogue_splitter import split_narration_tag_and_dialogue
from .gender import infer_character_genders
from .llm_client import APIRequestError, GenerationAborted, LLMClient
from .prompt_builder import build_prompt, build_retry_prompt
from .registry import CharacterRegistry
from .schema import AttributedSegment, AttributionResult
from .source_grounding import ChunkGrounding, normalize_punctuation
from .validator import has_low_confidence_issue, parse_llm_json, validate_segment

_SYNONYM_PREFIX = "emotion_synonym:"
_DASH_ONLY_TEXTS = frozenset({"—", "–", "―", "-"})


def _generate(client, prompt):
    """One model call (plus retry on malformed JSON).

    Returns `(parsed_list_or_None, aborted)`. `aborted` is True when a call hit
    a token cap, timeout, content block, or transient API error after retries;
    that is never retried identically so the chunk can be halved instead.
    """
    try:
        raw, _elapsed = client.complete(prompt)
    except (GenerationAborted, APIRequestError):
        return None, True
    parsed = parse_llm_json(raw)

    attempt = 0
    while parsed is None and attempt < MAX_RETRIES_ON_PARSE_FAILURE:
        attempt += 1
        try:
            raw, _elapsed = client.complete(build_retry_prompt(prompt))
        except (GenerationAborted, APIRequestError):
            return None, True
        parsed = parse_llm_json(raw)
    return parsed, False


def _text_digest(text: str, emotions: list[str] | None, chunk_chars: int) -> str:
    h = hashlib.sha256()
    h.update(text.encode("utf-8"))
    h.update(f"|{chunk_chars}|{','.join(emotions or config.EMOTION_VOCAB)}".encode("utf-8"))
    return h.hexdigest()


def _load_checkpoint(path: Path, digest: str) -> list[dict]:
    """Load completed chunk records matching `digest`, or [] if absent/stale."""
    if not path.is_file():
        return []
    records = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    if not lines:
        return []
    try:
        header = json.loads(lines[0])
    except ValueError:
        return []
    if not isinstance(header, dict) or header.get("digest") != digest:
        return []
    for line in lines[1:]:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            break
        if isinstance(rec, dict) and "segments" in rec:
            records.append(rec)
    return records


def _init_checkpoint(path: Path, digest: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"digest": digest}, ensure_ascii=False)
    path.write_text(header + "\n", encoding="utf-8")


def _append_checkpoint(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def attribute(
    text: str,
    llm_client=None,
    progress=None,
    infer_genders: bool = True,
    emotions: list[str] | None = None,
    max_chunk_chars: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> AttributionResult:
    """
    Attribute speakers, emotions, and character genders for a Bengali story.

    llm_client: optional injected client (defaults to Google Gemini `LLMClient`).
    progress: optional callable `progress(fraction_0_to_1, message)`.
    infer_genders: run the short gender pass after chunk attribution.
    emotions: optional subset/list of allowed emotion labels.
    max_chunk_chars: explicit chunk char ceiling (defaults to adaptive sizing:
        900 for short texts, 2800 for long texts on live LLMClient).
    checkpoint_path: optional JSONL checkpoint file for crash-safe resume on
        very long stories (e.g. 200+ A4 pages).
    """
    owned_client = llm_client is None
    client = LLMClient() if owned_client else llm_client

    def report(fraction, message):
        if progress is not None:
            progress(max(0.0, min(1.0, fraction)), message)

    try:
        return _run_attribution(
            text,
            client,
            report,
            infer_genders,
            emotions=emotions,
            max_chunk_chars=max_chunk_chars,
            checkpoint_path=Path(checkpoint_path) if checkpoint_path else None,
        )
    finally:
        if owned_client and hasattr(client, "close"):
            client.close()


def _reconcile_chunk(chunk: str, parsed: list, registry: CharacterRegistry, active_emotions, corrections: dict):
    """Apply deterministic validation, punctuation normalization, grounding, and splitting."""
    items = []
    for raw_item in parsed:
        cleaned, issues = validate_segment(raw_item, allowed_emotions=active_emotions)
        if cleaned is None:
            continue

        fixed_text = normalize_punctuation(cleaned["text"])
        if fixed_text != cleaned["text"]:
            corrections["punctuation_normalized"] += 1
        corrections["emotion_synonyms_mapped"] += sum(
            1 for i in issues if i.startswith(_SYNONYM_PREFIX)
        )

        items.append({
            "speaker": cleaned["speaker"],
            "emotion": cleaned["emotion"],
            "text": fixed_text,
            "flagged": has_low_confidence_issue(issues),
        })

    grounding = ChunkGrounding(chunk)
    use_grounding = grounding.convention_is_reliable(
        [(it["speaker"], it["text"]) for it in items]
    )

    emitted = []
    chunk_speakers = []
    for it in items:
        speaker, emotion, seg_text = it["speaker"], it["emotion"], it["text"]

        if speaker != "narrator":
            pairs = grounding.reconcile(speaker, seg_text) if use_grounding else None
            if pairs is None:
                pairs = split_narration_tag_and_dialogue(speaker, seg_text)
        else:
            pairs = [(speaker, seg_text)]

        if len(pairs) > 1:
            corrections["dialogue_splits"] += 1
        elif speaker != "narrator" and pairs[0][0] == "narrator":
            corrections["narration_reattributed"] += 1

        for pair_speaker, pair_text in pairs:
            if pair_text.strip() in _DASH_ONLY_TEXTS:
                continue
            pair_emotion = "neutral" if pair_speaker == "narrator" else emotion
            emitted.append({
                "speaker": pair_speaker,
                "emotion": pair_emotion,
                "text": pair_text,
                "low_confidence": it["flagged"],
            })
            if pair_speaker != "narrator":
                chunk_speakers.append(pair_speaker)

    registry.register_many(chunk_speakers)
    return emitted


def _run_attribution(
    text: str,
    client,
    report,
    infer_genders: bool,
    emotions: list[str] | None = None,
    max_chunk_chars: int | None = None,
    checkpoint_path: Path | None = None,
) -> AttributionResult:
    active_emotions = list(emotions) if emotions else None
    if active_emotions and hasattr(client, "set_emotions"):
        client.set_emotions(active_emotions)

    report(0.0, "Connecting to Gemini API...")
    client.warm_up()

    if max_chunk_chars is not None:
        effective_chunk_chars = max_chunk_chars
    elif len(text) > config.LONG_DOC_THRESHOLD_CHARS and isinstance(client, LLMClient):
        effective_chunk_chars = config.LONG_DOC_CHUNK_CHARS
    else:
        effective_chunk_chars = config.MAX_CHUNK_CHARS

    chunks = chunk_text(text, max_chars=effective_chunk_chars)
    registry = CharacterRegistry()

    all_segments = []
    segment_id_counter = 0
    json_parse_failures = 0
    low_confidence_count = 0
    generation_aborts = 0
    chunks_split = 0

    corrections = {
        "dialogue_splits": 0,
        "narration_reattributed": 0,
        "punctuation_normalized": 0,
        "emotion_synonyms_mapped": 0,
    }

    digest = _text_digest(text, active_emotions, effective_chunk_chars)
    resumed_records = _load_checkpoint(checkpoint_path, digest) if checkpoint_path else []
    if checkpoint_path and not resumed_records:
        _init_checkpoint(checkpoint_path, digest)

    # Restore already-checkpointed chunks in order.
    unit_id = 0
    for rec in resumed_records:
        for seg in rec["segments"]:
            all_segments.append(AttributedSegment(
                segment_id=segment_id_counter,
                speaker=seg["speaker"],
                emotion=seg["emotion"],
                text=seg["text"],
                chunk_id=unit_id,
                low_confidence=bool(seg.get("low_confidence", False)),
            ))
            if seg.get("low_confidence"):
                low_confidence_count += 1
            segment_id_counter += 1
        registry.register_many(rec.get("speakers", []))
        for k, v in (rec.get("corrections") or {}).items():
            if k in corrections:
                corrections[k] += v
        if rec.get("parse_failure"):
            json_parse_failures += 1
        unit_id += 1

    work = [(c, 0) for c in chunks[len(resumed_records):]]
    idx = 0

    while idx < len(work):
        chunk, depth = work[idx]
        done_units = unit_id
        remaining_units = len(work) - idx
        total_est = max(1, done_units + remaining_units)
        report(0.9 * done_units / total_est, f"Analysing part {done_units + 1} of {total_est}...")

        client.on_progress = (
            lambda tokens, elapsed, d=done_units, tot=total_est: report(
                0.9 * d / tot,
                f"Analysing part {d + 1} of {tot}: {tokens} tokens "
                f"({tokens / max(elapsed, 1e-6):.1f}/s)",
            )
        )

        prompt = build_prompt(chunk, registry.prompt_fragment(), emotions=active_emotions)
        parsed, aborted = _generate(client, prompt)

        if aborted:
            generation_aborts += 1
            halves = split_chunk_in_two(chunk) if depth < MAX_SPLIT_DEPTH else None
            if halves:
                chunks_split += 1
                work[idx:idx + 1] = [(half, depth + 1) for half in halves]
                continue

        if parsed is None:
            if not aborted:
                json_parse_failures += 1
            emitted = [{
                "speaker": "narrator",
                "emotion": "neutral",
                "text": chunk,
                "low_confidence": True,
            }]
            chunk_corr = {}
            before_names = set(registry.known_names())
        else:
            before_corr = dict(corrections)
            before_names = set(registry.known_names())
            emitted = _reconcile_chunk(chunk, parsed, registry, active_emotions, corrections)
            chunk_corr = {k: corrections[k] - before_corr[k] for k in corrections}

        for seg in emitted:
            all_segments.append(AttributedSegment(
                segment_id=segment_id_counter,
                speaker=seg["speaker"],
                emotion=seg["emotion"],
                text=seg["text"],
                chunk_id=unit_id,
                low_confidence=seg["low_confidence"],
            ))
            if seg["low_confidence"]:
                low_confidence_count += 1
            segment_id_counter += 1

        if checkpoint_path is not None:
            new_speakers = [s["speaker"] for s in emitted if s["speaker"] != "narrator"]
            _append_checkpoint(checkpoint_path, {
                "segments": emitted,
                "speakers": new_speakers or [n for n in registry.known_names() if n not in before_names],
                "corrections": chunk_corr,
                "parse_failure": parsed is None and not aborted,
            })

        unit_id += 1
        idx += 1

    # Gender pass (pre-indexed for 200-page scale)
    names = registry.known_names()
    report(0.9, "Working out who is male or female...")
    genders, gender_stats = infer_character_genders(
        names,
        text,
        client=client,
        progress=lambda f, m: report(0.9 + 0.09 * f, m),
        use_model=infer_genders and config.INFER_GENDERS,
    )

    if checkpoint_path is not None and checkpoint_path.is_file():
        try:
            checkpoint_path.unlink()
        except OSError:
            pass

    report(1.0, "Done")

    diagnostic_summary = {
        "total_segments": len(all_segments),
        "unique_characters": len(names),
        "low_confidence_count": low_confidence_count,
        "json_parse_failures": json_parse_failures,
        "total_chunks": unit_id,
        "generation_aborts": generation_aborts,
        "chunks_split": chunks_split,
        "auto_corrections": corrections,
        "gender_stats": gender_stats,
        "provider": getattr(client, "provider_name", None),
        "model": getattr(client, "model_name", None),
    }

    return AttributionResult(
        segments=all_segments,
        character_registry=names,
        diagnostic_summary=diagnostic_summary,
        character_genders=genders,
    )
