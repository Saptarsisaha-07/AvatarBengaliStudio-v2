import json
import os

from layer3_prosody import annotate, ProsodyConfig, ProsodyResult
from layer3_prosody.rules import content_only

HERE = os.path.dirname(__file__)
FIX = os.path.join(HERE, "fixtures")


def _load():
    with open(os.path.join(FIX, "expected_attribution.json"), encoding="utf-8") as f:
        segs = json.load(f)
    with open(os.path.join(FIX, "multi_character_story.txt"), encoding="utf-8") as f:
        src = f.read()
    return segs, src


def seg(speaker, emotion, text, **kw):
    d = {"speaker": speaker, "emotion": emotion, "text": text}
    d.update(kw)
    return d


class _Obj:                      # stands in for AttributedSegment / AttributionResult
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ---- input shapes ----------------------------------------------------------

def test_accepts_plain_dicts():
    r = annotate([seg("narrator", "neutral", "বৃষ্টি পড়ছিল।")])
    assert r.chunks[0].tts_text == "বৃষ্টি পড়ছিল।"


def test_accepts_objects_and_result_wrapper():
    segs = [_Obj(segment_id=7, speaker="মিতা", emotion="joy", text="দারুণ!",
                 chunk_id=0, low_confidence=True)]
    r = annotate(_Obj(segments=segs, character_registry=["মিতা"], diagnostic_summary={}))
    c = r.chunks[0]
    assert (c.segment_id, c.speaker, c.emotion, c.low_confidence) == (7, "মিতা", "joy", True)


def test_empty_input_gives_empty_result():
    r = annotate([])
    assert r.chunks == [] and r.diagnostic_summary["total_chunks"] == 0


def test_blank_segment_is_skipped_and_counted():
    r = annotate([seg("narrator", "neutral", "   "), seg("narrator", "neutral", "এক।")])
    assert len(r.chunks) == 1 and r.diagnostic_summary["empty_segments_skipped"] == 1


# ---- chunking and pauses ---------------------------------------------------

def test_segment_with_several_sentences_becomes_several_chunks():
    r = annotate([seg("বাবা", "neutral", "না মা। তোমরা যাও। আমি থাকব।")],
                 config=ProsodyConfig(min_chunk_chars=0))
    assert [c.tts_text for c in r.chunks] == ["না মা।", "তোমরা যাও।", "আমি থাকব।"]
    assert {c.segment_id for c in r.chunks} == {0}
    assert [c.index for c in r.chunks] == [0, 1, 2]


def test_question_pause_and_flag():
    r = annotate([seg("মিতা", "neutral", "তুমি যাবে না?"), seg("narrator", "neutral", "সে চুপ।")])
    assert r.chunks[0].is_question and r.chunks[0].pause_reason == "question"


def test_ellipsis_gives_longer_pause_than_danda():
    r = annotate([seg("n", "neutral", "আমি… জানি।")])
    assert r.chunks[0].pause_reason == "ellipsis"
    cfg = ProsodyConfig()
    assert r.chunks[0].pause_after_ms == cfg.pause_ellipsis_ms
    assert cfg.pause_ellipsis_ms > cfg.pause_sentence_ms


def test_speaker_change_adds_to_the_pause():
    same = annotate([seg("narrator", "neutral", "এক।"), seg("narrator", "neutral", "দুই।")])
    diff = annotate([seg("narrator", "neutral", "এক।"), seg("মিতা", "neutral", "দুই।")])
    assert diff.chunks[0].pause_after_ms == same.chunks[0].pause_after_ms + ProsodyConfig().speaker_change_extra_ms
    assert diff.chunks[0].speaker_change_after and not same.chunks[0].speaker_change_after


def test_lead_in_comma_before_a_quote_is_a_short_beat():
    r = annotate([seg("narrator", "neutral", "মিতা আস্তে বলল,"), seg("মিতা", "neutral", "বাবা, যেয়ো না।")])
    assert r.chunks[0].pause_reason == "lead_in"
    assert r.chunks[0].pause_after_ms == ProsodyConfig().pause_lead_in_ms


def test_comma_with_same_speaker_next_is_not_a_lead_in():
    r = annotate([seg("narrator", "neutral", "সে এল,"), seg("narrator", "neutral", "তারপর গেল।")])
    assert r.chunks[0].pause_reason == "comma"


def test_last_chunk_gets_end_of_text_pause():
    r = annotate([seg("n", "neutral", "এক।"), seg("n", "neutral", "দুই।")])
    assert r.chunks[-1].pause_reason == "end_of_text"
    assert r.chunks[-1].pause_after_ms == ProsodyConfig().pause_end_ms
    assert not r.chunks[-1].speaker_change_after


def test_sad_pauses_are_longer_and_angry_shorter_than_neutral():
    def pause(emotion):
        return annotate([seg("x", emotion, "এক।"), seg("x", "neutral", "দুই।")]).chunks[0].pause_after_ms
    assert pause("sadness") > pause("neutral") > pause("anger")


def test_pauses_are_rounded_to_10ms():
    r = annotate(json.load(open(os.path.join(FIX, "expected_attribution.json"), encoding="utf-8")))
    assert all(c.pause_after_ms % 10 == 0 for c in r.chunks)


def test_unknown_emotion_becomes_neutral_and_low_confidence():
    r = annotate([seg("n", "ecstatic", "এক।")])
    assert r.chunks[0].emotion == "neutral" and r.chunks[0].low_confidence
    assert r.diagnostic_summary["emotions_coerced_to_neutral"] == 1


def test_missing_terminal_punctuation_gets_danda_in_tts_text_only():
    r = annotate([seg("n", "neutral", "সে চলে গেল"), seg("n", "neutral", "তারপর চুপ।")])
    assert r.chunks[0].text == "সে চলে গেল"
    assert r.chunks[0].tts_text == "সে চলে গেল।"
    assert r.chunks[0].pause_reason == "unterminated"
    assert r.diagnostic_summary["danda_appended_to_unterminated"] == 1


def test_long_sentence_is_cut_into_tts_sized_chunks():
    sentence = ", ".join(["এটি একটি বেশ লম্বা অংশ"] * 20) + "।"
    r = annotate([seg("n", "neutral", sentence)])
    assert len(r.chunks) > 1
    assert all(len(c.tts_text) <= ProsodyConfig().max_chunk_chars for c in r.chunks)
    assert content_only("".join(c.text for c in r.chunks)) == content_only(sentence)


def test_quotes_and_dash_removed_from_tts_text_but_not_from_text():
    r = annotate([seg("মিতা", "neutral", "— “বাবা, যাবে না?”")])
    assert r.chunks[0].tts_text == "বাবা, যাবে না?"
    assert "“" in r.chunks[0].text


def test_cjk_punctuation_is_repaired():
    r = annotate([seg("n", "neutral", "সে এল。 কী হলো？")],
                 config=ProsodyConfig(min_chunk_chars=0))
    merged = annotate([seg("n", "neutral", "সে এল。 কী হলো？")])
    assert merged.chunks[0].tts_text == "সে এল। কী হলো?" and merged.chunks[0].is_question
    assert len(r.chunks) == 2
    assert r.chunks[0].pause_reason == "sentence_end"
    assert r.chunks[0].is_question is False and r.chunks[1].is_question is True


# ---- paragraph detection via the source text ---------------------------------

def test_paragraph_break_found_through_source_alignment():
    segs = [seg("n", "neutral", "প্রথম অনুচ্ছেদ।"), seg("n", "neutral", "দ্বিতীয় অনুচ্ছেদ।"),
            seg("n", "neutral", "তৃতীয় অনুচ্ছেদ।")]
    src = "প্রথম অনুচ্ছেদ। দ্বিতীয় অনুচ্ছেদ।\n\nতৃতীয় অনুচ্ছেদ।"
    r = annotate(segs, source_text=src)
    assert r.chunks[0].pause_reason == "sentence_end"
    assert r.chunks[1].pause_reason == "paragraph_break"
    assert r.chunks[1].pause_after_ms == ProsodyConfig().pause_paragraph_ms
    assert r.diagnostic_summary["paragraph_alignment"]["segments_located"] == 3


def test_without_source_there_is_no_paragraph_pause():
    segs = [seg("n", "neutral", "এক।"), seg("n", "neutral", "দুই।")]
    r = annotate(segs)
    assert r.diagnostic_summary["paragraph_alignment"]["used"] is False
    assert all(c.pause_reason != "paragraph_break" for c in r.chunks)


def test_line_break_before_dialogue_found_through_source_alignment():
    segs = [seg("n", "neutral", "এক।"), seg("n", "neutral", "দুই।")]
    r = annotate(segs, source_text="এক।\n— দুই।")
    assert r.chunks[0].pause_reason == "line_break"


def test_soft_wrap_newline_in_source_is_not_a_pause():
    segs = [seg("n", "neutral", "এক।"), seg("n", "neutral", "দুই।")]
    r = annotate(segs, source_text="এক।\nদুই।")          # default "auto"
    assert r.chunks[0].pause_reason == "sentence_end"


def test_always_mode_makes_every_newline_a_line_break():
    segs = [seg("n", "neutral", "এক।"), seg("n", "neutral", "দুই।")]
    r = annotate(segs, source_text="এক।\nদুই।", config=ProsodyConfig(line_break_mode="always"))
    assert r.chunks[0].pause_reason == "line_break"


def test_wrapped_pdf_text_is_not_chopped_at_the_margin():
    text = "সবাই মুখ চাওয়া-চাওয়ি করছিল, দীন পুরুত বললে,\nআমরাও উঠি, আর কি হবে?"
    r = annotate([seg("narrator", "neutral", text)], source_text=text)
    assert len(r.chunks) == 1
    assert r.chunks[0].tts_text.endswith("হবে?")


def test_alignment_survives_a_paraphrased_segment():
    segs = [seg("n", "neutral", "প্রথম লাইন।"),
            seg("n", "neutral", "এটি সম্পূর্ণ অন্য কথা।"),   # not in the source
            seg("n", "neutral", "তৃতীয় লাইন।"), seg("n", "neutral", "শেষ।")]
    src = "প্রথম লাইন।\n\nআসল দ্বিতীয় বাক্য।\n\nতৃতীয় লাইন।\n\nশেষ।"
    r = annotate(segs, source_text=src)
    a = r.diagnostic_summary["paragraph_alignment"]
    assert a["segments_located"] == 3 and a["segments_not_located"] == 1
    assert r.chunks[2].pause_reason == "paragraph_break"      # still found


def test_paragraph_break_does_not_override_lead_in_but_line_break_does_not_either():
    segs = [seg("narrator", "neutral", "মিতা বলল,"), seg("মিতা", "neutral", "না।")]
    r = annotate(segs, source_text="মিতা বলল,\n— না।")
    assert r.chunks[0].pause_reason == "lead_in"


def test_paragraph_break_is_not_padded_with_speaker_change():
    segs = [seg("মিতা", "neutral", "এক।"), seg("বাবা", "neutral", "দুই।")]
    r = annotate(segs, source_text="এক।\n\nদুই।")
    assert r.chunks[0].pause_after_ms == ProsodyConfig().pause_paragraph_ms


# ---- the whole fixture -----------------------------------------------------

def test_no_text_is_lost_on_the_l2_fixture():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    assert content_only("".join(c.text for c in r.chunks)) == content_only("".join(s["text"] for s in segs))


def test_fixture_chunks_are_ordered_gapless_and_clean():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    assert [c.index for c in r.chunks] == list(range(len(r.chunks)))
    assert all(c.tts_text.strip() for c in r.chunks)
    assert not any(q in c.tts_text for c in r.chunks for q in "“”‘’\"")
    assert r.diagnostic_summary["paragraph_alignment"]["segments_not_located"] == 0
    assert r.chunks[-1].pause_reason == "end_of_text"


def test_fixture_dialogue_turn_pauses_are_not_sluggish():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    assert max(c.pause_after_ms for c in r.chunks) <= 1100


def test_deterministic():
    segs, src = _load()
    assert annotate(segs, source_text=src).to_json() == annotate(segs, source_text=src).to_json()


def test_json_round_trip_keeps_bengali_readable():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    js = r.to_json()
    assert "বাইরে" in js                       # not \u-escaped
    back = ProsodyResult.from_dict(json.loads(js))
    assert back.chunks == r.chunks


def test_custom_config_changes_the_pauses():
    cfg = ProsodyConfig(pause_sentence_ms=1000)
    r = annotate([seg("n", "neutral", "এক।"), seg("n", "neutral", "দুই।")], config=cfg)
    assert r.chunks[0].pause_after_ms == 1000


def test_real_layer1_output_keeps_every_letter_and_is_not_chopped():
    # Layer 1's output is hard-wrapped mid-sentence (see README, "A single
    # newline is usually NOT a pause").
    import re
    with open(os.path.join(FIX, "l1_sample_extracted.txt"), encoding="utf-8") as f:
        src = f.read()
    paras = [p.strip() for p in re.split(r"\n\s*\n", src) if p.strip()]
    r = annotate([seg("narrator", "neutral", p) for p in paras], source_text=src)
    assert content_only("".join(c.text for c in r.chunks)) == content_only("".join(paras))
    assert r.diagnostic_summary["longest_chunk_chars"] <= ProsodyConfig().max_chunk_chars
    assert r.diagnostic_summary["pause_reason_counts"].get("line_break", 0) < 6
    assert r.diagnostic_summary["total_chunks"] < 50


# ---- joining with Layer 4 by segment_id --------------------------------------

def test_split_segment_pieces_share_segment_id_and_get_sub_index():
    r = annotate([_Obj(segment_id=12, speaker="বাবা", emotion="sadness",
                       text="না মা। তোমরা যাও। আমি থাকব।"),
                  _Obj(segment_id=13, speaker="narrator", emotion="neutral", text="সে চুপ।")],
                 config=ProsodyConfig(min_chunk_chars=0))
    first = [c for c in r.chunks if c.segment_id == 12]
    assert [(c.sub_index, c.sub_count) for c in first] == [(0, 3), (1, 3), (2, 3)]
    assert all(c.speaker == "বাবা" and c.emotion == "sadness" for c in first)
    last = [c for c in r.chunks if c.segment_id == 13]
    assert [(c.sub_index, c.sub_count) for c in last] == [(0, 1)]


def test_segment_id_and_sub_index_is_a_unique_key():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    keys = [(c.segment_id, c.sub_index) for c in r.chunks]
    assert len(keys) == len(set(keys))


def test_by_segment_joins_on_segment_id_in_order():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    grouped = r.by_segment()
    assert list(grouped) == sorted(grouped)            # segment order kept
    assert sum(len(v) for v in grouped.values()) == len(r.chunks)
    for sid, chunks in grouped.items():
        assert [c.sub_index for c in chunks] == list(range(len(chunks)))
        assert len({c.speaker for c in chunks}) == 1   # one voice per segment


def test_speaker_and_emotion_match_layer2_for_every_segment():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    for sid, chunks in r.by_segment().items():
        assert all(c.speaker == segs[sid]["speaker"] for c in chunks)
        assert all(c.emotion == segs[sid]["emotion"] for c in chunks)


# ---- mixed Bengali-English, glued danda, short chunks ---------------------------

def test_mixed_bengali_english_text_splits_at_english_full_stops():
    r = annotate([seg("narrator", "neutral", "সে বলল, I love books. তারপর সে হাসল। Then he left. শেষ।")],
                 config=ProsodyConfig(min_chunk_chars=0))
    assert [c.tts_text for c in r.chunks] == [
        "সে বলল, I love books.", "তারপর সে হাসল।", "Then he left.", "শেষ।"]
    assert r.chunks[0].pause_reason == "sentence_end"


def test_glued_danda_splits_end_to_end():
    r = annotate([seg("n", "neutral", "বৃষ্টি থামল না।তারপর রাত নামল।")],
                 config=ProsodyConfig(min_chunk_chars=0))
    assert [c.tts_text for c in r.chunks] == ["বৃষ্টি থামল না।", "তারপর রাত নামল।"]


def test_short_chunks_are_merged_inside_a_segment_and_counted():
    r = annotate([seg("বাবা", "sadness", "না মা। তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।"),
                  seg("narrator", "neutral", "সে চুপ করে রইল।")])
    assert [c.tts_text for c in r.chunks][0] == "না মা। তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।"
    assert r.chunks[0].sub_count == 1
    assert r.diagnostic_summary["short_chunks_merged"] == 1


def test_short_chunks_are_never_merged_across_segments():
    r = annotate([seg("বাবা", "neutral", "না।"), seg("মিতা", "neutral", "যাও।")])
    assert [c.tts_text for c in r.chunks] == ["না।", "যাও।"]
    assert [c.speaker for c in r.chunks] == ["বাবা", "মিতা"]
    assert r.diagnostic_summary["short_chunks_remaining"] == 2     # reported, not hidden


def test_hesitation_pause_survives_merging():
    r = annotate([seg("n", "neutral", "আমি… আমি জানি না, সত্যিই জানি না।")])
    assert r.chunks[0].tts_text == "আমি…"
    assert r.chunks[0].pause_reason == "ellipsis"


def test_merging_still_loses_no_letters_on_both_real_inputs():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    assert content_only("".join(c.text for c in r.chunks)) == content_only("".join(s["text"] for s in segs))
    assert r.diagnostic_summary["short_chunks_merged"] > 0
    assert all(len(c.tts_text) <= ProsodyConfig().max_chunk_chars for c in r.chunks)


# ---- review lists, merged-away pauses, pace counts ---------------------------------

def test_merging_the_users_example_collapses_to_one_chunk_and_reports_the_lost_pauses():
    r = annotate([seg("n", "neutral", "না। হ্যাঁ। আচ্ছা। ঠিক আছে।"), seg("n", "neutral", "তারপর সে চুপ করে রইল।")])
    assert r.chunks[0].tts_text == "না। হ্যাঁ। আচ্ছা। ঠিক আছে।"
    d = r.diagnostic_summary
    assert d["merged_away_pause_ms"] == 3 * ProsodyConfig().pause_sentence_ms   # 3 x 500 ms
    assert d["review"]["merged_chunks"] == [0]


def test_turning_merging_off_keeps_every_tuned_pause():
    r = annotate([seg("n", "neutral", "না। হ্যাঁ। আচ্ছা। ঠিক আছে।"), seg("n", "neutral", "তারপর সে চুপ।")],
                 config=ProsodyConfig(min_chunk_chars=0))
    assert [c.tts_text for c in r.chunks][:4] == ["না।", "হ্যাঁ।", "আচ্ছা।", "ঠিক আছে।"]
    assert [c.pause_after_ms for c in r.chunks][:3] == [500, 500, 500]
    assert r.diagnostic_summary["merged_away_pause_ms"] == 0
    assert r.diagnostic_summary["review"]["merged_chunks"] == []


def test_review_lists_point_at_the_chunks_to_listen_to():
    r = annotate([seg("n", "neutral", "সে বলল, I love books. তারপর সে অনেকক্ষণ চুপ করে রইল।"),
                  seg("বাবা", "neutral", "কী?"),
                  seg("n", "neutral", "আমি… আমি জানি না, সত্যিই জানি না।")])
    rev = r.diagnostic_summary["review"]
    assert rev["latin_script_chunks"] == [0]
    assert rev["short_chunks"] == [i for i, c in enumerate(r.chunks) if len(c.tts_text) < 12]
    assert any(r.chunks[i].tts_text == "কী?" for i in rev["short_chunks"])
    assert all("…" in r.chunks[i].tts_text for i in rev["ellipsis_chunks"]) and rev["ellipsis_chunks"]


def test_fixture_review_names_the_one_remaining_short_chunk():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    idx = r.diagnostic_summary["review"]["short_chunks"]
    assert [r.chunks[i].tts_text for i in idx] == ["কী কথা?"]


def test_pace_counts_add_up():
    segs, src = _load()
    r = annotate(segs, source_text=src)
    assert sum(r.diagnostic_summary["pace_counts"].values()) == len(r.chunks)


def test_cli_min_chunk_chars_flag_changes_the_chunking(tmp_path=None):
    import io, contextlib, tempfile
    from layer3_prosody.__main__ import main
    d = tempfile.mkdtemp()
    path = os.path.join(d, "a.json")
    json.dump([seg("n", "neutral", "না। হ্যাঁ। আচ্ছা। ঠিক আছে।"), seg("n", "neutral", "তারপর সে চুপ।")],
              open(path, "w", encoding="utf-8"), ensure_ascii=False)
    def chunks(*extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main([path, *extra])
        return buf.getvalue().count("[")      # one "[reason]" per printed chunk
    assert chunks("--min-chunk-chars", "0") > chunks()


def test_extended_14_emotions_are_preserved():
    extended = ["sarcasm", "tension", "whisper", "affection", "worry", "nostalgia", "pleading"]
    segs = [seg("মিতা", emo, f"বাক্য {i}।") for i, emo in enumerate(extended)]
    r = annotate(segs)
    assert [c.emotion for c in r.chunks] == extended
    assert r.diagnostic_summary["emotions_coerced_to_neutral"] == 0
    assert r.diagnostic_summary["low_confidence_chunks"] == 0


def test_consecutive_sentences_packed_within_same_segment():
    text = "প্রথম বাক্য এখানে বেশ বড়। দ্বিতীয় বাক্যও এখানে আছে। তৃতীয় বাক্যও সাথে যুক্ত।"
    packed = annotate([seg("narrator", "neutral", text)])
    unpacked = annotate([seg("narrator", "neutral", text)], config=ProsodyConfig(min_chunk_chars=0))
    assert len(unpacked.chunks) == 3
    assert len(packed.chunks) == 1
    assert packed.chunks[0].tts_text == text


def test_punctuation_only_paragraph_never_produces_empty_tts_text():
    r = annotate([seg("narrator", "neutral", "”\n\nপাঁচ বন্ধু হাসতে হাসতে বেরিয়ে গেল।")])
    assert len(r.chunks) == 1
    assert r.chunks[0].tts_text == "পাঁচ বন্ধু হাসতে হাসতে বেরিয়ে গেল।"
    assert r.chunks[0].sub_index == 0
    assert r.chunks[0].sub_count == 1
