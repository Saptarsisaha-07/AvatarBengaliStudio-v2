from layer3_prosody.config import ProsodyConfig
from layer3_prosody.rules import (
    terminal_kind, split_sentences, split_long, split_segment, clean_for_tts,
    pace_for, base_pause, content_only, normalize_punctuation,
)

CFG = ProsodyConfig()


# ---- terminal_kind ---------------------------------------------------------

def test_terminal_kinds():
    assert terminal_kind("আমি যাচ্ছি।") == "danda"
    assert terminal_kind("কী বলছিস?") == "question"
    assert terminal_kind("থামো!") == "exclaim"
    assert terminal_kind("তাহলে…") == "ellipsis"
    assert terminal_kind("তাহলে……") == "ellipsis"
    assert terminal_kind("তাহলে...") == "ellipsis"
    assert terminal_kind("আমি—") == "dash"
    assert terminal_kind("সে বলল,") == "comma"
    assert terminal_kind("সে বলল:") == "semicolon"
    assert terminal_kind("আমি জানি না") == "none"
    assert terminal_kind("ছন্দ॥") == "double_danda"


def test_terminal_kind_sees_through_closing_quotes():
    assert terminal_kind("“না।”") == "danda"
    assert terminal_kind("দেখছি……’") == "ellipsis"
    assert terminal_kind("“কী?”") == "question"


def test_terminal_kind_maps_cjk_punctuation():
    assert terminal_kind("আমি যাচ্ছি。") == "danda"
    assert terminal_kind("কী বলছিস？") == "question"


def test_pause_ordering_is_sensible():
    p = lambda k: base_pause(k, CFG)[0]
    assert p("ellipsis") > p("danda") > p("comma")
    assert p("question") >= p("danda")
    assert p("double_danda") > p("danda")


# ---- splitting -------------------------------------------------------------

def test_split_sentences_basic():
    s = "প্রথম বাক্য। দ্বিতীয় বাক্য! তৃতীয় বাক্য?"
    assert split_sentences(s) == ["প্রথম বাক্য।", "দ্বিতীয় বাক্য!", "তৃতীয় বাক্য?"]


def test_split_sentences_keeps_closing_quote_with_sentence():
    s = "“যাও।” সে চলে গেল।"
    assert split_sentences(s) == ["“যাও।”", "সে চলে গেল।"]


def test_sentence_end_glued_to_a_dash_still_splits():
    assert split_sentences("কি করে?— রাম হাসল।") == ["কি করে?", "— রাম হাসল।"]


def test_split_sentences_splits_on_mid_ellipsis_hesitation():
    s = "আমি… আমি জানি না।"
    assert split_sentences(s) == ["আমি…", "আমি জানি না।"]


def test_split_sentences_keeps_run_of_marks_together():
    assert split_sentences("সত্যি?! না।") == ["সত্যি?!", "না।"]
    assert split_sentences("তাহলে…… যাই।") == ["তাহলে……", "যাই।"]


def test_punctuation_only_piece_is_glued_not_lost():
    out = split_sentences("সে চলে গেল। …")
    assert len(out) == 1 and out[0].startswith("সে চলে গেল।") and out[0].endswith("…")


def test_punctuation_only_at_start_goes_to_next_sentence():
    out = split_sentences("— আমি আসছি।")
    assert len(out) == 1 and "আমি আসছি।" in out[0]


def test_lone_punctuation_line_never_yields_empty_result():
    assert split_sentences("…") == ["…"]
    assert split_sentences("   ") == []


def test_split_long_prefers_clause_punctuation():
    clause = "এটি একটি বেশ লম্বা অংশ"
    sentence = ", ".join([clause] * 6) + "।"
    parts = split_long(sentence, 60)
    assert len(parts) > 1
    assert all(len(t) <= 60 for t, _ in parts)
    assert not any(forced for _, forced in parts)      # clauses were enough
    assert content_only("".join(t for t, _ in parts)) == content_only(sentence)


def test_split_long_forced_cut_only_when_no_punctuation():
    sentence = " ".join(["শব্দ"] * 60) + "।"
    parts = split_long(sentence, 50)
    assert all(len(t) <= 50 for t, _ in parts)
    assert any(forced for _, forced in parts)
    assert content_only("".join(t for t, _ in parts)) == content_only(sentence)


def test_split_long_leaves_short_sentence_alone():
    assert split_long("ছোট বাক্য।", 200) == [("ছোট বাক্য।", False)]


def test_split_segment_honours_paragraph_and_line_breaks_in_always_mode():
    text = "এক।\n\nদুই।\nতিন।"
    pieces = split_segment(text, 200, line_mode="always")
    assert [(p.raw, p.struct) for p in pieces] == [
        ("এক।", "paragraph"), ("দুই।", "line"), ("তিন।", ""),
    ]


def test_auto_mode_treats_a_wrapped_line_as_one_sentence():
    # a PDF wrapped this sentence at the margin -- it must not be cut there
    text = "সবাই মুখ চাওয়া-চাওয়ি করছিল, দীন পুরুত বললে,\nআমরাও উঠি, আর কি হবে?"
    pieces = split_segment(text, 200)
    assert len(pieces) == 1
    assert pieces[0].raw == "সবাই মুখ চাওয়া-চাওয়ি করছিল, দীন পুরুত বললে, আমরাও উঠি, আর কি হবে?"


def test_auto_mode_keeps_a_newline_before_a_dialogue_dash():
    text = "বাবা হাসলেন।\n— না মা।"
    pieces = split_segment(text, 200)
    assert [(p.raw, p.struct) for p in pieces] == [("বাবা হাসলেন।", "line"), ("— না মা।", "")]


def test_auto_mode_keeps_a_newline_before_an_opening_quote():
    pieces = split_segment("সে বলল।\n“যাও।”", 200)
    assert pieces[0].struct == "line"


def test_never_mode_joins_everything_but_keeps_paragraphs():
    pieces = split_segment("এক।\n— দুই।\n\nতিন।", 200, line_mode="never")
    assert [(p.raw, p.struct) for p in pieces] == [
        ("এক।", ""), ("— দুই।", "paragraph"), ("তিন।", ""),
    ]


def test_soft_wrap_join_loses_no_letters():
    text = "প্রথম অংশ\nদ্বিতীয় অংশ\nতৃতীয় অংশ।"
    pieces = split_segment(text, 200)
    assert content_only("".join(p.raw for p in pieces)) == content_only(text)


# ---- clean_for_tts ---------------------------------------------------------

def test_quotes_are_removed_words_kept():
    assert clean_for_tts("“কী বলছিস?”", CFG) == "কী বলছিস?"
    assert clean_for_tts('"না।"', CFG) == "না।"
    assert clean_for_tts("‘যাও’ বলল সে।", CFG) == "যাও বলল সে।"


def test_leading_dialogue_dash_removed():
    assert clean_for_tts("— বাবা, তুমি যাবে না?", CFG) == "বাবা, তুমি যাবে না?"


def test_trailing_dash_becomes_ellipsis():
    assert clean_for_tts("আমি—", CFG) == "আমি…"


def test_ellipsis_runs_collapse_to_one():
    assert clean_for_tts("দেখছি……’", CFG) == "দেখছি…"
    assert clean_for_tts("ও… …", CFG) == "ও…"
    assert clean_for_tts("তাহলে...", CFG) == "তাহলে…"


def test_space_before_punctuation_removed():
    assert clean_for_tts("কী হলো ?", CFG) == "কী হলো?"
    assert clean_for_tts("সে এল ।", CFG) == "সে এল।"


def test_danda_appended_only_when_unterminated():
    assert clean_for_tts("আমি জানি না", CFG) == "আমি জানি না।"
    assert clean_for_tts("সে বলল,", CFG) == "সে বলল,"
    assert clean_for_tts("থামো!", CFG) == "থামো!"
    off = ProsodyConfig(append_danda_if_unterminated=False)
    assert clean_for_tts("আমি জানি না", off) == "আমি জানি না"


def test_english_apostrophe_survives_only_inside_words():
    assert clean_for_tts("don't go", ProsodyConfig(append_danda_if_unterminated=False)) == "don't go"
    assert "'" not in clean_for_tts("'যাও'", CFG)


def test_cleaning_never_changes_the_words():
    raw = "“আমি—” সে থেমে গেল……"
    assert content_only(clean_for_tts(raw, CFG)) == content_only(raw)


# ---- pace ------------------------------------------------------------------

def test_pace_labels_follow_emotion():
    assert pace_for("sadness", "মিতা", "danda", CFG)[0] == "slow"
    assert pace_for("anger", "রাহুল", "danda", CFG)[0] == "fast"
    assert pace_for("neutral", "মিতা", "danda", CFG)[0] == "moderate"


def test_narrator_emotion_is_damped():
    _, char = pace_for("anger", "রাহুল", "danda", CFG)
    _, narr = pace_for("anger", "narrator", "danda", CFG)
    assert 1.0 < narr < char


def test_ellipsis_slows_and_exclamation_speeds_up():
    assert pace_for("neutral", "x", "ellipsis", CFG)[1] < 1.0
    assert pace_for("neutral", "x", "exclaim", CFG)[1] > 1.0


def test_pace_is_clamped():
    cfg = ProsodyConfig(emotion_pace={"anger": 9.0})
    assert pace_for("anger", "x", "danda", cfg)[1] == cfg.pace_max


def test_normalize_punctuation():
    assert normalize_punctuation("আমি。কী？") == "আমি।কী?"


# ---- English full stops -----------------------------------------------------

def test_english_full_stop_ends_a_sentence():
    assert split_sentences("I love books. আমি বই পড়ি।") == ["I love books.", "আমি বই পড়ি।"]
    assert split_sentences("It rained. The road was wet.") == ["It rained.", "The road was wet."]


def test_english_full_stop_after_bengali_word_splits_when_next_starts_a_sentence():
    # OCR often reads a danda as '.'
    assert split_sentences("আমি জানি. তুমি যাও।") == ["আমি জানি.", "তুমি যাও।"]


def test_abbreviations_initials_and_numbers_do_not_split():
    assert split_sentences("Dr. Smith came. He left.") == ["Dr. Smith came.", "He left."]
    assert split_sentences("A. B. Roy spoke.") == ["A. B. Roy spoke."]
    assert split_sentences("Item 1. Apples are red.") == ["Item 1. Apples are red."]
    assert split_sentences("Rs. 500 লাগবে।") == ["Rs. 500 লাগবে।"]


def test_full_stop_before_lowercase_and_decimals_do_not_split():
    assert split_sentences("we met at 3.5 km. and left") == ["we met at 3.5 km. and left"]


def test_english_ellipsis_dots_are_not_treated_as_full_stops():
    assert split_sentences("Well... I think so.") == ["Well...", "I think so."]


def test_terminal_kind_treats_a_full_stop_as_sentence_end():
    assert terminal_kind("It is done.") == "danda"
    assert terminal_kind("It is done...") == "ellipsis"


# ---- danda glued to the next word --------------------------------------------

def test_danda_with_no_space_after_it_splits():
    assert split_sentences("না।তারপর সে গেল।") == ["না।", "তারপর সে গেল।"]
    assert split_sentences("কী?বলো।") == ["কী?", "বলো।"]
    assert split_sentences("যাও!আর ফিরো না।") == ["যাও!", "আর ফিরো না।"]


def test_danda_split_keeps_closing_quote_and_loses_no_letters():
    s = "“না।”তারপর সে গেল।"
    out = split_sentences(s)
    assert out[0] == "“না।”"
    assert content_only("".join(out)) == content_only(s)


def test_question_mark_glued_to_latin_text_is_not_cut():
    assert split_sentences("see a.com/?id=1 now") == ["see a.com/?id=1 now"]


# ---- merging short chunks -----------------------------------------------------

from layer3_prosody.rules import merge_short_pieces, Piece


def _pieces(*raws, **structs):
    return [Piece(raw=r, struct=structs.get(str(i), "")) for i, r in enumerate(raws)]


def test_short_piece_merges_into_the_next():
    out, n = merge_short_pieces(_pieces("না মা।", "তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।"), CFG)
    assert [p.raw for p in out] == ["না মা। তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।"] and n == 1


def test_short_last_piece_merges_into_the_previous():
    out, n = merge_short_pieces(_pieces("আমি আজ বাজারে গিয়েছিলাম সকালে।", "হ্যাঁ।"), CFG)
    assert len(out) == 1 and out[0].raw.endswith("হ্যাঁ।") and n == 1


def test_a_chain_of_short_pieces_collapses():
    out, _ = merge_short_pieces(_pieces("না মা।", "যাও।", "ঠিক আছে।"), CFG)
    assert len(out) == 1


def test_merge_keeps_the_pause_structure_of_the_last_piece():
    out, _ = merge_short_pieces(_pieces("না মা।", "তোমরা শহরে গিয়ে নিজের জীবন গুছিয়ে নাও।", **{"1": "paragraph"}), CFG)
    assert len(out) == 1 and out[0].struct == "paragraph"


def test_no_merge_across_a_paragraph_or_line_break():
    out, n = merge_short_pieces(_pieces("না।", "তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।", **{"0": "paragraph"}), CFG)
    assert len(out) == 2 and n == 0


def test_no_merge_across_ellipsis_or_dash():
    out, n = merge_short_pieces(_pieces("আমি…", "আমি জানি না, সত্যিই জানি না।"), CFG)
    assert len(out) == 2 and n == 0
    out, n = merge_short_pieces(_pieces("আমি—", "আমি জানি না, সত্যিই জানি না।"), CFG)
    assert len(out) == 2 and n == 0


def test_merge_never_exceeds_max_chunk_chars():
    cfg = ProsodyConfig(max_chunk_chars=20)
    out, n = merge_short_pieces(_pieces("না মা।", "এটি একটি বেশ লম্বা বাক্য।"), cfg)
    assert len(out) == 2 and n == 0


def test_merge_can_be_turned_off():
    out, n = merge_short_pieces(_pieces("না মা।", "যাও।"), ProsodyConfig(min_chunk_chars=0))
    assert len(out) == 2 and n == 0


def test_merge_loses_no_letters():
    raws = ("না মা।", "যাও।", "ঠিক আছে।", "তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।")
    out, _ = merge_short_pieces(_pieces(*raws), CFG)
    assert content_only("".join(p.raw for p in out)) == content_only("".join(raws))
