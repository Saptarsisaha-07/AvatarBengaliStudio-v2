from layer2_attribution.source_grounding import (
    ChunkGrounding, normalize_punctuation, NARRATION, DIALOGUE, DELIMITER, _compute_flags,
)

LQ, RQ = "\u201c", "\u201d"   # “ ”


# ---------------------------------------------------------------- punctuation
def test_cjk_punctuation_is_mapped_back():
    assert normalize_punctuation("রাম চাবিটা নিয়ে বাক্সটা খুলল\u3002") == "রাম চাবিটা নিয়ে বাক্সটা খুলল।"
    assert normalize_punctuation("কী লেখা আছে\uff1f") == "কী লেখা আছে?"
    assert normalize_punctuation("থামো\uff01") == "থামো!"


def test_normal_bengali_punctuation_is_untouched():
    text = "আমি যাব। তুমি কি আসবে? হ্যাঁ, অবশ্যই!"
    assert normalize_punctuation(text) == text


# ------------------------------------------------------------------ flag map
def test_flags_mark_quoted_text_as_dialogue_and_quotes_as_delimiters():
    t = f"রাম বলল, {LQ}চলো{RQ} আর হাসল।"
    flags = _compute_flags(t)
    assert flags[t.index(LQ)] == DELIMITER
    assert flags[t.index(RQ)] == DELIMITER
    assert flags[t.index("চ")] == DIALOGUE
    assert flags[t.index("রাম")] == NARRATION
    assert flags[t.index("হাসল")] == NARRATION


def test_dash_led_line_is_dialogue():
    t = "বাবা হাসলেন।\n— না মা, আমার এখানে থাকা দরকার।\nমিতা চুপ করে রইল।"
    flags = _compute_flags(t)
    assert flags[t.index("না মা")] == DIALOGUE
    assert flags[t.index("বাবা")] == NARRATION
    assert flags[t.index("মিতা")] == NARRATION


def test_mid_line_dash_is_not_dialogue():
    t = f"রাম বলল, {LQ}লেখা আছে—যেদিন সবাই আসবে{RQ}"
    flags = _compute_flags(t)
    # the em dash sits INSIDE the quote, which is dialogue anyway -- but a
    # dash in plain narration must never start a dialogue span:
    narration = "সে কাগজটা দেখল—তারপর হাসল।"
    assert DIALOGUE not in _compute_flags(narration)


def test_unterminated_quote_is_lenient_toward_dialogue():
    """The chunker can cut a paragraph mid-quote. The dangerous error is
    marking real dialogue as narration, so the rest of the chunk stays dialogue."""
    t = f"রাম বলল, {LQ}আমি জানি না কী হবে"
    flags = _compute_flags(t)
    assert flags[t.index("আমি")] == DIALOGUE


def test_dangling_closing_quote_makes_the_preceding_text_dialogue():
    t = f"তুমি এসো, আমরা অপেক্ষা করছি{RQ} সে বলল।"
    flags = _compute_flags(t)
    assert flags[t.index("তুমি")] == DIALOGUE
    assert flags[t.index("সে বলল")] == NARRATION


# ------------------------------------------------------------- the real cases
def test_row_11_narration_sentence_then_quote_is_split():
    """Real failure: 'সোহা অবাক হয়ে ... গেল। “কী বলছিস? কোথায়?”' came back as
    ONE segment, all attributed to সোহা."""
    chunk = f"সোহা অবাক হয়ে তার কাছে এগিয়ে গেল। {LQ}কী বলছিস? কোথায়?{RQ}"
    g = ChunkGrounding(chunk)
    result = g.reconcile("সোহা", f"সোহা অবাক হয়ে তার কাছে এগিয়ে গেল। {LQ}কী বলছিস? কোথায়?{RQ}")
    assert result == [
        ("narrator", "সোহা অবাক হয়ে তার কাছে এগিয়ে গেল।"),
        ("সোহা", "কী বলছিস? কোথায়?"),
    ]


def test_rows_14_17_32_34_pure_narration_goes_to_narrator():
    chunk = (
        f"মিতা হেসে বলল, {LQ}চলো যাই।{RQ}\n"
        "রাম হাত দিয়ে মাটি সরাতেই একটা ছোট লোহার বাক্স বেরিয়ে এল। বাক্সটার ওপর ধুলো জমে ছিল।\n"
        "রাম বাক্সটা হাতে নিয়ে কিছুক্ষণ চুপ করে থাকল।\n"
        "সে কাগজটা খুলে পড়ে হেসে ফেলল।"
    )
    g = ChunkGrounding(chunk)
    for narration in [
        "রাম হাত দিয়ে মাটি সরাতেই একটা ছোট লোহার বাক্স বেরিয়ে এল। বাক্সটার ওপর ধুলো জমে ছিল।",
        "রাম বাক্সটা হাতে নিয়ে কিছুক্ষণ চুপ করে থাকল।",
        "সে কাগজটা খুলে পড়ে হেসে ফেলল।",
    ]:
        result = g.reconcile("রাম", narration)
        assert result == [("narrator", narration)], narration


def test_genuine_dialogue_stays_with_the_character():
    """The case a naive 'no quotes => narrator' rule would break: the
    model correctly stripped the quote marks, but it IS dialogue."""
    chunk = f"মিতা বলল, {LQ}এটা কি আমাদের সেই বাক্সটা?{RQ}"
    g = ChunkGrounding(chunk)
    assert g.reconcile("মিতা", "এটা কি আমাদের সেই বাক্সটা?") == [("মিতা", "এটা কি আমাদের সেই বাক্সটা?")]


def test_tag_dialogue_and_trailing_narration_split_three_ways():
    chunk = f"রিয়া উঠে দাঁড়িয়ে বলল, {LQ}ওই যে, আমাদের ট্রেন এসে গেছে!{RQ} পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।"
    g = ChunkGrounding(chunk)
    assert g.reconcile("রিয়া", chunk) == [
        ("narrator", "রিয়া উঠে দাঁড়িয়ে বলল,"),
        ("রিয়া", "ওই যে, আমাদের ট্রেন এসে গেছে!"),
        ("narrator", "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।"),
    ]


def test_dialogue_text_is_restored_from_the_source_not_the_models_variant():
    """The model's copy had CJK punctuation; the source slice is exact."""
    chunk = f"রাম বলল, {LQ}হ্যাঁ… হ্যাঁ মনে হচ্ছে এটাই।{RQ}"
    g = ChunkGrounding(chunk)
    result = g.reconcile("রাম", "হ্যাঁ… হ্যাঁ মনে হচ্ছে এটাই\u3002")
    assert result == [("রাম", "হ্যাঁ… হ্যাঁ মনে হচ্ছে এটাই।")]


def test_dash_style_dialogue_is_kept_and_narration_is_reassigned():
    chunk = ("বাবা কিছুক্ষণ চুপ করে থেকে মৃদু হাসলেন।\n"
             "— না মা। তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।\n"
             "বাবা মাথা নিচু করলেন।")
    g = ChunkGrounding(chunk)
    assert g.reconcile("বাবা", "না মা। তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।") == [
        ("বাবা", "না মা। তোমরা শহরে গিয়ে নিজের জীবনটা গুছিয়ে নাও।")]
    assert g.reconcile("বাবা", "বাবা মাথা নিচু করলেন।") == [("narrator", "বাবা মাথা নিচু করলেন।")]


# ------------------------------------------------- the "do nothing" safety rails
def test_no_dialogue_marks_in_chunk_means_no_grounding():
    chunk = "রাম বাক্সটা খুলল। সে হেসে ফেলল।"
    g = ChunkGrounding(chunk)
    assert not g.has_dialogue
    assert g.reconcile("রাম", "রাম বাক্সটা খুলল।") is None


def test_segment_not_found_in_source_is_left_alone():
    """The model paraphrased -- we can't locate it, so we must not guess."""
    chunk = f"রাম বলল, {LQ}আমি যাব না।{RQ}"
    g = ChunkGrounding(chunk)
    assert g.reconcile("রাম", "সম্পূর্ণ আলাদা একটা বাক্য যা মূল লেখায় নেই") is None


def test_phrase_that_is_both_narration_and_dialogue_is_ambiguous_and_left_alone():
    chunk = f"সে বলল, {LQ}ঠিক আছে চলো যাই{RQ}\nতারপর ঠিক আছে চলো যাই বলে সবাই উঠল।"
    g = ChunkGrounding(chunk)
    assert g.reconcile("সে", "ঠিক আছে চলো যাই") is None


def test_very_short_segments_are_not_aligned():
    chunk = f"সে বলল, {LQ}না{RQ}"
    g = ChunkGrounding(chunk)
    assert g.reconcile("সে", "না") is None


def test_story_without_dialogue_marks_plus_one_quoted_word_is_not_trusted():
    """THE dangerous scenario. Dialogue is unmarked; the only quote marks
    belong to a stray scare-quoted word. Without the reliability gate,
    every real (unmarked) dialogue segment would be flipped to the narrator."""
    chunk = (f"তারা {LQ}গোপন{RQ} জায়গাটা খুঁজছিল।\n"
             "রাম বলল আমি আগে যাব।\n"
             "মিতা বলল না আমি আগে যাব।\n"
             "রাম বলল ঠিক আছে তুমিই যাও।")
    g = ChunkGrounding(chunk)
    items = [("রাম", "আমি আগে যাব।"), ("মিতা", "না আমি আগে যাব।"), ("রাম", "ঠিক আছে তুমিই যাও।")]
    assert g.convention_is_reliable(items) is False


def test_reliable_when_the_models_character_segments_mostly_sit_in_real_dialogue():
    chunk = (f"মিতা বলল, {LQ}চলো যাই।{RQ}\nরাম বলল, {LQ}ঠিক আছে।{RQ}\n"
             "রাম বাক্সটা খুলল।")
    g = ChunkGrounding(chunk)
    items = [("মিতা", "চলো যাই।"), ("রাম", "ঠিক আছে।"), ("রাম", "রাম বাক্সটা খুলল।")]
    assert g.convention_is_reliable(items) is True


def test_narrator_segments_are_never_judged():
    chunk = f"রাম বলল, {LQ}ঠিক আছে।{RQ}"
    g = ChunkGrounding(chunk)
    assert g.convention_is_reliable([("narrator", "রাম বলল,")]) is False
