from layer2_attribution.dialogue_splitter import split_narration_tag_and_dialogue


def test_narrator_segments_are_never_touched():
    text = "রাম ব্যাগটা তুলে নিয়ে বলল, \u201cকিছু একটা।\u201d"
    result = split_narration_tag_and_dialogue("narrator", text)
    assert result == [("narrator", text)]


def test_splits_the_exact_qwen_failure_pattern():
    """This is the real, observed Qwen failure: the whole sentence merged
    and attributed entirely to the character."""
    text = "রাম ব্যাগটা তুলে নিয়ে বলল, \u201cঠিক আছে। তবে আগে খাবারটা বের করো। এতক্ষণে আমার সত্যিই খুব খিদে পেয়েছে!\u201d"
    result = split_narration_tag_and_dialogue("রাম", text)

    assert len(result) == 2
    assert result[0] == ("narrator", "রাম ব্যাগটা তুলে নিয়ে বলল,")
    assert result[1][0] == "রাম"
    assert result[1][1] == "ঠিক আছে। তবে আগে খাবারটা বের করো। এতক্ষণে আমার সত্যিই খুব খিদে পেয়েছে!"
    # Quote characters must not survive into the dialogue text
    assert "\u201c" not in result[1][1]
    assert "\u201d" not in result[1][1]


def test_handles_straight_quotes_too():
    text = 'সোহম হেসে বলল, "চলো যাই।"'
    result = split_narration_tag_and_dialogue("সোহম", text)
    assert len(result) == 2
    assert result[0] == ("narrator", "সোহম হেসে বলল,")
    assert result[1] == ("সোহম", "চলো যাই।")


def test_already_clean_dialogue_is_left_unchanged():
    """The common, correct case: the model already split things itself, so
    this segment is JUST the dialogue with no embedded tag or quotes."""
    text = "আমি আজ সত্যিই খুশি।"
    result = split_narration_tag_and_dialogue("রাম", text)
    assert result == [("রাম", text)]


def test_does_not_split_on_unrelated_comma_and_quote():
    """A comma followed eventually by a quote, but with no speech-verb hint
    before it, should NOT be treated as a dialogue tag."""
    text = "সে বাজার থেকে চাল, ডাল, আর \u201cবিশেষ\u201d একটা মিষ্টি কিনে আনল।"
    result = split_narration_tag_and_dialogue("রাম", text)
    assert result == [("রাম", text)]


def test_does_not_split_when_comma_missing_before_quote():
    text = "রাম হেসে বলল \u201cকিছু একটা।\u201d"  # no comma before the quote
    result = split_narration_tag_and_dialogue("রাম", text)
    assert result == [("রাম", text)]


def test_handles_multiple_speech_verb_variants():
    cases = [
        ("মিতা জিজ্ঞেস করল, \u201cকখন আসবে?\u201d", "মিতা জিজ্ঞেস করল,", "কখন আসবে?"),
        ("রিয়া চিৎকার করে বলল, \u201cসাবধান!\u201d", "রিয়া চিৎকার করে বলল,", "সাবধান!"),
    ]
    for text, expected_tag, expected_dialogue in cases:
        speaker = "মিতা" if "মিতা" in text else "রিয়া"
        result = split_narration_tag_and_dialogue(speaker, text)
        assert len(result) == 2
        assert result[0] == ("narrator", expected_tag)
        assert result[1] == (speaker, expected_dialogue)


def test_no_quote_character_at_all_is_unchanged():
    text = "রাম চুপচাপ হাঁটতে লাগল।"
    result = split_narration_tag_and_dialogue("রাম", text)
    assert result == [("রাম", text)]


def test_trailing_narration_after_closing_quote_becomes_its_own_segment():
    """
    Reproduces the exact real failure: 'রিয়া উঠে দাঁড়িয়ে বলল, "ওই যে, আমাদের
    ট্রেন এসে গেছে!" পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।' -- the first
    version of this splitter absorbed the trailing sentence into রিয়া's
    dialogue instead of keeping it as narration. Must now be a clean 3-way
    split.
    """
    text = ("রিয়া উঠে দাঁড়িয়ে বলল, \u201cওই যে, আমাদের ট্রেন এসে গেছে!\u201d "
            "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।")
    result = split_narration_tag_and_dialogue("রিয়া", text)

    assert len(result) == 3
    assert result[0] == ("narrator", "রিয়া উঠে দাঁড়িয়ে বলল,")
    assert result[1] == ("রিয়া", "ওই যে, আমাদের ট্রেন এসে গেছে!")
    assert result[2] == ("narrator", "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।")
    # The internal comma inside the dialogue ("ওই যে,") must survive --
    # only the tag-preceding comma and the quote marks are structural.
    assert "ওই যে," in result[1][1]


def test_dialogue_containing_an_internal_comma_is_not_cut_short():
    """Guards against a naive 'split at first comma inside the quotes' bug
    -- the closing quote, not a comma, must be what ends the dialogue."""
    text = "মিতা বলল, \u201cচলো, তাড়াতাড়ি করো।\u201d"
    result = split_narration_tag_and_dialogue("মিতা", text)
    assert len(result) == 2
    assert result[1] == ("মিতা", "চলো, তাড়াতাড়ি করো।")


def test_complete_narration_sentence_then_quote_is_split():
    """Real failure (row 11): no comma and no speech verb -- a full narration
    sentence ending in a danda, then a separate quoted line."""
    text = "সোহা অবাক হয়ে তার কাছে এগিয়ে গেল। \u201cকী বলছিস? কোথায়?\u201d"
    result = split_narration_tag_and_dialogue("সোহা", text)
    assert result == [
        ("narrator", "সোহা অবাক হয়ে তার কাছে এগিয়ে গেল।"),
        ("সোহা", "কী বলছিস? কোথায়?"),
    ]


def test_sentence_final_form_requires_the_narration_to_name_the_speaker():
    """A character's own speech that merely CONTAINS a nested quote must not
    be cut up -- it never names the speaker, so it's left alone."""
    text = "আমি তাকে বললাম। \u201cতুমি যাও।\u201d"
    result = split_narration_tag_and_dialogue("রাম", text)
    assert result == [("রাম", text)]
