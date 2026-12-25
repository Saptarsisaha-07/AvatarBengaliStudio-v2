from layer2_attribution.validator import (
    strip_json_wrapper, parse_llm_json, validate_segment, has_low_confidence_issue,
)


def test_strip_json_wrapper_removes_markdown_fences():
    raw = '```json\n[{"speaker": "narrator", "emotion": "neutral", "text": "কথা"}]\n```'
    cleaned = strip_json_wrapper(raw)
    assert cleaned.startswith("[")
    assert cleaned.endswith("]")


def test_strip_json_wrapper_removes_surrounding_prose():
    raw = 'Here is the JSON:\n[{"speaker": "narrator", "emotion": "neutral", "text": "কথা"}]\nHope that helps!'
    cleaned = strip_json_wrapper(raw)
    assert cleaned == '[{"speaker": "narrator", "emotion": "neutral", "text": "কথা"}]'


def test_parse_llm_json_valid_array():
    raw = '[{"speaker": "narrator", "emotion": "neutral", "text": "কথা"}]'
    result = parse_llm_json(raw)
    assert isinstance(result, list)
    assert len(result) == 1


def test_parse_llm_json_returns_none_on_garbage():
    assert parse_llm_json("this is not json at all") is None


def test_parse_llm_json_returns_none_on_non_array_json():
    assert parse_llm_json('{"speaker": "narrator"}') is None  # a dict, not an array


def test_validate_segment_accepts_valid_segment():
    item = {"speaker": "রাম", "emotion": "joy", "text": "আজ ভালো দিন।"}
    cleaned, issues = validate_segment(item)
    assert cleaned == {"speaker": "রাম", "emotion": "joy", "text": "আজ ভালো দিন।"}
    assert issues == []


def test_validate_segment_rejects_missing_speaker():
    item = {"speaker": "", "emotion": "joy", "text": "কথা"}
    cleaned, issues = validate_segment(item)
    assert cleaned is None
    assert "empty_or_missing_speaker" in issues


def test_validate_segment_rejects_missing_text():
    item = {"speaker": "রাম", "emotion": "joy", "text": ""}
    cleaned, issues = validate_segment(item)
    assert cleaned is None
    assert "empty_or_missing_text" in issues


def test_validate_segment_coerces_invalid_emotion_to_neutral():
    item = {"speaker": "রাম", "emotion": "enigmatic", "text": "কথা"}  # not in vocab, not a known synonym
    cleaned, issues = validate_segment(item)
    assert cleaned is not None
    assert cleaned["emotion"] == "neutral"
    assert any("invalid_emotion" in i for i in issues)


def test_validate_segment_rejects_non_dict():
    cleaned, issues = validate_segment("not a dict")
    assert cleaned is None
    assert issues == ["not_a_dict"]


def test_validate_segment_corrects_collective_speaker_to_narrator():
    """Real failure: Qwen attributed a pure action sentence (no quoted
    dialogue) to 'সবাই' (everyone) as if it were an individual speaker."""
    item = {"speaker": "সবাই", "emotion": "joy",
            "text": "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।"}
    cleaned, issues = validate_segment(item)
    assert cleaned is not None
    assert cleaned["speaker"] == "narrator"
    assert any("collective_speaker" in i for i in issues)


def test_validate_segment_corrects_other_collective_terms_too():
    for term in ["সকলে", "ওরা", "সবাইকে"]:
        item = {"speaker": term, "emotion": "neutral", "text": "কিছু একটা।"}
        cleaned, issues = validate_segment(item)
        assert cleaned["speaker"] == "narrator"


def test_validate_segment_does_not_touch_real_character_names():
    """Guards against over-correction -- a real proper name must never be
    mistaken for a collective term."""
    item = {"speaker": "রাম", "emotion": "joy", "text": "আমি খুশি।"}
    cleaned, issues = validate_segment(item)
    assert cleaned["speaker"] == "রাম"
    assert issues == []


def test_known_synonym_is_mapped_not_flattened_to_neutral():
    """'excited' is obviously joy -- flattening it to neutral lost real
    information. This is the worry raised in review: excited -> neutral."""
    item = {"speaker": "রাম", "emotion": "excited", "text": "কথা"}
    cleaned, issues = validate_segment(item)
    assert cleaned["emotion"] == "joy"
    # A deterministic mapping is not a guess -> must NOT count as low confidence
    assert not has_low_confidence_issue(issues)


def test_synonym_mapping_covers_each_vocabulary_label():
    cases = {"happy": "joy", "sad": "sadness", "furious": "anger",
             "scared": "fear", "shocked": "surprise", "disgusted": "disgust",
             "calm": "neutral"}
    for word, expected in cases.items():
        cleaned, _ = validate_segment({"speaker": "রাম", "emotion": word, "text": "কথা"})
        assert cleaned["emotion"] == expected, word


def test_milder_states_are_never_escalated_to_a_stronger_label():
    """annoyed / impatient / curious must NOT become anger/surprise --
    matches the EMOTION CALIBRATION rule (prefer the milder label)."""
    for word in ["annoyed", "impatient", "curious", "frustrated"]:
        cleaned, _ = validate_segment({"speaker": "রাম", "emotion": word, "text": "কথা"})
        assert cleaned["emotion"] == "neutral", word


def test_emotion_label_is_case_and_whitespace_insensitive():
    cleaned, issues = validate_segment({"speaker": "রাম", "emotion": " Joy ", "text": "কথা"})
    assert cleaned["emotion"] == "joy"
    assert issues == []


def test_unknown_word_still_falls_back_to_neutral_and_is_low_confidence():
    cleaned, issues = validate_segment({"speaker": "রাম", "emotion": "enigmatic", "text": "কথা"})
    assert cleaned["emotion"] == "neutral"
    assert has_low_confidence_issue(issues)


def test_extended_subtle_emotions_and_custom_vocab_filtering():
    for emo in ["sarcasm", "tension", "whisper", "affection", "worry", "nostalgia", "pleading"]:
        cleaned, issues = validate_segment({"speaker": "রাম", "emotion": emo, "text": "কথা"})
        assert cleaned["emotion"] == emo
        assert issues == []

    # When restricted to the core 7 emotions, sarcasm falls back cleanly.
    cleaned, issues = validate_segment(
        {"speaker": "রাম", "emotion": "sarcasm", "text": "কথা"},
        allowed_emotions=["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"],
    )
    assert cleaned["emotion"] == "neutral"
    assert has_low_confidence_issue(issues)
