from layer2_attribution.prompt_builder import build_prompt, system_instructions


def test_system_instructions_include_dialogue_tag_rule():
    instructions = system_instructions()
    assert "DIALOGUE-TAG RULE" in instructions


def test_system_instructions_include_coverage_rule():
    instructions = system_instructions()
    assert "COVERAGE RULE" in instructions


def test_system_instructions_include_emotion_calibration_rule():
    instructions = system_instructions()
    assert "EMOTION CALIBRATION" in instructions
    assert "anger" in instructions.lower()


def test_system_instructions_include_speaker_identity_rule():
    instructions = system_instructions()
    assert "SPEAKER IDENTITY RULE" in instructions


def test_prompt_includes_both_few_shot_examples():
    prompt = build_prompt("কিছু লেখা।", "Known characters so far: (none yet)")
    assert "Example 1" in prompt
    assert "Example 2" in prompt
    # Example 2 specifically demonstrates the comma-then-quote pattern that
    # both real models mishandled during testing -- lock in that the exact
    # demonstration text is present, not just the label.
    assert "রাম ব্যাগটা তুলে নিয়ে বলল" in prompt


def test_prompt_still_includes_emotion_vocab():
    prompt = build_prompt("কিছু লেখা।", "Known characters so far: (none yet)")
    for emotion in ["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"]:
        assert emotion in prompt


def test_prompt_includes_known_characters_fragment():
    fragment = "Known characters so far: রাম, সীতা"
    prompt = build_prompt("কিছু লেখা।", fragment)
    assert fragment in prompt


# The static part of the prompt (rules + examples) is paid for on EVERY chunk,
# on a CPU-only machine that processes prompt tokens slowly, and it shares a
# fixed context window with the model's own output. A 72-word rule added to it
# shipped just before a run that generated 6,400+ tokens and never finished.
# This is a ceiling, not a target: if you must add prompt text, raise the
# number deliberately and measure prompt + output against LAYER2_NUM_CTX first.
STATIC_PROMPT_MAX_CHARS = 4100   # measured: 3,925 at the time of writing


def test_static_prompt_stays_within_its_size_budget():
    static = build_prompt("", "Known characters so far: (none yet)")
    assert len(static) <= STATIC_PROMPT_MAX_CHARS, (
        f"static prompt grew to {len(static)} chars (budget {STATIC_PROMPT_MAX_CHARS}). "
        "See the comment above this test before raising the budget."
    )


def test_narration_rule_stays_out_of_the_prompt():
    """It was redundant with source_grounding.py and cost prompt budget."""
    assert "NARRATION RULE" not in system_instructions()


def test_gender_is_not_part_of_the_per_chunk_prompt():
    """Gender is inferred in its own short, separate pass (gender.py). Adding
    it here would grow a prompt that is paid for on every chunk and shares a
    fixed context window with the model's own output -- the very thing that
    went wrong before. Measure first; if this ever needs to change, change it
    deliberately, together with STATIC_PROMPT_MAX_CHARS above."""
    prompt = build_prompt("রাম বলল, \u201cচলো।\u201d", "Known characters so far: রাম").lower()
    for word in ["gender", "female", "male"]:
        assert word not in prompt, word
