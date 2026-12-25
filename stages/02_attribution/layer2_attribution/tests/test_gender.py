from layer2_attribution import config
from layer2_attribution.gender import (
    _gender_from_name, _gender_from_source_cues, _evidence, _window,
    build_gender_prompt, parse_gender_answer, infer_character_genders,
)
from layer2_attribution.llm_client import GenerationAborted
from layer2_attribution.schema import GENDERS

# Measured at the time of writing: 836 chars with maximal evidence. A ceiling,
# like the chunk prompt's: this is paid once per character, on a CPU-only
# machine where prompt tokens are the slow part.
GENDER_PROMPT_MAX_CHARS = 900


class ShortFake:
    """Stands in for LLMClient.complete_short: answers by name, records calls."""
    def __init__(self, answers=None, raises=None):
        self.answers = answers or {}
        self.raises = raises
        self.prompts = []

    def complete_short(self, prompt, max_tokens=None):
        self.prompts.append(prompt)
        if self.raises:
            raise self.raises
        name = prompt.split("Name: ")[1].split("\n")[0]
        return self.answers.get(name, "unknown"), 0.0


# ------------------------------------------------------------- the name itself
def test_kinship_words_used_as_the_name_resolve_without_a_model():
    expected = {"বাবা": "male", "দাদা": "male", "বৃদ্ধ": "male",
                "মা": "female", "দিদি": "female", "বৃদ্ধা": "female"}
    for name, gender in expected.items():
        assert _gender_from_name(name) == gender, name


def test_title_attached_to_a_multiword_name():
    assert _gender_from_name("রাম বাবু") == "male"
    assert _gender_from_name("লক্ষ্মী দেবী") == "female"
    assert _gender_from_name("দাদা রাম") == "male"
    assert _gender_from_name("শ্রীমতী সীমা") == "female"
    assert _gender_from_name("শ্রীযুক্ত রাম") == "male"
    assert _gender_from_name("শ্রী রাধা") is None
    assert _gender_from_name("শ্রী লক্ষ্মী") is None


def test_conflicting_titles_in_one_name_give_no_answer():
    assert _gender_from_name("দিদি রাম বাবু") is None


def test_ordinary_names_are_left_to_the_model():
    for name in ["রাম", "মিতা", "অর্ণব", "সোহা", "নীল", "রাহুল"]:
        assert _gender_from_name(name) is None, name


def test_a_name_that_merely_ends_in_da_is_not_read_as_a_male_title():
    """অনিন্দা is a woman's name. Treating a trailing 'দা' as the male
    suffix would hand her a man's voice."""
    assert _gender_from_name("অনিন্দা") is None
    assert _gender_from_source_cues("অনিন্দা", "অনিন্দা গান গাইল।") is None


# ---------------------------------------------------------- cues in the story
def test_kinship_suffix_glued_to_the_name_in_the_story():
    assert _gender_from_source_cues("রাম", "সবাই রামদা বলে ডাকত।") == "male"
    assert _gender_from_source_cues("মিতা", "মিতাদি গান ধরলেন।") == "female"


def test_kinship_word_before_or_after_the_name_with_a_space():
    assert _gender_from_source_cues("রাম", "দাদা রাম এসে বসলেন।") == "male"
    assert _gender_from_source_cues("মিতা", "মিতা দিদি গান ধরলেন।") == "female"
    assert _gender_from_source_cues("রাম", "শ্রীযুক্ত রাম এসেছেন।") == "male"


def test_shree_prefix_in_story_does_not_make_character_male():
    """শ্রী রাধা or শ্রী লক্ষ্মী in story must not make the character male."""
    story = "শ্রী রাধা কুঞ্জে বসে আছেন।"
    assert _gender_from_source_cues("রাধা", story) is None


def test_da_as_a_separate_word_is_the_machete_not_a_title():
    """'দা' is also a real word (a machete). 'মিতা দা দিয়ে গাছ কাটল' means
    Mita cut the tree with a machete -- it says nothing about her gender."""
    assert _gender_from_source_cues("মিতা", "মিতা দা দিয়ে গাছ কাটল।") is None


def test_the_name_must_stand_alone_not_sit_inside_a_longer_word():
    assert _gender_from_source_cues("রাম", "অভিরামদা এসেছেন।") is None


def test_the_title_must_end_cleanly_not_be_the_start_of_a_longer_word():
    assert _gender_from_source_cues("রাম", "রামদাদার বাড়ি অনেক দূর।") is None


def test_conflicting_cues_in_the_story_give_no_deterministic_answer():
    assert _gender_from_source_cues("রবি", "রবিদা এসেছেন। রবিদি এসেছেন।") is None


def test_pronouns_are_never_evidence():
    """সে / তিনি / তার / তাকে carry no gender in Bengali. A story full of
    them must yield nothing from the deterministic cues."""
    text = "রবি বাজারে গেল। সে হাসল। তিনি কিছু বললেন। তার মুখে হাসি ছিল। সবাই তাকে দেখল।"
    assert _gender_from_name("রবি") is None
    assert _gender_from_source_cues("রবি", text) is None


# ----------------------------------------------------------- evidence + prompt
def test_evidence_prefers_sentences_that_contain_a_kinship_word():
    text = "মিতা গান গাইত। মিতা দিদির সঙ্গে হাঁটছিল। মিতা হাসল।"
    ev = _evidence("মিতা", text)
    assert len(ev) == config.GENDER_EVIDENCE_SENTENCES
    assert "দিদির" in ev[0]


def test_evidence_only_uses_sentences_that_mention_the_name():
    ev = _evidence("মিতা", "রাম গান গাইল। সোহা হাসল। মিতা এল।")
    assert ev == ["মিতা এল।"]


def test_a_long_sentence_is_windowed_around_the_name_and_stays_short():
    sentence = "অনেক " * 40 + "মিতা " + "কথা " * 40
    out = _window(sentence, "মিতা", 110)
    assert "মিতা" in out and len(out) <= 112


def test_prompt_tells_the_model_to_ignore_pronouns_and_to_say_unknown():
    prompt = build_gender_prompt("রাম", ["রাম এল।"])
    assert "Do NOT use the pronouns" in prompt
    assert all(p in prompt for p in ["সে", "তিনি", "তার"])
    assert "unknown" in prompt and "exactly one word" in prompt
    assert prompt.rstrip().endswith("Answer:")
    assert "Name: রাম" in prompt and "- রাম এল।" in prompt


def test_static_instructions_come_first_so_a_shared_prefix_can_be_reused():
    a = build_gender_prompt("রাম", ["রাম এল।"])
    b = build_gender_prompt("মিতা", ["মিতা গেল।"])
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    assert common >= len(build_gender_prompt("", [])) - 40


def test_prompt_with_no_evidence_still_works():
    assert "(none found)" in build_gender_prompt("রাম", [])


def test_gender_prompt_stays_within_its_size_budget_even_with_maximal_evidence():
    worst = build_gender_prompt("একটি অনেক লম্বা চরিত্রের নাম যা চল্লিশ", ["ক" * 110, "খ" * 110])
    assert len(worst) <= GENDER_PROMPT_MAX_CHARS, len(worst)


# ------------------------------------------------------------- answer parsing
def test_clear_answers_are_accepted_case_and_punctuation_insensitively():
    for raw, want in [("male", "male"), ("Female.", "female"), (" MALE\n", "male"),
                      ("unknown", "unknown"), ("Answer: female", "female")]:
        assert parse_gender_answer(raw) == want, raw


def test_an_explanation_after_the_answer_is_fine():
    assert parse_gender_answer("female, because the name is feminine") == "female"


def test_ambiguous_negated_or_unusable_answers_become_unknown():
    for raw in ["male or female", "not male", "female (not male)", "The answer is female",
                "", None, "পুরুষ", "maybe", 42]:
        assert parse_gender_answer(raw) == "unknown", raw


# ------------------------------------------------------- the whole pass
def test_kinship_names_skip_the_model_and_the_rest_are_asked_once_each():
    names = ["বাবা", "মিতা", "রাম", "অর্ণব"]
    text = "বাবা এলেন। মিতা হাসল। রাম গেল। অর্ণব বসল।"
    client = ShortFake({"মিতা": "female", "রাম": "male", "অর্ণব": "Unknown."})

    genders, stats = infer_character_genders(names, text, client=client)

    assert genders == {"বাবা": "male", "মিতা": "female", "রাম": "male", "অর্ণব": "unknown"}
    assert list(genders) == names                   # registry order preserved
    assert len(client.prompts) == 3                 # বাবা never reached the model
    assert stats == {"from_kinship_name": 1, "from_source_cue": 0, "from_model": 2,
                     "unknown": 1, "model_failures": 0}


def test_a_cue_in_the_story_also_skips_the_model():
    client = ShortFake({"রাম": "female"})           # would be wrong -- must not be asked
    genders, stats = infer_character_genders(["রাম"], "সবাই রামদা বলে ডাকত।", client=client)
    assert genders == {"রাম": "male"}
    assert client.prompts == [] and stats["from_source_cue"] == 1


def test_a_failing_model_call_costs_one_unknown_not_the_whole_result():
    for error in [GenerationAborted("timeout", "", 3, 9.0), ConnectionError("api down"), RuntimeError("x")]:
        client = ShortFake(raises=error)
        genders, stats = infer_character_genders(["রাম", "মা"], "রাম এল। মা এলেন।", client=client)
        assert genders == {"রাম": "unknown", "মা": "female"}
        assert stats["model_failures"] == 1


def test_a_garbled_model_reply_is_unknown_but_not_counted_as_a_failure():
    client = ShortFake({"রাম": "I think they might be male or female"})
    genders, stats = infer_character_genders(["রাম"], "রাম এল।", client=client)
    assert genders == {"রাম": "unknown"} and stats["model_failures"] == 0


def test_a_client_without_complete_short_still_gets_the_kinship_answers():
    class Plain:                                    # like the simple test fakes
        pass
    genders, stats = infer_character_genders(["মা", "রাম"], "মা এলেন। রাম এল।", client=Plain())
    assert genders == {"মা": "female", "রাম": "unknown"}


def test_switching_the_model_pass_off_makes_no_calls():
    client = ShortFake({"রাম": "male"})
    genders, _ = infer_character_genders(["রাম", "বাবা"], "রাম এল। বাবা এলেন।",
                                         client=client, use_model=False)
    assert client.prompts == [] and genders == {"রাম": "unknown", "বাবা": "male"}


def test_every_name_gets_exactly_one_valid_entry():
    names = ["রাম", "মিতা", "মা", "বাবা", "অনিন্দা"]
    genders, _ = infer_character_genders(names, "গল্প।", client=ShortFake())
    assert list(genders) == names
    assert all(v in GENDERS for v in genders.values())


def test_a_name_missing_from_the_text_is_still_answered():
    client = ShortFake({"সীমা": "female"})
    genders, _ = infer_character_genders(["সীমা"], "অন্য একটি গল্প।", client=client)
    assert genders == {"সীমা": "female"}
    assert "(none found)" in client.prompts[0]
