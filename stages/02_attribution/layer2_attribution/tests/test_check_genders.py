from layer2_attribution.check_genders import LABELLED, default_sample, run
from layer2_attribution.gender import _gender_from_name, _gender_from_source_cues


class ByName:
    """Answers from a dict; anything missing -> 'unknown'."""
    def __init__(self, answers):
        self.answers = answers
        self.prompts = []

    def complete_short(self, prompt, max_tokens=None):
        self.prompts.append(prompt)
        name = prompt.split("Name: ")[1].split("\n")[0]
        return self.answers.get(name, "unknown"), 0.0


def test_the_name_list_is_usable_as_a_test_of_the_model():
    assert set(LABELLED.values()) == {"male", "female"}
    assert sum(v == "male" for v in LABELLED.values()) >= 10
    assert sum(v == "female" for v in LABELLED.values()) >= 10
    for name in LABELLED:
        # if code already settles it, the test would measure the code, not the model
        assert _gender_from_name(name) is None, name


def test_names_do_not_accidentally_cue_each_other_in_the_shared_sentence():
    names = list(LABELLED)
    text = " ".join(f"{n} এল।" for n in names)
    for name in names:
        assert _gender_from_source_cues(name, text) is None, name


def test_default_sample_is_balanced_so_answering_one_gender_cannot_score_well():
    sample = default_sample()
    assert len(sample) == 12
    genders = [LABELLED[n] for n in sample]
    assert genders.count("male") == genders.count("female") == 6


def test_scoring_counts_correct_unknown_and_wrong_separately():
    sample = default_sample()
    answers = {n: LABELLED[n] for n in sample}                 # start perfect
    wrong_name = next(n for n in sample if LABELLED[n] == "male")
    unknown_name = next(n for n in sample if LABELLED[n] == "female")
    answers[wrong_name] = "female"                             # confidently wrong
    answers[unknown_name] = "unknown"                          # honest don't-know

    result = run(ByName(answers), sample)

    assert result["total"] == 12
    assert result["wrong"] == 1 and result["unknown"] == 1 and result["correct"] == 10
    by_name = {r[0]: r[3] for r in result["rows"]}
    assert by_name[wrong_name] == "WRONG" and by_name[unknown_name] == "unknown"


def test_a_model_that_answers_male_to_everything_is_exposed():
    result = run(ByName({n: "male" for n in LABELLED}), default_sample())
    assert result["correct"] == 6 and result["wrong"] == 6


def test_the_evidence_given_to_the_model_carries_no_gender_clue():
    client = ByName({})
    run(client, default_sample()[:2])
    for prompt in client.prompts:
        evidence = prompt.split("Sentences:\n")[1].split("\nAnswer:")[0]
        assert evidence.strip().endswith("এল।")
        assert len(evidence.split("\n")) == 1          # just "- <name> এল।"
