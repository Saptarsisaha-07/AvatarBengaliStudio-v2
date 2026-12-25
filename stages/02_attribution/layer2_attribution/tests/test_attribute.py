"""
Integration tests for attribute() using a FAKE LLM client -- no network or
real API key needed. This proves the pipeline logic itself (chunking ->
prompting -> registry updates -> validation -> fallback handling) is
correct.
"""

import json

from layer2_attribution.attribute import attribute
from layer2_attribution.chunker import chunk_text


class FakeLLMClient:
    """
    Returns pre-programmed responses in order, one per call to .complete().
    Lets us test attribute()'s pipeline logic deterministically.
    """
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.warm_up_calls = 0

    def warm_up(self):
        # Mirrors the real LLMClient's idempotent warm-up -- attribute()
        # must call this, and only once per session even across chunks.
        self.warm_up_calls += 1

    def complete(self, prompt):
        self.calls.append(prompt)
        if not self.responses:
            raise AssertionError("FakeLLMClient ran out of programmed responses")
        return self.responses.pop(0), 0.01


def test_single_chunk_happy_path():
    text = "রবি বলল,\n\nআমি খুশি।"
    fake_response = json.dumps([
        {"speaker": "narrator", "emotion": "neutral", "text": "রবি বলল,"},
        {"speaker": "রবি", "emotion": "joy", "text": "আমি খুশি।"},
    ])
    client = FakeLLMClient([fake_response])

    result = attribute(text, llm_client=client)

    assert result.diagnostic_summary["total_segments"] == 2
    assert result.diagnostic_summary["json_parse_failures"] == 0
    assert result.character_registry == ["রবি"]
    assert result.segments[1].speaker == "রবি"
    assert result.segments[1].emotion == "joy"


def test_registry_is_passed_into_second_chunk_prompt():
    """The critical consistency mechanism: chunk 2's prompt must mention
    chunk 1's character by name."""
    text = "প্রথম অনুচ্ছেদ এখানে যথেষ্ট লম্বা করে লেখা হচ্ছে যাতে এটি একটি আলাদা চাঙ্ক হয়।\n\n" * 1
    # Force two chunks by using a tiny max_chars via direct chunk_text call
    # is not how attribute() takes max_chars, so instead we simulate two
    # chunks by crafting text with a very long first paragraph.
    long_para_1 = "রবি " * 300  # long enough to force a second chunk under default max
    text = long_para_1 + "\n\n" + "রবি বলল, আমি আনন্দিত।"

    chunks = chunk_text(text)
    assert len(chunks) >= 2, "test setup assumption: need at least 2 chunks"

    responses = []
    for _ in chunks:
        responses.append(json.dumps([
            {"speaker": "রবি", "emotion": "joy", "text": "রবি বলল, আমি আনন্দিত।"},
        ]))
    client = FakeLLMClient(responses)

    attribute(text, llm_client=client)

    # The prompt sent for the SECOND chunk must reference রবি from the registry
    assert len(client.calls) >= 2
    second_prompt = client.calls[1]
    assert "রবি" in second_prompt
    assert "Known characters so far" in second_prompt


def test_json_parse_failure_falls_back_without_dropping_text():
    text = "এটি একটি পরীক্ষা বাক্য।"
    # Two bad responses: the initial attempt AND the one retry (per
    # MAX_RETRIES_ON_PARSE_FAILURE) both fail, exhausting the retry budget.
    client = FakeLLMClient([
        "this is not valid json at all, sorry!",
        "still not valid json, sorry again!",
    ])

    result = attribute(text, llm_client=client)

    assert result.diagnostic_summary["json_parse_failures"] == 1
    assert result.diagnostic_summary["total_segments"] == 1
    seg = result.segments[0]
    assert seg.speaker == "narrator"
    assert seg.emotion == "neutral"
    assert seg.text == text  # nothing lost
    assert seg.low_confidence is True


def test_retry_succeeds_on_second_attempt():
    text = "রবি বলল, ভালো আছি।"
    good_response = json.dumps([
        {"speaker": "রবি", "emotion": "joy", "text": "রবি বলল, ভালো আছি।"},
    ])
    client = FakeLLMClient(["not json", good_response])

    result = attribute(text, llm_client=client)

    assert result.diagnostic_summary["json_parse_failures"] == 0  # recovered
    assert result.diagnostic_summary["total_segments"] == 1
    assert result.segments[0].speaker == "রবি"
    assert len(client.calls) == 2  # first attempt + one retry


def test_invalid_emotion_is_coerced_and_flagged_low_confidence():
    text = "রবি বলল, কিছু।"
    response = json.dumps([
        {"speaker": "রবি", "emotion": "enigmatic", "text": "রবি বলল, কিছু।"},
    ])
    client = FakeLLMClient([response])

    result = attribute(text, llm_client=client)

    seg = result.segments[0]
    assert seg.emotion == "neutral"  # coerced
    assert seg.low_confidence is True
    assert result.diagnostic_summary["low_confidence_count"] == 1


def test_malformed_segment_is_skipped_not_force_fit():
    text = "কিছু লেখা।"
    response = json.dumps([
        {"speaker": "", "emotion": "joy", "text": "এটা বাদ যাবে"},   # missing speaker
        {"speaker": "রবি", "emotion": "joy", "text": "এটা থাকবে"},   # valid
    ])
    client = FakeLLMClient([response])

    result = attribute(text, llm_client=client)

    assert result.diagnostic_summary["total_segments"] == 1
    assert result.segments[0].text == "এটা থাকবে"


def test_warm_up_called_exactly_once_even_across_multiple_chunks():
    """The warm-up call exists specifically to avoid a cold-start garbled
    first response (observed with Llama during real testing) -- it must
    happen once per session, not once per chunk."""
    long_para_1 = "রবি " * 300  # force a second chunk
    text = long_para_1 + "\n\n" + "রবি বলল, আমি আনন্দিত।"

    chunks = chunk_text(text)
    assert len(chunks) >= 2

    responses = [json.dumps([{"speaker": "রবি", "emotion": "joy", "text": "..."}]) for _ in chunks]
    client = FakeLLMClient(responses)

    attribute(text, llm_client=client)

    assert client.warm_up_calls == 1


def test_qwen_style_merged_segment_gets_split_end_to_end():
    """
    Reproduces the EXACT real failure observed from Qwen: a single JSON
    segment merging the narration tag and quoted dialogue, attributed
    entirely to the character. attribute() must now produce two clean
    segments (narrator + character), via the deterministic splitter --
    without needing a second model call.
    """
    text = 'রাম ব্যাগটা তুলে নিয়ে বলল, "ঠিক আছে।"'
    qwen_style_response = json.dumps([
        {"speaker": "রাম", "emotion": "neutral",
         "text": 'রাম ব্যাগটা তুলে নিয়ে বলল, "ঠিক আছে।"'},
    ])
    client = FakeLLMClient([qwen_style_response])

    result = attribute(text, llm_client=client)

    assert result.diagnostic_summary["total_segments"] == 2
    assert result.segments[0].speaker == "narrator"
    assert result.segments[0].text == "রাম ব্যাগটা তুলে নিয়ে বলল,"
    assert result.segments[0].emotion == "neutral"
    assert result.segments[1].speaker == "রাম"
    assert result.segments[1].text == "ঠিক আছে।"
    # Registry should contain রাম exactly once -- narrator is never
    # registered as a character.
    assert result.character_registry == ["রাম"]


def test_qwen_style_merged_segment_with_trailing_narration_splits_three_ways():
    """
    Reproduces the real failure from the রিয়া/train example: tag + dialogue
    + trailing narration all merged by the model into one রিয়া segment.
    Must now produce three clean segments, and the trailing narrator text
    must never be registered as if it were a character line.
    """
    text = ("রিয়া উঠে দাঁড়িয়ে বলল, \u201cওই যে, আমাদের ট্রেন এসে গেছে!\u201d "
            "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।")
    qwen_style_response = json.dumps([
        {"speaker": "রিয়া", "emotion": "joy", "text": text},
    ])
    client = FakeLLMClient([qwen_style_response])

    result = attribute(text, llm_client=client)

    assert result.diagnostic_summary["total_segments"] == 3
    assert [s.speaker for s in result.segments] == ["narrator", "রিয়া", "narrator"]
    assert result.segments[1].text == "ওই যে, আমাদের ট্রেন এসে গেছে!"
    assert result.segments[1].emotion == "joy"  # character keeps the original emotion
    assert result.segments[2].text == "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।"
    assert result.character_registry == ["রিয়া"]  # exactly once, no duplicate/phantom entries


def test_collective_speaker_never_pollutes_character_registry_end_to_end():
    """
    Real failure: a pure action sentence with no dialogue got attributed to
    'সবাই' (everyone). 'সবাই' must never appear in character_registry --
    Layer 4 would otherwise try to cast a voice for a group, which makes no
    sense.
    """
    text = "পাঁচজন একসঙ্গে দৌড়ে ট্রেনের দিকে এগিয়ে গেল।"
    response = json.dumps([
        {"speaker": "সবাই", "emotion": "joy", "text": text},
    ])
    client = FakeLLMClient([response])

    result = attribute(text, llm_client=client)

    assert result.character_registry == []  # সবাই must not be registered
    assert result.segments[0].speaker == "narrator"
    assert result.diagnostic_summary["low_confidence_count"] == 1  # flagged, not silent


def test_character_never_renamed_across_chunks_pronoun_case():
    """
    Simulates the pronoun-heavy scenario: chunk 1 introduces 'নীলাঞ্জনা',
    chunk 2's fake LLM response (as if it correctly followed the
    consistency rule) reuses the exact same name rather than 'নীলু'.
    This test proves attribute()'s registry plumbing doesn't corrupt a
    consistent name across chunks -- it does NOT prove a real LLM will
    behave this way, which is what compare_models.py is for.
    """
    long_para_1 = "নীলাঞ্জনা " * 300  # force a second chunk
    text = long_para_1 + "\n\n" + "সে হাসল।"

    chunks = chunk_text(text)
    assert len(chunks) >= 2

    responses = [
        json.dumps([{"speaker": "নীলাঞ্জনা", "emotion": "neutral", "text": "..."}]),
        json.dumps([{"speaker": "নীলাঞ্জনা", "emotion": "joy", "text": "সে হাসল।"}]),
    ]
    client = FakeLLMClient(responses)

    result = attribute(text, llm_client=client)

    assert result.character_registry == ["নীলাঞ্জনা"]  # exactly one canonical name
    speakers = {seg.speaker for seg in result.segments}
    assert speakers == {"নীলাঞ্জনা"}  # never split into a second identity


# =============================================================================
# Revision 6 -- source grounding, narration reassignment, punctuation drift
# =============================================================================
import os

from layer2_attribution.source_grounding import _norm

_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
LQ, RQ = "\u201c", "\u201d"


class ChunkAwareFake:
    """Answers each chunk with whichever of `segments` actually occur in that
    chunk's excerpt (read back out of the prompt). Lets a multi-chunk story be
    run end to end with a model that returns a known answer."""
    def __init__(self, segments):
        self.segments = segments
        self.warm_up_calls = 0

    def warm_up(self):
        self.warm_up_calls += 1

    def complete(self, prompt):
        excerpt = prompt[prompt.rfind("Story excerpt:"):]
        excerpt_norm = _norm(excerpt)
        picked = [s for s in self.segments if _norm(s["text"]) in excerpt_norm]
        return json.dumps(picked, ensure_ascii=False), 0.0


def test_grounding_changes_nothing_when_the_model_is_already_correct():
    """THE regression guard. The hand-labeled 26-segment train-station story
    (dash-style dialogue) is fed back as the model's output. Source grounding
    must leave every speaker and every text exactly as labeled -- if it ever
    flips real dialogue to the narrator, this fails."""
    with open(os.path.join(_FIXTURES, "multi_character_story.txt"), encoding="utf-8") as f:
        story = f.read()
    with open(os.path.join(_FIXTURES, "expected_attribution.json"), encoding="utf-8") as f:
        expected = json.load(f)

    result = attribute(story, llm_client=ChunkAwareFake(expected))

    assert [s.speaker for s in result.segments] == [e["speaker"] for e in expected]
    assert [s.text for s in result.segments] == [e["text"] for e in expected]
    assert sorted(result.character_registry) == sorted(["মিতা", "বাবা", "রাহুল"])
    corr = result.diagnostic_summary["auto_corrections"]
    assert corr["narration_reattributed"] == 0
    assert corr["dialogue_splits"] == 0


_V5_SOURCE = (
    f"সোহা অবাক হয়ে তার কাছে এগিয়ে গেল। {LQ}কী বলছিস? কোথায়?{RQ}\n"
    "রাম হাত দিয়ে মাটি সরাতেই একটা ছোট লোহার বাক্স বেরিয়ে এল। বাক্সটার ওপর ধুলো জমে ছিল।\n"
    f"মিতা উত্তেজিত হয়ে বলল, {LQ}এটা কি আমাদের সেই বাক্সটা?{RQ}\n"
    f"রাম বাক্সটা হাতে নিয়ে কিছুক্ষণ চুপ করে থাকল। তারপর ধীরে ধীরে বলল, {LQ}হ্যাঁ… হ্যাঁ মনে হচ্ছে এটাই।{RQ}\n"
    "রাম চাবিটা নিয়ে বাক্সটা খুলল। ভিতরে ছিল কয়েকটা পুরোনো ছবি আর একটি ছোট্ট কাগজ। সে কাগজটা খুলে পড়ে হেসে ফেলল।\n"
    f"অর্ণব কৌতূহলী হয়ে জিজ্ঞেস করল, {LQ}কী লেখা আছে?{RQ}"
)

# Qwen's real output shape, copied from the v5 run (rows 11, 14, 17, 32-34 + CJK punctuation)
_V5_FAULTY = [
    {"speaker": "সোহা", "emotion": "surprise", "text": f"সোহা অবাক হয়ে তার কাছে এগিয়ে গেল। {LQ}কী বলছিস? কোথায়?{RQ}"},
    {"speaker": "রাম", "emotion": "neutral", "text": "রাম হাত দিয়ে মাটি সরাতেই একটা ছোট লোহার বাক্স বেরিয়ে এল। বাক্সটার ওপর ধুলো জমে ছিল।"},
    {"speaker": "narrator", "emotion": "neutral", "text": "মিতা উত্তেজিত হয়ে বলল,"},
    {"speaker": "মিতা", "emotion": "joy", "text": "এটা কি আমাদের সেই বাক্সটা?"},
    {"speaker": "রাম", "emotion": "neutral", "text": "রাম বাক্সটা হাতে নিয়ে কিছুক্ষণ চুপ করে থাকল।"},
    {"speaker": "narrator", "emotion": "neutral", "text": "তারপর ধীরে ধীরে বলল,"},
    {"speaker": "রাম", "emotion": "neutral", "text": "হ্যাঁ… হ্যাঁ মনে হচ্ছে এটাই\u3002"},
    {"speaker": "রাম", "emotion": "neutral", "text": "রাম চাবিটা নিয়ে বাক্সটা খুলল\u3002"},
    {"speaker": "narrator", "emotion": "neutral", "text": "ভিতরে ছিল কয়েকটা পুরোনো ছবি আর একটি ছোট্ট কাগজ\u3002"},
    {"speaker": "রাম", "emotion": "joy", "text": "সে কাগজটা খুলে পড়ে হেসে ফেলল\u3002"},
    {"speaker": "narrator", "emotion": "curious", "text": "অর্ণব কৌতূহলী হয়ে জিজ্ঞেস করল,"},
    {"speaker": "অর্ণব", "emotion": "curious", "text": "কী লেখা আছে\uff1f"},
]


def test_v5_run_every_reported_row_is_fixed_end_to_end():
    """Reproduces the exact failures reported from the v5 run:
    row 11 (narration+quote merged), rows 14/17/32/34 (narration given to a
    character), CJK punctuation, and the 'curious' low-confidence rows."""
    result = attribute(_V5_SOURCE, llm_client=ChunkAwareFake(_V5_FAULTY))
    got = [(s.speaker, s.emotion, s.text) for s in result.segments]

    assert got == [
        # row 11: split into narrator + the speaker's quoted line
        ("narrator", "neutral", "সোহা অবাক হয়ে তার কাছে এগিয়ে গেল।"),
        ("সোহা", "surprise", "কী বলছিস? কোথায়?"),
        # row 14: pure narration -> narrator
        ("narrator", "neutral", "রাম হাত দিয়ে মাটি সরাতেই একটা ছোট লোহার বাক্স বেরিয়ে এল। বাক্সটার ওপর ধুলো জমে ছিল।"),
        ("narrator", "neutral", "মিতা উত্তেজিত হয়ে বলল,"),
        ("মিতা", "joy", "এটা কি আমাদের সেই বাক্সটা?"),
        # row 17: pure narration -> narrator
        ("narrator", "neutral", "রাম বাক্সটা হাতে নিয়ে কিছুক্ষণ চুপ করে থাকল।"),
        ("narrator", "neutral", "তারপর ধীরে ধীরে বলল,"),
        # CJK "。" restored to "।"
        ("রাম", "neutral", "হ্যাঁ… হ্যাঁ মনে হচ্ছে এটাই।"),
        # rows 32-34: all narration
        ("narrator", "neutral", "রাম চাবিটা নিয়ে বাক্সটা খুলল।"),
        ("narrator", "neutral", "ভিতরে ছিল কয়েকটা পুরোনো ছবি আর একটি ছোট্ট কাগজ।"),
        ("narrator", "neutral", "সে কাগজটা খুলে পড়ে হেসে ফেলল।"),
        # "curious" -> neutral via the synonym map, and NOT flagged low-confidence
        ("narrator", "neutral", "অর্ণব কৌতূহলী হয়ে জিজ্ঞেস করল,"),
        ("অর্ণব", "neutral", "কী লেখা আছে?"),
    ]
    assert result.diagnostic_summary["low_confidence_count"] == 0
    assert all(not s.low_confidence for s in result.segments)
    # ONLY people who actually speak are registered, in first-speech order
    assert result.character_registry == ["সোহা", "মিতা", "রাম", "অর্ণব"]

    corr = result.diagnostic_summary["auto_corrections"]
    assert corr["dialogue_splits"] == 1
    assert corr["narration_reattributed"] == 4
    assert corr["punctuation_normalized"] == 5
    assert corr["emotion_synonyms_mapped"] == 2


def test_unmarked_dialogue_story_is_not_flipped_to_narrator():
    """A story that doesn't mark its dialogue, plus one scare-quoted word:
    grounding must refuse to act, not turn every real line into narration."""
    story = (f"তারা {LQ}গোপন{RQ} জায়গাটা খুঁজছিল।\n"
             "রাম বলল আমি আগে যাব।\n"
             "মিতা বলল না আমি আগে যাব।\n"
             "রাম বলল ঠিক আছে তুমিই যাও।")
    response = json.dumps([
        {"speaker": "narrator", "emotion": "neutral", "text": f"তারা {LQ}গোপন{RQ} জায়গাটা খুঁজছিল।"},
        {"speaker": "রাম", "emotion": "neutral", "text": "আমি আগে যাব।"},
        {"speaker": "মিতা", "emotion": "neutral", "text": "না আমি আগে যাব।"},
        {"speaker": "রাম", "emotion": "joy", "text": "ঠিক আছে তুমিই যাও।"},
    ], ensure_ascii=False)

    result = attribute(story, llm_client=FakeLLMClient([response]))

    assert [s.speaker for s in result.segments] == ["narrator", "রাম", "মিতা", "রাম"]
    assert result.diagnostic_summary["auto_corrections"]["narration_reattributed"] == 0


# =============================================================================
# Revision 7 -- bounded generation: aborts, splitting, progress
# =============================================================================
from layer2_attribution.llm_client import GenerationAborted


class AbortingFake:
    """Raises GenerationAborted for any prompt whose excerpt is longer than
    `abort_over` characters; otherwise answers (narrator, neutral) with the
    excerpt itself. Records every excerpt it was asked about."""

    def __init__(self, abort_over):
        self.abort_over = abort_over
        self.excerpts = []
        self.warm_up_calls = 0
        self.on_progress = None

    def warm_up(self):
        self.warm_up_calls += 1

    def complete(self, prompt):
        excerpt = _excerpt_from_prompt(prompt)
        self.excerpts.append(excerpt)
        if len(excerpt) > self.abort_over:
            raise GenerationAborted("repetition_loop", "[{", 40, 1.0)
        return json.dumps([{"speaker": "narrator", "emotion": "neutral", "text": excerpt}],
                          ensure_ascii=False), 0.0


def _excerpt_from_prompt(prompt):
    """Read the story excerpt back out of a prompt (it is wrapped in
    triple double-quotes after the 'Story excerpt:' label)."""
    tail = prompt[prompt.rfind("Story excerpt:") + len("Story excerpt:"):]
    return tail.split('"""')[1].strip()


_SIX_SENTENCES = (
    "প্রথম বাক্যটি এখানে লেখা হলো যাতে এটি যথেষ্ট লম্বা হয়। দ্বিতীয় বাক্যটি এখানে লেখা হলো যাতে এটি যথেষ্ট লম্বা হয়। "
    "তৃতীয় বাক্যটি এখানে লেখা হলো যাতে এটি যথেষ্ট লম্বা হয়।\n"
    "চতুর্থ বাক্যটি এখানে লেখা হলো যাতে এটি যথেষ্ট লম্বা হয়। পঞ্চম বাক্যটি এখানে লেখা হলো যাতে এটি যথেষ্ট লম্বা হয়। "
    "ষষ্ঠ বাক্যটি এখানে লেখা হলো যাতে এটি যথেষ্ট লম্বা হয়।"
)


def test_aborted_chunk_is_split_in_half_and_recovered_without_losing_text():
    client = AbortingFake(abort_over=len(_SIX_SENTENCES) - 1)   # whole chunk too big, halves fine
    result = attribute(_SIX_SENTENCES, llm_client=client)

    summary = result.diagnostic_summary
    assert summary["generation_aborts"] == 1
    assert summary["chunks_split"] == 1
    assert summary["json_parse_failures"] == 0
    # all the source text survived, in order, via the two halves
    rejoined = " ".join(seg.text for seg in result.segments)
    assert _norm(rejoined) == _norm(_SIX_SENTENCES)
    assert not any(seg.low_confidence for seg in result.segments)


def test_an_aborted_prompt_is_never_retried_identically():
    """A looping generation tends to loop again -- retrying the same prompt
    would just double the wait. The model must be asked about HALVES instead."""
    client = AbortingFake(abort_over=len(_SIX_SENTENCES) - 1)
    attribute(_SIX_SENTENCES, llm_client=client)
    assert client.excerpts.count(client.excerpts[0]) == 1
    assert len(client.excerpts) == 3          # whole (aborted) + two halves
    assert max(len(e) for e in client.excerpts[1:]) < len(client.excerpts[0])


def test_if_even_the_halves_fail_the_text_is_kept_as_low_confidence_narration():
    client = AbortingFake(abort_over=10)      # everything aborts
    result = attribute(_SIX_SENTENCES, llm_client=client)

    assert len(client.excerpts) == 3          # bounded: whole + 2 halves, then stop
    assert result.diagnostic_summary["generation_aborts"] == 3
    assert result.diagnostic_summary["json_parse_failures"] == 0   # aborts are not parse failures
    assert all(seg.speaker == "narrator" and seg.low_confidence for seg in result.segments)
    assert _norm(" ".join(seg.text for seg in result.segments)) == _norm(_SIX_SENTENCES)


def test_a_short_chunk_that_aborts_is_not_split_it_is_kept_whole():
    short = "ছোট্ট একটি বাক্য।"
    client = AbortingFake(abort_over=1)
    result = attribute(short, llm_client=client)
    assert len(client.excerpts) == 1
    assert result.diagnostic_summary["chunks_split"] == 0
    assert result.segments[0].text == short and result.segments[0].low_confidence


def test_progress_callback_reports_every_part_and_finishes_at_one():
    long_story = "\n\n".join([_SIX_SENTENCES] * 3)          # several chunks
    reports = []
    client = FakeLLMClient([
        json.dumps([{"speaker": "narrator", "emotion": "neutral", "text": "x"}])
    ] * 10)
    attribute(long_story, llm_client=client, progress=lambda f, m: reports.append((f, m)))

    fractions = [f for f, _ in reports]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0
    assert fractions == sorted(fractions)
    assert any("Analysing part" in m for _, m in reports)
    assert reports[-1][1] == "Done"


# =============================================================================
# Revision 8 -- character_genders
# =============================================================================
import dataclasses

from layer2_attribution import config as _cfg
from layer2_attribution.schema import AttributionResult


class GenderFakeClient(FakeLLMClient):
    """FakeLLMClient plus complete_short(): answers gender questions by name
    and records them, separately from the chunk prompts in self.calls."""
    def __init__(self, responses, genders=None, raises=None):
        super().__init__(responses)
        self.genders = genders or {}
        self.raises = raises
        self.short_prompts = []

    def complete_short(self, prompt, max_tokens=None):
        self.short_prompts.append(prompt)
        if self.raises:
            raise self.raises
        name = prompt.split("Name: ")[1].split("\n")[0]
        return self.genders.get(name, "unknown"), 0.0


_G_STORY = (f"রবি বলল, {LQ}চলো যাই।{RQ}\n"
            f"মা বললেন, {LQ}সাবধানে যাস।{RQ}")
_G_RESPONSE = json.dumps([
    {"speaker": "narrator", "emotion": "neutral", "text": "রবি বলল,"},
    {"speaker": "রবি", "emotion": "joy", "text": "চলো যাই।"},
    {"speaker": "narrator", "emotion": "neutral", "text": "মা বললেন,"},
    {"speaker": "মা", "emotion": "neutral", "text": "সাবধানে যাস।"},
], ensure_ascii=False)


def test_result_built_without_genders_defaults_to_an_empty_dict():
    r = AttributionResult(segments=[], character_registry=[], diagnostic_summary={})
    assert r.character_genders == {}


def test_character_genders_cover_every_character_and_never_the_narrator():
    client = GenderFakeClient([_G_RESPONSE], genders={"রবি": "male"})
    result = attribute(_G_STORY, llm_client=client)

    assert result.character_registry == ["রবি", "মা"]
    assert result.character_genders == {"রবি": "male", "মা": "female"}
    assert list(result.character_genders) == result.character_registry
    assert "narrator" not in result.character_genders
    # মা is a kinship word -> settled in code. Only রবি needed the model.
    assert len(client.short_prompts) == 1 and "Name: রবি" in client.short_prompts[0]
    # ...and the chunk-level call was not touched by any of this
    assert len(client.calls) == 1


def test_gender_never_leaks_into_the_chunk_prompts_end_to_end():
    client = GenderFakeClient([_G_RESPONSE], genders={"রবি": "male"})
    attribute(_G_STORY, llm_client=client)
    for prompt in client.calls:
        assert "gender" not in prompt.lower() and "female" not in prompt.lower()


def test_gender_model_pass_can_be_switched_off_per_call():
    client = GenderFakeClient([_G_RESPONSE], genders={"রবি": "male"})
    result = attribute(_G_STORY, llm_client=client, infer_genders=False)
    assert client.short_prompts == []
    assert result.character_genders == {"রবি": "unknown", "মা": "female"}


def test_gender_model_pass_can_be_switched_off_in_config():
    client = GenderFakeClient([_G_RESPONSE], genders={"রবি": "male"})
    old = _cfg.INFER_GENDERS
    _cfg.INFER_GENDERS = False
    try:
        result = attribute(_G_STORY, llm_client=client)
    finally:
        _cfg.INFER_GENDERS = old
    assert client.short_prompts == []
    assert result.character_genders["রবি"] == "unknown"


def test_a_failing_gender_call_does_not_lose_the_attribution():
    client = GenderFakeClient([_G_RESPONSE], raises=ConnectionError("api went away"))
    result = attribute(_G_STORY, llm_client=client)
    assert len(result.segments) == 4                       # the real work is intact
    assert result.character_genders == {"রবি": "unknown", "মা": "female"}
    assert result.diagnostic_summary["gender_stats"]["model_failures"] == 1


def test_plain_clients_without_complete_short_still_work():
    """The existing simple fakes (and any custom client) have no
    complete_short(); they get kinship-only genders and no errors."""
    result = attribute(_G_STORY, llm_client=FakeLLMClient([_G_RESPONSE]))
    assert result.character_genders == {"রবি": "unknown", "মা": "female"}


def test_character_genders_survive_serialisation_for_layer_4():
    client = GenderFakeClient([_G_RESPONSE], genders={"রবি": "male"})
    result = attribute(_G_STORY, llm_client=client)
    as_dict = dataclasses.asdict(result)
    assert as_dict["character_genders"] == {"রবি": "male", "মা": "female"}
    assert json.loads(json.dumps(as_dict, ensure_ascii=False))["character_genders"]["মা"] == "female"


def test_gender_stats_are_reported_in_the_diagnostics():
    client = GenderFakeClient([_G_RESPONSE], genders={"রবি": "male"})
    stats = attribute(_G_STORY, llm_client=client).diagnostic_summary["gender_stats"]
    assert stats["from_kinship_name"] == 1 and stats["from_model"] == 1 and stats["unknown"] == 0


def test_progress_covers_the_gender_pass_and_still_ends_at_one():
    client = GenderFakeClient([_G_RESPONSE], genders={"রবি": "male"})
    reports = []
    attribute(_G_STORY, llm_client=client, progress=lambda f, m: reports.append((f, m)))
    fractions = [f for f, _ in reports]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert any("male or female" in m for _, m in reports)


def test_checkpoint_and_resume_completes_without_recomputing_done_chunks(tmp_path):
    story = ("রবি " * 300) + "\n\n" + f"রবি বলল, {LQ}চলো যাই।{RQ}"
    ckpt = tmp_path / "book.ckpt.jsonl"
    chunks = chunk_text(story)
    assert len(chunks) == 2

    class FlakySecondChunkClient:
        def __init__(self):
            self.calls = 0

        def warm_up(self):
            pass

        def complete(self, prompt):
            self.calls += 1
            if self.calls == 1:
                return json.dumps([{"speaker": "narrator", "emotion": "neutral", "text": chunks[0]}], ensure_ascii=False), 0.0
            raise RuntimeError("simulated interruption on chunk 2")

    # Run 1 writes chunk 1 to checkpoint then crashes on chunk 2
    try:
        attribute(story, llm_client=FlakySecondChunkClient(), checkpoint_path=ckpt)
    except RuntimeError:
        pass
    assert ckpt.is_file()

    # Run 2 resumes and ONLY calls the model for chunk 2, then deletes checkpoint
    resumed_client = FakeLLMClient([
        json.dumps([
            {"speaker": "narrator", "emotion": "neutral", "text": "রবি বলল,"},
            {"speaker": "রবি", "emotion": "joy", "text": "চলো যাই।"},
        ], ensure_ascii=False)
    ])
    result = attribute(story, llm_client=resumed_client, checkpoint_path=ckpt)
    assert len(resumed_client.calls) == 1
    assert result.character_registry == ["রবি"]
    assert not ckpt.exists()
