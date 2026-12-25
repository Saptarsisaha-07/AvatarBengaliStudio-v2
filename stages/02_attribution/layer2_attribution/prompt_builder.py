"""
Builds the character/emotion attribution prompt sent to the LLM API.
See the Layer 2 roadmap, Section 7, for the design rationale.

Revision history:
  - A NARRATION RULE was added and then REMOVED. It told the model that text
    outside quotation marks is always narration. It was redundant: the
    deterministic source grounding (source_grounding.py) guarantees that
    outcome in code. And it cost ~10% more prompt on a CPU-only machine
    that was already near its context limit -- the one model-visible change
    shipped just before a run that generated 6,400+ tokens and never
    finished. Don't add prompt text without measuring prompt + output
    against the context window (see tests/test_prompt_builder.py).
  - Added DIALOGUE-TAG RULE + a second few-shot example after real-model
    testing showed both Qwen and Llama mishandling the extremely common
    Bengali pattern '<Name> ... বলল, "<quote>"' -- Qwen never split it,
    Llama sometimes duplicated the dialogue text across two segments.
  - Added COVERAGE RULE after real-model testing showed both models
    occasionally emitting one giant segment that echoes the entire
    excerpt verbatim, IN ADDITION TO correctly decomposing the rest --
    duplicating content rather than covering it exactly once.
"""

from .config import EMOTION_VOCAB

_SYSTEM_INSTRUCTIONS_TEMPLATE = """You are a Bengali story analyst. Read the story excerpt and split it into segments, identifying who is speaking (the narrator, or a specific character) and what emotion they express.

Rules:
- Output STRICTLY a JSON array. No prose, no explanation, no markdown code fences -- just the raw JSON array and nothing else.
- Each element must have exactly these keys: "speaker", "emotion", "text".
- "speaker" is either the literal string "narrator", or a character's name exactly as it appears in the text.
- "emotion" must be exactly one of: {emotions}. Never invent a new emotion label.
- "text" must be the exact original Bengali text for that segment, unmodified -- do not paraphrase, translate, or summarize it.
- Narration text (scene descriptions, "he said" speech tags) is attributed to "narrator".
- CONSISTENCY RULE: if a speaker in this excerpt matches someone already in the "Known characters so far" list below -- by name, nickname, or a clear reference such as "his brother" or "she" -- you MUST use their exact name from that list. Never invent a new label for a character who already has one.
- DIALOGUE-TAG RULE: when a sentence contains a narration clause immediately followed by quoted dialogue in the SAME sentence (the pattern "<Name> ... বলল, "<quote>""), you MUST split it into TWO separate segments: (1) the narration/tag portion, up to and including the comma before the quotation mark, goes to "narrator"; (2) the quoted portion, with the quotation marks removed, goes to the character who is speaking. Never merge the tag and the dialogue into one segment attributed only to the character -- and never repeat the dialogue text in both segments. Also treat dash-led lines (— ...) as spoken dialogue by the speaker (drop the leading "—", never assign it to "narrator").
- COVERAGE RULE: every part of the excerpt must appear in exactly one segment -- never zero times, never more than once. Do NOT include any segment that repeats, echoes, or restates content already covered by another segment. Do NOT output a single segment whose text is the entire excerpt (or a large fraction of it) verbatim -- always break the excerpt into its individual narration and dialogue turns, as shown in the examples below.
- EMOTION CALIBRATION: choose the mildest emotion that genuinely fits the line. Reserve "anger" for clear hostility, shouting, or real rage -- impatience, hunger, mild complaints, or lighthearted teasing between friends are usually "neutral" or "joy" depending on tone, never "anger". If you are genuinely unsure between two emotions, prefer "neutral" over a stronger label.
- SPEAKER IDENTITY RULE: "speaker" must be either "narrator" or a single, specific, individually-named person -- never a collective or group word such as "সবাই" (everyone), "সকলে" (all), or "ওরা" (they). A sentence describing an action or scene involving a group, with no one individually speaking, is narration -- use "narrator" for it, not a group label."""

_FEW_SHOT_EXAMPLE_1 = """Example 1 -- narration and dialogue as separate sentences:
[
  {"speaker": "narrator", "emotion": "neutral", "text": "রবি জানালার কাছে দাঁড়িয়ে বলল,"},
  {"speaker": "রবি", "emotion": "sadness", "text": "আমি আর পারছি না।"}
]"""

_FEW_SHOT_EXAMPLE_2 = """Example 2 -- narration and dialogue combined in ONE sentence (the DIALOGUE-TAG RULE case -- this is the most common pattern, handle it the same way every time):
Input sentence: রাম ব্যাগটা তুলে নিয়ে বলল, "ঠিক আছে, চলো এখন যাই।"
Correct output (two segments, dialogue text appears only once, in the second segment):
[
  {"speaker": "narrator", "emotion": "neutral", "text": "রাম ব্যাগটা তুলে নিয়ে বলল,"},
  {"speaker": "রাম", "emotion": "neutral", "text": "ঠিক আছে, চলো এখন যাই।"}
]"""


def system_instructions(emotions=None) -> str:
    vocab = list(emotions) if emotions else EMOTION_VOCAB
    return _SYSTEM_INSTRUCTIONS_TEMPLATE.format(emotions=", ".join(vocab))


def build_prompt(chunk_text: str, known_characters_fragment: str, emotions=None) -> str:
    return f"""{system_instructions(emotions=emotions)}

{known_characters_fragment}

{_FEW_SHOT_EXAMPLE_1}

{_FEW_SHOT_EXAMPLE_2}

Now process this story excerpt. Output ONLY the JSON array (no fences or commentary). Cover every part of the excerpt once, and apply the DIALOGUE-TAG RULE wherever narration and dialogue share one sentence.

Story excerpt:
\"\"\"
{chunk_text}
\"\"\"
"""


def build_retry_prompt(original_prompt: str) -> str:
    """Used when the first attempt didn't parse as valid JSON."""
    return (
        original_prompt
        + "\n\nIMPORTANT: your previous response was not valid JSON. Output ONLY "
          "a raw JSON array, nothing else -- no markdown fences, no commentary, "
          "no leading or trailing text of any kind."
    )
