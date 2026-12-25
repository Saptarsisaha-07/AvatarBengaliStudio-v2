"""
Deterministic (non-LLM) fix for the narration-tag + dialogue merge problem.

Real testing showed Qwen consistently attributing sentences like
'রাম ব্যাগটা তুলে নিয়ে বলল, "ঠিক আছে..."' entirely to the character, never
splitting off the narration tag -- even after two rounds of prompt fixes.
Rather than more prompt tuning, this is handled as a mechanical
post-processing step: the split point is syntactically detectable, so it
doesn't need to depend on model compliance at all.

Revision note: the first version of this fix found the opening quote
correctly but then took everything to the end of the string as "dialogue",
which silently absorbed any trailing narration after the closing quote
(e.g. '"...গেছে!" পাঁচজন একসঙ্গে দৌড়ে...' -- the running-to-the-train part
got merged into the character's line instead of staying narration). This
version finds the matching CLOSING quote and produces a proper three-way
split when there's trailing content: narrator-tag / character-dialogue /
narrator-trailing.
"""

import re

_QUOTE_CHARS = '"\u201c\u201d'

# Maps an opening quote character to the character that closes it. A
# straight double-quote closes with itself; curly quotes are paired.
_QUOTE_CLOSERS = {
    '"': '"',
    "\u201c": "\u201d",  # “ closes with ”
}

_NARRATION_VERB_HINTS = [
    "বলল", "বললেন", "বলে", "বলছে", "বলছিল", "বলতে", "বলেছিল",
    "জিজ্ঞেস", "চিৎকার", "ডাকল", "ডাকলেন", "ফিসফিস",
]

_FIRST_QUOTE_RE = re.compile(f"[{_QUOTE_CHARS}]")

# A complete narration sentence followed by a separate quoted sentence:
#   সোহা অবাক হয়ে তার কাছে এগিয়ে গেল। “কী বলছিস? কোথায়?”
# There's no comma and no speech verb here, so the comma-verb rule below
# can't see it. (Observed with Qwen.) To keep false positives down, this
# form additionally requires the narration to mention the speaker by name --
# narration about a character almost always does, while a character's own
# speech that merely contains a nested quote almost never names themselves.
_SENTENCE_FINAL_CHARS = "।!?"


def split_narration_tag_and_dialogue(speaker: str, text: str):
    """
    Returns a list of (speaker, text) pairs -- one, two, or three entries.

    Two-way split: "<tag>, "<dialogue>"" with nothing after the closing
    quote -> [("narrator", tag), (speaker, dialogue)].

    Three-way split: "<tag>, "<dialogue>" <trailing narration>" ->
    [("narrator", tag), (speaker, dialogue), ("narrator", trailing)].

    Returns [(speaker, text)] unchanged when there's no dialogue-tag
    pattern to split (including narrator's own segments, and segments the
    model already split correctly itself).
    """
    if speaker == "narrator":
        return [(speaker, text)]

    match = _FIRST_QUOTE_RE.search(text)
    if not match:
        return [(speaker, text)]

    open_char = match.group(0)
    quote_pos = match.start()
    before = text[:quote_pos].rstrip()

    if not before:
        return [(speaker, text)]

    if before.endswith(","):
        # "<narration> <speech verb>, "<dialogue>""
        if not any(hint in before for hint in _NARRATION_VERB_HINTS):
            return [(speaker, text)]
    elif before[-1] in _SENTENCE_FINAL_CHARS:
        # "<complete narration sentence about the speaker>। "<dialogue>""
        if speaker not in before:
            return [(speaker, text)]
    else:
        return [(speaker, text)]

    close_char = _QUOTE_CLOSERS.get(open_char, open_char)
    dialogue_start = quote_pos + 1
    close_pos = text.find(close_char, dialogue_start)

    if close_pos == -1:
        # No matching closing quote in the text at all -- fall back to
        # taking the rest of the string as dialogue, stray quote chars
        # stripped. (Better than refusing to split at all.)
        dialogue = text[dialogue_start:]
        for q in _QUOTE_CHARS:
            dialogue = dialogue.replace(q, "")
        dialogue = dialogue.strip()
        if not dialogue:
            return [(speaker, text)]
        return [("narrator", before), (speaker, dialogue)]

    dialogue = text[dialogue_start:close_pos].strip()
    trailing = text[close_pos + 1:].strip()

    if not dialogue:
        return [(speaker, text)]

    result = [("narrator", before), (speaker, dialogue)]
    if trailing:
        result.append(("narrator", trailing))
    return result
