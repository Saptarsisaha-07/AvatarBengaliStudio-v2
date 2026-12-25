"""
Character gender inference -> AttributionResult.character_genders.

Consumed by Layer 4 (voice casting), which picks a male or female voice for
each character. Values are exactly "male" / "female" / "unknown".

What counts as evidence (and what does not)
-------------------------------------------
Bengali pronouns -- সে, তিনি, তার, তাকে -- carry NO gender, and Bengali verbs
do not inflect for it either, so neither is used anywhere in this module. The
cues that DO exist are:
  * the character's name, when it IS a kinship word or title (মা, বাবা, দিদি,
    দাদা, বৃদ্ধা, বৃদ্ধ ...);
  * kinship words/titles attached to the name in the story (রামদা, মিতাদি,
    দাদা রাম, রাম বাবু, লক্ষ্মী দেবী ...);
  * the character's actual given name, which only the model can judge.
If none of those settle it the answer is "unknown" -- a legitimate result,
and far better than a confident guess that gives a mother a father's voice.

Why a separate pass, and how it is kept cheap
---------------------------------------------
This is deliberately NOT part of the per-chunk prompt: that prompt is
budgeted (a longer one was a prime suspect in an 88-minute runaway), and it
is paid for on every chunk. Instead:
  1. kinship words are resolved in plain code -- no model call at all;
  2. only the characters still unresolved get one tiny model call each:
     a couple of short evidence sentences in, ONE word out (hard-capped at
     config.GENDER_MAX_TOKENS tokens, plus the usual wall-clock limit);
  3. a failed or garbled call yields "unknown" and never fails the whole
     attribution -- gender is an enrichment, not a reason to lose the result.
"""

import re
import unicodedata

from . import config
from .schema import GENDER_MALE, GENDER_FEMALE, GENDER_UNKNOWN

# ---------------------------------------------------------------------------
# Kinship / title words
# ---------------------------------------------------------------------------
# Words that can BE a character's name or title on their own (exact match).
# Kept to terms with an unambiguous gender; "বন্ধু" (friend) and similar
# neutral words are deliberately absent.
NAME_KINSHIP = {
    # male
    "বাবা": GENDER_MALE, "আব্বা": GENDER_MALE, "বাপি": GENDER_MALE,
    "দাদা": GENDER_MALE, "ভাই": GENDER_MALE, "ভাইয়া": GENDER_MALE,
    "কাকা": GENDER_MALE, "কাকু": GENDER_MALE, "মামা": GENDER_MALE,
    "জেঠু": GENDER_MALE, "জ্যাঠা": GENDER_MALE, "জ্যাঠামশাই": GENDER_MALE,
    "মেসো": GENDER_MALE, "পিসেমশাই": GENDER_MALE, "ঠাকুরদা": GENDER_MALE,
    "ঠাকুরদাদা": GENDER_MALE, "দাদু": GENDER_MALE, "ছেলে": GENDER_MALE,
    "স্বামী": GENDER_MALE, "শ্বশুর": GENDER_MALE, "বৃদ্ধ": GENDER_MALE,
    "যুবক": GENDER_MALE, "ভদ্রলোক": GENDER_MALE,
    # female
    "মা": GENDER_FEMALE, "আম্মা": GENDER_FEMALE, "মামণি": GENDER_FEMALE,
    "মাম্মি": GENDER_FEMALE, "দিদি": GENDER_FEMALE, "দিদা": GENDER_FEMALE,
    "দিদিমা": GENDER_FEMALE, "ঠাকুমা": GENDER_FEMALE, "ঠাম্মা": GENDER_FEMALE,
    "বোন": GENDER_FEMALE, "কাকিমা": GENDER_FEMALE, "কাকি": GENDER_FEMALE,
    "মামি": GENDER_FEMALE, "মামিমা": GENDER_FEMALE, "মাসি": GENDER_FEMALE,
    "মাসিমা": GENDER_FEMALE, "পিসি": GENDER_FEMALE, "পিসিমা": GENDER_FEMALE,
    "বৌদি": GENDER_FEMALE, "বউ": GENDER_FEMALE, "বৌ": GENDER_FEMALE,
    "মেয়ে": GENDER_FEMALE, "স্ত্রী": GENDER_FEMALE, "শাশুড়ি": GENDER_FEMALE,
    "বৃদ্ধা": GENDER_FEMALE, "যুবতী": GENDER_FEMALE, "মহিলা": GENDER_FEMALE,
    "ভদ্রমহিলা": GENDER_FEMALE,
}

# Words that attach AFTER a name: রাম+দা, মিতা+দি, রাম বাবু, লক্ষ্মী দেবী.
ATTACHED_SUFFIX = {
    "দা": GENDER_MALE, "দাদা": GENDER_MALE, "ভাই": GENDER_MALE,
    "ভাইয়া": GENDER_MALE, "বাবু": GENDER_MALE, "কাকা": GENDER_MALE,
    "কাকু": GENDER_MALE, "মামা": GENDER_MALE, "জেঠু": GENDER_MALE,
    "সাহেব": GENDER_MALE, "মশাই": GENDER_MALE,
    "দি": GENDER_FEMALE, "দিদি": GENDER_FEMALE, "বৌদি": GENDER_FEMALE,
    "দেবী": GENDER_FEMALE, "কাকিমা": GENDER_FEMALE, "মাসিমা": GENDER_FEMALE,
    "পিসিমা": GENDER_FEMALE, "মামি": GENDER_FEMALE, "মামিমা": GENDER_FEMALE,
    "কাকি": GENDER_FEMALE, "মাসি": GENDER_FEMALE, "পিসি": GENDER_FEMALE,
    "বউ": GENDER_FEMALE,
}

# Words that attach BEFORE a name: দাদা রাম, দিদি মিতা, শ্রীমতী সীমা.
PREFIX_TERM = {
    "দাদা": GENDER_MALE, "ভাই": GENDER_MALE, "কাকা": GENDER_MALE,
    "কাকু": GENDER_MALE, "মামা": GENDER_MALE, "জেঠু": GENDER_MALE,
    "শ্রীযুক্ত": GENDER_MALE,
    "দিদি": GENDER_FEMALE, "বৌদি": GENDER_FEMALE, "কাকিমা": GENDER_FEMALE,
    "মাসিমা": GENDER_FEMALE, "পিসিমা": GENDER_FEMALE, "মামিমা": GENDER_FEMALE,
    "শ্রীমতী": GENDER_FEMALE, "বউ": GENDER_FEMALE,
}

# "দা" is also a real word (a machete) and "দি" is short: only trust these two
# when glued to the name or joined with a hyphen, never as a separate word.
_ONLY_GLUED = {"দা", "দি"}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _is_word_char(ch: str) -> bool:
    # NOT str.isalnum()/\\b: Bengali vowel signs are combining marks (category
    # M), which those treat as non-word characters and would mis-place word
    # boundaries around.
    return unicodedata.category(ch)[0] in ("L", "M", "N")


def _boundary_before(text: str, i: int) -> bool:
    return i == 0 or not _is_word_char(text[i - 1])


def _boundary_after(text: str, end: int) -> bool:
    return end >= len(text) or not _is_word_char(text[end])


def _occurs(text: str, needle: str) -> bool:
    """needle occurs in text as a whole word (or word group)."""
    start = 0
    while True:
        i = text.find(needle, start)
        if i == -1:
            return False
        if _boundary_before(text, i) and _boundary_after(text, i + len(needle)):
            return True
        start = i + 1


# ---------------------------------------------------------------------------
# Deterministic cues
# ---------------------------------------------------------------------------
def _gender_from_name(name: str):
    """Gender implied by the name string alone, or None."""
    n = _nfc(name.strip())
    if n in NAME_KINSHIP:
        return NAME_KINSHIP[n]

    tokens = n.split()
    if len(tokens) > 1:
        found = set()
        if tokens[-1] in ATTACHED_SUFFIX and tokens[-1] not in _ONLY_GLUED:
            found.add(ATTACHED_SUFFIX[tokens[-1]])
        first = tokens[0]
        if first in PREFIX_TERM:
            found.add(PREFIX_TERM[first])
        if len(found) == 1:
            return found.pop()
    return None


def _gender_from_source_cues(name: str, text: str, _norm_text: str | None = None):
    """Gender from kinship words attached to the name somewhere in the story
    (রামদা, মিতা দিদি, দাদা রাম ...). None if there's no cue or the cues
    conflict -- the model then gets to look at the evidence instead."""
    name = _nfc(name.strip())
    norm_text = _norm_text if _norm_text is not None else _nfc(text)
    if not name or name not in norm_text:
        return None
    found = set()

    for term, gender in ATTACHED_SUFFIX.items():
        if term not in norm_text:
            continue
        seps = ("", "-") if term in _ONLY_GLUED else ("", " ", "-")
        if any(_occurs(norm_text, name + sep + term) for sep in seps):
            found.add(gender)

    for term, gender in PREFIX_TERM.items():
        if term not in norm_text:
            continue
        if any(_occurs(norm_text, term + sep + name) for sep in ("", " ")):
            found.add(gender)

    return found.pop() if len(found) == 1 else None


# ---------------------------------------------------------------------------
# The model pass (only for characters the code could not settle)
# ---------------------------------------------------------------------------
# Static instructions FIRST, per-character part LAST: the instructions are
# identical on every call, so a server that reuses a shared prompt prefix
# only has to read the short tail.
_GENDER_PROMPT = """Given a Bengali story character name and sentences mentioning them, decide if the character is male, female, or unknown.

Rules:
- Use the character's given name (e.g. রাম=male, মিতা=female) and kinship/title words (মা, বাবা, দিদি, দাদা, বৃদ্ধা, বৃদ্ধ, বাবু, দেবী).
- Do NOT use the pronouns সে, তিনি, তার or তাকে (they carry no gender).
- Only answer unknown if the name is unisex/unfamiliar AND no kinship words clarify it.

Answer with exactly one word: male, female, or unknown.

Name: {name}
Sentences:
{sentences}
Answer:"""

_SENTENCE_SPLIT = re.compile(r"(?<=[।!?])\s+|\n+")
_WORD = re.compile(r"[^\s।,;:!?\"“”‘’()\-—–…]+")


def _mentions_kinship_word(sentence: str) -> bool:
    """For RANKING evidence only. Whole-word match, allowing an inflection
    on longer terms (বাবার, দিদিকে); the 1-2 letter terms (মা, বউ) must match
    exactly, since মা is also the start of মাটি, মাথা ..."""
    for word in _WORD.findall(sentence):
        if word in NAME_KINSHIP:
            return True
        if any(len(k) >= 3 and word.startswith(k) for k in NAME_KINSHIP):
            return True
    return False


def _window(sentence: str, name: str, width: int) -> str:
    if len(sentence) <= width:
        return sentence
    idx = max(sentence.find(name), 0)
    start = max(0, min(idx - width // 2, len(sentence) - width))
    piece = sentence[start:start + width]
    while piece and unicodedata.category(piece[0])[0] == "M":
        piece = piece[1:]          # don't start on a dangling vowel sign
    return ("…" if start > 0 else "") + piece + ("…" if start + width < len(sentence) else "")


def _evidence(name: str, text: str, _sentences: list[str] | None = None):
    n = config.GENDER_EVIDENCE_SENTENCES
    width = config.GENDER_EVIDENCE_CHARS
    sentences = (
        _sentences
        if _sentences is not None
        else [s.strip() for s in _SENTENCE_SPLIT.split(_nfc(text)) if s and s.strip()]
    )
    hits = [s for s in sentences if name in s]
    # Sentences with a kinship word carry the signal. Stable sort keeps story
    # order within each group.
    hits.sort(key=lambda s: 0 if _mentions_kinship_word(s) else 1)
    return [_window(s, name, width) for s in hits[:n]]


def build_gender_prompt(name: str, evidence) -> str:
    lines = "\n".join(f"- {e}" for e in evidence) if evidence else "- (none found)"
    return _GENDER_PROMPT.format(name=name, sentences=lines)


def parse_gender_answer(raw) -> str:
    """Model output -> male / female / unknown. Anything it doesn't clearly
    say becomes unknown: a wrong gender is worse than none."""
    if not isinstance(raw, str):
        return GENDER_UNKNOWN
    words = re.findall(r"[a-z]+", raw.lower())
    valid = (GENDER_MALE, GENDER_FEMALE, GENDER_UNKNOWN)
    if any(w in ("not", "no", "neither", "nor", "isnt") for w in words):
        return GENDER_UNKNOWN       # "not male" must never read as "male"
    if words and words[0] in valid:
        # "female, because ..." is fine; "male or female" names both -> unclear
        if any(w in valid and w != words[0] for w in words[:4]):
            return GENDER_UNKNOWN
        return words[0]
    # tolerate a short wrapper ("Answer: female"), nothing longer
    if len(words) <= 3:
        present = {w for w in words if w in valid}
        if len(present) == 1:
            return present.pop()
    return GENDER_UNKNOWN


def infer_character_genders(names, text, client=None, progress=None, use_model=True):
    """
    Returns (genders, stats).

    genders: {name: "male" | "female" | "unknown"} with EXACTLY one entry per
             name, in the order given.
    stats:   how each answer was reached -- from_kinship_name,
             from_source_cue, from_model, unknown, model_failures.

    The model is only asked for names the code couldn't settle, and only if
    `client` offers complete_short() (clients without it, e.g. simple test
    fakes, get the kinship-only result, never an error) and the pass hasn't
    been switched off.
    """
    stats = {"from_kinship_name": 0, "from_source_cue": 0, "from_model": 0,
             "unknown": 0, "model_failures": 0}
    genders = {}
    pending = []

    # Pre-normalize and pre-split sentences once so 200-page books with dozens
    # of characters run in O(book_len) instead of O(num_chars * book_len).
    norm_text = _nfc(text)
    sentences = None
    ask = getattr(client, "complete_short", None) if (client is not None and use_model) else None

    for name in names:
        g = _gender_from_name(name)
        if g:
            stats["from_kinship_name"] += 1
            genders[name] = g
            continue
        g = _gender_from_source_cues(name, text, _norm_text=norm_text)
        if g:
            stats["from_source_cue"] += 1
            genders[name] = g
            continue
        pending.append(name)

    if pending and ask is not None:
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(norm_text) if s and s.strip()]

    for i, name in enumerate(pending):
        g = GENDER_UNKNOWN
        if ask is not None:
            if progress is not None:
                progress(i / len(pending), f"Working out who is male or female: {name} ({i + 1} of {len(pending)})...")
            try:
                raw, _elapsed = ask(build_gender_prompt(name, _evidence(name, norm_text, _sentences=sentences)))
                g = parse_gender_answer(raw)
            except Exception:
                # Deliberately broad. A timeout, a dropped connection or a
                # garbled reply here must cost one "unknown", not the whole
                # attribution the user already waited minutes for.
                stats["model_failures"] += 1
                g = GENDER_UNKNOWN
        if g == GENDER_UNKNOWN:
            stats["unknown"] += 1
        else:
            stats["from_model"] += 1
        genders[name] = g

    return {name: genders[name] for name in names}, stats
