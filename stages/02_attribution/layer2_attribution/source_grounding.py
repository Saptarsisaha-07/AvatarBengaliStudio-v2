"""
Source grounding -- checks the LLM's speaker attribution against what the
SOURCE TEXT itself says is dialogue.

Why this exists
---------------
Real testing showed Qwen attributing plain narration ("রাম চাবিটা নিয়ে বাক্সটা
খুলল।") to the character it's about, and merging a narration sentence with
the quoted line that follows it ("সোহা অবাক হয়ে ... গেল। “কী বলছিস?”") into
one segment. A "no quote marks => narrator" rule can't fix this, because a
correctly-split dialogue segment ALSO has no quote marks (the model strips
them, as instructed). So instead of guessing from the segment alone, we
look at the source: the author already told us what is spoken aloud, by
putting it inside quotation marks (“ ” or " ") or on a dash-led line
(— ...). Anything outside those marks is narration, by definition.

What it does
------------
For a segment the model attributed to a character:
  1. Find that segment's text inside the source chunk (matching on letters
     only, so punctuation/whitespace/quote differences don't break it).
  2. Cut the matched range wherever the source switches between narration
     and quoted dialogue.
  3. Narration pieces -> "narrator". Dialogue pieces -> the character.
  The text of each piece is taken from the source itself, which also
  restores exact punctuation.

Safety rails (all of these default to "do nothing"):
  - No dialogue marks detected in the chunk -> no grounding at all.
  - The segment can't be located in the source (the model paraphrased) ->
    untouched; the regex splitter in dialogue_splitter.py is the fallback.
  - The phrase occurs in several places that disagree about being dialogue
    -> untouched (ambiguous).
  - convention_is_reliable(): grounding only runs if the model's own
    character segments mostly land inside real dialogue marks. If they
    don't (e.g. a story that doesn't mark dialogue at all, with one stray
    quoted word somewhere), we refuse to touch anything rather than risk
    flipping real dialogue to the narrator.
"""

import unicodedata

# ---------------------------------------------------------------------------
# Punctuation drift fix
# ---------------------------------------------------------------------------
# Qwen is trained heavily on Chinese and, partway through a long generation,
# sometimes emits full-width CJK punctuation in place of Bengali/ASCII ones
# (observed: "。" for "।" and "？" for "?"). Layer 3 keys its pauses off "।",
# and a TTS engine may read or drop the CJK marks, so map them back.
_CJK_PUNCT_MAP = {
    "\u3002": "\u0964",  # 。  ->  ।  (Bengali danda)
    "\uff61": "\u0964",  # ｡  ->  ।
    "\uff1f": "?",       # ？ ->  ?
    "\uff01": "!",       # ！ ->  !
    "\uff0c": ",",       # ， ->  ,
    "\uff1a": ":",       # ： ->  :
    "\uff1b": ";",       # ； ->  ;
}
_CJK_TRANSLATION = str.maketrans(_CJK_PUNCT_MAP)


def normalize_punctuation(text: str) -> str:
    return text.translate(_CJK_TRANSLATION)


# ---------------------------------------------------------------------------
# Character helpers
# ---------------------------------------------------------------------------
NARRATION, DIALOGUE, DELIMITER = 0, 1, 2

_OPEN_TO_CLOSE = {"\u201c": "\u201d", '"': '"'}   # “ -> ”   " -> "
_DANGLING_CLOSER = "\u201d"
_DASH_CHARS = ("\u2014", "\u2013", "\u2015")      # —  –  ―


def _is_content_char(ch: str) -> bool:
    """Letters, combining marks (Bengali vowel signs, virama, nukta...) and
    digits. Everything else -- whitespace, punctuation, quotes, ZWJ -- is
    ignored when matching, so cosmetic differences can't break alignment."""
    return unicodedata.category(ch)[0] in ("L", "M", "N")


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "P"


def _has_content(s: str) -> bool:
    return any(_is_content_char(c) for c in s)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return "".join(c for c in s if _is_content_char(c))


# ---------------------------------------------------------------------------
# Per-character dialogue map
# ---------------------------------------------------------------------------
def _compute_flags(t: str) -> list:
    """
    flags[i] is NARRATION, DIALOGUE, or DELIMITER (the quote/dash character
    itself) for every character of t.

    Unmatched quotes are handled leniently on purpose -- the chunker can cut
    a long paragraph so that a quote's opener and closer land in different
    chunks, and the unsafe error here is flagging real dialogue as
    narration. So an unterminated opener makes the rest of the chunk
    dialogue, and a dangling closer makes everything before it dialogue.
    """
    n = len(t)
    flags = [NARRATION] * n
    i = 0
    last_boundary = 0

    while i < n:
        ch = t[i]
        if ch in _OPEN_TO_CLOSE:
            j = t.find(_OPEN_TO_CLOSE[ch], i + 1)
            if j == -1:
                flags[i] = DELIMITER
                for k in range(i + 1, n):
                    if flags[k] == NARRATION:
                        flags[k] = DIALOGUE
                break
            flags[i] = flags[j] = DELIMITER
            for k in range(i + 1, j):
                flags[k] = DIALOGUE
            i = j + 1
            last_boundary = i
            continue
        if ch == _DANGLING_CLOSER:
            flags[i] = DELIMITER
            for k in range(last_boundary, i):
                if flags[k] == NARRATION:
                    flags[k] = DIALOGUE
            last_boundary = i + 1
        i += 1

    _mark_dash_dialogue(t, flags)
    return flags


def _mark_dash_dialogue(t: str, flags: list) -> None:
    """Dash-led dialogue ('— বাবা, তুমি যাবে না?'), the other common Bengali
    convention. The whole rest of a line starting with a dash is dialogue."""
    pos = 0
    for line in t.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped:
            first = pos + (len(line) - len(stripped))
            ch = t[first]
            is_dash = ch in _DASH_CHARS or (ch == "-" and t[first + 1:first + 2] == " ")
            if is_dash and flags[first] == NARRATION:
                flags[first] = DELIMITER
                end = pos + len(line.rstrip("\r\n"))
                for k in range(first + 1, end):
                    if flags[k] == NARRATION:
                        flags[k] = DIALOGUE
        pos += len(line)


# ---------------------------------------------------------------------------
# The grounder
# ---------------------------------------------------------------------------
class ChunkGrounding:
    MIN_ALIGN_CONTENT_CHARS = 3   # too short to locate reliably
    MAX_OCCURRENCES = 8
    RELIABLE_MIN_RATIO = 0.3

    def __init__(self, chunk_text: str):
        self.text = unicodedata.normalize("NFC", chunk_text)
        self.flags = _compute_flags(self.text)
        self.has_dialogue = any(f == DIALOGUE for f in self.flags)

        chars, mapping = [], []
        for i, ch in enumerate(self.text):
            if _is_content_char(ch):
                chars.append(ch)
                mapping.append(i)
        self._norm = "".join(chars)
        self._norm_to_orig = mapping

    # -- locating ----------------------------------------------------------
    def _occurrences(self, seg_norm: str) -> list:
        found, start = [], 0
        while len(found) < self.MAX_OCCURRENCES:
            p = self._norm.find(seg_norm, start)
            if p == -1:
                break
            found.append(p)
            start = p + 1
        return found

    def _partition(self, start: int, end: int) -> list:
        """Cut text[start:end] into [(kind, text), ...] at every
        narration/dialogue boundary. Delimiter characters are dropped."""
        runs = []
        cur_kind, cur_start = None, None

        def flush(upto):
            if cur_kind is None:
                return
            piece = " ".join(self.text[cur_start:upto].split())
            if _has_content(piece):
                runs.append((cur_kind, piece))

        for i in range(start, end):
            f = self.flags[i]
            if f == DELIMITER:
                flush(i)
                cur_kind = None
                continue
            kind = DIALOGUE if f == DIALOGUE else NARRATION
            if cur_kind is None:
                cur_kind, cur_start = kind, i
            elif kind != cur_kind:
                flush(i)
                cur_kind, cur_start = kind, i
        flush(end)

        merged = []
        for kind, piece in runs:
            if merged and merged[-1][0] == kind:
                merged[-1] = (kind, merged[-1][1] + " " + piece)
            else:
                merged.append((kind, piece))
        return merged

    def _runs_at(self, pos: int, length: int) -> list:
        start = self._norm_to_orig[pos]
        end = self._norm_to_orig[pos + length - 1] + 1
        # pull in punctuation glued to either edge ("...গেছে!" / "…আমি")
        while end < len(self.text) and self.flags[end] != DELIMITER and _is_punct(self.text[end]):
            end += 1
        while start > 0 and self.flags[start - 1] != DELIMITER and _is_punct(self.text[start - 1]):
            start -= 1
        return self._partition(start, end)

    # -- public ------------------------------------------------------------
    def analyze(self, text: str):
        """Returns [(kind, text), ...] for the segment, or None if there is
        nothing reliable to say about it."""
        if not self.has_dialogue:
            return None
        seg_norm = _norm(text)
        if len(seg_norm) < self.MIN_ALIGN_CONTENT_CHARS:
            return None
        occurrences = self._occurrences(seg_norm)
        if not occurrences:
            return None

        results = [self._runs_at(p, len(seg_norm)) for p in occurrences]
        if any(not r for r in results):
            return None
        # If the same phrase sits in places that disagree about whether it
        # is spoken, we can't tell which one the model meant -- leave it.
        if len({any(k == DIALOGUE for k, _ in r) for r in results}) > 1:
            return None
        return results[0]

    def reconcile(self, speaker: str, text: str):
        """[(speaker, text), ...] with narration reassigned to 'narrator',
        or None if grounding has nothing reliable to say."""
        runs = self.analyze(text)
        if runs is None:
            return None
        return [(speaker if kind == DIALOGUE else "narrator", piece) for kind, piece in runs]

    def convention_is_reliable(self, items) -> bool:
        """
        items: iterable of (speaker, text) for ONE chunk. True only if the
        model's own character segments mostly fall inside real dialogue
        marks -- i.e. the chunk really does use quote/dash dialogue and the
        model is mostly right about it. This is what stops a story with no
        dialogue marks (plus one stray quoted word) from having its real
        dialogue flipped to the narrator.
        """
        in_dialogue = narration_only = 0
        for speaker, text in items:
            if speaker == "narrator":
                continue
            runs = self.analyze(text)
            if runs is None:
                continue
            if any(k == DIALOGUE for k, _ in runs):
                in_dialogue += 1
            else:
                narration_only += 1
        if in_dialogue == 0:
            return False
        return in_dialogue / (in_dialogue + narration_only) >= self.RELIABLE_MIN_RATIO
