"""
punct_guide.py
--------------
Corrects the PUNCTUATION of an OCR'd page using the PDF's own text layer.

WHY THIS EXISTS. A PDF exported from Word or Google Docs with a broken font
mapping has a text layer whose Bengali LETTERS are garbage -- but whose Latin
letters and whose punctuation marks are intact, because they come from a
different, correctly-mapped font. Those pages are OCR'd (the layer cannot be
read), and OCR is where the punctuation slips happen on them:

    printed "dark।"       OCR "dark!"        (danda read as an exclamation mark)
    printed "‘অর্ণব"       OCR "অর্ণব"         (opening quote lost)
    printed "দিস।’”"       OCR "দিস।””"        (a ’ read as ”)

The text layer still holds the right marks, and it describes the same words
in the same order as the OCR output. So the two token streams are lined up
and, where an aligned pair of tokens differs ONLY in the punctuation glued to
its ends, the layer's punctuation wins. The Bengali letters are never touched:
the layer's letters are the damaged part and are not used for anything here.

HOW IT STAYS SAFE (a wrong "fix" here would be worse than none):

  1. Alignment is a global one over the whole page (Needleman-Wunsch), scored
     so that a Latin word must match exactly, a Bengali token must be of a
     similar length, and an unmatched token costs something. A token pair is
     only "good" if it scores above zero; the rest are ignored.
  2. The page is only touched when the two texts clearly agree already: enough
     tokens aligned well, and at least 90% of the aligned tokens carrying
     IDENTICAL end punctuation. A layer whose punctuation is itself mis-mapped
     (a legacy font that puts a different character where "।" should be)
     disagrees all over the page and so changes nothing.
  3. Only like-for-like changes are made: a quote mark may become another
     quote mark, a sentence mark (। ! ? . , ; :) another sentence mark, and a
     missing quote or sentence mark may be added. Nothing is ever deleted, and
     dashes, ellipses, brackets and letters are never changed.
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

KIND = "punctuation_from_text_layer"

_LATIN_CORE_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")
_STRIP_CHARS = "\"'“”‘’()[]{}!?.,;:|~+^`<>_=…।॥—–- "


def _split_token(s: str) -> Tuple[str, str, str]:
    core = s.strip(_STRIP_CHARS)
    if not core:
        return s, "", ""
    start = s.find(core)
    return s[:start], core, s[start + len(core):]

QUOTE_MARKS = set("'\"‘’“”")
SENTENCE_MARKS = set("।!?.,;:")
ADDABLE_MARKS = QUOTE_MARKS | SENTENCE_MARKS

# Alignment scores (see _similarity).
GAP = -1.5
LATIN_MATCH = 4.0
LATIN_MISMATCH = -3.0
BENGALI_SIMILAR_BASE = 2.0
BENGALI_DISSIMILAR = -2.0
LENGTH_SLACK = 0.25          # of the longer token; at least one letter either way

# Gates: when is a page trusted enough for the layer to correct it?
MIN_TOKENS = 20
MIN_ALIGNED_SHARE = 0.70     # good pairs / the shorter of the two token lists
MIN_AGREEMENT = 0.90         # good pairs whose end punctuation already matches
MIN_RUN = 3                  # a token is only changed inside a run of this many good pairs ...
MAX_RUN_GAP = 2              # ... where neighbours may have up to this many unmatched tokens between them
                             # (a layer often splits one printed word into two or three pieces)
MAX_CELLS = 1_500_000        # alignment table size cap (pages with ~1,200 tokens)

_TOKEN_RE = re.compile(r"\S+")


# A text layer may only guide a page when it is mostly Bengali Unicode: that is
# the signature of a damaged-font export (right script, wrong letters), where
# the punctuation is intact. A layer of plain Latin/legacy-encoded characters
# says nothing reliable about the Bengali punctuation.
MIN_LAYER_BENGALI_RATIO = 0.3


def layer_can_guide(layer_text: str, bengali_ratio: float) -> bool:
    """True when `layer_text` (a page's direct text) is the kind of damaged layer whose punctuation can be trusted."""
    return bool(layer_text and layer_text.strip()) and bengali_ratio >= MIN_LAYER_BENGALI_RATIO


def _same_family(a: str, b: str) -> bool:
    return (a in QUOTE_MARKS and b in QUOTE_MARKS) or (a in SENTENCE_MARKS and b in SENTENCE_MARKS)


def align_marks(ocr_marks: str, layer_marks: str) -> Optional[str]:
    """
    The punctuation the OCR token's edge should carry, given what the layer
    has there: the layer's marks when the OCR's marks can be turned into them
    by like-for-like steps only, otherwise None (leave the edge alone).

    The steps allowed are: a quote becomes another quote, a sentence mark
    becomes another sentence mark, and a missing quote / sentence mark is
    added. A mark the layer lacks is never removed -- so "!" -> "।" and
    "”" -> "’”" are fine, while "—" -> "" or "…" -> "।" are not.
    """
    if ocr_marks == layer_marks:
        return ocr_marks
    n, m = len(ocr_marks), len(layer_marks)
    # ok[i][j]: ocr_marks[:i] can become layer_marks[:j]
    ok = [[False] * (m + 1) for _ in range(n + 1)]
    ok[0][0] = True
    for i in range(n + 1):
        for j in range(m + 1):
            if not ok[i][j]:
                continue
            if i < n and j < m and (ocr_marks[i] == layer_marks[j] or _same_family(ocr_marks[i], layer_marks[j])):
                ok[i + 1][j + 1] = True
            if j < m and layer_marks[j] in ADDABLE_MARKS:
                ok[i][j + 1] = True
    return layer_marks if ok[n][m] else None


def _split(token: str):
    prefix, core, suffix = _split_token(token)
    if not core:
        return token, "", ""
    return prefix, core, suffix


def _is_latin(core: str) -> bool:
    return bool(core) and bool(_LATIN_CORE_RE.match(core))


def _similarity(o: tuple, l: tuple) -> float:
    """How well an OCR token and a layer token can be the same word (see the module docstring)."""
    _, co, _ = o
    _, cl, _ = l
    if not co and not cl:                       # two bare punctuation tokens
        return 1.0 if o[0] == l[0] else -1.0
    if not co or not cl:
        return -2.0
    if _is_latin(co) or _is_latin(cl):
        if _is_latin(co) and _is_latin(cl) and co.lower() == cl.lower():
            return LATIN_MATCH
        return LATIN_MISMATCH
    a, b = len(co), len(cl)
    slack = max(1, int(round(LENGTH_SLACK * max(a, b))))
    if abs(a - b) <= slack:
        return BENGALI_SIMILAR_BASE - 0.5 * abs(a - b)
    return BENGALI_DISSIMILAR


def _token_key(part: tuple):
    """Precompute alignment attributes once per token instead of per (i, j) cell."""
    pre, core, _ = part
    if not core:
        return (0, pre, 0)
    if _LATIN_CORE_RE.match(core):
        return (1, core.lower(), len(core))
    return (2, None, len(core))


_SLACK_TABLE = tuple(max(1, int(round(LENGTH_SLACK * k))) for k in range(256))


def _align(o_parts: List[tuple], l_parts: List[tuple]) -> List[Tuple[int, int]]:
    """Global alignment; returns the (ocr_index, layer_index) pairs matched on the diagonal."""
    n, m = len(o_parts), len(l_parts)
    o_keys = [_token_key(p) for p in o_parts]
    l_keys = [_token_key(p) for p in l_parts]

    gap = GAP
    latin_match = LATIN_MATCH
    latin_mismatch = LATIN_MISMATCH
    bn_base = BENGALI_SIMILAR_BASE
    bn_dissim = BENGALI_DISSIMILAR
    slacks = _SLACK_TABLE
    slack_frac = LENGTH_SLACK

    prev = [j * gap for j in range(m + 1)]
    move = [bytearray(m + 1) for _ in range(n + 1)]     # 0 diagonal, 1 up (skip OCR token), 2 left (skip layer token)
    for j in range(1, m + 1):
        move[0][j] = 2

    for i in range(1, n + 1):
        cur = [i * gap] + [0.0] * m
        row_move = move[i]
        row_move[0] = 1
        okind, oval, olen = o_keys[i - 1]
        for j in range(1, m + 1):
            lkind, lval, llen = l_keys[j - 1]
            if okind == 0 and lkind == 0:
                sim = 1.0 if oval == lval else -1.0
            elif okind == 0 or lkind == 0:
                sim = -2.0
            elif okind == 1 or lkind == 1:
                sim = latin_match if (okind == 1 and lkind == 1 and oval == lval) else latin_mismatch
            else:
                longer = olen if olen >= llen else llen
                slack = slacks[longer] if longer < 256 else int(round(slack_frac * longer))
                diff = olen - llen if olen >= llen else llen - olen
                sim = bn_base - 0.5 * diff if diff <= slack else bn_dissim

            diag = prev[j - 1] + sim
            up = prev[j] + gap
            left = cur[j - 1] + gap
            if diag >= up and diag >= left:
                cur[j] = diag
                row_move[j] = 0
            elif up >= left:
                cur[j] = up
                row_move[j] = 1
            else:
                cur[j] = left
                row_move[j] = 2
        prev = cur

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        step = move[i][j]
        if i > 0 and j > 0 and step == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or step == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def guide_punctuation(ocr_text: str, layer_text: str) -> Tuple[str, List[dict]]:
    """
    Returns (text, changes): `ocr_text` with the end punctuation of tokens
    corrected from `layer_text`, and one {"original", "corrected", "kind"}
    entry per token changed. The text comes back unchanged (and `changes`
    empty) whenever the page does not pass the safety gates.
    """
    if not ocr_text or not layer_text:
        return ocr_text, []
    ocr_text = unicodedata.normalize("NFC", ocr_text)
    layer_text = unicodedata.normalize("NFC", layer_text)

    lines = ocr_text.split("\n")
    spans = []                                   # (line index, start, end, token)
    for li, line in enumerate(lines):
        for m in _TOKEN_RE.finditer(line):
            spans.append((li, m.start(), m.end(), m.group(0)))
    layer_tokens = _TOKEN_RE.findall(layer_text)
    if len(spans) < MIN_TOKENS or len(layer_tokens) < MIN_TOKENS:
        return ocr_text, []
    if len(spans) * len(layer_tokens) > MAX_CELLS:
        return ocr_text, []

    o_parts = [_split(s[3]) for s in spans]
    l_parts = [_split(t) for t in layer_tokens]

    good = []
    for i, j in _align(o_parts, l_parts):
        if _similarity(o_parts[i], l_parts[j]) > 0 and o_parts[i][1] and l_parts[j][1]:
            good.append((i, j))
    if len(good) < MIN_TOKENS or len(good) < MIN_ALIGNED_SHARE * min(len(spans), len(layer_tokens)):
        return ocr_text, []
    agree = sum(1 for i, j in good
                if o_parts[i][0] == l_parts[j][0] and o_parts[i][2] == l_parts[j][2])
    if agree < MIN_AGREEMENT * len(good):
        return ocr_text, []

    # Group the good pairs into runs: two neighbouring pairs belong to the same
    # run when at most MAX_RUN_GAP tokens (OCR side and layer side together) lie
    # unmatched between them. The layer often splits one printed word into two
    # pieces, which leaves such a hole on the layer side only.
    run_size: Dict[Tuple[int, int], int] = {}
    start = 0
    for k in range(1, len(good) + 1):
        if k == len(good) or (good[k][0] - good[k - 1][0] - 1) + (good[k][1] - good[k - 1][1] - 1) > MAX_RUN_GAP:
            for member in good[start:k]:
                run_size[member] = k - start
            start = k

    def in_a_run(i: int, j: int) -> bool:
        """Part of a run of at least MIN_RUN good pairs (an isolated match is not trusted)."""
        return run_size.get((i, j), 0) >= MIN_RUN

    replacements: Dict[int, str] = {}
    for i, j in good:
        o_pre, o_core, o_suf = o_parts[i]
        l_pre, _, l_suf = l_parts[j]
        if o_pre == l_pre and o_suf == l_suf:
            continue
        if not in_a_run(i, j):
            continue
        new_pre = align_marks(o_pre, l_pre)
        new_suf = align_marks(o_suf, l_suf)
        if new_pre is None:
            new_pre = o_pre
        if new_suf is None:
            new_suf = o_suf
        # The OCR may already have the mark, as its own token ("silence ।"): adding it to the
        # word as well would print it twice.
        if new_suf != o_suf and i + 1 < len(spans) and spans[i + 1][0] == spans[i][0]:
            nxt_pre, nxt_core, _ = o_parts[i + 1]
            if not nxt_core and nxt_pre and all(ch in ADDABLE_MARKS for ch in nxt_pre):
                new_suf = o_suf
        new_token = new_pre + o_core + new_suf
        if new_token != spans[i][3]:
            replacements[i] = new_token
    if not replacements:
        return ocr_text, []

    changes = []
    by_line: Dict[int, List[Tuple[int, int, str]]] = {}
    for i, new_token in replacements.items():
        li, start, end, token = spans[i]
        by_line.setdefault(li, []).append((start, end, new_token))
        changes.append({"original": token, "corrected": new_token, "kind": KIND})
    for li, edits in by_line.items():
        line = lines[li]
        for start, end, new_token in sorted(edits, reverse=True):
            line = line[:start] + new_token + line[end:]
        lines[li] = line
    return "\n".join(lines), changes
