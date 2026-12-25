"""
postprocess.py
--------------
Step 6 of the pipeline: final cleanup applied to text regardless of
whether it came from direct extraction or OCR.

Everything here is a TEXT-LEVEL repair of a character confusion that was
seen again and again in real output of old Bengali books, together with the
reasoning for why the repair is safe (it only fires in a context where the
original character cannot legitimately occur):

- Unicode NFC normalization (see validator.normalize_text for why this
  matters for Bengali specifically).

- Collapse a doubled virama (্্) into one -- structurally impossible in
  real Bengali (a virama must be followed by a consonant, never another
  virama), confirmed as a real OCR artifact: "ভট্্চাষ".

- INVALID SEQUENCES. A few marks have nothing legitimate to attach to and
  are dropped (the letters are kept): a virama after khanda-ta ("উৎ্রে" ->
  "উৎরে"), a virama before a vowel sign ("দ্িক" -> "দিক"), a virama with no
  consonant before it ("—্যা" -> "—যা"), and the same vowel sign twice
  ("ছাড়েো" -> "ছাড়ো"). A virama after a CONSONANT is never touched, even at
  the end of a word, because old books really print "আন্", "এসেছিস্".

- AA-KAR MISREADS. The vowel sign "া" is a single vertical stroke, so OCR
  often reads it as the digit "1" (or, after some consonants, as "]" or
  "}"). Bengali prose never has a digit or bracket glued directly onto the
  end of a consonant, so:
      "ন1" -> "না", "একট1" -> "একটা", "খিড়কিট]" -> "খিড়কিটা"
  and a lone Bengali zero followed by 1 ("০1" as its own token) is the
  letter-pair "না" read as digits: "০1" -> "না".

- DASHES. A dash is often read as underscores or a run of hyphens:
  "_", "__", "-_", "--" -> "—". A SINGLE hyphen between letters
  ("জল-ফেরানো", "অ-হ-হ-হ") is a real hyphen and is left alone.

- ELLIPSES. A row of dots in the print is often read as a run of "*", "+",
  "·" (sometimes mixed with quotes and dots) -> "……". It is also read as a
  run of dots/colons/semicolons with a stray dash or quote inside (":.:-:“."),
  or as plain ASCII dots ("......"). Three or more such characters in a row
  are an ellipsis in Bengali prose, whatever they look like -> "…" / "……".
  A line that is nothing but "* * *" is a scene break and is left alone.

- STRAY SYMBOLS. Symbols such as ₹ © ® £ ¢ § that touch a Bengali letter
  (and no digit) are specks of ink read as symbols ("হ₹ুঁকোর", "অ-হ-হ₹-হ"):
  removed. A real "₹500" or "৩০°" has a digit next to the symbol and is kept.

- LOST AA-KAR BEFORE CHANDRABINDU. "হ্যঁ" is "হ্যাঁ" (yes) with its aa-kar
  lost; "্যঁ" does not occur in Bengali.

- "|" is a danda (।): the danda's single stroke looks like a pipe.

- A space before a danda ("silence ।", "দাড়াল ।") is removed: Bengali puts
  the danda directly after its word. The space is an artefact of how the OCR
  boxes the mark (it often puts a danda in a word box of its own), not
  something that is printed on the page.

- A lone "1" standing as its own word is an exclamation mark.

- Orphaned brackets. A ")", "]" or "}" with no matching opener is a
  punctuation misread: a comma if more text follows on the line, a danda if
  it ends the line. An opener whose closer never comes (within a few lines)
  is a speck of ink read as a bracket and is removed. Genuinely paired
  "(...)" text is left untouched. A bracket only pairs with one that is
  close by, so a stray "[" early on a page can't "match" a stray "]" much
  later and thereby protect both of them.

- Collapse excessive blank lines/whitespace and strip stray control
  characters that leak in from PDF text streams.
"""

import re
import unicodedata

DOUBLE_VIRAMA_RE = re.compile("্{2,}")

# Bengali consonant letters: ক-হ plus ড় ঢ় য় (the "nukta" consonants).
BENGALI_CONSONANTS = "ক-হড়ঢ়য়"


def collapse_double_virama(text: str) -> str:
    """Collapses any run of 2+ consecutive Bengali virama (্, U+09CD) characters into one. See module docstring for why this is always safe."""
    return DOUBLE_VIRAMA_RE.sub("্", text)


# Dependent vowel signs (া ি ী ু ূ ৃ ৄ ে ৈ ো ৌ and the au length mark ৗ).
_VOWEL_SIGNS = "া-ৄেৈোৌৗ"
# What may legitimately stand directly before a virama: a consonant letter
# (ক-হ, or ড় ঢ় য় as precomposed letters or as letter + nukta U+09BC, plus the
# Assamese ৰ ৱ), or a ZWJ / ZWNJ that is part of a conjunct spelling ("র‍্য").
_VIRAMA_ALLOWED_BEFORE = "ক-হ়ড়ঢ়য়ৰৱ‌‍"

# "ে" + "ো" -> "ো": the left-hand stroke of "ো" was also read as a separate "ে".
_E_BEFORE_O_RE = re.compile("ে(?=[োৌ])")
# the same vowel sign twice in a row ("াা", "ুু")
_REPEATED_SIGN_RE = re.compile(f"([{_VOWEL_SIGNS}])\\1+")
# a virama directly followed by a vowel sign / chandrabindu / anusvara / visarga
_VIRAMA_BEFORE_SIGN_RE = re.compile(f"্(?=[{_VOWEL_SIGNS}ঁ-ঃ])")
# a virama that does not follow a consonant (after khanda-ta "ৎ", a vowel sign,
# a space, a dash, a quote, or at the very start of the text)
_STRAY_VIRAMA_RE = re.compile(f"(?<![{_VIRAMA_ALLOWED_BEFORE}])্")


def fix_invalid_bengali_sequences(text: str) -> str:
    """
    Repairs character sequences that cannot occur in real Bengali, so they
    can only be OCR artefacts. Each one keeps the letters and drops only the
    mark that has nothing legitimate to attach to:

      "ছাড়েো"  -> "ছাড়ো"     "ে" read twice (once alone, once inside "ো");
                              the same goes for a vowel sign repeated ("াা")
      "উৎ্রে"   -> "উৎরে"     a virama after khanda-ta "ৎ", which never takes one
      "দ্িক"    -> "দিক"      a virama right before a vowel sign
      "—্যা"    -> "—যা"      a virama with no consonant before it

    A virama after a consonant is NEVER touched, including at the end of a
    word: old Bengali books really do print "আন্", "এসেছিস্", "সব্".
    """
    text = _E_BEFORE_O_RE.sub("", text)
    text = _REPEATED_SIGN_RE.sub(r"\1", text)
    text = _VIRAMA_BEFORE_SIGN_RE.sub("", text)
    text = _STRAY_VIRAMA_RE.sub("", text)
    return text


def fix_pipe_as_danda(text: str) -> str:
    """
    Replaces every literal "|" with a Bengali danda (।, U+0964).
    Confirmed real pattern across three separate test documents (12 total
    occurrences): the danda's single vertical stroke is visually close
    enough to an ASCII pipe that Tesseract sometimes reads it as one --
    every single occurrence found sat right at a clause or line boundary,
    exactly where a danda belongs, with zero legitimate uses of a literal
    pipe character anywhere (this pipeline's input is Bengali prose, not
    code or tables, so there's no ambiguity to protect against here).
    """
    return text.replace("|", "।")


_SPACE_BEFORE_DANDA_RE = re.compile("(?<=\\S)[ \\t\u00a0]+(?=\u0964)")


def attach_danda(text: str) -> str:
    """
    "word ।" -> "word।". Only spaces/tabs between a word and its danda are
    removed (never a line break, and never the indentation of a line that
    begins with a danda). See the module docstring for why this is safe.
    """
    return _SPACE_BEFORE_DANDA_RE.sub("", text)


LONE_DIGIT_ONE_RE = re.compile("(?:(?<=\\s)|^)1(?=[\\s.,;:?!'\"‘’“”]|$)", re.MULTILINE)


def fix_lone_digit_one_as_exclamation(text: str) -> str:
    """
    Replaces a standalone ASCII "1" (whitespace/start before it,
    whitespace/punctuation/end after it -- i.e. genuinely its own token,
    not part of a larger number like "10" or "1917") with an exclamation
    mark. Confirmed real pattern across two separate test documents (6
    occurrences, all checked individually): every single one sat exactly
    where a "!" belongs in the sentence, immediately after an emotionally
    emphatic word or exclamatory phrase. This book's real page numbers
    print in Bengali-Indic digits (০-৯, different Unicode code points
    entirely), not ASCII ones, so there's no genuine ASCII "1" this could
    be confused with in this kind of document.
    """
    return LONE_DIGIT_ONE_RE.sub("!", text)


# An ASCII "1" glued straight after a Bengali consonant (and not the start of
# a longer number) is a vowel sign aa-kar "া" read as a digit.
_CONS_ONE_RE = re.compile(f"(?<=[{BENGALI_CONSONANTS}])1(?![0-9০-৯])")
# A Bengali zero followed by "1", as its own token, is "না" read as digits.
_ZERO_ONE_RE = re.compile("(?<!\\w)০1(?!\\w)")


def fix_aakar_misreads(text: str) -> str:
    """
    "ন1" -> "না", "একট1" -> "একটা", and the standalone token "০1" -> "না".
    See the module docstring for why these contexts are unambiguous. A real
    number is never touched: the "1" must follow a consonant letter
    directly, and must not be followed by another digit.
    """
    text = _CONS_ONE_RE.sub("া", text)
    text = _ZERO_ONE_RE.sub("না", text)
    return text


# Two or more dash-like characters in a row, or a lone underscore.
_DASHLIKE_RUN_RE = re.compile("[-—–_]{2,}|_")


def normalize_dashes(text: str) -> str:
    """
    "_", "__", "-_", "--", "---" -> a single em dash "—". A lone hyphen is
    deliberately NOT matched, so hyphenated words ("জল-ফেরানো") and
    stammering ("অ-হ-হ-হ-হ") survive.
    """
    return _DASHLIKE_RUN_RE.sub("—", text)


# Characters an ellipsis (a row of dots) is commonly misread as.
#
# Two kinds of run are rewritten, both inside a maximal run of the characters
# in _RUN_CHARS (dots, colons, semicolons, stars, pluses, middle dots, quotes,
# dashes, underscores, a Bengali zero, and the real ellipsis character):
#
#  * a run that contains a SEED (* + ·): those never occur in Bengali prose,
#    so the whole run is junk, including any quote or dash touching it;
#  * a run with no seed but three or more dot-like characters (. : ; and
#    each "…" counts as three): that is an ellipsis printed as dots, however
#    badly the dots were read. A quote at either end of such a run is real
#    punctuation and is kept ("যা......”" -> "যা……”").
#
# Ordinary quotes, dashes and single full stops never qualify on their own.
_JUNK_SEEDS = "*+·"
_DOTLIKE = ".:;"
_RUN_CHARS = "[*+·.:;…'\"‘’“”\\-—_০]"
_RUN_RE = re.compile(f"{_RUN_CHARS}+")
_CLOSING_QUOTES = "'’”\""
_ANY_QUOTES = "'‘’“”\""
_SCENE_BREAK_LINE_RE = re.compile(r"^\s*[*+·\s]+$")


def _ellipsis_for(core: str, dots: int) -> str:
    # Five or more printed dots is the long Bengali ellipsis "……".
    return "……" if (dots >= 5 or len(core) >= 5) else "…"


def normalize_junk_ellipsis(text: str) -> str:
    """
    Rewrites misread/ASCII ellipses as "…" (short) or "……" (long); see the
    comment above for exactly which runs qualify. Lines that are only
    "* * *" (scene breaks) are left as they are. This must run BEFORE
    normalize_dashes, whose input class overlaps.
    """
    def repl(m):
        run = m.group(0)
        seeds = sum(1 for ch in run if ch in _JUNK_SEEDS)
        dots = sum(3 if ch == "…" else 1 for ch in run if ch in _DOTLIKE or ch == "…")
        if seeds:
            # legacy rule: the whole run is junk; keep one closing quote
            ell = "……" if len(run) >= 3 else "…"
            if run[-1] in _CLOSING_QUOTES and len(run) > 1:
                return ell + run[-1]
            return ell
        if dots < 3:
            return run
        lead = len(run) - len(run.lstrip(_ANY_QUOTES))
        trail = len(run) - len(run.rstrip(_ANY_QUOTES))
        core = run[lead:len(run) - trail]
        return run[:lead] + _ellipsis_for(core, dots) + run[len(run) - trail:]

    return "\n".join(
        line if _SCENE_BREAK_LINE_RE.match(line) else _RUN_RE.sub(repl, line)
        for line in text.split("\n")
    )


_ADJACENT_ELLIPSES_RE = re.compile("…(?:[ \t]*…)+")


def merge_adjacent_ellipses(text: str) -> str:
    """
    Two or more ellipsis marks side by side ("… …", "………") are ONE long
    ellipsis "……". This happens when the dots of a single printed ellipsis
    were read as two separate tokens and re-joined with a space.
    """
    return _ADJACENT_ELLIPSES_RE.sub("……", text)


# Symbols that are specks of ink read as symbols when they touch a Bengali
# letter. "%" and "&" are deliberately not here (they have legitimate uses).
_STRAY_SYMBOLS = "₹$€£¥¢©®™§¶°±×÷µ~^`<>="
_STRAY_RE = re.compile(f"[{re.escape(_STRAY_SYMBOLS)}]+")
_BN_LETTER = re.compile("[\u0980-\u09e5\u09f0-\u09ff]")
_ANY_DIGIT = re.compile("[0-9\u09e6-\u09ef]")


def remove_stray_symbols(text: str) -> str:
    """
    Deletes a run of stray symbols (₹ © ® £ ¢ § ...) that touches a Bengali
    letter or vowel sign and does not touch a digit. A symbol on its own
    ("©" alone on a line is handled by the footer logic) or beside a number
    ("₹500", "৩০°") is left alone.
    """
    def repl(m):
        before = text[m.start() - 1] if m.start() > 0 else ""
        after = text[m.end()] if m.end() < len(text) else ""
        near_digit = bool(_ANY_DIGIT.match(before)) or bool(_ANY_DIGIT.match(after))
        near_bengali = bool(_BN_LETTER.match(before)) or bool(_BN_LETTER.match(after))
        return "" if (near_bengali and not near_digit) else m.group(0)

    return _STRAY_RE.sub(repl, text)


def fix_lost_aakar_before_chandrabindu(text: str) -> str:
    """"হ্যঁ" -> "হ্যাঁ": a য-phala followed straight by a chandrabindu has lost its aa-kar."""
    return text.replace("্যঁ", "্যাঁ")


_PAIRS = {")": "(", "]": "[", "}": "{"}
_OPENERS = set(_PAIRS.values())


# How far (in characters) an opening bracket may be from the closer it pairs
# with. Real parentheses close within a sentence or two; a "[" that is
# hundreds of characters away from the next "]" is two unrelated specks.
BRACKET_PAIR_WINDOW = 300


def fix_orphaned_closing_parens(text: str) -> str:
    """
    Repairs brackets that have no partner.

    Each bracket type is tracked separately, and a closer only pairs with an
    opener at most BRACKET_PAIR_WINDOW characters before it, so a genuinely
    balanced "(...)" or "[...]" pair is never touched.

      - An unmatched "]" or "}" directly after a Bengali consonant is
        aa-kar "া" read as a bracket ("তোর]" -> "তোরা").
      - Any other unmatched closer becomes a comma if more text follows on
        the line, or a danda (।) if it is the last thing on its line.
      - An unmatched opener "(", "[" or "{" is removed.
    """
    n = len(text)
    openers = {"(": [], "[": [], "{": []}   # positions of still-open brackets
    matched_closer = set()
    matched_opener = set()
    for i, ch in enumerate(text):
        if ch in _OPENERS:
            openers[ch].append(i)
        elif ch in _PAIRS:
            stack = openers[_PAIRS[ch]]
            # drop openers that are too far away to be this closer's partner
            while stack and i - stack[0] > BRACKET_PAIR_WINDOW:
                stack.pop(0)
            if stack:
                matched_opener.add(stack.pop())
                matched_closer.add(i)

    consonant = re.compile(f"[{BENGALI_CONSONANTS}]")
    result = []
    for i, ch in enumerate(text):
        if ch in _OPENERS:
            if i in matched_opener:
                result.append(ch)
            # else: an opener that never closes is noise -> dropped
        elif ch in _PAIRS:
            if i in matched_closer:
                result.append(ch)
            elif ch in "]}" and i > 0 and consonant.match(text[i - 1]):
                result.append("া")
            else:
                j = i + 1
                while j < n and text[j] == " ":
                    j += 1
                result.append("।" if (j >= n or text[j] == "\n") else ",")
        else:
            result.append(ch)
    return "".join(result)


def clean_text(text: str) -> str:
    # Normalize combining-character order (matras, etc.) to NFC.
    text = unicodedata.normalize("NFC", text)

    # Fix known impossible/misread character patterns -- see module
    # docstring. The order matters:
    #   * junk ellipsis runs go BEFORE the dash rule (their character
    #     classes overlap on "-", "_" and "—");
    #   * "|" -> "।" goes before the orphan-bracket rule, because a real
    #     "|)" artifact becomes "।)" and its orphan ")" then correctly
    #     becomes another danda -- the doubled danda is collapsed below;
    #   * stray symbols go before the ellipsis rule so "হ₹ুঁকো" is clean by
    #     the time anything else looks at the word.
    text = collapse_double_virama(text)
    text = fix_invalid_bengali_sequences(text)
    text = fix_pipe_as_danda(text)
    text = fix_lone_digit_one_as_exclamation(text)
    text = remove_stray_symbols(text)
    text = normalize_junk_ellipsis(text)
    text = merge_adjacent_ellipses(text)
    text = normalize_dashes(text)
    text = fix_aakar_misreads(text)
    text = fix_lost_aakar_before_chandrabindu(text)
    text = fix_orphaned_closing_parens(text)
    text = attach_danda(text)
    text = re.sub("।{2,}", "।", text)

    # Remove non-printable control characters (keep newlines/tabs).
    text = "".join(
        ch for ch in text
        if ch in ("\n", "\t") or not unicodedata.category(ch).startswith("C")
    )

    # Collapse 3+ blank lines down to a single blank line.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Trim trailing whitespace on each line.
    text = "\n".join(line.rstrip() for line in text.split("\n"))

    return text.strip()


_SENTENCE_END_CHARS = set("।॥.?!…:;")
_CLOSING_TRAILING_CHARS = set("’”'\")]} ")
_DIALOGUE_START_CHARS = ("—", "–", "-", "•", "*", "●")
_HEADING_PREFIX_RE = re.compile(
    r"^\s*(?:অধ্যায়|অধ্যায়|পরিচ্ছেদ|পর্ব|ভূমিকা|উৎসর্গ|সূচিপত্র|প্রস্তাবনা|উপসংহার|পরিশিষ্ট|chapter|part|section|preface)\b",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[0-9০-৯]+[.)]|[•*●])\s+")
_SCENE_BREAK_ONLY_RE = re.compile(r"^\s*(?:\*\s*\*\s*\*|[-—–]{3,})\s*$")
_UNWRAP_MIN_LINE_LEN = 42


def _ends_with_sentence_boundary(line: str) -> bool:
    """True when `line` clearly ends a sentence, clause break (—), or heading/scene break."""
    s = line.rstrip()
    if not s or _SCENE_BREAK_ONLY_RE.match(s) or _HEADING_PREFIX_RE.match(s):
        return True
    stripped_quotes = s.rstrip("".join(_CLOSING_TRAILING_CHARS))
    if not stripped_quotes:
        return True
    last = stripped_quotes[-1]
    if last in _SENTENCE_END_CHARS or last in ("—", "–"):
        return True
    return False


def _starts_new_block(line: str) -> bool:
    """True when `line` begins a dialogue turn, list item, heading, or scene break."""
    s = line.lstrip()
    if not s:
        return True
    if _SCENE_BREAK_ONLY_RE.match(s) or _HEADING_PREFIX_RE.match(s) or _LIST_ITEM_RE.match(s):
        return True
    if s.startswith(_DIALOGUE_START_CHARS):
        return True
    return False


def unwrap_broken_lines(text: str) -> str:
    """
    Rejoin long PDF-wrapped prose lines within the same paragraph into single
    continuous lines, while preserving paragraph breaks (blank lines), short
    headings, poetry lines, dialogue turns, and complete sentences.
    """
    if not text:
        return text
    paragraphs = text.split("\n\n")
    out_paragraphs = []
    for para in paragraphs:
        lines = [l.strip() for l in para.split("\n") if l.strip()]
        if len(lines) <= 1:
            if lines:
                out_paragraphs.append(lines[0])
            continue
        merged = [lines[0]]
        for nxt in lines[1:]:
            prev = merged[-1]
            if (
                len(prev) >= _UNWRAP_MIN_LINE_LEN
                and not _ends_with_sentence_boundary(prev)
                and not _starts_new_block(nxt)
            ):
                merged[-1] = prev + " " + nxt
            else:
                merged.append(nxt)
        out_paragraphs.append("\n".join(merged))
    return "\n\n".join(out_paragraphs)


def _should_join_pages_inline(prev_page: str, next_page: str) -> bool:
    """
    True when `prev_page` ended mid-sentence and `next_page` continues that
    exact sentence (so a page boundary should join with a space instead of
    inserting a paragraph break).
    """
    prev_lines = [l.strip() for l in prev_page.split("\n") if l.strip()]
    next_lines = [l.strip() for l in next_page.split("\n") if l.strip()]
    if not prev_lines or not next_lines:
        return False
    last_line = prev_lines[-1]
    first_line = next_lines[0]
    if _ends_with_sentence_boundary(last_line):
        return False
    if _starts_new_block(first_line):
        return False
    # If the last line of the page is a short standalone title/label (e.g. a
    # single 1-line heading without punctuation), keep the break.
    if len(prev_lines) == 1 and len(last_line) <= 30 and "," not in last_line:
        return False
    return True


def join_pages(
    pages_text: list,
    page_separator: str = "\n\n",
    stitch_broken_sentences: bool = True,
) -> str:
    """
    Joins per-page text into a single document string.

    When `stitch_broken_sentences` is True (default) and `page_separator` is
    whitespace (default `"\\n\\n"`), a sentence that broke mid-sentence across a
    page boundary is stitched onto a single continuous line with `" "` instead
    of inserting a blank line.
    """
    non_empty = [p.strip() for p in pages_text if p and p.strip()]
    if not non_empty:
        return ""
    if not stitch_broken_sentences or page_separator.strip():
        return page_separator.join(non_empty)

    parts = [non_empty[0]]
    for page in non_empty[1:]:
        sep = " " if _should_join_pages_inline(parts[-1], page) else page_separator
        parts.append(sep + page)
    return "".join(parts)
