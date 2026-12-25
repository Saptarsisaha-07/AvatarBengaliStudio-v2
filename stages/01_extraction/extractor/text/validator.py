"""
validator.py
------------
Step 2 of the pipeline: decide whether the text pulled directly from a
page is genuinely usable Bengali, or whether it's empty / garbled legacy
font output that needs to be routed to OCR instead.

TWO independent signals are combined here, because one alone is NOT
enough (this was confirmed against a real-world sample PDF while
building this project -- see below):

1. Bengali-Unicode ratio: what fraction of non-whitespace characters
   fall inside the Bengali Unicode block (U+0980-U+09FF)?
   This catches the "empty page" / "totally non-Bengali" / "plain Latin
   garbage" cases. But it does NOT catch every kind of corruption --
   some legacy Bengali fonts have a broken cmap that maps keystrokes onto
   the WRONG Bengali Unicode code points (still inside U+0980-U+09FF, just
   scrambled). Text like that scores 90%+ on this metric while being
   complete gibberish.

2. Common-word dictionary hit ratio: what fraction of extracted "words"
   (Bengali-script tokens) exactly match a list of ~230 very common
   Bengali words (see bengali_common_words.py)? Real Bengali prose of any
   topic naturally contains plenty of these high-frequency function words
   and everyday nouns. Character-scrambled text destroys real words
   almost completely, so this ratio collapses even when the Unicode-ratio
   check above is fooled.

A page's direct-extracted text is only trusted if it passes BOTH checks.
"""

import re
import unicodedata

from .bengali_common_words import COMMON_BENGALI_WORDS

BENGALI_BLOCK_PATTERN = re.compile(r'[\u0980-\u09FF]')
BENGALI_TOKEN_PATTERN = re.compile(r'[\u0980-\u09FF]+')

# Below this fraction of Bengali-Unicode characters, we don't trust the
# direct-extracted text and fall back to OCR. Tune this if you find your
# own PDFs need a different threshold.
DEFAULT_BENGALI_RATIO_THRESHOLD = 0.4

# Below this fraction of tokens matching the common-word list, we assume
# the text is scrambled/garbled even if the Unicode-ratio check above
# passed. Originally set to 0.15 against one test document (garbled
# ~0.09, correct ~0.38). Raised to 0.20 after a second, different
# document's scramble pattern scored 0.1747 -- close enough to the old
# threshold to slip through as "trusted" even though it was garbage (see
# README's accuracy section for the real numbers this was tuned against
# across multiple test documents). Real Bengali prose has consistently
# scored 0.30+ across every document tested so far, so 0.20 still leaves
# comfortable margin below genuine text while catching more garbled cases.
DEFAULT_DICT_HIT_THRESHOLD = 0.20

# Below this many non-whitespace characters, treat the page as empty
# regardless of ratio (avoids false confidence on near-blank pages).
MIN_MEANINGFUL_CHARS = 15


def bengali_ratio(text: str) -> float:
    """
    Fraction of non-whitespace characters in `text` that fall in the
    Bengali Unicode block. Returns 0.0 for empty/whitespace-only text.
    """
    stripped_chars = [c for c in text if not c.isspace()]
    if not stripped_chars:
        return 0.0
    bengali_chars = BENGALI_BLOCK_PATTERN.findall(text)
    return len(bengali_chars) / len(stripped_chars)


def dictionary_hit_ratio(text: str) -> float:
    """
    Fraction of Bengali-script tokens in `text` that exactly match a
    common-Bengali-word list. See module docstring for why this matters:
    it catches scrambled text that a pure Unicode-block check would miss.
    Returns 0.0 if there are no Bengali-script tokens at all.
    """
    tokens = BENGALI_TOKEN_PATTERN.findall(text)
    if not tokens:
        return 0.0
    hits = sum(1 for tok in tokens if tok in COMMON_BENGALI_WORDS)
    return hits / len(tokens)


def is_page_text_usable(
    text: str,
    ratio_threshold: float = DEFAULT_BENGALI_RATIO_THRESHOLD,
    dict_threshold: float = DEFAULT_DICT_HIT_THRESHOLD,
    min_chars: int = MIN_MEANINGFUL_CHARS,
) -> bool:
    """
    Main routing decision for a single page's direct-extracted text.

    Returns True  -> keep the direct-extracted text as-is.
    Returns False -> route this page to the OCR pipeline instead.

    A page passes only if it has enough content AND passes both the
    Unicode-block ratio check AND the common-word dictionary check.
    Short pages (below min_chars, e.g. a page with just a page number or
    a single heading) skip the dictionary check since there may not be
    enough tokens for it to be a meaningful signal, and instead rely on
    the Unicode-ratio check alone.
    """
    non_ws_len = len([c for c in text if not c.isspace()])
    if non_ws_len < min_chars:
        return False

    if bengali_ratio(text) < ratio_threshold:
        return False

    tokens = BENGALI_TOKEN_PATTERN.findall(text)
    # Not enough tokens for the dictionary check to be statistically
    # meaningful (e.g. a short heading) -- fall back to the ratio check
    # result alone, which we already know passed at this point.
    if len(tokens) < 5:
        return True

    return dictionary_hit_ratio(text) >= dict_threshold


def normalize_text(text: str) -> str:
    """
    Unicode-normalize to NFC. Bengali is a script with a lot of combining
    marks (matras) and conjuncts; different tools can emit the same visual
    text as different underlying code point sequences (NFC vs NFD-ish
    decomposition). Normalizing to NFC keeps output consistent and makes
    downstream string matching / search reliable.
    """
    return unicodedata.normalize("NFC", text)
