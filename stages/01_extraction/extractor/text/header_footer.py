"""
header_footer.py
-----------------
Detects and strips running page headers/footers (page number + story
title at the top of every page, author credit or anthology title at the
bottom), and extracts a one-line spoken intro ("[title]. Author
[author].") from whatever it confidently finds -- built for this
project's Layer 1 role in a larger Bengali-story text-to-speech pipeline,
where the downstream layers should never see page furniture as if it
were narration or dialogue.

Design principles (worked out before writing any code -- see the
project's design discussion):
  - A recurring header/footer can only be detected by comparing ACROSS
    pages, never from a single page in isolation -- a single page has no
    way to know its first line isn't just a genuine first line of story
    text.
  - Position matters as much as repetition: a candidate has to
    consistently sit at the very top (or bottom) of pages, not just
    repeat somewhere in the body, or a genuinely recurring story phrase
    (a refrain, repeated dialogue) could be mistaken for a header.
  - Title and author are independent, optional finds -- not a pair. A
    confidently-found title with no author is a fine outcome. Finding
    neither (a document with no running header/footer at all -- the most
    common case for anything that isn't a scanned book page) is also a
    fine outcome, and the safest default when unsure.
  - When nothing is confidently detected, do nothing: no stripping, no
    intro line, output equals the plain narrative text. False positives
    (stripping real story content, inventing an intro) are worse than
    false negatives (leaving real page furniture in) for a "make no
    mistake" Layer 1.

Real evidence this was built and tested against (three actual scanned
Bengali book pages, see README.md): the page-number sits on EITHER side
of the title depending on odd/even page ("৪ রণরজিণী" vs "রণরঙ্গিণী ৫"),
the title's OCR reading varies page to page ("রণরজিণী" vs "রণরঙ্গিণী"),
and the footer alternates between two entirely different kinds of text
(an author credit on one page, an anthology/collection title on the
next) -- a single global "the footer" assumption would be wrong for this
real, common old-book typesetting convention.
"""

import re
from collections import Counter
from difflib import SequenceMatcher

BENGALI_DIGITS = "০১২৩৪৫৬৭৮৯"
# Symbols that may sit at the edge of a header/footer line without being
# part of it: bullets, rules, quotes, and the characters a page number is
# commonly misread as ("&", "¢", "©", "@" ...). Stripped from line edges only.
EDGE_STRIP_SYMBOLS = "●○©®*•◆■□§¤†-—_|॥.,:;!?\"'’‘“”()[]{} \t&¢£€¥@#%$~`<>=+"

# A candidate header/footer line longer than this is almost certainly a
# genuine sentence of story text, not page furniture.
MAX_FURNITURE_LINE_LENGTH = 65

# Two candidate lines (after stripping edge digits/symbols) are
# considered "the same recurring line" at or above this similarity
# ratio. Tuned loosely enough to absorb real OCR noise (confirmed real
# case: "রণরজিণী" vs "রণরঙ্গিণী", ratio well above this) without being so
# loose that two genuinely different short lines cluster together.
SIMILARITY_THRESHOLD = 0.6

# A cluster needs at least this many member pages before it's trusted as
# a genuine recurring pattern rather than a coincidence. Deliberately not
# a *fraction* of total pages -- see is_byline_like/detect_footer_lines
# for why a footer that only recurs on alternating (e.g. every other)
# pages still needs to be catchable on documents with enough pages, while
# a true one-off (a single page's aside) still needs to be excluded.
MIN_CLUSTER_SIZE = 2


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


_PAGE_LABEL_RE = re.compile(
    r"(?i)(?:^|\s)(?:page|pg\.?|p\.?|পৃষ্ঠা|পৃঃ|পৃ\.?)\s*[0-9০-৯]+(?:\s*(?:of|/|এর)\s*[0-9০-৯]+)?(?=$|\s)"
)
_PAGE_RATIO_RE = re.compile(r"^\s*[0-9০-৯]{1,4}\s*/\s*[0-9০-৯]{1,4}\s*$")
_PURE_PAGE_NUM_RE = re.compile(
    r"^\s*[-—–_|●○◦•∙·()\[\]{}\s]*[0-9০-৯]{1,4}[-—–_|●○◦•∙·()\[\]{}\s]*$"
)
_EXPLICIT_PAGE_LINE_RE = re.compile(
    r"(?i)^\s*[-—–_|●○◦•∙·()\[\]{}\s]*(?:page|pg\.?|p\.?|পৃষ্ঠা|পৃঃ|পৃ\.?)\s*[0-9০-৯]{1,4}"
    r"(?:\s*(?:of|/|এর)\s*[0-9০-৯]{1,4})?[-—–_|●○◦•∙·()\[\]{}\s]*$"
)


def is_page_number_line(line: str) -> bool:
    """
    True when `line` is solely a page number (e.g. '12', '২', '- ৫ -', '[12]',
    'Page 3', 'পৃষ্ঠা ১২', 'পৃঃ ৪', '12 / 38').
    """
    s = (line or "").strip()
    if not s or len(s) > 40:
        return False
    return bool(
        _PURE_PAGE_NUM_RE.match(s)
        or _EXPLICIT_PAGE_LINE_RE.match(s)
        or _PAGE_RATIO_RE.match(s)
    )


def _is_explicit_page_label(line: str) -> bool:
    s = (line or "").strip()
    return bool(_EXPLICIT_PAGE_LINE_RE.match(s) or _PAGE_RATIO_RE.match(s))


def strip_edges(text: str, max_iter: int = 6) -> str:
    """
    Iteratively strips page-number labels ('Page 3', 'পৃষ্ঠা ১২'), leading/trailing
    whitespace, decorative symbols, and digit runs (Bengali-Indic or ASCII)
    from both ends of a line, until nothing more comes off.
    """
    text = _PAGE_LABEL_RE.sub(" ", text).strip()
    for _ in range(max_iter):
        new = text.strip(EDGE_STRIP_SYMBOLS)
        while new and (new[0].isdigit() or new[0] in BENGALI_DIGITS):
            new = new[1:]
        while new and (new[-1].isdigit() or new[-1] in BENGALI_DIGITS):
            new = new[:-1]
        new = new.strip(EDGE_STRIP_SYMBOLS)
        if new == text:
            return new
        text = new
    return text


BENGALI_LETTER_RUN_RE = re.compile("[\u0980-\u09e5\u09f0-\u09ff]+")  # Bengali block, EXCLUDING the digit sub-range 09e6-09ef


SHORT_EDGE_TOKEN_MAX = 2  # a title word this short at an edge is suspect (see clean_title_text)


def _outer_trim(token: str) -> str:
    """
    Cuts everything that isn't a Bengali letter/mark off a token's two OUTER
    ends ("রণরঙ্গিণী¢" -> "রণরঙ্গিণী", "৫রণরঙ্গিণী" -> "রণরঙ্গিণী", "গল্প।" ->
    "গল্প"). Anything INSIDE the token survives, so a hyphenated word such as
    "সাত-ভাই" is left whole.
    """
    runs = list(BENGALI_LETTER_RUN_RE.finditer(token))
    if not runs:
        return ""
    return token[runs[0].start():runs[-1].end()]


def _edge_clean_tokens(text: str):
    """
    Splits a header candidate into tokens and cleans ONLY its two edges:
    leading/trailing tokens with no Bengali letter at all (a page number
    misread as "¢", "&", "©" ...) are dropped, and junk glued to the outer
    side of the first/last token is trimmed. Interior tokens are untouched.
    """
    tokens = text.split()
    while tokens and not BENGALI_LETTER_RUN_RE.search(tokens[0]):
        tokens.pop(0)
    while tokens and not BENGALI_LETTER_RUN_RE.search(tokens[-1]):
        tokens.pop()
    if tokens:
        tokens[0] = _outer_trim(tokens[0])
        tokens[-1] = _outer_trim(tokens[-1])
    return tokens


def clean_title_text(text: str, confirmed_short=frozenset()) -> str:
    """
    Reduces one page's header candidate (already passed through strip_edges)
    to the title, touching the EDGES only.

    This replaces an earlier helper that kept "the longest run of Bengali
    letters" -- which silently truncated every multi-word title to its
    longest word. The real noise this has to remove is always at an edge:

      * a page number misread as a non-letter symbol ("রণরঙ্গিণী ¢") -- the
        token has no Bengali letter, so it is dropped;
      * a page number misread as a stray LETTER ("রণরঙ্গিণী ৎ", "ও রণরঙ্গিণী")
        -- a 1-2 character token sitting at an edge of a multi-word line is
        dropped, UNLESS it is in `confirmed_short`: the set of short tokens
        that the other pages' headers ALSO have at that edge (see
        _representative). A real short title word ("তুমি কে") is the same
        on every page; a misread page number differs from page to page.

    A header with no letters at all yields "" (nothing to speak).
    """
    tokens = _edge_clean_tokens(text)
    if not tokens:
        return text.strip() if any(ch.isalpha() for ch in text) else ""
    if len(tokens) > 1 and len(tokens[-1]) <= SHORT_EDGE_TOKEN_MAX and tokens[-1] not in confirmed_short:
        tokens.pop()
    if len(tokens) > 1 and len(tokens[0]) <= SHORT_EDGE_TOKEN_MAX and tokens[0] not in confirmed_short:
        tokens.pop(0)
    return " ".join(tokens)


def _cluster_lines(candidates):
    """
    Greedy clustering of (page_index, original_line, stripped_line)
    tuples by fuzzy similarity of the stripped text. Returns a list of
    clusters, each a list of the same tuple shape, largest first.
    Deliberately simple (greedy, not optimal) -- these documents have at
    most a few dozen candidate lines, so there's no need for anything
    more sophisticated.
    """
    clusters = []
    used = [False] * len(candidates)
    for i, cand in enumerate(candidates):
        if used[i]:
            continue
        cluster = [cand]
        used[i] = True
        for j in range(i + 1, len(candidates)):
            if used[j]:
                continue
            if _similarity(cand[2], candidates[j][2]) >= SIMILARITY_THRESHOLD:
                cluster.append(candidates[j])
                used[j] = True
        clusters.append(cluster)
    clusters.sort(key=len, reverse=True)
    return clusters


def _confirmed_short_tokens(cluster) -> frozenset:
    """
    Short (<= 2 character) edge tokens that most pages of the cluster agree
    on. A misread page number differs from page to page, so it never makes
    this set; a genuine short title word ("কে" in "তুমি কে") is identical on
    every page and does. "Most" means strictly more than half of the
    cluster's members, so on a two-page excerpt both pages must agree.
    """
    votes = Counter()
    for _, _, stripped in cluster:
        tokens = _edge_clean_tokens(stripped)
        if len(tokens) > 1:
            for tok in {tokens[0], tokens[-1]}:
                if len(tok) <= SHORT_EDGE_TOKEN_MAX:
                    votes[tok] += 1
    return frozenset(t for t, c in votes.items() if c > len(cluster) / 2)


def _representative(cluster, conf_of=None):
    """
    Picks the most representative title text from a cluster. Each
    member's stripped text is first reduced with clean_title_text() (see
    there for why only the EDGES are cleaned), THEN the most frequent
    cleaned value wins. Ties -- very common, since a two-page excerpt gives
    two readings that may each differ by one character -- are broken by
    Tesseract's own confidence in the line (`conf_of(page_index)`, mean
    word confidence of that page's edge line), and only as a last resort by
    length. "The longer one" used to decide these ties, which is arbitrary:
    a longer reading is as likely to carry a spurious extra character as a
    missing one.
    """
    confirmed = _confirmed_short_tokens(cluster)
    counts: dict = {}
    conf_sum: dict = {}
    for page_idx, _, stripped in cluster:
        cleaned = clean_title_text(stripped, confirmed)
        counts[cleaned] = counts.get(cleaned, 0) + 1
        if conf_of is not None:
            conf_sum[cleaned] = conf_sum.get(cleaned, 0.0) + (conf_of(page_idx) or 0.0)
    best_count = max(counts.values())
    tied = [s for s, c in counts.items() if c == best_count]
    if conf_of is not None and len(tied) > 1:
        return max(tied, key=lambda t: (conf_sum[t] / counts[t], len(t)))
    return max(tied, key=len)


def _list_getter(values):
    """page_index -> values[page_index] (None when missing), or None if there are no values at all."""
    if not values:
        return None
    return lambda page_idx: values[page_idx] if page_idx < len(values) else None


def detect_header_title(pages_text, first_confs=None):
    """
    Looks at the first non-empty line of every page for recurring header
    furniture ("page number + title", alternating odd/even running headers, etc.).
    Returns {"title": str, "page_indices": set[int]} if found, else None.
    """
    candidates = []
    for i, page in enumerate(pages_text):
        lines = [l for l in page.split("\n") if l.strip()]
        if not lines:
            continue
        first = lines[0].strip()
        if len(first) > MAX_FURNITURE_LINE_LENGTH:
            continue
        # Long prose sentences ending with a danda/question/exclamation are not headers.
        if len(first) > 40 and any(ch in "।?!" for ch in first):
            continue
        stripped = strip_edges(first)
        if stripped:
            candidates.append((i, first, stripped))

    if len(candidates) < MIN_CLUSTER_SIZE:
        return None

    clusters = _cluster_lines(candidates)
    best = clusters[0]
    if len(best) < MIN_CLUSTER_SIZE:
        return None

    title = _representative(best, _list_getter(first_confs))
    if not title:
        return None

    # Strip all recurring header clusters (e.g. alternating odd/even headers),
    # while keeping the largest cluster as the canonical `title`.
    all_header_pages = set()
    for cluster in clusters:
        if len(cluster) < MIN_CLUSTER_SIZE:
            continue
        if any(any(ch in "।?!" for ch in raw) for _, raw, _ in cluster):
            continue
        all_header_pages |= {c[0] for c in cluster}

    if not all_header_pages:
        all_header_pages = {c[0] for c in best}

    return {
        "title": title,
        "page_indices": all_header_pages,
    }


def _trim_short_edge_tokens(text: str, min_len: int = 3) -> str:
    """
    Drops whitespace-separated tokens shorter than `min_len` characters
    from BOTH ends of a byline candidate, always keeping enough tokens for
    a name. Used specifically before the byline suffix check
    (is_byline_like), for real cases strip_edges can't handle on its own:
    a misread page number or bullet that lands on a genuine Bengali LETTER
    rather than a digit or a decorative symbol (real examples: "ও" after
    the name, "গু" before it) -- not a digit, not in EDGE_STRIP_SYMBOLS, so
    strip_edges correctly leaves it (it has no safe way to know a lone real
    letter is noise in general).

    The trailing end is trimmed down to a single token; the LEADING end only
    while 3 or more tokens remain, because a genuine two-word name can
    begin with a short word ("মা আনন্দময়ীর") and a leading letter is
    more often real than a trailing one.
    """
    tokens = text.split()
    while len(tokens) > 1 and len(tokens[-1]) < min_len:
        tokens.pop()
    while len(tokens) > 2 and len(tokens[0]) < min_len:
        tokens.pop(0)
    return " ".join(tokens)


# Possessive "-র" fused onto a name that ENDS IN A LONG VOWEL SIGN
# ("আনন্দময়ী" -> "আনন্দময়ীর", "বসু" -> "বসুর", "বাবু" -> "বাবুর", "ঘোষ"
# takes -ের instead). Only the long-vowel signs ী ু ূ ো are accepted here:
# a bare "ার" or "ির" ending is almost always part of the NAME ("কুমার",
# "কবির", "সরকার"), so chopping its "র" would corrupt real names.
GENITIVE_AFTER_LONG_VOWEL = ("ীর", "ুর", "ূর", "োর")


# Marks that belong to a SENTENCE, never to a byline. strip_edges removes
# "?", "!" and quotes from a line's edges before the byline check, so a short
# last line of dialogue such as  “এটা কি তোমার ঘরের?”  would otherwise look
# exactly like "<name>ের" and be taken for the author.
SENTENCE_MARKS = set("?!।…“”‘’\"'")


def is_byline_like(stripped: str, raw=None):
    """
    Returns the extracted name if `stripped` (already edge-stripped, see
    strip_edges) looks like a Bengali author byline: 1-5 space-separated
    Bengali "words" ending in the possessive suffix -এর (Bengali's
    "of/by" marker, as in real observed footers like "বিভূতিভূষণ
    মুখোপাধ্যায়ের" meaning roughly "[this story is] Bibhutibhushan
    Mukhopadhyay's"). Returns None if it doesn't match -- e.g. the real
    observed alternate footer "স্বনির্বাচিত গল্প" (an anthology title, not
    a byline) correctly does not match this pattern, since it has no
    possessive suffix.

    IMPORTANT Unicode detail, found from a real test case: this suffix
    almost always appears as a BOUND morpheme fused onto the name, which
    Bengali spells using the DEPENDENT vowel sign ে (U+09C7) + র, not the
    INDEPENDENT vowel এ (U+098F) + র that "এর" as a typed standalone word
    would use. Visually near-identical, different code points -- checking
    for the wrong one (an easy mistake, since both render as "এর"-looking
    text) meant this never matched a single real byline. "মুখোপাধ্যায়ের"
    ends in the dependent form, as fused possessives normally do.
    """
    if not stripped or "\u0964" in stripped:  # a danda means this is a sentence, not a name
        return None
    if raw is not None and any(ch in SENTENCE_MARKS for ch in raw):
        return None
    stripped = _trim_short_edge_tokens(stripped)
    if stripped.endswith("\u09c7\u09b0"):  # dependent vowel sign + RA -- see docstring
        name = stripped[:-2].strip()
    elif stripped.endswith(GENITIVE_AFTER_LONG_VOWEL):
        name = stripped[:-1].strip()
    else:
        return None
    if not name or len(name) > MAX_FURNITURE_LINE_LENGTH:
        return None
    words = name.split()
    if not (1 <= len(words) <= 5):
        return None
    if not all(all("\u0980" <= ch <= "\u09ff" for ch in w) for w in words):
        return None
    return name


# Decorative bullets that flank a running footer ("● ... ●"). OCR reads such
# a bullet as a symbol (©, ®, •, ○ ...) or as a short run of dots (…).
FOOTER_BULLET_CHARS = set("●○◦•∙·©®°¢₹◆■□¤†§*+…")


def _is_bullet_token(token: str) -> bool:
    return bool(token) and len(token) <= 3 and all(ch in FOOTER_BULLET_CHARS for ch in token)


# The marks that can only be a printed bullet or a copyright-like ornament. The
# looser FOOTER_BULLET_CHARS above also holds "…", "*" and "+", which can
# legitimately open or close a line of story text, so they are not enough on
# their own to call a line furniture.
CLEAR_BULLET_CHARS = set("●○◦•∙©®◆■□")
STRAY_TOKEN_MAX_LEN = 2


def _is_clear_bullet(token: str) -> bool:
    return len(token) == 1 and token in CLEAR_BULLET_CHARS


def _is_stray_token(token: str) -> bool:
    """One or two letters, no digit: what the OCR makes of a bullet it cannot read ("গু", "ও")."""
    return (1 <= len(token) <= STRAY_TOKEN_MAX_LEN
            and not any(ch.isdigit() for ch in token)
            and bool(BENGALI_LETTER_RUN_RE.search(token)))


def is_bullet_flanked(raw: str) -> bool:
    """
    True for a line such as "© <Bengali words> …": a bullet-like symbol at BOTH
    ends with Bengali words between them. A story sentence never starts and
    ends with a bullet, so this is page furniture even when it appears on a
    single page (a "* * *" scene break has no Bengali words and is not matched).

    Also true when ONE end is an unmistakable bullet (● • © ...) and the other
    end is a one- or two-letter stray token, which is how the OCR reads a
    bullet it could not make out: "© গল্প গু" is the book's "● গল্প ●" footer.
    The unmistakable bullet is required because a line of story text may well
    start with "……" or end in a short word; it never starts with a "●".
    """
    tokens = raw.split()
    if len(tokens) < 3:
        return False
    first, last = tokens[0], tokens[-1]
    both_bullets = _is_bullet_token(first) and _is_bullet_token(last)
    one_bullet_one_stray = ((_is_clear_bullet(first) and _is_stray_token(last))
                            or (_is_stray_token(first) and _is_clear_bullet(last)))
    if not (both_bullets or one_bullet_one_stray):
        return False
    return bool(BENGALI_LETTER_RUN_RE.search(" ".join(tokens[1:-1])))


def _is_copyright_or_url_footer(raw: str) -> bool:
    s = raw.strip()
    lower = s.lower()
    if len(s) > MAX_FURNITURE_LINE_LENGTH:
        return False
    if s.startswith("©") or "all rights reserved" in lower or "সর্বস্বত্ব সংরক্ষিত" in s:
        return True
    if "http://" in lower or "https://" in lower or "www." in lower:
        return True
    return False


def detect_footer_lines(pages_text, last_confs=None):
    """
    Looks at the last non-empty line of every page. Returns a dict:
        {"author": str or None, "author_pages": set[int],
         "furniture_pages": set[int]}

    "furniture_pages" is every page whose last line is page furniture: it
    is byline-shaped, or it matched a sufficiently-large recurring cluster
    at that position (so it can be stripped from the story body even if it
    isn't the byline). "author" is the name taken from the byline-shaped
    lines. These are handled as two separate concerns because of a real,
    confirmed pattern: this kind of old book prints a DIFFERENT footer on
    alternating pages (author credit on one, the anthology/collection
    title on the next) -- both need to be stripped as page furniture, but
    only the byline-shaped one should ever be used to build the spoken
    author intro.

    The byline check is allowed to fire on a SINGLE matching page, unlike
    every other cluster in this module (which needs MIN_CLUSTER_SIZE
    instances to be trusted). This is deliberate: is_byline_like's
    pattern match (ends in the fused possessive suffix, shaped like a
    1-5 word Bengali name, no sentence punctuation) is already a strong,
    specific signal on its own, independent of repetition -- confirmed
    necessary on a real 2-page test excerpt with alternating odd/even
    footers, where the author credit and the anthology title each only
    appear once and neither would individually clear the generic
    repetition bar. A real full-length book would have enough pages for
    the generic clustering to also confirm this independently; a short
    excerpt doesn't get that luxury, so the pattern match has to carry the
    confidence alone here. The generic (non-byline) furniture-stripping
    intentionally does NOT get this same singleton allowance, since it has
    no equivalent independent signal to fall back on -- so on a short
    excerpt, a one-off non-byline footer (e.g. the anthology title, seen
    only once) may be left unstripped rather than risk stripping real
    content on thinner evidence. On a real full book, it would recur
    enough to be caught by the normal clustering.

    When several pages carry a byline and the OCR read the name slightly
    differently on each, the reading that most pages agree on wins; ties go
    to the reading Tesseract was most confident about (`last_confs`, a
    list parallel to pages_text of each page's last-line OCR confidence),
    and only then to the longer one.
    """
    candidates = []
    for i, page in enumerate(pages_text):
        lines = [l for l in page.split("\n") if l.strip()]
        if not lines:
            continue
        last = lines[-1].strip()
        if len(last) > MAX_FURNITURE_LINE_LENGTH:
            continue
        if len(last) > 40 and any(ch in "।?!" for ch in last):
            continue
        stripped = strip_edges(last)
        if stripped:
            candidates.append((i, last, stripped))

    result = {"author": None, "author_pages": set(), "furniture_pages": set()}

    # The byline-singleton allowance (below) still requires cross-page
    # context to be safe: on a genuine single-page document, there is NO
    # structural evidence at all that the last line is furniture rather
    # than simply how that one story happens to end -- and a real Bengali
    # sentence CAN legitimately end on a possessive-marked name with no
    # trailing danda (e.g. "...ছিল বাবার", "it was father's"). Requiring
    # at least 2 pages keeps the byline pattern-match as a *secondary*
    # confirmation layered on top of "this is consistently the last line
    # of more than one page", rather than the sole basis for a decision.
    if len(pages_text) < 2 or not candidates:
        return result

    conf_of = _list_getter(last_confs)

    # Every byline-shaped last line is furniture; the spoken name is the
    # reading most pages agree on.
    names: dict = {}
    for page_idx, raw, stripped in candidates:
        name = is_byline_like(stripped, raw)
        if not name:
            if is_bullet_flanked(raw) or _is_copyright_or_url_footer(raw):
                result["furniture_pages"].add(page_idx)
            continue
        entry = names.setdefault(name, {"pages": set(), "conf": 0.0})
        entry["pages"].add(page_idx)
        if conf_of is not None:
            entry["conf"] += conf_of(page_idx) or 0.0
        result["furniture_pages"].add(page_idx)
    if names:
        best_name, best = max(
            names.items(),
            key=lambda kv: (len(kv[1]["pages"]), kv[1]["conf"] / len(kv[1]["pages"]), len(kv[0])),
        )
        result["author"] = best_name
        result["author_pages"] = set().union(*(e["pages"] for e in names.values()))

    if len(candidates) < MIN_CLUSTER_SIZE:
        return result

    for cluster in _cluster_lines(candidates):
        if len(cluster) < MIN_CLUSTER_SIZE:
            continue
        page_indices = {c[0] for c in cluster}
        result["furniture_pages"] |= page_indices
        # A repeated line that carries sentence marks is a sentence (dialogue,
        # a refrain), never an author credit -- see is_byline_like.
        sentence_like = any(any(ch in SENTENCE_MARKS for ch in raw) for _, raw, _ in cluster)
        if result["author"] is None and not sentence_like:
            rep = _representative(cluster, conf_of)
            name = is_byline_like(rep)
            if name:
                result["author"] = name
                result["author_pages"] = page_indices

    return result


def vote_name(readings, seed=None):
    """
    Word-by-word majority vote among several readings of ONE byline.

    `readings` are raw footer-line readings (each is turned into a name with
    the same byline test as everywhere else; readings that are not
    byline-shaped are ignored). `seed` is an already-clean name that votes
    first, so on a tie the first-found reading is kept. Only readings with the
    most common word count take part, then each word position takes its most
    common spelling. Returns None when nothing byline-shaped was read.
    """
    from collections import Counter

    names = [seed] if seed else []
    for raw in readings:
        name = is_byline_like(strip_edges(raw), raw)
        if name:
            names.append(name)
    if not names:
        return None
    n_words = Counter(len(n.split()) for n in names).most_common(1)[0][0]
    pool = [n.split() for n in names if len(n.split()) == n_words]
    return " ".join(Counter(p[i] for p in pool).most_common(1)[0][0] for i in range(n_words))


NAME_VOTE_MIN_SIMILARITY = 0.75


def refine_author(author, crops, reader):
    """
    Re-reads the footer line image(s) with `reader(crop) -> [text, ...]` and
    returns the voted spelling of the author's name -- or `author`
    unchanged if the vote finds nothing byline-shaped, or lands so far from
    the original reading (< NAME_VOTE_MIN_SIMILARITY) that it is more likely
    a different line than a better spelling of the same name.
    """
    readings = []
    for crop in crops:
        readings.extend(reader(crop))
    voted = vote_name(readings, seed=author)
    if not voted or voted == author:
        return author
    if _similarity(voted, author) < NAME_VOTE_MIN_SIMILARITY:
        return author
    return voted


def build_intro(title, author):
    """
    Constructs the one-line spoken intro from whatever was confidently
    detected. Title-only, author-only, both, and neither are all treated
    as equally valid outcomes -- see module docstring. Returns "" (no
    intro at all) if neither was found, which is the common case for any
    document with no running header/footer pattern in the first place.
    """
    if title and author:
        return f"{title}। লেখক {author}।"
    if title:
        return f"{title}।"
    if author:
        return f"লেখক {author}।"
    return ""


def _strip_edge_page_numbers(pages_text):
    """
    Strip standalone page-number lines (e.g. '12', '২', '- ৫ -', 'Page 3',
    'পৃষ্ঠা ১২') from the top and/or bottom of pages when at least 2 pages in a
    multi-page document have a page-number line at that edge (or an explicit
    'Page X' / 'পৃষ্ঠা X' label appears).
    """
    if len(pages_text) < 2:
        return list(pages_text), set()

    top_candidates = set()
    top_explicit = set()
    bottom_candidates = set()
    bottom_explicit = set()

    split_pages = [p.split("\n") for p in pages_text]
    non_empty_indices = [
        [idx for idx, l in enumerate(lines) if l.strip()]
        for lines in split_pages
    ]

    for i, idxs in enumerate(non_empty_indices):
        if not idxs:
            continue
        first_line = split_pages[i][idxs[0]].strip()
        if is_page_number_line(first_line):
            top_candidates.add(i)
            if _is_explicit_page_label(first_line):
                top_explicit.add(i)
        if len(idxs) > 1 or i not in top_candidates:
            last_line = split_pages[i][idxs[-1]].strip()
            if is_page_number_line(last_line):
                bottom_candidates.add(i)
                if _is_explicit_page_label(last_line):
                    bottom_explicit.add(i)

    strip_top = top_candidates if len(top_candidates) >= 2 else top_explicit
    strip_bottom = bottom_candidates if len(bottom_candidates) >= 2 else bottom_explicit

    stripped_pages = []
    touched = set()
    for i, lines in enumerate(split_pages):
        idxs = non_empty_indices[i]
        work = list(lines)
        if i in strip_top and idxs:
            work[idxs[0]] = None
            touched.add(i)
        if i in strip_bottom and len(idxs) > (1 if i in strip_top else 0):
            work[idxs[-1]] = None
            touched.add(i)
        stripped_pages.append("\n".join(l for l in work if l is not None))
    return stripped_pages, touched


def process_document(pages_text, edge_confs=None):
    """
    Top-level entry point: strips standalone edge page numbers, detects and
    strips confirmed running header/footer lines across pages, and builds the
    one-line spoken intro.
    """
    first_confs = last_confs = None
    if edge_confs:
        first_confs = [ec[0] if ec else None for ec in edge_confs]
        last_confs = [ec[1] if ec else None for ec in edge_confs]

    # Pass 1: strip standalone page-number lines at edges so any running
    # title/footer adjacent to them is exposed for Pass 2.
    working_pages, num_stripped_1 = _strip_edge_page_numbers(pages_text)

    # Pass 2: detect & strip recurring header/footer/byline/bullet lines.
    header = detect_header_title(working_pages, first_confs)
    footer = detect_footer_lines(working_pages, last_confs)

    header_pages = header["page_indices"] if header else set()
    footer_pages = footer["furniture_pages"]

    cleaned = []
    for i, page in enumerate(working_pages):
        lines = page.split("\n")
        non_empty_idx = [idx for idx, l in enumerate(lines) if l.strip()]
        if i in header_pages and non_empty_idx:
            lines[non_empty_idx[0]] = None
        if i in footer_pages and len(non_empty_idx) > (1 if i in header_pages else 0):
            lines[non_empty_idx[-1]] = None
        cleaned.append("\n".join(l for l in lines if l is not None))

    # Pass 3: catch any standalone page-number line that sat right inside a
    # stripped header/footer (e.g., line -2 = page number, line -1 = footer).
    cleaned, num_stripped_2 = _strip_edge_page_numbers(cleaned)

    intro = build_intro(header["title"] if header else None, footer["author"])
    info = {
        "title": header["title"] if header else None,
        "title_pages": header_pages,
        "author": footer["author"],
        "author_pages": footer["author_pages"],
        "stripped_pages": header_pages | footer_pages | num_stripped_1 | num_stripped_2,
    }
    return cleaned, intro, info
