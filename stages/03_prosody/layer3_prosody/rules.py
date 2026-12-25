"""
The deterministic text rules behind Layer 3: splitting, punctuation
classification, TTS-text cleaning, and pace. Pure functions, no state, no
model calls -- every one is unit-tested on its own.
"""

import re
import unicodedata
from dataclasses import dataclass

from .config import ProsodyConfig

# ---------------------------------------------------------------------------
# Characters
# ---------------------------------------------------------------------------

# Chinese-style punctuation that Qwen sometimes drifts into. Layer 2 already
# maps these back; doing it again here is a cheap safety net so a stray "。"
# can never make a sentence end invisible to the pause rules.
_CJK_PUNCT = str.maketrans({
    "。": "।",   # 。 -> ।
    "？": "?",        # ？
    "！": "!",        # ！
    "，": ",",        # ，
    "、": ",",        # 、
    "；": ";",        # ；
    "：": ":",        # ：
})

_QUOTE_CHARS = "“”‘’\"«»„‟"   # “ ” ‘ ’ " « » „ ‟
_CLOSERS = "”’\"')»]）"
_DASHES = "—–―"                                         # — – ―

# A run of sentence-ending marks plus any closing quotes/brackets after it.
_TERMINATOR_RE = re.compile(
    r"(?:[।॥!?…]|\.{3})+[" + re.escape(_CLOSERS) + r"]*"
)

# Words that end in a full stop without ending the sentence ("Dr. Smith").
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g",
    "i.e", "vol", "fig", "inc", "ltd", "co", "mt", "approx", "dept", "rs",
}
_EN_PERIOD_RE = re.compile(r"\.[" + re.escape(_CLOSERS) + r"]*\s+")
_TRAILING_WORD_RE = re.compile(r"(\S+)$")
_CLAUSE_SPLIT_RE = re.compile(
    r"[^,;:" + _DASHES + r"]+[,;:" + _DASHES + r"]*\s*|[,;:" + _DASHES + r"]+\s*"
)
_PARA_SPLIT_RE = re.compile(r"\n[^\S\n]*\n\s*")
_APOS_EDGE_RE = re.compile(r"(?<![A-Za-z])'|'(?![A-Za-z])")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_LEAD_DASH_RE = re.compile(r"^\s*[" + _DASHES + r"]+\s*")
_WS_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([।॥!?,;:…])")
_QUOTE_TRANSLATE = {ord(c): None for c in _QUOTE_CHARS}
_OPENERS = "“‘\"'(["


def normalize_punctuation(text: str) -> str:
    return text.translate(_CJK_PUNCT)


def is_content_char(ch: str) -> bool:
    """Letters, combining marks (Bengali vowel signs, virama...) and digits."""
    return unicodedata.category(ch)[0] in ("L", "M", "N")


def content_len(s: str) -> int:
    return sum(1 for ch in s if is_content_char(ch))


def content_only(s: str) -> str:
    return "".join(ch for ch in s if is_content_char(ch))


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

@dataclass
class Piece:
    raw: str              # exact slice of the segment text, stripped
    struct: str = ""      # "paragraph" | "line" | "" -- a newline in the text
                          # that follows this piece
    forced: bool = False  # cut at a space because no punctuation was available
    merged_from: int = 1      # how many original pieces were merged into this one
    lost_pause_ms: int = 0    # pauses merging removed (unscaled, approximate):
                              # that silence is now up to the TTS model


def _split_on_terminators(line: str) -> list:
    """Cut after every run of । ॥ ! ? … (closing quotes stay with it).
    A danda always ends a sentence, even with no space after it ('না।তারপর').
    '?' / '!' / '…' glued to a Latin letter or digit are left alone, so a URL
    like 'a.com/?id=1' is not cut."""
    tokens, start = [], 0
    for m in _TERMINATOR_RE.finditer(line):
        end = m.end()
        run = m.group(0)
        has_danda = "।" in run or "॥" in run
        nxt = line[end:end + 1]
        if end < len(line) and not has_danda and nxt.isascii() and nxt.isalnum():
            continue
        tokens.append(line[start:end])
        start = end
    if start < len(line):
        tokens.append(line[start:])
    return tokens


def _split_on_english_periods(token: str) -> list:
    """
    Cut after an ASCII full stop that really ends a sentence:
    'I love books. আমি বই পড়ি।' -> two pieces. Not cut: abbreviations
    (Dr. Mr. etc.), initials (A. B. Roy), numbered items ('1. '), words that
    already contain a dot (e.g, U.S), and a stop followed by a lowercase
    Latin word. The next sentence must start with an uppercase Latin letter,
    a Bengali letter/digit, a digit or an opening quote.
    """
    out, start = [], 0
    for m in _EN_PERIOD_RE.finditer(token):
        wm = _TRAILING_WORD_RE.search(token[:m.start()])
        rest = token[m.end():]
        if not wm or not rest:
            continue
        word = wm.group(1)
        if word.endswith("."):
            continue
        w = word.lower().strip(_OPENERS)
        if "." in w or w in _ABBREVIATIONS or w.isdigit() or re.fullmatch(r"[a-z]", w):
            continue
        first = rest[0]
        if not (first.isupper() or first.isdigit() or "ঀ" <= first <= "৿"
                or first in _OPENERS):
            continue
        out.append(token[start:m.end()])
        start = m.end()
    out.append(token[start:])
    return out


def split_sentences(line: str) -> list:
    """
    Sentence-level split on । ॥ ! ? ellipsis and a real English full stop.
    A run like '?!' or '……' stays together, and closing quotes/brackets stay
    with their sentence. Pieces with no letters at all (a lone '”' or '…')
    are glued onto the previous sentence -- or, at the very start, onto the
    next one -- so no TTS call is ever made on pure punctuation and no text
    is lost.
    """
    tokens = []
    for t in _split_on_terminators(line):
        tokens.extend(_split_on_english_periods(t))
    tokens = [t.strip() for t in tokens]
    tokens = [t for t in tokens if t]
    merged = []
    pending = ""
    for tok in tokens:
        if content_len(tok) == 0:
            if merged:
                merged[-1] = merged[-1] + " " + tok
            else:
                pending = (pending + " " + tok).strip()
            continue
        if pending:
            tok = pending + " " + tok
            pending = ""
        merged.append(tok)
    if pending:                      # the whole line was punctuation
        merged.append(pending)
    return merged


def _hard_split(text: str, max_chars: int) -> list:
    """Last resort: cut at the last space at or before max_chars."""
    out = []
    rest = text.strip()
    while len(rest) > max_chars:
        cut = rest.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars            # one enormous "word": cut it
        out.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        out.append(rest)
    return out


def split_long(sentence: str, max_chars: int) -> list:
    """
    Cut a sentence longer than max_chars. Prefer clause punctuation (, ; : —)
    and pack clauses greedily up to the limit; only a single clause that is
    itself too long is cut at a space. Returns list of (text, forced).
    """
    if len(sentence) <= max_chars:
        return [(sentence, False)]
    clauses = _CLAUSE_SPLIT_RE.findall(sentence)
    out = []
    current = ""
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        candidate = (current + " " + clause).strip() if current else clause
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            out.append((current, False))
            current = ""
        if len(clause) > max_chars:
            parts = _hard_split(clause, max_chars)
            for part in parts[:-1]:
                out.append((part, True))
            current = parts[-1]
        else:
            current = clause
    if current:
        out.append((current, False))
    return out


_DIALOGUE_OPENERS = "—–―“‘\""
DIALOGUE_START_RE = re.compile(r"^\s*[" + re.escape(_DIALOGUE_OPENERS) + r"]")
# the gap between two segments in the source text, ending on a dialogue opener
GAP_DIALOGUE_RE = re.compile(r"\n[^\S\n]*[" + re.escape(_DIALOGUE_OPENERS) + r"]")


def _logical_lines(paragraph: str, mode: str) -> list:
    """Single newlines -> real line breaks or soft wraps (see config.line_break_mode)."""
    raw = [ln.strip() for ln in paragraph.split("\n") if ln.strip()]
    if mode == "always" or len(raw) <= 1:
        return raw
    out = []
    for ln in raw:
        if not out:
            out.append(ln)
        elif mode == "auto" and DIALOGUE_START_RE.match(ln):
            out.append(ln)
        else:                                   # soft wrap: same sentence continues
            out[-1] = out[-1] + " " + ln
    return out


def split_segment(text: str, max_chars: int, line_mode: str = "auto") -> list:
    """
    One segment's text -> ordered list of Piece. Newlines inside the text are
    honoured (blank line -> 'paragraph'; single newline -> 'line' or a soft
    wrap, per line_mode); the last piece of the segment carries no struct --
    the boundary to the NEXT segment is decided by annotate.py (alignment to
    the source text).
    """
    text = normalize_punctuation(text)
    pieces = []
    paragraphs = [p for p in _PARA_SPLIT_RE.split(text) if p.strip()]
    for pi, para in enumerate(paragraphs):
        lines = _logical_lines(para, line_mode)
        for li, line in enumerate(lines):
            last_line = li == len(lines) - 1
            last_para = pi == len(paragraphs) - 1
            sentences = split_sentences(line)
            for si, sentence in enumerate(sentences):
                parts = split_long(sentence, max_chars)
                for ki, (part, forced) in enumerate(parts):
                    is_last_of_line = si == len(sentences) - 1 and ki == len(parts) - 1
                    struct = ""
                    if is_last_of_line:
                        if last_line and not last_para:
                            struct = "paragraph"
                        elif not last_line:
                            struct = "line"
                    pieces.append(Piece(raw=part, struct=struct, forced=forced))
    return pieces


# ---------------------------------------------------------------------------
# Classifying how a chunk ends
# ---------------------------------------------------------------------------

def terminal_kind(raw: str) -> str:
    """
    'danda' | 'double_danda' | 'question' | 'exclaim' | 'ellipsis' | 'dash' |
    'semicolon' | 'comma' | 'none'  -- looking past closing quotes/brackets.
    """
    s = normalize_punctuation(raw).rstrip()
    while s and s[-1] in _CLOSERS:
        s = s[:-1].rstrip()
    if not s:
        return "none"
    if s.endswith("…") or s.endswith("..."):
        return "ellipsis"
    last = s[-1]
    if last == ".":                      # English full stop = sentence end
        return "danda"
    if last == "?":
        return "question"
    if last == "!":
        return "exclaim"
    if last == "।":
        return "danda"
    if last == "॥":
        return "double_danda"
    if last in _DASHES:
        return "dash"
    if last in ";:":
        return "semicolon"
    if last == ",":
        return "comma"
    return "none"


# kind -> (config attribute, pause_reason)
_KIND_TABLE = {
    "danda": ("pause_sentence_ms", "sentence_end"),
    "double_danda": ("pause_double_danda_ms", "double_danda"),
    "question": ("pause_question_ms", "question"),
    "exclaim": ("pause_exclaim_ms", "exclamation"),
    "ellipsis": ("pause_ellipsis_ms", "ellipsis"),
    "dash": ("pause_dash_ms", "dash"),
    "semicolon": ("pause_semicolon_ms", "semicolon"),
    "comma": ("pause_comma_ms", "comma"),
    "none": ("pause_unterminated_ms", "unterminated"),
}


def base_pause(kind: str, cfg: ProsodyConfig) -> tuple:
    attr, reason = _KIND_TABLE[kind]
    return getattr(cfg, attr), reason


# ---------------------------------------------------------------------------
# Cleaning text for the TTS model
# ---------------------------------------------------------------------------

def clean_for_tts(raw: str, cfg: ProsodyConfig) -> str:
    """
    Same words, TTS-friendly punctuation:
      * quote marks removed (the model would try to voice or skip them oddly;
        who is speaking is already known from Layer 2),
      * a dialogue dash at the start of the line removed,
      * a trailing dash (cut-off speech) becomes an ellipsis,
      * runs of ellipsis dots become one mark,
      * spacing tidied, NFC normalized,
      * "।" appended if the chunk has no sentence end (configurable).
    Never adds, drops or rewrites a word.
    """
    s = normalize_punctuation(raw)
    s = unicodedata.normalize("NFC", s)
    # ASCII apostrophe is kept only between two Latin letters ("don't")
    s = _APOS_EDGE_RE.sub("", s)
    s = s.translate(_QUOTE_TRANSLATE)
    s = _MD_HEADING_RE.sub("", s)                                 # markdown headings
    s = _LEAD_DASH_RE.sub("", s)                                  # dialogue dash
    s = re.sub(r"\s*[" + _DASHES + r"]+\s*$", cfg.ellipsis_tts, s)  # cut-off
    s = _WS_RE.sub(" ", s)
    s = re.sub(r"(?:…|\.{2,})(?:\s*(?:…|\.{2,}))*", cfg.ellipsis_tts, s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = s.strip()
    if (cfg.append_danda_if_unterminated and s
            and is_content_char(s[-1])):
        s += "।"
    return s


# ---------------------------------------------------------------------------
# Pace
# ---------------------------------------------------------------------------

def pace_for(emotion: str, speaker: str, kind: str, cfg: ProsodyConfig) -> tuple:
    """(label, factor). Narration is damped toward 1.0; trailing-off lines are
    slower; exclamations slightly faster."""
    base = cfg.emotion_pace.get(emotion, 1.0)
    damping = cfg.narrator_pace_damping if speaker == "narrator" else 1.0
    factor = 1.0 + (base - 1.0) * damping
    if kind == "ellipsis":
        factor *= cfg.ellipsis_pace_factor
    elif kind == "exclaim":
        factor *= cfg.exclaim_pace_factor
    factor = round(max(cfg.pace_min, min(cfg.pace_max, factor)), 2)
    if factor < cfg.slow_below:
        label = "slow"
    elif factor > cfg.fast_above:
        label = "fast"
    else:
        label = "moderate"
    return label, factor


# ---------------------------------------------------------------------------
# Merging very short chunks
# ---------------------------------------------------------------------------

def merge_short_pieces(pieces: list, cfg: ProsodyConfig) -> tuple:
    """
    Fold chunks shorter than cfg.min_chunk_chars (measured on the cleaned
    tts_text) into a neighbour of the SAME segment -- never across segments,
    so two voices are never mixed. Very short input is a suspected weak spot
    for TTS models (untested on Parler); the cost is that the silence between the merged sentences is
    left to the model's own phrasing.

    A short piece is joined to the NEXT one first (so "না মা।" leads into the
    following sentence), otherwise to the previous one. It is NOT joined when:
      * a paragraph / line break follows the earlier piece (that pause is real),
      * the earlier piece ends in an ellipsis or a dash (a hesitation or
        cut-off is meant to be heard as a pause),
      * the result would exceed max_chunk_chars.
    Returns (pieces, number_of_merges).
    """
    if cfg.min_chunk_chars <= 0 or len(pieces) < 2:
        return pieces, 0

    def short(p):
        return len(clean_for_tts(p.raw, cfg)) < cfg.min_chunk_chars

    def can_join(a, b, limit=None):
        cap = cfg.max_chunk_chars if limit is None else min(cfg.max_chunk_chars, limit)
        return (not a.struct
                and terminal_kind(a.raw) not in ("ellipsis", "dash")
                and len(a.raw) + 1 + len(b.raw) <= cap)

    def join(a, b):          # the pause after the pair is the second piece's
        lost = base_pause(terminal_kind(a.raw), cfg)[0]    # the gap a|b that vanishes
        return Piece(raw=a.raw + " " + b.raw, struct=b.struct, forced=b.forced,
                     merged_from=a.merged_from + b.merged_from,
                     lost_pause_ms=a.lost_pause_ms + b.lost_pause_ms + lost)

    merges = 0
    work = list(pieces)
    forward = []
    i = 0
    while i < len(work):                       # short piece -> next piece
        p = work[i]
        if short(p) and i + 1 < len(work) and can_join(p, work[i + 1]):
            work[i + 1] = join(p, work[i + 1])
            merges += 1
        else:
            forward.append(p)
        i += 1

    result = []
    for p in forward:                          # still short -> previous piece
        if result and short(p) and can_join(result[-1], p):
            result[-1] = join(result[-1], p)
            merges += 1
        else:
            result.append(p)

    # Pack consecutive same-segment sentences up to pack_target_chars to reduce
    # TTS API roundtrips while preserving natural multi-sentence phrasing.
    pack_cap = getattr(cfg, "pack_target_chars", 0)
    if getattr(cfg, "pack_sentences", False) and pack_cap > 0 and len(result) > 1:
        packed = [result[0]]
        for p in result[1:]:
            if can_join(packed[-1], p, limit=pack_cap):
                packed[-1] = join(packed[-1], p)
                merges += 1
            else:
                packed.append(p)
        result = packed

    return result, merges
