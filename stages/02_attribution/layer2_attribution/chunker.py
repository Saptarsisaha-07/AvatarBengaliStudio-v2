"""
Splits clean Bengali text into LLM-sized chunks, by paragraph/scene boundary
rather than a fixed character count -- splitting mid-scene risks losing the
context the LLM needs to correctly attribute a line of dialogue.
"""

import re

from .config import MAX_CHUNK_CHARS, MIN_SPLIT_CHARS


def split_into_paragraphs(text: str) -> list:
    """Blank-line-separated paragraphs, stripped, empty ones dropped."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in paragraphs if p.strip()]


def split_long_paragraph(paragraph: str, max_chars: int) -> list:
    """
    Fallback only: used when a single paragraph itself exceeds max_chars.
    Splits on Bengali/standard sentence-ending punctuation so we never cut a
    sentence in half.
    """
    sentences = re.split(r"(?<=[।!?])\s+", paragraph)
    chunks = []
    current = ""
    for sentence in sentences:
        candidate = (current + " " + sentence).strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list:
    """
    Groups consecutive paragraphs together up to max_chars per chunk.
    Never splits a paragraph unless that single paragraph alone exceeds
    max_chars, in which case split_long_paragraph() is used as a fallback.
    """
    paragraphs = split_into_paragraphs(text)
    if not paragraphs:
        return []

    chunks = []
    current = ""

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para

        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        if len(para) > max_chars:
            sub_chunks = split_long_paragraph(para, max_chars)
            if sub_chunks:
                chunks.extend(sub_chunks[:-1])
                current = sub_chunks[-1]
        else:
            current = para

    if current:
        chunks.append(current)

    return chunks


# Boundaries to split at, best first: a blank line, a line break, then the end
# of a sentence (optionally followed by a closing quote, so a quoted line is
# never cut in half).
_SPLIT_PATTERNS = (
    re.compile(r"\n\s*\n"),
    re.compile(r"\n"),
    re.compile(r"(?:(?<=[।!?])|(?<=[।!?][\u201d\"\u2019]))\s+"),
)


def split_chunk_in_two(chunk: str, min_chars: int = MIN_SPLIT_CHARS):
    """
    Splits one chunk into two halves at the boundary nearest its middle.
    Returns (left, right), or None if the chunk is too short to be worth
    splitting or has no usable boundary.

    Used by attribute() when a model call on a chunk had to be aborted: the
    same prompt would likely misbehave the same way, but two half-size
    prompts are a different problem for the model and cost half the output
    each.
    """
    if len(chunk) < min_chars:
        return None
    mid = len(chunk) // 2
    for pattern in _SPLIT_PATTERNS:
        candidates = list(pattern.finditer(chunk))
        if not candidates:
            continue
        best = min(candidates, key=lambda m: abs(m.start() - mid))
        left = chunk[:best.start()].strip()
        right = chunk[best.end():].strip()
        if left and right:
            return left, right
    return None
