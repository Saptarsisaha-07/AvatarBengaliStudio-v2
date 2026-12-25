"""
gemini_vision.py
----------------
Gemini Flash / Vision OCR engine.

Sends single-page or multi-page PDF chunks directly (as `application/pdf` inline
data) to Google's Gemini `generateContent` REST API and returns clean Unicode
Bengali text with minimal matra and punctuation errors.
"""

import json
from typing import List, Optional

import fitz  # PyMuPDF

from .. import config
from .base import (
    EngineAPIError,
    OCRPageOutput,
    encode_base64,
    post_json,
    require_engine_setting,
    strip_markdown_fences,
)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

BENGALI_OCR_PROMPT = (
    "You are a high-precision OCR transcription engine for Bengali and mixed "
    "Bengali-English documents.\n"
    "Transcribe ALL visible text on this page verbatim into clean Unicode (NFC) text.\n"
    "Rules:\n"
    "1. Preserve every Bengali character, vowel sign (matra: া, ি, ী, ু, ূ, ৃ, ে, ৈ, ো, ৌ), "
    "conjunct (যুক্তাক্ষর), nukta (ড়, ঢ়, য়), chandrabindu (ঁ), anusvara (ং), visarga (ঃ), "
    "and Bengali digits (০-৯) accurately.\n"
    "2. Preserve Bengali danda (।), double danda (॥), em-dash (—), ellipsis (…), and quotation marks "
    "exactly as printed.\n"
    "3. Keep any genuine English words, brand names, or ASCII numbers exactly as written.\n"
    "4. Follow natural reading order: keep each paragraph as continuous unwrapped text "
    "(do NOT insert hard line breaks inside a wrapped sentence; only break lines between "
    "distinct paragraphs, dialogue turns, headings, or verse).\n"
    "5. Output ONLY the transcribed text. Do not add commentary, summaries, translations, or markdown code fences."
)

_BATCH_OCR_PROMPT_TEMPLATE = (
    "You are a high-precision OCR transcription engine for Bengali and mixed "
    "Bengali-English documents.\n"
    "This PDF has exactly {page_count} pages. Transcribe ALL visible text on EACH page "
    "verbatim into clean Unicode (NFC) text, keeping exact Bengali matras, conjuncts "
    "(যুক্তাক্ষর), nukta (ড়, ঢ়, য়), chandrabindu (ঁ), danda (।), em-dashes (—), "
    "quotes, and any genuine English words/numbers.\n"
    "Return a JSON object with a `pages` array of length {page_count} (one string per page, "
    "in exact page order; use an empty string for any blank page). Join wrapped lines within "
    "each paragraph into continuous lines; only keep breaks between paragraphs, dialogue, or headings. "
    "Do not summarize or omit text."
)


def _request_gemini(
    pdf_bytes: bytes,
    prompt: str,
    generation_config: dict,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: int = 180,
) -> tuple:
    resolved_key = require_engine_setting("GEMINI_API_KEY", "Gemini API key", override=api_key)
    resolved_model = model or config.get_setting("GEMINI_MODEL", config.DEFAULT_GEMINI_MODEL)

    url = f"{GEMINI_API_BASE}/models/{resolved_model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "application/pdf",
                            "data": encode_base64(pdf_bytes),
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": generation_config,
    }
    headers = {"x-goog-api-key": resolved_key}

    data = post_json(url, payload, headers=headers, timeout=timeout, engine_name="Gemini Vision")

    prompt_feedback = data.get("promptFeedback") or {}
    if prompt_feedback.get("blockReason"):
        raise EngineAPIError(
            f"Gemini Vision blocked the page request: {prompt_feedback['blockReason']}"
        )

    candidates = data.get("candidates") or []
    if not candidates:
        raise EngineAPIError("Gemini Vision returned no candidates.")

    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
    return "\n".join(texts), resolved_model


def ocr_pdf_page(
    pdf_bytes: bytes,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: int = 120,
) -> OCRPageOutput:
    """Send a single-page PDF directly to Gemini Flash / Vision."""
    raw, resolved_model = _request_gemini(
        pdf_bytes=pdf_bytes,
        prompt=BENGALI_OCR_PROMPT,
        generation_config={"temperature": 0.0},
        api_key=api_key,
        model=model,
        timeout=timeout,
    )
    return OCRPageOutput(text=strip_markdown_fences(raw), engine="gemini", model=resolved_model)


def _slice_pdf_range(pdf_bytes: bytes, start: int, end: int) -> bytes:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as src:
        sub = fitz.open()
        try:
            sub.insert_pdf(src, from_page=start, to_page=end - 1)
            return sub.tobytes(garbage=3, deflate=True)
        finally:
            sub.close()


def ocr_pdf_batch(
    pdf_bytes: bytes,
    page_count: int,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: int = 180,
) -> List[OCRPageOutput]:
    """
    Transcribe a multi-page PDF chunk in a single Gemini Vision request using
    structured JSON output (`pages: string[]`). If the returned array length
    mismatches (e.g., on unusually dense scans), recursively bisect the chunk
    so minimal extra API calls are made.
    """
    if page_count <= 1:
        return [ocr_pdf_page(pdf_bytes, api_key=api_key, model=model, timeout=timeout)]

    gen_cfg = {
        "temperature": 0.0,
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "pages": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                }
            },
            "required": ["pages"],
        },
    }
    raw, resolved_model = _request_gemini(
        pdf_bytes=pdf_bytes,
        prompt=_BATCH_OCR_PROMPT_TEMPLATE.format(page_count=page_count),
        generation_config=gen_cfg,
        api_key=api_key,
        model=model,
        timeout=timeout,
    )

    try:
        parsed = json.loads(strip_markdown_fences(raw))
        pages = parsed.get("pages") if isinstance(parsed, dict) else None
    except ValueError:
        pages = None

    if isinstance(pages, list) and len(pages) == page_count:
        return [
            OCRPageOutput(text=str(p or "").strip(), engine="gemini", model=resolved_model)
            for p in pages
        ]

    # Bisect the batch in half rather than dropping straight to 1-by-1 calls.
    mid = page_count // 2
    left_bytes = _slice_pdf_range(pdf_bytes, 0, mid)
    right_bytes = _slice_pdf_range(pdf_bytes, mid, page_count)
    return (
        ocr_pdf_batch(left_bytes, mid, api_key=api_key, model=model, timeout=timeout)
        + ocr_pdf_batch(right_bytes, page_count - mid, api_key=api_key, model=model, timeout=timeout)
    )
