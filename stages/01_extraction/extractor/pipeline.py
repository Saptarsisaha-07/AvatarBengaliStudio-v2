"""
pipeline.py
-----------
Orchestrates the full Layer 1 extraction pipeline, page by page:

  1. Fast path (PyMuPDF): extract embedded Unicode text (`pdf/direct_extract.py`).
  2. Validate each page (`text/validator.py`):
       - Usable Bengali Unicode -> keep directly (instant and free).
       - Scanned or broken legacy font -> slice into compressed multi-page PDF
         batches and transcribe via Gemini Flash / Vision (`engines/`).
  3. Clean up extracted text (`text/postprocess.py`) and optionally align
     punctuation from damaged text layers (`text/punct_guide.py`).
  4. Strip recurring running headers/footers and build the one-time spoken
     title/author intro (`text/header_footer.py`).
"""

import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import engines
from .pdf import direct_extract
from .text import header_footer, postprocess, punct_guide, validator


@dataclass
class PageResult:
    page_number: int          # 0-indexed
    method: str               # "direct" or "ocr"
    text: str
    bengali_ratio: float = 0.0
    dict_hit_ratio: float = 0.0
    corrections: List = field(default_factory=list)
    ocr_engine_used: Optional[str] = None


@dataclass
class ExtractionResult:
    pdf_path: str
    pages: List[PageResult] = field(default_factory=list)
    intro: str = ""
    header_footer_info: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        body = postprocess.join_pages([p.text for p in self.pages])
        if self.intro:
            return self.intro + "\n\n" + body
        return body

    @property
    def summary(self) -> str:
        direct_count = sum(1 for p in self.pages if p.method == "direct")
        ocr_count = sum(1 for p in self.pages if p.method == "ocr")
        return (
            f"{len(self.pages)} page(s) total -- "
            f"{direct_count} extracted directly (PyMuPDF), {ocr_count} processed via Gemini Vision."
        )

    def correction_log(self) -> str:
        kind_labels = {
            "punctuation_from_text_layer": "punctuation fixed from the PDF's text layer",
        }
        lines = []
        for page in self.pages:
            if not page.corrections:
                continue
            lines.append(f"Page {page.page_number + 1}:")
            for c in page.corrections:
                kind = kind_labels.get(c["kind"], c["kind"])
                lines.append(f"  [{kind}] {c['original']!r} -> {c['corrected']!r}")
        if not lines:
            return ""
        header = (
            "CORRECTION LOG -- automatic text-layer punctuation alignments applied.\n"
            + "-" * 70
        )
        return header + "\n" + "\n".join(lines)

    def correction_counts(self) -> dict:
        counts: dict = {}
        for page in self.pages:
            for c in page.corrections:
                counts[c["kind"]] = counts.get(c["kind"], 0) + 1
        return counts


def extract_pdf(
    pdf_path: str,
    ocr_engine: str = engines.DEFAULT_ENGINE,
    model: Optional[str] = None,
    ratio_threshold: float = validator.DEFAULT_BENGALI_RATIO_THRESHOLD,
    dict_threshold: float = validator.DEFAULT_DICT_HIT_THRESHOLD,
    force_ocr: bool = False,
    auto_correct: bool = True,
    strip_header_footer: bool = True,
    api_key: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> ExtractionResult:
    """
    Run the full Layer 1 extraction pipeline on a PDF and return an ExtractionResult.

    Digital Unicode pages are extracted directly via PyMuPDF (instant & free).
    Scanned or broken-font pages are batched into multi-page PDF chunks and
    sent concurrently to Gemini Flash / Vision (`gemini`).
    """
    engines.validate_engine(ocr_engine)

    total_pages = direct_extract.get_page_count(pdf_path)
    result = ExtractionResult(pdf_path=pdf_path)
    direct_texts = direct_extract.extract_direct_text_per_page(pdf_path)

    pages_by_index: Dict[int, PageResult] = {}
    ocr_meta = []
    completed_count = 0

    for page_number in range(total_pages):
        direct_text = direct_texts[page_number]
        ratio = validator.bengali_ratio(direct_text)
        dict_ratio = validator.dictionary_hit_ratio(direct_text)
        use_direct = (not force_ocr) and validator.is_page_text_usable(
            direct_text, ratio_threshold=ratio_threshold, dict_threshold=dict_threshold
        )

        if use_direct:
            pages_by_index[page_number] = PageResult(
                page_number=page_number,
                method="direct",
                text=postprocess.clean_text(direct_text),
                bengali_ratio=ratio,
                dict_hit_ratio=dict_ratio,
            )
            completed_count += 1
            if progress_callback:
                progress_callback(completed_count, total_pages, "direct")
        else:
            ocr_meta.append((page_number, direct_text, ratio, dict_ratio))

    def _finalize_ocr_page(meta, ocr_out: engines.OCRPageOutput) -> PageResult:
        page_number, direct_text, ratio, dict_ratio = meta
        final_text = postprocess.clean_text(ocr_out.text)
        page_corrections = []
        if auto_correct and punct_guide.layer_can_guide(direct_text, ratio):
            try:
                final_text, punct_changes = punct_guide.guide_punctuation(final_text, direct_text)
                page_corrections = list(punct_changes)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"Punctuation check against text layer skipped on page "
                    f"{page_number + 1} ({type(exc).__name__}: {exc}).",
                    RuntimeWarning,
                )
        return PageResult(
            page_number=page_number,
            method="ocr",
            text=final_text,
            bengali_ratio=ratio,
            dict_hit_ratio=dict_ratio,
            corrections=page_corrections,
            ocr_engine_used=ocr_engine,
        )

    if ocr_meta:
        batch_size, max_workers = engines.choose_batch_plan(len(ocr_meta))
        chunks = [ocr_meta[i:i + batch_size] for i in range(0, len(ocr_meta), batch_size)]
        chunk_bytes = direct_extract.extract_pages_batches(
            pdf_path, [[m[0] for m in c] for c in chunks]
        )

        def _run_chunk(chunk_and_bytes) -> List[PageResult]:
            chunk, pdf_bytes = chunk_and_bytes
            if len(chunk) == 1:
                outs = [engines.ocr_pdf_page(ocr_engine, pdf_bytes, api_key=api_key, model=model)]
            else:
                outs = engines.ocr_pdf_batch(
                    ocr_engine,
                    pdf_bytes,
                    page_count=len(chunk),
                    api_key=api_key,
                    model=model,
                )
            return [_finalize_ocr_page(meta, out) for meta, out in zip(chunk, outs)]

        batches = list(zip(chunks, chunk_bytes))
        if len(batches) == 1 or max_workers <= 1:
            for item in batches:
                for page_res in _run_chunk(item):
                    pages_by_index[page_res.page_number] = page_res
                    completed_count += 1
                    if progress_callback:
                        progress_callback(completed_count, total_pages, "ocr")
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as executor:
                futures = [executor.submit(_run_chunk, b) for b in batches]
                for fut in as_completed(futures):
                    for page_res in fut.result():
                        pages_by_index[page_res.page_number] = page_res
                        completed_count += 1
                        if progress_callback:
                            progress_callback(completed_count, total_pages, "ocr")

    result.pages = [pages_by_index[i] for i in range(total_pages)]

    if strip_header_footer and result.pages:
        cleaned_texts, intro, hf_info = header_footer.process_document(
            [p.text for p in result.pages],
        )
        for page, cleaned in zip(result.pages, cleaned_texts):
            page.text = cleaned
        result.intro = intro
        result.header_footer_info = hf_info

    for page in result.pages:
        page.text = postprocess.unwrap_broken_lines(page.text)

    return result


_LEGACY_ENCODINGS = ("cp1252", "latin-1")
_MIN_BENGALI_RATIO_FOR_FALLBACK = 0.05


def _looks_like_utf16(raw: bytes):
    """Return 'utf-16-le' / 'utf-16-be' for BOM-less UTF-16, else None."""
    sample = raw[:4000]
    if len(sample) < 4:
        return None
    even, odd = sample[0::2], sample[1::2]

    def frac(bs):
        return sum(1 for b in bs if b in (0x00, 0x09)) / max(1, len(bs))

    if frac(odd) > 0.6 and frac(even) < 0.2:
        return "utf-16-le"
    if frac(even) > 0.6 and frac(odd) < 0.2:
        return "utf-16-be"
    return None


def _decode_text_bytes(raw: bytes):
    """Decode a text file's bytes. Returns (text, encoding_used)."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    guess = _looks_like_utf16(raw)
    if guess:
        try:
            return raw.decode(guess), guess
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8",) + _LEGACY_ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-replace"


def _single_text_result(source_label: str, raw_text: str, empty_message: str) -> ExtractionResult:
    """Normalize newlines, reject blank input, and wrap text in a 1-page ExtractionResult."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise ValueError(empty_message)
    cleaned_text = text.strip()
    page = PageResult(
        page_number=0,
        method="direct",
        text=cleaned_text,
        bengali_ratio=validator.bengali_ratio(cleaned_text),
        dict_hit_ratio=validator.dictionary_hit_ratio(cleaned_text),
    )
    return ExtractionResult(
        pdf_path=source_label,
        pages=[page],
        intro="",
        header_footer_info={},
    )


def load_text_file(path: str) -> ExtractionResult:
    """
    Loads text from a .txt file, handling UTF-8, UTF-8 with BOM, and UTF-16.
    Applies newline normalization (\r\n / \r -> \n) and validates non-empty input.
    """
    path_str = os.fspath(path) if hasattr(path, "__fspath__") else str(path)
    if not os.path.isfile(path_str):
        raise FileNotFoundError(f"File not found: {path_str}")

    with open(path_str, "rb") as f:
        raw_bytes = f.read()

    decoded, used_enc = _decode_text_bytes(raw_bytes)

    if used_enc in _LEGACY_ENCODINGS and decoded.strip():
        ratio = validator.bengali_ratio(decoded)
        if ratio < _MIN_BENGALI_RATIO_FOR_FALLBACK:
            raise ValueError(
                f"Input file '{path_str}' is not valid UTF-8 or UTF-16 (decoded as {used_enc}, "
                f"Bengali ratio {ratio:.2f}). Re-save it as UTF-8."
            )

    return _single_text_result(
        path_str,
        decoded,
        f"Input file '{path_str}' is empty or contains only whitespace.",
    )


def from_pasted_text(text: str) -> ExtractionResult:
    """Create an ExtractionResult from a pasted text string."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    return _single_text_result(
        "<pasted_text>",
        text,
        "Input text is empty or contains only whitespace.",
    )


def load_input(source: str, **kwargs) -> ExtractionResult:
    """
    Unified input loader for Layer 1:
      - Path to a .pdf file -> extract_pdf
      - Path to a .txt file -> load_text_file
      - Raw pasted text     -> from_pasted_text
    """
    if not isinstance(source, str):
        raise TypeError(f"Expected str or path, got {type(source).__name__}")

    if "\n" in source or "\r" in source:
        return from_pasted_text(source)

    lower = source.lower()
    if lower.endswith(".pdf"):
        return extract_pdf(source, **kwargs)
    if lower.endswith(".txt"):
        return load_text_file(source)

    if os.path.isfile(source):
        try:
            with open(source, "rb") as f:
                if f.read(4) == b"%PDF":
                    return extract_pdf(source, **kwargs)
        except Exception:
            pass
        return load_text_file(source)

    return from_pasted_text(source)
