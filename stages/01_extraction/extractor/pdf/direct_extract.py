"""
direct_extract.py
------------------
Step 1 of the pipeline: extract text directly from the PDF's embedded text
layer using PyMuPDF (fitz), and slice non-digital pages into compact multi-page
PDF chunks for Gemini Flash / Vision.
"""

from typing import List
import fitz  # PyMuPDF


def extract_direct_text_per_page(pdf_path: str) -> List[str]:
    """
    Return a list of strings, one per page, containing whatever text PyMuPDF
    could pull directly from the PDF's content stream.
    """
    with fitz.open(pdf_path) as doc:
        return [page.get_text("text") for page in doc]


def get_page_count(pdf_path: str) -> int:
    with fitz.open(pdf_path) as doc:
        return doc.page_count


def extract_pages_batches(pdf_path: str, page_groups: List[List[int]]) -> List[bytes]:
    """
    Slice multiple groups of 0-indexed pages in a single file open, compressing
    and deduplicating PDF objects (`garbage=3, deflate=True`) to keep Gemini
    upload payloads small and fast on 100-200+ page PDFs.
    """
    if not page_groups:
        return []
    outputs: List[bytes] = []
    with fitz.open(pdf_path) as src:
        total = src.page_count
        for group in page_groups:
            if not group:
                raise ValueError("Each page group must be non-empty")
            sub = fitz.open()
            try:
                for page_number in group:
                    if page_number < 0 or page_number >= total:
                        raise IndexError(
                            f"Page {page_number} out of range for {pdf_path} ({total} pages)"
                        )
                    sub.insert_pdf(src, from_page=page_number, to_page=page_number)
                outputs.append(sub.tobytes(garbage=3, deflate=True))
            finally:
                sub.close()
    return outputs


def extract_pages_pdf_bytes(pdf_path: str, page_numbers: List[int]) -> bytes:
    """Slice one or more 0-indexed pages from `pdf_path` into an in-memory PDF."""
    if not page_numbers:
        raise ValueError("page_numbers must not be empty")
    return extract_pages_batches(pdf_path, [page_numbers])[0]


def extract_single_page_pdf_bytes(pdf_path: str, page_number: int) -> bytes:
    """Slice a single 0-indexed page from `pdf_path` into an in-memory 1-page PDF."""
    return extract_pages_batches(pdf_path, [[page_number]])[0]
