"""PDF direct extraction and multi-page slicing helpers (PyMuPDF)."""

from .direct_extract import (
    extract_direct_text_per_page,
    extract_pages_batches,
    extract_pages_pdf_bytes,
    extract_single_page_pdf_bytes,
    get_page_count,
)

__all__ = [
    "extract_direct_text_per_page",
    "extract_pages_batches",
    "extract_pages_pdf_bytes",
    "extract_single_page_pdf_bytes",
    "get_page_count",
]
