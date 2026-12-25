"""
engines/__init__.py
-------------------
Gemini Flash / Vision dispatch and dynamic batch planning for Layer 1.
"""

from typing import List, Optional, Tuple

from . import gemini_vision
from .base import EngineAPIError, EngineConfigError, EngineError, OCRPageOutput

DEFAULT_ENGINE = "gemini"
ENGINE_CHOICES = ("gemini",)
ENGINE_LABELS = {"gemini": "Gemini Flash / Vision"}


def validate_engine(engine: str) -> str:
    if engine != "gemini":
        raise ValueError(
            f"Unsupported OCR engine: {engine!r}. Only 'gemini' is configured."
        )
    return engine


def choose_batch_plan(total_ocr_pages: int) -> Tuple[int, int]:
    """
    Pick `(batch_size, max_workers)` based on total non-digital pages so:
      - Small/medium PDFs (<=40 pages) finish in 1 parallel wave (~10-15s).
      - Large PDFs (up to 200+ pages) pack 15 pages/request (~14 requests for
        200 pages), staying under free-tier 15-RPM limits while running fast.
    """
    if total_ocr_pages <= 5:
        return max(1, total_ocr_pages), 1
    if total_ocr_pages <= 15:
        return 5, 3
    if total_ocr_pages <= 45:
        return 8, 5
    return 15, 5


def ocr_pdf_page(
    engine: str,
    pdf_bytes: bytes,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> OCRPageOutput:
    validate_engine(engine)
    return gemini_vision.ocr_pdf_page(pdf_bytes, api_key=api_key, model=model)


def ocr_pdf_batch(
    engine: str,
    pdf_bytes: bytes,
    page_count: int,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> List[OCRPageOutput]:
    validate_engine(engine)
    return gemini_vision.ocr_pdf_batch(
        pdf_bytes, page_count=page_count, api_key=api_key, model=model
    )


__all__ = [
    "DEFAULT_ENGINE",
    "ENGINE_CHOICES",
    "ENGINE_LABELS",
    "EngineAPIError",
    "EngineConfigError",
    "EngineError",
    "OCRPageOutput",
    "choose_batch_plan",
    "ocr_pdf_batch",
    "ocr_pdf_page",
    "validate_engine",
]
