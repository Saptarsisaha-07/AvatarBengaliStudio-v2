"""
Bengali PDF & Text Extractor (Layer 1)
--------------------------------------
Extracts clean Unicode Bengali text using:
  - PyMuPDF direct extraction for digital Unicode PDFs (instant & free)
  - Gemini Flash / Vision (`gemini`) for scanned or broken-font PDFs
"""

__version__ = "2.1.0"

from .config import DEFAULT_GEMINI_MODEL
from .engines import (
    DEFAULT_ENGINE,
    ENGINE_CHOICES,
    ENGINE_LABELS,
    EngineAPIError,
    EngineConfigError,
    EngineError,
)
from .pipeline import (
    ExtractionResult,
    PageResult,
    extract_pdf,
    from_pasted_text,
    load_input,
    load_text_file,
)

__all__ = [
    "DEFAULT_ENGINE",
    "DEFAULT_GEMINI_MODEL",
    "ENGINE_CHOICES",
    "ENGINE_LABELS",
    "EngineAPIError",
    "EngineConfigError",
    "EngineError",
    "ExtractionResult",
    "PageResult",
    "extract_pdf",
    "from_pasted_text",
    "load_input",
    "load_text_file",
]
