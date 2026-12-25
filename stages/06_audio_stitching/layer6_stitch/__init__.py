"""Layer 6 -- audio stitching. Reads a manifest JSON, writes one audiobook MP3."""

from .config import StitchConfig
from .schema import StitchError, StitchResult
from .stitch import stitch

__all__ = ["stitch", "StitchConfig", "StitchError", "StitchResult"]
