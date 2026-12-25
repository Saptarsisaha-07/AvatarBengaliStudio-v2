"""Layer 4 -- Voice Casting Resolver. See README.md for the contract."""
from .resolver import cast
from .chunks import cast_chunks
from .schema import (CastingResult, ChunkCastingResult, ResolvedChunk,
                     ResolvedSegment, VoiceProfile)
from .config import CastingOptions

__all__ = ["cast", "cast_chunks", "CastingResult", "ChunkCastingResult",
           "ResolvedChunk", "ResolvedSegment", "VoiceProfile", "CastingOptions"]
