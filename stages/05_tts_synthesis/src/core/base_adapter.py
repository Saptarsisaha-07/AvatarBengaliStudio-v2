"""
Base adapter interface and data transfer objects for Bengali TTS models.
Provides unified AudioResult, ModelConfig, and TTSAdapter abstract class.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
import io
import time


@dataclass
class ModelConfig:
    """Configuration metadata for a TTS model."""
    id: str
    name: str
    type: str  # 'api' or 'local'
    provider: str
    adapter_class: str
    enabled: bool = True
    voice: Optional[str] = None
    voices: List[str] = field(default_factory=list)
    voice_labels: Dict[str, str] = field(default_factory=dict)
    gender: str = "Neutral"
    locale: str = "bn"
    region: str = "Standard"
    sample_rate: int = 24000
    cost_per_million_chars: float = 0.00
    description: str = ""
    api_model: Optional[str] = None
    auth_key_env: Optional[str] = None
    checkpoint: Optional[str] = None
    device: str = "cpu"
    default_params: Dict[str, Any] = field(default_factory=dict)
    raw_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioResult:
    """Standardized output container for any TTS synthesis run."""
    model_id: str
    model_name: str
    model_type: str  # 'api' | 'local'
    provider: str
    audio_bytes: bytes = b""
    sample_rate: int = 24000
    format: str = "wav"  # 'wav' | 'mp3'
    duration_seconds: float = 0.0
    latency_seconds: float = 0.0
    real_time_factor: float = 0.0
    text_processed: str = ""
    char_count: int = 0
    estimated_cost: float = 0.0
    success: bool = True
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    audio_file_path: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def calculate_rtf(self) -> float:
        """Calculate Real-Time Factor (Latency / Audio Duration)."""
        if self.duration_seconds > 0:
            self.real_time_factor = round(self.latency_seconds / self.duration_seconds, 4)
        else:
            self.real_time_factor = 0.0
        return self.real_time_factor

    def get_audio_stream(self) -> io.BytesIO:
        """Return BytesIO stream for playback or conversion."""
        return io.BytesIO(self.audio_bytes)


class TTSAdapter(ABC):
    """Abstract Base Class for all Bengali TTS model adapters."""

    def __init__(self, config: ModelConfig):
        self.config = config

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def model_type(self) -> str:
        return self.config.type

    @property
    def provider(self) -> str:
        return self.config.provider

    def calculate_cost(self, char_count: int) -> float:
        """Calculate estimated cost for the text based on character pricing."""
        if self.config.cost_per_million_chars > 0:
            return round((char_count / 1_000_000.0) * self.config.cost_per_million_chars, 6)
        return 0.0

    @abstractmethod
    def synthesize(self, text: str, **params) -> AudioResult:
        """
        Synthesize Bengali text into an AudioResult.
        Must handle errors gracefully and never raise unhandled exceptions.
        """
        pass

    def check_availability(self) -> Tuple[bool, str]:
        """Check if model dependencies, checkpoints, or API keys are available."""
        return True, "Ready"
