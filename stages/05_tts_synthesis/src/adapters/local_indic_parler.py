"""
IndicParler TTS Adapter for Bengali (ai4bharat/indic-parler-tts).
Controllable speech synthesis with descriptive text prompts for voice style,
emotion, and pace. Runs locally on CPU or GPU via Hugging Face.
"""

import os
import threading
import time
from typing import Optional, Tuple

import numpy as np

from src.core.base_adapter import AudioResult, ModelConfig, TTSAdapter
from src.utils.audio_utils import AudioUtils
from src.utils.proxy_utils import no_proxy_context
from src.utils.text_processor import TextProcessor


class IndicParlerAdapter(TTSAdapter):
    """Adapter for AI4Bharat IndicParler-TTS with controllable voice descriptions."""

    # Class-level cache to avoid reloading the ~1-2 GB model on every call
    _model_cache = {}
    _tokenizer_cache = {}

    # torch.manual_seed() is process-global; serialize seeded generate() calls.
    _generate_lock = threading.Lock()

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.checkpoint = config.checkpoint or "ai4bharat/indic-parler-tts"
        self._requested_device = config.device
        self.device_str = config.device or "cpu"
        self.device = None
        self._model = None
        self._tokenizer = None
        self.default_description = config.default_params.get(
            "description",
            (
                "Aditi speaks in Bengali with Narration emotion, at a clear, "
                "moderate pace. The recording is of very high quality with no "
                "background noise."
            ),
        )

    def _resolve_device(self):
        import torch
        if self._requested_device:
            dev_str = self._requested_device
        else:
            dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_str = dev_str
        self.device = torch.device(dev_str)
        return self.device

    @staticmethod
    def _resolve_hf_token(explicit: Optional[str] = None) -> Optional[str]:
        token = (
            explicit
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or os.environ.get("HUGGINGFACE_TOKEN")
        )
        if not token:
            try:
                from huggingface_hub import get_token
                token = get_token()
            except Exception:
                token = None
        return token

    def _load_model(self, hf_token: Optional[str] = None):
        """Lazy-load model and tokenizers into class-level cache."""
        import torch
        device = self._resolve_device()
        cache_key = self.checkpoint
        if cache_key not in IndicParlerAdapter._model_cache:
            from parler_tts import ParlerTTSConfig, ParlerTTSForConditionalGeneration
            from transformers import AutoTokenizer, GenerationConfig

            ParlerTTSConfig.has_no_defaults_at_init = True
            resolved_token = self._resolve_hf_token(hf_token)

            with no_proxy_context():
                tokenizer = AutoTokenizer.from_pretrained(cache_key, token=resolved_token)
                model = ParlerTTSForConditionalGeneration.from_pretrained(cache_key, token=resolved_token)

            model.to(device)
            model.eval()
            if getattr(model, "generation_config", None) is None:
                try:
                    model.generation_config = GenerationConfig.from_model_config(model.config)
                except Exception:
                    model.generation_config = GenerationConfig()

            try:
                text_encoder_name = getattr(model.config.text_encoder, "_name_or_path", None)
                if text_encoder_name:
                    with no_proxy_context():
                        desc_tokenizer = AutoTokenizer.from_pretrained(text_encoder_name, token=resolved_token)
                else:
                    desc_tokenizer = tokenizer
            except Exception:
                desc_tokenizer = tokenizer

            IndicParlerAdapter._tokenizer_cache[cache_key] = {
                "prompt": tokenizer,
                "description": desc_tokenizer,
            }
            IndicParlerAdapter._model_cache[cache_key] = model

        self._tokenizer = IndicParlerAdapter._tokenizer_cache[cache_key]
        self._model = IndicParlerAdapter._model_cache[cache_key]

    def check_availability(self) -> Tuple[bool, str]:
        """Check whether torch, parler_tts, and HF cache/token are available."""
        try:
            import torch  # noqa: F401
        except ImportError:
            return False, "PyTorch (torch) is not installed."

        try:
            import parler_tts  # noqa: F401
        except ImportError:
            return False, (
                "parler-tts package not installed. "
                "Run: pip install git+https://github.com/huggingface/parler-tts.git"
            )

        hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        model_cache_dir = os.path.join(hf_home, "hub", f"models--{self.checkpoint.replace('/', '--')}")
        if os.path.exists(model_cache_dir):
            return True, f"IndicParler-TTS Ready [Locally Cached] (Device: {self.device_str})"

        if not self._resolve_hf_token():
            return False, (
                "Gated Model: 'ai4bharat/indic-parler-tts' requires Hugging Face authentication. "
                "Set HF_TOKEN in .env."
            )

        return True, f"IndicParler-TTS Ready (Device: {self.device_str})"

    def synthesize(self, text: str, **params) -> AudioResult:
        """Synthesize Bengali speech locally with IndicParler-TTS."""
        start_time = time.perf_counter()
        cleaned_text = TextProcessor.normalize(text)
        char_count = len(cleaned_text)

        if not cleaned_text:
            return AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                success=False,
                error_message="Input text is empty after normalization.",
            )

        description = params.get("description", self.default_description)
        hf_token = params.get("hf_token")

        try:
            import torch
            self._load_model(hf_token=hf_token)

            desc_tok = self._tokenizer["description"]
            prompt_tok = self._tokenizer["prompt"]
            input_ids = desc_tok(description, return_tensors="pt").input_ids.to(self.device)
            prompt_input_ids = prompt_tok(cleaned_text, return_tensors="pt").input_ids.to(self.device)

            temperature = float(params.get("temperature", 1.0))
            seed = params.get("seed")
            if seed is not None:
                seed = int(seed)

            with IndicParlerAdapter._generate_lock:
                if seed is not None:
                    torch.manual_seed(seed)
                with torch.no_grad():
                    generation = self._model.generate(
                        input_ids=input_ids,
                        prompt_input_ids=prompt_input_ids,
                        do_sample=True,
                        temperature=temperature,
                    )

            audio_arr = generation.cpu().numpy().squeeze()
            if audio_arr.ndim == 0 or len(audio_arr) == 0:
                raise ValueError("Model returned empty waveform.")

            sampling_rate = int(getattr(self._model.config, "sampling_rate", self.config.sample_rate))
            wav_bytes = AudioUtils.numpy_to_wav_bytes(audio_arr.astype(np.float32), sample_rate=sampling_rate)
            latency = round(time.perf_counter() - start_time, 3)
            duration = round(len(audio_arr) / float(sampling_rate), 3)
            cost = self.calculate_cost(char_count)

            result = AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                audio_bytes=wav_bytes,
                sample_rate=sampling_rate,
                format="wav",
                duration_seconds=duration,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                estimated_cost=cost,
                success=True,
                metadata={
                    "checkpoint": self.checkpoint,
                    "device": self.device_str,
                    "description": description,
                    "seed": seed,
                    "temperature": temperature,
                },
            )
            result.calculate_rtf()
            return result

        except Exception as e:
            latency = round(time.perf_counter() - start_time, 3)
            err_str = str(e)
            if "gated repo" in err_str.lower() or "401" in err_str or "restricted" in err_str.lower():
                err_msg = (
                    "ai4bharat/indic-parler-tts is a gated Hugging Face model.\n"
                    "1. Visit https://huggingface.co/ai4bharat/indic-parler-tts and accept access.\n"
                    "2. Generate a Read token at https://huggingface.co/settings/tokens.\n"
                    "3. Set HF_TOKEN in .env."
                )
            else:
                err_msg = f"IndicParler-TTS error: {err_str}"

            return AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                success=False,
                error_message=err_msg,
            )
