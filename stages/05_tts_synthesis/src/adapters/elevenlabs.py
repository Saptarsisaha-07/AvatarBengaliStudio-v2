"""
ElevenLabs v3 TTS Adapter (eleven_v3).

Supports dramatic emotion, inline audio tags (e.g. [whispers], [sighs]),
voice settings, and previous_text/next_text continuity across story chunks.
"""

import os
from typing import Any, Dict, Tuple

from src.adapters.base_api import BaseAPITTSAdapter, is_placeholder_value
from src.utils.audio_utils import AudioUtils


class ElevenLabsAdapter(BaseAPITTSAdapter):
    """Adapter for ElevenLabs v3 Text-to-Speech API with cross-chunk continuity."""

    supports_continuity = True
    default_timeout_seconds = 60.0

    _BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"

    # Deterministic mapping from Layer 4 speaker pool IDs to 6 distinct ElevenLabs voices
    # with contrasting gender, age, and vocal timbre.
    _LAYER4_VOICE_MAP = {
        "aditi": "EXAVITQu4vr4xnSDxMaL",   # Sarah (mature, warm narrator - female)
        "riya": "cgSgspJ2msm6clMCkdW9",    # Jessica (playful, bright, young - female)
        "rashmi": "Xb7hH8MSUJpSbSDYk0k2",  # Alice (clear, engaging - female)
        "arjun": "JBFqnCBsd6RMkjVDRZzb",   # George (warm storyteller - male)
        "tapan": "TX3LPaxmHKxFdv7VOQHJ",   # Liam (young, energetic - male)
        "arnav": "FhOnCtjmaAIRIS1Dg2bk",   # Biju S (Bengali accent - male)
    }

    def _resolve_elevenlabs_voice(self, params: Dict[str, Any]) -> str:
        explicit = params.get("voice")
        if explicit and not is_placeholder_value(str(explicit)):
            val = str(explicit).strip()
            return self._LAYER4_VOICE_MAP.get(val.lower(), val)
        env_voice = os.environ.get("ELEVENLABS_VOICE_ID")
        if env_voice and not is_placeholder_value(env_voice):
            return env_voice.strip()
        return self._resolve_voice(params, fallback="JBFqnCBsd6RMkjVDRZzb")

    def _synthesize_impl(
        self,
        cleaned_text: str,
        **params,
    ) -> Tuple[bytes, str, int, Dict[str, Any]]:
        api_key = self._resolve_api_key(params)
        voice_id = self._resolve_elevenlabs_voice(params)
        model_id = str(
            params.get("model_id")
            or self.config.api_model
            or self.config.default_params.get("model_id")
            or "eleven_v3"
        )
        output_format = str(self._resolve_param(params, "output_format", "mp3_44100_128"))

        emotion = str(params.get("emotion") or "").strip().lower()
        description = str(params.get("description") or "")
        is_narration = (not emotion or emotion == "neutral") or ("Narration emotion" in description)
        if "stability" in params and params["stability"] is not None:
            stability = float(params["stability"])
        elif is_narration:
            stability = float(self._resolve_param(params, "stability", 1.0))
        else:
            # Emotional dialogue keeps natural expressiveness on eleven_v3 (0.5)
            stability = 0.5

        voice_settings: Dict[str, Any] = {
            "stability": stability,
            "similarity_boost": float(self._resolve_param(params, "similarity_boost", 0.85)),
            "style": float(self._resolve_param(params, "style_strength", self._resolve_param(params, "style", 0.0))),
            "use_speaker_boost": bool(self._resolve_param(params, "use_speaker_boost", True)),
        }

        body: Dict[str, Any] = {
            "text": cleaned_text,
            "model_id": model_id,
            "voice_settings": voice_settings,
        }

        # Always pass language_code (defaults to model locale, e.g. 'bn') so short
        # Bengali chunks don't drift in accent/language auto-detection across calls.
        lang_code = self._resolve_param(params, "language_code", self.config.locale)
        if lang_code:
            body["language_code"] = str(lang_code)

        # ElevenLabs eleven_v3 rejects previous_text/next_text with HTTP 400;
        # only attach continuity fields for models that support them (e.g. v2).
        supports_model_continuity = "v3" not in model_id.lower()
        if supports_model_continuity:
            if params.get("previous_text"):
                body["previous_text"] = str(params["previous_text"])
            if params.get("next_text"):
                body["next_text"] = str(params["next_text"])
            if params.get("previous_request_ids"):
                body["previous_request_ids"] = list(params["previous_request_ids"])
            if params.get("next_request_ids"):
                body["next_request_ids"] = list(params["next_request_ids"])
        if params.get("seed") is not None:
            body["seed"] = int(params["seed"])

        url = f"{self._BASE_URL}/{voice_id}"
        response = self._http_post(
            url,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg" if output_format.startswith("mp3") else "application/octet-stream",
            },
            json_body=body,
            query_params={"output_format": output_format},
        )

        raw_bytes = response.content
        if output_format.startswith("pcm_"):
            try:
                sr = int(output_format.split("_", 1)[1])
            except ValueError:
                sr = 24000
            audio_bytes = AudioUtils.pcm16_to_wav_bytes(raw_bytes, sample_rate=sr)
            audio_fmt = "wav"
        else:
            sr = self.config.sample_rate or 44100
            audio_bytes = raw_bytes
            audio_fmt = "mp3"

        meta: Dict[str, Any] = {
            "model_id": model_id,
            "voice": voice_id,
            "output_format": output_format,
            "has_previous_text": bool(params.get("previous_text")),
            "has_next_text": bool(params.get("next_text")),
        }
        request_id = response.headers.get("request-id")
        if request_id:
            meta["request_id"] = request_id

        return audio_bytes, audio_fmt, sr, meta
