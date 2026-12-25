"""
Google Gemini 2.5 Flash TTS Adapter (gemini-2.5-flash-preview-tts).

Supports natural-language acting & emotion direction alongside Bengali text,
returning 24kHz 16-bit PCM wrapped into standard WAV audio.
"""

import base64
import re
from typing import Any, Dict, Tuple

from src.adapters.base_api import BaseAPITTSAdapter
from src.utils.audio_utils import AudioUtils


class GeminiTTSAdapter(BaseAPITTSAdapter):
    """Adapter for Google Gemini native Text-to-Speech via the Gemini REST API."""

    fallback_key_envs = ("GOOGLE_API_KEY",)
    default_timeout_seconds = 60.0

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    # Deterministic mapping from Layer 4 speaker pool IDs to distinct Gemini TTS voices
    _LAYER4_VOICE_MAP = {
        "aditi": "Kore",
        "riya": "Aoede",
        "rashmi": "Leda",
        "arjun": "Puck",
        "tapan": "Charon",
        "arnav": "Fenrir",
        "zephyr": "Zephyr",
        "orus": "Orus",
    }

    def _resolve_gemini_voice(self, params: Dict[str, Any]) -> str:
        raw_voice = self._resolve_voice(params, fallback="Kore")
        return self._LAYER4_VOICE_MAP.get(raw_voice.lower(), raw_voice)

    @staticmethod
    def _build_directed_prompt(text: str, description: str = "", emotion: str = "", style: str = "") -> str:
        """Combine natural-language acting/emotion direction with Bengali transcript."""
        parts = []
        desc_lower = description.lower()
        for p in (description, emotion, style):
            val = str(p).strip() if p else ""
            if not val:
                continue
            if p is emotion and val.lower() in desc_lower:
                continue
            parts.append(val)
        if not parts:
            return f"Read the following Bengali transcript aloud verbatim:\n\n{text}"
        direction = "; ".join(parts)
        return f"Read the following Bengali transcript aloud verbatim with this acting direction ({direction}):\n\n{text}"

    @staticmethod
    def _parse_sample_rate(mime_type: str, default: int = 24000) -> int:
        match = re.search(r"rate=(\d+)", mime_type or "")
        return int(match.group(1)) if match else default

    def _synthesize_impl(
        self,
        cleaned_text: str,
        **params,
    ) -> Tuple[bytes, str, int, Dict[str, Any]]:
        api_key = self._resolve_api_key(params)
        model_name = str(
            params.get("model")
            or self.config.api_model
            or self.config.default_params.get("model")
            or "gemini-2.5-flash-preview-tts"
        )
        voice = self._resolve_gemini_voice(params)
        description = str(self._resolve_param(params, "description", "") or "")
        emotion = str(params.get("emotion") or "")
        style = str(params.get("style") or "")
        prompt_text = self._build_directed_prompt(cleaned_text, description=description, emotion=emotion, style=style)

        generation_config: Dict[str, Any] = {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice,
                    }
                }
            },
        }
        temperature = params.get("temperature")
        if temperature is not None:
            generation_config["temperature"] = float(temperature)

        url = f"{self._BASE_URL}/{model_name}:generateContent"
        response = self._http_post(
            url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            json_body={
                "contents": [{"parts": [{"text": prompt_text}]}],
                "generationConfig": generation_config,
            },
        )
        payload = response.json()

        audio_b64 = None
        mime_type = "audio/L16;codec=pcm;rate=24000"
        for candidate in payload.get("candidates", []):
            content = candidate.get("content") or {}
            for part in content.get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data") or {}
                if inline.get("data"):
                    audio_b64 = inline["data"]
                    mime_type = inline.get("mimeType") or inline.get("mime_type") or mime_type
                    break
            if audio_b64:
                break

        if not audio_b64:
            reasons = [c.get("finishReason") for c in payload.get("candidates", []) if c.get("finishReason")]
            reason_note = f" (finishReason: {', '.join(reasons)})" if reasons else ""
            raise ValueError(f"Gemini TTS response did not contain audio inlineData{reason_note}.")

        raw_bytes = base64.b64decode(audio_b64)
        sample_rate = self._parse_sample_rate(mime_type, default=self.config.sample_rate or 24000)
        wav_bytes = raw_bytes if "wav" in mime_type.lower() else AudioUtils.pcm16_to_wav_bytes(raw_bytes, sample_rate=sample_rate)

        return wav_bytes, "wav", sample_rate, {
            "model": model_name,
            "voice": voice,
            "description": description,
            "mime_type": mime_type,
        }
