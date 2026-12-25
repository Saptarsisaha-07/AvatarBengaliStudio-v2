"""
Google Gemini API provider with Structured Outputs (JSON Schema).

Supports Gemini 2.5 Flash, Gemini 2.5 Flash-Lite, and newer Gemini models via
the Generative Language REST API (`generateContent`).
"""

import json

from .. import config
from .base import APIRequestError, BaseAPIProvider, GenerationAborted


def _attribution_gemini_schema(emotions=None) -> dict:
    vocab = list(emotions) if emotions else list(config.EMOTION_VOCAB)
    return {
        "type": "ARRAY",
        "items": {
            "type": "OBJECT",
            "properties": {
                "speaker": {"type": "STRING"},
                "emotion": {"type": "STRING", "enum": vocab},
                "text": {"type": "STRING"},
            },
            "required": ["speaker", "emotion", "text"],
        },
    }


_GENDER_GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "gender": {"type": "STRING", "enum": ["male", "female", "unknown"]},
    },
    "required": ["gender"],
}


def _extract_gemini_text(data: dict) -> tuple[str, str | None, int]:
    """Return (text, finish_reason, output_tokens) from a generateContent payload."""
    candidates = data.get("candidates") or []
    if not candidates:
        block_reason = (data.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise GenerationAborted(f"blocked:{str(block_reason).lower()}")
        raise APIRequestError(f"Gemini returned no candidates: {data}")

    candidate = candidates[0]
    finish_reason = candidate.get("finishReason")
    parts = (candidate.get("content") or {}).get("parts") or []
    text_parts = [
        p.get("text", "")
        for p in parts
        if isinstance(p, dict) and not p.get("thought") and p.get("text")
    ]
    text = "".join(text_parts)

    usage = data.get("usageMetadata") or {}
    tokens = int(usage.get("candidatesTokenCount") or 0)
    return text, finish_reason, tokens


class GeminiProvider(BaseAPIProvider):
    """REST client for Google Gemini (`generateContent`) with JSON Schema outputs."""

    def _endpoint(self) -> str:
        return f"{self.base_url}/models/{self.model_name}:generateContent"

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    def _supports_thinking_budget(self) -> bool:
        return "2.5" in self.model_name

    def complete(self, prompt: str) -> tuple[str, float]:
        gen_config: dict = {
            "temperature": config.LLM_TEMPERATURE,
            "responseMimeType": "application/json",
            "responseSchema": _attribution_gemini_schema(getattr(self, "emotions", None)),
        }
        if config.MAX_OUTPUT_TOKENS is not None:
            gen_config["maxOutputTokens"] = config.MAX_OUTPUT_TOKENS
        if config.LLM_SEED is not None:
            gen_config["seed"] = config.LLM_SEED
        if config.GEMINI_THINKING_BUDGET is not None and self._supports_thinking_budget():
            gen_config["thinkingConfig"] = {"thinkingBudget": config.GEMINI_THINKING_BUDGET}

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        data, elapsed = self._post_json(self._endpoint(), self._headers(), payload)
        text, finish_reason, tokens = _extract_gemini_text(data)

        if self.on_progress and tokens:
            self.on_progress(tokens, elapsed)

        if finish_reason == "MAX_TOKENS":
            raise GenerationAborted("token_cap", text, tokens, elapsed)
        if finish_reason in {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}:
            raise GenerationAborted(f"blocked:{finish_reason.lower()}", text, tokens, elapsed)

        return text, elapsed

    def complete_short(self, prompt: str, max_tokens: int | None = None) -> tuple[str, float]:
        cap = config.GENDER_MAX_TOKENS if max_tokens is None else max_tokens
        gen_config: dict = {
            "temperature": 0.0,
            "maxOutputTokens": max(cap, 64),
            "responseMimeType": "application/json",
            "responseSchema": _GENDER_GEMINI_SCHEMA,
        }
        if self._supports_thinking_budget():
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        data, elapsed = self._post_json(self._endpoint(), self._headers(), payload)
        text, _finish_reason, _tokens = _extract_gemini_text(data)
        stripped = text.strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict) and isinstance(parsed.get("gender"), str):
                return parsed["gender"].strip(), elapsed
        except ValueError:
            pass
        return stripped.strip('"').strip(), elapsed
