"""
Tests for the Google Gemini LLMClient using `httpx.MockTransport` -- deterministic
and offline.
"""

import json
import httpx
import pytest

from layer2_attribution import config
from layer2_attribution.llm_client import (
    APIRequestError,
    GenerationAborted,
    LLMClient,
    ProviderConfigError,
)


def _mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


VALID_SEGMENTS = [
    {"speaker": "narrator", "emotion": "neutral", "text": "রবি বলল,"},
    {"speaker": "রবি", "emotion": "joy", "text": "আজ ভালো দিন।"},
]


# ------------------------------------------------------------------ config/auth
def test_gemini_defaults_and_resolution(monkeypatch):
    monkeypatch.delenv("LAYER2_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")

    client = LLMClient()
    assert client.provider_name == "gemini"
    assert client.model_name == "gemini-3.5-flash-lite"

    custom = LLMClient(model_name="gemini-3.5-flash", api_key="override-key")
    assert custom.model_name == "gemini-3.5-flash"


def test_missing_or_placeholder_api_key_fails_fast_on_warm_up(monkeypatch):
    monkeypatch.delenv("LAYER2_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")

    client = LLMClient()
    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
        client.warm_up()


def test_warm_up_validates_without_making_http_requests(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "real-looking-key")
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={})

    client = LLMClient(http_client=_mock_client(handler))
    client.warm_up()
    client.warm_up()
    assert calls == []


# ------------------------------------------------------------------ Gemini API
def test_gemini_complete_uses_structured_output_schema_and_ignores_thought_parts():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": json.dumps(VALID_SEGMENTS, ensure_ascii=False)},
                            ]
                        },
                    }
                ],
                "usageMetadata": {"candidatesTokenCount": 42},
            },
        )

    progress_seen = []
    client = LLMClient(
        model_name="gemini-2.5-flash",
        api_key="gem-secret",
        http_client=_mock_client(handler),
    )
    client.on_progress = lambda tokens, elapsed: progress_seen.append(tokens)

    raw, elapsed = client.complete("prompt text")
    assert json.loads(raw) == VALID_SEGMENTS
    assert elapsed >= 0
    assert progress_seen == [42]

    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "gem-secret"
    gen_cfg = captured["body"]["generationConfig"]
    assert gen_cfg["responseMimeType"] == "application/json"
    assert gen_cfg["responseSchema"]["type"] == "ARRAY"
    assert gen_cfg["responseSchema"]["items"]["properties"]["emotion"]["enum"] == list(
        config.EMOTION_VOCAB
    )
    assert gen_cfg["thinkingConfig"] == {"thinkingBudget": 0}


def test_set_emotions_updates_schema_enum():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"finishReason": "STOP", "content": {"parts": [{"text": "[]"}]}}
                ]
            },
        )

    client = LLMClient(api_key="gem-secret", http_client=_mock_client(handler))
    client.set_emotions(["neutral", "joy"])
    client.complete("prompt")
    enum_vals = captured["body"]["generationConfig"]["responseSchema"]["items"]["properties"]["emotion"]["enum"]
    assert enum_vals == ["neutral", "joy"]


def test_gemini_max_tokens_raises_generation_aborted():
    def handler(_request):
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"parts": [{"text": '[{"speaker": "রবি"'}]},
                    }
                ],
                "usageMetadata": {"candidatesTokenCount": 100},
            },
        )

    client = LLMClient(api_key="gem-secret", http_client=_mock_client(handler))
    with pytest.raises(GenerationAborted) as exc_info:
        client.complete("prompt")
    assert exc_info.value.reason == "token_cap"
    assert exc_info.value.tokens == 100


def test_gemini_safety_block_raises_generation_aborted():
    def handler(_request):
        return httpx.Response(
            200,
            json={"promptFeedback": {"blockReason": "SAFETY"}},
        )

    client = LLMClient(api_key="gem-secret", http_client=_mock_client(handler))
    with pytest.raises(GenerationAborted) as exc_info:
        client.complete("prompt")
    assert exc_info.value.reason == "blocked:safety"


def test_gemini_complete_short_uses_gender_enum_schema():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": '{"gender": "female"}'}]},
                    }
                ]
            },
        )

    client = LLMClient(
        model_name="gemini-3.5-flash-lite",
        api_key="gem-secret",
        http_client=_mock_client(handler),
    )
    ans, _ = client.complete_short("Name: মিতা")
    assert ans == "female"
    gen_cfg = captured["body"]["generationConfig"]
    assert gen_cfg["responseSchema"] == {
        "type": "OBJECT",
        "properties": {"gender": {"type": "STRING", "enum": ["male", "female", "unknown"]}},
        "required": ["gender"],
    }


# --------------------------------------------------------- Retries & Errors
def test_transient_429_is_retried_and_recovers(monkeypatch):
    monkeypatch.setattr(config, "API_MAX_RETRIES", 2)
    monkeypatch.setattr(config, "API_RETRY_BACKOFF_SECONDS", 0.0)
    attempts = {"n": 0}

    def handler(_request):
        attempts["n"] += 1
        if attempts["n"] < 2:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": json.dumps(VALID_SEGMENTS)}]},
                    }
                ]
            },
        )

    client = LLMClient(api_key="gem-secret", http_client=_mock_client(handler))
    raw, _ = client.complete("prompt")
    assert json.loads(raw) == VALID_SEGMENTS
    assert attempts["n"] == 2


def test_401_raises_provider_config_error_without_retries(monkeypatch):
    monkeypatch.setattr(config, "API_MAX_RETRIES", 3)
    attempts = {"n": 0}

    def handler(_request):
        attempts["n"] += 1
        return httpx.Response(401, text="invalid api key")

    client = LLMClient(api_key="bad-key", http_client=_mock_client(handler))
    with pytest.raises(ProviderConfigError, match="Authentication failed"):
        client.complete("prompt")
    assert attempts["n"] == 1


def test_timeout_raises_generation_aborted():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    client = LLMClient(api_key="gem-secret", http_client=_mock_client(handler))
    with pytest.raises(GenerationAborted) as exc_info:
        client.complete("prompt")
    assert exc_info.value.reason == "timeout"


def test_non_400_http_error_raises_api_request_error(monkeypatch):
    monkeypatch.setattr(config, "API_MAX_RETRIES", 0)

    def handler(_request):
        return httpx.Response(500, text="internal server error")

    client = LLMClient(api_key="gem-secret", http_client=_mock_client(handler))
    with pytest.raises(APIRequestError, match="HTTP 500"):
        client.complete("prompt")
