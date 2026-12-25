"""
Shared base class for HTTP / cloud API Bengali TTS adapters.

Centralizes API key & placeholder resolution, proxy bypass, HTTP error handling,
text normalization, timing/cost/RTF accounting, and AudioResult creation.
"""

import os
import re
import threading
import time
from abc import abstractmethod
from typing import Any, Dict, Iterable, Optional, Tuple

import requests

_ORIG_REQUESTS_POST = requests.post
_THREAD_LOCAL = threading.local()
_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_RETRY_IN_SEC_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


def _get_session() -> requests.Session:
    """Return a thread-local requests.Session for HTTP keep-alive connection pooling."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess

from src.core.base_adapter import AudioResult, ModelConfig, TTSAdapter
from src.utils.audio_utils import AudioUtils
from src.utils.proxy_utils import no_proxy_context
from src.utils.text_processor import TextProcessor


_PLACEHOLDER_PREFIXES = ("your_", "replace_", "<", "placeholder")
_PLACEHOLDER_SUFFIXES = ("_here", ">")


def is_placeholder_value(value: Optional[str]) -> bool:
    """Return True if a secret/config value is empty or an unedited template placeholder."""
    if not value:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    if lower in {"changeme", "todo", "none", "null", "xxx"}:
        return True
    if lower.startswith(_PLACEHOLDER_PREFIXES) and (
        lower.endswith(_PLACEHOLDER_SUFFIXES) or "api_key" in lower or "token" in lower or "key" in lower
    ):
        return True
    return False


class BaseAPITTSAdapter(TTSAdapter):
    """Base adapter for cloud/API TTS providers."""

    supports_continuity: bool = False
    fallback_key_envs: Tuple[str, ...] = ()
    default_timeout_seconds: float = 45.0

    def _resolve_api_key(
        self,
        params: Optional[Dict[str, Any]] = None,
        extra_envs: Iterable[str] = (),
    ) -> Optional[str]:
        """Resolve an API key from call params or configured environment variables."""
        if params and not is_placeholder_value(params.get("api_key")):
            return str(params["api_key"]).strip()

        env_candidates = []
        if self.config.auth_key_env:
            env_candidates.append(self.config.auth_key_env)
        env_candidates.extend(self.fallback_key_envs)
        env_candidates.extend(extra_envs)

        for env_name in env_candidates:
            val = os.environ.get(env_name)
            if not is_placeholder_value(val):
                return val.strip()
        return None

    def _resolve_voice(self, params: Dict[str, Any], fallback: str = "") -> str:
        """Resolve target voice from call params or model config."""
        voice = params.get("voice") or self.config.voice or self.config.default_params.get("voice") or fallback
        return str(voice).strip() if voice else fallback

    def _resolve_param(self, params: Dict[str, Any], key: str, default: Any = None) -> Any:
        """Resolve parameter from call params, then config.default_params, then default."""
        if key in params and params[key] is not None:
            return params[key]
        if key in self.config.default_params and self.config.default_params[key] is not None:
            return self.config.default_params[key]
        return default

    def check_availability(self) -> Tuple[bool, str]:
        """Verify required API key has been configured (not a placeholder)."""
        if not self._resolve_api_key():
            env_hint = self.config.auth_key_env or "API_KEY"
            return False, f"Missing API key: set {env_hint} in .env or environment."
        return True, f"{self.name} Ready (API)"

    @classmethod
    def _parse_retry_wait(cls, response: requests.Response, attempt: int) -> Optional[float]:
        """Return seconds to sleep before retrying, or None for unrecoverable daily/zero quota."""
        detail = cls._extract_http_error(response)
        lower = detail.lower()
        if response.status_code == 429 and (
            "per day" in lower or "perday" in lower or "per_day" in lower or "limit: 0" in lower
        ):
            return None
        retry_after = response.headers.get("Retry-After") if hasattr(response, "headers") else None
        if retry_after:
            try:
                val = float(retry_after)
                if val > 65.0:
                    return None
                return max(0.5, val + 0.5)
            except (TypeError, ValueError):
                pass
        match = _RETRY_IN_SEC_RE.search(detail)
        if match:
            val = float(match.group(1))
            if val > 65.0:
                return None
            return min(65.0, val + 0.5)
        return float(min(12, 2 ** attempt))

    def _http_post(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        query_params: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        max_retries: int = 3,
    ) -> requests.Response:
        """Execute an HTTP POST with keep-alive pooling, retries on 429/5xx, and proxy bypass."""
        req_timeout = timeout or self.default_timeout_seconds
        post_fn = requests.post if requests.post is not _ORIG_REQUESTS_POST else _get_session().post
        last_response: Optional[requests.Response] = None

        for attempt in range(max_retries + 1):
            try:
                with no_proxy_context():
                    response = post_fn(
                        url,
                        headers=headers,
                        json=json_body,
                        params=query_params,
                        timeout=req_timeout,
                    )
            except requests.RequestException as exc:
                if attempt < max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Network error calling {self.provider}: {exc}") from exc

            last_response = response
            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                wait = self._parse_retry_wait(response, attempt)
                if wait is None:
                    break
                time.sleep(wait)
                continue
            break

        assert last_response is not None
        if not last_response.ok:
            detail = self._extract_http_error(last_response)
            raise RuntimeError(f"HTTP {last_response.status_code} from {self.provider}: {detail}")
        return last_response

    @staticmethod
    def _extract_http_error(response: requests.Response) -> str:
        """Extract a concise error message from a failed HTTP response."""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                err = payload.get("error") or payload.get("detail") or payload.get("message")
                if isinstance(err, dict):
                    return str(err.get("message") or err.get("status") or err)
                if err:
                    return str(err)
                return str(payload)[:300]
        except Exception:
            pass
        text = (response.text or "").strip()
        return text[:300] if text else response.reason or "Unknown HTTP error"

    def _error_result(
        self,
        message: str,
        *,
        cleaned_text: str = "",
        char_count: int = 0,
        latency: float = 0.0,
    ) -> AudioResult:
        """Construct a standardized failure AudioResult."""
        return AudioResult(
            model_id=self.id,
            model_name=self.name,
            model_type=self.model_type,
            provider=self.provider,
            latency_seconds=latency,
            text_processed=cleaned_text,
            char_count=char_count,
            success=False,
            error_message=message,
        )

    @abstractmethod
    def _synthesize_impl(
        self,
        cleaned_text: str,
        **params,
    ) -> Tuple[bytes, str, int, Dict[str, Any]]:
        """
        Provider-specific synthesis call.
        Must return (audio_bytes, audio_format, sample_rate, metadata_dict).
        """
        raise NotImplementedError

    def synthesize(self, text: str, **params) -> AudioResult:
        """Normalize text, validate credentials, run synthesis, and wrap into AudioResult."""
        start_time = time.perf_counter()
        cleaned_text = TextProcessor.normalize(text)
        char_count = len(cleaned_text)

        if not cleaned_text:
            return self._error_result("Input text is empty after normalization.")

        if not self._resolve_api_key(params):
            env_hint = self.config.auth_key_env or "API_KEY"
            return self._error_result(
                f"API key not configured for {self.name}. Set {env_hint} in .env or pass api_key.",
                cleaned_text=cleaned_text,
                char_count=char_count,
            )

        try:
            audio_bytes, audio_format, sample_rate, metadata = self._synthesize_impl(cleaned_text, **params)
            if not audio_bytes:
                raise ValueError(f"{self.name} returned empty audio payload.")

            if params.get("ensure_wav") and audio_format.lower() != "wav":
                audio_bytes, sample_rate = AudioUtils.convert_to_wav_bytes(audio_bytes)
                audio_format = "wav"

            latency = round(time.perf_counter() - start_time, 3)
            duration = AudioUtils.get_audio_duration(audio_bytes, audio_format=audio_format, sample_rate=sample_rate)
            detected_sr = AudioUtils.get_sample_rate(audio_bytes) or sample_rate
            cost = self.calculate_cost(char_count)

            result = AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                audio_bytes=audio_bytes,
                sample_rate=detected_sr,
                format=audio_format.lower(),
                duration_seconds=duration,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                estimated_cost=cost,
                success=True,
                metadata=metadata,
            )
            result.calculate_rtf()
            return result

        except Exception as e:
            latency = round(time.perf_counter() - start_time, 3)
            return self._error_result(
                f"{self.name} error: {e}",
                cleaned_text=cleaned_text,
                char_count=char_count,
                latency=latency,
            )
