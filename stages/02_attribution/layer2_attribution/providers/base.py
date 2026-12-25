"""
Shared HTTP client lifecycle, exceptions, pacing, and retry logic for Gemini API.
"""

import random
import re
import time
import httpx

from .. import config

_RETRY_IN_RE = re.compile(r"retry(?:\s+in|\s+after)?\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


class GenerationAborted(Exception):
    """Raised when an API call hits a token cap, timeout, or content block.

    attribute() catches this and splits the chunk in half instead of retrying
    the identical prompt.
    """

    def __init__(
        self,
        reason: str,
        partial_text: str = "",
        tokens: int = 0,
        elapsed: float = 0.0,
    ):
        super().__init__(f"generation aborted ({reason}) after {tokens} tokens / {elapsed:.1f}s")
        self.reason = reason
        self.partial_text = partial_text
        self.tokens = tokens
        self.elapsed = elapsed


class ProviderConfigError(RuntimeError):
    """Raised when Gemini API credentials are missing, placeholder, or rejected."""


class APIRequestError(RuntimeError):
    """Raised on non-retryable HTTP error responses from the Gemini API."""

    def __init__(self, message: str, status_code: int | None = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def _parse_retry_delay(response: httpx.Response, default_delay: float) -> float:
    """Extract wait duration from Retry-After header or Gemini error JSON/text."""
    retry_after = response.headers.get("Retry-After", "").strip()
    if retry_after:
        try:
            return max(0.0, min(float(retry_after), 60.0))
        except ValueError:
            pass
    match = _RETRY_IN_RE.search(response.text)
    if match:
        try:
            return max(0.0, min(float(match.group(1)) + 0.5, 60.0))
        except ValueError:
            pass
    return min(default_delay, 60.0)


class BaseAPIProvider:
    """Common HTTP client pooling and resilient retry logic for Gemini REST calls."""

    _RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str,
        base_url: str,
        http_client: httpx.Client | None = None,
    ):
        self.provider_name = config.API_PROVIDER
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._http_client = http_client
        self._owns_client = http_client is None
        self._validated = False
        self._last_request_ts = 0.0
        self.on_progress = None

    def _client(self) -> httpx.Client:
        if self._http_client is None:
            timeout = config.REQUEST_TIMEOUT_SECONDS
            self._http_client = httpx.Client(
                timeout=httpx.Timeout(timeout if timeout is not None else 90.0)
            )
        return self._http_client

    def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    def validate_credentials(self) -> None:
        """Fail fast with an actionable message if GEMINI_API_KEY is missing/placeholder."""
        if config.is_placeholder_key(self.api_key):
            raise ProviderConfigError(
                f"Missing Google Gemini API key. Set {config.ENV_API_KEY} in your .env file "
                f"or environment, or pass api_key=... (see .env.example)."
            )

    def warm_up(self) -> None:
        """Validate credentials once per session without wasting a paid API call."""
        if self._validated:
            return
        self.validate_credentials()
        self._validated = True

    def _pace_request(self) -> None:
        interval = max(0.0, config.API_MIN_REQUEST_INTERVAL)
        if interval > 0 and self._last_request_ts > 0:
            wait = interval - (time.monotonic() - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)

    def _post_json(self, url: str, headers: dict, payload: dict) -> tuple[dict, float]:
        """POST JSON with rate-limit-aware retries for 429/5xx and transport errors."""
        self.validate_credentials()
        client = self._client()
        max_retries = max(0, config.API_MAX_RETRIES)
        backoff = max(0.0, config.API_RETRY_BACKOFF_SECONDS)
        timeout = config.REQUEST_TIMEOUT_SECONDS
        start = time.time()

        for attempt in range(max_retries + 1):
            self._pace_request()
            self._last_request_ts = time.monotonic()
            try:
                response = client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
            except httpx.TimeoutException as exc:
                raise GenerationAborted(
                    "timeout",
                    partial_text="",
                    tokens=0,
                    elapsed=time.time() - start,
                ) from exc
            except httpx.TransportError as exc:
                if attempt < max_retries:
                    delay = backoff * (2 ** attempt)
                    time.sleep(delay)
                    continue
                raise APIRequestError(f"Google Gemini network error: {exc}") from exc

            if response.status_code in (401, 403):
                raise ProviderConfigError(
                    f"Authentication failed for Google Gemini (HTTP {response.status_code}). "
                    f"Check {config.ENV_API_KEY}."
                )

            if response.status_code in self._RETRYABLE_STATUS and attempt < max_retries:
                exp_delay = backoff * (2 ** attempt) + (random.uniform(0.0, 0.4) if backoff > 0 else 0.0)
                delay = _parse_retry_delay(response, exp_delay)
                time.sleep(delay)
                continue

            if response.status_code >= 400:
                snippet = response.text[:400]
                raise APIRequestError(
                    f"Google Gemini API error (HTTP {response.status_code}): {snippet}",
                    status_code=response.status_code,
                    body=response.text,
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise APIRequestError(
                    f"Google Gemini returned invalid JSON: {response.text[:300]}",
                    status_code=response.status_code,
                    body=response.text,
                ) from exc

            return data, time.time() - start

        raise APIRequestError("Google Gemini request failed after retries")
