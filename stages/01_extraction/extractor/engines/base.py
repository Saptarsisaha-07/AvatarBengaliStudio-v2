"""
base.py
-------
Shared types, exceptions, and pooled HTTP / retry helpers for Gemini Vision.
"""

import base64
import re
import threading
import time
from dataclasses import dataclass
from typing import Optional

import requests

from .. import config


class EngineError(RuntimeError):
    """Base error for Vision OCR engine."""


class EngineConfigError(EngineError):
    """Raised when the required API key is missing or still a placeholder."""


class EngineAPIError(EngineError):
    """Raised when an upstream API call fails or returns invalid data."""


@dataclass
class OCRPageOutput:
    """Normalized response returned per page."""

    text: str
    engine: str
    model: str = ""


_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*$", re.DOTALL)
_RETRY_IN_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)s")
_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    """Return a thread-local `requests.Session` for HTTP keep-alive connection reuse."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


def strip_markdown_fences(text: str) -> str:
    """Remove a wrapping markdown code block if an LLM adds one around OCR output."""
    if not text:
        return ""
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def encode_base64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def require_engine_setting(env_var: str, label: str, override: Optional[str] = None) -> str:
    try:
        return config.require_setting(env_var, label, override=override)
    except ValueError as exc:
        raise EngineConfigError(str(exc)) from exc


def _parse_retry_wait(response: requests.Response, attempt: int) -> Optional[float]:
    """
    Determine how many seconds to sleep before retrying a 429/5xx response.
    Returns None when the error indicates an unrecoverable daily/zero quota.
    """
    detail = _extract_error_detail(response, max_len=1200)
    lower = detail.lower()
    if response.status_code == 429 and ("limit: 0" in lower or "perday" in lower or "per_day" in lower):
        return None

    headers = getattr(response, "headers", None) or {}
    retry_after = headers.get("Retry-After") if hasattr(headers, "get") else None
    if retry_after:
        try:
            wait = float(retry_after)
            if 0 < wait <= 65.0:
                return wait + 0.5
            if wait > 65.0:
                return None
        except ValueError:
            pass

    try:
        data = response.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            for item in err.get("details") or []:
                if isinstance(item, dict) and item.get("retryDelay"):
                    m = _RETRY_DELAY_RE.search(str(item["retryDelay"]))
                    if m:
                        wait = float(m.group(1))
                        return min(65.0, wait + 1.0) if wait <= 65.0 else None
    except ValueError:
        pass

    m = _RETRY_IN_RE.search(detail)
    if m:
        wait = float(m.group(1))
        return min(65.0, wait + 1.0) if wait <= 65.0 else None

    return float(min(15, 2 ** (attempt + 1)))


def post_json(
    url: str,
    payload: dict,
    headers: Optional[dict] = None,
    params: Optional[dict] = None,
    timeout: int = 180,
    engine_name: str = "Gemini Vision",
    max_retries: int = 5,
) -> dict:
    """
    Send a JSON POST request using connection pooling and return parsed JSON,
    retrying on transient 429 rate-limit / 5xx responses while respecting
    server-provided retry delays.
    """
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)

    session = _get_session()
    last_response = None

    for attempt in range(max_retries + 1):
        try:
            response = session.post(
                url,
                json=payload,
                headers=req_headers,
                params=params,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise EngineAPIError(f"{engine_name} request failed: {exc}") from exc

        last_response = response
        if response.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
            wait = _parse_retry_wait(response, attempt)
            if wait is None:
                break
            time.sleep(wait)
            continue
        break

    if last_response is None:  # pragma: no cover
        raise EngineAPIError(f"{engine_name} did not return a response.")

    if last_response.status_code >= 400:
        detail = _extract_error_detail(last_response)
        raise EngineAPIError(
            f"{engine_name} returned HTTP {last_response.status_code}: {detail}"
        )

    try:
        return last_response.json()
    except ValueError as exc:
        raise EngineAPIError(f"{engine_name} returned invalid JSON: {exc}") from exc


def _extract_error_detail(response: requests.Response, max_len: int = 300) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err.get("status") or err)[:max_len]
            if err:
                return str(err)[:max_len]
            if "message" in data:
                return str(data["message"])[:max_len]
            if "detail" in data:
                return str(data["detail"])[:max_len]
    except ValueError:
        pass
    return (response.text or "Unknown error").strip()[:max_len]
