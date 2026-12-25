"""
config.py
---------
Centralized configuration and API key placeholder handling for Layer 1.

Reads environment variables and (if present) the project-root `.env` file via
`python-dotenv`. Placeholder values such as `YOUR_GEMINI_API_KEY_HERE` are
detected and treated as unconfigured so callers receive an actionable error
message instead of sending invalid placeholder tokens over the network.
"""

import os
from pathlib import Path
from typing import Dict, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_PLACEHOLDER_EXACT = frozenset({
    "",
    "none",
    "null",
    "changeme",
    "replace_me",
    "your-api-key",
    "your_api_key",
    "xxx",
    "...",
})


def load_env(env_path: Optional[Path] = None, override: bool = False) -> None:
    """Load `.env` into `os.environ` if `python-dotenv` is available and file exists."""
    if load_dotenv is None:
        return
    if env_path is not None:
        if Path(env_path).is_file():
            load_dotenv(dotenv_path=env_path, override=override)
        return
    for candidate in (DEFAULT_ENV_PATH, REPO_ROOT / ".env"):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=override)


def is_placeholder(value: Optional[str]) -> bool:
    """
    Return True when `value` is empty or still looks like an unfilled template
    placeholder (e.g. `YOUR_GEMINI_API_KEY_HERE`, `<API_KEY>`, `changeme`).
    """
    if value is None:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    if cleaned.lower() in _PLACEHOLDER_EXACT:
        return True
    if cleaned.startswith("YOUR_") or cleaned.endswith("_HERE"):
        return True
    if cleaned.startswith("<") and cleaned.endswith(">"):
        return True
    return False


def get_setting(env_var: str, default: str = "", override: Optional[str] = None) -> str:
    """
    Resolve a configuration value in priority order:
      1. Explicit `override` (if non-empty and not a placeholder)
      2. Environment variable `env_var` (after ensuring `.env` is loaded)
      3. `default`
    """
    load_env()
    if override is not None and not is_placeholder(override):
        return override.strip()
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val
    return default


def is_configured(env_var: str, override: Optional[str] = None) -> bool:
    """Return True if `env_var` (or `override`) holds a real, non-placeholder value."""
    return not is_placeholder(get_setting(env_var, override=override))


def require_setting(env_var: str, label: str, override: Optional[str] = None) -> str:
    """
    Return a configured non-placeholder value for `env_var`, or raise
    `ValueError` with instructions pointing to `.env` / environment variables.
    """
    val = get_setting(env_var, override=override)
    if is_placeholder(val):
        raise ValueError(
            f"{label} is not configured. Set {env_var} in your .env file "
            f"(see .env.example) or pass an API key in the UI/CLI."
        )
    return val


def get_engine_config_status() -> Dict[str, dict]:
    """Inspect configuration readiness for Gemini Vision without exposing secrets."""
    load_env()
    return {
        "gemini": {
            "configured": is_configured("GEMINI_API_KEY"),
            "env_vars": ["GEMINI_API_KEY", "GEMINI_MODEL"],
            "model": get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        }
    }
