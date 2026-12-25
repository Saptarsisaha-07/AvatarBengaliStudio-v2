"""
Layer 2 configuration (Google Gemini API).

Loads `.env` (if present) from the workspace root without overriding explicit
environment variables, then exposes Gemini API settings and pipeline constants.
"""

import os
from pathlib import Path


def _load_env_file() -> None:
    """Load `.env` from the stage or repository root if present."""
    stage_root = Path(__file__).resolve().parent.parent
    repo_root = stage_root.parent.parent
    for env_path in (stage_root / ".env", repo_root / ".env"):
        if not env_path.is_file():
            continue
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path, override=False)
        except ImportError:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value


_load_env_file()


def _int_or_none(name: str, default: str):
    """Env var -> int, or None when set to an empty string."""
    raw = os.environ.get(name, default)
    return int(raw) if str(raw).strip() != "" else None


API_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
ENV_API_KEY = "GEMINI_API_KEY"

_PLACEHOLDER_PREFIXES = ("your_", "replace_", "<")


def is_placeholder_key(value: str | None) -> bool:
    """True when an API key is empty or clearly an unedited template value."""
    if not value or not value.strip():
        return True
    lowered = value.strip().lower()
    return (
        lowered.startswith(_PLACEHOLDER_PREFIXES)
        or lowered.endswith("_here")
        or lowered in {"changeme", "none", "null", "xxx"}
    )


def resolve_gemini_settings(
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict:
    """Resolve Gemini model, API key, and base URL from args -> env -> defaults."""
    resolved_model = (
        (model_name or "").strip()
        or os.environ.get("LAYER2_MODEL", "").strip()
        or os.environ.get("GEMINI_MODEL", "").strip()
        or DEFAULT_GEMINI_MODEL
    )
    resolved_key = (
        (api_key or "").strip()
        or os.environ.get("LAYER2_API_KEY", "").strip()
        or os.environ.get(ENV_API_KEY, "").strip()
    )
    resolved_base_url = (
        (base_url or "").strip()
        or os.environ.get("LAYER2_BASE_URL", "").strip()
        or os.environ.get("GEMINI_BASE_URL", "").strip()
        or DEFAULT_GEMINI_BASE_URL
    ).rstrip("/")

    return {
        "provider": API_PROVIDER,
        "model_name": resolved_model,
        "api_key": resolved_key,
        "base_url": resolved_base_url,
    }


def has_configured_key() -> bool:
    """True when GEMINI_API_KEY (or LAYER2_API_KEY) is set and non-placeholder."""
    return not is_placeholder_key(resolve_gemini_settings()["api_key"])


# ---------------------------------------------------------------------------
# Active defaults
# ---------------------------------------------------------------------------
MODEL_NAME = (
    os.environ.get("LAYER2_MODEL", "").strip()
    or os.environ.get("GEMINI_MODEL", "").strip()
    or DEFAULT_GEMINI_MODEL
)

# Chunking: short stories use 900-char chunks; long stories (> 20k chars, e.g.
# 200-page A4 books) automatically scale to LONG_DOC_CHUNK_CHARS (~1.2 pages/call)
# to keep API latency, rate-limit pressure, and total runtime low.
MAX_CHUNK_CHARS = int(os.environ.get("LAYER2_MAX_CHUNK_CHARS", "900"))
LONG_DOC_THRESHOLD_CHARS = int(os.environ.get("LAYER2_LONG_DOC_THRESHOLD", "20000"))
LONG_DOC_CHUNK_CHARS = int(os.environ.get("LAYER2_LONG_CHUNK_CHARS", "2800"))

# Low temperature for consistent, repeatable structured JSON.
LLM_TEMPERATURE = float(os.environ.get("LAYER2_TEMPERATURE", "0.1"))
MAX_RETRIES_ON_PARSE_FAILURE = int(os.environ.get("LAYER2_MAX_RETRIES", "1"))

# Output token cap, wall-clock timeout, and resilient rate-limit/retry settings.
MAX_OUTPUT_TOKENS = _int_or_none("LAYER2_MAX_OUTPUT_TOKENS", "8192")
REQUEST_TIMEOUT_SECONDS = _int_or_none("LAYER2_TIMEOUT", "90")
API_MAX_RETRIES = int(os.environ.get("LAYER2_API_MAX_RETRIES", "5"))
API_RETRY_BACKOFF_SECONDS = float(os.environ.get("LAYER2_API_RETRY_BACKOFF", "1.5"))
API_MIN_REQUEST_INTERVAL = float(os.environ.get("LAYER2_API_MIN_INTERVAL", "0.0"))

# Optional fixed seed and Gemini 2.5 thinking budget.
LLM_SEED = _int_or_none("LAYER2_SEED", "")
GEMINI_THINKING_BUDGET = _int_or_none("LAYER2_GEMINI_THINKING_BUDGET", "0")

# Chunk splitting on abort (token_cap / timeout / content block).
MAX_SPLIT_DEPTH = 1
MIN_SPLIT_CHARS = 250

# Cap the character registry summary injected into chunk prompts so a 200-page
# novel with dozens of minor speakers keeps prompts compact.
REGISTRY_PROMPT_MAX_NAMES = int(os.environ.get("LAYER2_REGISTRY_MAX_NAMES", "60"))

# ---------------------------------------------------------------------------
# Character gender pass (see gender.py)
# ---------------------------------------------------------------------------
INFER_GENDERS = os.environ.get("LAYER2_INFER_GENDERS", "1").strip().lower() not in (
    "0", "false", "no", "off"
)
GENDER_MAX_TOKENS = int(os.environ.get("LAYER2_GENDER_MAX_TOKENS", "256"))
GENDER_EVIDENCE_SENTENCES = 2
GENDER_EVIDENCE_CHARS = 110

# Emotion vocabulary -- core Indic Parler-TTS emotions plus expressive cues.
BASE_EMOTION_VOCAB = ["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"]
EMOTION_VOCAB = [
    "neutral",
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
    "sarcasm",
    "tension",
    "whisper",
    "affection",
    "worry",
    "nostalgia",
    "pleading",
]
