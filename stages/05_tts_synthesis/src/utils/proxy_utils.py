"""
Proxy utility: context manager to bypass broken system proxy settings.

Some environments have stale HTTP_PROXY / HTTPS_PROXY environment variables
pointing to a proxy server that is no longer running. Both `requests` (used by
gTTS) and `urllib3` (used by HuggingFace `transformers`) respect these vars and
will attempt -- and fail -- to route through the dead proxy.

Usage:
    from src.utils.proxy_utils import no_proxy_context

    with no_proxy_context():
        # network call here, proxy vars are cleared for this block
        ...
    # proxy vars are restored after the block
"""

import os
from contextlib import contextmanager

# All proxy-related environment variable names (case-insensitive on Windows,
# but we clear both upper and lower variants to be safe everywhere).
_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)


@contextmanager
def no_proxy_context():
    """
    Context manager that temporarily clears proxy-related environment variables.

    This forces `requests`, `urllib3`, and `httpx` to make direct connections
    instead of routing through a (possibly broken) system proxy.

    On exit, all original values are restored exactly as they were.
    """
    # Save current values (None means the var was not set)
    saved = {var: os.environ.get(var) for var in _PROXY_ENV_VARS}

    # Clear all proxy vars to disable proxy detection
    for var in _PROXY_ENV_VARS:
        os.environ.pop(var, None)

    try:
        yield
    finally:
        # Restore original values
        for var, value in saved.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
