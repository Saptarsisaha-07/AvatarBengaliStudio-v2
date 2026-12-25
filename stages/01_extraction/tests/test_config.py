"""Unit tests for config.py placeholder detection and Gemini readiness status."""

import os
import unittest
from unittest.mock import patch

from extractor import config


class TestConfigPlaceholders(unittest.TestCase):
    def test_is_placeholder_detects_empty_and_templates(self):
        for val in (
            None,
            "",
            "   ",
            "YOUR_GEMINI_API_KEY_HERE",
            "CUSTOM_TOKEN_HERE",
            "<API_KEY>",
            "changeme",
            "replace_me",
        ):
            self.assertTrue(config.is_placeholder(val), f"Expected placeholder: {val!r}")

    def test_is_placeholder_accepts_real_looking_keys(self):
        for val in ("AIzaSyDummyRealKey123", "AQ.TestKeyFormat12345"):
            self.assertFalse(config.is_placeholder(val), f"Expected non-placeholder: {val!r}")

    def test_require_setting_raises_for_placeholder(self):
        with patch.object(config, "load_env", return_value=None):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "YOUR_GEMINI_API_KEY_HERE"}, clear=True):
                with self.assertRaises(ValueError) as ctx:
                    config.require_setting("GEMINI_API_KEY", "Gemini API key")
                self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_require_setting_prefers_override_over_env(self):
        with patch.object(config, "load_env", return_value=None):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "YOUR_GEMINI_API_KEY_HERE"}, clear=True):
                val = config.require_setting(
                    "GEMINI_API_KEY", "Gemini API key", override="AIzaRealOverride"
                )
                self.assertEqual(val, "AIzaRealOverride")

    def test_get_engine_config_status_reflects_env(self):
        with patch.object(config, "load_env", return_value=None):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "AQ.RealKey"}, clear=True):
                status = config.get_engine_config_status()
                self.assertTrue(status["gemini"]["configured"])
                self.assertEqual(status["gemini"]["model"], config.DEFAULT_GEMINI_MODEL)

            with patch.dict(os.environ, {"GEMINI_API_KEY": "YOUR_GEMINI_API_KEY_HERE"}, clear=True):
                status = config.get_engine_config_status()
                self.assertFalse(status["gemini"]["configured"])


if __name__ == "__main__":
    unittest.main()
