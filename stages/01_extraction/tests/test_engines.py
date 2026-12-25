"""Unit tests for Gemini Flash / Vision engine, batching, bisection, and retries."""

import base64
import os
import unittest
from unittest.mock import MagicMock, patch

import fitz

from extractor import config
from extractor.engines import (
    DEFAULT_ENGINE,
    ENGINE_CHOICES,
    EngineAPIError,
    EngineConfigError,
    choose_batch_plan,
    gemini_vision,
    validate_engine,
)


def _mock_response(status_code=200, json_data=None, text="", headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.headers = headers or {}
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


class TestEngineRegistry(unittest.TestCase):
    def test_gemini_only_registered(self):
        self.assertEqual(DEFAULT_ENGINE, "gemini")
        self.assertEqual(ENGINE_CHOICES, ("gemini",))
        self.assertEqual(validate_engine("gemini"), "gemini")

    def test_removed_engines_rejected(self):
        for old in ("tesseract", "easyocr", "mistral", "google_vision", "document_ai"):
            with self.assertRaises(ValueError):
                validate_engine(old)

    def test_choose_batch_plan_scales_to_200_pages_within_free_rpm(self):
        self.assertEqual(choose_batch_plan(3), (3, 1))
        self.assertEqual(choose_batch_plan(38), (8, 5))   # 5 requests in 1 wave
        b200, w200 = choose_batch_plan(200)
        self.assertEqual((b200, w200), (15, 5))
        self.assertLessEqual((200 + b200 - 1) // b200, 14)


class TestGeminiVision(unittest.TestCase):
    def test_missing_key_raises_config_error(self):
        with patch.object(config, "load_env", return_value=None):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "YOUR_GEMINI_API_KEY_HERE"}, clear=True):
                with self.assertRaises(EngineConfigError):
                    gemini_vision.ocr_pdf_page(b"%PDF-1.4 fake")

    def test_ocr_pdf_page_sends_pdf_directly_and_strips_fences(self):
        fake_resp = _mock_response(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "```text\nবাইরে তখন বৃষ্টি পড়ছিল।\n```"}]
                        }
                    }
                ]
            },
        )
        with patch.object(config, "load_env", return_value=None):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "real-gemini-key"}, clear=True):
                with patch("extractor.engines.base.requests.Session.post", return_value=fake_resp) as post_mock:
                    out = gemini_vision.ocr_pdf_page(b"%PDF-page-bytes")

        self.assertEqual(out.engine, "gemini")
        self.assertEqual(out.text, "বাইরে তখন বৃষ্টি পড়ছিল।")
        call_kwargs = post_mock.call_args.kwargs
        self.assertEqual(call_kwargs["headers"]["x-goog-api-key"], "real-gemini-key")
        inline = call_kwargs["json"]["contents"][0]["parts"][0]["inline_data"]
        self.assertEqual(inline["mime_type"], "application/pdf")
        self.assertEqual(base64.b64decode(inline["data"]), b"%PDF-page-bytes")

    def test_ocr_pdf_batch_parses_structured_json_pages(self):
        fake_resp = _mock_response(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '{"pages": ["প্রথম পাতা", "দ্বিতীয় পাতা"]}'}]
                        }
                    }
                ]
            },
        )
        with patch("extractor.engines.base.requests.Session.post", return_value=fake_resp):
            outs = gemini_vision.ocr_pdf_batch(b"%PDF-1.4", page_count=2, api_key="real-key")

        self.assertEqual([o.text for o in outs], ["প্রথম পাতা", "দ্বিতীয় পাতা"])

    def test_ocr_pdf_batch_bisects_on_length_mismatch(self):
        doc = fitz.open()
        for i in range(4):
            p = doc.new_page(width=300, height=200)
            p.insert_text((20, 40), f"Page {i + 1}")
        pdf_bytes = doc.tobytes()
        doc.close()

        # First call returns wrong length (1 instead of 4); bisection splits into 2 + 2.
        r_bad = _mock_response(
            200,
            {"candidates": [{"content": {"parts": [{"text": '{"pages": ["merged"]}'}]}}]},
        )
        r_left = _mock_response(
            200,
            {"candidates": [{"content": {"parts": [{"text": '{"pages": ["পাতা ১", "পাতা ২"]}'}]}}]},
        )
        r_right = _mock_response(
            200,
            {"candidates": [{"content": {"parts": [{"text": '{"pages": ["পাতা ৩", "পাতা ৪"]}'}]}}]},
        )
        with patch("extractor.engines.base.requests.Session.post", side_effect=[r_bad, r_left, r_right]):
            outs = gemini_vision.ocr_pdf_batch(pdf_bytes, page_count=4, api_key="real-key")

        self.assertEqual([o.text for o in outs], ["পাতা ১", "পাতা ২", "পাতা ৩", "পাতা ৪"])

    def test_429_respects_retry_delay_and_succeeds(self):
        rate_resp = _mock_response(
            429,
            {
                "error": {
                    "message": "Quota exceeded. Please retry in 1.5s.",
                    "details": [{"retryDelay": "1.5s"}],
                }
            },
        )
        ok_resp = _mock_response(
            200,
            {"candidates": [{"content": {"parts": [{"text": "সফল"}]}}]},
        )
        with patch("extractor.engines.base.requests.Session.post", side_effect=[rate_resp, ok_resp]):
            with patch("extractor.engines.base.time.sleep") as sleep_mock:
                out = gemini_vision.ocr_pdf_page(b"%PDF-1.4", api_key="real-key")

        self.assertEqual(out.text, "সফল")
        sleep_mock.assert_called_once()
        self.assertAlmostEqual(sleep_mock.call_args.args[0], 2.5)

    def test_429_daily_zero_quota_fails_fast_without_sleeping(self):
        zero_resp = _mock_response(
            429,
            {"error": {"message": "Quota exceeded for PerDay, limit: 0."}},
        )
        with patch("extractor.engines.base.requests.Session.post", return_value=zero_resp):
            with patch("extractor.engines.base.time.sleep") as sleep_mock:
                with self.assertRaises(EngineAPIError) as ctx:
                    gemini_vision.ocr_pdf_page(b"%PDF-1.4", api_key="real-key")
        sleep_mock.assert_not_called()
        self.assertIn("429", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
