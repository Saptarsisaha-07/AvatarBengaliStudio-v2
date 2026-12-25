"""End-to-end pipeline tests: PyMuPDF direct path and dynamic batched Gemini Vision fallback."""

import os
import tempfile
import time
import unittest
from unittest.mock import patch

import fitz  # PyMuPDF

from extractor.engines import OCRPageOutput
from extractor.pipeline import extract_pdf


def _create_blank_pdf(path: str, num_pages: int = 1) -> None:
    doc = fitz.open()
    for _ in range(num_pages):
        doc.new_page(width=400, height=600)
    doc.save(path)
    doc.close()


class TestPipelineRouting(unittest.TestCase):
    def test_digital_unicode_pdf_uses_pymupdf_without_cloud_calls(self):
        bengali_page = (
            "আমি তখন সকালবেলা নদীর ধারে বসে ছিলাম। আকাশে মেঘ জমেছিল এবং "
            "বাতাস বইছিল ধীরে ধীরে। মানুষজন বাড়ির দিকে ফিরে যাচ্ছিল।"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "digital.pdf")
            _create_blank_pdf(pdf_path, num_pages=1)

            with patch(
                "extractor.pdf.direct_extract.extract_direct_text_per_page",
                return_value=[bengali_page],
            ):
                with patch("extractor.engines.ocr_pdf_page") as cloud_mock:
                    with patch("extractor.engines.ocr_pdf_batch") as batch_mock:
                        res = extract_pdf(pdf_path)

            cloud_mock.assert_not_called()
            batch_mock.assert_not_called()
            self.assertEqual(len(res.pages), 1)
            self.assertEqual(res.pages[0].method, "direct")
            self.assertIsNone(res.pages[0].ocr_engine_used)
            self.assertIn("নদীর ধারে", res.full_text)

    def test_scanned_pdf_routes_to_gemini_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "scanned.pdf")
            _create_blank_pdf(pdf_path, num_pages=2)

            def fake_batch(engine, pdf_bytes, page_count, api_key=None, model=None):
                self.assertEqual(engine, "gemini")
                self.assertEqual(page_count, 2)
                self.assertTrue(pdf_bytes.startswith(b"%PDF"))
                return [
                    OCRPageOutput(text="তখন বাইরে প্রচণ্ড বৃষ্টি পড়ছিল।", engine="gemini"),
                    OCRPageOutput(text="আকাশে কালো মেঘ জমেছিল।", engine="gemini"),
                ]

            with patch("extractor.engines.ocr_pdf_batch", side_effect=fake_batch):
                res = extract_pdf(pdf_path)

            self.assertEqual(len(res.pages), 2)
            self.assertTrue(all(p.method == "ocr" for p in res.pages))
            self.assertTrue(all(p.ocr_engine_used == "gemini" for p in res.pages))
            self.assertIn("বৃষ্টি পড়ছিল।", res.full_text)

    def test_force_ocr_overrides_usable_direct_text(self):
        bengali_page = (
            "আমি তখন সকালবেলা নদীর ধারে বসে ছিলাম। আকাশে মেঘ জমেছিল এবং "
            "বাতাস বইছিল ধীরে ধীরে। মানুষজন বাড়ির দিকে ফিরে যাচ্ছিল।"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "digital.pdf")
            _create_blank_pdf(pdf_path, num_pages=1)

            with patch(
                "extractor.pdf.direct_extract.extract_direct_text_per_page",
                return_value=[bengali_page],
            ):
                with patch(
                    "extractor.engines.ocr_pdf_page",
                    return_value=OCRPageOutput(text="ফোর্সড ওসিআর ফলাফল।", engine="gemini"),
                ) as cloud_mock:
                    res = extract_pdf(pdf_path, model="gemini-3.8-flash", force_ocr=True)

            cloud_mock.assert_called_once()
            self.assertEqual(cloud_mock.call_args.kwargs["model"], "gemini-3.8-flash")
            self.assertEqual(res.pages[0].method, "ocr")
            self.assertEqual(res.pages[0].ocr_engine_used, "gemini")
            self.assertEqual(res.full_text, "ফোর্সড ওসিআর ফলাফল।")

    def test_parallel_batch_ocr_preserves_page_order_for_long_pdf(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "long38.pdf")
            doc = fitz.open()
            for i in range(38):
                p = doc.new_page(width=400, height=600)
                p.insert_text((40, 40), f"TAG{i}")
            doc.save(pdf_path)
            doc.close()

            batch_calls = []

            def fake_batch(engine, pdf_bytes, page_count, api_key=None, model=None):
                with fitz.open(stream=pdf_bytes, filetype="pdf") as sub:
                    markers = [pg.get_text().strip() for pg in sub]
                batch_calls.append(len(markers))
                if markers[0] == "TAG0":
                    time.sleep(0.05)
                return [
                    OCRPageOutput(text=f"পৃষ্ঠা {m}", engine=engine)
                    for m in markers
                ]

            with patch("extractor.engines.ocr_pdf_batch", side_effect=fake_batch):
                res = extract_pdf(pdf_path, force_ocr=True, strip_header_footer=False)

            self.assertEqual(sorted(batch_calls), [6, 8, 8, 8, 8])
            self.assertEqual([p.text for p in res.pages], [f"পৃষ্ঠা TAG{i}" for i in range(38)])


if __name__ == "__main__":
    unittest.main()
