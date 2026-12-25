import os
import sys
import tempfile
import unittest
from io import StringIO
from unittest.mock import patch

from extractor.pipeline import (
    load_text_file,
    from_pasted_text,
    load_input,
    ExtractionResult,
    PageResult,
)
import cli


class TestTextInput(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp_dir.name

    def tearDown(self):
        self._tmp_dir.cleanup()

    def _write_temp_file(self, filename: str, content: bytes) -> str:
        path = os.path.join(self.tmp_dir, filename)
        with open(path, "wb") as f:
            f.write(content)
        return path

    def test_load_text_file_utf8(self):
        sample = "একদিন সকালে রামবাবু বাজারে গেলেন। সেখানে তিনি মাছ কিনলেন।"
        path = self._write_temp_file("test_utf8.txt", sample.encode("utf-8"))
        res = load_text_file(path)

        self.assertIsInstance(res, ExtractionResult)
        self.assertEqual(len(res.pages), 1)
        self.assertEqual(res.pages[0].method, "direct")
        self.assertEqual(res.full_text, sample)
        self.assertGreater(res.pages[0].bengali_ratio, 0.8)

    def test_load_text_file_utf8_bom(self):
        sample = "শ্রীযুক্ত নরেন সেন বললেন, 'আমরা প্রস্তুত।'"
        raw_bytes = b"\xef\xbb\xbf" + sample.encode("utf-8")
        path = self._write_temp_file("test_bom.txt", raw_bytes)
        res = load_text_file(path)

        self.assertIsInstance(res, ExtractionResult)
        self.assertEqual(res.full_text, sample)
        self.assertNotIn("\ufeff", res.full_text)

    def test_load_text_file_empty_file(self):
        path = self._write_temp_file("empty.txt", b"")
        with self.assertRaises(ValueError) as ctx:
            load_text_file(path)
        self.assertIn("empty", str(ctx.exception).lower())

    def test_load_text_file_whitespace_only(self):
        path = self._write_temp_file("whitespace.txt", b"   \n\t  \r\n  \t  ")
        with self.assertRaises(ValueError) as ctx:
            load_text_file(path)
        self.assertIn("whitespace", str(ctx.exception).lower())

    def test_from_pasted_text_empty_and_whitespace_only(self):
        with self.assertRaises(ValueError):
            from_pasted_text("")
        with self.assertRaises(ValueError):
            from_pasted_text("   \n\t  \r\n  ")

    def test_bengali_text_round_trip(self):
        text = (
            "রণরঙ্গিণী এক অদ্ভুত গল্প।\n\n"
            "বিভূতিভূষণ মুখোপাধ্যায় লিখেছিলেন:\n"
            "— তুমি কোথায় যাচ্ছ?\n"
            "— আমি কাশী যাচ্ছি। সেখানে গিয়ে কিছুদিন থাকব।"
        )
        # Pasted text round-trip
        res_pasted = from_pasted_text(text)
        self.assertEqual(res_pasted.full_text, text)

        # File round-trip
        path = self._write_temp_file("story.txt", text.encode("utf-8"))
        res_file = load_text_file(path)
        self.assertEqual(res_file.full_text, text)

        # load_input round-trip
        res_input = load_input(path)
        self.assertEqual(res_input.full_text, text)

    def test_very_long_text(self):
        # Generate 1,000 paragraphs of Bengali prose (~150,000 characters)
        base_paragraph = (
            "মেঘের কোলে রোদ হেসেছে বাদল গেছে টুটি।\n"
            "আজ আমাদের ছুটি ও ভাই আজ আমাদের ছুটি।\n"
            "কী করি আজ ভেবে না পাই, পথ হারিয়ে কোন্ বনে যাই,\n"
            "কোন্ মাঠে যে ছুটে বেড়াই সকল ছেলে জুটি।"
        )
        long_text = "\n\n".join(f"[{i}] {base_paragraph}" for i in range(1000))
        self.assertGreater(len(long_text), 100000)

        path = self._write_temp_file("long_story.txt", long_text.encode("utf-8"))
        res = load_text_file(path)

        self.assertEqual(len(res.full_text), len(long_text))
        self.assertEqual(res.full_text[:500], long_text[:500])
        self.assertEqual(res.full_text[-500:], long_text[-500:])

    def test_load_input_routing(self):
        text = "পাহাড়ের ধারে ছোট একটি নদী বয়ে চলেছে।"
        # 1. Pasted text with newlines
        res1 = load_input(text + "\nসেখানে পাখি গান গায়।")
        self.assertIsInstance(res1, ExtractionResult)

        # 2. Text file
        txt_path = self._write_temp_file("input.txt", text.encode("utf-8"))
        res2 = load_input(txt_path)
        self.assertEqual(res2.full_text, text)

        # 3. Direct single-line pasted text
        res3 = load_input(text)
        self.assertEqual(res3.full_text, text)

    def test_cli_mode_txt(self):
        sample = "ছোট নদী চলে বাঁকে বাঁকে।"
        txt_path = self._write_temp_file("cli_sample.txt", sample.encode("utf-8"))
        out_path = os.path.join(self.tmp_dir, "cli_out.txt")

        test_args = ["cli.py", "--txt", txt_path, "-o", out_path]
        with patch.object(sys, "argv", test_args):
            cli.main()

        self.assertTrue(os.path.isfile(out_path))
        with open(out_path, "r", encoding="utf-8") as f:
            out_content = f.read()
        self.assertEqual(out_content, sample)

    def test_cli_mode_text(self):
        sample = "বৈশাখ মাসে তার হাঁটু জল থাকে।"
        out_path = os.path.join(self.tmp_dir, "cli_text_out.txt")

        test_args = ["cli.py", "--text", sample, "-o", out_path]
        with patch.object(sys, "argv", test_args):
            cli.main()

        self.assertTrue(os.path.isfile(out_path))
        with open(out_path, "r", encoding="utf-8") as f:
            out_content = f.read()
        self.assertEqual(out_content, sample)

    # --- UTF-16 (Notepad "Unicode") and garbage-fallback detection ---------

    _STORY = "বাইরে তখন প্রচণ্ড বৃষ্টি পড়ছিল। মিতা বলল, বাবা তুমি যাবে না?"

    def test_utf16_le_with_bom(self):
        path = self._write_temp_file("u16.txt", self._STORY.encode("utf-16"))  # BOM + LE
        res = load_text_file(path)
        self.assertEqual(res.full_text, self._STORY)
        self.assertGreater(res.pages[0].bengali_ratio, 0.8)

    def test_utf16_be_with_bom(self):
        path = self._write_temp_file("u16be.txt", b"\xfe\xff" + self._STORY.encode("utf-16-be"))
        self.assertEqual(load_text_file(path).full_text, self._STORY)

    def test_utf16_le_without_bom(self):
        path = self._write_temp_file("u16nobom.txt", self._STORY.encode("utf-16-le"))
        self.assertEqual(load_text_file(path).full_text, self._STORY)

    def test_garbage_fallback_fails_loudly(self):
        # Bytes that are not UTF-8/UTF-16 and contain no Bengali once decoded.
        path = self._write_temp_file("bad.txt", bytes(range(0x80, 0xFF)) * 4)
        with self.assertRaises(ValueError) as ctx:
            load_text_file(path)
        self.assertIn("UTF-8", str(ctx.exception))

    def test_ascii_english_still_loads(self):
        path = self._write_temp_file("en.txt", b"Hello world.")
        self.assertEqual(load_text_file(path).full_text, "Hello world.")


if __name__ == "__main__":
    unittest.main()
