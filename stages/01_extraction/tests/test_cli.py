"""CLI parser tests."""

import unittest

import cli


class TestCLI(unittest.TestCase):
    def test_model_and_force_ocr_flags(self):
        parser = cli.build_arg_parser()
        args_default = parser.parse_args(["doc.pdf"])
        self.assertIsNone(args_default.model)
        self.assertFalse(args_default.force_ocr)

        parsed = parser.parse_args(
            ["doc.pdf", "--model", "gemini-3.5-flash-lite", "--force-ocr", "--api-key", "k123"]
        )
        self.assertEqual(parsed.model, "gemini-3.5-flash-lite")
        self.assertTrue(parsed.force_ocr)
        self.assertEqual(parsed.api_key, "k123")

    def test_legacy_engine_flag_is_removed(self):
        parser = cli.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["doc.pdf", "--engine", "tesseract"])


if __name__ == "__main__":
    unittest.main()
