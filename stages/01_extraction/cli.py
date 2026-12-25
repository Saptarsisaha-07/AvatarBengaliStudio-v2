#!/usr/bin/env python3
"""
cli.py
------
Command-line entry point for the Bengali PDF & Text Extractor (Layer 1).

Usage:
    python cli.py input.pdf
    python cli.py input.pdf -o output.txt
    python cli.py input.pdf -o output.txt --force-ocr
    python cli.py input.pdf -o output.txt --model gemini-3.5-flash-lite
    python cli.py --txt story.txt -o output.txt
    python cli.py --text "বাইরে তখন প্রচণ্ড বৃষ্টি পড়ছিল।" -o output.txt

Run `python cli.py --help` for all options.
"""

import argparse
import os
import sys

from extractor.config import DEFAULT_GEMINI_MODEL
from extractor.pipeline import (
    extract_pdf,
    from_pasted_text,
    load_text_file,
)
from extractor.text.validator import (
    DEFAULT_BENGALI_RATIO_THRESHOLD,
    DEFAULT_DICT_HIT_THRESHOLD,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract Bengali text from PDFs (PyMuPDF for digital Unicode PDFs; "
                    "Gemini Flash / Vision for scanned or broken-font pages), .txt files, "
                    "or pasted text."
    )
    parser.add_argument("pdf_path", nargs="?", default=None, help="Path to the input PDF or .txt file.")
    parser.add_argument("--txt", default=None, help="Path to an input text (.txt) file.")
    parser.add_argument("--text", default=None, help="Pasted text string to process directly.")
    parser.add_argument(
        "-o", "--output",
        help="Path to write the extracted text to. If omitted, prints to stdout.",
        default=None,
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini Vision model for scanned/broken-font pages. Default: {DEFAULT_GEMINI_MODEL}.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Gemini API key override (otherwise read from .env / GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--ratio-threshold",
        type=float,
        default=DEFAULT_BENGALI_RATIO_THRESHOLD,
        help=f"Minimum Bengali-Unicode character fraction to trust direct PyMuPDF text. "
             f"Default: {DEFAULT_BENGALI_RATIO_THRESHOLD}.",
    )
    parser.add_argument(
        "--dict-threshold",
        type=float,
        default=DEFAULT_DICT_HIT_THRESHOLD,
        help=f"Minimum common-Bengali-word hit fraction to trust direct PyMuPDF text. "
             f"Default: {DEFAULT_DICT_HIT_THRESHOLD}.",
    )
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="Skip PyMuPDF direct text extraction and run Gemini Vision on every page.",
    )
    parser.add_argument(
        "--correction-log",
        action="store_true",
        help="Optional audit file: write <output>.corrections.txt listing text-layer punctuation alignments.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-page progress and method (direct/ocr) to stderr.",
    )
    parser.add_argument(
        "--no-auto-correct",
        action="store_false",
        dest="auto_correct",
        default=True,
        help="Disable optional punctuation alignment against a damaged PDF text layer.",
    )
    parser.add_argument(
        "--no-strip-header-footer",
        action="store_false",
        dest="strip_header_footer",
        default=True,
        help="Disable running-header/footer detection and title/author intro generation.",
    )
    return parser


def _use_utf8_console():
    """Avoid Windows code-page crashes when printing Bengali text."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def main():
    _use_utf8_console()
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.text is None and args.txt is None and args.pdf_path is None:
        parser.error("Must provide an input PDF path, --txt <file>, or --text <string>.")

    try:
        if args.text is not None:
            result = from_pasted_text(args.text)
        elif args.txt is not None:
            result = load_text_file(args.txt)
        elif args.pdf_path.lower().endswith(".txt"):
            result = load_text_file(args.pdf_path)
        else:
            if not os.path.isfile(args.pdf_path):
                raise FileNotFoundError(f"File not found: {args.pdf_path}")

            def progress_callback(current, total, method):
                if args.verbose:
                    print(f"[{current}/{total}] page processed via '{method}'", file=sys.stderr)

            result = extract_pdf(
                args.pdf_path,
                model=args.model,
                ratio_threshold=args.ratio_threshold,
                dict_threshold=args.dict_threshold,
                force_ocr=args.force_ocr,
                auto_correct=args.auto_correct,
                strip_header_footer=args.strip_header_footer,
                api_key=args.api_key,
                progress_callback=progress_callback if args.verbose else None,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.verbose:
        print(result.summary, file=sys.stderr)
        counts = result.correction_counts()
        if counts:
            breakdown = ", ".join(f"{kind}: {n}" for kind, n in sorted(counts.items()))
            print(f"Fixes applied -- {breakdown}", file=sys.stderr)
        if result.intro:
            print(f"Detected title/author intro: {result.intro!r}", file=sys.stderr)

    corrections = result.correction_log() if args.correction_log else ""

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(result.full_text)
        print(f"Extracted text written to: {args.output}")

        if corrections:
            corrections_path = os.path.splitext(args.output)[0] + ".corrections.txt"
            with open(corrections_path, "w", encoding="utf-8") as f:
                f.write(corrections)
            print(f"Correction log written to: {corrections_path}")
    else:
        print(result.full_text)
        if corrections:
            print("\n" + "=" * 70, file=sys.stderr)
            print(corrections, file=sys.stderr)


if __name__ == "__main__":
    main()
