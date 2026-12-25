"""
Command-line entry point for Layer 2 (Google Gemini API + offline modes).

    python -m layer2_attribution story.txt -o 02_attribution.json
    python -m layer2_attribution story.txt -o 02_attribution.json --model gemini-3.5-flash-lite
    python -m layer2_attribution book.txt -o 02_attribution.json --checkpoint book.ckpt.jsonl
    python -m layer2_attribution story.txt -o 02_attribution.json --stub
    python -m layer2_attribution story.txt -o 02_attribution.json --replay labelled.json

Output is dataclasses.asdict(AttributionResult) -- the 02_attribution.json contract.
"""

import argparse
import json
import sys
from dataclasses import asdict

from .attribute import attribute
from .llm_client import LLMClient, ProviderConfigError
from .providers.offline import ReplayLLMClient, StubLLMClient, stub_segments


def _load_labelled(path: str) -> tuple[list[dict], dict]:
    """Return `(segments, genders)` from a segment list or 02_attribution.json."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    genders = {}
    if isinstance(data, dict) and "segments" in data:
        genders = data.get("character_genders") or {}
        data = data["segments"]
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of segments or an attribution JSON")
    return data, genders


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m layer2_attribution",
        description="Layer 2: Bengali speaker/emotion attribution + character genders (Gemini API).",
    )
    p.add_argument("input", help="UTF-8 text file (Layer 1's 01_text.txt)")
    p.add_argument("-o", "--out", required=True, help="where to write 02_attribution.json")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--stub", action="store_true", help="rule-based stub client (no API key)")
    mode.add_argument(
        "--replay",
        metavar="LABELLED_JSON",
        help="replay hand-labelled segments as the model answer (no API key)",
    )

    p.add_argument("--model", default=None, help="Gemini model ID override (default: gemini-3.5-flash-lite)")
    p.add_argument("--api-key", default=None, help="Gemini API key override (prefer .env / env vars)")
    p.add_argument("--base-url", default=None, help="custom Gemini base URL")
    p.add_argument("--chunk-chars", type=int, default=None, help="override chunk character ceiling")
    p.add_argument(
        "--checkpoint",
        default=None,
        help="JSONL checkpoint file path for crash-safe resume on very long books",
    )
    p.add_argument("--no-genders", action="store_true", help="skip the model gender pass")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    return p


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read()
    if not text.strip():
        print(f"Error: {args.input} is empty", file=sys.stderr)
        return 1

    if args.replay:
        segs, genders = _load_labelled(args.replay)
        client = ReplayLLMClient(segs, genders)
    elif args.stub:
        client = StubLLMClient()
    else:
        client = LLMClient(
            model_name=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )

    def progress(frac: float, msg: str) -> None:
        if not args.quiet:
            print(f"[{frac * 100:5.1f}%] {msg}", flush=True)

    try:
        result = attribute(
            text,
            llm_client=client,
            progress=progress,
            infer_genders=not args.no_genders,
            max_chunk_chars=args.chunk_chars,
            checkpoint_path=args.checkpoint,
        )
    except ProviderConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    finally:
        if hasattr(client, "close"):
            client.close()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, ensure_ascii=False, indent=2)
    print(
        f"Wrote {len(result.segments)} segments, {len(result.character_registry)} characters "
        f"-> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
